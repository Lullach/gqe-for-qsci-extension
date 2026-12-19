"""
The GQE sampler's circuits, simulated in numpy instead of cudaq.

Used by hpc/train_fast_sampler.py (and through it hpc/jobs/packed_cpu.sh) on
any machine without a GPU. On the CPU target cudaq takes ~55 s to simulate one
20-qubit circuit (sample and get_state alike); this takes well under a second.

Every gate the sampler applies is a Pauli exponential, which is a permutation
plus phases:

    exp(i theta P) psi = cos(theta) psi + i sin(theta) P psi
    P |b>  =  i^(#Y) * (-1)^popcount(b & zmask) |b XOR xmask>

with Y = i X Z (Z acts first).

Two cudaq conventions this depends on, both MEASURED, not assumed:
  * cudaq.get_state is little endian: qubit q sits at bit q of the index. Of the
    eight sign / word-order / bit-order combinations only this one gives
    fidelity 1 against cudaq.
  * cudaq.sample prints QUBIT 0 FIRST, i.e. the index's bits least-significant
    first — the reverse of format(index, "b"). Getting this wrong still passes
    the particle-number post-selection (it swaps alpha/beta and reverses the
    orbitals) and silently gives energies ~800 mHa too high.

Verified at fidelity 1.000000000000 against cudaq.get_state on every pool it
has been used with (the eight H10 architecture-comparison pools and N2). Check
a NEW pool before trusting it, in the container:

    python3 hpc/numpy_sampler.py experiment=<name>

Originally part of hpc/replay_indicators.py; that and the rest of the
subspace-indicator investigation are preserved at git tag
thesis/subspace-indicators.
"""

import os
import sys

import numpy as np


def circuit_terms(sampler, seq):
    """The (theta, Pauli word) list the sampler's kernel would receive."""
    coeffs, words = [], []
    for op in [sampler.pool[j] for j in seq]:
        coeffs += [c.real for c in sampler.term_coefficients(op)]
        words += [term.get_pauli_word(sampler.pool.n_qubits) for term in op]
    return coeffs, words


# CLAUDE (2026-12-19) runtime only, same unitary as the reference below.
# The reference applies each Pauli word as several full passes over the 2^n
# state plus int64 temporaries (parity loop, fancy-index gather): at 24 qubits
# that was 99% of a training epoch (py-spy). Here the state is a tensor of
# shape (2,)*n (axis n-1-q = qubit q, little endian as before) and
#   * X/Y on qubit q   = np.flip along its axis (a view, no index array),
#   * the Z/Y signs    = a small table over the operator's qubits, broadcast,
#   * consecutive words with the SAME X mask that commute pairwise are merged:
#     A = sum_k theta_k P_k maps |b> -> D(b)|b^x>, so A^2 = |D|^2 is diagonal and
#     exp(iA) psi = cos|D| psi + i flip(D sin|D|/|D| psi)   (exact).
#     The words of one qubit or fermionic excitation all qualify, so an
#     excitation costs 3 passes instead of ~10 per word. Words that do not
#     commute are applied one at a time, as the kernel does.
# Checked against numpy_statevector_reference: scratch/bench_numpy_sampler.py.

def _word_masks(word):
    xmask = zmask = ny = 0
    for q, ch in enumerate(word):
        if ch in "XY":
            xmask |= 1 << q
        if ch in "ZY":
            zmask |= 1 << q
        ny += ch == "Y"
    return xmask, zmask, ny


def _merge_runs(coeffs, words, groups):
    """Split each operator's words into runs that share the X mask and commute
    pairwise; returns a list of runs [(theta, xmask, zmask, ny), ...]."""
    runs, start = [], 0
    for size in (groups if groups is not None else [1] * len(words)):
        run = []
        for theta, word in zip(coeffs[start:start + size], words[start:start + size]):
            t = (theta,) + _word_masks(word)
            # same X mask: P_k, P_l commute iff popcount(x & (z_k ^ z_l)) is even
            if run and t[1] == run[0][1] and all(
                    bin(t[1] & (t[2] ^ r[2])).count("1") % 2 == 0 for r in run):
                run.append(t)
            else:
                if run:
                    runs.append(run)
                run = [t]
        if run:
            runs.append(run)
        start += size
    return runs


def _apply_run(psi_t, tmp_t, n, run):
    xmask = run[0][1]
    support = 0
    for _, x, z, _ in run:
        support |= x | z
    shape = [1] * n
    bit = {}
    for q in range(n):
        if (support >> q) & 1:
            shape[n - 1 - q] = 2
            s = [1] * n
            s[n - 1 - q] = 2
            bit[q] = np.arange(2).reshape(s)
    d = np.zeros(shape, dtype=np.complex128)
    for theta, _, z, ny in run:
        sign = np.ones([1] * n)
        for q in bit:
            if (z >> q) & 1:
                sign = sign * (1 - 2 * bit[q])
        d = d + theta * (1j ** ny) * sign
    r = np.abs(d)
    safe = np.where(r > 0, r, 1.0)
    fac = np.where(r > 0, 1j * d * np.sin(r) / safe, 0.0).astype(psi_t.dtype)
    np.multiply(psi_t, fac, out=tmp_t)
    np.multiply(psi_t, np.cos(r).astype(psi_t.real.dtype), out=psi_t)
    xaxes = tuple(n - 1 - q for q in range(n) if (xmask >> q) & 1)
    psi_t += np.flip(tmp_t, xaxes) if xaxes else tmp_t


def numpy_statevector(n_qubits, n_electrons, coeffs, words, groups=None,
                      dtype=np.complex128):
    """The sampler's kernel: X on the first n_electrons qubits, then
    exp(i theta P) for each Pauli word. Little endian, as cudaq.get_state.
    groups: number of words per pool operator (from circuit_groups), so the
    words of one operator can be merged; None treats every word alone."""
    psi = np.zeros(2 ** n_qubits, dtype=dtype)
    psi[sum(1 << i for i in range(n_electrons))] = 1.0
    psi_t = psi.reshape([2] * n_qubits)
    tmp_t = np.empty_like(psi_t)
    for run in _merge_runs(coeffs, words, groups):
        _apply_run(psi_t, tmp_t, n_qubits, run)
    return psi


def circuit_groups(sampler, seq):
    """circuit_terms plus the number of words each pool operator contributed."""
    coeffs, words, groups = [], [], []
    for op in [sampler.pool[j] for j in seq]:
        c = [c.real for c in sampler.term_coefficients(op)]
        coeffs += c
        words += [term.get_pauli_word(sampler.pool.n_qubits) for term in op]
        groups.append(len(c))
    return coeffs, words, groups


def numpy_statevector_reference(n_qubits, n_electrons, coeffs, words):
    """The original simulator, kept as the reference the fast one is checked
    against. X on the first n_electrons qubits, then exp(i theta P) for each
    Pauli word. Little endian, as cudaq.get_state."""
    dim = 2 ** n_qubits
    idx = np.arange(dim, dtype=np.int64)
    psi = np.zeros(dim, dtype=np.complex128)
    occ = sum(1*2**i for i in range(n_electrons))

    psi[occ] = 1.0

    for theta, word in zip(coeffs, words):
        xmask = zmask = ny = 0
        for q, ch in enumerate(word):
            bit = 1 << q
            if ch in "XY":
                xmask |= bit
            if ch in "ZY":
                zmask |= bit
            ny += ch == "Y"
        if xmask == 0 and zmask == 0:
            psi *= np.exp(1j * theta)               # identity term: global phase
            continue
        src = idx ^ xmask                         # (P psi)[c] = phase(c^x) psi[c^x]
        parity = np.zeros(dim, dtype=np.int64)
        z = zmask

        while z:
            low = z & -z
            parity ^= (src & low) != 0
            z ^= low
        phase = (1j ** ny) * (1 - 2 * parity)
        p_psi = phase * psi[src]
        psi = np.cos(theta) * psi + 1j * np.sin(theta) * p_psi

    return psi


def sample_counts(sampler, seq, shots, rng):
    """cudaq-compatible {bitstring: count}, qubit 0 first as cudaq.sample
    prints it."""
    coeffs, words, groups = circuit_groups(sampler, seq)       # CLAUDE (2026-12-19)
    n_qubits, n_electrons = sampler.pool.n_qubits, sampler.pool.n_electrons

    # CLAUDE (2026-12-19) complex64: probabilities change by <1e-6, far below
    # the 1/shots resolution (scratch/bench_numpy_sampler.py); float64 for the
    # multinomial, whose pvals must sum to 1 within float64 rounding
    psi = numpy_statevector(n_qubits, n_electrons, coeffs, words, groups,
                            dtype=np.complex64)
    p = np.abs(psi).astype(np.float64) ** 2
    p /= p.sum()
    support = np.flatnonzero(p > 1e-16)
    draws = rng.multinomial(shots, p[support])
    return {format(int(i), f"0{n_qubits}b")[::-1]: int(c)
            for i, c in zip(support, draws) if c > 0}

def verify(sampler, seq):
    """Fidelity of the numpy statevector against cudaq.get_state for one
    circuit. Slow: the cudaq half takes about a minute at 20 qubits."""
    import cudaq
    coeffs, words = circuit_terms(sampler, seq)
    ours = numpy_statevector(sampler.pool.n_qubits, sampler.pool.n_electrons,
                             coeffs, words)
    theirs = np.asarray(cudaq.get_state(
        sampler.kernel, sampler.pool.n_qubits, sampler.pool.n_electrons,
        coeffs, [cudaq.pauli_word(w) for w in words]))
    return abs(np.vdot(theirs, ours)) ** 2


if __name__ == "__main__":
    REPO = "/workspace" if os.path.isdir("/workspace/gqe_qsci") else \
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, REPO)
    from hydra import compose, initialize_config_dir
    from gqe_qsci.factory import Factory

    with initialize_config_dir(version_base="1.3",
                               config_dir=os.path.join(REPO, "configs")):
        cfg = compose(config_name="default", overrides=sys.argv[1:])
    pipe = Factory().create_qsci_pipeline(cfg)
    rng = np.random.default_rng(0)
    seq = [0] + [int(x) for x in rng.integers(1, len(pipe.operator_pool),
                                             int(cfg.ngates))]
    f = verify(pipe.sampler, seq)
    print(f"fidelity numpy vs cudaq on a random {len(seq) - 1}-gate circuit: "
          f"{f:.12f}")
    sys.exit(0 if f > 1 - 1e-9 else "MISMATCH: do not use the numpy sampler "
                                    "with this pool.")
