from abc import ABC, abstractmethod
from collections import Counter
import cudaq
import numpy
import tequila as tq
from tequila.circuit import QCircuit
from tequila.quantumchemistry.chemistry_tools import ClosedShellAmplitudes

from gqe_qsci.molecule import PySCFMolecule
from gqe_qsci.gqe.utils import convert_pauli_to_cudaq_spin, get_pauli_evolution_gate_count


class OperatorPool(ABC):
    def __init__(self, molecule: PySCFMolecule, params: list[float] | None, **kwargs):
        self.molecule = molecule
        self.n_qubits = molecule.norb * 2
        self.n_electrons = int(sum(molecule.nelec))
        self.params = params
        self.pool = self.build_operator_pool(**kwargs)

    def __len__(self):
        return len(self.pool)

    def __iter__(self):
        return iter(self.pool)

    def __getitem__(self, idx):
        return self.pool[idx]

    @abstractmethod
    def get_vocab_size(self):
        pass

    @abstractmethod
    def build_operator_pool(self):
        pass

    @abstractmethod
    def get_gate_count(self, seq: list[int]) -> Counter:
        pass

    def get_identity_operator(self):
        In = cudaq.spin.i(0)
        for q in range(1, self.n_qubits):
            In = In * cudaq.spin.i(q)
        return 1.0 * cudaq.SpinOperator(In)


class UCCSDBasedPool(OperatorPool, ABC):
    def __init__(self, molecule: PySCFMolecule, params: list[float] | None, threshold: float =1e-8, **kwargs):
        super().__init__(molecule, params, threshold=threshold, **kwargs)
    
    def get_vocab_size(self):
        raise NotImplementedError("Subclasses must implement this method")
    
    def build_operator_pool(self):
        raise NotImplementedError("Subclasses must implement this method")

    def get_gate_count(self, seq: list[int]) -> Counter:
        raise NotImplementedError("Subclasses must implement this method")

    # CLAUDE
    def get_qubit_footprints(self) -> list[list[int]]:
        """
        Return the qubit footprint of each operator in the pool.

        footprints[k] = sorted list of qubit indices where operator k acts
        non-trivially (i.e. has a non-identity Pauli on that qubit).
        The identity operator (index 0) returns an empty list.
        """
        footprints = []
        for operator in self.pool:
            qubits = set()
            for term in operator:
                pauli = term.get_pauli_word(self.n_qubits)
                for q, p in enumerate(pauli):
                    if p != 'I':
                        qubits.add(q)
            footprints.append(sorted(qubits))
        return footprints

    # Column names for the feature matrix returned by get_operator_features().
    # See NOTES.md ("Cross-molecule generalization") for the physics behind each.
    FEATURE_NAMES = [
        "arity",            # 1 = single excitation, 2 = double  (0 = identity)
        "eps_occ",          # mean occupied-orbital energy, HOMO-referenced
        "eps_virt",         # mean virtual-orbital energy, HOMO-referenced
        "gap",              # sum(eps) over virtual minus occupied spin-orbitals
        "amplitude",        # |theta| — CCSD amplitude magnitude
        "coupling",         # |<ij||ab>| — Hamiltonian matrix element to HF ref
        "mp2_pair_energy",  # coupling^2 / gap — perturbative importance
        "ladder_span",      # max(xy) - min(xy) + 1: JW string extent (non-locality)
        "n_y",              # number of Y Paulis -> drives gate_cost (s/sdg count)
        "gate_cost",        # compiled primitive gate count (cx+h+s+sdg+rz)
        "spin_frac_beta",   # fraction of beta spin-orbitals (0=aa, 1=bb, 0.5=ab)
    ]

    # Deliberately NOT a feature: the *positions* of the Y Paulis within the
    # footprint. Operators sharing a footprint are mutually-commuting fragments
    # of one excitation generator (all Pauli terms of a JW excitation commute).
    # A per-position code would distinguish them, but it encodes no physics --
    # it is a disguised operator ID, and would not transfer across molecules,
    # defeating the point of the feature-based menu. Operators that agree on
    # every physical column (energy, coupling, cost) are meant to collide and
    # receive equal logits. See NOTES.md, "Duplicate rows are expected".

    # Physical description of each spin-orbital (= qubit wire under JW).
    ORBITAL_FEATURE_NAMES = [
        "eps",       # HOMO-referenced orbital energy
        "occ",       # 1.0 if occupied in the HF reference, else 0.0
        "is_beta",   # 0.0 = alpha (even qubit), 1.0 = beta (odd qubit)
    ]

    # CLAUDE
    def get_orbital_features(self) -> numpy.ndarray:
        """
        (n_qubits, 3) float32 — physical features for each qubit wire.

        Replaces a per-qubit-index learned embedding, which is molecule-specific:
        "qubit 5" is a different physical orbital in every molecule, so an indexed
        embedding cannot transfer. These features can.

        All columns are already O(1) and molecule-comparable (eps is
        HOMO-referenced, the others are indicators), so no normalization is
        applied. Spin-orbital q maps to spatial orbital q // 2 (interleaved JW,
        even = alpha), matching generate_excitations()'s 2*key / 2*key+1.
        """
        eps = numpy.asarray(self.molecule.active_mo_energy, dtype=numpy.float64)
        occ = numpy.asarray(self.molecule.active_mo_occ, dtype=numpy.float64)
        e_homo = float(eps[occ > 0].max())

        out = numpy.zeros((self.n_qubits, len(self.ORBITAL_FEATURE_NAMES)),
                          dtype=numpy.float32)
        for q in range(self.n_qubits):
            spatial = q // 2
            out[q] = [
                eps[spatial] - e_homo,
                1.0 if occ[spatial] > 0 else 0.0,
                float(q % 2),
            ]
        return out

    # CLAUDE
    def get_xy_qubit_footprints(self) -> list[list[int]]:
        """
        Like get_qubit_footprints(), but only counting qubits carrying an X or Y
        Pauli. Under Jordan-Wigner these are exactly the spin-orbitals the
        excitation acts on; Z entries are ladder/phase qubits and are excluded.
        Robust to remove_z_ladder being on or off.
        """
        footprints = []
        for operator in self.pool:
            qubits = set()
            for term in operator:
                pauli = term.get_pauli_word(self.n_qubits)
                for q, p in enumerate(pauli):
                    if p in ('X', 'Y'):
                        qubits.add(q)
            footprints.append(sorted(qubits))
        return footprints

    # CLAUDE
    def get_pauli_words(self) -> list[str]:
        """
        First Pauli term's word (length n_qubits) for each pool operator.

        PauliEvolutionPool operators have exactly one term, so this is exact.
        ExcitationPool operators sum several Pauli strings; only the first is
        used, so its pattern features describe a representative term.

        Two operators can share a qubit footprint but differ in their X/Y
        pattern (e.g. YYYX vs XXYX) — these are physically distinct rotations,
        so the pattern is needed to tell them apart in feature space.
        """
        words = []
        for operator in self.pool:
            word = None
            for term in operator:
                word = term.get_pauli_word(self.n_qubits)
                break
            words.append(word if word is not None else "I" * self.n_qubits)
        return words

    # CLAUDE
    def get_commutation_matrix(self) -> numpy.ndarray:
        """
        (V, V) bool matrix: commutes[i, j] is True iff pool operators i and j
        commute as Pauli strings.

        Two Pauli strings commute iff they anticommute on an EVEN number of
        qubits (a qubit anticommutes when both strings are non-identity there
        and carry different letters).

        Since exp(i a P) and exp(i b Q) commute iff [P, Q] = 0, this is exactly
        the independence relation of the circuit's trace monoid: adjacent gates
        whose operators commute may be swapped without changing the unitary.
        Consumed by CircuitDAGGNNPolicy for canonical-form action masking.
        The identity operator (row/col 0) commutes with everything.
        """
        words = self.get_pauli_words()
        lut = {'I': 0, 'X': 1, 'Y': 2, 'Z': 3}
        code = numpy.zeros((len(words), self.n_qubits), dtype=numpy.int8)
        for i, word in enumerate(words):
            for q, ch in enumerate(word):
                code[i, q] = lut.get(ch, 0)

        n = len(words)
        commutes = numpy.zeros((n, n), dtype=bool)
        for i in range(n):
            a = code[i]                                  # (n_qubits,)
            both_active = (a != 0) & (code != 0)         # (V, n_qubits)
            differ = code != a                           # (V, n_qubits)
            anti = (both_active & differ).sum(axis=1)    # (V,)
            commutes[i] = (anti % 2) == 0
        return commutes

    # -----------------------------------------------------------------------
    # Lazily grown pool, for the pointer action space (models/pointer.py)
    # -----------------------------------------------------------------------
    #
    # A pointer policy does not choose an index into a precomputed menu; it
    # builds an excitation from orbital pointers. But everything downstream —
    # sampler.py's `[pool[j] for j in row]`, the replay buffer, QSCI — is keyed
    # by integer index. So instead of changing that contract, the pool GROWS:
    # ensure_excitation() appends an operator the first time it is generated and
    # returns its index thereafter. The pool stops being a CCSD-screened menu and
    # becomes a cache of what the policy has actually built.

    # CLAUDE
    def _tq_molecule(self):
        """Cached tequila molecule; building it is the expensive part."""
        cached = getattr(self, "_tq_mol_cache", None)
        if cached is None:
            lines = [f"{sym} {c[0]} {c[1]} {c[2]}"
                     for sym, c in self.molecule.geometry]
            cached = tq.Molecule(
                geometry="\n".join(lines),
                basis_set=self.molecule.basis,
                active_orbitals=self.molecule.active_indices,
                transformation="jordan-wigner",
            )
            self._tq_mol_cache = cached
        return cached

    # CLAUDE
    @staticmethod
    def two_state_angle(V: float, d_en: float) -> float:
        """
        Rotation angle from the exact ground state of the 2x2 block

            [[E_0, V], [V, E_Phi]],      d_en = E_0 - E_Phi

        The circuit puts sin(theta/2) on the excited determinant, so theta is
        twice the mixing angle of the lower eigenvector (c0, c1):

            c1 / c0 = -[d_en + sqrt(d_en^2 + 4 V^2)] / (2 V)
            theta   = 2 * atan2(c1, c0)

        Limits, which is the whole point of using it instead of 2V/d_en:
          |V| << |d_en|, E_Phi above E_0 : theta -> 2V/d_en  (agrees with PT)
          d_en -> 0                      : theta -> +-pi/2   (equal mixture)
          E_Phi below E_0                : theta -> +-pi     (transfer to Phi)

        Beware the last one for QSCI: a near-pi rotation moves almost all
        weight OFF the reference, which is right for a two-state ground state
        and may be wrong for a sampler that needs many determinants.
        """
        if abs(V) < 1e-12:
            return 0.0                      # no coupling, no transfer
        # The eigenvector direction is (2V, -r) with r = d_en + sqrt(...) >= 0.
        # r >= 0 ALWAYS, so for V < 0 that representative has c0 < 0 and the
        # phase flips; multiplying by sign(V) picks the c0 >= 0 representative
        # and keeps theta in (-pi, pi]. Verified against explicit
        # diagonalisation in scratch/check_two_state_angle.py.
        s = 1.0 if V > 0 else -1.0
        r = d_en + numpy.sqrt(d_en * d_en + 4.0 * V * V)
        return float(2.0 * numpy.arctan2(-s * r, abs(2.0 * V)))

    # CLAUDE
    def live_double_mask(self, theta_min: float) -> numpy.ndarray:
        """
        (n_so, n_so, n_so, n_so) bool: live[i, j, a, b] is True when the double
        excitation (i, j) -> (a, b) rotates by at least `theta_min` radians.

        Only canonically-spelled, Sz-conserving entries can be True (j > i,
        b > a, i/j occupied, a/b virtual); everything else stays False.

        WHY. A gate with angle theta puts probability sin^2(theta/2) on its
        excited determinant, so at N shots anything below ~2/sqrt(N) radians is
        never sampled and the gate is an identity in all but name. Measured over
        the full pointer action space, the median |theta_MP2| is 0.0 and 62-86%
        of doubles (81% for N2) fall below the 10k-shot threshold: most of the
        action space does nothing. The pool policies never face this because
        CCSD screening removed those excitations from their menu. See
        docs/run_notes/arch-comparison-L15-room.md and
        scratch/explore_pointer_action_space.py.

        COST. O(n^4) angles, evaluated once per molecule through mp2_angle() so
        the physics is exactly the per-gate angle the sampler will use. That is
        285 entries for N2 and 328 for LiF; it is a Python loop, so a 30-orbital
        active space (~190k quadruples) would want vectorising first.
        """
        orb = numpy.asarray(self.get_orbital_features())
        n = orb.shape[0]
        occ = [p for p in range(n) if orb[p, 1] > 0]
        virt = [p for p in range(n) if orb[p, 1] == 0]
        spin = orb[:, 2].astype(int)

        live = numpy.zeros((n, n, n, n), dtype=bool)
        if theta_min <= 0.0:
            # No screening: every canonical Sz-conserving double stays live.
            theta_min = -1.0
        for x, i in enumerate(occ):
            for j in occ[x + 1:]:
                for y, a in enumerate(virt):
                    for b in virt[y + 1:]:
                        if spin[i] + spin[j] != spin[a] + spin[b]:
                            continue
                        if abs(self.mp2_angle([i, j], [a, b])) >= theta_min:
                            live[i, j, a, b] = True
        return live

    # CLAUDE
    def mp2_angle(self, occ_sos, virt_sos, single_angle: float = 0.1) -> float:
        """
        Rotation angle for one excitation, without CCSD.

            2 * t_MP2  where  t = <ij||ab> / (eps_i + eps_j - eps_a - eps_b)

        generate_excitations() reads 2*t out of the CCSD amplitude tensor; this
        is the closed-form stand-in, computable from the HF orbital energies and
        the active-space integrals alone.

        SINGLES get exactly zero from Brillouin's theorem, which would make the
        gate an identity and waste a circuit slot, so they fall back to
        `single_angle`. That constant is a placeholder, not physics — singles do
        not couple to the HF reference and only start to matter once doubles have
        been applied. See NOTES.md, "Pointer action space: open decisions".
        """
        if len(occ_sos) != 2 or len(virt_sos) != 2:
            return float(single_angle)

        eps = numpy.asarray(self.molecule.active_mo_energy, dtype=numpy.float64)
        denom = (sum(eps[q // 2] for q in occ_sos)
                 - sum(eps[q // 2] for q in virt_sos))
        if abs(denom) < 1e-12:
            return 0.0
        coupling = self._hf_coupling(occ_sos, virt_sos, self.molecule.cas_hamiltonian.h2,
                                     signed=True)
        return float(2.0 * coupling / denom)

    # CLAUDE
    def make_excitation_operator(self, pairs, angle: float):
        """
        One cudaq operator for the excitation given as (virtual, occupied) index
        pairs — the form make_excitation_gate() expects.

        Mirrors whatever convention the pool itself uses, so a pointer gate and a
        pool gate always mean the same thing:

          only_use_first_pauli=True   one Pauli fragment, scaled by the angle.
                                      Matches PauliEvolutionPool's default and
                                      keeps a pointer gate exactly as expensive
                                      as a pool gate.
          only_use_first_pauli=False  the FULL generator: every Pauli string
                                      scaled by its own JW coefficient, the sum
                                      scaled by the angle. Physically faithful,
                                      and ~8x deeper per gate for a double.
        """
        remove_z = getattr(self, "_remove_z_ladder", False)
        first_only = getattr(self, "_only_use_first_pauli", True)
        circuit = self._tq_molecule().make_excitation_gate(
            indices=[tuple(p) for p in pairs], angle=angle
        )

        operator = None
        for gate in circuit.gates:
            for pauli in gate.generator.paulistrings:
                # Read the coefficient BEFORE any Z-stripping: stripping replaces
                # the tequila PauliString with a plain dict, which has no _coeff.
                weight = pauli._coeff
                word = pauli
                if remove_z:
                    word = {k: v for k, v in pauli.items() if v.lower() != 'z'}
                term = convert_pauli_to_cudaq_spin(word)

                if first_only:
                    # Fragment convention: one Pauli rotation per gate, matching
                    # PauliEvolutionPool + only_use_first_pauli, which likewise
                    # scales by the amplitude alone and drops the JW weight.
                    return angle * cudaq.SpinOperator(term)

                scaled = term * weight
                operator = scaled if operator is None else (operator + scaled)

        if operator is None:
            raise ValueError(f"excitation {pairs} produced no Pauli terms")
        # Full-generator convention: every term scaled by its own JW coefficient,
        # the whole sum by the rotation angle — the same recipe as
        # ExcitationPool.build_operator_pool, so a pointer gate and a pool gate
        # mean the same thing. The terms mutually commute, so the sampler applying
        # them as separate exp_pauli calls reproduces exp(angle * generator).
        return angle * cudaq.SpinOperator(operator)

    # CLAUDE
    def ensure_excitation(self, key, pairs, angle: float | None = None,
                          single_angle: float = 0.1) -> int:
        """
        Index of the pool operator implementing this excitation, appending it on
        first sight. `key` is the caller's canonical identity for the excitation
        (the pointer's (i, j, a, b) tuple); it is what makes the mapping
        memoizable and, crucially, INVERTIBLE — log_prob has to recover the
        excitation from a stored integer index when it replays the buffer.

        Append-only: an index, once handed out, never changes meaning, so replay
        buffers and checkpoints stay valid within a run. They do NOT survive a
        restart, because the cache is rebuilt in whatever order the new run
        happens to sample — run pointer experiments with load_checkpoint=false.
        """
        if not hasattr(self, "_excitation_index"):
            self._excitation_index = {}
            self.excitation_keys = {}

        cached = self._excitation_index.get(key)
        if cached is not None:
            return cached

        occ_sos = [int(p[1]) for p in pairs]
        virt_sos = [int(p[0]) for p in pairs]
        if angle is None:
            angle = self.mp2_angle(occ_sos, virt_sos, single_angle=single_angle)

        index = len(self.pool)
        self.pool.append(self.make_excitation_operator(pairs, angle))
        self._pool_amplitudes.append(float(angle))
        self._excitation_index[key] = index
        self.excitation_keys[index] = key
        return index

    # CLAUDE
    @staticmethod
    def _hf_coupling(occ_sos: list[int], virt_sos: list[int], h2,
                     signed: bool = False) -> float:
        """
        |<Phi_0|H|Phi_exc>| for the excitation moving electrons from the given
        occupied spin-orbitals into the given virtual spin-orbitals.

        Singles: exactly 0 for canonical HF orbitals (Brillouin's theorem).
        Doubles: the antisymmetrized two-electron integral <ij||ab>, assembled
        from chemists'-notation integrals h2[p,q,r,s] = (pq|rs):
          opposite spin (abab): (o_a v_a | o_b v_b)              — direct only
          same spin (aaaa/bbbb): (o1 v1 | o2 v2) - (o1 v2 | o2 v1)
        Spin-orbital convention: even = alpha, odd = beta; spatial = so // 2.
        Anything else (spin-flip, unbalanced) returns 0.
        """
        if len(occ_sos) != 2 or len(virt_sos) != 2:
            return 0.0  # singles (Brillouin) and exotic cases

        a_occ  = [q // 2 for q in occ_sos  if q % 2 == 0]
        b_occ  = [q // 2 for q in occ_sos  if q % 2 == 1]
        a_virt = [q // 2 for q in virt_sos if q % 2 == 0]
        b_virt = [q // 2 for q in virt_sos if q % 2 == 1]

        keep = (lambda v: float(v)) if signed else (lambda v: abs(float(v)))

        if len(a_occ) == 1 and len(b_occ) == 1 and len(a_virt) == 1 and len(b_virt) == 1:
            # Opposite-spin double (covers pair doubles i_a i_b -> a_a a_b too)
            return keep(h2[a_occ[0], a_virt[0], b_occ[0], b_virt[0]])
        if len(a_occ) == 2 and len(a_virt) == 2:
            (o1, o2), (v1, v2) = a_occ, a_virt
        elif len(b_occ) == 2 and len(b_virt) == 2:
            (o1, o2), (v1, v2) = b_occ, b_virt
        else:
            return 0.0  # spin-flip-like term: does not couple to the reference
        return keep(h2[o1, v1, o2, v2] - h2[o1, v2, o2, v1])

    # CLAUDE
    def get_operator_features(self) -> numpy.ndarray:
        """
        Return a (V, len(FEATURE_NAMES)) float32 matrix describing every pool
        operator by molecule-independent physical properties — the "menu" for
        feature-based policies (NOTES.md, "Cross-molecule generalization").

        Row k is aligned with self.pool[k]; the identity (row 0) is all zeros.
        Returned as numpy so this module stays torch-free; consumers convert
        via torch.from_numpy().
        """
        eps = numpy.asarray(self.molecule.active_mo_energy, dtype=numpy.float64)
        occ = numpy.asarray(self.molecule.active_mo_occ, dtype=numpy.float64)
        h2 = self.molecule.cas_hamiltonian.h2
        e_homo = float(eps[occ > 0].max())

        amplitudes = getattr(self, "_pool_amplitudes", None)
        assert amplitudes is not None and len(amplitudes) == len(self.pool), (
            "Pool amplitudes not threaded: build_operator_pool must populate "
            "self._pool_amplitudes in parallel with the pool."
        )

        words = self.get_pauli_words()
        feats = numpy.zeros((len(self.pool), len(self.FEATURE_NAMES)), dtype=numpy.float32)

        for k, xy in enumerate(self.get_xy_qubit_footprints()):
            if not xy:  # identity (or Z-only operator): keep the all-zero row
                continue

            occ_sos  = [q for q in xy if occ[q // 2] > 0]   # occupied spin-orbitals
            virt_sos = [q for q in xy if occ[q // 2] == 0]  # virtual  spin-orbitals
            occ_orbs  = sorted({q // 2 for q in occ_sos})
            virt_orbs = sorted({q // 2 for q in virt_sos})

            arity    = len(xy) // 2
            eps_occ  = float(eps[occ_orbs].mean() - e_homo) if occ_orbs else 0.0
            eps_virt = float(eps[virt_orbs].mean() - e_homo) if virt_orbs else 0.0
            gap = float(
                sum(eps[q // 2] for q in virt_sos) - sum(eps[q // 2] for q in occ_sos)
            )
            amplitude = abs(float(amplitudes[k]))
            coupling  = self._hf_coupling(occ_sos, virt_sos, h2)
            mp2       = coupling ** 2 / gap if gap > 1e-12 else 0.0
            # Span of the Jordan-Wigner string. With remove_z_ladder the Z's are
            # stripped, but the extent they *would* have covered is recoverable
            # from the X/Y support, and is the real non-locality signal.
            # (A plain footprint size would be exactly 2*arity, i.e. no information.)
            ladder_span = float(max(xy) - min(xy) + 1)
            word        = words[k]
            n_y         = float(sum(1 for q in xy if word[q] == 'Y'))
            gate_cost   = float(self.get_gate_count([k])["total"])
            spin_frac   = sum(q % 2 for q in xy) / len(xy)

            feats[k] = [
                arity, eps_occ, eps_virt, gap, amplitude,
                coupling, mp2, ladder_span, n_y, gate_cost, spin_frac,
            ]
        return feats

    # CLAUDE
    @staticmethod
    def _excitation_key(idx: tuple) -> tuple:
        """
        Canonical identity of an excitation, invariant to the order its index
        pairs are listed in.

        make_excitation_gate() reads the tuple as pairs:
            (a, i, b, j) -> [(a, i), (b, j)]
        so (12,6,10,8) and (10,8,12,6) are the SAME physical excitation. They
        arise as separate dict keys because the CCSD amplitude tensor obeys
        t_ijab = t_jiba, putting both orderings in the amplitude dictionary.
        Sorting the pairs collapses them.
        """
        return tuple(sorted(
            (idx[2 * i], idx[2 * i + 1]) for i in range(len(idx) // 2)
        ))

    # CLAUDE
    def generate_excitations(self, threshold: float, dedup_excitations: bool = False):
        """
        Map each screened CCSD amplitude to spin-orbital excitation indices.

        dedup_excitations : drop excitations that are pair-order permutations of
            one already emitted (see _excitation_key). Amplitudes are iterated in
            descending |t|, so the first (largest-amplitude) spelling is kept.

            Without it, a duplicate excitation becomes a *different* pool operator:
            both gates share a generator, so the second gate's first Pauli string
            is already in build_operator_pool's `seen` set, and it contributes its
            SECOND Pauli string instead. That is where the extra commuting
            fragments in the N2 pool come from (ops 4/7/41/44 on footprint
            [6,8,10,12]). See NOTES.md, "Pool redundancy".
        """
        ccsd_amplitudes = ClosedShellAmplitudes(tIjAb=self.molecule.ccsd_amplitude["t2"], tIA=self.molecule.ccsd_amplitude["t1"])
        amplitudes_all = ccsd_amplitudes.make_parameter_dictionary(threshold=0.0, screening=False)
        amplitudes = {
            k: v for k, v in amplitudes_all.items()
            if not numpy.isclose(v, 0.0, atol=threshold)
        }
        amplitudes = dict(sorted(amplitudes.items(), key=lambda x: numpy.fabs(x[1]), reverse=True))

        indices = {}
        seen_excitations = set()

        def add(idx, angle):
            if dedup_excitations:
                canon = self._excitation_key(idx)
                if canon in seen_excitations:
                    return
                seen_excitations.add(canon)
            indices[idx] = angle

        for key, t in amplitudes.items():
            assert (len(key) % 2 == 0)
            if not numpy.isclose(t, 0.0, atol=threshold):
                if len(key) == 2:
                    angle = 2.0 * t
                    idx_a = (2 * key[0], 2 * key[1])
                    idx_b = (2 * key[0] + 1, 2 * key[1] + 1)
                    add(idx_a, angle)
                    add(idx_b, angle)
                else:
                    assert len(key) == 4
                    angle = 2.0 * t
                    idx_abab = (2 * key[0] + 1, 2 * key[1] + 1, 2 * key[2], 2 * key[3])
                    add(idx_abab, angle)
                    if key[0] != key[2] and key[1] != key[3]:
                        idx_aaaa = (2 * key[0], 2 * key[1], 2 * key[2], 2 * key[3])
                        idx_bbbb = (2 * key[0] + 1, 2 * key[1] + 1, 2 * key[2] + 1, 2 * key[3] + 1)
                        partner = tuple([key[2], key[1], key[0], key[3]])
                        partner_t = amplitudes_all.get(partner, 0.0)
                        anglex = 2.0 * (t - partner_t)
                        add(idx_aaaa, anglex)
                        add(idx_bbbb, anglex)
        return indices

    # CLAUDE
    def _check_irrep_preserving(self, screened_indices) -> None:
        """
        Raise if any screened excitation changes the irrep of a determinant.

        In a symmetry-adapted basis an excitation on spatial orbitals {i, j, a, b}
        changes a determinant's irrep by orbsym[i] ^ orbsym[j] ^ orbsym[a] ^
        orbsym[b] (abelian group, so XOR). CCSD amplitudes of irrep-changing
        excitations are exactly zero, so after screening this should be 0 for every
        pool member. It is what keeps every post-selected circuit sample in the HF
        irrep, i.e. what makes QSCI target the same state as compute_casci.
        Checked here once per pool instead of filtering every batch. Does NOT cover
        params overrides of the angle (those keep membership) nor the pointer,
        whose excitations are built later from arbitrary orbitals.
        """
        orbsym = self.molecule.active_orbsym
        bad = []
        for idx in screened_indices:
            sym = 0
            for so in idx:
                sym ^= int(orbsym[so // 2])
            if sym != 0:
                bad.append(idx)
        if bad:
            raise ValueError(
                f"{len(bad)} pool excitation(s) change the irrep, e.g. {bad[:3]}; "
                "the CCSD screening threshold lets through amplitudes that "
                "symmetry says are zero"
            )

    # CLAUDE
    def make_uccsd_ansatz(self, threshold: float, dedup_excitations: bool = False):
        screened_indices = self.generate_excitations(
            threshold=threshold, dedup_excitations=dedup_excitations
        )
        if getattr(self.molecule, "symmetry", False):
            self._check_irrep_preserving(screened_indices)
        geometry_lines = [f"{atom_type} {coords[0]} {coords[1]} {coords[2]}" for atom_type, coords in self.molecule.geometry]
        geometry_str = "\n".join(geometry_lines)
        tq_molecule = tq.Molecule(
            geometry=geometry_str, basis_set=self.molecule.basis, active_orbitals=self.molecule.active_indices, transformation="jordan-wigner"
        )
        ansatz = QCircuit()
        for idx, angle in screened_indices.items():
            converted = [(idx[2 * i], idx[2 * i + 1]) for i in range(len(idx) // 2)]
            ansatz += tq_molecule.make_excitation_gate(indices=converted, angle=angle)
        return ansatz


class PauliEvolutionPool(UCCSDBasedPool):
    # CLAUDE
    def __init__(
        self,
        molecule: PySCFMolecule,
        params: list[float] | None,
        threshold: float =1e-8,
        remove_z_ladder: bool = False,
        only_use_first_pauli: bool = False,
        dedup_excitations: bool = False,
        ccsd_screening: bool = True,
    ):
        super().__init__(
            molecule, params, threshold=threshold,
            remove_z_ladder=remove_z_ladder,
            only_use_first_pauli=only_use_first_pauli,
            dedup_excitations=dedup_excitations,
            ccsd_screening=ccsd_screening,
        )

    def get_vocab_size(self):
        return len(self.pool)

    # CLAUDE
    def build_operator_pool(self, threshold, remove_z_ladder=False, only_use_first_pauli=False, dedup_excitations=False, ccsd_screening=True):
        # Remembered so make_excitation_operator() can reproduce the same
        # treatment for gates the pointer policy builds later (a pointer gate
        # must cost the same as a pool gate for the comparison to be clean).
        self._remove_z_ladder = bool(remove_z_ladder)
        self._only_use_first_pauli = bool(only_use_first_pauli)

        if not ccsd_screening:
            # Start empty (identity only) and let the policy grow the pool via
            # ensure_excitation(). This is the ONLY place CCSD enters as an
            # INPUT to the method: make_uccsd_ansatz -> generate_excitations
            # reads molecule.ccsd_amplitude to decide pool membership, and one
            # feature column is a CCSD t-amplitude. Skipping it is what makes
            # "no CCSD in the loop" true for the pointer action space, which
            # never reads the menu anyway.
            #
            # R-CCSD in reference_keys is unaffected and is fine to keep: that
            # is a logged COMPARISON energy, like R-CASCI, not an input.
            self._pool_amplitudes = [0.0]
            return [self.get_identity_operator()]

        uccsd_ansatz = self.make_uccsd_ansatz(
            threshold=threshold, dedup_excitations=dedup_excitations
        )
        seen = set()
        operator_pool = [self.get_identity_operator()]
        # Parallel list of signed source amplitudes, aligned index-for-index with
        # operator_pool (identity = 0.0). Appended exactly where operators are
        # appended so alignment survives dedup / only_use_first_pauli. Consumed
        # by get_operator_features() — see NOTES.md, cross-molecule section.
        self._pool_amplitudes = [0.0]
        for g in uccsd_ansatz.gates:
            coeff = g.parameter
            for p in g.generator.paulistrings:
                if remove_z_ladder:
                    p = {k: v for k, v in p.items() if v.lower() != 'z'}
                term = convert_pauli_to_cudaq_spin(p)
                if str(term) in seen:
                    continue
                seen.add(str(term))
                if self.params is None:
                    operator_pool.append(coeff * cudaq.SpinOperator(term))
                    self._pool_amplitudes.append(float(coeff))
                else:
                    for p in self.params:
                        operator_pool.append(p * cudaq.SpinOperator(term))
                        self._pool_amplitudes.append(float(p))
                if only_use_first_pauli:
                    break
        return operator_pool
    
    def get_gate_count(self, seq: list[int]) -> Counter:
        counts = Counter()
        for i in seq:
            operator = self.pool[i]
            for term in operator:
                pauli = term.get_pauli_word(self.n_qubits)
                count = get_pauli_evolution_gate_count(pauli)
                counts.update(count)
        return counts


class ExcitationPool(UCCSDBasedPool):
    """
    Each pool element is a COMPLETE excitation generator (the sum of all its
    Pauli strings), not a single Pauli term as in PauliEvolutionPool.

    Caveat: get_pauli_words() and get_commutation_matrix() read only an
    operator's FIRST term, which is exact for PauliEvolutionPool but only a
    representative here. The pattern features (n_y, ladder_span) and the
    commutation matrix are therefore approximate for this pool.
    """

    # CLAUDE
    def __init__(
        self,
        molecule: PySCFMolecule,
        params: list[float] | None,
        threshold: float =1e-8,
        dedup_excitations: bool = False,
        ccsd_screening: bool = True,
        remove_z_ladder: bool = False,
    ):
        # NOTE: previously called super().__init__(molecule, params), silently
        # dropping `threshold` and falling back to the 1e-8 default — so the
        # configured ccsd_threshold was ignored for this pool.
        super().__init__(
            molecule, params, threshold=threshold,
            dedup_excitations=dedup_excitations,
            ccsd_screening=ccsd_screening,
            remove_z_ladder=remove_z_ladder,
        )

    def get_vocab_size(self):
        return len(self.pool)

    # CLAUDE
    def build_operator_pool(self, threshold, dedup_excitations=False, ccsd_screening=True,
                            remove_z_ladder=False):
        # This pool is full-generator by definition, so make_excitation_operator()
        # builds full generators too. Set before any early return.
        #
        # CLAUDE (2026-12-18) remove_z_ladder=True gives QUBIT excitations
        # (spec: qubit_excitation): every Pauli string of the generator, each with
        # its own JW coefficient, but with the Jordan-Wigner Z's removed.
        # Why that is still the right gate for QSCI:
        #  - All strings of one excitation carry the SAME Z set (the parity of the
        #    qubits the JW strings pass over); the excitation's own qubits carry
        #    only X/Y. So removing the Z's turns the generator into
        #    (+/-) (sigma+_a ... sigma-_i - h.c.), the same rotation without the
        #    fermionic sign. It still conserves N_alpha and N_beta: the X/Y terms
        #    cancel exactly on |11>/|00> patterns, unlike a single fragment.
        #  - The dropped sign only changes relative phases of amplitudes. QSCI uses
        #    which determinants appear and re-diagonalizes, so the support is what
        #    matters (scratch/check_qubit_excitation.py checks support and electron
        #    number against the fermionic generator).
        #  - Without the Z ladders a double is 8 weight-4 strings (48 CNOT run term
        #    by term, ~13 with the efficient circuit of Yordanov et al. 2020)
        #    instead of ~104 compiled CNOTs.
        # make_excitation_operator() reads _remove_z_ladder, so pointer-built
        # gates get the same treatment.
        self._remove_z_ladder = bool(remove_z_ladder)
        self._only_use_first_pauli = False
        # CLAUDE (2026-12-19): qubit excitations are run with the efficient
        # circuit (Sampler.efficient_kernel, see efficient_gate()) instead of one
        # exp_pauli per Pauli term. Same unitary, ~10x faster to simulate,
        # far fewer CNOTs. The fermionic pool keeps exp_pauli.
        self.efficient_circuit = bool(remove_z_ladder)
        self._efficient_cache = {}

        if not ccsd_screening:      # see PauliEvolutionPool for the rationale
            self._pool_amplitudes = [0.0]
            return [self.get_identity_operator()]

        uccsd_ansatz = self.make_uccsd_ansatz(
            threshold=threshold, dedup_excitations=dedup_excitations
        )
        operator_pool = [self.get_identity_operator()]
        # Parallel amplitude list, same convention as PauliEvolutionPool.
        self._pool_amplitudes = [0.0]
        for g in uccsd_ansatz.gates:
            coeff = g.parameter
            operator = None
            for p in g.generator.paulistrings:
                # EVERY term carries its own coefficient, including the first.
                # This used to read
                #     operator = term if operator is None else (operator + term * p._coeff)
                # which added the first string UNSCALED. convert_pauli_to_cudaq_spin
                # builds the Pauli word only and drops the coefficient, so nothing
                # restored it. Measured on H2O: all eight strings of a double
                # excitation carry +/-0.125, and the first was being built with
                # weight 1.0 — 8x too large, and sign-flipped whenever that first
                # coefficient was negative. The operator was therefore not the
                # excitation generator it claimed to be.
                #
                # Never affected a result: no experiment config selects
                # spec: excitation; everything so far used PauliEvolutionPool.
                # See hpc/check_excitation_coeffs.py.
                # CLAUDE: read the coefficient BEFORE stripping Z's (the stripped
                # dict has no _coeff), as in make_excitation_operator().
                weight = p._coeff
                word = p
                if remove_z_ladder:
                    word = {k: v for k, v in p.items() if v.lower() != 'z'}
                term = convert_pauli_to_cudaq_spin(word) * weight
                operator = term if operator is None else (operator + term)
            if self.params is None:
                operator_pool.append(coeff * cudaq.SpinOperator(operator))
                self._pool_amplitudes.append(float(coeff))
            else:
                for p in self.params:
                    operator_pool.append(p * cudaq.SpinOperator(operator))
                    self._pool_amplitudes.append(float(p))
        return operator_pool

    # CLAUDE (2026-12-19)
    # Gates of the efficient circuit (Sampler.efficient_kernel), compiled to
    # CNOT + one-qubit gates. A k-fold controlled Ry costs 2^k CNOTs and 2^k Ry
    # (Gray-code decomposition), so:
    #   single: CNOT, C-Ry (2 cx + 2 ry), CNOT                     -> 4 cx
    #   double: 3 CNOT, 2 X, CCC-Ry (8 cx + 8 ry), 2 X, 3 CNOT     -> 14 cx
    # Yordanov et al. (2020) reach 2 and 13 with hand-optimized circuits.
    EFFICIENT_GATE_COUNTS = {
        1: Counter({"cx": 4, "ry": 2, "total": 6}),
        2: Counter({"cx": 14, "x": 4, "ry": 8, "total": 26}),
    }

    # CLAUDE (2026-12-19)
    def efficient_gate(self, k: int):
        """
        The two-state rotation that qubit-excitation operator k performs, as
        (i, j, a, b, phi) for Sampler.efficient_kernel; j = b = -1 for a single;
        None for an operator that acts as the identity (pool index 0).

        Read off the operator itself, not off the excitation indices: apply its
        Pauli terms (exp(i c P) each, as the exp_pauli kernel does; they commute)
        to its 2 or 4 qubits and find the single pair of occupation patterns it
        rotates, |i j = 1, a b = 0> <-> |i j = 0, a b = 1>. phi is the Ry angle,
        sin(phi/2) = <i j = 0, a b = 1| U |i j = 1, a b = 0>. Raises if the
        operator is not exactly such a rotation (identity on every other
        pattern), so a wrong pool can never be run with the wrong gate.
        """
        if k in self._efficient_cache:
            return self._efficient_cache[k]
        terms = [(float(t.evaluate_coefficient().real), t.get_pauli_word(self.n_qubits))
                 for t in self.pool[k]]
        qubits = sorted({q for _, w in terms for q, ch in enumerate(w) if ch in "XY"})
        if not qubits:
            self._efficient_cache[k] = None
            return None
        m = len(qubits)
        if m not in (2, 4) or any(ch == "Z" for _, w in terms for ch in w):
            raise ValueError(f"operator {k} on qubits {qubits} is not a qubit excitation")

        # Local unitary on `qubits`; basis index bit t = occupation of qubits[t].
        paulis = {"I": numpy.eye(2), "X": numpy.array([[0, 1], [1, 0]]),
                  "Y": numpy.array([[0, -1j], [1j, 0]])}
        u = numpy.eye(2 ** m, dtype=complex)
        for c, w in terms:
            p = numpy.array([[1.0]])
            for q in reversed(qubits):                   # kron: last factor = bit 0
                p = numpy.kron(p, paulis[w[q]])
            u = (numpy.cos(c) * numpy.eye(2 ** m) + 1j * numpy.sin(c) * p) @ u

        # Exactly one pair of patterns may be mixed; everything else is untouched.
        off = numpy.abs(u - numpy.diag(numpy.diag(u))) > 1e-12
        rows, cols = numpy.nonzero(off)
        pair = sorted(set(rows) | set(cols))
        if len(pair) != 2:
            raise ValueError(f"operator {k}: mixes {len(pair)} patterns, expected 2")
        s1, s2 = pair
        bits1 = [qubits[t] for t in range(m) if (s1 >> t) & 1]
        bits2 = [qubits[t] for t in range(m) if (s2 >> t) & 1]
        if len(bits1) != m // 2 or len(bits2) != m // 2 or set(bits1) & set(bits2):
            raise ValueError(f"operator {k}: rotated patterns {s1:b}/{s2:b} do not "
                             "move m/2 electrons")
        r = u[s2, s1]
        c = numpy.sqrt(max(0.0, 1.0 - float(r.real) ** 2))
        expect = numpy.eye(2 ** m, dtype=complex)
        expect[s1, s1] = expect[s2, s2] = c
        expect[s2, s1], expect[s1, s2] = r.real, -r.real
        err = float(numpy.abs(u - expect).max())
        if abs(r.imag) > 1e-12 or err > 1e-10:
            raise ValueError(f"operator {k}: not a real two-state rotation (err {err:.1e})")

        phi = 2.0 * float(numpy.arcsin(r.real))
        if m == 2:
            gate = (bits1[0], -1, bits2[0], -1, phi)
        else:
            gate = (bits1[0], bits1[1], bits2[0], bits2[1], phi)
        self._efficient_cache[k] = gate
        return gate

    # CLAUDE (2026-12-19) reporting only: the Pauli-evolution circuit, one
    # exp(i c P) per word, whatever efficient_circuit says. results.csv reports
    # this as cx_count and get_gate_count's efficient-design cx as
    # cx_count_efficient. get_gate_count itself is unchanged (operator features
    # read it).
    def get_pauli_gate_count(self, seq: list[int]) -> Counter:
        counts = Counter()
        for i in seq:
            for term in self.pool[i]:
                counts.update(get_pauli_evolution_gate_count(term.get_pauli_word(self.n_qubits)))
        return counts

    # CLAUDE (2026-12-19: efficient-circuit counts for qubit excitations)
    def get_gate_count(self, seq: list[int]) -> Counter:
        counts = Counter()
        for i in seq:
            if getattr(self, "efficient_circuit", False):
                gate = self.efficient_gate(i)
                if gate is not None:
                    counts.update(self.EFFICIENT_GATE_COUNTS[1 if gate[1] < 0 else 2])
                continue
            operator = self.pool[i]
            for term in operator:
                count = get_pauli_evolution_gate_count(term.get_pauli_word(self.n_qubits))
                counts.update(count)
        return counts