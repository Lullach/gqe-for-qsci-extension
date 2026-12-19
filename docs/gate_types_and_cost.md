# Gate types: fermionic excitations, qubit excitations, fragments

*Written 2026-12-19 (Claude). The comparison runs are `configs/experiment/acc_{qexc,frag}_*_h2o631g_2p0.yaml`.*

The operator pool can contain three kinds of gate. This note separates two
questions that are easy to mix up:

- **A. Hardware resources.** What a quantum computer would have to run, and
  what physics each gate keeps. This is what any comparison between gate types
  has to be made on.
- **B. Simulation speed.** How fast *our* classical simulator runs the circuit.
  It is pure optimization: it changes no state, sample, energy or CNOT count.

## A. Hardware resources and physics

| | Fermionic excitation (`spec: excitation`) | Qubit excitation (`spec: qubit_excitation`) | Fragment (`spec: pauli_evolution`, first Pauli word) |
|---|---|---|---|
| Generator | The full Jordan–Wigner image of a†a − h.c., with Z ladders | The same Pauli words with the Z ladders removed | One of those words alone |
| What it does | Rotates the HF-like pair \|occ⟩ ↔ \|virt⟩, with the correct fermionic sign | The same two-state rotation without the fermionic sign | Mixes many pairs of basis states, not only the excitation's |
| Keeps Nα and Nβ | yes | yes | **no**: on N2 ~70% of shots have the wrong electron number and are thrown away |
| Excitation levels it reaches | even levels from doubles, odd ones from singles | same as fermionic | odd levels too, as a side effect of breaking particle number |
| CNOTs, single / double | 48 / 80 (one exp(iθP) per word, Z ladders included; grows with orbital distance) | **4 / 14** with the efficient circuit (Yordanov et al. 2020 reach 2 / 13) | 2 / 6 |
| What it costs physically | nothing; it is the exact operator | the fermionic signs. Products of many qubit excitations differ from the fermionic ansatz, but each gate still conserves particle number and spin | the excitation structure itself |

**What to compare on:** CNOTs of the circuit you would actually put on hardware.
For qubit excitations that is the **efficient design** (column
`cx_count_efficient` in results.csv). For fermionic excitations and fragments it
is the Pauli-evolution circuit (`cx_count`). For qubit excitations, `cx_count`
is the count you would get compiling them word by word (~8× more). It is
reported for reference and is not the hardware cost.

The water runs are matched on this basis: qubit excitations at L = 16 (~220 cx)
against fragments at L = 36 (~210 cx).

Why the efficient circuit can exist: a qubit double excitation only rotates the
two 4-qubit patterns |1100⟩ ↔ |0011⟩ on its qubits i, j, a, b and leaves the
other 14 alone. CNOTs map those two patterns onto two states that differ in one
qubit, a multi-controlled Ry rotates them, and the CNOTs are undone (see the
comment on `Sampler.efficient_kernel`). A fermionic excitation cannot be
compressed this way, because its Z ladder makes the sign depend on every
orbital in between.

## B. Simulation speed (our setup only)

None of this exists on hardware or changes a result. It only decides how many
points a run costs.

- **What runs where.** Every CPU run (laptop Docker, `hpc/jobs/packed_cpu.sh`
  on rt_QC) goes through `hpc/train_fast_sampler.py`. That replaces the cudaq
  sampler with the numpy statevector simulator in `hpc/numpy_sampler.py`.
  `Sampler.sample_efficient` (cudaq with the efficient kernel) is only used on
  the cudaq path (GPU jobs).
- **Cost model.** A statevector simulator pays passes over all 2^n amplitudes
  (16.8 M at 24 qubits) per operation it applies, whatever the CNOT count. So
  the efficient circuit's ~30 gates per double would be *slower* to simulate
  than its 8 words. CNOTs are a hardware quantity, not a simulation one.
- **What `numpy_sampler` does (2026-12-19), all exact:**
  1. The commuting words of one operator that flip the same qubits are merged:
     A = Σθ_k P_k sends |b⟩ to D(b)|b with flipped qubits⟩, A² = |D|² is
     diagonal, so exp(iA) = cos|D| + iA·sin|D|/|D|. One excitation is one step
     instead of 8 exponentials. Fermionic and qubit excitations both benefit;
     fragments are single words, so they don't.
  2. The state is a (2,)*n tensor: X/Y flips are `np.flip` views, the Z signs
     a small table broadcast over the state. That's 3 passes per step and no
     64-bit index arrays.
  3. complex64: probabilities change by < 1e-6, far below the 1/10,000
     resolution of 10k shots.

  It matches the old simulator (kept as `numpy_statevector_reference`) to
  1 − F ~ 1e-15 on all three gate types (`scratch/bench_numpy_sampler.py`). The
  old simulator matches cudaq at F = 1 on the qubit-excitation pool
  (`python3 hpc/numpy_sampler.py experiment=acc_qexc_gpt2_small_n2_1p60`).
- **Effect (water, 24 qubits, one epoch):** qubit excitations ~10 min →
  ~30 s; fragments ~2.8 min → ~55 s. Before the change, the time per epoch
  scaled with the number of Pauli words and made qubit excitations look
  "expensive". After it, they are the cheaper gate type to simulate. Neither
  says anything about hardware cost.
- **Not done:** numba (needs the container changed), batching circuits on a
  GPU (rt_QG, a larger project), parallel circuits within a run (only pays when
  a packed job has fewer runs than cores).
