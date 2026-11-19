# Testing the hardware-trained SQD-GQE paper on a laptop

Brief for the simulation fork ("GQE part 4 paper testing"). Theory and
interpretation stay in the part-2 theory chat; **this document is the plan for
running things.** Written 2026-11-19 from a full read of the paper (v1) and of
their released code. Nothing here has been run yet.

## 1. The paper

**"A Hardware-Trained Generative Quantum Eigensolver for Sample-Based Quantum
Diagonalization of Organotin Hydroxides up to 70 Qubits"**, arXiv:2611.13755v1
(10 Nov 2026; a v2 exists from 11 Nov that has not been read). Kumar, Keithley,
Iwamori, **Kanno**, Hamamura, Kobayashi, Koseki, **Gao**, **Yamamoto**, Horii,
Kobayashi, Peropadre, **Nakaji**, Imai, Osogami — IBM Quantum Japan, Mitsubishi
Chemical, Keio, NVIDIA. 77 pages (26 main + 51 appendices).

It is a successor to our own paper, which is their reference [13]
(Kemmoku, Gao, Kanno, Keithley, Hamamura, Yamamoto, Nakaji, *Generative circuit
design for quantum-selected configuration interaction*, arXiv:2604.09756).

What they do: a GPT-2 policy **conditioned on a molecular descriptor by
cross-attention** emits circuits from a **LUCJ-style structural pool**
(`3*n_orb + 5` operators: identity, LUCJ layer, orbital rotations, Givens pairs,
diagonal-Coulomb, number-number phases); trained in two stages, a noiseless
ffsim warm-up then 150 iterations **on the IBM Heron device `ibm_kobe`**;
applied zero-shot to an unseen Sn(OH)3-Me family at 32-70 qubits. The loss is
GRPO/GSPO with a winner-imitation term, plus an admission gate (depth ceiling,
energy tolerance, at least one two-qubit gate) that blocks the gradient step
entirely when a batch fails it.

The three findings that drive everything below:

1. **Their subspaces are huge.** Recovery keeps D = 20,000 strings per spin
   sector, a ~4e8-determinant subspace, 25 iterations, on GPUs (~695 GPU-hours
   for the inference recoveries alone).
2. **Much of the accuracy is classical.** Their words: *"a large share of the
   accuracy comes from the ranking and recovery steps that follow the sampling
   ... not from a rich learnt distribution"*, and at the three smallest tiers
   plain LUCJ already reaches DMRG, so *"the additional shots and the policy buy
   nothing"*.
3. **Device noise helps.** Appendix O: the same policies' circuits simulated
   noiselessly (MPS, cuQuantum) give 73-173 mHa at 46 qubits where the hardware
   runs give 5.6-14.3 mHa, because noise spreads shots into singles and doubles
   that the recovery then exploits.

### Companion note

`docs/run_notes/2611.13755-recovery-cost.md` (written in a parallel fork from
their released per-iteration histories) establishes two things that change the
budget here:

- **24 of their 25 recovery iterations buy a median of 0.00 mHa.** 79 of 95 runs
  are within 1 mHa of their final energy after a *single* iteration, and the
  histories are non-monotonic in 94/95 runs — they keep the best draw. So run
  recovery at **1-3 iterations**, not 25, and treat 25 as a final check only.
  That is a ~25x cost cut before anything else is optimised.
- One recovery at their settings is ~8 GPU-hours; the full inference campaign is
  ~3,000. Confirms the laptop is limited to the S tiers.

**Two different S-tier experiments — do not conflate them.** At *full* coverage
(D >= 1,820) the S tier reproduces their own answer cheaply, which is the right
setting for the no-repair control. At *restricted* coverage (D ~ 150, section 4
below) it becomes a scale model of the 46-qubit regime, which is the right
setting for comparing seeds. The companion note argues the first; this document
argues the second; both are needed.

## 2. What they released

Code and data: **https://github.com/kunalroy332/sqd-gqe** (Apache-2.0, ~262 MB
cloned). Zenodo record 24069330 holds only two HTML reports, despite what
Appendix P implies.

| | |
|---|---|
| **in** | gate-token sequences for all runs (`data/{hf,tuned}/data/`), operator pool (`data/{hf,tuned}/vocab/`), **FCIDUMPs** (`molecules/`), **DMRG references** (`molecules/large/DMRG/dmrg_results.csv`), the recovery/SQD code (`sqd_gqe/sqd/`), recovery outputs, training histories, IBM job inventory |
| **out** | **raw measurement counts**, trained checkpoints (~700 MB), transpiled circuits |

Because the counts are missing, nothing can be re-recovered from their hardware
data; circuits have to be rebuilt from the tokens and re-sampled.

## 3. Facts verified by reading their code (not run)

- `SqdPipeline(diag_backend=...)` accepts `"sqd"` (qiskit-addon-sqd, **CPU**),
  `"fci"` (PySCF), or `"sbd"` (their GPU binary). **The GPU binary is optional.**
- `SqdPipeline.recover(counts)` takes `counts: dict[tuple[int, int], int]` keyed
  by `(alpha_int, beta_int)`. **Seeding recovery with classical determinants
  therefore needs no new entry point** — build that dict from a CISD / HCI /
  random selection with synthetic counts.
- CPU recovery is `sqd_gqe/sqd/backend_sqd.py::recover_and_diagonalize(counts,
  samples_per_batch=512, num_batches=1, max_iterations=10)`, which calls
  `qiskit_addon_sqd.fermion.diagonalize_fermionic_hamiltonian`.
  `samples_per_batch` is D, so the default is a 512^2 = 262k-determinant
  subspace.
- Dependencies are CPU-installable: qiskit >= 2.5, qiskit-addon-sqd 0.12, ffsim,
  pyscf, torch. **ffsim has no Windows wheels** → WSL or a Linux container; the
  existing `gqe_qsci_cpu` image has neither ffsim nor qiskit-addon-sqd.

## 4. Sizes, and why the S tier is the right target

| system | alpha-strings | full CI | notes |
|---|---|---|---|
| our N2 (8o, 10e) | 56 | 3,136 | any D >= 56 spans everything; recovery is a no-op |
| **SnOH3-me S (16o, 24e, 32q)** | **1,820** | **3.3 M** | **the target**, `molecules/small/SnOH3-me_S_16o24e_mp2no_def2svp.fcidump` |
| SnOH3-me-h2o S (19o, 30e, 38q) | 3,876 | 15 M | second target |
| SnOH3-me-2h2o S (22o, 36e, 44q) | 7,315 | 53 M | third |
| SnOH3-me L (23o, 32e, 46q) | 245,157 | 6e10 | their cap keeps **8.16%** of strings |

At their native settings the S tiers are uninformative: coverage is 99.58-99.95%
and errors are 0.008-0.049 mHa, i.e. everything reaches the full space. **The
design trick is to match the 46-qubit COVERAGE FRACTION rather than their D**:
8.16% of 1,820 is about **150 strings** (net dimension ~22k). That reproduces
the regime where the cap binds, at a size where DMRG and full CI are both
available as ground truth.

Evidence the regime is real at this size: in Appendix O the near-Hartree-Fock
S-tier circuits recover only to 3.6-84 mHa, while the orbital-rotation circuits
(92-98% coverage) reach 0.25-1.97 mHa.

## 5. The experiments, in order

Target: SnOH3-me S (16o24e) first; DMRG reference -479.193381728830 Eh (bond
dimension 4000, truncation 2.9e-12). Their S-tier runs appear in
`data/hf/data/` under names like `sno32`, `h2o_s19`, `2h2o_s22` — confirm by
opening the JSON rather than trusting the name.

1. **Accuracy vs coverage fraction.** Rebuild their circuits from the gate
   tokens plus vocab, simulate with ffsim (fermionic space, 3.3M determinants,
   a 53 MB state vector), sample counts, and sweep D from ~1,820 down to ~50.
   Question: how far can coverage fall before the energy leaves chemical
   accuracy?
2. **Classical selection at the same coverage.** HCI / CISD from the same
   FCIDUMP (our pyci baseline), handed to `recover()` as a counts dict, same D
   sweep. Question: does a classical seed match the circuit seed at matched
   coverage — i.e. is the quantum sample doing anything?
3. **The no-circuit policy** (`direct_qsci`), re-tested in this setting. Train
   against the one-shot energy (`recover_iterations=0`) and apply recovery only
   at evaluation. Note the companion note's finding makes an in-the-loop variant
   plausible after all: at 1 recovery iteration the reward costs 1 extra
   diagonalisation per sample, not 25, so `recover_iterations=1` during training
   is worth timing before ruling it out.

## 6. Before planning the sweep

Measure one CPU recovery at D = 150 and at D = 500 on SnOH3-me S and record the
wall time, at 1 iteration and at 25. Every cost estimate here is inferred from
dimensions, not measured, and the diagonalisation cost decides whether step 1 is
an afternoon or a week. The 1-vs-25 comparison also re-tests the companion
note's finding on our own data rather than on their histories.

## 7. Caveats to carry into any write-up

- Counts from noiseless simulation are **not** their hardware regime; Appendix O
  shows noiseless is much worse. A noiseless circuit arm is a lower bound on the
  circuit's real performance. Adding a depolarising noise model and watching
  whether the circuit arm improves is itself a result.
- At reduced D the numbers are not comparable to their published values; only
  the relative comparison between seeds at identical D is meaningful.
- Their reported accuracy is of the **selected** circuit out of ten, chosen
  after sampling — not of a typical sample. Any comparison must apply the same
  selection rule to every arm.
