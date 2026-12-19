# ============================================================================ #
# Copyright (c) 2025 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
# Modifications Copyright (c) 2026 Ryota Kemmoku
# Modified from the original file in NVIDIA CUDA-QX.
# Changes made: changed the simulation to use cudaq.sample.


import torch
import cudaq
from mpi4py import MPI

from gqe_qsci.gqe.operator_pool import OperatorPool

class Sampler:
    def __init__(self, operator_pool: OperatorPool, mpi: bool, numQPUs: int, shots_count: int):
        self.pool = operator_pool
        self.shots_count = shots_count
        self.mpi = mpi
        self.numQPUs = numQPUs
                
    # CLAUDE
    @torch.no_grad()
    def run(self, state: dict): 
        """Sample quantum states in computational basis.  

        Args:  
            state: Dictionary containing 'idx' key with operator indices  
            shots_count: Number of shots for sampling (default: 1000)  

        Returns:  
            List of sample_result objects or list of probability dictionaries  
        """  
        res = []
        idx_output = state["idx"]
        pool = self.pool

        # Distribute across ranks ONLY when MPI sampling was actually requested.
        # Keying this off cudaq.mpi.is_initialized() alone is wrong: `mpi: false`
        # makes sample_state() return raw SampleResult objects (not async
        # handles), and the gather below then hands those to mpi4py's
        # allgather, which serialises with PICKLE — cudaq SampleResult is not
        # picklable, so the run dies with
        #     TypeError: cannot pickle ... cudaq_runtime.SampleResult
        # It bites on any host where cudaq's MPI is initialised (ABCI-Q compute
        # nodes) and never locally, which is why single-machine runs and the
        # bond scan never caught it. It fails even with one rank, since
        # allgather pickles regardless of rank count.
        use_mpi = self.mpi and cudaq.mpi.is_initialized()

        # CLAUDE (2026-12-19): qubit-excitation pools run the efficient circuit
        # (efficient_kernel below) from the pool indices; every other pool runs
        # exp_pauli per Pauli term from the operators, as before.
        if getattr(pool, "efficient_circuit", False):
            sample_row = lambda row, **kw: self.sample_efficient(row, **kw)
        else:
            sample_row = lambda row, **kw: self.sample_state([pool[j] for j in row], **kw)

        if use_mpi:
            rank = cudaq.mpi.rank()  
            numRanks = cudaq.mpi.num_ranks()  
            total_elements = len(idx_output)  
            elements_per_rank = total_elements // numRanks  
            remainder = total_elements % numRanks  
            start = rank * elements_per_rank + min(rank, remainder)  
            end = start + elements_per_rank + (1 if rank < remainder else 0)  

            res = [
                sample_row(row, shots_count=self.shots_count,
                           qpu_id=i % self.numQPUs)
                for i, row in enumerate(idx_output[start:end])
            ]
        else:  
            res = [
                sample_row(row, shots_count=self.shots_count,
                           qpu_id=i % self.numQPUs)
                for i, row in enumerate(idx_output)
            ]

        # Handle async results if using MPI
        if self.mpi and isinstance(res[0], tuple) and len(res[0]) == 2:
            res = [getResultFunctor(handle) for (handle, getResultFunctor) in res]

        # Gather results from all MPI ranks. Same guard as the split above —
        # the two MUST agree, or one rank's worth of results is broadcast as if
        # it were the whole batch (or, as before the fix, unpicklable objects
        # are handed to allgather).
        if use_mpi:
            res = MPI.COMM_WORLD.allgather(res)
            res = [x for xs in res for x in xs]

        return res
    

    def term_coefficients(self, op: cudaq.SpinOperator) -> list[complex]:
        return [term.evaluate_coefficient() for term in op]


    def term_words(self, op: cudaq.SpinOperator) -> list[cudaq.pauli_word]:
        return [cudaq.pauli_word(term.get_pauli_word(self.pool.n_qubits)) for term in op]
    
    def sample_state(self, sampled_ops, shots_count, **kwargs):
        """Sample a single quantum state.

        Args:  
            sampled_ops: List of operators to apply  
            shots_count: Number of shots for sampling  
            **kwargs: Additional arguments including qpu_id  

        Returns:  
            sample_result object or tuple (handle, getter) if using async  
        """  
        full_coeffs = []  
        full_words = []  

        for op in sampled_ops:  
            full_coeffs += [c.real for c in self.term_coefficients(op)]  
            full_words += self.term_words(op)

        if self.mpi:  
            handle = cudaq.sample_async(self.kernel,  
                                       self.pool.n_qubits,  
                                       self.pool.n_electrons,  
                                       full_coeffs,  
                                       full_words,  
                                       shots_count=shots_count,
                                       qpu_id=kwargs['qpu_id'])
            return handle, lambda res: res.get()  
        else:  
            return cudaq.sample(self.kernel,  
                              self.pool.n_qubits,  
                              self.pool.n_electrons,  
                              full_coeffs,  
                              full_words,  
                              shots_count=shots_count)

    
    # CLAUDE (2026-12-19)
    def sample_efficient(self, row, shots_count, **kwargs):
        """Sample one circuit of a qubit-excitation pool with efficient_kernel.
        Each pool index becomes (i, j, a, b, phi) via pool.efficient_gate();
        identity entries are skipped. Same return types as sample_state()."""
        quads, phis = [], []
        for j in row:
            gate = self.pool.efficient_gate(int(j))
            if gate is None:
                continue
            quads += [int(v) for v in gate[:4]]
            phis.append(float(gate[4]))
        args = (self.pool.n_qubits, self.pool.n_electrons, quads, phis)
        if self.mpi:
            handle = cudaq.sample_async(self.efficient_kernel, *args,
                                        shots_count=shots_count,
                                        qpu_id=kwargs['qpu_id'])
            return handle, lambda res: res.get()
        return cudaq.sample(self.efficient_kernel, *args, shots_count=shots_count)

    # CLAUDE (2026-12-19)
    # Efficient circuit for qubit excitations. A qubit double excitation only
    # rotates |i j a b> = |1100> <-> |0011> and leaves the other 14 patterns of
    # those qubits alone, so instead of one exp_pauli per Pauli term:
    #   1. CNOT(i->j), CNOT(a->b), CNOT(a->i) map |1100> -> |1000> and
    #      |0011> -> |1010>: two states differing only in qubit a, with
    #      i = 1, j = 0, b = 0 in both (and no other pattern maps there).
    #   2. Ry(phi) on a, controlled on i = 1, j = 0, b = 0 (X on j, b around it).
    #   3. Undo step 1.
    # A single (j = b = -1) is the same with one CNOT(a->i) and a C-Ry.
    # The cudaq simulator applies the controlled Ry as one operation (~10x faster
    # than the 8 exp_pauli terms). Checked against the exp_pauli kernel:
    # scratch/check_efficient_sampler.py.
    @cudaq.kernel
    def efficient_kernel(n_qubits: int, n_electrons: int, quads: list[int],
                         phis: list[float]):
        q = cudaq.qvector(n_qubits)

        for e in range(n_electrons):
            x(q[e])

        for g in range(len(phis)):
            i = quads[4 * g]
            j = quads[4 * g + 1]
            a = quads[4 * g + 2]
            b = quads[4 * g + 3]
            if j < 0:
                x.ctrl(q[a], q[i])
                ry.ctrl(phis[g], q[i], q[a])
                x.ctrl(q[a], q[i])
            else:
                x.ctrl(q[i], q[j])
                x.ctrl(q[a], q[b])
                x.ctrl(q[a], q[i])
                x(q[j])
                x(q[b])
                ry.ctrl(phis[g], [q[i], q[j], q[b]], q[a])
                x(q[j])
                x(q[b])
                x.ctrl(q[a], q[i])
                x.ctrl(q[a], q[b])
                x.ctrl(q[i], q[j])

    # Kernel that applies the selected operators
    @cudaq.kernel
    def kernel(n_qubits: int, n_electrons: int, coeffs: list[float], words: list[cudaq.pauli_word]):
        q = cudaq.qvector(n_qubits)

        for i in range(n_electrons):
            x(q[i])

        for i in range(len(coeffs)):
            exp_pauli(coeffs[i], q, words[i])
