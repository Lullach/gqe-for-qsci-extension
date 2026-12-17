from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from math import comb
from pyscf import gto, scf, mcscf, ao2mo, cc, lib


@dataclass(frozen=True, slots=True)
class Hamiltonian:
  h1: np.ndarray
  h2: np.ndarray
  e_core: float | np.floating


class PySCFMolecule:
  # CLAUDE (symmetry argument and everything it switches on; plan in
  # docs/symmetry_and_spin_target.md)
  def __init__(self, geometry, basis, nelecas, norbcas, spin, charge, num_threads: int | None = 1,
               symmetry: bool = False):
    """
    symmetry : build the molecule with PySCF point-group symmetry.

        False (default) is the behaviour of every run before 2026-12-17: kept so old
        configs reproduce. Then degenerate orbitals (the pi pairs of every linear
        molecule) come out in an arbitrary basis of their eigenspace, chosen by BLAS
        noise; that changes the pool and the subspace a circuit needs, though not
        any energy (scratch/explore_pi_gauge.py).

        True fixes that basis. PySCF labels orbitals in the largest abelian
        subgroup (D2h for N2 / C2, C2v for CO / LiF / ...), so the irrep of a
        product of orbitals is the XOR of their irrep ids. It also changes the
        reference: compute_casci returns the lowest SINGLET inside the irrep of
        the HF determinant (the state the RHF reference, the CCSD pool and the
        circuits describe), instead of whatever one Davidson root lands on.
    """
    lib.num_threads(num_threads)
    self.geometry = self._build_geometry(geometry)
    self.basis = basis
    self.symmetry = bool(symmetry)

    nalpha = (nelecas + spin) // 2
    nbeta = (nelecas - spin) // 2
    self.nelec = (nalpha, nbeta)
    self.norb = norbcas
    self.spin = spin

    self.mol = gto.M(atom=self.geometry, basis=basis, charge=charge, spin=spin, unit='Angstrom',
                     symmetry=self.symmetry)
    if self.symmetry and spin == 0:
      self.hf = self._symmetric_rhf_lowest()
    else:
      self.hf = scf.RHF(self.mol).run() if spin == 0 else scf.ROHF(self.mol).run()
    self.mc = mcscf.CASCI(self.hf, self.norb, self.nelec)

    self.active_indices = self._get_active_indices()
    self.cas_hamiltonian = self._build_cas_hamiltonian()
    self._ccsd_amplitude = None
    self._cache_key = self._build_cache_key(mol_key=self.mol.dumps(), nelecas=nelecas, norbcas=norbcas)
    self._cache_dir = Path(".cache") / "pyscf"
    self._cache_dir.mkdir(parents=True, exist_ok=True)

  # CLAUDE
  def _symmetric_rhf_lowest(self):
    """
    The lowest-energy SYMMETRIC RHF, choosing the electrons-per-irrep from
    mean-field information only (agreed 2026-12-17; no CASCI involved).

    A symmetric SCF keeps every orbital's irrep, so how many electrons sit in each
    irrep is fixed by the starting guess, and at stretched geometries it can lock
    into a worse solution (BN 2.50: 120 mHa above the non-symmetric RHF). So:
      1. run the default symmetric RHF;
      2. run a NON-symmetric RHF on the same geometry and frame, and count its
         electrons per irrep: n_k = 2 tr(C_occ^T S P_k S C_occ), with P_k the
         AO-metric projector onto irrep k's symmetry-adapted orbitals. Summing over
         the whole occupied space makes an arbitrary rotation inside a degenerate
         occupied pair drop out;
      3. round n_k to even integers (RHF doubly occupies), run the symmetric RHF
         with that occupation (irrep_nelec);
      4. keep the lower of 1 and 3.
    Integer counts in 2 mean the non-symmetric solution is symmetric with a
    different occupation, and 3 reproduces it. Non-integer counts mean HF itself
    breaks symmetry there; then 3 is the best symmetric HF near it, still above the
    broken one. Which case occurred is kept in self.hf_occupation for the logs.
    """
    mf_default = scf.RHF(self.mol).run()

    mol_ns = self.mol.copy()            # same coordinates and frame, no symmetry
    mol_ns.symmetry = False
    mol_ns.build()
    mf_ns = scf.RHF(mol_ns).run()

    s = self.mol.intor("int1e_ovlp")
    c_occ = mf_ns.mo_coeff[:, mf_ns.mo_occ > 0]
    counts = {}
    for name, b in zip(self.mol.irrep_name, self.mol.symm_orb):
      if b.shape[1] == 0:
        continue
      proj = b @ np.linalg.solve(b.T @ s @ b, b.T)
      counts[name] = float(2.0 * np.trace(c_occ.T @ s @ proj @ s @ c_occ))
    rounded = {k: int(2 * round(v / 2)) for k, v in counts.items()}
    residual = max(abs(counts[k] - rounded[k]) for k in counts)

    candidates = [("default", mf_default)]
    if sum(rounded.values()) == self.mol.nelectron:
      mf_r = scf.RHF(self.mol)
      mf_r.irrep_nelec = {k: v for k, v in rounded.items() if v > 0}
      mf_r.run()
      candidates.append(("rounded", mf_r))
    chosen, mf = min(candidates, key=lambda c: c[1].e_tot)

    self.hf_occupation = {
      "counts_nonsymmetric": counts,
      "max_rounding_residual": residual,       # ~0: clean labels; > 0: HF breaks symmetry
      "e_nonsymmetric": float(mf_ns.e_tot),
      "e_symmetric": {n: float(m.e_tot) for n, m in candidates},
      "chosen": chosen,
    }
    return mf

  # CLAUDE (the target entry only)
  def _build_cache_key(self, mol_key, nelecas, norbcas):
    payload = {"mol_key": mol_key, "nelecas": nelecas, "norbcas": norbcas}
    if self.symmetry:
      # A symmetric molecule's CASCI cache holds a different quantity (the singlet
      # in the HF irrep), so it must never share a key with an old cache. mol_key
      # already differs (dumps() records symmetry); this makes it explicit and
      # versions the target definition. The non-symmetric key is left exactly as
      # it was, so old caches stay valid for old configs.
      payload["target"] = {"irrep": self.target_irrep, "spin_s": self.target_spin_s, "version": 1}
    payload_json = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(payload_json.encode("utf-8")).hexdigest()

  # CLAUDE
  @property
  def active_orbsym(self) -> np.ndarray:
    """
    Irrep id (PySCF's abelian convention) of each active orbital, shape (norb,).
    Only defined with symmetry=True.
    """
    if not self.symmetry:
      raise ValueError("active_orbsym needs PySCFMolecule(symmetry=True)")
    orbsym = scf.hf_symm.get_orbsym(self.mol, self.hf.mo_coeff)
    return np.asarray(orbsym)[self.active_indices]

  # CLAUDE
  @property
  def target_irrep(self) -> int:
    """
    Irrep of the HF determinant in the active space: XOR of the irreps of all
    occupied active spin orbitals (alpha and beta separately, so a doubly occupied
    orbital cancels). 0 (totally symmetric) for every closed-shell molecule.
    """
    orbsym = self.active_orbsym
    occ = np.asarray(self.hf.mo_occ)[self.active_indices]
    nalpha_occ = (occ > 0).astype(int)       # RHF / ROHF: alpha fills first
    nbeta_occ = (occ > 1).astype(int)
    irrep = 0
    for sym, a, b in zip(orbsym, nalpha_occ, nbeta_occ):
      if (a + b) % 2 == 1:
        irrep ^= int(sym)
    return irrep

  # CLAUDE
  @property
  def target_spin_s(self) -> float:
    """Total spin S of the target state: S = (n_alpha - n_beta) / 2 (0 = singlet)."""
    return self.spin / 2

  # CLAUDE
  @staticmethod
  def _save_cache(cache_path, **arrays):
    """
    np.savez, atomically: write to a per-process temp file, then rename.

    Several runs packed into one job (hpc/jobs/packed.sh) start at the same
    moment and want the same cache file. A plain savez lets one of them find
    the file existing but half written; a rename is atomic, so a reader sees
    either no file or a complete one. Two writers both finishing is harmless:
    they computed the same thing.
    """
    tmp = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, cache_path)

  @property
  def ccsd_amplitude(self):
    if self._ccsd_amplitude is None:
      _ = self.compute_ccsd()
    return self._ccsd_amplitude

  # CLAUDE
  @property
  def active_mo_energy(self):
    """Hartree-Fock orbital energies of the active-space orbitals, shape (norb,)."""
    return np.asarray(self.hf.mo_energy)[self.active_indices]

  # CLAUDE
  @property
  def active_mo_occ(self):
    """Hartree-Fock occupations (2.0 / 0.0) of the active-space orbitals, shape (norb,)."""
    return np.asarray(self.hf.mo_occ)[self.active_indices]

  # CLAUDE
  @property
  def n_determinants(self) -> int:
    """
    Size of the full CI space of this active space: C(norb, nalpha) * C(norb, nbeta).

    This is the denominator QSCI's `max_dim` should be read against. A fixed
    max_dim means wildly different coverage across molecules — 170 determinants
    is the entire space for H4 (36) but 0.27% of H10's (63,504) — so the reward
    stops meaning the same thing on each molecule, which undermines any
    cross-molecule comparison. See Factory._resolve_max_dim and NOTES.md.
    """
    nalpha, nbeta = self.nelec
    # math.comb is exact integer arithmetic; it takes no `exact=` keyword
    # (that is scipy.special.comb's signature).
    return comb(self.norb, nalpha) * comb(self.norb, nbeta)
  
  def _build_geometry(self, geometry):
    if geometry.type == 'linear_chain':
      return make_linear_chain_geometry(geometry.atoms, geometry.bond_length)
    elif geometry.type == 'custom':
      return geometry.geometry
    else:
      raise ValueError(f"Invalid geometry type: {geometry.type}")

  def _get_active_indices(self):
    ncore = (self.mol.nelectron - sum(self.nelec)) // 2
    active_indices = list(range(ncore, ncore + self.norb))
    assert int(sum(self.hf.mo_occ[active_indices])) == sum(self.nelec), "Electron count in active indices does not match nelec."
    return active_indices

  def _build_cas_hamiltonian(self):
    mo = self.hf.mo_coeff
    h1_cas, e_core = self.mc.get_h1cas(mo)
    h2_cas = self.mc.get_h2cas(mo)
    h2_cas = ao2mo.restore(1, h2_cas, self.norb)
    return Hamiltonian(h1=h1_cas, h2=h2_cas, e_core=e_core)

  def compute_casci(self):
    cache_path = self._cache_dir / f"{self._cache_key}_casci.npz"
    if cache_path.exists():
      with np.load(cache_path, allow_pickle=False) as data:
        return data["energy"]

    if self.symmetry:
      e_fci = self._casci_target_state()
      self._save_cache(cache_path, energy=e_fci)
      return e_fci

    e_fci, _ = self.mc.fcisolver.kernel(
      self.cas_hamiltonian.h1,
      self.cas_hamiltonian.h2,
      self.norb,
      self.nelec,
      ecore=self.cas_hamiltonian.e_core,
    )
    self._save_cache(cache_path, energy=e_fci)
    return e_fci

  # CLAUDE
  def _casci_target_state(self, nroots: int = 3, s_tol: float = 1e-3) -> float:
    """
    Energy of the lowest state with the target spin inside the HF irrep.

    The direct fcisolver.kernel(h1, h2, ...) call above fails on a symmetric
    molecule (it is never given the orbital symmetries). mc.kernel() passes them
    itself; wfnsym restricts the solver to the HF determinant's irrep, and nroots
    > 1 because the lowest state of that irrep can still have the wrong spin. On
    all 22 smallmol geometries the lowest state in the HF irrep IS the singlet
    (docs/symmetry_and_spin_target.md), so root 0 is expected; the S^2 check
    makes that an assertion instead of an assumption.
    """
    self.mc.fcisolver.wfnsym = self.target_irrep
    self.mc.fcisolver.nroots = nroots
    self.mc.verbose = 0
    e_roots, _, ci_roots, _, _ = self.mc.kernel(self.hf.mo_coeff)
    e_roots = np.atleast_1d(e_roots)
    if not isinstance(ci_roots, (list, tuple)):
      ci_roots = [ci_roots]
    target = self.target_spin_s * (self.target_spin_s + 1)
    for e, ci in zip(e_roots, ci_roots):
      ss, _ = self.mc.fcisolver.spin_square(ci, self.norb, self.nelec)
      if abs(ss - target) < s_tol:
        return float(e)
    raise RuntimeError(
      f"no root with S(S+1) = {target} among the {nroots} lowest states of irrep "
      f"{self.target_irrep}; raise nroots"
    )

  def compute_ccsd(self):
    cache_path = self._cache_dir / f"{self._cache_key}_ccsd.npz"
    if cache_path.exists():
      with np.load(cache_path, allow_pickle=False) as data:
        # CLAUDE: with symmetry the cache also stores the orbitals the amplitudes
        # belong to. Orbital SIGNS are arbitrary even then, and amplitudes from one
        # run's orbitals paired with another run's Hamiltonian would be silently
        # wrong (e.g. a cache written on one ABCI-Q node type, read on another).
        # On a mismatch, fall through and recompute.
        if not self.symmetry or (
          "mo_coeff" in data.files
          and data["mo_coeff"].shape == self.hf.mo_coeff.shape
          and np.allclose(data["mo_coeff"], self.hf.mo_coeff, atol=1e-6)
        ):
          self._ccsd_amplitude = {"t1": data["t1"], "t2": data["t2"]}
          return data["energy"]

    nmo = self.hf.mo_coeff.shape[1]
    active_set = set(self.active_indices)
    frozen_orbs = [i for i in range(nmo) if i not in active_set]
    mycc = cc.RCCSD(self.hf, frozen=frozen_orbs)
    mycc.verbose = 0
    if self.symmetry:
      # CLAUDE: symmetric runs refuse unconverged CCSD (Lukas, 2026-12-17: exclude
      # those geometries; CCSD is to be swapped out later anyway). At N2 2.50 the
      # diverging amplitudes even grow symmetry-forbidden components above the
      # screening threshold. 1,000 cycles, not PySCF's 50: CO 2.50 only needs more
      # cycles (same energy at 1,000), it is not divergent.
      mycc.max_cycle = 1000
    mycc.kernel()
    if self.symmetry and not mycc.converged:
      raise RuntimeError(
        "CCSD did not converge in 1,000 cycles; this geometry cannot be used with "
        "symmetry=True (the CCSD-screened pool would rest on unconverged amplitudes)"
      )
    e_tot = self.hf.e_tot + mycc.e_corr
    self._ccsd_amplitude = {"t1": mycc.t1, "t2": mycc.t2}
    extra = {"mo_coeff": self.hf.mo_coeff} if self.symmetry else {}   # CLAUDE
    self._save_cache(
      cache_path,
      energy=e_tot,
      t1=mycc.t1,
      t2=mycc.t2,
      **extra,
    )
    return e_tot
  

## geometry construction helper
def make_linear_chain_geometry(
    atoms: list[str],
    bond_length: float,
) -> list[list[str | list[float]]]:
    geometry = [[atoms[0], [0., 0., 0.]]]
    dist = 0.0
    for sym in atoms[1:]:
        dist += bond_length
        geometry.append([sym, [0., 0., dist]])
    return geometry
