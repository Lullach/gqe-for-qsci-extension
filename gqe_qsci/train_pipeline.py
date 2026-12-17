# ============================================================================ #
# Copyright (c) 2025 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
# Modifications Copyright (c) 2026 Ryota Kemmoku
# Modified from the original file in NVIDIA CUDA-QX.
# Changes made: add refinement post-processing and Weights & Biases logging.


import logging
import os

import torch
import numpy as np
from torch.utils.data import DataLoader
import random
import pytorch_lightning as pl

_log = logging.getLogger(__name__)

from gqe_qsci.gqe.buffer import ReplayBuffer, BufferDataset, buffer_collate_fn
from gqe_qsci.gqe.models.operator_scorer import OperatorScorer
from gqe_qsci.results_log import ResultsWriter
from gqe_qsci.qsci.schema import QSCISampleResult
from gqe_qsci.qsci.pipeline import as_scivector
from gqe_qsci.wandb_logger import Logger


class TrainPipeline(pl.LightningModule):
    # CLAUDE
    def __init__(self, factory, config):
        super().__init__()
        self.config = config
        self.factory = factory
        self.loss_fn = self.factory.create_loss_fn(config)
        self.scheduler = self.factory.create_temperature_scheduler(self.config)
        self.warmup_size = config.trainer.warmup_size
        self.ngates = config.ngates
        self.num_samples = config.trainer.num_samples
        self.buffer = ReplayBuffer(size=config.trainer.buffer_size)

        # best-so-far trackers are keyed by a "tracker key" — the molecule name
        # in multi-molecule mode, a fixed key otherwise — so energies from
        # different molecules (e.g. -7.9 vs -107 Ha) are never compared.
        self._best: dict[str, dict[str, QSCISampleResult | None]] = {}

        self.multi_molecule = config.get("molecule_set") is not None
        if self.multi_molecule:
            self._init_multi_molecule()
        else:
            self._init_single_molecule()

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #

    # CLAUDE
    def _init_single_molecule(self):
        self.qsci_pipeline = self.factory.create_qsci_pipeline(self.config)
        self.model = self.factory.create_model(self.config)
        self.metric_logger = self.factory.create_wandb_logger(self.config)
        self.current_bundle = None
        self.results_writer = self._make_results_writer()

    # CLAUDE
    def _init_multi_molecule(self):
        """
        Build one bundle per molecule, create the model ONCE from the first
        training bundle, and freeze feature-normalization stats over the whole
        training set (Phase 2 steps 4-5). Molecules are then swapped in per
        rollout group via _activate_bundle().
        """
        assert self.config.trainer.buffer_size == self.num_samples, (
            "multi-molecule training requires buffer_size == num_samples so the "
            "replay buffer never mixes molecules across rollout groups."
        )
        bundles = self.factory.create_molecule_bundles(self.config)
        self.bundles = bundles
        self.train_bundles = [b for b in bundles.values() if b.split == "train"]
        self.eval_bundles = [b for b in bundles.values() if b.split == "eval"]
        assert self.train_bundles, "molecule_set expanded to no training molecules"

        first = self.train_bundles[0]
        self.model = self.factory.create_model(self.config, op_pool=first.pool)

        # Step 5: global normalization over the pooled training set, so the same
        # physical operator/orbital lands at the same coordinates in every
        # molecule. Which table gets normalized depends on what the head scores.
        scorer = self._operator_scorer()
        encoder = self._orbital_encoder()
        if scorer is not None:
            train_feats = np.concatenate(
                [b.operator_features for b in self.train_bundles], axis=0
            )
            scorer.set_normalization(
                train_feats.mean(axis=0, keepdims=True),
                train_feats.std(axis=0, keepdims=True),
            )
            n_normed = train_feats.shape[0]
        elif encoder is not None:
            # Pointer policy: there is no operator menu to normalize, only the
            # orbital table and its pairwise features.
            from gqe_qsci.gqe.models.pointer import build_orbital_inputs
            pairs = [build_orbital_inputs(b.pool) for b in self.train_bundles]
            encoder.set_normalization(
                np.concatenate([o for o, _ in pairs], axis=0),
                np.concatenate(
                    [p.reshape(-1, p.shape[-1]) for _, p in pairs], axis=0
                )[None, ...],
            )
            n_normed = sum(o.shape[0] for o, _ in pairs)
        else:
            raise ValueError(
                "molecule_set requires a feature-based model (e.g. "
                "model=dag_gnn_features or model=pointer_dag); the integer-ID "
                "head cannot transfer across molecules."
            )

        self._refs: dict[str, dict] = {}     # molecule name -> reference energies
        self.metric_logger = Logger(reference_energies=None)
        self.current_bundle = None
        self.results_writer = self._make_results_writer()
        self._rr = 0                         # round-robin pointer over train set
        _log.info(
            "Multi-molecule: %d train, %d eval; feature stats frozen over %d "
            "rows.",
            len(self.train_bundles), len(self.eval_bundles), n_normed,
        )

    # CLAUDE
    def _operator_scorer(self):
        """The model's single OperatorScorer (one instance even when wte/lm_head
        share it), or None for an integer-ID model."""
        scorers = [m for m in self.model.modules() if isinstance(m, OperatorScorer)]
        return scorers[0] if scorers else None

    # CLAUDE
    def _orbital_encoder(self):
        """The model's OrbitalEncoder, or None if it is not a pointer policy."""
        from gqe_qsci.gqe.models.pointer import OrbitalEncoder
        encs = [m for m in self.model.modules() if isinstance(m, OrbitalEncoder)]
        return encs[0] if encs else None

    # CLAUDE
    def _reference_energies(self, bundle):
        """Per-molecule reference energies, computed once and cached (disk-cached
        by molecule.py, so cheap on re-runs)."""
        if bundle.name in self._refs:
            return self._refs[bundle.name]
        refs = {}
        for key in self.config.reference_keys:
            if key == "hf_energy":
                refs[key] = bundle.molecule.hf.e_tot
            elif key == "R-CASCI":
                refs[key] = bundle.molecule.compute_casci()
            elif key == "R-CCSD":
                refs[key] = bundle.molecule.compute_ccsd()
        # compute_casci() returns a 0-d numpy array (loaded from the .npz cache);
        # cast to plain float so wandb custom charts (which reject ndarrays) and
        # arithmetic downstream both behave.
        refs = {k: (float(v) if v is not None else None) for k, v in refs.items()}
        self._refs[bundle.name] = refs
        return refs

    # CLAUDE
    def _activate_bundle(self, bundle):
        """Atomically point the whole pipeline at one molecule: swap the model's
        buffers, the QSCI pipeline, and the logger's reference energies."""
        if self.current_bundle is not None and self.current_bundle.name == bundle.name:
            return
        self.model.set_molecule(bundle)
        self.qsci_pipeline = bundle.qsci_pipeline
        self.metric_logger.reference_energies = self._reference_energies(bundle)
        self.current_bundle = bundle

    # CLAUDE
    def _next_train_bundle(self):
        b = self.train_bundles[self._rr % len(self.train_bundles)]
        self._rr += 1
        return b

    # CLAUDE
    @property
    def _tracker_key(self) -> str:
        return self.current_bundle.name if self.multi_molecule else "_single_"

    # CLAUDE
    def _make_results_writer(self) -> ResultsWriter:
        """Per-circuit CSV beside the run. See results_log.py for why."""
        target = getattr(self.config.model, "_target_", "") or ""
        return ResultsWriter(
            os.path.join(self.config.output, "results.csv"),
            exp_tag=str(self.config.exp_tag),
            model=target.rsplit(".", 1)[-1] or "unknown",
            seed=int(self.config.trainer.seed),
            n_params=sum(p.numel() for p in self.model.parameters()),
            # Not resuming => this run starts at epoch 0, so any existing
            # results.csv belongs to a different run and is rotated aside
            # rather than appended to (duplicate epoch numbers otherwise).
            fresh=not bool(self.config.trainer.get("load_checkpoint", False)),
        )

    # CLAUDE
    @property
    def _metric_prefix(self) -> str:
        """Namespace metrics by molecule so per-molecule curves stay separate."""
        return f"{self.current_bundle.name}/" if self.multi_molecule else ""

    # CLAUDE
    def on_fit_start(self):
        run = self.logger.experiment
        run.define_metric("epoch")
        run.define_metric("*", step_metric="epoch")
        self._apply_warm_start()
        while len(self.buffer) < self.warmup_size:
            if self.multi_molecule:
                self._activate_bundle(self._next_train_bundle())
            self.collect_rollout(log=False)
        super().on_fit_start()

    # CLAUDE
    def _apply_warm_start(self):
        """
        Optionally load model weights from a previous checkpoint before training
        begins, without restoring optimizer state or epoch counters.

        This is the classical analogue of consistency-model distillation: a
        trained absorbing-diffusion checkpoint can warm-start the single-shot
        model because both share the same _CircuitDiffusionBase architecture.
        Weights that don't exist in the target model (e.g. the 'alpha' schedule
        buffer present in the absorbing model but not in the single-shot model)
        are silently skipped via strict=False.

        Set  trainer.warm_start_checkpoint  in the experiment config to enable.
        The path should point to a PyTorch Lightning .ckpt file.
        """
        path = getattr(self.config.trainer, "warm_start_checkpoint", None)
        if not path:
            return
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"warm_start_checkpoint not found: {path}"
            )
        _log.info(f"Warm-starting model weights from {path}")
        ckpt = torch.load(path, map_location="cpu")

        # PL checkpoints store the full LightningModule state dict under
        # "state_dict" with keys prefixed "model." (e.g. "model.denoiser.…").
        full_sd = ckpt.get("state_dict", ckpt)
        model_sd = {
            k[len("model."):]: v
            for k, v in full_sd.items()
            if k.startswith("model.")
        }
        if not model_sd:
            _log.warning(
                "Warm-start: no 'model.*' keys found in checkpoint — "
                "trying to load the dict directly."
            )
            model_sd = full_sd

        missing, unexpected = self.model.load_state_dict(model_sd, strict=False)
        if missing:
            _log.info(
                f"Warm-start: {len(missing)} missing key(s) "
                f"(expected when architectures differ, e.g. 'alpha' buffer): "
                f"{missing}"
            )
        if unexpected:
            _log.warning(
                f"Warm-start: {len(unexpected)} unexpected key(s): {unexpected}"
            )
        _log.info("Warm-start complete.")

    # CLAUDE
    def on_train_epoch_start(self):
        if self.multi_molecule:
            self._activate_bundle(self._next_train_bundle())
        qsci_result = self.collect_rollout(log=True)

        best = self._best[self._tracker_key]
        p = self._metric_prefix
        log_inputs = [
            {"result": qsci_result, "prefix": f"{p}GQE-optimized"},
            {"result": best["sample"], "prefix": f"{p}GQE-optimized(best_so_far)"},
        ]
        if best["local"] is not None:
            log_inputs.append({"result": best["local"], "prefix": f"{p}Local-refined(best_so_far)"})
        if best["global"] is not None:
            log_inputs.append({"result": best["global"], "prefix": f"{p}Global-refined(best_so_far)"})
        self.metric_logger.log_result(self, log_inputs)
        self.results_writer.log(
            epoch=self.current_epoch,
            molecule=(self.current_bundle.name if self.multi_molecule else "target"),
            split="train",
            entries=[{**e, "stage": e["prefix"][len(p):]} for e in log_inputs],
            references=self.metric_logger.reference_energies,
        )
        super().on_train_epoch_start()
    
    # CLAUDE
    def on_train_epoch_end(self):
        if self.multi_molecule:
            eval_every = int(self.config.trainer.get("eval_every", 10))
            is_last = self.current_epoch >= (self.config.trainer.max_iters - 1)
            due = ((self.current_epoch + 1) % eval_every == 0) or is_last
            if due:
                if self.eval_bundles:
                    self._zeroshot_eval()
                self._log_dissociation_curve()
        super().on_train_epoch_end()

    # ------------------------------------------------------------------ #
    # Zero-shot evaluation on held-out molecules (Phase 2 step 6)
    # ------------------------------------------------------------------ #

    # CLAUDE
    @torch.no_grad()
    def _zeroshot_eval(self):
        """
        Generate + QSCI for each held-out (split=='eval') molecule with NO
        gradient update and NO buffer push — the generalization measurement.
        Runs in eval mode (dropout off) for a clean, deterministic-ish number.
        """
        was_training = self.model.training
        self.model.eval()
        beta = self.scheduler.get_inverse_temperature()
        for bundle in self.eval_bundles:
            self._activate_bundle(bundle)
            state = {
                "idx": torch.zeros(
                    (self.num_samples, 1), dtype=torch.long, device=self.device
                )
            }
            if hasattr(self.model, "sample_sequence"):
                state = self.model.sample_sequence(state, beta)
            else:
                for _ in range(self.ngates):
                    state = self.update_state(state, self.model.act(state, beta))

            qsci_result = self.qsci_pipeline.process(state)
            energies = torch.tensor(qsci_result.energies, device=self.device)
            self._update_bests(qsci_result, energies)   # keyed by eval-molecule name

            best = self._best[bundle.name]
            p = f"zeroshot/{bundle.name}/"
            log_inputs = [
                {"result": qsci_result, "prefix": f"{p}GQE-optimized"},
                {"result": best["sample"], "prefix": f"{p}GQE-optimized(best_so_far)"},
            ]
            if best["global"] is not None:
                log_inputs.append(
                    {"result": best["global"], "prefix": f"{p}Global-refined(best_so_far)"}
                )
            self.metric_logger.log_result(self, log_inputs)   # refs already the eval molecule's
            self.results_writer.log(
                epoch=self.current_epoch,
                molecule=bundle.name,
                split="eval",
                entries=[{**e, "stage": e["prefix"][len(p):]} for e in log_inputs],
                references=self.metric_logger.reference_energies,
            )
        if was_training:
            self.model.train()

    # CLAUDE
    def _log_dissociation_curve(self):
        """
        Summary charts vs scan coordinate (bond length), one point per molecule
        (train + zero-shot eval combined, ordered by bond length):

          summary/energy_vs_bond_length   absolute energy, policy vs CASCI/CCSD
          summary/error_vs_bond_length    |policy - CASCI| in mHa, split into
                                          train vs zero-shot series, with the
                                          1.6 mHa chemical-accuracy line
          summary/subspace_dim_vs_bond    QSCI subspace size vs geometry
          summary/energy_table            raw values for custom charts

        None is used to leave gaps in a series (e.g. a train-only point in the
        zero-shot series); wandb renders those as breaks.
        """
        rows = []
        for name, bundle in self.bundles.items():
            if bundle.x_value is None:
                continue
            best = self._best.get(name)
            if not best or best["global"] is None:
                continue
            g = best["global"]
            refs = self._reference_energies(bundle)
            sd = getattr(g, "subspace_dim", None)
            # Coerce every numeric to a plain Python scalar — wandb custom charts
            # reject numpy 0-d arrays / np.float64.
            rows.append({
                "x": float(bundle.x_value),
                "split": bundle.split,
                "energy": float(g.energy),
                "casci": refs.get("R-CASCI"),          # already float from _reference_energies
                "ccsd": refs.get("R-CCSD"),
                "subspace_dim": int(sd) if sd is not None else None,
            })
        if not rows:
            return
        rows.sort(key=lambda r: r["x"])

        def err_mha(r):   # |policy - CASCI| in milli-Hartree
            # CLAUDE: no abs(): it hid the negative errors that signalled a wrong
            # target. _check_variational now stops any run that would produce one.
            return (r["energy"] - r["casci"]) * 1000.0 if r["casci"] is not None else None

        # Everything logged in ONE run.log so it lands on a single step with epoch.
        payload = {"epoch": int(self.current_epoch)}

        # --- NO pre-rendered charts here ------------------------------------
        # This used to push wandb.plot.scatter panels and a wandb.Table. Those
        # become FIXED panels: they cannot be re-cut, re-axed or filtered, and
        # with 25 runs in an architecture comparison they bury the workspace.
        # The same rows now go to <output>/results.csv (results_log.py), one per
        # evaluated circuit rather than one per molecule, so any figure can be
        # made afterwards from richer data without resubmitting a job. See
        # hpc/plot_results.py. Only scalars go to W&B, which is what it is
        # actually good at: overlaying curves across runs.

        # --- scalar headline metrics (plain wandb line charts, x=epoch; these
        #     DO overlay across runs in the workspace — the model comparison) --
        train_errs = [err_mha(r) for r in rows if r["split"] == "train" and err_mha(r) is not None]
        eval_errs = [err_mha(r) for r in rows if r["split"] == "eval" and err_mha(r) is not None]
        if train_errs:
            payload["summary/train_mean_err_CASCI_mHa"] = float(np.mean(train_errs))
            payload["summary/train_min_err_CASCI_mHa"] = float(np.min(train_errs))
        if eval_errs:
            payload["summary/zeroshot_mean_err_CASCI_mHa"] = float(np.mean(eval_errs))
            payload["summary/zeroshot_max_err_CASCI_mHa"] = float(np.max(eval_errs))
        # generalization gap: how much worse the held-out geometries are
        if train_errs and eval_errs:
            payload["summary/generalization_gap_mHa"] = float(np.mean(eval_errs) - np.mean(train_errs))

        self.logger.experiment.log(payload)

    # CLAUDE
    def collect_rollout(self, log=False):
        state = {
            "idx": torch.zeros(
                (self.config.trainer.num_samples, 1),
                dtype=torch.long,
                device=self.device,
            )
        }
        with torch.no_grad():
            if hasattr(self.model, "sample_sequence"):
                state = self.model.sample_sequence(
                    state, self.scheduler.get_inverse_temperature()
                )
            else:
                for _ in range(self.ngates):
                    next_tokens = self.model.act(
                        state, self.scheduler.get_inverse_temperature()
                    )
                    state = self.update_state(state, next_tokens)

            qsci_result = self.qsci_pipeline.process(state)
            energies = torch.tensor(qsci_result.energies, device=self.device)

            # Trajectory record, if the model produced one. The absorbing
            # diffusion models write state["reveal_step"] (B, L) in
            # sample_sequence: the timestep at which each gate was committed.
            # Their log_prob scores exactly that path, so it must be carried
            # through the buffer to the training step. Models whose trajectory
            # is implicit in the gate sequence (GPT-2, single-shot, DAG GNN)
            # produce nothing here.
            traj = state.get("reveal_step")

            # log-probs under the behavior policy at rollout time
            lp_kwargs = {} if traj is None else {"reveal_step": traj}
            old_log_probs = self.model.log_prob(
                state["idx"], self.scheduler.get_inverse_temperature(), **lp_kwargs
            )

            traj_iter = traj if traj is not None else [None] * len(energies)
            for seq, energy, olp, tr in zip(state["idx"], energies, old_log_probs, traj_iter):
                self.buffer.push(
                    seq.detach().cpu(),
                    energy.detach().cpu(),
                    olp.detach().cpu(),
                    tr.detach().cpu() if tr is not None else None,
                )
            self._update_bests(qsci_result, energies)

        self.scheduler.update(energies=energies)
        return qsci_result

    # CLAUDE
    def _check_variational(self, qsci_result, energies, tol: float = 1e-6):
        """
        Stop the run if any QSCI energy lies below the CASCI reference.

        A subspace energy is variational: it can never go below the exact energy
        of the state it targets. Below the reference therefore means QSCI and the
        reference target DIFFERENT states (e.g. a triplet below the singlet, as on
        BeO 2.50 / BN / C2 before symmetry=True), and the run's numbers are
        meaningless. Lukas's call (2026-12-17): fail hard rather than spend HPC
        points on it. tol absorbs diagonalizer noise. `raise`, not `assert`, so it
        survives python -O. Skipped when R-CASCI is not among the references.
        """
        refs = self.metric_logger.reference_energies or {}
        e_ref = refs.get("R-CASCI")
        if e_ref is None:
            return
        found = [("sample", float(energies.min()))]
        if qsci_result.local_refined is not None:
            found.append(("local-refined", float(qsci_result.local_refined.energy)))
        if qsci_result.global_refined is not None:
            found.append(("global-refined", float(qsci_result.global_refined.energy)))
        for stage, e in found:
            if e < float(e_ref) - tol:
                where = self.current_bundle.name if self.multi_molecule else "target"
                raise RuntimeError(
                    f"{where}: {stage} QSCI energy {e:.8f} is "
                    f"{(float(e_ref) - e) * 1000:.3f} mHa below the CASCI reference "
                    f"{float(e_ref):.8f}. QSCI and the reference target different "
                    "states; the run is meaningless. Check molecule.symmetry."
                )

    # CLAUDE
    def _update_bests(self, qsci_result, energies):
        """Update the best-so-far trackers for the CURRENT molecule (keyed so
        molecules never compare energies against each other)."""
        self._check_variational(qsci_result, energies)
        best = self._best.setdefault(
            self._tracker_key, {"sample": None, "local": None, "global": None}
        )
        if best["sample"] is None or energies.min() < best["sample"].energy:
            best["sample"] = qsci_result.best_sample
        if best["local"] is None or qsci_result.local_refined.energy < best["local"].energy:
            best["local"] = qsci_result.local_refined
        if best["global"] is None or qsci_result.global_refined.energy < best["global"].energy:
            best["global"] = qsci_result.global_refined


    
    def training_step(self, batch, _):
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(self.device)

        # Replay the SAME trajectory the rollout sampled, so the GRPO ratio
        # exp(new - old) reflects only the weight update. None for models whose
        # trajectory is implicit in the gate sequence.
        batch_traj = batch.get("reveal_step")
        lp_kwargs = {} if batch_traj is None else {"reveal_step": batch_traj}

        # Entropy regularization coefficient (Fix 5). 0.0 disables it.
        entropy_coeff = getattr(self.config.trainer, "entropy_coeff", 0.0)

        if entropy_coeff > 0.0:
            full_log_probs, entropy = self.model.log_prob(
                batch["idx"], self.scheduler.get_inverse_temperature(),
                return_entropy=True, **lp_kwargs,
            )
        else:
            full_log_probs = self.model.log_prob(
                batch["idx"], self.scheduler.get_inverse_temperature(),
                **lp_kwargs,
            )
            entropy = None

        gate_seqs = batch["idx"][:, 1:]
        energies = batch["energy"]
        context = {
            "old_log_probs": batch["old_log_probs"],
            "energies": energies,
            "gate_seqs": gate_seqs,
        }
        loss = self.loss_fn(full_log_probs, context)

        if entropy_coeff > 0.0 and entropy is not None:
            entropy_mean = entropy.mean()
            self.log(
                "trainer/entropy", entropy_mean,
                on_step=True, on_epoch=True, prog_bar=False, logger=True,
            )
            # Subtract entropy bonus: encourages diversity, acts as regulariser
            loss = loss - entropy_coeff * entropy_mean

        self.log("trainer/loss", loss, on_step=True, on_epoch=True, prog_bar=False, logger=True)
        self.log(
            "trainer/inv_temperature",
            self.scheduler.get_inverse_temperature(),
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
        )
        return loss

    def update_state(self, state, next_token):
        state["idx"] = torch.cat((state["idx"], next_token.unsqueeze(1)), dim=1)
        return state

    def train_dataloader(self):
        return DataLoader(
            BufferDataset(self.buffer, self.config.trainer.step_per_epoch),
            batch_size=self.config.trainer.batch_size,
            shuffle=False,
            collate_fn=buffer_collate_fn,
        )

    def configure_optimizers(self):
        base_lr = self.config.trainer.optimizer.lr
        weight_decay = self.config.trainer.optimizer.weight_decay
        optimizer_class = getattr(torch.optim, self.config.trainer.optimizer.cls)
        optimizer = optimizer_class(
            self.model.parameters(), lr=base_lr, weight_decay=weight_decay
        )
        return {"optimizer": optimizer}

    # CLAUDE
    def on_save_checkpoint(self, checkpoint):
        extra = {
            "inverse_temperature": self.scheduler.get_inverse_temperature(),
            "best": self._best,
        }
        if not self.multi_molecule:
            scistate = self.qsci_pipeline.global_refined_scistates
            # CLAUDE: skip the key when there is no refinement state rather than
            # storing np.asarray(None), which is a 0-d OBJECT array. torch's
            # weights_only loader rejects object dtype, so writing it made the
            # checkpoint unresumable. The direct pipeline never refines, so this was
            # every one of its checkpoints. on_load_checkpoint already treats a
            # missing key as "nothing to restore".
            if scistate is not None:
                extra["global_refined_scistates"] = {
                    "coeffs": np.asarray(scistate),
                    "strs": getattr(scistate, "_strs", None),
                }
        else:
            # Per-molecule QSCI refinement state is not persisted, and the model
            # buffers are sized to whichever molecule is active at save time, so
            # resuming a shape-changed state_dict would mismatch. Multi-molecule
            # runs are expected to use trainer.load_checkpoint=false.
            _log.warning(
                "Multi-molecule checkpoint saves model weights + bests only; "
                "resume is not supported (use load_checkpoint=false)."
            )
        checkpoint["extra_info"] = extra
        self.buffer.save(f"{self.config.output}/buffer.pkl")

    # CLAUDE
    def on_load_checkpoint(self, checkpoint):
        extra_info = checkpoint.get("extra_info", {})
        if "inverse_temperature" in extra_info:
            self.scheduler.current_beta = extra_info["inverse_temperature"]
        if "best" in extra_info:
            self._best = extra_info["best"]
        elif "best_sample" in extra_info:   # legacy single-molecule checkpoint
            self._best["_single_"] = {
                "sample": extra_info.get("best_sample"),
                "local": extra_info.get("best_local_refined"),
                "global": extra_info.get("best_global_refined"),
            }
        if "global_refined_scistates" in extra_info and not self.multi_molecule:
            data = extra_info["global_refined_scistates"]
            coeffs = data["coeffs"]
            # CLAUDE: checkpoints written before 2026-10-30 stored
            # np.asarray(None) here whenever there was no refinement state, which
            # is a 0-d object array (see on_save_checkpoint). as_scivector turns
            # that into "int() argument must be ... not NoneType", so without this
            # guard no such checkpoint can be resumed. Treat it as absent.
            if coeffs is not None and getattr(coeffs, "dtype", None) != object:
                self.qsci_pipeline.global_refined_scistates = as_scivector(
                    coeffs, data["strs"]
                )
            else:
                _log.info("checkpoint carries no global refinement state; skipping")
        self.buffer.load(f"{self.config.output}/buffer.pkl")

    def set_seed(self, seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            # Ensure deterministic behavior
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
