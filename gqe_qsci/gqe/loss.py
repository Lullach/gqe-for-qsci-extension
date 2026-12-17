# ============================================================================ #
# Copyright (c) 2025 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
# Modifications Copyright (c) 2026 Ryota Kemmoku
# Modified from the original file in NVIDIA CUDA-QX.
# Changes made: Delete "ExpLogitMatching" and "GFlowLogitMatching"
# and add abstract class "GroupRelativeLoss" and "GSPOLoss".


from abc import ABC, abstractmethod

import torch

class Loss(ABC):
    
    @abstractmethod
    def __call__(self, gate_logits, context) -> torch.Tensor:
        """Compute and return a scalar loss tensor."""

    def validate_context(self, context: dict) -> None:
        missing_keys = self.required_keys - set(context.keys())
        if missing_keys:
            raise ValueError(
                f"{self.__class__.__name__} requires context keys: {sorted(missing_keys)}, "
                f"but received: {sorted(context.keys())}"
            )

class GroupRelativeLoss(Loss):
    def __init__(self, clip_low: float = 0.2, clip_high: float = 0.28, clip_winner: bool = False):
        self.required_keys = {"gate_seqs", "energies", "old_log_probs"}
        self.clip_low = clip_low
        self.clip_high = clip_high
        self.clip_winner = clip_winner   # CLAUDE

    # CLAUDE: the winner term -log p(best) treated as a sample with advantage +1 and
    # clipped like the group term (Lukas, 2026-12-17). Once the best circuit has become
    # (1+clip_high) times more likely than at sampling time, its gradient stops, so
    # copying the winner is capped per epoch like learning from the ranking.
    # ratio: per-gate (GRPO) or per-sequence (GSPO) p_new / p_old of the winner.
    def clipped_winner_term(self, ratio):
        clipped = torch.clamp(ratio, 1. - self.clip_low, 1. + self.clip_high)
        return -torch.minimum(ratio, clipped).mean()

    
    @abstractmethod
    def __call__(self, gate_logits, context) -> torch.Tensor:
        pass

    def calc_advantage(self, energies):
        return (energies.mean() - energies) / (energies.std() + 1e-8)
    

class GRPOLoss(GroupRelativeLoss):
    """Generalized-RPO / clipped-PPO variant used in the original code."""
    def __init__(self, clip_low: float = 0.2, clip_high: float = 0.28, clip_winner: bool = False):   # CLAUDE
        super().__init__(clip_low, clip_high, clip_winner)

    def __call__(self, gate_logits, context):
        """
        Compute the loss for the given gate logits and context.
        Args:
            gate_logits (torch.Tensor): The logits for the generated gates. (batch, seq_len)
        """
        self.validate_context(context)
        current_log_probs = gate_logits

        # negative log likelihood loss
        win_id = torch.argmin(context["energies"])
        log_prob_mean_win = torch.mean(current_log_probs[win_id])
        loss = -log_prob_mean_win
        if self.clip_winner:   # CLAUDE
            loss = self.clipped_winner_term(
                torch.exp(current_log_probs[win_id] - context["old_log_probs"][win_id]))

        # If all the generated circuits are identical, we use the inverse log probability as the loss.
        if torch.std(context["energies"]) == 0:
            return loss   # CLAUDE: was -log_prob_mean_win (identical when clip_winner is off)

        advantages = self.calc_advantage(context["energies"])
        old_log_probs = context["old_log_probs"]
        ratio = torch.exp(current_log_probs - old_log_probs)
        clipped_ratio = torch.clamp(ratio, 1.-self.clip_low, 1.+self.clip_high)

        clipped = (clipped_ratio * advantages.unsqueeze(1)).mean()
        unclipped = (ratio * advantages.unsqueeze(1)).mean()
        loss -= torch.minimum(clipped, unclipped)
        return loss


class GSPOLoss(GroupRelativeLoss):
    def __init__(self, clip_low: float = 0.2, clip_high: float = 0.28, clip_winner: bool = False):   # CLAUDE
        super().__init__(clip_low, clip_high, clip_winner)

    def __call__(self, gate_logits, context):
        self.validate_context(context)
        current_token_log_probs = gate_logits
        current_seq_log_probs = current_token_log_probs.sum(dim=1)

        # negative log likelihood loss
        win_id = torch.argmin(context["energies"])
        log_prob_mean_win = torch.mean(current_token_log_probs[win_id])
        loss = -log_prob_mean_win
        if self.clip_winner:   # CLAUDE: sequence-level ratio, as in GSPO's group term
            seq_len = context["gate_seqs"].shape[1]
            old_win = context["old_log_probs"][win_id].sum()
            loss = self.clipped_winner_term(
                torch.exp((current_seq_log_probs[win_id] - old_win) / seq_len))

        # If all the generated circuits are identical, we use the inverse log probability as the loss.
        if torch.std(context["energies"]) == 0:
            return loss

        advantages = self.calc_advantage(context["energies"])
        sequence_length = context["gate_seqs"].shape[1]
        old_seq_log_probs = context["old_log_probs"].sum(dim=1)
        ratio = torch.exp((current_seq_log_probs - old_seq_log_probs) / sequence_length)
        clipped_ratio = torch.clamp(ratio, 1.-self.clip_low, 1.+self.clip_high)

        clipped = (clipped_ratio * advantages).mean()
        unclipped = (ratio * advantages).mean()
        loss -= torch.minimum(clipped, unclipped)
        return loss