from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _masked_center(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mean = (values * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp_min(1)
    return (values - mean) * mask


def compute_losses(
    model,
    batch: dict[str, torch.Tensor],
    output: dict[str, torch.Tensor],
    lambda_long: float,
    lambda_short: float,
    lambda_prototype: float,
    prototype_short_cutoff: int,
) -> dict[str, torch.Tensor]:
    mask = batch["candidate_mask"].float()
    teachers = model.teacher(
        batch["sequences"], batch["candidates"], batch["candidate_mask"], batch["targets"]
    )
    log_prob = F.log_softmax(output["logits"], dim=-1)
    next_loss = -(teachers["next_target"] * log_prob).sum(-1).mean()

    long_pred = _masked_center(output["long_logits"], mask)
    long_target = _masked_center(teachers["slow_log"], mask)
    long_loss = F.smooth_l1_loss(long_pred, long_target, reduction="none")
    long_loss = (long_loss * mask).sum() / mask.sum().clamp_min(1)

    short_pred = _masked_center(output["short_logits"], mask)
    short_target = _masked_center(teachers["residual_log"], mask)
    short_loss = F.smooth_l1_loss(short_pred, short_target, reduction="none")
    short_loss = (short_loss * mask).sum() / mask.sum().clamp_min(1)

    prototype_loss = output["logits"].new_zeros(())
    if "mature_prototype_weights" in batch:
        active = batch["is_dense_user"].bool() & batch["full_lengths"].le(prototype_short_cutoff)
        if active.any():
            target = batch["mature_prototype_weights"][active]
            target = target / target.sum(-1, keepdim=True).clamp_min(1e-8)
            confidence = 1.0 + (
                (target * target.clamp_min(1e-8).log()).sum(-1) / math.log(target.shape[-1])
            )
            per_user = F.kl_div(
                output["prototype_weights"][active].clamp_min(1e-8).log(),
                target,
                reduction="none",
            ).sum(-1)
            prototype_loss = (confidence * per_user).sum() / confidence.sum().clamp_min(1e-8)

    total = next_loss + lambda_long * long_loss + lambda_short * short_loss
    total = total + lambda_prototype * prototype_loss
    return {
        "loss": total,
        "next": next_loss.detach(),
        "long": long_loss.detach(),
        "short": short_loss.detach(),
        "prototype": prototype_loss.detach(),
    }

