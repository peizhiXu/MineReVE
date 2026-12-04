"""Source-style core objectives for the mining WoTE model graph.

Reference: WoTE/navsim/agents/WoTE/WoTE_loss.py (Apache-2.0). This version
uses the local [B,K,8,3] trajectory convention and stable logits. The five
candidate metric labels are deliberately an optional *input*: this file does
not invent counterfactual mining scores from one recorded expert future.
"""

import math

import torch
from torch.nn import functional as F


@torch.no_grad()
def source_style_core_losses(outputs, future_poses, metric_targets=None,
                             metric_valid=None, imitation_trajectories=None):
    """WTA offset + soft imitation objectives and named candidate metric heads.

    ``metric_targets`` [B,K,M], if supplied, must be independently defined
    candidate-level values in [0,1]. ``metric_valid`` masks any unavailable
    candidate/metric labels. The function does not include map/agent losses;
    their matching and spatial masks live with those modules.
    """
    anchors = outputs["anchors"]
    offsets = outputs["offsets"]
    offset_logits = outputs["scores"]
    imitation_logits = outputs.get("imitation_logits")
    if anchors.ndim != 4 or anchors.shape[2:] != (8, 3):
        raise ValueError("anchors must have shape [B,K,8,3]")
    batch, count = anchors.shape[:2]
    if offsets.shape != anchors.shape or future_poses.shape != (batch, 8, 3):
        raise ValueError("offsets/future poses have incompatible shapes")
    if offset_logits.shape != (batch, count):
        raise ValueError("offset scores must have shape [B,K]")
    if imitation_logits is not None and imitation_logits.shape != (batch, count):
        raise ValueError("full candidate imitation logits must have shape [B,K]")

    # Match the source's Euclidean distance in flattened 24-D pose space.
    distances = torch.linalg.vector_norm(
        (anchors - future_poses[:, None]).reshape(batch, count, -1), dim=-1
    )
    winner = distances.argmin(dim=1)
    batch_index = torch.arange(batch, device=anchors.device)
    desired_offset = future_poses - anchors[batch_index, winner]
    predicted_offset = offsets[batch_index, winner]
    soft_target = torch.softmax(-distances.detach(), dim=-1)
    losses = {
        "loss_traj_offset": F.l1_loss(predicted_offset, desired_offset),
        "loss_offset_imitation": -(
            soft_target * F.log_softmax(offset_logits, dim=-1)
        ).sum(dim=-1).mean(),
        "matched_anchor": winner,
    }
    if imitation_trajectories is not None:
        if imitation_trajectories.shape != anchors.shape:
            raise ValueError("imitation trajectories must match anchors")
        imitation_distances = torch.linalg.vector_norm(
            (imitation_trajectories.detach() - future_poses[:, None]).reshape(batch, count, -1), dim=-1
        )
        soft_target = torch.softmax(-imitation_distances, dim=-1)
    if imitation_logits is not None:
        losses["loss_imitation_reward"] = -(
            soft_target * F.log_softmax(imitation_logits, dim=-1)
        ).sum(dim=-1).mean()

    if metric_targets is not None:
        if metric_targets.ndim != 3 or metric_targets.shape[:2] != (batch, count):
            raise ValueError("metric_targets must have shape [B,K,M]")
        if not torch.isfinite(metric_targets).all() or (
            (metric_targets < 0) | (metric_targets > 1)
        ).any():
            raise ValueError("metric_targets must be finite values in [0,1]")
        metric_logits = outputs["metric_logits"]
        if metric_logits.shape != metric_targets.shape:
            raise ValueError("metric logits/targets have incompatible shapes")
        target = metric_targets.to(device=metric_logits.device, dtype=metric_logits.dtype)
        elementwise = F.binary_cross_entropy_with_logits(
            metric_logits, target, reduction="none"
        )
        if metric_valid is None:
            # Source WoTE adds the five independently averaged metric losses.
            # Keeping the heads separate prevents a missing label in one head
            # from changing the effective weight of every other head.
            losses["loss_metric_reward"] = elementwise.mean(dim=(0, 1)).sum()
        else:
            if metric_valid.shape != metric_targets.shape:
                raise ValueError("metric_valid must match metric_targets [B,K,M]")
            valid = metric_valid.to(device=metric_logits.device, dtype=metric_logits.dtype)
            valid_count = valid.sum(dim=(0, 1))
            per_metric = (elementwise * valid).sum(dim=(0, 1)) / valid_count.clamp_min(1)
            losses["loss_metric_reward"] = (
                per_metric * (valid_count > 0).to(per_metric.dtype)
            ).sum()
    elif metric_valid is not None:
        raise ValueError("metric_valid requires metric_targets")
    return losses
