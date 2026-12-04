"""Compute detached simulator targets for generated trajectory candidates.

Recorded traffic is non-reactive: these targets describe geometry against the
recorded future, not a new interactive simulation rollout.
"""
import numpy as np
import torch

from wote_mining.WoTE_simulator import evaluate_mining_candidates
from wote_mining.WoTE_mining_rank import route_alignment_targets


@torch.no_grad()
def decoded_metric_targets(batch, trajectories, reward_scheme, boundary_target_m,
                           include_route=False):
    """Evaluate each complete candidate bank; return targets and valid masks.

    Progress normalization depends on the whole bank, so candidates must not
    be split into independent chunks before calling this function.
    """
    if trajectories.ndim != 4 or trajectories.shape[-2:] != (8, 3):
        raise ValueError("trajectories must have shape [B,K,8,3]")
    candidates = trajectories.detach().float().cpu().numpy()
    target_rows, mask_rows, route_rows, route_masks = [], [], [], []
    def array(key, index):
        return batch[key][index].detach().cpu().numpy()

    for index, bank in enumerate(candidates):
        route = array("wote_route_xy", index)
        route = route[array("wote_route_mask", index).astype(bool)]
        tracks = {
            "boxes": array("wote_recorded_agent_boxes", index),
            "mask": array("wote_recorded_agent_mask", index),
            "recorded_ego": array("wote_recorded_ego", index),
            "recording_radius_m": float(array("wote_recording_radius_m", index)),
            "truncated": bool(array("wote_recorded_agent_truncated", index)),
        }
        result = evaluate_mining_candidates(
            bank, array("wote_current_road_full", index), route,
            recorded_tracks=tracks,
            augmentation_degrees=float(array("wote_augmentation_degrees", index)),
            reward_scheme=reward_scheme, boundary_target_m=boundary_target_m,
        )
        target_rows.append(result["metric_targets"])
        mask_rows.append(result["metric_valid"])
        if include_route:
            targets, valid = route_alignment_targets(result["route_evaluation"])
            route_rows.append(targets)
            route_masks.append(valid)
    arrays = [target_rows, mask_rows]
    if include_route:
        arrays.extend([route_rows, route_masks])
    return tuple(torch.as_tensor(np.stack(rows), device=trajectories.device,
                                  dtype=torch.float32) for rows in arrays)
