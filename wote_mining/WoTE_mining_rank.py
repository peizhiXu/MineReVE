"""Route-alignment supervision/ranking without dense navigation inputs."""
import numpy as np
import torch
from torch.nn import functional as F

EVALUATOR_VERSION = "decoded_mining_route_aux_v1"
IMITATION_REWARD_WEIGHT = .1


@torch.no_grad()
def expert_imitation_log_targets(trajectories, future_poses):
    """Same detached 24-D pose-distance distribution as reward imitation CE.

    Expert future poses supervise training only. Deployment uses the learned
    imitation logits and never receives these targets.
    """
    if (trajectories.ndim != 4 or trajectories.shape[-2:] != (8, 3)
            or future_poses.shape != trajectories.shape[:1] + (8, 3)):
        raise ValueError('Expected candidate [B,K,8,3] and expert [B,8,3] poses')
    distances = torch.linalg.vector_norm(
        (trajectories.detach().float() - future_poses.detach().float()[:, None]).flatten(2), dim=-1)
    if not torch.isfinite(distances).all():
        raise ValueError('Nonfinite expert/candidate distance')
    return F.log_softmax(-distances, -1)


def ranking_targets(metric_targets, boundary_weight, imitation_log_targets, route_targets):
    # Finite safety barriers for geometric labels (NC/DAC can be exactly 0).
    values = metric_targets.detach().float()
    if imitation_log_targets.shape != values.shape[:2]:
        raise ValueError('Imitation and metric targets must have matching [B,K] shapes')
    return (IMITATION_REWARD_WEIGHT * imitation_log_targets.detach().float()
            + .5 * torch.log(values[..., 0].clamp_min(.01))
            + .5 * torch.log(values[..., 1].clamp_min(.01))
            + torch.log1p(values[..., 2])
            + float(boundary_weight) * values[..., 3]
            + .5 * route_targets.detach().float())


def mining_ranking_loss(outputs, boundary_weight, temperature=.2):
    """Listwise supervision of the same final scores used at deployment.

    Candidates with incomplete geometry/traffic coverage never become unsafe
    labels. Exclude them from BOTH teacher and student normalizations. With
    no relative preference (all targets identical), do not teach arbitrary ties.
    """
    scores = outputs["final_rewards"].float()
    teacher = ranking_targets(outputs["decoded_metric_targets"], boundary_weight,
                              outputs["ranking_imitation_log_targets"], outputs["route_alignment_targets"])
    valid = outputs["decoded_metric_valid"].bool().all(-1)
    valid &= outputs["route_alignment_valid"].bool()
    active = (valid.sum(-1) >= 2)
    maximum = teacher.masked_fill(~valid, -1e4).max(-1).values
    minimum = teacher.masked_fill(~valid, 1e4).min(-1).values
    active &= maximum - minimum > 1e-5
    if not bool(active.any()):
        return scores.sum() * 0.
    mask = valid[active]
    target = torch.softmax((teacher[active] / temperature).masked_fill(~mask, -1e4), -1)
    predicted = F.log_softmax((scores[active] / temperature).masked_fill(~mask, -1e4), -1)
    return -(target * predicted).sum(-1).mean()



def route_alignment_targets(evaluation, tolerance_m=2., decay_m=2.):
    """A tolerant navigation corridor, rather than exact centerline imitation.

    Penalize persistent/endpoint departures beyond a 2m corridor. This soft
    preference is subordinate to learned NC/DAC barriers in the total score.
    """
    maximum = np.asarray(evaluation["route_max_deviation_m"])
    endpoint = np.asarray(evaluation["route_endpoint_deviation_m"])
    score = .5 * (np.exp(-np.maximum(maximum - tolerance_m, 0.) / decay_m)
                  + np.exp(-np.maximum(endpoint - tolerance_m, 0.) / decay_m))
    return score.astype(np.float32), np.asarray(evaluation["route_valid"], dtype=np.float32)

