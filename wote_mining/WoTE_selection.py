"""Inference-only selection of the same full decoded candidate bank."""

import torch


SELECTION_SOURCES = ("reward", "score_head")


@torch.no_grad()
def select_deployment_trajectory(outputs, selection_source="reward"):
    """Select decoded trajectories without modifying generation or scoring.

    Scores and rewards must both describe the full candidate bank in its
    original anchor-ID order. Expert poses are never an input to selection.
    The class scores come from the existing, trained post-AdaLN score head.
    """
    if selection_source not in SELECTION_SOURCES:
        raise ValueError("selection source must be reward or score_head")
    trajectories = outputs["trajectories"]
    scores = outputs["scores"]
    rewards = outputs.get("final_rewards")
    if rewards is None:
        if selection_source != "score_head":
            raise ValueError("this planner has no reward head; use score_head")
        if trajectories.ndim != 4 or trajectories.shape[2:] != (8, 3) or scores.shape != trajectories.shape[:2]:
            raise ValueError("invalid decoded bank or class scores")
        if not torch.isfinite(scores).all() or not torch.isfinite(trajectories).all():
            raise ValueError("nonfinite trajectories or scores")
        index = scores.argmax(dim=1)
        rows = torch.arange(trajectories.shape[0], device=trajectories.device)
        return dict(selected_index=index, selected_anchor_index=index,
                    selected_trajectory=trajectories[rows, index], score_selected_index=index,
                    reward_selected_index=torch.full_like(index, -1),
                    selection_agreement=torch.zeros_like(index, dtype=torch.bool))
    if trajectories.ndim != 4 or trajectories.shape[2:] != (8, 3):
        raise ValueError("expected full decoded trajectories [B,K,8,3]")
    if trajectories.shape[1] < 1 or any(
            value.shape != trajectories.shape[:2] for value in (scores, rewards)):
        raise ValueError("scores and rewards must match the full decoded bank")
    if any(not torch.isfinite(value).all() for value in (trajectories, scores, rewards)):
        raise ValueError("nonfinite trajectories, class scores or rewards")
    score_index, reward_index = scores.argmax(dim=1), rewards.argmax(dim=1)
    index = score_index if selection_source == "score_head" else reward_index
    rows = torch.arange(trajectories.shape[0], device=trajectories.device)
    return {
        "selected_index": index,
        "selected_anchor_index": index,
        "selected_trajectory": trajectories[rows, index],
        "score_selected_index": score_index,
        "reward_selected_index": reward_index,
        "selection_agreement": score_index == reward_index,
    }
