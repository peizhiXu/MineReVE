"""Explicit reward schemas; legacy checkpoints always keep their old meaning."""

import math


SOURCE_METRIC_NAMES = (
    "no_collision", "drivable_compliance", "ego_progress",
    "time_to_collision", "comfort",
)
BOUNDARY_METRIC_NAMES = SOURCE_METRIC_NAMES[:3] + ("road_boundary_margin",)
REWARD_SCHEMES = ("source", "mining_boundary")
BOUNDARY_LABEL_VERSION = "future_footprint_smooth_min_v3"
GENERATION_CONDITIONING = ("current", "future", "residual")


def metric_names_for_scheme(scheme):
    if scheme == "source":
        return SOURCE_METRIC_NAMES
    if scheme == "mining_boundary":
        return BOUNDARY_METRIC_NAMES
    raise ValueError("unknown reward scheme: %s" % scheme)


def validate_boundary_settings(target_m, weight):
    if not math.isfinite(float(target_m)) or target_m <= 0:
        raise ValueError("boundary target clearance must be finite and positive")
    if not math.isfinite(float(weight)) or weight < 0:
        raise ValueError("boundary reward weight must be finite and nonnegative")


def restore_reward_settings(config, saved_args, saved_config=None):
    """No scheme in an old checkpoint means source, never the CLI default."""
    experiment = (saved_config or {}).get("evaluator_settings", saved_args)
    version = experiment.get("evaluator_version")
    if version != "decoded_mining_route_aux_v1":
        raise ValueError("Use this isolated project only with decoded_mining_route_aux_v1 checkpoints")
    if float(experiment.get('imitation_reward_weight', .1)) != .1:
        raise ValueError('This protocol requires imitation reward weight 0.1')
    config.wote_evaluator_version = version
    config.wote_evaluator = experiment.get("evaluator", "mining_route_aux")
    if config.wote_evaluator != "mining_route_aux":
        raise ValueError("unknown evaluator in checkpoint")
    config.wote_ranking_loss_weight = float(experiment.get("ranking_loss_weight", 1.))
    config.wote_ranking_temperature = float(experiment.get("ranking_temperature", .2))
    config.wote_planner_mode = (saved_config or {}).get(
        "planner_mode", saved_args.get("planner_mode", "future_reward"))
    if config.wote_planner_mode != "future_reward":
        raise ValueError("unsupported planner mode: %s" % config.wote_planner_mode)
    config.wote_generation_conditioning = (saved_config or {}).get(
        "generation_conditioning", saved_args.get("generation_conditioning", "residual"))
    if config.wote_generation_conditioning != "residual":
        raise ValueError("unsupported generation conditioning: %s" % config.wote_generation_conditioning)
    config.wote_boundary_learning = bool((saved_config or {}).get(
        "boundary_learning", not saved_args.get("disable_boundary_learning", False)))
    saved = (saved_config or {}).get("reward_scheme_settings", {})
    config.wote_reward_scheme = saved.get("scheme", saved_args.get("reward_scheme", "source"))
    config.wote_boundary_target_m = float(saved.get(
        "boundary_target_m", saved_args.get("boundary_target_m", 0.6)))
    config.wote_boundary_reward_weight = float(saved.get(
        "boundary_reward_weight", saved_args.get("boundary_reward_weight", 0.2)))
    metric_names_for_scheme(config.wote_reward_scheme)
    validate_boundary_settings(config.wote_boundary_target_m, config.wote_boundary_reward_weight)
    if not config.wote_boundary_learning and config.wote_boundary_reward_weight != 0.0:
        raise ValueError("A model without boundary learning must have boundary scoring weight 0")
    if config.wote_reward_scheme == "mining_boundary":
        version = saved.get("label_version", saved_args.get("boundary_label_version"))
        if version != BOUNDARY_LABEL_VERSION:
            raise ValueError("boundary checkpoint label version mismatch: %r, expected %r" % (
                version, BOUNDARY_LABEL_VERSION))
    if config.wote_reward_scheme != "mining_boundary":
        raise ValueError("mining_route_aux requires mining_boundary")
    if int(experiment.get("world_passes", 2)) != 2:
        raise ValueError("This protocol requires two world-model passes")


def reward_settings(config):
    settings = dict(
        evaluator=getattr(config, "wote_evaluator", "mining_route_aux"),
        evaluator_version=getattr(config, "wote_evaluator_version", "decoded_mining_route_aux_v1"),
        scheme=getattr(config, "wote_reward_scheme", "source"),
        boundary_target_m=getattr(config, "wote_boundary_target_m", 0.6),
        boundary_reward_weight=getattr(config, "wote_boundary_reward_weight", 0.2),
    )
    if settings["scheme"] == "mining_boundary":
        settings["label_version"] = BOUNDARY_LABEL_VERSION
    return settings
