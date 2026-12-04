"""WoTE mining settings layered on the existing HD465 TransFuser settings."""

from pathlib import Path

from team_code_transfuser.config import GlobalConfig


class WoTEMiningConfig(GlobalConfig):
    # This overlay is a separate training/deployment protocol.
    wote_evaluator = "mining_route_aux"
    wote_evaluator_version = "decoded_mining_route_aux_v1"
    wote_ranking_loss_weight = 1.0
    wote_ranking_temperature = 0.2
    pred_len = 8  # 4 seconds at the dataset's 2 Hz recording rate
    wote_generation_conditioning = "residual"
    wote_boundary_learning = True
    # Cached candidate scores correspond to the unrotated 256 anchors. The
    # legacy TransFuser rotation augmentation changes the scene/trajectory
    # coordinate frame but cannot rotate those cached per-anchor labels.
    augment = False
    wote_future_poses = True
    wote_future_scene_targets = True
    wote_dense_routes_dir = str(
        Path(__file__).resolve().parent / "assets/routes"
    )
    # Cached simulator scores for the training frames.
    wote_metric_cache_dir = str(
        Path(__file__).resolve().parent / "assets/metric_cache"
    )
    num_traj_anchors = 256
    wote_hidden_dim = 256
    wote_reward_weights = (0.1, 0.5, 0.5, 1.0)
    # Four mining metrics with smooth v3 boundary labels; no dense navigation.
    wote_reward_scheme = "mining_boundary"
    wote_boundary_target_m = 0.6
    wote_boundary_reward_weight = 0.2  # bounded, soft preference (not a veto)
    # Source WoTE training defaults (configs/default.py).
    wote_num_future_map_candidates = 1
    wote_traj_offset_loss_weight = 1.0
    # Use winner-take-all regression with Top-K supervision disabled.
    wote_reward_topk_loss_weight = 0.0
    wote_reward_topk = 0
    wote_reward_topk_endpoint_max_m = 2.0
    wote_reward_topk_ade_max_m = 1.0
    wote_offset_imitation_loss_weight = 0.1
    wote_imitation_reward_loss_weight = 1.0
    wote_metric_reward_loss_weight = 1.0
    wote_current_map_loss_weight = 10.0
    wote_future_map_loss_weight = 0.1
    # The source defaults these auxiliary agent weights to zero unless an
    # experiment overrides them. Keep the head and losses available without
    # silently changing the paper's optimization objective.
    wote_agent_presence_loss_weight = 0.0
    wote_agent_box_loss_weight = 0.0
    wote_lr = 1e-4
    wote_min_lr = 1e-6
    wote_weight_decay = 1e-4
    wote_image_encoder_lr_multiplier = 0.1
    wote_warmup_epochs = 3
    wote_max_epochs = 100
