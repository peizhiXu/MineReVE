"""Training graph for the HD465 WoTE adaptation.

The orchestration follows the authors' ``AgentLightningModule`` and
``WoTE_loss.py`` (Apache-2.0), but remains plain PyTorch so it fits this
TransFuser checkout without adding NAVSIM/Hydra/Lightning dependencies.
"""

import math
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import nn

from wote_mining.WoTE_loss import (
    source_style_core_losses,
)
from wote_mining.WoTE_model import METRIC_NAMES, current_semantic_map_loss
from wote_mining.WoTE_decoded_targets import decoded_metric_targets
from wote_mining.WoTE_mining_rank import (
    EVALUATOR_VERSION, IMITATION_REWARD_WEIGHT, mining_ranking_loss,
    ranking_targets, expert_imitation_log_targets,
)
from wote_mining.WoTE_reward_schema import (
    REWARD_SCHEMES, BOUNDARY_LABEL_VERSION, metric_names_for_scheme, validate_boundary_settings,
    reward_settings, restore_reward_settings,
)


class WoTEMiningTrainingModule(nn.Module):
    """Prepare mining batches and combine the source-style WoTE objectives."""

    def __init__(self, planner, config):
        super().__init__()
        self.planner = planner
        self.config = config
        if (not math.isfinite(config.wote_reward_topk_loss_weight)
                or config.wote_reward_topk_loss_weight < 0.0):
            raise ValueError("reward top-k loss weight must be finite and nonnegative")

    def _future_map_indices(self, future_poses):
        batch = future_poses.shape[0]
        count = self.planner.trajectory_head.anchors.shape[0]
        sampled = int(self.config.wote_num_future_map_candidates)
        if sampled < 1 or sampled > self.planner.world_model.candidate_chunk:
            raise ValueError(
                "wote_num_future_map_candidates must be between 1 and candidate_chunk"
            )
        if self.training:
            return torch.randint(count, (batch, sampled), device=future_poses.device)
        # Stable validation: supervise the nearest fixed anchor first, then
        # deterministic neighboring IDs if more than one map is requested.
        anchors = self.planner.trajectory_head.anchors.to(future_poses)
        distance = torch.linalg.vector_norm(
            (anchors[None] - future_poses[:, None]).flatten(2), dim=-1
        )
        nearest = distance.argmin(dim=1, keepdim=True)
        offsets = torch.arange(sampled, device=future_poses.device)[None]
        return (nearest + offsets) % count

    def forward(self, batch):
        rgb = batch["rgb"].float()
        lidar = batch["lidar"].float()
        if self.config.use_target_point_image:
            lidar = torch.cat((lidar, batch["target_point_image"].float()), dim=1)
        speed = batch["speed"].float().reshape(-1, 1)
        target_point = batch["target_point"].float()
        future_poses = batch["wote_future_poses"].float()
        future_map_indices = self._future_map_indices(future_poses)
        outputs = self.planner(
            rgb, lidar, speed, target_point,
            augmentation_degrees=batch["wote_augmentation_degrees"].float(),
            predict_future_map=True,
            future_map_candidate_indices=future_map_indices,
            # The second world pass evaluates decoded trajectories. Map
            # supervision still uses anchor_world inside the planner.
            use_fused_world=True,
        )
        labels = decoded_metric_targets(
            batch, outputs["trajectories"], self.config.wote_reward_scheme,
            self.config.wote_boundary_target_m, include_route=True,
        )
        outputs["decoded_metric_targets"], outputs["decoded_metric_valid"] = labels[:2]
        outputs["route_alignment_targets"], outputs["route_alignment_valid"] = labels[2:]
        outputs["ranking_imitation_log_targets"] = expert_imitation_log_targets(
            outputs["trajectories"], future_poses)
        return outputs

    def compute_losses(self, batch, outputs):
        core_outputs = outputs
        metric_targets = outputs["decoded_metric_targets"]
        metric_valid = outputs["decoded_metric_valid"]
        if not getattr(self.config, "wote_boundary_learning", True):
            # Reuse exactly the NC/DAC/EP labels from the same cache. The
            # fourth (margin) channel is not passed to any supervised loss.
            core_outputs = dict(outputs, metric_logits=outputs["metric_logits"][..., :3])
            metric_targets = metric_targets[..., :3]
            metric_valid = metric_valid[..., :3]
        core = source_style_core_losses(
            core_outputs,
            batch["wote_future_poses"].float(),
            metric_targets,
            metric_valid,
            imitation_trajectories=outputs["trajectories"],
        )
        core.pop("matched_anchor")
        raw = dict(core)
        route_bce = torch.nn.functional.binary_cross_entropy_with_logits(
            outputs["route_alignment_logits"].float(), outputs["route_alignment_targets"], reduction="none")
        route_valid = outputs["route_alignment_valid"]
        raw["loss_route_alignment"] = (route_bce * route_valid).sum() / route_valid.sum().clamp_min(1.)
        raw["loss_final_ranking"] = mining_ranking_loss(
            outputs, self.config.wote_boundary_reward_weight,
            temperature=self.config.wote_ranking_temperature)
        raw["loss_reward_topk_traj"] = outputs["scores"].sum() * 0.0
        raw["loss_current_map"] = current_semantic_map_loss(
            outputs["current_map_logits"],
            batch["wote_current_scene"].float(),
            batch["wote_current_valid"].float(),
        )
        raw.update(self.planner.current_agent_head.matching_loss(
            outputs,
            batch["wote_current_agent_boxes"].float(),
            batch["wote_current_agent_mask"],
        ))
        raw["loss_future_map"] = self.planner.world_model.future_map_loss(
            outputs,
            batch["wote_future_scene"].float(),
            batch["wote_future_valid"].float(),
            augmentation_degrees=batch["wote_augmentation_degrees"].float(),
        )
        weights = {
            "loss_route_alignment": 1.0,
            "loss_final_ranking": self.config.wote_ranking_loss_weight,
            "loss_traj_offset": self.config.wote_traj_offset_loss_weight,
            "loss_reward_topk_traj": self.config.wote_reward_topk_loss_weight,
            "loss_offset_imitation": self.config.wote_offset_imitation_loss_weight,
            "loss_imitation_reward": self.config.wote_imitation_reward_loss_weight,
            "loss_metric_reward": self.config.wote_metric_reward_loss_weight,
            "loss_current_map": self.config.wote_current_map_loss_weight,
            "loss_future_map": self.config.wote_future_map_loss_weight,
            "loss_current_agent_presence": self.config.wote_agent_presence_loss_weight,
            "loss_current_agent_box": self.config.wote_agent_box_loss_weight,
        }
        weighted = {}
        for name, value in raw.items():
            weighted[name] = value * float(weights[name])
        weighted["loss_total"] = sum(weighted.values())
        return weighted

    @torch.no_grad()
    def compute_diagnostics(self, batch, outputs):
        """Return detached training diagnostics which never enter loss_total."""
        logits = outputs["metric_logits"].float()
        metric_names = outputs.get("metric_names", METRIC_NAMES)
        targets = outputs["decoded_metric_targets"].to(logits).float()
        valid = outputs["decoded_metric_valid"].to(logits).float()
        if not getattr(self.config, "wote_boundary_learning", True):
            logits, targets, valid = logits[..., :3], targets[..., :3], valid[..., :3]
            metric_names = metric_names[:3]
        if logits.shape != targets.shape or logits.shape[-1] != len(metric_names):
            raise ValueError("metric diagnostic tensors have incompatible shapes")
        if valid.shape != targets.shape:
            raise ValueError("metric diagnostic validity has incompatible shape")

        probabilities = torch.sigmoid(logits)
        elementwise_bce = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        elementwise_mae = (probabilities - targets).abs()
        diagnostics = {}
        diagnostic_weights = {}
        for metric_index, metric_name in enumerate(metric_names):
            metric_valid = valid[..., metric_index]
            valid_count = metric_valid.sum()
            denominator = valid_count.clamp_min(1.0)
            prefix = "metric_%s" % metric_name
            diagnostics[prefix + "_bce"] = (
                elementwise_bce[..., metric_index] * metric_valid
            ).sum() / denominator
            diagnostics[prefix + "_mae"] = (
                elementwise_mae[..., metric_index] * metric_valid
            ).sum() / denominator
            diagnostics[prefix + "_pred_mean"] = (
                probabilities[..., metric_index] * metric_valid
            ).sum() / denominator
            diagnostics[prefix + "_target_mean"] = (
                targets[..., metric_index] * metric_valid
            ).sum() / denominator
            diagnostics[prefix + "_valid_fraction"] = metric_valid.mean()
            for suffix in ("_bce", "_mae", "_pred_mean", "_target_mean"):
                diagnostic_weights[prefix + suffix] = valid_count
            diagnostic_weights[prefix + "_valid_fraction"] = valid_count.new_tensor(
                metric_valid.numel()
            )
        if "road_boundary_margin" in metric_names:
            index = metric_names.index("road_boundary_margin")
            # Monitor genuine within-road discrimination, not just DAC fails.
            eligible = (valid[..., index] > 0) & (valid[..., 1] > 0) & (targets[..., 1] > 0.5)
            counts = eligible.sum(dim=1)
            mean = (targets[..., index] * eligible).sum(dim=1) / counts.clamp_min(1)
            variance = ((targets[..., index] - mean[:, None]).square() * eligible).sum(dim=1) / counts.clamp_min(1)
            usable = counts >= 2
            key = "boundary_compliant_candidate_target_std"
            diagnostics[key] = (variance.sqrt() * usable).sum() / usable.sum().clamp_min(1)
            diagnostic_weights[key] = usable.sum()

        future = batch["wote_future_poses"].to(outputs["trajectories"]).float()
        anchors = outputs["anchors"]
        batch_size, candidate_count = anchors.shape[:2]
        if future.shape != (batch_size, 8, 3):
            raise ValueError("future pose diagnostics require shape [B,8,3]")
        nearest = torch.linalg.vector_norm(
            (anchors - future[:, None]).reshape(batch_size, candidate_count, -1),
            dim=-1,
        ).argmin(dim=1)
        batch_index = torch.arange(batch_size, device=anchors.device)
        matched_trajectory = outputs["trajectories"][batch_index, nearest]

        # During training the reward labels correspond to fixed anchors. Use
        # the selected anchor ID to inspect the fused trajectory that would be
        # passed to world model 2 during online inference.
        selected_index = outputs["selected_index"]
        selected_trajectory = outputs["trajectories"][batch_index, selected_index]
        for prefix, trajectory in (
            ("traj_matched", matched_trajectory),
            ("traj_selected", selected_trajectory),
        ):
            displacement = torch.linalg.vector_norm(
                trajectory[..., :2] - future[..., :2], dim=-1
            )
            diagnostics[prefix + "_ade_m"] = displacement.mean()
            diagnostics[prefix + "_fde_m"] = displacement[:, -1].mean()
            diagnostic_weights[prefix + "_ade_m"] = future.new_tensor(batch_size)
            diagnostic_weights[prefix + "_fde_m"] = future.new_tensor(batch_size)
        for name in (
            "future_delta_magnitude",
            "future_scale_magnitude",
            "future_shift_magnitude",
            "future_gate_magnitude",
            "future_residual_magnitude",
        ):
            magnitude = outputs.get(name)
            if magnitude is not None:
                if magnitude.shape != anchors.shape[:2]:
                    raise ValueError("future modulation diagnostic has invalid shape")
                diagnostics[name] = magnitude.mean()
                diagnostic_weights[name] = future.new_tensor(magnitude.numel())
        candidate_std = outputs.get("future_delta_candidate_std")
        if candidate_std is not None:
            if candidate_std.shape != (batch_size,):
                raise ValueError(
                    "future candidate delta diagnostic has invalid shape"
                )
            diagnostics["future_delta_candidate_std"] = candidate_std.mean()
            diagnostic_weights["future_delta_candidate_std"] = future.new_tensor(
                candidate_std.numel()
            )
        if self.config.wote_evaluator == "mining_route_aux":
            eligible = outputs["decoded_metric_valid"].bool().all(-1)
            eligible &= outputs["route_alignment_valid"].bool()
            teacher = ranking_targets(outputs["decoded_metric_targets"],
                                      self.config.wote_boundary_reward_weight,
                                      outputs["ranking_imitation_log_targets"],
                                      outputs["route_alignment_targets"])
            rows = torch.arange(teacher.shape[0], device=teacher.device)
            selected = outputs["selected_index"]
            known = eligible[rows, selected] & eligible.any(-1)
            gap = teacher.masked_fill(~eligible, -1e4).max(-1).values - teacher[rows, selected]
            diagnostics["ranking_selected_regret"] = (gap * known).sum() / known.sum().clamp_min(1)
            diagnostic_weights["ranking_selected_regret"] = known.sum()
            diagnostics["ranking_valid_fraction"] = eligible.float().mean()
            diagnostic_weights["ranking_valid_fraction"] = eligible.new_tensor(eligible.numel(), dtype=torch.float32)
        return diagnostics, diagnostic_weights


def build_optimizer(module, config):
    """AdamW with the source WoTE 0.1x image-encoder learning rate."""
    image_parameters = []
    other_parameters = []
    for name, parameter in module.named_parameters():
        if not parameter.requires_grad:
            continue
        if "planner.backbone.image_encoder" in name:
            image_parameters.append(parameter)
        else:
            other_parameters.append(parameter)
    return torch.optim.AdamW(
        [
            {"params": other_parameters, "lr_scale": 1.0},
            {
                "params": image_parameters,
                "lr_scale": float(config.wote_image_encoder_lr_multiplier),
            },
        ],
        lr=float(config.wote_lr),
        weight_decay=float(config.wote_weight_decay),
    )


def set_warmup_cosine_lr(optimizer, epoch, config):
    """Set the source WoTE epoch-level warmup/cosine schedule."""
    warmup = int(config.wote_warmup_epochs)
    epochs = int(config.wote_max_epochs)
    base = float(config.wote_lr)
    minimum = float(config.wote_min_lr)
    if epoch < warmup:
        lr = base * float(epoch + 1) / max(warmup, 1)
    else:
        progress = float(epoch - warmup) / max(epochs - warmup, 1)
        progress = min(max(progress, 0.0), 1.0)
        lr = minimum + 0.5 * (base - minimum) * (
            1.0 + math.cos(math.pi * progress)
        )
    for group in optimizer.param_groups:
        group["lr"] = lr * float(group.get("lr_scale", 1.0))
    return lr

# Command-line training entry point. The HD465 TransFuser baseline remains
# unchanged; this entry supports one GPU directly and multi-GPU via torchrun.

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TEAM_CODE = ROOT / "team_code_transfuser"
if str(TEAM_CODE) not in sys.path:
    sys.path.insert(0, str(TEAM_CODE))

from team_code_transfuser.data import CARLA_Data
from team_code_transfuser.transfuser import TransfuserBackbone
from wote_mining.WoTE_config import WoTEMiningConfig
from wote_mining.WoTE_model import WoTEMiningPlanner


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train WoTE adapted to the HD465 mining TransFuser dataset"
    )
    parser.add_argument(
        "--root-dir", required=True,
        help=("HD465 raw dataset root, or a prepared root containing "
              "train/ and val/"),
    )
    parser.add_argument(
        "--anchors", default=str(
            ROOT / "wote_mining/assets/anchors/trajectory_anchors_256.npy"
        ),
    )
    parser.add_argument("--output-dir", default=str(ROOT / "log/wote-mining"))
    parser.add_argument("--evaluator", choices=("mining_route_aux",), default="mining_route_aux")
    parser.add_argument("--ranking-loss-weight", type=float, default=1.0)
    parser.add_argument("--ranking-temperature", type=float, default=.2)
    parser.set_defaults(planner_mode="future_reward")
    parser.set_defaults(generation_conditioning="residual")
    parser.set_defaults(disable_boundary_learning=False)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--image-architecture", default="regnety_032")
    parser.add_argument("--lidar-architecture", default="regnety_032")
    parser.add_argument("--transformer-layers", type=int, default=4)
    parser.add_argument("--use-velocity", action="store_true")
    parser.add_argument("--no-target-point-image", action="store_true")
    parser.add_argument("--future-map-candidates", type=int, default=1)
    parser.add_argument("--reward-scheme", choices=REWARD_SCHEMES, default=WoTEMiningConfig.wote_reward_scheme)
    parser.add_argument("--boundary-target-m", type=float, default=0.6,
                        help="half-score clearance in meters; must match smooth v3 cache manifest")
    parser.add_argument("--boundary-reward-weight", type=float, default=0.2,
                        help="bounded soft boundary bonus; 0 disables its selection effect")
    parser.add_argument("--metric-cache-dir", default=None,
                        help="cache root containing train/val manifests for this reward scheme")
    parser.set_defaults(
        reward_topk=0, reward_topk_loss_weight=0.0,
        reward_topk_ade_max_m=1.0, reward_topk_endpoint_max_m=2.0,
    )
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument(
        "--save-every", type=int, default=5,
        help=("save a numbered checkpoint every N epochs and at the final "
              "epoch; 0 disables periodic numbered checkpoints"),
    )
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument(
        "--tensorboard", action="store_true",
        help="write all train/validation metrics for TensorBoard",
    )
    parser.add_argument(
        "--tensorboard-dir", default=None,
        help="TensorBoard log directory (default: OUTPUT_DIR/tensorboard)",
    )
    parser.add_argument(
        "--amp", action="store_true", help="enable CUDA automatic mixed precision"
    )
    return parser.parse_args()


def seed_everything(seed, rank=0):
    value = int(seed) + int(rank)
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def seed_worker(worker_id):
    value = torch.initial_seed() % (2 ** 32)
    random.seed(value)
    np.random.seed(value)


def distributed_context():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("multi-process WoTE training requires CUDA/NCCL")
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
    device = torch.device(
        "cuda:%d" % local_rank if torch.cuda.is_available() else "cpu"
    )
    return distributed, rank, local_rank, world_size, device


def route_dirs_from_manifest(raw_root, manifest_path):
    """Resolve one cache split against raw data without copying the data."""
    raw_root = Path(raw_root)
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    requested = set(manifest["routes"])
    resolved = {}
    for lidar_dir in raw_root.rglob("lidar"):
        route_dir = lidar_dir.parent
        if route_dir.name in requested:
            if route_dir.name in resolved:
                raise ValueError("duplicate raw route name: %s" % route_dir.name)
            resolved[route_dir.name] = route_dir
    missing = sorted(requested.difference(resolved))
    if missing:
        raise FileNotFoundError(
            "%d manifest routes are missing below %s; first: %s"
            % (len(missing), raw_root, missing[0])
        )
    return [str(resolved[name]) for name in sorted(requested)]


def move_batch(batch, device):
    return {
        key: value.to(device, non_blocking=True)
        if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def validate_reward_cache(config, anchors_path):
    """Reject mismatched labels before model construction/pretrained download."""
    expected_names = metric_names_for_scheme(config.wote_reward_scheme)
    anchors_hash = hashlib.sha256(Path(anchors_path).read_bytes()).hexdigest()
    for split in ("train", "val"):
        path = Path(config.wote_metric_cache_dir) / split / "manifest.json"
        if not path.is_file():
            raise FileNotFoundError("reward cache missing: %s; generate train/val labels for --reward-scheme %s first" % (path, config.wote_reward_scheme))
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if tuple(manifest["metric_names"]) != expected_names:
            raise ValueError("reward cache schema mismatch: %s" % path)
        if manifest.get("anchors_sha256") != anchors_hash:
            raise ValueError("reward cache anchors differ from training anchors: %s" % path)
        if config.wote_reward_scheme == "mining_boundary":
            settings = manifest.get("boundary_label_settings", {})
            if not manifest.get("boundary_cache_conversion_complete", False):
                raise ValueError("smooth cache conversion is incomplete: %s" % path)
            if settings.get("transform") != "d/(d+scale_m)":
                raise ValueError("smooth boundary transform mismatch: %s" % path)
            if (settings.get("version") != BOUNDARY_LABEL_VERSION
                    or settings.get("target_m") != config.wote_boundary_target_m):
                raise ValueError("boundary cache definition/threshold mismatch: %s" % path)


def reduce_loss_sums(loss_sums, batches, device, distributed):
    names = sorted(loss_sums)
    values = torch.tensor(
        [loss_sums[name] for name in names] + [float(batches)],
        dtype=torch.float64, device=device,
    )
    if distributed:
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
    denominator = max(values[-1].item(), 1.0)
    return {name: values[index].item() / denominator for index, name in enumerate(names)}


def reduce_weighted_sums(value_sums, weight_sums, device, distributed):
    """Reduce detached diagnostic numerators and denominators across ranks."""
    names = sorted(value_sums)
    if set(names) != set(weight_sums):
        raise ValueError("diagnostic values and weights must have the same names")
    values = torch.tensor(
        [value_sums[name] for name in names]
        + [weight_sums[name] for name in names],
        dtype=torch.float64, device=device,
    )
    if distributed:
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
    split = len(names)
    result = {}
    for index, name in enumerate(names):
        denominator = values[split + index].item()
        result[name] = (
            values[index].item() / denominator if denominator > 0.0 else 0.0
        )
    return result


def require_finite_tensors(tensors, context, distributed=False):
    """Stop all ranks together before invalid predictions reach matching.

    Inspect detached values only; this check does not change the training graph.
    """
    names = sorted(tensors)
    if not names:
        return
    flags = torch.stack([
        (~torch.isfinite(tensors[name].detach()).all()).to(torch.int32)
        for name in names
    ])
    if distributed:
        dist.all_reduce(flags, op=dist.ReduceOp.MAX)
    invalid = [name for name, flag in zip(names, flags.cpu().tolist()) if flag]
    if invalid:
        raise FloatingPointError(
            "%s: non-finite tensors on at least one rank: %s"
            % (context, ", ".join(invalid))
        )


def run_epoch(model, loader, optimizer, scaler, device, config, epoch,
              training, distributed, rank, max_batches, grad_clip):
    model.train(training)
    loss_sums = {}
    diagnostic_sums = {}
    diagnostic_weight_sums = {}
    batches = 0
    progress_total = (
        min(len(loader), max_batches) if max_batches else len(loader)
    )
    iterator = tqdm(
        loader, total=progress_total, disable=rank != 0,
        desc=("train" if training else "val"),
    )
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for batch_index, batch in enumerate(iterator):
            if max_batches and batch_index >= max_batches:
                break
            batch = move_batch(batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(
                enabled=bool(config.wote_amp and device.type == "cuda")
            ):
                outputs = model(batch)
                numeric_context = "epoch=%d phase=%s batch=%d" % (
                    epoch + 1, "train" if training else "val", batch_index + 1,
                )
                probe_names = (
                    "bev_tokens", "current_agent_boxes_pred", "current_agent_logits",
                    "future_delta_features", "future_scale_magnitude",
                    "future_shift_magnitude", "future_gate_magnitude",
                    "future_residual_magnitude", "offsets", "scores",
                    "imitation_logits", "metric_logits", "current_map_logits",
                    "future_map_logits",
                )
                probes = {name: outputs[name] for name in probe_names if name in outputs}
                probes["target_current_agent_boxes"] = batch["wote_current_agent_boxes"]
                require_finite_tensors(probes, numeric_context + " forward", distributed)
                module = model.module if isinstance(model, DistributedDataParallel) else model
                losses = module.compute_losses(batch, outputs)
                require_finite_tensors(losses, numeric_context + " loss", distributed)
                total = losses["loss_total"]
            diagnostics, diagnostic_weights = module.compute_diagnostics(batch, outputs)
            if training:
                scaler.scale(total).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            batches += 1
            if set(losses).intersection(diagnostics):
                raise RuntimeError("loss and diagnostic names must be disjoint")
            for name, value in losses.items():
                loss_sums[name] = loss_sums.get(name, 0.0) + float(value.detach())
            for name, value in diagnostics.items():
                weight = float(diagnostic_weights[name].detach())
                diagnostic_sums[name] = diagnostic_sums.get(name, 0.0) + (
                    float(value.detach()) * weight
                )
                diagnostic_weight_sums[name] = (
                    diagnostic_weight_sums.get(name, 0.0) + weight
                )
            if rank == 0:
                iterator.set_postfix(
                    loss="%.4f" % float(total.detach()),
                    selected_ADE="%.2fm" % float(
                        diagnostics["traj_selected_ade_m"].detach()
                    ),
                )
    epoch_results = reduce_loss_sums(
        loss_sums, batches, device, distributed
    )
    epoch_results.update(reduce_weighted_sums(
        diagnostic_sums, diagnostic_weight_sums, device, distributed
    ))
    return epoch_results


def save_checkpoint(path, model, optimizer, scaler, epoch, args, config,
                    best_val_loss):
    module = model.module if isinstance(model, DistributedDataParallel) else model
    torch.save({
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "model": module.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "args": vars(args),
        "config": {
            "evaluator_settings": {
                "evaluator": config.wote_evaluator,
                "evaluator_version": EVALUATOR_VERSION,
                "world_passes": 2,
                "reward_target_source": "decoded_trajectories",
                "ranking_loss_weight": config.wote_ranking_loss_weight,
                "ranking_temperature": config.wote_ranking_temperature,
                "imitation_reward_weight": IMITATION_REWARD_WEIGHT,
            },
            "planner_mode": getattr(config, "wote_planner_mode", "future_reward"),
            "generation_conditioning": getattr(config, "wote_generation_conditioning", "residual"),
            "boundary_learning": getattr(config, "wote_boundary_learning", True),
            "reward_weights": tuple(config.wote_reward_weights),
            "reward_scheme_settings": reward_settings(config),
            "metric_names": ([] if getattr(config, "wote_planner_mode", "future_reward") == "residual_classifier"
                             else metric_names_for_scheme(getattr(config, "wote_reward_scheme", "source"))),
            "supervised_metric_names": ([] if getattr(config, "wote_planner_mode", "future_reward") == "residual_classifier"
                else (metric_names_for_scheme(getattr(config, "wote_reward_scheme", "source"))
                    if getattr(config, "wote_boundary_learning", True)
                    else metric_names_for_scheme(config.wote_reward_scheme)[:3])),
            "loss_weights": {
                name: getattr(config, name) for name in (
                    "wote_traj_offset_loss_weight",
                    "wote_reward_topk_loss_weight",
                    "wote_offset_imitation_loss_weight",
                    "wote_imitation_reward_loss_weight",
                    "wote_metric_reward_loss_weight",
                    "wote_current_map_loss_weight",
                    "wote_future_map_loss_weight",
                    "wote_agent_presence_loss_weight",
                    "wote_agent_box_loss_weight",
                )
            },
            "reward_topk_supervision": {
                "topk": config.wote_reward_topk,
                "ade_max_m": config.wote_reward_topk_ade_max_m,
                "endpoint_max_m": config.wote_reward_topk_endpoint_max_m,
            },
        },
    }, path)


def reward_topk_supervision_signature(loss_weight, topk, ade_max_m, endpoint_max_m):
    """Compare loss definitions on resume, treating either off switch alike."""
    if loss_weight == 0.0 or topk == 0:
        return None
    return (float(loss_weight), int(topk), float(ade_max_m), float(endpoint_max_m))


def write_tensorboard_epoch(writer, epoch, learning_rate, train_metrics,
                            val_metrics=None):
    """Write one compact epoch record while retaining every scalar metric."""
    step = int(epoch) + 1
    writer.add_scalar("optimizer/learning_rate", float(learning_rate), step)
    for name, value in train_metrics.items():
        writer.add_scalar("train/%s" % name, float(value), step)
    if val_metrics is not None:
        for name, value in val_metrics.items():
            writer.add_scalar("val/%s" % name, float(value), step)
    writer.flush()


def backfill_tensorboard(writer, metrics_path, before_epoch):
    """Import completed JSONL epochs when TensorBoard is enabled on resume."""
    if not metrics_path.is_file():
        return
    with metrics_path.open("r") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            epoch = int(record["epoch"])
            if epoch >= before_epoch:
                continue
            write_tensorboard_epoch(
                writer, epoch, record["lr"], record["train"], record.get("val")
            )


def main():
    args = parse_args()
    if getattr(args, "disable_boundary_learning", False):
        if args.reward_scheme != "mining_boundary" or args.planner_mode != "future_reward":
            raise ValueError("--disable-boundary-learning requires mining_boundary and future_reward")
        args.boundary_reward_weight = 0.0
    if args.reward_scheme == "mining_boundary":
        args.boundary_label_version = BOUNDARY_LABEL_VERSION
    validate_boundary_settings(args.boundary_target_m, args.boundary_reward_weight)
    if args.save_every < 0:
        raise ValueError("--save-every must be non-negative")
    if not 0 <= args.reward_topk < WoTEMiningConfig.num_traj_anchors:
        raise ValueError("--reward-topk must be between 0 and anchor count - 1")
    if (not math.isfinite(args.reward_topk_loss_weight)
            or args.reward_topk_loss_weight < 0.0):
        raise ValueError("--reward-topk-loss-weight must be finite and nonnegative")
    if any(not math.isfinite(value) or value <= 0.0 for value in (
            args.reward_topk_ade_max_m, args.reward_topk_endpoint_max_m)):
        raise ValueError("reward top-k distance thresholds must be finite and positive")
    if args.planner_mode != "future_reward" or args.disable_boundary_learning:
        raise ValueError("This experiment requires learned mining boundary evaluation")
    if args.reward_scheme != "mining_boundary":
        raise ValueError("mining_route_aux requires --reward-scheme mining_boundary")
    if args.reward_topk != 0 or args.reward_topk_loss_weight != 0.:
        raise ValueError("This experiment requires Top-K disabled")
    if (not math.isfinite(args.ranking_loss_weight) or args.ranking_loss_weight < 0.
            or not math.isfinite(args.ranking_temperature) or args.ranking_temperature <= 0.):
        raise ValueError("invalid ranking loss settings")
    args.evaluator_version = EVALUATOR_VERSION
    args.imitation_reward_weight = IMITATION_REWARD_WEIGHT
    args.world_passes = 2
    args.reward_target_source = "decoded_trajectories"
    if args.reward_scheme == "mining_boundary":
        args.boundary_label_version = BOUNDARY_LABEL_VERSION
    distributed, rank, local_rank, world_size, device = distributed_context()
    seed_everything(args.seed, rank)

    prepared = (
        (Path(args.root_dir) / "train").is_dir()
        and (Path(args.root_dir) / "val").is_dir()
    )
    config = WoTEMiningConfig(
        root_dir=args.root_dir, setting=("mining" if prepared else "eval")
    )
    config.wote_evaluator = args.evaluator
    config.wote_evaluator_version = EVALUATOR_VERSION
    config.wote_ranking_loss_weight = args.ranking_loss_weight
    config.wote_ranking_temperature = args.ranking_temperature
    config.wote_reward_scheme = args.reward_scheme
    config.wote_boundary_target_m = args.boundary_target_m
    config.wote_boundary_reward_weight = args.boundary_reward_weight
    config.wote_boundary_learning = not getattr(args, "disable_boundary_learning", False)
    if args.metric_cache_dir:
        config.wote_metric_cache_dir = args.metric_cache_dir
    elif args.reward_scheme == "mining_boundary":
        config.wote_metric_cache_dir = str(ROOT / "wote_mining/assets/metric_cache_boundary")
    if not prepared:
        cache_root = Path(config.wote_metric_cache_dir)
        config.train_data = route_dirs_from_manifest(
            args.root_dir, cache_root / "train/manifest.json"
        )
        config.val_data = route_dirs_from_manifest(
            args.root_dir, cache_root / "val/manifest.json"
        )
    config.backbone = "transFuser"
    config.multitask = False
    config.use_point_pillars = False
    config.use_target_point_image = not args.no_target_point_image
    config.n_layer = args.transformer_layers
    config.wote_num_future_map_candidates = args.future_map_candidates
    config.wote_reward_topk = args.reward_topk
    config.wote_reward_topk_loss_weight = args.reward_topk_loss_weight
    config.wote_reward_topk_ade_max_m = args.reward_topk_ade_max_m
    config.wote_reward_topk_endpoint_max_m = args.reward_topk_endpoint_max_m
    config.wote_lr = args.lr
    config.wote_min_lr = args.min_lr
    config.wote_weight_decay = args.weight_decay
    config.wote_warmup_epochs = args.warmup_epochs
    config.wote_max_epochs = args.epochs
    config.wote_amp = args.amp

    if not Path(args.anchors).is_file():
        raise FileNotFoundError("trajectory anchors not found: %s" % args.anchors)
    if config.augment:
        raise ValueError("cached WoTE metric labels require config.augment=False")
    config.wote_planner_mode = args.planner_mode
    config.wote_generation_conditioning = getattr(args, "generation_conditioning", "residual")
    validate_reward_cache(config, args.anchors)

    backbone = TransfuserBackbone(
        config,
        image_architecture=args.image_architecture,
        lidar_architecture=args.lidar_architecture,
        use_velocity=args.use_velocity,
    )
    planner = WoTEMiningPlanner(backbone, args.anchors)
    model = WoTEMiningTrainingModule(planner, config).to(device)
    optimizer = build_optimizer(model, config)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))

    start_epoch = 0
    best_val_loss = float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        previous_reward_config = WoTEMiningConfig(setting="eval")
        restore_reward_settings(previous_reward_config, checkpoint.get("args", {}), checkpoint.get("config", {}))
        if previous_reward_config.wote_planner_mode != config.wote_planner_mode:
            raise ValueError("cannot resume a checkpoint from a different planner mode")
        if (previous_reward_config.wote_evaluator != config.wote_evaluator
                or previous_reward_config.wote_ranking_loss_weight != config.wote_ranking_loss_weight
                or previous_reward_config.wote_ranking_temperature != config.wote_ranking_temperature):
            raise ValueError("cannot resume with changed evaluator/ranking settings")
        if previous_reward_config.wote_generation_conditioning != config.wote_generation_conditioning:
            raise ValueError("cannot resume with changed generation conditioning; start a matched new run")
        if previous_reward_config.wote_boundary_learning != config.wote_boundary_learning:
            raise ValueError("cannot resume with changed boundary supervision; start a matched new run")
        previous_reward = reward_settings(previous_reward_config)
        current_reward = reward_settings(config)
        if (previous_reward["scheme"] != current_reward["scheme"]
                or (current_reward["scheme"] == "mining_boundary" and previous_reward != current_reward)):
            raise ValueError("cannot resume with a changed reward schema/label definition; start a new training run")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
        previous_config = checkpoint.get("config", {})
        previous_topk = previous_config.get("reward_topk_supervision", {})
        previous_signature = reward_topk_supervision_signature(
            previous_config.get("loss_weights", {}).get("wote_reward_topk_loss_weight", 0.0),
            previous_topk.get("topk", 0), previous_topk.get("ade_max_m", 1.0),
            previous_topk.get("endpoint_max_m", 2.0),
        )
        current_signature = reward_topk_supervision_signature(
            config.wote_reward_topk_loss_weight, config.wote_reward_topk,
            config.wote_reward_topk_ade_max_m, config.wote_reward_topk_endpoint_max_m,
        )
        if previous_signature != current_signature:
            # Old and new totals have different definitions. Retain optimizer
            # state/epoch, but do not compare the new objective to an old best.
            best_val_loss = float("inf")
            if rank == 0:
                print("reward top-k objective changed on resume; reset best_val_loss")

    if distributed:
        model = DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank,
            broadcast_buffers=False,
        )

    train_set = CARLA_Data(root=config.train_data, config=config)
    val_set = CARLA_Data(root=config.val_data, config=config)
    train_sampler = DistributedSampler(
        train_set, num_replicas=world_size, rank=rank, shuffle=True
    ) if distributed else None
    val_sampler = DistributedSampler(
        val_set, num_replicas=world_size, rank=rank, shuffle=False
    ) if distributed else None
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader_options = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=(args.workers > 0),
    )
    train_loader = DataLoader(
        train_set, sampler=train_sampler, shuffle=train_sampler is None,
        **loader_options
    )
    val_loader = DataLoader(
        val_set, sampler=val_sampler, shuffle=False, **loader_options
    )

    output_dir = Path(args.output_dir)
    writer = None
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "args.json").open("w") as stream:
            json.dump(vars(args), stream, indent=2, ensure_ascii=False)
        if args.tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError as error:
                raise RuntimeError(
                    "TensorBoard is not installed; run: pip install tensorboard"
                ) from error
            tensorboard_dir = (
                Path(args.tensorboard_dir)
                if args.tensorboard_dir
                else output_dir / "tensorboard"
            )
            writer = SummaryWriter(
                log_dir=str(tensorboard_dir), purge_step=start_epoch + 1
            )
            backfill_tensorboard(
                writer, output_dir / "metrics.jsonl", start_epoch
            )
            print("tensorboard_logdir=%s" % tensorboard_dir)
        print("device=%s world_size=%d train=%d val=%d" % (
            device, world_size, len(train_set), len(val_set)
        ))
        print("reward_topk=%d weight=%.3f ADE<=%.2fm FDE<=%.2fm" % (
            config.wote_reward_topk, config.wote_reward_topk_loss_weight,
            config.wote_reward_topk_ade_max_m,
            config.wote_reward_topk_endpoint_max_m,
        ))
        print("planner_mode=%s" % config.wote_planner_mode)
        print("evaluator=%s version=%s; world_passes=2; reward_targets=decoded_trajectories; ranking_weight=%.2f" % (
            config.wote_evaluator, EVALUATOR_VERSION, config.wote_ranking_loss_weight))
        if config.wote_evaluator == 'mining_route_aux':
            print('imitation_reward_weight=%.1f; imitation_in_final_score=True; imitation_in_ranking_target=True' % IMITATION_REWARD_WEIGHT)
        print("dense_navigation=False; cross_attention=False; route_alignment_head=True; route_ranking_term=True; route_score_weight=0.5; route_loss_weight=1.0")
        print("boundary_label_version=%s" % BOUNDARY_LABEL_VERSION)
        print("generation_conditioning=%s; world-model evaluation retained" % config.wote_generation_conditioning)
        active_boundary = (config.wote_reward_scheme == 'mining_boundary'
                           and config.wote_boundary_learning)
        print("boundary_learning=%s; boundary enters training Top-K=%s" % (
            active_boundary, active_boundary and config.wote_boundary_reward_weight > 0.))
        active_metrics = metric_names_for_scheme(config.wote_reward_scheme)
        if not config.wote_boundary_learning:
            active_metrics = active_metrics[:3]
        print("reward_scheme=%s metrics=%s boundary_target=%.2fm boundary_weight=%.3f" % (
            config.wote_reward_scheme, active_metrics,
            config.wote_boundary_target_m, config.wote_boundary_reward_weight,
        ))

    trajectory_choice_path = output_dir / "best_trajectory_checkpoint.json"
    best_trajectory_ade = float("inf")
    if args.resume and trajectory_choice_path.is_file():
        best_trajectory_ade = float(json.loads(trajectory_choice_path.read_text())["value"])
    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        learning_rate = set_warmup_cosine_lr(optimizer, epoch, config)
        train_losses = run_epoch(
            model, train_loader, optimizer, scaler, device, config, epoch,
            True, distributed, rank, args.max_train_batches, args.grad_clip,
        )
        val_losses = None
        if args.val_every > 0 and (epoch + 1) % args.val_every == 0:
            val_losses = run_epoch(
                model, val_loader, optimizer, scaler, device, config, epoch,
                False, distributed, rank, args.max_val_batches, args.grad_clip,
            )
        if rank == 0:
            is_best = (
                val_losses is not None
                and val_losses["loss_total"] < best_val_loss
            )
            if is_best:
                best_val_loss = val_losses["loss_total"]
            record = {
                "epoch": epoch, "lr": learning_rate,
                "train": train_losses, "val": val_losses,
            }
            summary = (
                "epoch=%03d/%03d lr=%.3e train_loss=%.4f "
                "train_selected_ADE=%.2fm"
                % (
                    epoch + 1, args.epochs, learning_rate,
                    train_losses["loss_total"],
                    train_losses["traj_selected_ade_m"],
                )
            )
            if val_losses is not None:
                summary += (
                    " val_loss=%.4f val_selected_ADE=%.2fm "
                    "val_selected_FDE=%.2fm best_val=%.4f%s"
                    % (
                        val_losses["loss_total"],
                        val_losses["traj_selected_ade_m"],
                        val_losses["traj_selected_fde_m"],
                        best_val_loss,
                        " new_best" if is_best else "",
                    )
                )
            print(summary, flush=True)
            with (output_dir / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            if writer is not None:
                write_tensorboard_epoch(
                    writer, epoch, learning_rate, train_losses, val_losses
                )
            save_checkpoint(
                output_dir / "latest.pth", model, optimizer, scaler,
                epoch, args, config, best_val_loss,
            )
            periodic = args.save_every > 0 and (epoch + 1) % args.save_every == 0
            final_epoch = (epoch + 1) == args.epochs
            if periodic or final_epoch:
                save_checkpoint(
                    output_dir / ("checkpoint_%03d.pth" % (epoch + 1)),
                    model, optimizer, scaler, epoch, args, config, best_val_loss,
                )
            if is_best:
                save_checkpoint(
                    output_dir / "best.pth", model, optimizer, scaler,
                    epoch, args, config, best_val_loss,
                )
            if val_losses is not None and val_losses["traj_selected_ade_m"] < best_trajectory_ade:
                best_trajectory_ade = float(val_losses["traj_selected_ade_m"])
                filename = "checkpoint_%03d.pth" % (epoch + 1)
                if not (periodic or final_epoch):
                    save_checkpoint(output_dir / filename, model, optimizer, scaler,
                                    epoch, args, config, best_val_loss)
                trajectory_choice_path.write_text(json.dumps(dict(
                    metric="validation_selected_ade_4s_m", value=best_trajectory_ade,
                    epoch=epoch + 1, model_file=filename, evaluator=args.evaluator,
                    evaluator_version=EVALUATOR_VERSION, world_passes=2,
                    prediction_horizon_s=4., pred_len=8, waypoint_interval_s=.5,
                ), indent=2) + "\n")
        if distributed:
            dist.barrier()

    if writer is not None:
        writer.close()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
