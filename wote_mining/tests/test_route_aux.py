"""Check the isolated no-navigation mining ranking protocol on CPU."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from wote_mining.WoTE_config import WoTEMiningConfig
from wote_mining.WoTE_model import WoTEMiningPlanner
from wote_mining.WoTE_train import WoTEMiningTrainingModule, save_checkpoint
from wote_mining.WoTE_reward_schema import restore_reward_settings
from wote_mining.WoTE_mining_rank import (
    EVALUATOR_VERSION, expert_imitation_log_targets, ranking_targets, mining_ranking_loss)


def fixture(evaluator="mining_route_aux", mode="residual", count=8):
    config = WoTEMiningConfig(setting="eval")
    config.wote_evaluator = evaluator
    config.wote_generation_conditioning = mode
    config.wote_reward_scheme = "mining_boundary"
    config.use_target_point_image = True

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = config
            self.projection = nn.Conv2d(3, 512, 1)
            for name in ("change_channel_conv_image", "c5_conv", "up_conv5", "up_conv4", "up_conv3"):
                setattr(self, name, nn.Identity())

        def forward(self, rgb, lidar, speed, return_fused_lidar=False):
            return self.projection(lidar)

    anchors = np.zeros((count, 8, 3), dtype=np.float32)
    anchors[:, :, 0] = np.linspace(1., 8., 8)[None] * np.linspace(.2, 1.2, count)[:, None]
    anchors[:, :, 1] = np.linspace(0., 4., count)[:, None] * np.linspace(0., 1., 8)[None]
    with patch("wote_mining.WoTE_model.np.load", return_value=anchors):
        planner = WoTEMiningPlanner(Backbone(), "fixture.npy")
    model = WoTEMiningTrainingModule(planner, config)
    route = torch.stack((torch.arange(-8., 120.), torch.zeros(128)), -1)[None]
    road = torch.zeros(1, 500, 500, dtype=torch.uint8)
    road[:, 10:490, 150:350] = 1
    batch = dict(rgb=torch.randn(1, 3, 8, 8), lidar=torch.randn(1, 2, 8, 8),
                 target_point_image=torch.zeros(1, 1, 8, 8), speed=torch.ones(1, 1),
                 target_point=torch.tensor([[0., -20.]]),
                 wote_future_poses=torch.from_numpy(anchors[4:5].copy()),
                 wote_augmentation_degrees=torch.zeros(1),
                 wote_current_scene=torch.zeros(1, 4, 160, 160),
                 wote_current_valid=torch.ones(1, 160, 160),
                 wote_current_agent_boxes=torch.zeros(1, 20, 5),
                 wote_current_agent_mask=torch.zeros(1, 20, dtype=torch.bool),
                 wote_future_scene=torch.zeros(1, 4, 160, 160),
                 wote_future_valid=torch.ones(1, 160, 160),
                 wote_route_xy=route, wote_route_mask=torch.ones(1, 128, dtype=torch.uint8),
                 wote_current_road_full=road,
                 wote_recorded_agent_boxes=torch.zeros(1, 9, 1, 5),
                 wote_recorded_agent_mask=torch.zeros(1, 9, 1, dtype=torch.uint8),
                 wote_recorded_ego=torch.zeros(1, 9, 3),
                 wote_recording_radius_m=torch.tensor([50.]),
                 wote_recorded_agent_truncated=torch.zeros(1, dtype=torch.uint8))
    return model, batch


class RouteAuxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_three_only_not_two_and_generated_labels(self):
        m,b=fixture();m.eval()
        self.assertFalse(hasattr(m.planner.reward_head,"route_conditioning"))
        self.assertTrue(hasattr(m.planner.reward_head,"route_alignment_head"))
        with torch.no_grad(), patch.object(m.planner.world_model,"forward",wraps=m.planner.world_model.forward) as world:
            a=m(b)
            self.assertEqual(world.call_count,2)
            torch.testing.assert_close(world.call_args_list[1][0][2],a["trajectories"])
        base=m.planner.reward_head.compose_rewards(a["imitation_logits"],a["metric_logits"])[0]
        torch.testing.assert_close(a["final_rewards"],base+.5*a["route_alignment_logits"].sigmoid())
        from wote_mining.WoTE_decoded_targets import decoded_metric_targets
        labels=decoded_metric_targets(b,a["trajectories"],"mining_boundary",.6,include_route=True)
        torch.testing.assert_close(a["route_alignment_targets"],labels[2])
        with torch.no_grad():
            b["wote_route_xy"]+=50
            c=m(b)
        torch.testing.assert_close(a["final_rewards"],c["final_rewards"])
        self.assertFalse(torch.allclose(a["route_alignment_targets"],c["route_alignment_targets"]))

    def test_joint_backward_route_loss_and_no_topk(self):
        m,b=fixture();opt=torch.optim.Adam(m.parameters(),lr=1e-4)
        for _ in range(2):
            opt.zero_grad(set_to_none=True);a=m(b);loss=m.compute_losses(b,a)
            self.assertIn("loss_route_alignment",loss)
            self.assertIn("loss_final_ranking",loss)
            self.assertEqual(loss["loss_reward_topk_traj"].item(),0)
            self.assertTrue(all(torch.isfinite(x) for x in loss.values()))
            loss["loss_total"].backward()
            self.assertEqual([n for n,p in m.named_parameters() if p.requires_grad and p.grad is None],[])
            self.assertGreater(m.planner.reward_head.route_alignment_head[-1].weight.grad.abs().sum().item(),0)
            opt.step()
        d,_=m.compute_diagnostics(b,a);self.assertIn("ranking_selected_regret",d)

    def test_route_target_teacher_and_mask(self):
        from wote_mining.WoTE_mining_rank import route_alignment_targets
        target,_=route_alignment_targets(dict(route_max_deviation_m=np.array([1.,4.]),route_endpoint_deviation_m=np.array([1.,4.]),route_valid=np.ones(2)))
        self.assertEqual(target[0],1.)
        self.assertLess(target[1],1.)
        scores=torch.zeros(1,3,requires_grad=True)
        metrics=torch.full((1,3,4),.8)
        routes=torch.tensor([[0.,1.,1.]])
        imitation=torch.log_softmax(torch.zeros(1,3),-1)
        out=dict(final_rewards=scores,decoded_metric_targets=metrics,decoded_metric_valid=torch.ones_like(metrics),ranking_imitation_log_targets=imitation,route_alignment_targets=routes,route_alignment_valid=torch.tensor([[1.,1.,0.]]))
        mining_ranking_loss(out,.2).backward()
        self.assertGreater(scores.grad[0,0].item(),0)
        self.assertLess(scores.grad[0,1].item(),0)
        self.assertEqual(scores.grad[0,2].item(),0)
        m,_=fixture()
        predicted=m.planner.reward_head.compose_rewards(imitation,torch.logit(metrics))[0]+.5*routes
        torch.testing.assert_close(predicted,ranking_targets(metrics,.2,imitation,routes))
        out["route_alignment_valid"].zero_()
        self.assertEqual(mining_ranking_loss(out,.2).item(),0)

    def test_protocol_roundtrip_rejects_unsupported_schema(self):
        args=dict(evaluator="mining_route_aux",evaluator_version=EVALUATOR_VERSION,reward_scheme="mining_boundary",boundary_label_version="future_footprint_smooth_min_v3")
        c=WoTEMiningConfig(setting="eval");restore_reward_settings(c,args)
        with self.assertRaises(ValueError):
            restore_reward_settings(c, dict(args, evaluator_version="unsupported_schema"))
        m,_=fixture();opt=torch.optim.Adam(m.parameters());scaler=torch.cuda.amp.GradScaler(enabled=False)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"checkpoint.pth";save_checkpoint(p,m,opt,scaler,0,SimpleNamespace(**args),m.config,1.)
            saved=torch.load(p,map_location="cpu");restore_reward_settings(c,saved["args"],saved["config"])
            other,_=fixture();other.load_state_dict(saved["model"],strict=True)

if __name__=="__main__":unittest.main()
