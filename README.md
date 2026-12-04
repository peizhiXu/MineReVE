# Think Ahead, Drive Within: World Model-Guided End-to-End Planning for Autonomous Mining Trucks

**MineReVE** is a world-model-guided end-to-end planner for autonomous mining trucks. A predicted future scene residual guides candidate trajectory generation. A vehicle-aware evaluator scores candidate trajectories using predicted scene features, driving criteria, body clearance, and route consistency.

## Environment preview

Our CARLA-based mining simulation environment includes three custom open-pit maps, an adapted Komatsu HD465-7E0 haul truck model, and varied lighting conditions.

https://github.com/user-attachments/assets/34f6e92c-af45-470a-bdbb-c18ab5c2f63c

## Closed-loop driving

Closed-loop demonstrations of our method in three representative mining scenarios.

https://github.com/user-attachments/assets/c5ea1081-12cf-485b-8d1f-94728ab2bf30

## Framework

![Overview of the planning framework](figures/mining-method-architecture-final.png)

## Mining simulation environment

![Overview of the mining simulation environment and closed-loop planning](figures/mining-carla-platform-final.png)

The repository includes the planning model, a TransFuser-based encoder, a mining-truck expert policy, CARLA Leaderboard and ScenarioRunner integration, and 256 trajectory anchors.

## Results

Closed-loop results reported in the paper for **20 test routes** in the CARLA mining environment. Bold marks the best result in each metric.

| Method | DS ↑ | RC (%) ↑ | IS ↑ | Completed ↑ |
| :--- | :---: | :---: | :---: | :---: |
| TCP | 75.01 | 79.47 | 0.9268 | 14/20 |
| Latent TransFuser | 49.56 | 52.62 | 0.9478 | 4/20 |
| TransFuser | 78.87 | 81.47 | 0.9494 | 13/20 |
| WoTE | 85.56 | 86.23 | 0.9864 | 15/20 |
| **MineReVE (ours)** | **92.55** | **92.66** | **0.9922** | **18/20** |

DS is Driving Score, RC is Route Completion, and IS is Infraction Score. Completed gives the number of completed routes out of 20.

On the mining validation set, our method achieves an average L2 displacement error of 0.29 m and a 4-second final displacement error of 1.01 m. See the paper for the full open-loop comparison and evaluation protocol.

## Requirements and assets

- Python environment: see `environment.yml` and `team_code_transfuser/requirements.txt`.
- A custom CARLA 0.9.10 build with compatible maps and an adapted HD465 truck. The mining routes and route splits are not included.
- Expert demonstrations and their matching train/validation metric cache. The raw data and caches are not included.
- A trained checkpoint and its matching `args.json` for evaluation. The paper checkpoint is not included.

The mining maps and routes are not publicly available. The custom CARLA build, training data, caches and checkpoint are not included in this repository.

## Training

After installing the environment and preparing the demonstrations and compatible cache, the primary configuration can be launched with two GPUs:

```bash
python -m torch.distributed.launch --nproc_per_node=2 --use_env \
  wote_mining/WoTE_train.py \
  --root-dir /path/to/demonstrations \
  --metric-cache-dir /path/to/metric_cache \
  --output-dir /path/to/output \
  --epochs 30 --batch-size 12 --lr 0.0001 --weight-decay 0.0001 \
  --warmup-epochs 3 --min-lr 0.000001 \
  --reward-scheme mining_boundary --amp
```

The batch size is per GPU. The cache must match the anchor bank and reward scheme. See `python wote_mining/WoTE_train.py --help` for all arguments.

## Closed-loop evaluation

Start the compatible CARLA server first. Set the paths to the simulator and checkpoint directory, and specify the HD465 vehicle blueprint registered in your CARLA build:

```bash
export CARLA_ROOT=/path/to/custom_carla
export EGO_VEHICLE_MODEL=vehicle.your_hd465_blueprint
export TEAM_CONFIG=/path/to/checkpoint_directory
export WOTE_CHECKPOINT=checkpoint_030.pth
export WOTE_ANCHORS="$PWD/wote_mining/assets/anchors/trajectory_anchors_256.npy"
export WOTE_WORLD_PASSES=2
export WOTE_SELECTION_SOURCE=reward
export ROUTES=/path/to/your_routes.xml
export SCENARIOS=/path/to/your_scenarios.json
export CHECKPOINT_ENDPOINT="$PWD/results/evaluation.json"
bash wote_mining/WoTE_evaluate.sh
```

The two world-model calls correspond to candidate generation and evaluation of decoded trajectories. The evaluation script requires the custom simulator and assets listed above.

## Validation status

The included CPU tests cover route-aware scoring, generated targets, gradient propagation, and checkpoint loading. End-to-end training and closed-loop evaluation require the simulator and assets listed above.

## Acknowledgements and licenses

The code builds upon TransFuser and the CARLA Leaderboard and ScenarioRunner. The root and component license files preserve their original notices. The method also builds on [WoTE](https://github.com/liyingyanUCAS/WoTE), distributed under Apache-2.0. Its license is included in `licenses/WoTE-Apache-2.0.txt`. The root MIT license is the inherited TransFuser license.
