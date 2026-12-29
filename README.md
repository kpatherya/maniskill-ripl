# ManiSkill Diffusion Policy: Push-T Experiments

Training, evaluating and steering diffusion policies on the Push-T
manipulation task (`PushT-v1`) in [ManiSkill 3](https://github.com/haosulab/ManiSkill).
The code adapts ManiSkill's diffusion policy baseline and adds experiments
with state-based and RGB-D policies, longer prediction horizons, harder
evaluation configurations, and sample-and-score trajectory steering.

![Push-T episode](gif/pusht-traj-ep69.gif)

## Install

Verified on Linux with Python 3.10 (install and imports only; see
"What was verified" below):

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` pins the versions that were tested. ManiSkill needs a
Vulkan-capable GPU driver to create any environment, including state-only
ones. The original runs used Google Colab with a CUDA GPU and the
`physx_cuda` simulator backend.

## Minimal run

```bash
python train.py --help
```

This lists all training options. Running an actual training job needs a GPU
with Vulkan and the demonstration data below.

## Reproducing results

1. Download the Push-T demonstrations (saved to `~/.maniskill/demos/PushT-v1/rl/`):

   ```bash
   python -m mani_skill.utils.download_demo PushT-v1
   ```

2. Convert them to the observation mode you want to train on:

   ```bash
   # state observations
   python -m mani_skill.trajectory.replay_trajectory \
     --traj-path ~/.maniskill/demos/PushT-v1/rl/trajectory.none.pd_ee_delta_pose.physx_cuda.h5 \
     --use-env-states -c pd_ee_delta_pose -o state \
     --save-traj --num-envs 1024 -b physx_cuda

   # RGB-D observations
   python -m mani_skill.trajectory.replay_trajectory \
     --traj-path ~/.maniskill/demos/PushT-v1/rl/trajectory.none.pd_ee_delta_pos.physx_cuda.h5 \
     --use-env-states -c pd_ee_delta_pos -o rgbd \
     --save-traj --num-envs 256 -b physx_cuda
   ```

3. Train. State-based policy:

   ```bash
   python train.py --env-id PushT-v1 \
     --demo-path ~/.maniskill/demos/PushT-v1/rl/trajectory.state.pd_ee_delta_pose.physx_cuda.h5 \
     --control-mode pd_ee_delta_pose --sim-backend physx_cuda \
     --num-demos 600 --max_episode_steps 100 \
     --total_iters 30000 --exp-name diffusion_policy-PushT-v1-state
   ```

   RGB-D policy (horizons are set with `--obs-horizon`, `--act-horizon` and
   `--pred-horizon`):

   ```bash
   python train_rgbd.py --env-id PushT-v1 \
     --demo-path ~/.maniskill/demos/PushT-v1/rl/trajectory.rgbd.pd_ee_delta_pos.physx_cuda.h5 \
     --control-mode pd_ee_delta_pos --sim-backend physx_cuda \
     --num-demos 600 --max_episode_steps 100 \
     --total_iters 30000 --exp-name diffusion_policy-PushT-v1-rgbd
   ```

   Add `--track` to log to Weights & Biases (needs a wandb account). The
   default seed is 1 (`--seed`). Checkpoints, TensorBoard logs and evaluation
   videos go to `runs/<exp-name>/`.

4. Evaluate on harder configurations with `diffusion_policy.evaluate.evaluate`;
   see `pusht_rgbd_eval_hard_config.ipynb`.

5. Steering: `train_rgbd_steering.py` samples several action sequences at
   inference, scores them (smoothness, directionality or task-specific
   metrics) and executes the best one. See `pusht_rgbd_demo_steering.ipynb`.

`baselines.sh` runs state and RGB baselines with 100 demonstrations on
PickCube, PushCube, PushT, StackCube, PegInsertionSide and DrawTriangle.

The notebooks were written for Google Colab: they mount Google Drive and
expect this repository at `/content/drive/MyDrive/diffusionpolicy/`. The PPO
notebooks call ManiSkill's `ppo.py` and `ppo_rgb.py`, which are not included
here; they come from the ManiSkill repository's `examples/baselines/ppo/`.

### What was verified

On a CPU-only Linux machine with Python 3.10: the install above, `--help` for
all four training scripts, and an offline check that loads the committed
state-policy checkpoint
(`runs/diffusion_policy-PushT-v1-state-00_rl_demos-/checkpoints/best_eval_success_at_end.pt`)
into the `Agent` in `train.py`, runs one training step on random tensors and
samples an action of shape (1, 8, 6).

Not verified: environment creation, demonstration download and conversion,
training, evaluation, steering and all notebooks. These need a GPU with
Vulkan and network access to the ManiSkill demonstration host.

## Results

- State-based policies: training is stable, but task success stays low even
  though the loss drops quickly.
- Visual policies: show multimodal behavior but rarely complete the task.
  Longer prediction and action horizons give diminishing returns.
- Steering: sample-and-score steering did not clearly improve success. Simple
  scoring functions did not align well with the task goal; value-guided or
  human-in-the-loop scoring are possible next steps.

Training logs, checkpoints and evaluation videos for the Push-T runs are in
`runs/`.

## Repository layout

```
diffusion_policy/          policy network (conditional 1D U-Net), visual encoder,
                           env creation, evaluation and data utilities
train.py                   state-based diffusion policy training
train_rgbd.py              RGB-D diffusion policy training
train_rgbd_2b.py           same code as train_rgbd.py; used for the rgbd-2b runs
train_rgbd_steering.py     RGB-D training with sample-and-score steering at inference
baselines.sh               baseline runs on other ManiSkill tasks
*.ipynb                    Colab notebooks for the experiments
runs/                      TensorBoard logs, checkpoints and videos
gif/                       demo animation
```

## References

- [ManiSkill](https://github.com/haosulab/ManiSkill)
- [Diffusion Policy (Chi et al., 2023)](https://arxiv.org/abs/2303.04137)
