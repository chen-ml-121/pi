# Gello and UMI dual-Franka workflows

## Preserved Gello 8.20 pipeline

- Config: `pi05_franka_dual_gello_lora`
- Dataset: `data/gello/8.20`
- Cameras: middle (`cam1`), left wrist (`cam2`), right wrist (`cam3`)
- Validation: deterministic 20% episode split
- Legacy config alias: `pi05_franka_dual_lora`

Training and serving entry points:

```bash
scripts/train_gello_8gpu.sh
scripts/serve_gello.sh checkpoints/pi05_franka_dual_gello_lora/EXP/STEP
scripts/tensorboard_gello.sh
```

## UMI 8.24 pipeline

- Config: `pi05_franka_dual_umi_lora`
- Dataset: all five session directories under `data/umi/8.24`
- Episodes: 50 total; all are used for training
- Frames: 23,039 at 30 Hz
- Cameras: `group0` -> left wrist (`cam2`), `group1` -> right wrist (`cam3`)
- Middle/base camera: zero-filled and masked out
- Validation: disabled (`validation_split=0`, `validation_steps=0`)
- State/action: 16D absolute dual-arm joint/gripper layout, matching Gello

Compute exact normalization statistics once before the first UMI run.  This
reads all parquet actions and reproduces the 50-step episode-boundary padding,
but intentionally does not decode images because images are not normalized:

```bash
scripts/compute_norm_stats_umi.sh
```

Then train and serve:

```bash
scripts/train_umi_8gpu.sh
scripts/serve_umi.sh checkpoints/pi05_franka_dual_umi_lora/EXP/STEP
scripts/tensorboard_umi.sh
```

TensorBoard is written automatically by the primary JAX process under the
experiment checkpoint directory.  UMI intentionally has no `val_loss` or
`best_val_loss` curves because its validation split is disabled; training loss,
learning rate, gradient norm, parameter norm, and step timing remain available.

For the current two-node/eight-GPU allocation, start both commands within a
short interval.  Node 0 (`100.72.17.89`, internal `10.245.142.169`):

```bash
cd /inspire/qb-ilm2/project/robot-body/liuhairuo-253208120281/pi0_maniskill_qinglong_flexiv
CUDA_VISIBLE_DEVICES=0,1,2,3 JAX_PROCESS_COUNT=2 JAX_PROCESS_ID=0 JAX_COORDINATOR_ADDRESS=10.245.142.169:12355 scripts/train_umi_8gpu.sh
```

Node 1 (`100.104.20.16`):

```bash
cd /inspire/qb-ilm2/project/robot-body/liuhairuo-253208120281/pi0_maniskill_qinglong_flexiv
CUDA_VISIBLE_DEVICES=0,1,2,3 JAX_PROCESS_COUNT=2 JAX_PROCESS_ID=1 JAX_COORDINATOR_ADDRESS=10.245.142.169:12355 scripts/train_umi_8gpu.sh
```

The UMI client must send only `observation.images.cam2` and
`observation.images.cam3`; it must not send or synthesize a middle camera.  The
server transform owns the masked Pi0 base-image slot.
