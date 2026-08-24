# UMI 单机八卡训练教程

本文记录从新建算力节点、建立远程连接，到启动和恢复 UMI 单机 8×RTX 4090 训练的完整流程。

适用项目：

```text
/inspire/qb-ilm2/project/robot-body/liuhairuo-253208120281/pi0_maniskill_qinglong_flexiv
```

数据根目录：

```text
/inspire/qb-ilm2/project/robot-body/liuhairuo-253208120281/data/umi
```

## 1. 检查新服务器

在算力平台终端执行：

```bash
hostname
nvidia-smi -L
pwd
command -v tailscale
command -v tailscaled
command -v sshd
```

单机八卡应显示 GPU 0–7 共 8 张 RTX 4090。工作目录通常是：

```text
/inspire/qb-ilm2/project/robot-body/liuhairuo-253208120281
```

以下命令假设当前目录就是该共享目录，因此使用 `$PWD/tools/...`，避免复制长路径时被终端换行截断。

## 2. 启动 Tailscale

共享目录已经保存静态版 `tailscale` 和 `tailscaled`，不需要修改系统镜像。

为不同节点选择独立的临时目录。例如：

```bash
TS_DIR=$PWD/tools/tailscale
TS_RUN=/tmp/tailscale-8gpu
mkdir -p "$TS_RUN"
```

启动 daemon：

```bash
nohup "$TS_DIR/tailscaled" \
  --tun=userspace-networking \
  --state="$TS_RUN/state" \
  --socket="$TS_RUN/socket" \
  >"$TS_RUN/log" 2>&1 &

sleep 3
```

登录 Tailnet：

```bash
"$TS_DIR/tailscale" --socket="$TS_RUN/socket" up
```

如果终端输出授权网址，用浏览器打开并完成授权。获取服务器地址：

```bash
"$TS_DIR/tailscale" --socket="$TS_RUN/socket" ip -4
```

记录输出的 `100.x.x.x` 地址。

## 3. 启动共享 OpenSSH 服务

平台镜像可能没有 `sshd`。项目共享目录中已经保存可执行文件及 `libwrap.so.0`。

准备环境：

```bash
SSH_DIR=$PWD/tools/openssh
SSH_RUN=/tmp/ssh-8gpu
export LD_LIBRARY_PATH=$SSH_DIR
mkdir -p "$SSH_RUN" /run/sshd
id sshd 2>/dev/null || useradd -r -d /run/sshd -s /bin/false sshd
```

生成临时主机密钥：

```bash
ssh-keygen -q -t ed25519 -f "$SSH_RUN/host_key" -N ''
```

写入授权公钥：

```bash
echo c3NoLWVkMjU1MTkgQUFBQUMzTnphQzFsWkRJMU5URTVBQUFBSURxU3pEOFhQcjMwSWNsTnBmVTRNZlIycGFyU0dpQUJUdWw2dFZ1cktUVWcgMjk0MzE4MzE5NUBxcS5jb20K \
| base64 -d > "$SSH_RUN/authorized_keys"

chmod 600 "$SSH_RUN/host_key"
chmod 600 "$SSH_RUN/authorized_keys"
```

创建配置：

```bash
printf '%s\n' \
'Port 2222' \
'ListenAddress 0.0.0.0' \
'ListenAddress ::' \
"HostKey $SSH_RUN/host_key" \
"AuthorizedKeysFile $SSH_RUN/authorized_keys" \
'StrictModes no' \
'PermitRootLogin prohibit-password' \
'PubkeyAuthentication yes' \
'PasswordAuthentication no' \
'UsePAM no' \
"PidFile $SSH_RUN/sshd.pid" \
> "$SSH_RUN/sshd_config"
```

启动 `sshd`：

```bash
nohup "$SSH_DIR/sshd" -D -e \
  -f "$SSH_RUN/sshd_config" \
  >"$SSH_RUN/sshd.log" 2>&1 &

sleep 2
cat "$SSH_RUN/sshd.log"
```

本地连接测试：

```bash
ssh -p 2222 root@100.x.x.x 'hostname; nvidia-smi -L'
```

如果出现 `libwrap.so.0 => not found`，确认已经执行：

```bash
export LD_LIBRARY_PATH=$PWD/tools/openssh
```

## 4. 检查 UMI 数据

进入项目：

```bash
cd /inspire/qb-ilm2/project/robot-body/liuhairuo-253208120281/pi0_maniskill_qinglong_flexiv
```

原始数据：

```text
data/umi/8.24
```

处理后数据：

```text
data/umi/8.24_processed
```

当前两套数据均应满足：

- 5 个 LeRobot v3 子数据集；
- 每个子数据集 10 episodes，共 50 episodes；
- 总计 23,039 frames；
- 30 Hz；
- `observation.state` 为 16D；
- `action` 为 16D；
- `observation.images.group0` 和 `group1` 两路相机；
- 没有中间 ZED；
- task/prompt 为 `data collection`；
- 50 条全部用于训练，不划验证集。

## 5. 训练配置

### 原始 8.24

```text
config: pi05_franka_dual_umi_lora
dataset: data/umi/8.24
experiment: pi05_franka_dual_umi_lora_8.24_bs32_8gpu
```

### 8.24_processed

```text
config: pi05_franka_dual_umi_processed_lora
dataset: data/umi/8.24_processed
experiment: pi05_franka_dual_umi_processed_lora_8.24_processed_bs32_8gpu
```

两者使用相同训练参数：

```text
model: PI0.5 LoRA
global batch size: 32
steps: 60000
workers: 32
validation split: 0
validation steps: 0
checkpoint interval: 1000
action horizon: 50
```

processed 配置只改变数据、assets 和 checkpoint 命名空间，不会覆盖原始训练。

## 6. 计算 normalization stats

首次训练 processed 数据前执行：

```bash
scripts/compute_norm_stats_umi_processed.sh
```

输出文件：

```text
assets/pi05_franka_dual_umi_processed_lora/data/umi/8.24_processed/norm_stats.json
```

原始数据对应：

```bash
scripts/compute_norm_stats_umi.sh
```

不要让 processed 数据复用原始 UMI stats。即使数据条数相同，处理后的 state/action 分布也可能不同。

## 7. 启动全新单机八卡训练

原始 8.24：

```bash
scripts/train_umi_8gpu.sh
```

8.24_processed：

```bash
scripts/train_umi_processed_8gpu.sh
```

推荐以后台方式运行 processed：

```bash
setsid -f bash -c '
cd /inspire/qb-ilm2/project/robot-body/liuhairuo-253208120281/pi0_maniskill_qinglong_flexiv
env -u JAX_PROCESS_COUNT -u JAX_PROCESS_ID -u JAX_COORDINATOR_ADDRESS \
  RESUME=false OVERWRITE=true \
  scripts/train_umi_processed_8gpu.sh \
  > /tmp/umi_processed_8gpu_train.log 2>&1 < /dev/null
'
```

检查进程：

```bash
pgrep -af 'scripts/train.py'
```

检查日志：

```bash
tail -f /tmp/umi_processed_8gpu_train.log
```

检查 8 卡：

```bash
watch -n 1 nvidia-smi
```

首次启动可能需要数分钟：共享盘导入环境、逐个创建 32 个 worker、恢复基础模型、将模型分片到 8 卡并进行首次 JIT。`constant-folding is taking > 1s` 是编译耗时提示，不是训练错误。

正常训练时 8 卡利用率应接近 100%，每卡显存约 37 GB。

## 8. 从 checkpoint 续训

先确认最新完整 checkpoint：

```bash
find checkpoints/pi05_franka_dual_umi_lora/pi05_franka_dual_umi_lora_8.24_bs32_8gpu \
  -maxdepth 1 -mindepth 1 -type d -printf '%f\n' \
| sort -V
```

原始训练从最新 checkpoint 恢复：

```bash
setsid -f bash -c '
cd /inspire/qb-ilm2/project/robot-body/liuhairuo-253208120281/pi0_maniskill_qinglong_flexiv
env -u JAX_PROCESS_COUNT -u JAX_PROCESS_ID -u JAX_COORDINATOR_ADDRESS \
  RESUME=true OVERWRITE=false \
  EXP_NAME=pi05_franka_dual_umi_lora_8.24_bs32_8gpu \
  BATCH_SIZE=32 NUM_STEPS=60000 SAVE_INTERVAL=1000 \
  scripts/train_umi_8gpu.sh \
  > /tmp/umi_8gpu_resume.log 2>&1 < /dev/null
'
```

必须同时使用：

```text
RESUME=true
OVERWRITE=false
```

不要在续训时使用 `OVERWRITE=true`，否则可能清空已有实验目录。

日志应显示：

```text
Finished restoring checkpoint ...
Progress on: 27.0kit/60.0kit
```

`Missing metrics for step ...` 只表示可选 metrics 文件不存在；只要 `params`、`train_state` 和 `_CHECKPOINT_METADATA` 完整，就可以恢复优化器和训练 step。

## 9. 自动保存最低训练 loss checkpoint

监控器只比较已经完整落盘的 checkpoint，因此不会把只有 TensorBoard loss、没有模型文件的中间 step 当成可部署模型。

启动方式：

```bash
CK=checkpoints/pi05_franka_dual_umi_lora/pi05_franka_dual_umi_lora_8.24_bs32_8gpu

setsid -f \
  /inspire/hdd/global_user/liuhairuo-253208120281/miniconda3/envs/openpi/bin/python \
  scripts/monitor_best_train_loss.py "$CK" --interval 60 \
  > /tmp/umi_best_train_loss.log 2>&1 < /dev/null
```

processed 训练：

```bash
CK=checkpoints/pi05_franka_dual_umi_processed_lora/pi05_franka_dual_umi_processed_lora_8.24_processed_bs32_8gpu

setsid -f \
  /inspire/hdd/global_user/liuhairuo-253208120281/miniconda3/envs/openpi/bin/python \
  scripts/monitor_best_train_loss.py "$CK" --interval 60 \
  > /tmp/umi_processed_best_loss.log 2>&1 < /dev/null
```

归档目录名称为原实验目录加 `_best_train_loss`。状态文件：

```text
best_train_loss.json
```

它记录当前最佳 step、loss 和所有刷新历史最低值的 checkpoint。

## 10. TensorBoard

原始 8.24 使用端口 6006：

```bash
PORT=6006 scripts/tensorboard_umi.sh
```

processed 使用端口 6008：

```bash
PORT=6008 scripts/tensorboard_umi_processed.sh
```

后台启动示例：

```bash
setsid -f env PORT=6008 scripts/tensorboard_umi_processed.sh \
  > /tmp/tensorboard_umi_processed.log 2>&1 < /dev/null
```

在算力平台对应节点的网址末尾使用：

```text
/proxy/6006/
/proxy/6008/
```

原始训练中断后在新服务器续训时，新的 event 文件仍写入相同 TensorBoard 目录，所以曲线会同时包含中断前和恢复后的数据。

## 11. 常用诊断命令

训练是否存在：

```bash
pgrep -af 'scripts/train.py'
```

最近进度：

```bash
grep -a 'Progress on:' /tmp/umi_8gpu_resume.log | tail
```

processed 最近进度：

```bash
grep -a 'Progress on:' /tmp/umi_processed_8gpu_train.log | tail
```

GPU 利用率和显存：

```bash
nvidia-smi --query-gpu=index,utilization.gpu,memory.used \
  --format=csv,noheader
```

验证 checkpoint 完整性：

```bash
STEP_DIR=/path/to/checkpoint/27000
test -f "$STEP_DIR/_CHECKPOINT_METADATA" && echo metadata_ok
test -d "$STEP_DIR/params" && echo params_ok
test -d "$STEP_DIR/train_state" && echo train_state_ok
```

## 12. 常见问题

### `tailscale: command not found`

使用共享静态文件：

```bash
TS_DIR=$PWD/tools/tailscale
```

不要把 `$PWD/tools/` 和 `tailscale` 拆成两行。

### `sshd: libwrap.so.0 => not found`

```bash
export LD_LIBRARY_PATH=$PWD/tools/openssh
```

### `Privilege separation user sshd does not exist`

```bash
useradd -r -d /run/sshd -s /bin/false sshd
```

### 训练启动后几分钟 GPU 利用率仍为 0

先检查进程是否还在逐个创建 32 个 worker：

```bash
PID=$(pgrep -f 'scripts/train.py' | head -1)
ps --no-headers --ppid "$PID" | wc -l
```

数量持续增加通常不是死锁。等 worker 全部创建、模型分片和首次 JIT 完成即可。

### 双机八卡 JAX clique 初始化死锁

如果必须双机训练，JAX 0.5.3 需要关闭 communicator splitting，并确保协调地址与网络接口一致。单机八卡不需要 `JAX_PROCESS_COUNT`、`JAX_PROCESS_ID` 和 `JAX_COORDINATOR_ADDRESS`，启动前应使用 `env -u` 清除这些变量。

### 节点被平台回收

`/tmp` 日志会随节点丢失，但共享目录里的 checkpoint 和 TensorBoard event 文件仍存在。新节点连接共享盘后，使用 `RESUME=true OVERWRITE=false` 恢复最新完整 checkpoint。

