# 在本地查看 zjut 上的 G1 AMP 策略

在本机固定项目目录、`feat/amp-live-viewer` 分支下运行。远端同一分支使用
`/home/sunxun/embodied-learning/.venv-field`。模型、训练数据和仿真都留在 zjut。

```bash
cd /home/sx/embodied-learning
tools/experiments/amp_monitor.sh start
```

首次启动会等两个仿真初始化完成。脚本按 `train/metrics.jsonl` 的修改时间，
分别选取最新的 `runs/g1-amp-*-roof-*` 和 `runs/g1-amp-*-hurdle-step-*`。
每组至少需要一个已写完的检查点。已有服务会复用原来的两组训练。

| 本地入口 | 用法 |
| --- | --- |
| [低顶](http://127.0.0.1:8091/) | 在 AMP scene 里切换平地或不同净高 |
| [跨栏和台阶](http://127.0.0.1:8092/) | 选择 bar、bars3 或 step 场景 |
| [TensorBoard](http://127.0.0.1:6006/) | 两组曲线同屏，横轴 Step 为训练迭代 |

Viser 在独立的单环境里实时做确定性推理。默认从场景起点出发，使用训练场景、
名义 PD、零观测噪声、无外部推扰、无参考动作初始化。视图用于诊断，不计入盲测。
切换场景会重置机器人。用 **Pause → Step** 逐步看动作，**Reset Environment**
重开当前场景。**Checkpoints → Sync** 刷新列表，**Use Latest** 加载最新保存的
权重并在权重变化时重置。训练继续时，当前画面会保持已选权重，便于对比。
同一页面上的所有客户端共享一个仿真。最后一个客户端关闭后暂停推理，进程仍占用显存。

```bash
tools/experiments/amp_monitor.sh status
tools/experiments/amp_monitor.sh connect  # 断网后重连已有服务
tools/experiments/amp_monitor.sh stop     # 释放监控显存并关闭隧道，训练继续
```

换训练目录前先 stop。可以指定 GPU 和两个相对路径，低顶在前。

```bash
AMP_GPU=1 tools/experiments/amp_monitor.sh start \
  runs/g1-amp-v5-roof-20261224 runs/g1-amp-v5-hurdle-step-20261224
```

脚本自动选择空闲显存超过 8 GiB、利用率较低的 RTX 4090。当前 cu126 构建无法在
RTX 5090 上运行策略。服务监听 zjut 的 127.0.0.1，远端端口分别为 8091、8092、
26006。仅通过本地 SSH 隧道访问。远端 tmux 会话名为 `amp-live-viewer`，日志在
`runs/amp-monitor/<时间>/`。本机需要 Bash、curl 和 SSH 别名 `zjut`。

## 训练曲线

- 新分支的 `tools/experiments/train_amp_traversal.py` 在 train 和 smoke 模式默认写
  `<output-dir>/train/tensorboard/`，可加 `--no-tensorboard` 关闭。原始 JSONL 保留。
- 一键监控独立读取两份 JSONL，包括启动前的历史记录，每 3 秒读取增量。
  TensorBoard 每 5 秒重新加载。旧日志的时间戳按最后修改时间与各段训练耗时估算，
  不包含断点间的停机时间。比较时优先使用 Step。
- 先看 `reward/task_mean` 和 `reward/style_mean`，再对照 `events/falls`、
  `events/collisions`、`events/settled_stands`。事件为训练中原始计数，
  受并行环境数和 rollout 长度影响，不能按成功率解读。
  `ppo/kl`、`ppo/lr` 和 `amp/disc_loss` 可辅助检查优化过程。
  MJLab 网页内置 Rewards 面板显示原生环境占位奖励，AMP 训练指标请看 TensorBoard。

## 单独启动

在 zjut 项目根目录执行下列任一命令。若一键服务已开，请使用其他空闲端口。
手动模式需自行做相应端口转发。

```bash
CUDA_VISIBLE_DEVICES=1 .venv-field/bin/python tools/experiments/play_amp_viser.py \
  runs/g1-amp-v5-roof-20261224 --scene roof_120 --checkpoint model_1500.pt --port 8091
.venv-field/bin/python tools/experiments/amp_tensorboard.py \
  runs/g1-amp-v5-roof-20261224 runs/g1-amp-v5-hurdle-step-20261224 --port 26006
```
