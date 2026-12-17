# 循环势场世界模型（RFWM）：面向上下双盲区与抗漂移人形全身通行的设计文档

> 日期：2026-12-17 · 状态：设计已确认（Stage A 核心模块实施中）  
> 适用项目：`/home/sx/embodied-learning`（基于 Route A `v1.0.0` / `ed9619a`）  
> 关联基线：[CURRENT_STATUS.md](../../CURRENT_STATUS.md) · [cat_online.md](../../cat_online.md) · [Route A 路线图](../plans/2026-12-03-g1-revised-roadmap.md)

> **已锁定选型（2026-12-17 用户确认）**：
> 1. Stage A 主传感器优先采用 `cat_lidar`（`128×32` 环形距离图）跑通闭环，同时保持 `cat_depth`（`64×48`）可插拔；
> 2. 首轮消融直接实现并对比 `Explicit-FastLocal-Eikonal`（局部滚动 XY 窗口 + 仿真时钟同步，剥离 mjlab 调度抖动）；
> 3. 部署主形态锁定为 **Mode 1**（进入 `CAT_TRAVERSAL` 后完全替代低层 50 Hz Eikonal 建场）。

---

## 1. 动机重审与“工程公平性”声明

在立项之前，必须把**工程速度问题**与**方法/表征问题**彻底剥离开，避免制造“拿慢仿真基线当稻草人”的伪创新：

### 1.1 延迟拆解（现有实测数据的真实来源）

根据 [cat_online.md](../../cat_online.md) 与 [CURRENT_STATUS.md](../../CURRENT_STATUS.md)，当前 `v1.0.0` 实测延迟由三层叠加构成：

| 延迟层级 | 实测表现 | 是否依赖算法创新解决？ |
| --- | --- | --- |
| **L1：仿真器与评测并发抖动** | mjlab 单步 `35.35 ms`；多进程争抢 GPU 导致 `u1 s=6/8` 场龄飙升至 `210.36 ms` 并引发 1 例跌倒 | **否**。属于仿真/调度环境问题，真机无物理仿真器且单卡隔离后消失。 |
| **L2：全图固定网格 Eikonal 算力开销** | `126×126×56`（约 89 万体素）GPU 建场 `55.9 / 59.2 ms`，叠加跨进程通信后场龄 `~90 ms` | **基本否**。缩小为 `2.4–3.0 m` 局部滚动窗口、增量 ESDF、C++/CUDA 零拷贝可将其压至 `~10–15 ms` 级。 |
| **L3：传感器物理周期、视野盲区、SLAM 漂移与无记忆策略瓶颈** | 见下文 1.2 节（纯工程提速无法消除） | **是**。这才是循环势场世界模型（RFWM）的合法创新靶点。 |

### 1.2 为什么即便 Eikonal 优化到 1 ms，显式建场仍有本质短板？

核对本项目传感器配置（[cat_sensors.py](../../../src/embodied_learning/simulators/mjlab/cat_sensors.py)）与策略观测（[cat_observation.py](../../../src/embodied_learning/tasks/cat_observation.py)），存在四类**纯工程加速无法根治**的结构性问题：

1. **硬件级视野盲区（POMDP）**：
   - 机载 LiDAR（`cat_lidar`）位于 `head`（约 `1.3–1.4 m` 高），俯仰角为 `−45°..+45°`，在地面形成**半径约 `1.2–1.3 m` 的脚下锥形盲区**，在头顶形成**正上方锥形盲区**。
   - 前视深度相机（`cat_depth`，`64×48`，`fovy=90°`，装于 `torso_link` 偏置 `(0.08, 0, 0.4)`）在进入低顶或临近地栏时，脚下地栏与头顶低梁完全离开视野。
   - 现有 `cat_online.py` 之所以能跨栏/钻顶，完全依赖 `OccupancyMapper` 在**世界坐标系**长期累积历史体素。
2. **对“零漂移全局 SLAM”的脆弱依赖**：
   - CAT 的占据预处理固定要求 `0.04 m` 体素分辨率。真机跨栏落地冲击极易引发 `5–10 cm` 瞬时里程计漂移或 `2–3°` 航向抖动——世界系体素地图会立刻出现**重影、栏杆变宽、低顶下移**，哪怕 Eikonal 耗时 `1 ms` 也会输出错误势场。
3. **10 Hz 物理采样空窗与动态物体残影**：
   - 真实 3D LiDAR（如 Mid-360）物理扫描周期为 `10 Hz`（`100 ms`），在 `50 Hz` 控制循环中存在连续 4–5 步无新观测空窗；同时动态行人会在静态体素图中留下脚踝残影（Stage 5 不得不手写 Dynablox `ever_free_2d` 与 `_static_bar_2d` 启发式规则清理）。
4. **现有 CAT 策略的无记忆与特权动力学缺失**：
   - 现有胜出权重 `v2 model_80.pt`（SHA256 `dd85b5d0…`）是纯前馈 MLP（`162 → 256-128-64 → 12`），Actor **完全看不到** Critic 中的 `root_local_vel(3)`、`feet_contact(2)`、`kp/kd/rfi` 以及多栏步态节奏；即使给予**离线真值势场**，其在双盲测紧间距四栏 `12 cm` 上也仅达 `63.3% (81/128)`。

### 1.3 性能提升诚实预测（立项前预期锁定）

| 评测场景 / 维度 | 相对「优化版局部 Eikonal (`~10–15 ms`)」的预测收益 | 相对「离线真值势场 `Oracle-PF (model_80)`」的预测 | 原因说明 |
| --- | --- | --- | --- |
| **名义静态 + 零漂移 10 Hz LiDAR** | **Stage A 持平（−3% ~ +1%）**<br>**Stage B 小幅反超（+3% ~ +8%）** | Stage A 上限受冻结 `model_80` 约束；Stage B 靠潜变量 $z_t$ 补齐速度/接触估计，有望在四栏反超 | 理想静态零漂移下显式几何本身已近最优，Stage A 目标是“无损替代建场”，Stage B 目标是“突破无记忆 MLP 上限” |
| **注入 SLAM 漂移（5–10 cm / 2–3°）** | **显著大幅提升（预计 +25% ~ +50%）** | — | 显式世界系地图重影崩塌；自我中心 RFWM 仅用短程 20 ms 位姿增量，天然抗漂移 |
| **纯前视深度相机（Depth-only, `64×48`）** | **显著提升（预计 +15% ~ +35%）** | 逼近 LiDAR 水平 | 无需 360° 昂贵雷达；GRU 记忆 + 前向预测主动保持脚下/头顶盲区几何 |
| **传感器降频（5 Hz）或 200–300 ms 丢帧** | **显著提升（跌倒率大幅下降）** | — | 世界模型在无新帧时以 50 Hz 结合动作 $a_{t-1}$ 连续外推势场 |
| **动态障碍近距穿行** | **中等提升（免静态地图残影）** | — | 无需依赖手写脚踝体素清除启发式 |
| **全局死胡同绕路（`s1/s3/u2`）** | **不预期单靠局部 RFWM 提升** | — | 属于全局拓扑问题，明确由上层 P3/P4/P5 规划器负责 |

---

## 2. 系统定位与 Route A v1.0.0 集成边界

**硬边界原则**：RFWM **不替代** P3/P4/P5 上层稀疏图/体素重规划器，而是作为**低层 CAT 全身通行模块的感知-动力学潜世界模型**嵌入 Route A 闭环。

```mermaid
flowchart LR
    subgraph HighLevel["上层规划与监督（沿用 v1.0.0）"]
        Plan["P3/P4/P5 稀疏图重规划与动态监督器<br/>输出: subgoal_xy, ExpertMode"]
    end

    subgraph Sensors["机载原始传感器（机器人局部系）"]
        Extero["10 Hz 局部外感知 e_t<br/>LiDAR 128x32 距离图 / Depth 64x48"]
        Proprio["50 Hz 本体 p_t + 上步动作 a_{t-1}<br/>+ 20 ms 短程位姿增量 du_t"]
    end

    subgraph RFWM["低层循环势场世界模型 RFWM（50 Hz, <2 ms）"]
        Enc["轻量 2D 编码器"]
        GRU["GRU 确定性隐状态 h_t (256d)<br/>无新帧时 mask=0 纯本体/动作滚动"]
        RSSM["轻量潜变量 z_t (32d)<br/>Prior p(z|h) vs Posterior q(z|h,e)"]
        HeadPF["显式头: 77d 身体势场 (gf, bf, sdf)"]
        HeadDyn["显式头: root_vel(3), contact(2)"]
        HeadWM["世界模型头: 预测 p_{t+1}, pf_{t+1}, pf_{t+5}"]
    end

    subgraph LowLevel["低层执行与安全交接（沿用 v1.0.0）"]
        CAT["CAT 通行策略<br/>Stage A: 冻结 model_80 (162d)<br/>Stage B: 残差融合 (162d + z_t + v_hat)"]
        Unitree["Unitree Velocity v0 (Walk/Stand)"]
        Handoff["BidirectionalHandoffMixer (blend=10)"]
    end

    Extero --> Enc --> GRU
    Proprio --> GRU
    Plan -->|"局部子目标 g_local"| GRU
    GRU --> RSSM
    GRU --> HeadPF
    RSSM --> HeadPF
    RSSM --> HeadDyn
    RSSM --> HeadWM
    HeadPF -->|"77d 预测势场"| CAT
    RSSM -.->|"Stage B: stop_grad(z_t)"| CAT
    HeadDyn -.->|"Stage B: v_root_hat"| CAT
    CAT --> Handoff
    Unitree --> Handoff
```

### 两种可切换部署形态

- **Mode 1（主研创新模式：去低层 Eikonal 建场）**：进入 `CAT_TRAVERSAL` 后完全不依赖后台 Eikonal 势场，由 50 Hz RFWM 直接从局部传感器帧 + 本体 + `subgoal_xy` 预测 77 维身体势场（及 Stage B 隐变量 $z_t$）。上层若仍需全局死胡同换路，可在后台仅维护极轻量 2D/粗粒度占据栅格（如 `0.10–0.12 m` 体素，算力降低 `> 15×`），彻底解耦“低层全身避障精度”与“上层拓扑换路”。
- **Mode 2（工程混合备选：50 Hz 潜状态预测补帧器）**：保留低频（如 `5–10 Hz`）局部建场作为锚点输入，在两帧建场间隙由 RFWM 以 `50 Hz` 做动作条件潜状态外推，直接消除 `10 Hz` 频差与偶发高场龄。

---

## 3. 精确输入/输出与张量契约

所有坐标均定义在**当前机器人偏航对齐局部系（yaw-aligned base frame）**，彻底消除对全局世界系零漂移位姿的依赖。

### 3.1 输入张量定义

1. **50 Hz 本体与指令流 $p_t \in \mathbb{R}^{88}$**：
   - 严格复用 [cat_observation.py](../../../src/embodied_learning/tasks/cat_observation.py#L124-L140) 前 `85` 维：
     `gyro(3)` + `gravity(3)` + `joint_pos_rel(23)` + `joint_vel(23)` + `last_actions(12)` + `targets(12)` + `actor_command(4)`（`[move_flag, dx, dy, 0]`）+ `foot_height(1)` + `gait_phase(4)`（精确合计 `85` 维，实现时以 `actor[:, :85]` 统一对齐）；
   - 拼接**局部子目标相对向量** `goal_local_xy_dist(3)`：`[Δx_goal, Δy_goal, clip(dist, 0, 5.0)]`（定义在当前机头坐标系下，用于指导 Eikonal 测地方向 `gf` 预测）。
2. **50 Hz 短程运动补偿增量 $\Delta u_t \in \mathbb{R}^{4}$**：
   - `[Δx_step, Δy_step, sin(Δψ_step), cos(Δψ_step)]`，表示 `t-1 → t`（仅 `20 ms`）的局部躯干位移与偏航增量。
   - **关键工程考量**：训练时叠加高幅随机漂移与标度噪声（模拟真实腿式里程计/IMU 短程误差，而非真值定位），且由于只用 20 ms 增量 + 10 Hz 外感知持续校正，误差不会像全局体素地图那样永久累积成重影。
3. **10 Hz 异步局部外感知流 $e_t$ + 到达标志 `(sensor_valid_t, sensor_age_t)`**：
   - **模式 L（球面 LiDAR 距离图，优先验证）**：直接把 [cat_sensors.py](../../../src/embodied_learning/simulators/mjlab/cat_sensors.py#L21-L36) 的 `cat_lidar`（`128×32`）组织为 **2 通道环形距离图** `I_lidar ∈ R^{2×32×128}`：
     - 通道 0：归一化距离 `clip(d / max_range, 0, 1)`（有效非自身/非地面障碍回波，未命中置 `1.0`）；
     - 通道 1：有效掩码（区分障碍命中 `1.0`、确认自由 `0.0`、自身遮挡/无效 `-1.0`）。
     - 编码器使用**水平循环填充（circular padding on azimuth）的 3 层轻量 2D CNN**（输出 `e_t ∈ R^{128}`），参数量 `< 150K`，无需任何体素化或 PointNet 邻域搜索。
   - **模式 D（前视深度图，核心低成本卖点）**：直接消费 `cat_depth`（`64×48`）为 `I_depth ∈ R^{2×48×64}`（归一化深度 + 有效掩码 + 模拟真实深度缺失/边缘噪点），经 3 层轻量 2D CNN 编码为 `e_t ∈ R^{128}`。
   - **10 Hz 异步门控**：仅在传感器刷新步（每 5 步，或随机 4–10 步模拟丢帧/抖动）执行 CNN 前向并置 `sensor_valid_t = 1`；其余 `4/5` 的 50 Hz 控制步直接复用 `e_t = 0, sensor_valid_t = 0`（并传入归一化 `sensor_age_t ∈ [0, 1]`），**80% 控制步连 CNN 都不用跑**，极致压低机载算力！

### 3.2 网络结构：轻量循环世界模型（RFWM）

借鉴 **PIE（CoRL 2024）隐-显双头估计** 与 **WMP / WM-LOCO（RSSM 潜动力学）**，但刻意砍掉昂贵的图像/点云像素级解码器，改用 **3D 身体势场 + 潜动力学转移** 作为监督：

1. **确定性循环骨干（GRU）**：
   $$
   h_t = \text{GRU}\big(h_{t-1},\; \text{MLP}_{in}([p_t, \Delta u_t, \text{sensor\_valid}_t \cdot e_t, \text{sensor\_valid}_t, \text{sensor\_age}_t])\big), \quad h_t \in \mathbb{R}^{256}
   $$
   - 切入 `CAT_TRAVERSAL` 之前，在 `UNITREE_WALK` 临近交接的最后 `0.5 s`（25 步）提前“热身”运行 RFWM（不接管控制），确保交接瞬间 `h_t` 已经装入前方障碍记忆，彻底避免冷启动黑屏！
2. **先验-后验潜状态（Light RSSM / VAE）**：
   - **先验（纯动态/无新帧外推）**：$p_\theta(z_t \mid h_t) = \mathcal{N}(\mu^{\text{prior}}_t, \sigma^{\text{prior}}_t)$，$z_t \in \mathbb{R}^{32}$
   - **后验（融合新传感器帧）**：$q_\phi(z_t \mid h_t, e_t) = \mathcal{N}(\mu^{\text{post}}_t, \sigma^{\text{post}}_t)$
   - 当 `sensor_valid_t = 1` 时采样/取均值自后验 $q_\phi$；当 `sensor_valid_t = 0`（10 Hz 传感器空窗或丢帧）时自动切换先验 $p_\theta(z_t \mid h_t)$！
3. **三个轻量输出头（均为 2 层 MLP，ELU）**：
   - **头 1 — 显式 3D 身体势场头** $\hat{f}_t = g_{\text{pf}}(h_t, z_t) \in \mathbb{R}^{77}$：
     严格按 `G1_BODY_SCHEMA`（[g1.py](../../../src/embodied_learning/robots/g1.py#L8-L20)）11 个身体关键点与 `GROUPS`（[cat_observation.py](../../../src/embodied_learning/tasks/cat_observation.py#L11-L26)）顺序输出 `(gf, bf, sdf)`：
     - `gf`（33 维）：机器人局部系下 11 点引导速度向量；
     - `bf`（33 维）：近障排斥方向向量（仅在 `sdf < 0.5` 非零）；
     - `sdf`（11 维）：截断有符号距离 `[-1.0, 0.5]`。
   - **头 2 — 显式特权动力学头** $(\hat{v}_{\text{root}, t}, \hat{c}_{\text{feet}, t}) = g_{\text{dyn}}(h_t, z_t)$：
     预测根部局部线速度 `root_local_vel(3)` 与双脚接触概率 `feet_contact(2)`（标签直接取自现有 250 维 Critic 观测，零额外仿真开销）。
   - **头 3 — 世界模型前向预测头（核心正则与前瞻表征）**：
     给定当前潜态与刚执行动作 $(h_t, z_t, a_t)$：
     - **单步转移**：预测下一控制步（`+20 ms`）的本体变化 $\Delta \hat{p}_{t+1}$ 与势场 $\hat{f}_{t+1}$；
     - **短程前瞻**：预测 `+100 ms`（`t+5`，正好跨越一个 10 Hz 传感器周期！）的 77 维势场 $\hat{f}_{t+5}$ 与足/头最小净空 $\hat{d}_{\min, t+5}$。
     - **作用**：强迫 GRU 隐状态编码障碍的**相对运动速度与动作后果**（例如“当前提腿跨栏动作 $a_t$ 执行 100 ms 后，左脚相对地栏的 SDF 会如何变化”），而不只是做单帧回归拟合。

### 3.3 损失函数设计（针对 4 cm 精度边界的加权设计）

总损失（采用分块序列 BPTT，chunk 长度 `L = 64` 步 = `1.28 s`，覆盖完整跨栏步态周期）：

$$
\mathcal{L} = \mathcal{L}_{\text{pf}} + \lambda_{\text{dyn}}\mathcal{L}_{\text{dyn}} + \lambda_{\text{wm}}\mathcal{L}_{\text{wm}} + \lambda_{\text{kl}}\mathcal{L}_{\text{kl}}
$$

- **近障加权势场损失 $\mathcal{L}_{\text{pf}}$（极其关键）**：
  普通均匀 MSE 会被空旷区（`sdf = 0.5, bf = 0`）稀释，导致真正决定成败的**足部（索引 `3, 4`）与头部（索引 `0`）近障 0.30 m 区域**误差过大。因此对每个身体点 $k \in \{0,\dots,10\}$ 施加距离加权：
  $$
  w_k = w_{\text{body}}(k) \cdot \Big(1 + 4 \cdot \mathbb{I}[\text{sdf}^*_k < 0.35]\Big)
  $$
  其中 `head (0)`、`left_foot (3)`、`right_foot (4)` 的 $w_{\text{body}} = 2.0$，其余身体点为 `1.0`；并对 `gf` / `bf` 同时施加 **L1/Huber + 余弦方向损失**（防止 0.6 m/s 引导向量在栏顶处被 MSE 平均成零向量导致机器人停滞）。
- **特权动力学损失 $\mathcal{L}_{\text{dyn}}$**：`MSE(root_local_vel)` + `BCE(feet_contact)`，$\lambda_{\text{dyn}} = 0.5$。
- **世界模型前向预测损失 $\mathcal{L}_{\text{wm}}$**：`Huber(Δp_{t+1})` + `WeightedPF(f_{t+1})` + `0.5 * WeightedPF(f_{t+5})`，$\lambda_{\text{wm}} = 0.5$。
- **KL 平衡损失 $\mathcal{L}_{\text{kl}}$**（DreamerV3 风格 + free-bits `1.0 nat`）：
  $$\mathcal{L}_{\text{kl}} = 0.8\,\mathrm{KL}(\text{sg}(q_\phi) \parallel p_\theta) + 0.2\,\mathrm{KL}(q_\phi \parallel \text{sg}(p_\theta))$$
  保证先验 $p_\theta$ 追赶后验 $q_\phi$（使 10 Hz 空窗期间的外推质量高），同时避免强 KL 拉垮表征容量，$\lambda_{\text{kl}} = 0.05$。

---

## 4. 两阶段训练方案（零破坏保护 `v2 model_80.pt`）

严格遵循 [Route A 路线图](../plans/2026-12-03-g1-revised-roadmap.md) 第 3 节从 2026-11-25 负结果中总结的铁律：**绝不盲目用短步数冷启动破坏预训练步态**。

### Stage A：冻结策略 + 序列 DAgger 监督训练（先验证表征本身）

- **策略冻结**：完全锁定已双盲验收的 `v2 model_80.pt`（SHA256 `dd85b5d0…`），**无需修改 `SourcePPO`**。
- **双路数据采集与防分布偏移（Sequence DAgger）**：
  - 环境同时加载**离线预计算真值势场**（仅作为特权标签 `f_t*` 与 Critic 真值，**零 Eikonal 计算耗时**！）以及 **10 Hz 仿真传感器**（`cat_lidar` 或 `cat_depth`）。
  - **Round 0（纯专家轨迹）**：用 `model_80.pt` 在 `train_v2` 16 场景（含紧间距四栏 + 低顶 + 平地 + 随机偏航/局部子目标变体）采集约 `2000` 条完整 episode（`~400k` 步，仅需 `10 Hz` 采传感器）。
  - **Round 1–4（DAgger 在线纠偏）**：将当前 RFWM 预测的 $\hat{f}_t$ 直接喂给冻结 `model_80.pt` 跑 rollout（混合比例 $\beta$ 从 `0.5 → 0.0`），暴露预测误差引起的偏移状态，并用离线真值势场 $f_t^*$ 打标回灌训练缓冲（保留 `50%` 历史样本防遗忘）。
  - **训练期领域随机化（专门强化抗工程退化能力）**：
    - 传感器刷新周期在 `[4, 8]` 步随机抖动，随机丢帧概率 `10%`（最长 15 步 = `300 ms` 黑屏）；
    - 短程增量 $\Delta u_t$ 注入随机缩放 `±15%` 与高斯噪声；
    - 深度/LiDAR 注入真实测距噪声与随机像素/射线缺失（`5%`）。
- **算力与吞吐工程预算（`zjut` 单张 RTX 4090）**：
  - 采集阶段用 `num_envs = 32` 或 `64`（每 5 步才触发 1 次传感器读取），单轮采集 ~500 episodes 预计 `< 5 分钟`；
  - 训练阶段为纯离线序列小批量监督训练（`batch_size = 64 chunks × 64 steps`），`50 epochs` 预计 `< 15 分钟`，显存 `< 4 GB`。

### Stage B：Implicit-Explicit 策略残差微调（仅在 Stage A 过门禁后启动）

- **零破坏热启结构**：保持 `v2 model_80.pt` 的原有 `162 → 256-128-64 → 12` 全部权重不动，仅在第一层线性层右侧扩展输入列接 `stop_grad([z_t(32), v_root_hat(3), feet_contact_hat(2)])`（共 +37 维），并将**新增列权重初始化为全零**。
  - 效果：**第 0 步更新前，策略输出与 `v2 model_80.pt` 逐位完全等价**，彻底避免冷启动步态崩溃。
- **训练协议**：
  - 冻结 RFWM 编码器（或用极小 `lr=1e-5` 联合微调）；
  - 严格复用本项目已验收的 **同构 Critic 热启 + `critic_warmup=25` + `actor_kl_anchor_weight=0.015` + 长 rollout `160` 步**（[ppo.py](../../../src/embodied_learning/algorithms/ppo.py) / [brax_ppo.py](../../../src/embodied_learning/algorithms/brax_ppo.py)），让策略在保持零跌倒的前提下学会利用 $z_t$ 与 $\hat{v}_{\text{root}}$ 冲击紧间距四栏更高成功率。

---

## 5. 审稿人级实验矩阵与工程公平性协议

为了确保任何论文结论都经得起最挑剔的审稿人质询，本设计锁定如下**强制评测协议**：

### 5.1 必须包含的强基线与消融臂（共 7 臂，严格同初态配对）

| 编号 | 臂名称 | 感知与建场方式 | 策略 | 核心对照目的 |
| --- | --- | --- | --- | --- |
| **B0** | `Oracle-PF` | 离线真值势场 | 冻结 `model_80.pt` | 记忆缺失型策略的几何上限参考 |
| **B1** | `Explicit-Full-Eikonal` | 现有 5 m 网格 `126×126×56` CUDA Eikonal (10 Hz) | 冻结 `model_80.pt` | 本项目 v1.0.0 既有在线基线 |
| **B2** | **`Explicit-FastLocal-Eikonal`** | **工程优化强基线**：局部 `2.4 m` 窗口 (`61×61×46`) Eikonal + **仿真时钟严格同步（剥离 mjlab 调度抖动，固定 10 Hz / 仅计纯算法延迟 `10–15 ms`）** | 冻结 `model_80.pt` | **专门消除“只是基线工程太慢”的质疑！** |
| **A1** | `SingleFrame-MLP` | 当前单帧局部传感器 + 本体 MLP（无 RNN）→ 77d PF | 冻结 `model_80.pt` | 检验“无时序记忆”在脚下/头顶盲区的掉点幅度 |
| **A2** | `GRU-NoWM` | GRU 编码器（无 RSSM KL、无前向预测头）→ 77d PF | 冻结 `model_80.pt` | 剥离“纯 RNN 记忆”与“世界模型前向预测”各自贡献 |
| **M1** | **`RFWM-StageA`** | 完整 GRU + Light-RSSM + 前向预测头 → 77d PF | 冻结 `model_80.pt` | 检验世界模型表征能否无损替代 Eikonal 并在漂移/深度/丢帧下大幅胜出 |
| **M2** | **`RFWM-StageB`** | 完整 RFWM → 77d PF + `z_t` + `v_root_hat` | 残差微调 CAT | 检验隐-显潜表征能否反超 `Oracle-PF (model_80)` |

### 5.2 五大评测套件（全部使用严格零泄漏留出盲测集）

全部复用 `exact_initial_state_matched=true`、全分母计入失败、`noise_level=0.0` 名义物理基线 + 显式标注的专项扰动套件：

1. **Suite 1 — 静态名义盲测（`blind` + `blind_v2` 跨栏 + `1.35 m` 低顶，每格 `n=32`）**：验证 10 Hz 零漂移 LiDAR 下 M1 能否追平 B2/B0、M2 能否反超 B0。
2. **Suite 2 — SLAM 定位漂移压测（核心决胜实验）**：注入每米 `0 / 3 / 6 / 10 cm` 位置随机游走 + `0° / 1.5° / 3°` 航向抖动，直接对比 `B2 (FastLocal-Eikonal)` 与 `M1/M2` 的成功率衰减曲线。
3. **Suite 3 — 纯前视深度相机盲测（Depth-only, `64×48`）**：关闭 360° LiDAR，仅用前视深度相机跑连续跨栏与 `1.35 m` 低顶，直接对比 `B2`、`A1`、`A2`、`M1`。
4. **Suite 4 — 低频与丢帧外推压测**：将传感器降频至 `5 Hz`（200 ms 间隔）或随机注入 `200–300 ms` 连续黑屏，对比 `B2`、`A2` 与 `M1` 的存活率与跌倒率。
5. **Suite 5 — 端到端 Route A 闭环集成（P4 `s2/s3` + P5 `u1/u2/u3`）**：将 `M1/M2` 接入 `BidirectionalHandoffMixer` 与上层稀疏图重规划器，报告端到端成功率、碰撞率、跌倒率，以及**剥离仿真器后的纯感知+策略单步推理延迟 `P50 / P95 (ms)`**（目标 `< 2.0 ms` @ GPU）。

---

## 6. 工程实现模块规划与 Go / No-Go 止损门禁

### 6.1 模块边界（严格不污染现有 v1.0.0 稳定代码）

| 模块路径 | 职责 |
| --- | --- |
| `src/embodied_learning/perception/local_sensor_encoding.py` | 将 `cat_lidar` / `cat_depth` 原始输出转为标准化局部 2 通道张量 + 有效/缺失掩码 + 短程运动补偿与局部目标特征（纯 Torch，无 mjlab 依赖） |
| `src/embodied_learning/perception/fast_local_eikonal.py` | `Explicit-FastLocal-Eikonal` 工程强基线（局部滚动 XY 窗口 + 仿真时钟同步）与 `SlamDriftInjector` 漂移注入器（纯 Torch，无 mjlab 依赖） |
| `src/embodied_learning/policies/field_world_model.py` | `RecurrentFieldWorldModel`（Circular-CNN / Depth-CNN + GRU + Light-RSSM + 77d PF / Dyn / Forward-WM 三头 + 损失计算 + 零初始化 Stage B 残差包装） |
| `src/embodied_learning/tasks/cat_rfwm_adapter.py` | 推理适配器：管理 50 Hz 隐状态、10 Hz 异步门控、交接前 `0.5 s` 热身缓存，输出标准 162 维观测或 Stage B 扩展观测 |
| `tools/experiments/collect_rfwm_dataset.py` | 离线真值势场 + 10 Hz 仿真传感器序列采集与 DAgger 回灌脚本 |
| `tools/experiments/train_rfwm_stage_a.py` | Stage A 序列 BPTT 训练与开发集 (`dev_v2`) 中途选模脚本 |
| `tools/experiments/evaluate_rfwm_ablation.py` | 7 臂严格同初态配对评测（含 `FastLocal-Eikonal`、SLAM 漂移注入、Depth-only、丢帧压测与纯推理微基准） |
| `tests/test_field_world_model.py` | 单测：传感器编码、张量形状契约、10 Hz 掩码前向、先验/后验切换、近障加权损失、零初始化残差等价性、适配器热身与重置隔离 |
| `tests/test_fast_local_eikonal.py` | 单测：局部目标投影、滚动 XY 窗口（保留 Z 索引）、仿真时钟同步、SLAM 漂移一致性 |

### 6.2 Go / No-Go 门禁与止损规则

- **Gate 0（离线开环精度验证，预算 `< 0.5 天`）**：
  - 在留出 `dev_v2` 上验证：M1 对脚/头近障区（`sdf < 0.35 m`）的 SDF MAE `< 2.5 cm`、`gf` 方向误差 P50 `< 12°`，且在盲区帧（障碍离开当前扫描但仍在脚下/头顶）显著优于 `A1 (SingleFrame-MLP)`。不达标则优先排查坐标系对齐、$\Delta u_t$ 运动补偿与近障加权，不盲目进闭环。
- **Gate 1（Stage A 冻结策略闭环验收，预算 `2–3 天`）**：
  - **通过线**：在 Suite 1（名义 10 Hz LiDAR）上，M1 三栏盲测达 `≥ 75%`（接近 `model_80` 离线真值的 `84.4%`），且在 **Suite 2（SLAM 漂移 `6 cm`）或 Suite 3（Depth-only）或 Suite 4（`5 Hz` / 丢帧）** 中至少两项以显著配对优势战胜强工程基线 `B2 (FastLocal-Eikonal)`，同时 `M1 > A2 > A1` 消融梯度成立，纯推理耗时 `P95 < 3 ms`。
  - **止损线**：若经过 2 轮 DAgger 调优后，M1 在名义 10 Hz LiDAR 三栏仍 `< 65%`，或相对 `A2 (GRU-NoWM)` 零增益且在漂移/深度套件上无法显著超过 `B2`，则按预算止损归档负结果至 [CURRENT_STATUS.md](../../CURRENT_STATUS.md)，转向 Mode 2（50 Hz 潜状态外推补帧器）或纯工程局部窗口 Eikonal。
- **Gate 2（Stage B 潜变量联合微调，仅 Gate 1 通过后开启）**：
  - 验证 `M2 (RFWM-StageB)` 相比 `M1` 与 `B0 (Oracle-PF)` 在紧间距四栏 `12 cm` 盲测上取得正净胜且保持接近零跌倒，完成完整论文主表与消融表。
