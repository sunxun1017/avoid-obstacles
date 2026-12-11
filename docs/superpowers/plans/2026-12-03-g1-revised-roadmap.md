# G1 室内通行与动态避障：收敛路线图（Route A）

> 本文件作为当前可执行的主路线图，收窄并对齐 [室内导航与站立计划](2026-11-20-g1-indoor-navigation-and-standing.md) 与 [上层导航规划器方案](2026-11-20-g1-high-level-navigation-planner.md) 的细节规格。

## 1. 目标架构（Route A：系统闭环与导航）

- **最终交付形态**：**在线感知 + 稀疏图上层规划 + 2–3 个已验收低层专家（Unitree Velocity v0 行走/制动/站立 + CAT 通行专家）+ 显式安全交接**。
- **取消异构多专家混蒸**：不再强行把 12-DoF 势场控制的 CAT 与 29-DoF 速度控制的 Unitree（及两套不同 PD 增益）混合蒸馏进单个 BC/DAgger 学生策略。
- **同构蒸馏（Phase 2 可选扩展）**：如后续需要消除约 50 ms 的在线 Eikonal 建场开销，仅考虑“离线特权势场 CAT 教师 → 直接吃局部深度/体素观测的 CAT 学生”的**同构**蒸馏，不与 Unitree 混蒸。

## 2. 场景库收窄（10 类 → 4 类核心场景族）

先在 4 类最能检验“感知-选路-执行-交接”闭环价值的核心场景上收敛，复杂家具网格、倾斜低顶与死胡同探索放到二期扩展：

1. **连续地栏**：2–4 道连续地栏（含 12 cm 栏）的摆脚、整脚清栏与落脚衔接。
2. **物理可达的低顶通道**：先用运动学/动力学可达性标定 12-DoF 腿控（或开放腰部俯仰后）的稳定钻行高度下限，再按可行尺寸验收低姿入顶与顶下保持。
3. **跨 / 绕 / 钻多路径取舍区**：同一终点含跨栏、低顶、侧绕候选（及出口空间约束变体），检验上层稀疏图选路是否显著优于终点直给基线。
4. **普通走廊动态避障**：单受控障碍下的近距横穿减速、宽走廊静止障碍侧绕、窄走廊持续封堵安全停稳，以及晚发现（late-discovery）压力测试。

## 3. P2a 训练协议硬修正（基于 2026-11-25 负结果复盘）

2026-11-25 两轮补训（`24.5 万` 与 `65.5 万` 步）均明显逊于冻结 CAT，**明确禁止**继续使用以下做法：
- 禁止 `actor_only` 冷启动 Critic 却从第 1 步用噪声 advantage 更新预训练 Actor；
- 禁止 `40 steps`（0.8 s）短 rollout 覆盖多栏周期；
- 禁止亚百万步微调后直接送入留出评测。

后续 P2a 补训必须同时满足：
1. **Critic 继承或预热**：完整继承原 Critic，或冻结 Actor 单独预热 Critic 至价值估计稳定后再联合微调；
2. **长 rollout 与足量步数**：rollout 长度 ≥ 160 steps，总采样量达到千万级（`≥ 10M` transitions）；
3. **防遗忘约束与中途早停**：加入锚点场景混合或小权重 KL 锚定，设开发集中途检查点并与冻结 CAT 配对对照；若连续退化则按预算止损。
4. **低顶物理边界先标定**：在不开放腰部俯仰前，不强行以 12-DoF 腿控硬攻 `1.18 m` 低顶。

## 4. 阶段推进顺序

| 阶段 | 当前优先级 | 交付目标与验收条件 |
| --- | --- | --- |
| **Stage 1：P4a 走廊动态避障** | **v2 8 种子复测完成（39/40 安全）** | v1（12 种子）锁定 `ramp` 制动；v2（8 种子 × 5 场景）修正矢量限幅、内收子目标（`±1.12 m`）、标定 `ramp` 制动参数并开放 `STOP/UNAVAILABLE` 清空恢复后，`bypass` **`8/8`** 无碰撞到达，`crossing_near` 与 `crossing_late` 中 `predicted` **`8/8`** 到达（`instant` 出现选错侧碰撞），`blocked` **`8/8`** 安全停稳，新增 `crossing_conflict` 中 `direct` `8/8` 碰撞、`predicted` `7/8` 安全绕行、`instant` `8/8` 停等恢复。 |
| **Stage 2：P2a 跨栏修复与低顶下限标定** | **已完成（双盲测验收通过）** | 已完成 12-DoF 低顶物理可达性标定（`1.35–1.40 m` `16/16`、`1.30 m` `13/16`、`1.25 m` `1/16`、`≤1.22 m` `0/16`，锁定 12-DoF 低顶区间 `1.30–1.35 m`）与 PPO Critic 预热 / KL 锚定基础设施；经 Phase A（`v1 model_60` 三栏 `57/64` 但紧密四栏仅 `22/64`）诊断并补足紧间距多样性训练库后，锁定 **`v2 model_80.pt`（`dd85b5d0…`）**，在 `blind` + 全新 `blind_v2` 双盲测（同初态配对 `n=384`）取得三栏 **`108/128 (84.4%)`**（vs 冻结 `47/128`）、四栏 12 cm **`81/128 (63.3%)`**（vs 冻结 `26/128`）、锚点 **`128/128 (100%)`** 与全程 **`0` 跌倒**。 |
| **Stage 3：P2b / P4b 交接与 P3 扩展** | **已完成（交接与体素自动选路验收通过）** | 基于 `Unitree Velocity v0 (ramp)` 与 `v2 model_80.pt`，完成双向平滑混合交接器（`blend=10` 在 `hurdle_full_chain` `32/32`、`low_roof_full_chain` `32/32`、`cat_to_stand_indoor` `30/32`，`0` 跌倒）与 3D 占栅格自动选路（`P95 = 34.39 ms < 50 ms`、`4/4` 选路一致、四场景闭环 **`123/128 (96.1%)`** 12 s 全链路安全、全程 `0` 跌倒，显著优于直给 CAT `31/128` 与几何最短 `40/128`）。 |
| **Stage 4：P4 静态在线闭环** | **已完成（双缓冲在线 LiDAR 闭环验收通过）** | 已实现双缓冲零空窗异步目标切换、GPU `0.30 m` 足部势场与 `xyz_weights_v1` / `risk_guidance` 在线对齐，以及纯实测 3D 占栅格增量重规划器（`cat_online_planner.py`）。`zjut` RTX 4090 三场景（`s1` 遮挡死胡同、`s2` 在线跨栏、`s3` 遮挡多路径反悔低顶）× 8 种子同初态闭环中，规划最大 `P95 = 24.42 ms`（`< 50 ms`），`online_planned_double_buffer` 达成 **`23/24 (95.8%)`** 导航安全与 12 s 全链路站立（`s1 8/8`、`s2 7/8`、`s3 8/8`，`0` 黑屏、`0` 跌倒、`s1/s3` `16/16` 遮挡换路），显著优于直给 CAT（`5/24`）及单缓冲规划（`20/24`、`132` 步切换黑屏）。 |
| **Stage 5：P4 + P4a 动静统一在线闭环** | **已完成（8 种子配对验收，21/24 安全、0 碰撞）** | 已实现 [cat_unified_online_supervisor.py](../../../src/embodied_learning/tasks/cat_unified_online_supervisor.py)（Dynablox `ever_free_2d` 动态前景提取、`_static_bar_2d` 脚踝体素清理、`0.14 m` 锚点滞留推广与同模式交接、时间索引 `0.72 m` 预进入持有与防抖 `STOP` 机制）及 [evaluate_p5_unified_online.py](../../../tools/experiments/evaluate_p5_unified_online.py)。`zjut` RTX 4090 三场景 × 3 臂 × 8 种子（72 局）中，**`online_unified_predicted` 取得 `21/24 (87.5%)`（`u1 7/8`、`u2 6/8`、`u3 8/8`）、`0/24` 碰撞、`0` 黑屏、`0` abort、`planner_max_p95 = 24.78 ms`、`supervisor_max_p95 = 10.06 ms`**（显著优于 `online_static_only` `10/24` / `12` 碰；`u1 s=6/8` 存在 1 例并发 `hold=2` 跌倒，单集复测通过）。 |

## 5. 阶段执行记录

- **2026-12-03 Stage 1（P4a v1，12 种子 & v2，8 种子，zjut RTX 4090）**：
  - v1：[summary.json](../../../runs/g1-p4a-unitree-corridor-20261203/summary.json) · [checks.json](../../../runs/g1-p4a-unitree-corridor-20261203/checks.json)（`ramp` 将中位制动距离压至 `0.234 m`）。
  - v2：[summary.json](../../../runs/g1-p4a-unitree-corridor-20261203-v2/summary.json) · [checks.json](../../../runs/g1-p4a-unitree-corridor-20261203-v2/checks.json)（修正控制矢量限幅与航向限速、子目标内收至 `±1.12 m`、用实测 `ramp` 距离重标定 `decide()`、`STOP/UNAVAILABLE` 清空恢复并加入 `crossing_conflict`；`predicted` 在 5 场景共 `39/40` 安全，`bypass`/`crossing_near`/`crossing_late` 全 `8/8` 无碰撞到达，`blocked` `8/8` 安全停稳；下一步进入 **Stage 2：在 `zjut` GPU 推进 P2a 连续跨栏 Critic 预热 + 长 rollout 重训与低顶可达下限标定**）。
- **2026-12-03 Stage 2 Phase 1（12-DoF 低顶标定与 PPO 基础设施）**：完成 [summary.json](../../../runs/g1-cat-low-roof-calibration-20261203/summary.json) 与 [ppo.py](../../../src/embodied_learning/algorithms/ppo.py) / [brax_ppo.py](../../../src/embodied_learning/algorithms/brax_ppo.py) 改动。12-DoF 静态运动学极限在踝俯仰饱和前为 `1.1094 m`，闭环冻结 CAT 在 `1.35–1.40 m` 稳定 `16/16`、`1.30 m` 为 `13/16`、`1.25 m` 为 `1/16`、`≤1.22 m` 为 `0/16`；锁定 12-DoF 低顶区间至 `1.30–1.35 m`。
- **2026-12-03 Stage 2 Phase 2（P2a 连续跨栏重训 v1 / v2 与双盲测验收）**：使用 [train_p2a_hurdle_expert.py](../../../tools/experiments/train_p2a_hurdle_expert.py) 从 `b714ebd2…` 同构热启 Critic 预热 + KL 锚定重训：v1 Phase A `model_60.pt`（[v1 eval_blind.json](../../../runs/g1-p2a-hurdle-retrain-20261203/eval_blind.json)）将盲测三栏推升至 `57/64`，并暴露紧间距（`0.70 m`）12 cm 四栏不足（`22/64`）；针对性扩建 `0.64–1.09 m` 多样化紧间距四栏库并重训 v2（`4.10M` 步）后，按 `dev_v2`（[eval_dev_v2.json](../../../runs/g1-p2a-hurdle-retrain-20261203-v2/eval_dev_v2.json)）锁定 **`v2 model_80.pt`**（[model_80.pt](../../../runs/g1-p2a-hurdle-retrain-20261203-v2/train/model_80.pt)，SHA256 `dd85b5d0…`），在 [v2 eval_blind.json](../../../runs/g1-p2a-hurdle-retrain-20261203-v2/eval_blind.json) 与 [eval_blind_v2.json](../../../runs/g1-p2a-hurdle-retrain-20261203-v2/eval_blind_v2.json) 合计 `384` 局同初态盲测中，实现 **`0` 跌倒**、三栏 **`108/128 (84.4%)`**（vs 冻结 `47/128`）、四栏 12 cm **`81/128 (63.3%)`**（vs 冻结 `26/128`）、双锚点 **`128/128 (100%)`**。
- **2026-12-04 Stage 3（P2b/P4b 双向交接与 P3 3D 体素自动选路，zjut RTX 4090）**：
  - Step 3.1：实现 [cat_expert_handoff.py](../../../src/embodied_learning/policies/cat_expert_handoff.py) 并运行 [evaluate_p2b_p4b_handoffs.py](../../../tools/experiments/evaluate_p2b_p4b_handoffs.py)（[summary.json](../../../runs/g1-p2b-p4b-handoffs-20261203/summary.json)）：`smooth (blend=10)` 在 `hurdle_full_chain` 达成 `32/32`、`low_roof_full_chain` `32/32`、`cat_to_stand_indoor_chain` `30/32`，全程 `0` 跌倒，`h1/h2` 与终点切换指令跳转显著低于 `direct`。
  - Step 3.2：实现 [cat_static_route_generator.py](../../../src/embodied_learning/tasks/cat_static_route_generator.py) 并运行 [evaluate_p3_static_routing.py](../../../tools/experiments/evaluate_p3_static_routing.py)（[summary.json](../../../runs/g1-p3-static-routing-20261203/summary.json)）；根据闭环实测锁定 `hurdle/roof_min_corridor_width_m = 1.80 m`（拒收 `1.50 m` 窄通道 OOD）并为 `duck` 增加中轴靶点过滤与弦净空 `_rdp_safe` 简化；4 场景最大规划 `P95 = 34.39 ms`，`4/4` 自动选路符合预期，闭环 `planned_multi_expert` 合计 **`123/128 (96.1%)`** 12 s 安全全链路通过、全程 **`0` 跌倒**（vs `direct_goal_cat` `31/128`、`geometric_shortest` `40/128`）。下一步进入 **Stage 4（P4 双缓冲异步在线闭环）**。
- **2026-12-04 Stage 4（P4 双缓冲异步在线 LiDAR 闭环与增量重规划，zjut RTX 4090，8 种子配对）**：
  - 核心改动：[online_field.py](../../../src/embodied_learning/perception/online_field.py)、[field_worker.py](../../../src/embodied_learning/perception/field_worker.py)、[async_field.py](../../../src/embodied_learning/perception/async_field.py)（`double_buffer_goal_switch=True` + `out_raw_occupied` + `source_interpolation="xyz_weights_v1"`）、[cat_online.py](../../../src/embodied_learning/tasks/cat_online.py)（`rebuild_guidance_gpu` `0.30 m`）、[cat_traversal.py](../../../src/embodied_learning/tasks/cat_traversal.py)（允许在线部署开启 `risk_guidance`）、[cat_online_planner.py](../../../src/embodied_learning/tasks/cat_online_planner.py) 与 [evaluate_p4_online_closed_loop.py](../../../tools/experiments/evaluate_p4_online_closed_loop.py)。
  - 实测结果（[summary.json](../../../runs/g1-p4-online-closed-loop-20261204/summary.json)，`exact_initial_state_matched=true`）：`online_planned_double_buffer` 在 `s1` 取得 **`8/8`**（`0` 黑屏、`inv=8/8`、`P95=13.01 ms` vs 直给 CAT `0/8`、单缓冲 `8/8` 黑屏 `57` 步）、`s2` **`7/8`**（`0` 黑屏、`P95=24.41 ms` vs 直给 CAT `5/8`、单缓冲 `7/8` 黑屏 `10` 步）、`s3` **`8/8`**（`0` 黑屏、`inv=8/8`、`P95=24.42 ms` vs 直给 CAT `0/8`、单缓冲 `5/8` 黑屏 `65` 步），合计 **`23/24 (95.8%)`** 12 s 全链路安全且 `0` 跌倒、`0` 黑屏、最大规划 `P95 = 24.42 ms < 50 ms`。下一步可推进动静统一在线闭环整合或 Phase 2 扩展。
- **2026-12-11 Stage 5（P4 + P4a 动静统一在线闭环，zjut RTX 4090，8 种子配对）**：
  - 核心改动：实现 [cat_unified_online_supervisor.py](../../../src/embodied_learning/tasks/cat_unified_online_supervisor.py)、[evaluate_p5_unified_online.py](../../../tools/experiments/evaluate_p5_unified_online.py) 与 [test_p5_unified_online_closed_loop.py](../../../tests/test_p5_unified_online_closed_loop.py)（Dynablox `ever_free_2d` 动态前缀聚类、`_static_bar_2d` 脚踝体素清理、`0.14 m` 锚点滞留推广与同模式静态归档交接、时间索引 `0.72 m` 预进入持有及解耦 `field_goal_xy` / `walk_target_xy` 双缓冲接口）。
  - 实测结果（[summary.json](../../../runs/g1-p5-unified-online-20261211-v1/summary.json)，`exact_initial_state_matched=true`）：`online_unified_predicted` 在 `u1` 达成 **`7/8`**（`0` 碰、`1` 跌、`18.36 s` vs 静态规划 `0/8`）、`u2` 达成 **`6/8`**（`0` 碰、`0` abort、`27.44 s` vs 静态规划 `3/8`、`instant` `6/8` 含 `5` 局 `abort`）、`u3` 达成 **`8/8`**（`0` 碰、`0` 跌 vs 静态规划 `7/8`），合计 **`21/24 (87.5%)`**、`0/24` 碰撞、`0` 黑屏、`planner_max_p95 = 24.78 ms`、`supervisor_max_p95 = 10.06 ms`；本地全量 `pytest` **`796 passed`**。
- 详细规格与历史基线继续参见 [室内导航与站立计划](2026-11-20-g1-indoor-navigation-and-standing.md) 与 [上层导航规划器方案](2026-11-20-g1-high-level-navigation-planner.md)。
- 最新进度、实验数字与负结果归档见 [CURRENT_STATUS.md](../../CURRENT_STATUS.md)。
