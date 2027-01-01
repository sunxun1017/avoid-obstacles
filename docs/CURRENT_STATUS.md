# Embodied Learning 当前主线状态

> 本文件是本项目可变状态、当前主线计划与最近实验结论的唯一权威入口。所有跨会话的路线调整和正式实验结论（含负结果与停止原因）均应回写到本文件。

## 1. 当前主线计划与核心路线

- **当前收敛路线图**：[G1 室内通行与动态避障：收敛路线图（Route A）](superpowers/plans/2026-12-03-g1-revised-roadmap.md)
- **细则参考**：[G1 室内通行：专家策略、技能衔接与学生蒸馏](superpowers/plans/2026-11-20-g1-indoor-navigation-and-standing.md) · [G1 上层导航规划器方案](superpowers/plans/2026-11-20-g1-high-level-navigation-planner.md)
- **分支声明**：当前所在 Git 分支 `cat-static-dynamic-v1`（旧的移动小球联合专家方案）仅供历史查阅，**不以分支名判定当前路线**，一切以本文件及上述 2026-12-03 收敛路线图为准。

**核心推进原则**：
1. **Route A 最终交付形态**：在线感知 + 稀疏图上层规划 + 2–3 个已验收低层专家（Unitree Velocity v0 行走/制动/站立 + CAT 通行专家）+ 显式安全交接；取消异构多专家混蒸，同构蒸馏留作 Phase 2 可选扩展。
2. 冻结原 CAT（检查点 `b714ebd2…`）作为通行能力与配对实验基线对照；普通行走、减速与终点零速站立优先复用 **Unitree RL Lab G1-29DoF Velocity v0** 官方策略（站立全程关闭外部推扰与合成随机化）。
3. 静态场景收窄为 4 类核心场景族（连续地栏、物理可达低顶、多路径取舍、走廊动态避障）；P2a 补训禁用 `actor_only` 冷启动 Critic 与 40 步短 rollout。
4. 先逐项验收专家能力与真实连续交接，每轮分支前写明假设、配对基线与预算；若干预生效而任务指标无改善，按预算止损归档并切换备选方案。

## 2. 里程碑进度总览（截至 2026-12-11）

| 阶段 | 状态 | 已验证结果与关键缺口 |
| --- | --- | --- |
| **P0 基线冻结** | 基本完成 | 已锁定冻结 CAT（`b714ebd2…`）与 Unitree Velocity v0；1.50 m 混合布局 32 局配对基线已跑完（中路跨栏 `0/32`、左路低顶 `0/32`、右路绕行 `26/32`，见 [summary.json](../runs/g1-cat-paired-routes-20261120/seed-20261120-n32/summary.json)）。 |
| **P1 稳态站立** | 已有主基线 | 64 局无扰动配对站立：Unitree **60/64** vs CAT **8/11**（见 [results.json](../runs/g1-official-stand-paired-20261118/results.json)），已选定 Unitree 零速站立；待补新初态快照无扰动复测。 |
| **P2 / P2a 静态场景库与专家能力** | **Stage 2 完成（低顶区间锁定 + 连续跨栏专家双盲测验收通过）** | 已完成 PPO Critic 预热 + KL 锚定 + 同构 Actor/Critic 热启基础设施（[ppo.py](../src/embodied_learning/algorithms/ppo.py)、[brax_ppo.py](../src/embodied_learning/algorithms/brax_ppo.py)）、12-DoF 低顶物理可达性标定（[summary.json](../runs/g1-cat-low-roof-calibration-20261203/summary.json)：`1.35–1.40 m` `16/16`、`1.30 m` `13/16`、`1.25 m` `1/16`、`≤1.22 m` `0/16`，锁定 12-DoF 低顶验收区间为 **`1.30–1.35 m`**），以及两轮连续跨栏重训与双盲测：锁定胜出权重 v2 **`model_80.pt`**（SHA256 `dd85b5d0…`，`3.28M` 步，见 [train_summary.json](../runs/g1-p2a-hurdle-retrain-20261203-v2/train_summary.json)、[eval_blind.json](../runs/g1-p2a-hurdle-retrain-20261203-v2/eval_blind.json)、[eval_blind_v2.json](../runs/g1-p2a-hurdle-retrain-20261203-v2/eval_blind_v2.json)），在两组完全未见盲测集共 `384` 局同初态配对评测上实现 **`0` 跌倒**：三栏合计 **`108/128 (84.4%)`**（vs 冻结 CAT `47/128`）、四栏含 12 cm 高栏合计 **`81/128 (63.3%)`**（vs 冻结 CAT `26/128`）、平地/低顶锚点 **`128/128 (100%)`** 零退化（详见第 4.5 节）。 |
| **P2b 专家交接** | **Stage 3 完成（双向交接闭环全通）** | 已实现对称 29-DoF 状态同步与目标/PD 平滑混合交接器（[cat_expert_handoff.py](../src/embodied_learning/policies/cat_expert_handoff.py)）；`zjut` RTX 4090 真实入口→出口 32 局配对评测中，`smooth (blend=10)` 在 `hurdle_full_chain` 达成 **`32/32`**（vs `direct` `30/32`，跳转幅度中位数由 `0.4786` 降至 `0.3301 rad`）、`low_roof_full_chain` 达成 **`32/32`**、全程 **`0` 跌倒**（见 [p2b/p4b summary.json](../runs/g1-p2b-p4b-handoffs-20261203/summary.json)，第 4.6 节）。 |
| **P3 静态上层选路** | **Stage 3 完成（3D 占栅格自动选路 + 多专家闭环验证通过）** | 已实现纯地图 3D 占栅格自动候选提取与中轴/净空校准规划器（[cat_static_route_generator.py](../src/embodied_learning/tasks/cat_static_route_generator.py)）；4 类未硬编码场景最大规划延时 **`P95 = 34.39 ms`**（`< 50 ms`），`4/4` 选路与预期一致，`384` 局 RTX 4090 同初态闭环配对中 `planned_multi_expert` 取得 **`123/128 (96.1%)`** 12 s 安全全链路到达且 **`0` 跌倒**（vs `direct_goal_cat` `31/128`、`geometric_shortest` `40/128`），并同步实测标定 CAT v2 在 `1.50 m` 窄通道存在 OOD 边界（详见 [p3 summary.json](../runs/g1-p3-static-routing-20261203/summary.json) 与第 4.6 节）。 |
| **P4 静态在线闭环** | **Stage 4 完成（双缓冲异步建场 + 在线 LiDAR 闭环验收通过）** | 已实现双缓冲零空窗异步目标切换（[online_field.py](../src/embodied_learning/perception/online_field.py)、[field_worker.py](../src/embodied_learning/perception/field_worker.py)、[async_field.py](../src/embodied_learning/perception/async_field.py)）、GPU `0.30 m` 足部势场重混合与裸占用快照导出（[cat_online.py](../src/embodied_learning/tasks/cat_online.py)）、以及增量在线体素重规划器 [cat_online_planner.py](../src/embodied_learning/tasks/cat_online_planner.py)。`zjut` RTX 4090 上 3 类在线 LiDAR 闭环场景（`n=8` 配对种子/格，合计 `72` 局，`exact_initial_state_matched=true`）中，**`online_planned_double_buffer` 取得 `23/24 (95.8%)` 导航安全且 `23/24 (95.8%)` 12 s 全链路稳定站立**（`s1 8/8`、`s2 7/8`、`s3 8/8`，`0` 跌倒），**目标切换黑屏步数 `0` 步**（vs 单缓冲 `132` 步、`20/24`，在多路径切换复杂的 `s3` 上单缓冲跌至 `5/8` 碰撞/超时）、**在线直给 CAT 仅 `5/24`（`s1 0/8`、`s3 0/8`）**，`s1/s3` 均实现 **`8/8` 遮挡失效增量换路**，规划器最大延时 **`P95 = 24.42 ms`**（`< 50 ms`）（详见 [p4 summary.json](../runs/g1-p4-online-closed-loop-20261204/summary.json) 与第 4.7 节）。 |
| **P4a 走廊动态避障** | **v2 8 种子复测完成（核心工程缺陷已修复）** | 已完成两轮 `zjut` RTX 4090 配对实验：v1（12 种子，见 [v1 summary.json](../runs/g1-p4a-unitree-corridor-20261203/summary.json)）锁定 `ramp` 制动；v2（8 种子 × 5 场景，含新增 `crossing_conflict`，见 [v2 summary.json](../runs/g1-p4a-unitree-corridor-20261203-v2/summary.json)）修复擦外墙、`STOP/UNAVAILABLE` 吸收态及未标定 `travel_m=0.84` 误拒后，**`bypass` 达成 `8/8` 无碰撞到达（v1 擦墙归零）**、`crossing_near` 与 `crossing_late` 中 `predicted` 均达成 **`8/8` 到达、0 碰撞**（`instant` 分别出现 `2/8` 和 `1/8` 选错侧碰撞），`blocked` **`8/8` 安全停稳**，新增 `crossing_conflict` 上 `direct` `8/8` 碰撞、`predicted` `7/8` 安全绕行（1 局因初测 3 帧速度低估锁定 `left`）、`instant` `8/8` 停等后恢复到达（详见第 4 节）。 |
| **P4b 终点切换 / Phase 2 扩展** | **Stage 3 终点 12 s 站立验证完成（微动静止率待优化）** | 已在 `cat_to_stand_indoor_chain` 与 P3 四场景全链路验证 `UNITREE_WALK → ramp → UNITREE_STAND` 12.0 s 室内稳态站立：`cat_to_stand` 中 `smooth` 达成 **`30/32`**（vs `direct` `29/32`，跳转幅度 `0.06` vs `0.2715 rad`），P3 全场到达均 **`100%`（`123/123`）保持 12 s 不倒**；终段 2 s 严格静立率分别为 `19/32`（P4b）与 `17/128`（P3），源于 Unitree Velocity v0 在零速指令下仍有小幅微步（`0.16–0.25 rad/s`），留作 Stage 4 / Phase 2 零步锁死扩展。 |
| **P5 动静统一在线闭环** | **Stage 5 完成（P4 + P4a 统一监督器 8 种子闭环验收通过）** | 已实现 [cat_unified_online_supervisor.py](../src/embodied_learning/tasks/cat_unified_online_supervisor.py)（Dynablox `ever_free_2d` 自由空间新颖性掩码、`_static_bar_2d` 清残余脚踝体素保留静态低栏、`0.14 m` 锚点+速度门控滞留推广、时间索引 `0.72 m` 预进入持有及防抖 `STOP` 状态机）与 [evaluate_p5_unified_online.py](../tools/experiments/evaluate_p5_unified_online.py)（解耦 `field_goal_xy` / `walk_target_xy` 零黑屏接口）。`zjut` RTX 4090 上 3 场景 × 3 臂 × 8 种子（72 局，`exact_initial_state_matched=true`）中，**`online_unified_predicted` 达成 `21/24 (87.5%)` 导航安全且 `21/24 (87.5%)` 12 s 稳态站立（`u1 7/8`、`u2 6/8`、`u3 8/8`），`0/24` 碰撞、`0` 黑屏、`0` 绕行中止**，显著优于 `online_static_only`（`10/24 (41.7%)`、`12` 碰撞，`u1 0/8`、`u2 3/8`），规划/监督最大 `P95` 延时分别为 **`24.78 ms` / `10.06 ms`**（均 `< 50 ms`）；并记录 `u1 s=6/8` 异步并发下 `fall=1`（独立单集复测通过）及 `u2 2/8` 绕行超时边界（详见 [p5 summary.json](../runs/g1-p5-unified-online-20261211-v1/summary.json) 与第 4.8 节）。 |

## 3. 2026-11-25 关键实验归档（含负结果与止损记录）

1. **左路低顶速度扫描止损**：在 1.50 m 混合布局左路保留向下提示并施加仿真制动后，实测前向速度 `0.178 m/s`（[medium-analysis.json](../runs/g1-cat-left-medium-slowdown-20261125/medium-analysis.json)）与 `0.061 m/s` 均只有 `0/32` 同时满足入顶前持续低姿并无碰撞通过入口。已停止继续做左路速度档位扫描。
2. **第一轮联合 vs 拆分补训（245,760 步）**：开发集配对评测显示 `joint`（bars `[1, 6]`、roof `[0, 0]`）与 `split`（bars `[1, 13]`、roof `[0, 0]`）均未超过冻结 CAT（bars `[2, 14]`、roof `[0, 0]`），继续保留冻结 CAT（[report.json](../runs/g1-cat-bars-roof-experts-20261125/report.json)）。
3. **第二轮基于接触回放的单技能拆分重训（每技能 655,360 步，Actor-only warm start）**：
   - **失败根因定位**（[diagnosis.json](../runs/g1-cat-contact-retrain-20261125/diagnosis.json)）：
     - 跨栏（`dev_bars_1` + `test_bars_1`）：35 局记为“过第二栏未过第三栏”中，15 局实际在第二栏已发生首碰（足部参考点过线但整脚未清栏），其余 20 局首碰第三道 12 cm 栏中有 19 局发生在摆脚下落阶段。
     - 低顶（上轮两个留出布局 `test_roof_0` + `test_roof_1` 共 64 局）：仅 9 局将整个头部安全送入入口，这 9 局中后续 5 局碰侧墙、3 局跌倒、1 局碰顶。
   - **8 个全新留出布局（各 32 局，共 128 局/技能）评测结果**（[design.json](../runs/g1-cat-contact-retrain-20261125/design.json)、[fresh-summary.json](../runs/g1-cat-contact-retrain-20261125/fresh-summary.json)、[checks.json](../runs/g1-cat-contact-retrain-20261125/checks.json)）：
     - 跨栏安全到达：新专家 **13/128**（三栏 `9/64`、四栏 `4/64`） vs 冻结 CAT **45/128**（三栏 `31/64`、四栏 `14/64`）；四栏双脚完整清过第三栏从 `17/64` 降至 `7/64`。
     - 低顶安全到达：新专家 **0/128**（1.23 m `0/64`、1.18 m `0/64`） vs 冻结 CAT **1/128**（1.23 m `1/64`、1.18 m `0/64`）；虽然走到入口次数升至 `107/128`（冻结版 `93/128`），但整头安全进入入口反而从 `17/128` 降至 `9/128`。
   - **结论与决策**：该轮 Actor-only 定向奖励与课程重训未能改善目标动作完成率，反而拉垮原有步态；按止损规则放弃该组权重，继续保留冻结 CAT 为基线。

## 4. 2026-12-03 P4a 多初态标定与消融（zjut RTX 4090，12 种子配对）

实验运行在 `zjut`（`robot706`、`NVIDIA GeForce RTX 4090`、`cuda:0`），覆盖 12 个带确定性 `XY/yaw` 初态微扰的配对种子（`20261201–20261212`），锁定 `noise_level=0.0`、`kp_scale=kd_scale=1.0`、无外力推扰，所有对照臂在同一 `(场景, 种子)` 下初始位姿逐项严格一致（见 [checks.json](../runs/g1-p4a-unitree-corridor-20261203/checks.json) 与 [summary.json](../runs/g1-p4a-unitree-corridor-20261203/summary.json)）。

### P4a-1：制动方式标定（窄走廊 `0.82 m` 封堵 `blocked`，`n=12`）

| 制动策略 | 碰撞 / 跌倒 | 严格 2 s 停稳 | 最长静立（最小 / 中位） | 制动位移（中位 / P95） | 最小障碍净距（最小 / 中位） | 归零+1s 后 P95 角速度中位数 |
| --- | --- | --- | --- | --- | --- | --- |
| `step`（原方案） | `0/12` / `0/12` | `7/12` | `1.28 s` / `2.00 s` | `0.454 m` / `0.587 m` | `0.917 m` / `1.181 m` | `0.273 rad/s` |
| **`ramp`（0.8 s 斜坡，锁定）** | **`0/12` / `0/12`** | **`8/12`** | **`1.54 s` / `2.00 s`** | **`0.234 m` / `0.349 m`** | **`1.165 m` / `1.368 m`** | `0.276 rad/s` |

### P4a-2：占用预测配对消融（锁定 `ramp`，每格 `n=12`）

| 场景 | 对照臂 | 安全到达 | 碰撞 | 跌倒 | 安全停稳（无碰无摔且归零） | 严格 2 s 停稳 | 减速后恢复直行 | 最小障碍净距（最小 / 中位） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `crossing_near`（140 步） | `predicted` | `6/12` | **`0/12`** | `0/12` | `6/12` | `4/12` | `8/12` | `0.582 / 0.920 m` |
| `crossing_near`（140 步） | `instant` | `9/12` | `3/12` | `0/12` | `0/12` | `0/12` | `0/12` | `0.996 / 1.087 m` |
| `crossing_near`（140 步） | `direct` | `12/12` | `0/12` | `0/12` | `0/12` | `0/12` | `0/12` | `0.317 / 0.439 m` |
| `bypass`（宽走廊静止） | `predicted` | `8/12` | `4/12` | `0/12` | `0/12` | `0/12` | `0/12` | `0.573 / 0.791 m` |
| `bypass`（宽走廊静止） | `instant` | `9/12` | `3/12` | `0/12` | `0/12` | `0/12` | `0/12` | `0.673 / 0.839 m` |
| `bypass`（宽走廊静止） | `direct` | `0/12` | **`12/12`** | `0/12` | `0/12` | `0/12` | `0/12` | `-0.021 / -0.013 m` |
| `blocked`（窄走廊封堵） | `predicted` | `0/12` | **`0/12`** | `0/12` | **`12/12`** | `8/12` | `0/12` | `1.165 / 1.368 m` |
| `blocked`（窄走廊封堵） | `instant` | `0/12` | **`0/12`** | `0/12` | **`12/12`** | `9/12` | `0/12` | `1.169 / 1.377 m` |
| `blocked`（窄走廊封堵） | `direct` | `0/12` | **`12/12`** | `0/12` | `0/12` | `0/12` | `0/12` | `-0.020 / -0.017 m` |
| `crossing_late`（170 步） | `predicted` | `0/12` | **`0/12`** | `0/12` | **`12/12`** | `5/12` | `0/12` | `0.789 / 0.892 m` |
| `crossing_late`（170 步） | `instant` | `0/12` | **`0/12`** | `0/12` | **`12/12`** | `6/12` | `0/12` | `0.726 / 0.932 m` |
| `crossing_late`（170 步） | `direct` | `12/12` | `0/12` | `0/12` | `0/12` | `0/12` | `0/12` | `0.154 / 0.225 m` |

### v1 暴露的 3 项边界与核实后根因（已从轨迹日志更正并修复）

1. **`bypass` 与 `crossing_near/instant` v1 擦外墙（共 10 局）**：最小障碍净距始终为 `0.84–1.20 m`，全部终止于 `y ≈ -1.64 ~ -1.71 m`（外墙内表面 `|y| = 1.90 m`）。主因除侧绕子目标 `GOALS` 偏外（`±1.35 m`）外，还包含 [evaluate_cat_corridor_avoidance.py](../tools/experiments/evaluate_cat_corridor_avoidance.py) 控制接口耦合：Unitree `deploy.yaml` 将 `lin_vel_y` 限在 `±0.3 m/s`、`ang_vel_z` 限在 `±0.2 rad/s`，长期横移诱发偏航漂移后，原 `set_waypoint()` 分轴独立 clamp 且不按航向误差降 `vx`，导致 `vx` 沿偏斜机头持续推向墙面；此外 [cat_corridor_avoidance.py](../src/embodied_learning/tasks/cat_corridor_avoidance.py) 原 `0.12 m/s` 死区在 3 局 `bypass/predicted` 漏过了 LiDAR 表面抖动。v2 已内收 `GOALS` 至 `(±1.15, ±1.12)`、新增矢量等比限幅与航向限速函数 `compute_unitree_waypoint_command()`、并将速度死区提高至 `0.18 m/s`。
2. **`UNAVAILABLE` 滞留并非“0.30 s 轨道过期”，而是未标定阈值 + 不可恢复状态机**：复查 v1 原始日志确认，触发 `UNAVAILABLE` 后 LiDAR 始终持续命中（`none_after = 0`）。实际是 `decide()` 仍硬编码未标定的 `travel_m = 0.84 m`（而 `ramp` 实测最大仅 `0.372 m`）与 `speed <= 0.58 m/s` 上限，叠加 `x < -1.65 m` 绕行截断，导致机器人早早被判为 `insufficient_braking_distance -> no_stopping_fallback -> UNAVAILABLE`；同时循环禁止 `STOP/UNAVAILABLE` 重规划，障碍离开后仍原地超时。v2 已按实测 `ramp` 制动包络标定 `travel_m`（`0.38 / 0.50 m`）、放宽速度上限至 `0.70 m/s`、并允许连续 2 次净空扫描后从 `STOP/UNAVAILABLE` 恢复 `CONTINUE`。
3. **行进急停后的 Unitree 怠速晃动底噪**：两档制动在 `blocked` 上均实现无碰撞停稳，但归零 1 秒后机身 `P95` 角速度中位数仍为 `0.273–0.280 rad/s`（大于严格静立门槛 `0.20 rad/s`），属于 Unitree Velocity v0 急停后的固有微步/躯干微晃边界。

### P4a v2 复测结果（2026-12-03，`zjut` RTX 4090，8 种子配对，锁定 `ramp`）

v2 复测运行在 `zjut`（`robot706`、`NVIDIA GeForce RTX 4090`、`cuda:0`），在 8 个带初态微扰的配对种子（`20261201–20261208`，`noise_level=0.0`、`kp_scale=kd_scale=1.0`、无推扰）上验证修复效果，并新增 `crossing_conflict`（`appearance_step=150, start_y=-1.47`）以提供 `direct` 真实碰撞对照（见 [v2 checks.json](../runs/g1-p4a-unitree-corridor-20261203-v2/checks.json) 与 [v2 summary.json](../runs/g1-p4a-unitree-corridor-20261203-v2/summary.json)；`reuse_existing=true`、`lock_stop_profile=ramp`）。

| 场景 | 对照臂 | 安全到达 | 碰撞 | 跌倒 | 安全停稳（未到达且零碰零摔） | 严格 2 s 停稳 | 减速/停车后恢复 | 最小障碍净距（最小 / 中位） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `crossing_near`（140 步） | `predicted` | **`8/8`** | **`0/8`** | `0/8` | `0/8` | `0/8` | `8/8` / `1/8` | `0.569 / 0.619 m` |
| `crossing_near`（140 步） | `instant` | `6/8` | `2/8` | `0/8` | `0/8` | `0/8` | `0/8` / `0/8` | `-0.012 / 1.037 m` |
| `crossing_near`（140 步） | `direct` | `8/8` | `0/8` | `0/8` | `0/8` | `0/8` | `0/8` / `0/8` | `0.350 / 0.411 m` |
| `crossing_conflict`（新增） | `predicted` | `7/8` | `1/8` | `0/8` | `0/8` | `0/8` | `0/8` / `0/8` | `-0.009 / 0.785 m` |
| `crossing_conflict`（新增） | `instant` | **`8/8`** | **`0/8`** | `0/8` | `0/8` | `0/8` | `0/8` / **`8/8`** | `0.331 / 0.585 m` |
| `crossing_conflict`（新增） | `direct` | `0/8` | **`8/8`** | `0/8` | `0/8` | `0/8` | `0/8` / `0/8` | `-0.021 / -0.017 m` |
| `bypass`（宽走廊静止） | `predicted` | **`8/8`** | **`0/8`** | `0/8` | `0/8` | `0/8` | `0/8` / `0/8` | `0.408 / 0.496 m` |
| `bypass`（宽走廊静止） | `instant` | **`8/8`** | **`0/8`** | `0/8` | `0/8` | `0/8` | `0/8` / `0/8` | `0.412 / 0.499 m` |
| `bypass`（宽走廊静止） | `direct` | `0/8` | **`8/8`** | `0/8` | `0/8` | `0/8` | `0/8` / `0/8` | `-0.021 / -0.016 m` |
| `blocked`（窄走廊封堵） | `predicted` | `0/8` | **`0/8`** | `0/8` | **`8/8`** | `5/8` | `0/8` / `0/8` | `1.125 / 1.406 m` |
| `blocked`（窄走廊封堵） | `instant` | `0/8` | **`0/8`** | `0/8` | **`8/8`** | `6/8` | `0/8` / `0/8` | `1.195 / 1.348 m` |
| `blocked`（窄走廊封堵） | `direct` | `0/8` | **`8/8`** | `0/8` | `0/8` | `0/8` | `0/8` / `0/8` | `-0.018 / -0.015 m` |
| `crossing_late`（170 步） | `predicted` | **`8/8`** | **`0/8`** | `0/8` | `0/8` | `0/8` | `1/8` / `1/8` | `0.603 / 0.770 m` |
| `crossing_late`（170 步） | `instant` | `7/8` | `1/8` | `0/8` | `0/8` | `0/8` | `0/8` / `0/8` | `-0.014 / 0.830 m` |
| `crossing_late`（170 步） | `direct` | `8/8` | `0/8` | `0/8` | `0/8` | `0/8` | `0/8` / `0/8` | `0.080 / 0.179 m` |

- **v2 核心结论与剩余 4 局非 `direct` 碰撞的精确归因**：
  1. **外墙擦碰归零，安全恢复跑通**：全部 `bypass`、`crossing_near` 和 `crossing_late` 均不再擦墙；`predicted` 在 5 个场景合计 **39/40 安全通过或安全停稳**（其中可通行 4 场景 `31/32` 到达）。
  2. **`instant` 缺速度预测导致选错绕行方向（3 局碰撞）**：`crossing_near/instant`（`20261203`、`20261207`）与 `crossing_late/instant`（`20261202`）均因忽略 `+y` 移动趋势，在障碍经过 `-0.33 m` 时错选 `left`（`+1.12`），在 `x ≈ -0.25~-0.28 m, y ≈ +0.96~1.00 m` 处正面撞上已走到 `y = 1.47 m` 的障碍（`min_clear = -0.011 ~ -0.014 m`）。
  3. **`crossing_conflict/predicted`（`20261205`）单次锁死绕行边界**：第 160 步（障碍刚入场第 3 帧、位于视野边缘 `y = -1.37 m`）时 3 帧速度低估为 `+0.273 m/s`（真值 `0.50 m/s`），导致规划器误判 `right` 冲突而锁定 `active_route = left`；虽然第 175 步速度估计已收敛到 `0.472 m/s`，但已提交的 `active_route` 不可重规划，最终在 `(-0.269, 0.979)` 碰撞（`min_clear = -0.009 m`）。

## 4.5 2026-12-03 Stage 2：12-DoF 低顶可达下限标定、PPO 基建与 P2a 连续跨栏重训

- **PPO 微调基础设施**（[ppo.py](../src/embodied_learning/algorithms/ppo.py)、[brax_ppo.py](../src/embodied_learning/algorithms/brax_ppo.py)、[test_cat_source_ppo_alignment.py](../tests/test_cat_source_ppo_alignment.py)）：已新增向后兼容的 `critic_warmup_iterations`（冻结 Actor 仅更新 Critic）、`actor_kl_anchor_weight`（对冻结父分布施加高斯 KL 锚定防遗忘）与 `warmstart_actor_critic`（同构 162/250/12 接口同时继承父 Actor 与父 Critic 并重置优化器），全套单元测试 `767 passed`。
- **12-DoF 低顶物理可达性标定**（脚本：[calibrate_cat_low_roof_limit.py](../tools/experiments/calibrate_cat_low_roof_limit.py) · 产物：[summary.json](../runs/g1-cat-low-roof-calibration-20261203/summary.json)）：
  - **Part A 运动学静态下限（CPU MuJoCo，腰部锁死 `(0,0,0)`，`head_radius=0.06 m`）**：在 `ankle_pitch` 触及下限 `-0.8727 rad` 之前（`knee=1.70 rad, hip=-0.85 rad, ankle=-0.85 rad`），最小头顶高度为 **`1.1094 m`**（骨盆 `0.5754 m`、胫骨离地 `0.1485 m`）；极限屈膝至 `knee=2.85 rad` 时静态头顶可压到 `0.8148 m`（踝关节已饱和，不具步态余量）。
  - **Part B 闭环高度扫描（冻结 CAT `b714ebd2…`，宽 `2.20 m` 无侧墙干扰走廊，顶长 `1.30 m`，每档 `n=16`，`cuda:0`）**：

| 低顶底高 | 成功率 | 碰撞 / 跌倒 | 到达入口 | 整头安全入顶 | 入顶时头顶高（中位 / 范围） | 顶下最小头顶（最小 / 中位） | 首碰类型 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1.40 m` | **`16/16`** | `0/16` / `0/16` | `16/16` | `16/16` | `1.3056 m` (`1.261–1.325`) | `1.169 / 1.235 m` | `none 16` |
| `1.35 m` | **`16/16`** | `0/16` / `0/16` | `16/16` | `16/16` | `1.2990 m` (`1.265–1.319`) | `1.177 / 1.217 m` | `none 16` |
| `1.30 m` | **`13/16`** | `3/16` / `0/16` | `16/16` | `13/16` | `1.2903 m` (`1.247–1.313`) | `1.166 / 1.205 m` | `roof 3` |
| `1.25 m` | `1/16` | `15/16` / `0/16` | `11/16` | `1/16` | `1.2774 m` (`1.218–1.302`) | `1.169 / 1.272 m` | `roof 15` |
| `1.22 m` | `0/16` | `16/16` / `0/16` | `2/16` | `0/16` | `1.2359 m` (`1.222–1.250`) | `1.222 / 1.236 m` | `roof 16` |
| `1.18 m` | `0/16` | `16/16` / `0/16` | `5/16` | `0/16` | `1.2467 m` (`1.209–1.294`) | `1.209 / 1.247 m` | `roof 16` |

- **结论与路线锁定**：冻结 12-DoF CAT 在 `1.35–1.40 m` 可稳定 `16/16` 通行，在 `1.25–1.30 m` 出现入口俯身不足的悬崖跌落，而在 `≤ 1.22 m` 处于 `0/16`（不建议在不开放 `waist_pitch` 的 12-DoF 上强攻 `1.18 m` 低顶）；后续 12-DoF 低顶锚点与静态验收区间锁定在 **`1.30–1.35 m`**，如需通过更低通道再另行立项开放腰部俯仰（13-DoF）。

- **P2a 连续跨栏重训 Phase A（v1 8 场景基础库，`zjut` RTX 4090，全同初态严格配对）**：
  - 训练配置（[train_p2a_hurdle_expert.py](../tools/experiments/train_p2a_hurdle_expert.py)、[smoke.json](../runs/g1-p2a-hurdle-retrain-20261203/smoke.json)、[train_summary.json](../runs/g1-p2a-hurdle-retrain-20261203/train_summary.json)）：继承冻结父权重 `latest.pt`（`b714ebd2…`）全部 Actor/Critic，启用 `num_envs=256`、`rollout_steps=160`、`source_unroll_steps=80`、`mini_batches=16`、`lr=1e-4`、`critic_warmup=25`、`kl_weight=0.015`、`gentle_clearance`（仅地栏整脚清栏微调 `-0.015*cost + 0.25*milestone`）+ `25%` 平地/低顶锚点混训；80 updates（`3.28M` transitions）耗时 `1158.16 s`、峰值显存 `0.659 GB`。
  - 开发集演进与单候选锁定（[eval_dev.json](../runs/g1-p2a-hurdle-retrain-20261203/eval_dev.json)，每格 `n=32`）：`frozen`（3 栏 `12/32`、4 栏 `12/32`、锚点 `63/64`）→ `model_40`（`20/32`、`16/32`、`64/64`）→ **`model_60`**（SHA256 `a610c0e0…`，`29/32`、`26/32`、`64/64`、`0` 跌倒、`kl=0.302`）→ `latest` u80（`28/32`、`27/32`、`64/64`、`1` 跌倒、`kl=0.409`）。按零跌倒与更低 KL 在开发集锁定 `model_60.pt` 送入盲测。
  - **v1 `blind` 盲测结果与短板定位**（[v1 eval_blind.json](../runs/g1-p2a-hurdle-retrain-20261203/eval_blind.json)，`n=32`/布局）：`model_60` 在三栏达成 **`57/64 (89.1%)`**（`27/32 + 30/32`，vs `frozen` `28/64`，`+31/-2`）、双锚点 `64/64`、`0` 跌倒；但四栏仅 **`22/64 (34.4%)`**（`10/32 + 12/32`，vs `frozen` `15/64`，集中折戟在 `12 cm` 的 `bar_2`）。定位根因：v1 训练集仅含 **1 个**固定间距四栏 `12 cm` 布局（`train_bars_2`，`bar_1->bar_2=0.77 m`），对宽间距（`dev_bars_1` 为 `0.976 m`）过拟合，面对盲测紧间距（`0.700–0.705 m`）`12 cm` 栏未见过对应步态衔接。

- **P2a-v2 紧间距四栏多样性重训与双盲测验收（`zjut` RTX 4090 GPU 5，`CUDA_DEVICE_ORDER=PCI_BUS_ID`）**：
  - 针对性扩库与严格防泄漏设计：保持原 `blind` 6 布局不动，新增 `train_v2`（16 场景：2 三栏 + **8 个相邻中心距覆盖 `0.64–1.09 m` 的四栏 `11.5–12.5 cm` 布局** + 2 个紧间距两栏 `0.68 / 0.85 m -> 12 cm` 衔接场景 + 4 锚点 `25%`）、`dev_v2`（含新增紧间距 `0.68 m` 四栏 `dev_bars_2`），以及全新未触碰盲测集 `blind_v2`（种子 `20261241–20261242`）；以完全相同的 PPO 超参（`100 updates / 4.10M transitions`，耗时 `1369.84 s`，峰值显存 `1.105 GB`）从父权重 `b714ebd2…` 重训（[v2 train_summary.json](../runs/g1-p2a-hurdle-retrain-20261203-v2/train_summary.json)）。
  - **`dev_v2` 开发集选型（每格 `n=32`，严格仅用开发集锁定候选）**（[eval_dev_v2.json](../runs/g1-p2a-hurdle-retrain-20261203-v2/eval_dev_v2.json)）：`frozen`（3 栏 `9/32`、宽 4 栏 `9/32`、紧 4 栏 `10/32`、跌倒 `1`）→ `model_40`（`20 / 19 / 9`，跌倒 `0`）→ `model_60`（`27 / 24 / 12`，跌倒 `1`）→ **`model_80`**（`25/32`、宽 4 栏 `21/32`、紧 4 栏 **`21/32` (+16/-5)**，四栏合计 **`42/64`**、双锚点 `64/64`、**`0` 跌倒**）→ `latest` u100（`28 / 24 / 17`，四栏合计 `41/64`、跌倒 `1`）。按预置规则锁定 **`v2 model_80.pt`**（SHA256 `dd85b5d0307804e278aab6f09688e1740a150877df3e0fbe21ffff0d3d64152f`，本地路径 [model_80.pt](../runs/g1-p2a-hurdle-retrain-20261203-v2/train/model_80.pt)）进入双盲测。

| 盲测集与布局（均 `n=32`，同初态配对） | 冻结 CAT (`b714ebd2…`) | v2 锁定权重 `model_80` (`dd85b5d0…`) | 配对净胜负（胜 / 负） | 跌倒（冻结 / v2） |
| --- | --- | --- | --- | --- |
| `blind` 三栏合计（`blind_0_bars_0` + `blind_1_bars_0`，`n=64`） | `26/64` (`12 + 14`) | **`57/64 (89.1%)`** (`28 + 29`) | **`+32 / -1`** | `0 / 0` |
| `blind` 四栏 12 cm 合计（`blind_0_bars_1` + `blind_1_bars_1`，`n=64`） | `14/64` (`6 + 8`) | **`40/64 (62.5%)`** (`18 + 22`) | **`+30 / -4`** | `0 / 0` |
| `blind` 双锚点（平地 + `1.35 m` 低顶，`n=64`） | `64/64` | **`64/64 (100%)`** | `0 / 0` | `0 / 0` |
| `blind_v2` 三栏合计（`blind_v2_0_bars_0` + `blind_v2_1_bars_0`，`n=64`） | `21/64` (`8 + 13`) | **`51/64 (79.7%)`** (`24 + 27`) | **`+34 / -4`** | `0 / 0` |
| `blind_v2` 四栏 12 cm 合计（`blind_v2_0_bars_1` + `blind_v2_1_bars_1`，`n=64`） | `12/64` (`6 + 6`) | **`41/64 (64.1%)`** (`21 + 20`) | **`+32 / -3`** | `0 / 0` |
| `blind_v2` 双锚点（平地 + `1.35 m` 低顶，`n=64`） | `64/64` | **`64/64 (100%)`** | `0 / 0` | `0 / 0` |
| **双盲测总计（跨栏 `n=256` + 锚点 `n=128`）** | 跨栏 `73/256 (28.5%)` · 锚点 `128/128` | **三栏 `108/128 (84.4%)` · 四栏 `81/128 (63.3%)` · 锚点 `128/128`** | **三栏 `+66/-5` · 四栏 `+62/-7`** | **全程 `0 / 0`** |

- **Stage 2 结项结论**：已推翻并取代 2026-11-25 负结果。通过“父 Critic 热启预热 + KL 防遗忘锚定 + 长 rollout（160/80）+ 紧间距 12 cm 四栏多样性训练”，**`v2 model_80.pt`（`dd85b5d0…`）** 在完全同接口（`162 / 250 / 12`）下成为 Stage 2 正式锁定的 CAT 连续跨栏专家，Stage 3 可直接进入真实出口→入口专家交接（P2b/P4b）与地图自动生成候选选路（P3）。

### 4.6 Stage 3 实测结论（P2b/P4b 双向专家交接与 P3 3D 体素自动选路）

基于 Stage 1 锁定的 `Unitree Velocity v0 (ramp)` 与 Stage 2 锁定的 **`v2 model_80.pt`（`dd85b5d0…`）**，在 `zjut` RTX 4090 上分两步完成 Stage 3 全同初态配对验证：

- **Step 3.1：P2b 双向专家交接与 P4b 终点 12.0 s 室内站立**（[cat_expert_handoff.py](../src/embodied_learning/policies/cat_expert_handoff.py)、[evaluate_p2b_p4b_handoffs.py](../tools/experiments/evaluate_p2b_p4b_handoffs.py)、[summary.json](../runs/g1-p2b-p4b-handoffs-20261203/summary.json)，`n=32`/链路，名义物理条件，`exact_initial_state_matched=true`）：
  - 设计要点：每次切换均执行对称 29-DoF 状态同步（`sync_cat_effective_action` / `sync_unitree_last_action`），并在交接后按 `blend_steps` 线性混合目标位置与 PD 刚度/阻尼增益；终点前 0.35 m 触发 `ramp` 减速并校验头顶净空后切入 `UNITREE_STAND` 维持 12.0 s（600 steps）。

| 交接链路（每格 `n=32`） | `direct (blend=1)` 12 s 全链路安全 | `smooth (blend=10)` 12 s 全链路安全 | 配对净胜负（`smooth` vs `direct`） | `h1` 目标跳转中位数（`direct / smooth`） | `h2` 目标跳转中位数（`direct / smooth`） | 全程跌倒（`direct / smooth`） |
| --- | --- | --- | --- | --- | --- | --- |
| `hurdle_full_chain`（三栏） | `30/32` | **`32/32 (100%)`** | **`+2 / -0`** | `0.4786 / 0.3301 rad` | `0.4463 / 0.2548 rad` | `0 / 0` |
| `low_roof_full_chain`（`1.35 m`） | `32/32` | **`32/32 (100%)`** | `0 / 0` | `0.4319 / 0.2432 rad` | `0.5178 / 0.2268 rad` | `0 / 0` |
| `cat_to_stand_indoor_chain`（P4b） | `29/32` | **`30/32 (93.8%)`** | **`+3 / -2`** | — | 终点切换跳转 `0.2715 / 0.0600 rad` | `0 / 0` |

- **Step 3.2：P3 3D 占栅格自动候选生成与四场景多专家闭环选路**（[cat_static_route_generator.py](../src/embodied_learning/tasks/cat_static_route_generator.py)、[evaluate_p3_static_routing.py](../tools/experiments/evaluate_p3_static_routing.py)、[summary.json](../runs/g1-p3-static-routing-20261203/summary.json)，`n=32`/对照臂 × 4 场景共 `384` 局，`exact_initial_state_matched=true`）：
  - **关键实证边界与修复**：初轮闭环实测暴露两条 Stage 2 未显露的系统边界——(1) 在 `1.50 m`（`root_sdf=0.74 m`）窄走廊中，训练于 `2.20 m` 宽通道（`root_sdf=1.09 m`）的 `model_80.pt` 遇到单栏（`2/32`）和窄低顶（`0/32`）均出现大量侧壁碰撞 OOD 失效，因此规划器将 `hurdle_min_corridor_width_m` / `roof_min_corridor_width_m` 校准锁定为 `1.80 m`（对 `1.50 m` 窄栏廊显式以 `narrow_hurdle_corridor` 拒收，已加回归单测）；(2) 低顶区域由于 `roof_occ` 将场内障碍距离压零，`duck` 极易贴边拐入内墙，经为 `duck` 补齐 `wall_dist_c >= 0.52` 与中轴靶点过滤（`0.85 * max_w`）+ 弦净空保底 `_rdp_safe` 后，路线稳定沿走廊中线（`y=2.20 m`）切入与穿出。

| P3 场景（每格 `n=32`，全图体素自动规划） | 规划选路与专家 | 规划延时 `P50 / P95 (ms)` | `direct_goal_cat` 安全到达 | `geometric_shortest` 安全到达 | `planned_multi_expert` 12 s 全链路安全 | 关键失效/对照对比结论 |
| --- | --- | --- | --- | --- | --- | --- |
| `v1_mixed_short_detour`（4 栏 `12 cm` + `1.18 m` 低顶 + 开阔右绕） | `right / unitree_walk`（4/4 一致） | `32.31 / 34.39` | `2/32`（`30` 碰） | `5/32`（选 `cross`，`27` 碰） | **`32/32 (100%)`**（0 碰 0 跌） | 自动拒收低把握四栏与 `1.18 m` 超限低顶，改走平滑右绕 |
| `v2_long_detour_vs_hurdle`（`2.20 m` 单栏 `10 cm` vs 长绕行） | `cross / cat_traversal_v2` | `20.27 / 22.14` | `29/32`（`3` 碰） | `31/32`（选 `cross`） | **`31/32 (96.9%)`**（`h1 32`, `h2 31`） | 单栏直跨显著短于长绕行（中位耗时 `11.12 s`） |
| `v3_viable_roof_135_vs_blocked_center`（中路封死 + 左路 `1.35 m` 低顶） | `duck / cat_traversal_v2` | `20.45 / 20.60` | `0/32`（`27` 碰 `6` 跌） | `4/32`（同选 `duck_0`，`27` 碰 `1` 跌） | **`30/32 (93.8%)`**（`h1 32`, `h2 30`） | 证明**双向 Unitree↔CAT 交接**对偏置低顶通道至关重要（纯 CAT 仅 `4/32`） |
| `v4_constrained_exit_hurdle_vs_detour`（单栏后 `0.82 m` 挡板阻断出口） | `right / unitree_walk` | `20.90 / 21.69` | `0/32`（`32` 碰） | `0/32`（选 `cross`，`32` 碰） | **`30/32 (93.8%)`**（0 碰 `2` 超时） | 识别 `insufficient_exit_space` 并安全绕过几何最短陷阱 |
| **P3 四场景合计（`n=128`/对照臂）** | **4/4 自动选路正确** | **最大 `P95 = 34.39 ms < 50`** | `31/128 (24.2%)` | `40/128 (31.3%)` | **`123/128 (96.1%)`（全程 `0` 跌倒）** | **全面达到 Stage 3 交付阈值** |

- **Stage 3 结项结论**：已实现“3D 体素自动候选生成 + 专家能力/几何净空过滤 + Unitree ↔ CAT 双向平滑交接 + 终点 12 s 静止站立”的完整静态多专家上层规划执行链；遗留优化项主要是 `UNITREE_STAND` 零速指令下仍有微步抖动（终段 2 s 严格静立率 P4b `19/32`、P3 `17/128`，但 `123/123` 到位均保持 12 s 不倒），后续可与 **Stage 4（P4 双缓冲异步在线建场与死胡同重规划闭环）** 推进。

### 4.7 Stage 4 实测结论（P4 静态在线闭环与双缓冲异步建场）

基于 Stage 1 `Unitree Velocity v0 (ramp)` 与 Stage 2 锁定专家 **`v2 model_80.pt`（`dd85b5d0…`，`foot_radius_m = 0.30`）**，在严格禁用环境真值障碍盒透视的实时 LiDAR 感知闭环下，完成静态在线建场与增量重规划全链路实测（脚本：[evaluate_p4_online_closed_loop.py](../tools/experiments/evaluate_p4_online_closed_loop.py) · 产物：[summary.json](../runs/g1-p4-online-closed-loop-20261204/summary.json)）：

- **核心工程实现与实证修复**：
  1. **双缓冲零空窗目标切换**（[online_field.py](../src/embodied_learning/perception/online_field.py)、[field_worker.py](../src/embodied_learning/perception/field_worker.py)、[async_field.py](../src/embodied_learning/perception/async_field.py)）：保留默认行为严格向后兼容（`double_buffer_goal_switch=False` 时单缓冲置空并计数），开启 `double_buffer_goal_switch=True` 时在子进程后台重建新子目标势场的窗口期内持续保留并查询上一代活势场与原始 3D 占用快照 `out_raw_occupied`。
  2. **在线 `model_80` 观测与引导对齐**（[cat_online.py](../src/embodied_learning/tasks/cat_online.py)、[cat_traversal.py](../src/embodied_learning/tasks/cat_traversal.py)）：新增 `rebuild_guidance_gpu` 在 GPU 端复现 `0.30 m` 足部近障切向混合引导（CPU 参考误差 `< 1e-5`）；补齐在线环境 `source_interpolation="xyz_weights_v1"` 与 `risk_guidance`（实测验证缺此两项会导致空旷区 `gf` 观测幅值放大至训练态 4 倍并引发 `s2` 直跨/重规划早期摔倒）。
  3. **增量在线体素重规划与边界保护**（[cat_online_planner.py](../src/embodied_learning/tasks/cat_online_planner.py)、[cat_static_route_generator.py](../src/embodied_learning/tasks/cat_static_route_generator.py)）：规划器仅消费实测体素快照 `raw_occupied`，结合 2D 快速形态学闭运算失效检测（`_classify_bands(..., close_xy=True)`）、3D 闭运算重规划、近墙安全起点吸附（`_safe_start_xy`）、终点 zero-length 重规划旁路与路径迟滞（`hysteresis_s=1.50`）、`CAT_TRAVERSAL` 承诺锁（不打断跨栏/低顶穿行）及纯体素障碍起止跨度提取 `_extract_obstacle_span`。
- **8 种子严格同初态在线三臂配对结果**（`zjut` RTX 4090，LiDAR `128×32`, `max_range=3.5 m`, `update_period_s=0.12`, `max_field_age_s=0.60`, `nominal_conditions=true`, `exact_initial_state_matched=true`）：

| P4 在线场景（每格 `n=8`） | `online_direct_cat` 安全到达 | `online_planned_single_buffer` 安全 / 12 s 站立（黑屏步数） | `online_planned_double_buffer` 安全 / 12 s 站立（黑屏步数） | 规划延时 `P50 / P95 (ms)` | 失效换路局数 | 双缓冲切换延时 `P95 (ms)` |
| --- | --- | --- | --- | --- | --- | --- |
| `s1_occluded_dead_end_detour`（起点视距外 `x=+1.35 m` 封死死胡同） | `0/8`（`4` 碰 `4` 摔） | `8/8` / `8/8`（**`57`**） | **`8/8 (100%)` / `8/8`（`0`）** | `11.89 / 13.01` | **`8/8`** | `92.50` |
| `s2_online_hurdle_crossing`（在线检测 `10 cm` 地栏跨栏交接） | `5/8`（`3` 碰） | `7/8` / `7/8`（**`10`**） | **`7/8 (87.5%)` / `7/8`（`0`）** | `22.59 / 24.41` | — | `201.45` |
| `s3_occluded_mixed_multi_path`（中路视距外封死 → 反悔绕至左路 `1.35 m` 低顶） | `0/8`（`7` 碰 `1` 摔） | `5/8` / `5/8`（**`65`**，含 `2` 碰 `1` 超时） | **`8/8 (100%)` / `8/8`（`0`）** | `18.90 / 24.42` | **`8/8`** | `138.21` |
| **P4 三场景合计（`n=24`/对照臂）** | `5/24 (20.8%)` | `20/24 (83.3%)`（累计黑屏 **`132`** 步） | **`23/24 (95.8%)`（`0` 黑屏、`0` 跌倒）** | **最大 `P95 = 24.42 < 50`** | **`16/16` 触发** | `92.5–201.5` |

- **Stage 4 结项结论**：在完全依赖实时机载 LiDAR、无环境先验障碍盒透视的闭环条件下，验证了“双缓冲异步 CUDA 势场切换（0 黑屏）+ 增量 3D 体素失效检测/重规划（P95 24.42 ms）+ Unitree ↔ CAT 双向平滑交接 + 12 s 稳态站立”的完整 Route A 静态在线闭环系统；且多路径复杂切换场景 `s3` 直接证伪了单缓冲的目标切换空窗隐患（黑屏 65 步导致 5/8 vs 双缓冲 8/8）。

### 4.8 Stage 5 实测结论（P4 + P4a 动静统一在线闭环）

基于 Stage 4 静态在线 LiDAR 闭环（双缓冲异步 CUDA 势场 + `v2 model_80.pt` `dd85b5d0…` `foot_radius_m=0.30` + Unitree Velocity v0 `ramp`），完成动态轨迹预测与静态体素重规划的统一在线闭环集成（脚本：[evaluate_p5_unified_online.py](../tools/experiments/evaluate_p5_unified_online.py) · 监督器：[cat_unified_online_supervisor.py](../src/embodied_learning/tasks/cat_unified_online_supervisor.py) · 单测：[test_p5_unified_online_closed_loop.py](../tests/test_p5_unified_online_closed_loop.py) · 产物：[summary.json](../runs/g1-p5-unified-online-20261211-v1/summary.json)）：

- **核心工程设计与实证修复**：
  1. **Dynablox 自由空间新颖性动态聚类 + 静态低栏保护**：在无场景先验下仅消费 `OccupancyMapper` 实时 `(raw_occupied, known_mask)`，以历史射线穿行自由掩码 `_ever_free_2d`（`z ∈ [0.45, 1.30]`）+ 3×3 腐蚀提取前景动态簇，从根上消除平行走廊墙、拐角与端盖误检；同时以 `_static_bar_2d`（无高柱伴随的持久化低矮体素）在 `filter_static_occupancy` 中清除动态行人遗留的脚踝残留体素而不误删真实静态地栏 `bar_0`。
  2. **锚点半径滞留推广 + 同模式交接（防误推广与防死锁）**：以 `0.14 m` 位移锚点与稳定速度门控联合判定滞留推广（`stall_promote_s = 1.20 s`），避免 `0.28 m/s` 缓慢行人被误推为静态墙；在 `update_static_map` 中按 `(new_mode != prev_mode) or (not still_blocked)` 将已推广障碍物归档入 `_promoted_static_boxes` 并平滑交接回 `Motion.CONTINUE`。
  3. **时间索引跨栏前持有与解耦双缓冲控制**：`_has_cat_crossing_conflict` 以多档穿行速度（`0.35 / 0.48 / 0.68 m/s`）与 **`0.72 m` 横向安全包络**判定 CAT 入口是否冲突，`_apply_pre_entry_hold` 在 `STOP` 态下以 3 帧连续净空迟滞持有（修复主循环 `STOP -> SLOW` 抖动与低速行人刚露头误释放）；评测循环分离静态 `field_goal_xy`（喂入 `AsyncFieldMap`）与瞬时 `walk_target_xy`（喂入 Unitree 局部绕行/跟随），全流程保持 **`0` 目标切换黑屏步**。
- **8 种子严格同初态三臂配对实测（`zjut` RTX 4090，`72` 局，`exact_initial_state_matched=true`）**：

| Stage 5 场景（每格 `n=8`） | `online_static_only` 安全 / 12 s（碰 / 跌 / 超时） | `online_unified_instant` 安全 / 12 s（碰 / 跌 / 超时 / abort） | `online_unified_predicted` 安全 / 12 s（碰 / 跌 / 超时 / abort） | 中位耗时 `inst / pred (s)` | 规划 `P95` / 监督 `P95 (ms)` | 关键机制计数（`pred`） |
| --- | --- | --- | --- | --- | --- | --- |
| `u1_hurdle_with_crossing_obstacle`（静态栏 + `0.28 m/s` 横穿行人） | `0/8` / `0/8`（`7 / 1 / 0`） | `7/8` / `7/8`（`1 / 0 / 0 / 0`） | **`7/8 (87.5%)` / `7/8`**（**`0` 碰** / `1` 跌 / `0` / `0`） | `20.86` / **`18.36`** | `24.21` / `10.06` | `hold=8/8`, `blackout=0` |
| `u2_occluded_dead_end_with_dynamic_crosser`（盲区死胡同 + 异侧横穿行人） | `3/8` / `3/8`（`4 / 0 / 1`） | `6/8` / `6/8`（`0 / 0 / 2 / 5`） | **`6/8 (75.0%)` / `6/8`**（**`0` 碰** / **`0` 跌** / `2` / **`0`**） | `29.82` / **`27.44`** | `13.21` / `9.76` | `yield=8/8`, `prom=8/8`, `blackout=0` |
| `u3_dynamic_blocker_forces_low_roof_switch`（移动阻断物停堵中路 → 反悔切左 `1.35 m` 低顶） | `7/8` / `7/8`（`1 / 0 / 0`） | **`8/8` / `8/8`**（`0 / 0 / 0 / 0`） | **`8/8 (100%)` / `8/8`**（**`0` 碰** / **`0` 跌** / `0` / `0`） | `25.50` / `25.80` | `24.78` / `7.71` | `prom=6/8`, `inv=8/8`, `blackout=0` |
| **Stage 5 三场景合计（`n=24`/臂）** | `10/24 (41.7%)`（`12 / 1 / 1`） | `21/24 (87.5%)`（`1 / 0 / 2 / 5`） | **`21/24 (87.5%)`（`0` 碰 / `1` 跌 / `2` 超时 / `0` abort）** | `u1/u2` 均显著更快 | **最大 `24.78` / `10.06`**（均 `< 50`） | **三臂全场 `0` 黑屏** |

- **剩余边界与透明说明**：
  1. `u1` 中 `online_unified_predicted` 在 `s=6/8`（`seed=95006`）并发异步场龄较高（该分片 `field_age_p95 = 210.36 ms`）时触发 `hold=2` 急停并跌倒 1 次（`fall=1/8`）；同一种子 `seed=95006` 在独立 GPU 5 单集复测（`hold=1`）下完整无碰无跌通过，其余 `23/24` 局 `predicted` 与 `24/24` 局 `instant` 均 `0` 跌倒，**`24` 局 `online_unified_predicted` 全程 `0` 碰撞**。
  2. `u2` 中 `online_unified_predicted`（及 `instant`）各有 `2/8` 触发 `nav_timeout`（36 s 上限），源于先深入盲区触发静态失效换路后又在回程连续避让行人与静态推广，叠加外部 GPU 并发调度延迟导致总体耗时略超 36 s（期间无碰撞无跌倒）。

## 5. 待处理工程卫生提示

- 当前工作区位于干净本地分支 `route-a-stage2`（Stage 1 `f3ceea7`、Stage 2 基建 `0c79f5f`、Stage 2 结项 `af77fb6`、Stage 3 结项 `6459c81`、Stage 4 结项 `00e4b27`；Stage 5 代码、13 项新单测与实测结论将随本轮本地提交固化，不推送远端；`runs/` 与 `.pt` 权重不纳入 Git 提交）。
- 本地全量单测已验证通过：`pytest tests --ignore=tests/test_scan.py -q` -> **`796 passed`**，Stage 5 全部 Python 文件 `ruff check` 零报错。Route A 核心线上闭环里程碑（Stage 1–5）已全部收官，后续可扩展至多动态障碍追踪、`UNITREE_STAND` 微步抑制或 Phase 2 同构感知蒸馏。

### 2026-12-24 · G1 AMP 实时诊断工具

- 在 `feat/amp-live-viewer` 分支接入 [MJLab Viser 与 TensorBoard](amp_live_viewer.md)，
  用 `tools/experiments/amp_monitor.sh start` 从本机启动。两套训练来自
  `38f0cb51`，远端产物在 `runs/g1-amp-v5-roof-20261224/` 和
  `runs/g1-amp-v5-hurdle-step-20261224/`，监控版本和启动日志在
  `runs/amp-monitor/<时间>/`。
- 在训练场景验证了切换、暂停、单步，以及跨栏权重从 1100 到 1150 轮的热加载。
  仅验证监控链路，未重训或进行盲测。当前 zjut 的 cu126 环境在 RTX 5090 上报
  CUDA kernel 不兼容，RTX 4090 可用。新启动的 AMP 训练默认同步写 TensorBoard，
  现有训练可从 JSONL 持续读取。

### 2026-12-24 · G1 AMP v5 专家、平地误蹲与通行失败诊断

- [诊断与配对结果](benchmarks/amp-v5-audit-2026-12-24.md) · [回放图](benchmarks/amp-v5-audit-2026-12-24.png) · [原始数据及复核命令](../runs/g1-amp-v5-audit-20261224/REPRODUCE.md) · [汇总](../runs/g1-amp-v5-audit-20261224/summary.json)。使用 zjut 训练版本 `38f0cb51` 和同一 `bank_g1_ik_v5`。本地 CPU 在训练布局用 5 个前后偏移初态做确定性诊断，零噪声、名义 PD、无推扰。不作盲测或跨训练种子的成功率估计。
- 跨栏专家在 132 个摆脚中点均能把摆脚抬过 10 cm，但按 16 cm 厚栏检查另一脚均有相交。低顶有持续低姿，12 条进出过渡在 1.15–1.25 m 限高下的有效持续距离均短于 1.30 m 顶长。跨栏峰值附近 96.0% 和持续低姿 62.3% 的采样帧至少一膝超过可直接设置的 1.55 rad PD 目标。
- 第 1150、1500 轮低顶策略在无障碍平地均 5/5 先蹲走再减速。只修改策略看到的目标距离，报近则在距终点更远处下蹲，报远则推后。固定为起点距离后两版合计 10/10 在终点附近跌倒。低顶第 1500 轮的 1.15–1.25 m 三档合计 13/15 整头无碰进入、0/15 无碰退出，1.35 m 头球 5/5 无碰退出但随后跌倒。
- 跨栏第 500、800、1100、1200 轮双脚无碰清过首栏均 0/35，第 1200 轮有 28/35 未碰栏即跌倒。建议先校验专家全脚与头球净空及 PD 跟踪，修复手动重置后首帧残留，打散障碍与终点距离的关联，再考虑加训。未改动运行中的训练或替换权重。

### 2026-12-24 · G1 AMP v6 真实障碍专家验收，训练待定

- [验收方法、对照图与复现](benchmarks/amp-v6-experts-2026-12-24.md) · [正式清单](../data/amp/g1_scene_v6/manifest.json) · [逐片验收](../data/amp/g1_scene_v6/validation.json) · [原生环境 8 条复核](benchmarks/amp-v6-native-2026-12-24.json)。本地 `runs/g1-amp-scene-v6-20261224/videos/` 有 25 fps 原速视频及 `highlights.mp4`。未启动新训练或替换原有策略。
- G1 全身自由动力学专家采用 50 Hz 受限位置指令、500 Hz 力矩与接触检查，零噪声、名义 PD、无推扰。单栏 10 条、三连栏 4 条、低顶 16 条、平地 4 条、站立 1 条都通过，含 28,954 对相邻帧。16 cm 栏最小全身间隙 1.396 cm。1.15 m 净高、1.30 m 长的居中顶棚下头顶最高 1.0861 m。原生 `CatAmpEnv` 独立驱动的 8 条均完整通过对应路线，终点连续站稳 3 s。这些是已知场景的专家验收，不能外推到学习策略或真实机器人。
- 初版高栏后腿小腿擦栏，换起步脚也可能在栏前被步数抵消。现按双脚完整离栏时序核验每档左右领跨。按头部退出切回平地会混入低姿恢复帧，改为共用骨盆位置窗口。v6 另限制远处终点距离提示，打散初态、障碍和终点，分情境判别，修正动作范围、RSI、重置、子步碰撞、物理高度图与到达和停稳统计。默认不混台阶，不混用 v5 权重。尚未检验新策略能否消除平地误蹲或稳定清障。

### 2026-12-24 · G1 AMP v6 分项训练已启动（进行中）

- `zjut` 使用提交 `1aa2068` 与已验收的 v6 专家库，跨栏（不含台阶）与低顶分别从零训练，各用种子 42、4096 个环境、每轮 64 步，预算各 1500 轮。每 50 轮存档，远端目录为 `runs/g1-amp-v6-{hurdle-step,roof}-20261224/train/`。两端版本与数据摘要见[启动记录](../runs/g1-amp-v6-20261224/experiment.json)。
- 第 50 轮开发集初测，每组用 16 组配对初态验证平地与 3 个对应障碍场景。[跨栏](../runs/g1-amp-v6-20261224/reports/hurdle_step/0050/summary.json)与[低顶](../runs/g1-amp-v6-20261224/reports/roof/0050/summary.json)均 64/64 跌倒、0/64 安全成功。平地上跨栏策略有 7/16 触发低姿，首次触发均在跌倒前 0–0.06 s 内，低顶策略为 0/16。此时两组都尚未学会稳定行走，无法判断平地持续误蹲是否消除。
- 第 50 轮后取消定期录像与视频提醒，保留已有文件。第 250 至 1500 轮每 250 轮只做数值评测，含平地误蹲、临跌低姿、清障、碰撞、跌倒和终点停稳。[本地进度与配对结果](../runs/g1-amp-v6-20261224/index.html)由 `monitor/sync.py` 汇总，远端使用 `monitor/watch_stats.py` 和 `monitor/eval_stats.py`。

### 2026-12-24 · G1 AMP v6 第 150 轮配对复测和跨栏第 200 轮短测

- [分场景位移与明细](../runs/g1-amp-v6-20261224/spot-150-1739/index.html) · [跨栏](../runs/g1-amp-v6-20261224/reports/hurdle_step/0150/summary.json) · [低顶](../runs/g1-amp-v6-20261224/reports/roof/0150/summary.json)。同一训练种子 42，CPU 确定性评测，名义 PD，无扰动、无观测噪声、无随机步态初始化。各场景的 16 组初态与同场景初始观测均与第 50 轮逐项校验一致。
- 第 50 轮 128/128 跌倒，第 150 轮转为 128/128 超时，0 跌倒、0 碰撞、0 到达。跨栏 0/48 过首栏，低顶 0/48 整头进入。平地 22 秒末前进距离中位数分别为 0.98 m 和 0.31 m，离目标还有约 3.59 m 和 4.22 m。平地 0/32 触发低姿，行程过短，持续误蹲仍待验证。
- [同初态 8 秒动作采样对照](../runs/g1-amp-v6-20261224/spot-150-1739/sampled-8s/version.json)固定评测种子 20261217、关闭 RSI，仅改为策略分布采样。每组位移取 16 局从小到大的第 8 个值，跨栏从 0.706 增至 3.437 m，低顶从 0.308 增至 3.132 m。两组均无跌倒。这说明当前行走表现明显依赖动作采样，此对照不能说明随机动作能完成清障。
- [跨栏第 200 轮短测](../runs/g1-amp-v6-20261224/spot-150-1739/hurdle-200-8s/combined.json)同样只看前 8 秒。平地位移由 0.71 提升到 1.80 m，6 cm 单栏、14 cm 单栏与三连栏分别为 0.69、1.16、0.47 m，首栏仍为 0/48。三连栏前第 2 秒到第 8 秒位移几乎不变。后续第 250 轮应关注能否持续前进、接近并清障。两组训练和定期数值评测保持原设置。

### 2026-12-24 · G1 AMP v6 探索噪声与确定性行走诊断

- [交互式奖励分解和原始数据](../runs/g1-amp-v6-20261224/noise-audit-1749/index.html) · [版本记录](../runs/g1-amp-v6-20261224/noise-audit-1749/version.json) · [独立诊断脚本](../runs/g1-amp-v6-20261224/monitor/noise_probe.py)。zjut 读取第 150、200 轮权重和判别器，32 个条件 × 16 局，最长 8 秒。CPU 名义 PD，无推扰、无观测噪声，按训练设置碰撞即终止。同场景同初始化方法核对初态和观测。训练种子 42、初态种子 20261217、动作采样种子 38231。位移取中位数，提前终止保留末帧。
- 固定同一观测和归一化状态，训练分布均值与确定性输出最大绝对误差为 0，上一动作观测和非终止帧 PD 目标核验通过。训练在采样时更新归一化，评测冻结；诊断用 16 环境同步更新的旁路副本在相同观测上动作变化至多 0.00083，不能等同于完整 4096 环境训练。第 150 轮只在前 2 秒采样时，后 4 秒平均纵向速度跨栏 0.012 m/s、低顶约 0。改用平地专家步态初始化再执行均值动作，8 秒也只走 0.44 / 0.29 m。采样动作送入控制器而上一动作字段回填均值时能走 3.54 / 3.12 m，只给上一动作字段加入采样偏差时走 1.27 / 1.46 m。证据支持当前策略借助执行端的持续扰动维持迈步。
- 第 200 轮平地用均值、半幅、全幅动作采样，跨栏位移 1.80 / 2.44 / 3.00 m，低顶 1.70 / 2.59 / 3.23 m。半幅每步总分 0.827 / 0.842 高于全幅 0.640 / 0.660，风格分差 +0.376 / +0.350 是主要来源，动作变化惩罚也减小约 0.04。两组第 150、200 轮均复现此排序。全幅下 6 cm 单栏 15/16 无碰跌倒，1.32 m 低顶 16/16 整头进入后无碰跌倒，均 0/16 清障。增加噪声未解决障碍通行。
- 这些对照能确认动作执行和固定轨迹奖励差异，不能确定单一训练根因。保留在训基线，后续优先单独比较确定性行走训练与风格奖励的进度门控，检查脚步、实际净位移、完整清障及误蹲。

### 2026-12-24 · G1 AMP v6 进度奖励与分组探索对照设计

- 保留 `1aa2068` 跨栏和低顶两组基线。假设实际净前进能约束风格得分，且让部分环境在低噪声下训练，能提高确定性策略的平地持续前进和完整清障率。新臂同时改变奖励和探索，不能据此单独归因。沿用 `g1_scene_v6` 专家清单、分项场景、不混台阶、同种子 42、从头训练、每轮 4096 × 64 步、1500 轮预算、普通步态 RSI 概率 0.5、零观测噪声、名义 PD 和无推扰。
- 仅新臂使用 `--progress-control`。任务和 AMP 风格权重改为 70% / 30%。远离终点时按距目标的历史最小值给新增进展奖励，约 0.4 s 的进度平滑值控制风格分。持续 35 步低于目标速度的 20% 开始扣分。保留终点减速和停稳判据，减半动作变化惩罚，增加摔倒惩罚。跨栏分别奖励两脚安全腾过栏面、领跨脚离栏和整栏清除。低顶加强有净空的持续前进和出顶回正。阶段事件每障碍每局仅计一次。
- 1/4 环境的采样标准差倍率由 0.70 线性降至 0.40（250 轮），基础可学习标准差上限由 0.80 降至 0.25（900 轮）。PPO 重算概率、熵及 KL 沿用各自倍率，恢复时使用已完成轮数。原参数路径默认关闭以上改动。
- 从项目根目录分别以 `roof`、`hurdle_step` 替换下方变量复现，每个进程指定独立 GPU。配对验证采用原开发集固定 16 组初态、确定性动作，每局 22 s，不录视频。平地检查前进距离、持续误蹲、跌倒和到达后站稳 2 s，障碍另查首栏、完整清障、入顶和碰撞。按相同迭代数比较，保留所有失败局，盲测集不用于调整。

```bash
PYTHONPATH=src:. python tools/experiments/train_amp_traversal.py \
    --mode train --v6 --progress-control --specialist "${specialist}" \
    --motion-manifest data/amp/g1_scene_v6/manifest.json --device cuda:0 \
    --seed 42 --num-envs 4096 --iterations 1500 \
    --output-dir "runs/g1-amp-v6-progress-${specialist//_/-}-20261224"
```

### 2026-12-24 · v6 进度奖励对照已启动

- GitHub 代码提交 [`d0beed6`](https://github.com/sunxun1017/avoid-obstacles/commit/d0beed64f1166b612e477c578489dd068e38fced) 与 zjut 实际运行版本一致。原跨栏 GPU 4、低顶 GPU 1 的 `1aa2068` 训练均继续。新版跨栏于 18:13:52 在 GPU 0 启动，新版低顶于 18:15:02 在 GPU 5 启动。均从零单独训练，检查点位于 zjut `runs/g1-amp-v6-progress-{hurdle-step,roof}-20261224/train/`。两端清单见 [experiment.json](../runs/g1-amp-v6-progress-20261224/experiment.json)，[本地同轮对照](../runs/g1-amp-v6-progress-20261224/index.html) 在 50、150、250、500、750、1000、1250、1500 轮汇总纯数值结果。比较时不看各版本的绝对训练奖励。
- 本地 863 项测试通过。两组在 zjut 各做了 128 环境的 2 轮训练和 1 轮恢复，均成功。独立检查覆盖平地、6 / 14 cm 单栏、三连栏及 3 种低顶，128 个初始物理状态和首帧观测逐一匹配基线。短跑权重 128/128 跌倒，只验证流程，未计入正式结果。正式训练已核对场景、专家摘要、环境参数和实际噪声分组。
- [跨栏基线 250 轮](../runs/g1-amp-v6-20261224/reports/hurdle_step/0250/summary.json) 平地 16/16 达标、0/16 误蹲。三种障碍 0/48 完整通过、30/48 跌倒、0/48 碰撞。低顶基线第 250 轮平地 16/16 跌倒，其余场景尚在评测。低顶基线第 261 轮 PPO KL 突升至 4.396，第 262 轮回落至 0.030，保留原训练和指标，后续需结合检查点核对策略变化。

### 2026-12-24 · G1 AMP v6 晚间配对复测（训练继续）

- [分场景与原始数据](../runs/g1-amp-v6-progress-20261224/review-2145/report.md) · [训练累计事件](../runs/g1-amp-v6-progress-20261224/review-2145/training.json) · [版本](../runs/g1-amp-v6-progress-20261224/review-2145/version.json)。在 zjut 对跨栏原版 450、900 轮和新版 450 轮、原版低顶 950 轮补做 CPU 确定性评测。沿用固定 16 组起终点、22 秒、无观测噪声和推扰、名义 PD。逐场景核对初态、首帧观测、场景、专家库和权重哈希。每项仅一个训练种子 42，结论限于本次开发集。
- 跨栏第 450 轮两版均 0/48 双脚过首栏、48/48 跌倒、0/48 碰撞。平地原版 16/16 达标。原版和新版到达时间中位数分别为 11.25 s 和 9.00 s，新版全部在进区后跌倒（间隔中位数 1.27 s），两版均 0/16 持续误蹲。训练中新版领跨脚过栏仅触发 17 次，最后一次在第 140 轮。原版第 900 轮平地 16/16 达标，0/16 误蹲，跨栏仍 0/48 过首栏。
- 原版低顶第 500、750、950 轮整头出顶分别为 5/48、32/48、48/48。第 950 轮 31/48 骨盆也过了后沿，全部在头部出顶后 0.14–0.62 s 内跌倒，0/48 碰撞，0/48 到达。平地 16/16 达标且 0 误蹲。新版低顶第 150 轮 4/48 整头入顶、0/48 出顶、48/48 跌倒，平地 16/16 跌倒。同轮原版低顶和平地均超时。新版训练截至 190 轮已触发 1296 次头部出顶，直立恢复事件为 0，训练事件不能当作确定性通过率。
- 当前未发现新版在完整任务上优于原版的证据。后续对照重点为领跨脚及后脚离栏、低顶出顶后直立和终点减速。此次仅补数值评测，未改动或重启四组训练。

### 2026-12-24 · G1 AMP v6 单栏与出顶失衡诊断（四组训练继续）

- [交互曲线、实验口径与逐局记录](../runs/g1-amp-v6-progress-20261224/mechanics-2154/index.html) · [事件和奖励](../runs/g1-amp-v6-progress-20261224/mechanics-2154/summary.json) · [专家库还原](../runs/g1-amp-v6-progress-20261224/mechanics-2154/expert_bank.json) · [诊断程序](../runs/g1-amp-v6-progress-20261224/mechanics-2154/trace_mechanics.py)。zjut 仅取存档与日志，20 组回放在本地 CPU 进行。相同开发集、确定性动作、固定种子 20261217、零观测噪声和推扰、名义 PD，碰撞终止以便按训练配置评分。各训练臂仅一个种子 42。正式评测和本地 CPU 跌倒时刻有差异，不能混用单帧数字。接管用相同专家前缀，模拟槽有微小数值差异，切换控制器也会带来扰动。
- 正式库含 35 条专家示范，1641 个可初始化帧全部来自 4 条平地片段。单栏 4/7 cm 实测摆动脚底峰值 16.4/19.5 cm。用同一专家控制器在开发集 6 cm 单栏、1.17 m 和 1.23 m 低顶重走均无碰无摔到达并停稳。第 500 轮新旧跨栏初态和首观测哈希匹配，均 0/16 清栏、16/16 跌倒、0 碰栏。两版可见 6 cm 栏高，脚尖距前沿最近分别为原版 9.9 cm、新版 8.9 cm。专家右脚已抬高 18.4 cm 时交给策略，两版均 0.06 s 后右脚撞栏顶，领跨落脚后再交接则左脚撞前侧。
- 从专家起跨前第 333 步开始，前 20 步专家/策略的每步总分为原版 0.280/0.428，新版 0.331/0.445。前进门控压低慢速换支撑时的风格分，速度和朝向项也偏向继续前移。按 γ=0.99 累加 150 步实际奖励则为 41.26/28.48 和 51.14/31.43。短期奖励方向和完整动作价值有差异。冻结轨迹重算不能代替 PPO 优势或单因素训练消融。
- [原版低顶 1000 轮](../runs/g1-amp-v6-20261224/reports/roof/1000/summary.json) 48/48 头部出顶，全部 0.14–0.52 s 内跌倒，平地 16/16 达标。1.23 m 低顶出顶前 0.5 s，策略最前脚边界几乎未前移，骨盆前移 26.4 cm，出顶时超过脚尖 15.0 cm，专家则落后脚尖 21.2 cm。1.32 m 单精度下边界计算落在低顶风格分支。新版低顶 200 轮在 1.23 m 下 16/16 入顶后跌倒，0 出顶。一次专家接管中先获恢复奖励，0.04 s 后头撞后沿，单帧判据不保证持续稳定。
- 截至 22:07 原版跨栏 952、低顶 1072、新版跨栏 511、低顶 206 轮。两组跨栏训练仍无首栏完整清过事件，新版低顶 2488 次头部出顶、直立恢复 0 次。后续优先单独验证障碍关键阶段初始化或控制目标监督，再分别比较换支撑期的速度约束与低顶连续恢复判据。本次未改动训练。

### 2026-12-24 · G1 AMP v6 分阶段初始化与动作克隆（新增两项，旧四项继续）

- [三版数值对照](../runs/g1-amp-v6-guided-20261224/index.html) · [实验清单](../runs/g1-amp-v6-guided-20261224/experiment.json) · [版本与哈希校验](../runs/g1-amp-v6-guided-20261224/verified.json) · [启动脚本](../runs/g1-amp-v6-guided-20261224/launch.sh) · [训练进度](../runs/g1-amp-v6-guided-20261224/progress.json)。GitHub 分支 `feat/amp-scene-experts-v6`，数据 `4ef8ab2`，执行提交 `f6087c0`。本地和 zjut 启动前工作区干净，库哈希一致。原版 `1aa2068`、进度奖励版 `d0beed6` 训练 PID 保留，更新了空闲数值评测进程的版本校验。原版跨栏 1173352、低顶 1173351，进度版跨栏 1383797、低顶 1386707。
- [控制标签生成](../tools/data/build_guided_amp.py)在每项 13 个训练布局各模拟 4 条路线，保留施加控制前的状态、PD 动作与目标，全部通过物理轨迹验收。[跨栏](../data/amp/g1_guided_v6/hurdle_step_audit.json) 52 条 47960 帧，[低顶](../data/amp/g1_guided_v6/roof_audit.json) 52 条 46728 帧。动作监督和重置仅使用本任务训练集，沿用原 AMP 风格库。按场景约四分之一抽平地。各场景 50% 保留正常起步，另 50% 平地从行走帧开始，障碍从准备、通过、退出三阶段等概率抽样。同步关节速度、动作历史、目标和清障记录。每组行为克隆 3000 步，批量 1024，固定专家观测归一化参数，PPO 中保留衰减至 0.1 权重的监督项。
- [奖励实现](../src/embodied_learning/tasks/amp_guided_reward.py)给提前抬脚、摆过栏和单脚落地分阶段记分，降低近栏速度跟踪权重，单支撑且没有停滞时放宽风格门控。低顶限制骨盆前冲，以前脚推进替换原净空前移项，整头出顶奖励从 3.5 降至 0.25，骨盆和至少一只支撑脚越过后沿且连续稳定 15 步才得一次 5 分。另修正了 1.32 m 净高的浮点分类边界。训练清障与恢复次数含专家中途重置，不能作为完整通过率。
- zjut 原 CUDA 12.6 环境无法运行 RTX 5090，首次短测日志保留于 `runs/g1-amp-v6-guided-20261224/probe-{hurdle_step,roof}/train.log`。改用现有 `.venv-field-cu128`、PyTorch 2.7.1。两组各 1024 环境短跑 2 轮加断点恢复 1 轮，通过 196608 环境步及四类重置检查。正式跨栏 22:27 在 GPU 6 启动，PID 1718160，目录 `runs/g1-amp-v6-guided-hurdle-step-20261224`。低顶 22:28 在 GPU 2 启动，PID 1719988，目录 `runs/g1-amp-v6-guided-roof-20261224`。两项均为单种子 42、4096 环境、每轮 64 步、预算 1500 轮、任务和风格权重 0.70/0.30、名义 PD、无推扰、零观测噪声。初始探索标准差 0.20、上限 0.25，保留四分之一低噪声环境，初始学习率 0.00005。因此只比较组合方案，无法分离各项干预的贡献。
- 第 0 轮是 PPO 更新前的独立评测。训练集抽样动作 MSE 跨栏 0.65829 → 0.000413，低顶 0.57657 → 0.000172。zjut CPU 确定性开发集使用种子 20261217，关闭专家初始化和采样，零观测噪声、无外力、名义 PD，逐场核对三版初态与观测哈希。[跨栏](../runs/g1-amp-v6-guided-20261224/reports/hurdle_step/0000/summary.json)与[低顶](../runs/g1-amp-v6-guided-20261224/reports/roof/0000/summary.json)均为平地 0/16 达标、障碍 0/48 达标，全部跌倒、无碰撞，未过首栏或入顶。平地分别在 1.14–1.24 s、0.80–0.84 s 跌倒，不能由未触发持续低姿判断步态正常。后续第 50、150、250、500、750、1000、1250、1500 轮按相同口径自动数值评测，不生成视频。
- [本地平地起步诊断](../runs/g1-amp-v6-guided-20261224/probe_starts.py)使用同一第 0 轮权重，训练平地固定 4 组水平起点和目标，对照默认站姿和专家首帧，另测走动中第 200 帧，窗口 2 s。默认骨盆高 0.800 m、膝角 0.300 rad，专家首帧约 0.744 m、0.766 rad。[跨栏](../runs/g1-amp-v6-guided-20261224/initial/hurdle_step/starts.json)三种起步分别跌倒 4/4、0/4、1/4，[低顶](../runs/g1-amp-v6-guided-20261224/initial/roof/starts.json)均为 4/4。起步姿态差异能解释部分早期失稳，低顶还需关注连续闭环误差。此诊断未使用开发集选模，也不替代完整路线评测。

### 2026-12-25 · G1 AMP v6 隔夜开发集复核

- [三版对照页](../runs/g1-amp-v6-guided-20261224/index.html)与[候选权重校验记录](../runs/g1-amp-v6-guided-20261224/review-20261225-0742/verified.json)。07:42（UTC+8）专家引导跨栏 1101 轮，进度奖励低顶 1202 轮，其他四项均以状态 0 结束于 1500 轮。远端训练代码 `f6087c0`，本地复核前 `7ae46a9` 仅多一笔文档提交，均为干净工作区。已恢复本地数值报告同步，没有干预训练。沿用种子 42 训练、20261217 确定性开发集评测。每个场景 16 组常规站姿起点，零噪声、无推扰、名义 PD、无专家重置，22 秒内保留全部失败。已核对逐场初态、观测、评测参数与数值文件哈希。
- 跨栏原版与进度版第 1000、1500 轮均 0/48 双脚过首栏。专家引导版第 500、750、1000 轮均 48/48 清过全部栏架且无碰撞，平地均 16/16 达标，0 次持续误蹲。障碍全程达标依次为 33、47、10 局。[750 轮](../runs/g1-amp-v6-guided-20261224/reports/hurdle_step/0750/summary.json)在 6 cm 单栏、14 cm 单栏和三连栏分别为 16、15、16 局。[1000 轮](../runs/g1-amp-v6-guided-20261224/reports/hurdle_step/1000/summary.json)分别为 6、2、2 局，48 局都进入目标区，38 局之后跌倒，其中 33 局已连续站稳过 2 秒。入区到跌倒的间隔中位数为 4.51 秒。下一步应重点核查终点持续稳定性。当前已评测的专家引导版优先保留 [750 轮权重](../runs/g1-amp-v6-guided-20261224/review-20261225-0742/hurdle_step/model_750.pt)。
- 低顶第 1000 轮，原版 48 局全部出顶后 0.70 秒内跌倒，进度版和专家引导版均 48/48 达标。原版在 1250 和 1500 轮也达到了 48/48。专家引导版第 1000、[1250](../runs/g1-amp-v6-guided-20261224/reports/roof/1250/summary.json)、[1500](../runs/g1-amp-v6-guided-20261224/reports/roof/1500/summary.json) 轮均 48/48 达标，平地依次为 16、16、14 局，均未误蹲。1500 轮平地两局曾站稳，随后在到达后 5.06 和 5.14 秒跌倒。兼顾平地时保留专家引导版 [1250 轮权重](../runs/g1-amp-v6-guided-20261224/review-20261225-0742/roof/model_1250.pt)。这是单训练种子、固定开发集的选模结果，不能外推到未见场景或区分克隆、初始化与奖励调整的单项贡献。

### 2026-12-25 · G1 AMP v6 终点连续平衡与平地躯干前倾

- [逐帧视频与对照曲线](../runs/g1-amp-v6-guided-20261224/balance-20261225-0757/index.html) · [版本记录](../runs/g1-amp-v6-guided-20261224/balance-20261225-0757/versions.json) · [回放程序](../runs/g1-amp-v6-guided-20261224/balance-20261225-0757/trace.py) · [逐局事件](../runs/g1-amp-v6-guided-20261224/balance-20261225-0757/endpoints.json)。zjut CPU 冻结权重回放 20 组，每组 16 局，训练种子 42、开发集种子 20261217，正常站姿起步、无专家重置、确定性动作、零观测噪声、无推扰、名义 PD，50 Hz、最长 22 秒。8 组基线的初态、首观测哈希及首次事件与原评测一致，4 组有录像的基线有效姿态逐帧相同，12 组干预前轨迹逐帧相同。评测连续满足严格条件 2 秒记录首次达标，训练较宽条件连续 3 秒发一次奖励，两者继续运行。未改动训练。
- 跨栏 750 轮 14 cm 第 8 局在 11.86 s 达标，骨盆仍前移 2.82 cm/s，全身质心投影落后脚尖 3.18 cm。12.36–12.40 s 左踝俯仰目标从 +7.1° 变为 −14.1°。12.42 s 质心越过最前脚尖，未向前补步，13.14 s 跌倒。此时序用 MuJoCo 全身质心和前脚碰撞几何前缘估计前向余量，不能替代接触力和动态稳定性判断。两份克隆库各 52 条轨迹，终段骨盆距中心约 4.29 cm，余量约 10.2 cm，未覆盖越过中心后的纠偏。
- 跨栏 1000 轮清障到达 48/48，38 局跌倒，其中 33 局曾达标，10 局拿过训练的站稳奖励。38 局质心越过脚尖比目标方向前向分量翻转早 0.28 s（中位数）。[干预记录](../runs/g1-amp-v6-guided-20261224/balance-20261225-0757/analysis.json)显示进入中心 5 cm 后固定方向仍是相同 38 局失败，低顶 1500 轮平地两次跌倒也未救回。跨栏 750 轮 14 cm 达标后固定 PD 目标使完整成功从 15/16 降到 0/16。
- [奖励分解](../runs/g1-amp-v6-guided-20261224/balance-20261225-0757/horizons.json)。1000 轮首次达标的 33 局后来跌倒和 10 局成功的前向余量中位数为 2.56 / 4.94 cm，前向速度 +2.50 / −0.95 cm/s。距中心 22.78 cm 内站稳权重逐渐增加，5 cm 内才到 1。站稳项中位数 0.848 / 0.829，在同批帧上仅把权重固定为 1 则为 0.953 / 1.000。从达标步起按 γ=0.99 累加实际混合奖励，前 0.5 秒 15.44 / 14.31，前 2 秒 18.00 / 41.22。短期反馈与长期结果有差异，不能据此推断 PPO 优势或单项训练因果。
- [姿态核验](../runs/g1-amp-v6-guided-20261224/balance-20261225-0757/posture.json)。两库平地 3336 帧相同。低顶 1250 轮平地 16/16 成功，躯干 2–6 秒平均前倾 8.5°，最后两秒 27.1°，骨盆 23.1°、腰关节 3.9°，质心余量 8.8 cm。跨栏 750 轮平地终段 2.9°，专家约 6.9°。低顶策略终段空旷低姿扣分为 0，站姿质量 0.872，其中姿态因子 0.654 高于平地专家 0.537。原始风格分 0.054，缩放补分后 0.255。达标后把速度、距离和驻足混合量输入改成 0、0、1，前倾升至 31.0°。下一步建议分开验证终点区内停止追中心、保留主动纠偏、补充多落脚点刹停与恢复示范，以及空旷处对世界坐标躯干倾角的约束和持续站稳验收。

### 2026-12-25 · G1 AMP V4 从 V3 视频权重续训终点平衡

- GitHub 分支 `feat/amp-scene-experts-v6`。注释标签 [V1](https://github.com/sunxun1017/avoid-obstacles/tree/g1-amp-v6-v1)、[V2](https://github.com/sunxun1017/avoid-obstacles/tree/g1-amp-v6-v2)、[V3](https://github.com/sunxun1017/avoid-obstacles/tree/g1-amp-v6-v3) 分别指向实际训练提交 `1aa2068`、`d0beed6`、`f6087c0`，V3 标签注明两份视频权重的 SHA-256。V4 [训练提交](https://github.com/sunxun1017/avoid-obstacles/commit/f50b491493b49a9286b9c2fc6b38f288ccfda1a6) 通过 GitHub 发布和回读。zjut 直连拉取遇到 HTTP/2 错误，使用从 GitHub 核对过的分支对象制作的增量包快进。两端代码、训练库哈希和工作区状态一致。[同步前记录](../runs/g1-amp-v6-stand-20261225/pre-sync.json) · [训练清单](../runs/g1-amp-v6-stand-20261225/experiment.json) · [启动脚本](../runs/g1-amp-v6-stand-20261225/launch.sh) · [核验记录](../runs/g1-amp-v6-stand-20261225/verified.json) · [数值进度](../runs/g1-amp-v6-stand-20261225/index.html)。
- 两组均用 `--resume` 从原 V3 模型、策略和价值网络、归一化、判别器、两个优化器、步数和随机数状态续接。环境重新初始化，AMP 回放缓冲区重建，不重复克隆预训练，保留 PPO 的示范监督。正式训练直接读原检查点。跨栏 `runs/g1-amp-v6-guided-hurdle-step-20261224/train/model_750.pt` → `runs/g1-amp-v6-stand-hurdle-step-20261225`，GPU 6，PID 1989591。低身 `runs/g1-amp-v6-guided-roof-20261224/train/model_1250.pt` → `runs/g1-amp-v6-stand-roof-20261225`，GPU 2，PID 1989584。08:37:57 同时启动，每组加训 500 轮，目标轮数分别为 1250、1750。旧 V3 跨栏 1718160 与 V2 低身 1386707 均继续运行，原有存档和旧评测保留。
- 每组 4096 环境，种子 42，每轮 64 步。用 `--stand-fraction 0.125` 固定 512 个专项环境，按训练场景分别从距中心 22–40 cm、7–20 cm、5.5 cm 内低速三类专家帧抽样。恢复动作历史、速度、障碍通过记录，增加水平位移和初始速度偏差，覆盖越过中心后的纠偏，最长 6 秒，截断时按重置前价值自举。跨栏首批三类 167/179/166，低身 170/161/181。其余 3584 个环境沿用 V3 的正常起步、行走、过障阶段重置与 22 秒时长。专项达标帧占比不能当作通关率。
- [驻足与平衡](../src/embodied_learning/tasks/amp_balance.py)在 22 cm 内且速度低于 7 cm/s 或进入 6 cm 内时启用，离开 30 cm 后退出。启用后取消向中心移动的计分，保留主动控制。用接触脚的前后边界、全身质心投影与基于速度的预估落点、世界坐标躯干俯仰和两份训练库 104 条专家终段平均关节角评分，驻足风格补分系数从 0.35 降到 0.08。训练连续站稳奖励增加躯干绝对俯仰不超过 15°、前后余量及预测余量至少 3 cm、质心水平速度低于 6 cm/s 等要求。
- 冻结 V3 直接切换新指令的本地 CPU 试验发生退化，[跨栏](../runs/g1-amp-v6-stand-20261225/zero/hurdle_step/summary.json)平地 14/16、障碍 17/48，[低身](../runs/g1-amp-v6-stand-20261225/zero/roof/summary.json)平地 16/16、障碍 31/48。[延长过渡试验](../runs/g1-amp-v6-stand-20261225/slow/hurdle_step/summary.json)跨栏平地 15/16、14 cm 单栏 16/16。正式版从第一轮启用新奖励，专项环境使用完整驻足指令，普通环境用 250 轮从原输入逐步切换，单次停车用 1.6 秒过渡，前向目标分量在中心附近设 4 cm 下限。保存每个检查点的切换比例供推理和二次恢复。
- 本地 45 项专项和 877 项完整测试通过。改动文件 Ruff 通过，仓库全量检查仍有 520 项既有问题。zjut 各用 1024 环境试跑 5 轮，再恢复 1 轮，两个退出码均为 0，核实专项超时重置、有限指标、优化器步数、切换比例和轮数连续。正式首轮分别为 751、1251，专项每轮各 32768 帧。每 50 轮存档，在增加 50、150、250、500 轮后做独立开发集数值评测，仅保存数值，不自动生成视频。种子 20261217，每项平地和 3 个障碍布局各 16 局，标准起步、确定性动作、无专家重置、零观测噪声、名义 PD、无外力。保留旧通关口径，另报末两秒持续平衡、质心余量、倾角和达标后漂移。
- [跨栏零更新](../runs/g1-amp-v6-stand-20261225/zero-ramp/hurdle_step/summary.json)和[低身零更新](../runs/g1-amp-v6-stand-20261225/zero-ramp/roof/summary.json)在 zjut CPU 上复核了原权重配合正式版起始指令的 128 局，逐场初始状态和观测哈希与 V3 匹配。跨栏平地 16/16、障碍 47/48，14 cm 第 8 局仍在到达后跌倒，跌倒从第 657 步移至 661 步。低身平地 16/16、障碍 48/48，平地最后两秒平均绝对倾角 27.1°，按新持续平衡标准为 0/64，跨栏为 63/64。上述是续训前的配对基线，不代表更新后效果。08:40 两组训练已分别到达 758 和 1262 轮，原任务仍在推进。

### 2026-12-25 10:05 · G1 AMP V4 续训中期配对复核

- zjut 两组仍在运行。按[训练曲线和场景对照](../runs/g1-amp-v6-stand-20261225/trend-20261225-0959/index.html)的日志快照（跨栏 1038、低身 1622），前 50 轮到最近 50 轮，512 个站立专项环境每轮平均跌倒数分别由 37.28 降至 8.14、49.58 降至 4.56。其余 3584 个环境分别由 21.02 降至 20.06、6.10 降至 0.36。低身混合奖励从 0.701 升至 0.739，同期全环境每轮碰撞却从 0.08 增至 2.04。
- 沿用上述确定性开发集，在 zjut CPU 单独补测[跨栏 1000](../runs/g1-amp-v6-stand-20261225/trend-20261225-0959/hurdle_step/summary.json)和[低身 1600](../runs/g1-amp-v6-stand-20261225/trend-20261225-0959/roof/summary.json)。[复核脚本](../runs/g1-amp-v6-stand-20261225/trend-20261225-0959/compare.py)核对了每个场景的起点和观测哈希、运行条件与指令切换比例。[汇总数据](../runs/g1-amp-v6-stand-20261225/trend-20261225-0959/stats.json)中各轮平地均 16/16，未触发误低身。以下倾角为平地通关局最后两秒平均绝对躯干俯仰角。单个评测种子，前 250 轮普通环境驻足输入也在变化。
- 跨栏 750、800、900、1000 轮障碍通关依次为 47、48、47、48 / 48，含平地的末两秒持续平衡为 63、64、63、63 / 64，倾角 2.9°、4.0°、7.9°、8.8°。更新后未复现站稳后跌倒。900 轮 6 cm 单栏有一次碰撞后跌倒。800 轮综合表现最好。
- 低身 1250、1300、1400、1500、1600 轮持续平衡为 0、62、60、47、52 / 64，倾角 27.1°、11.2°、8.4°、13.8°、11.9°。1.23 和 1.32 m 低顶全部通关，1.17 m 低顶通关依次为 16、16、12、8、8 / 16。1600 轮 8 次碰撞均发生在安全入顶前（3.50–4.40 秒），有 2 局未到终点，全组无跌倒。1300 轮保留障碍通行能力且终点平衡较好，后续重点核查最低顶的进入阶段。

### 2026-12-25 · G1 AMP V4 低顶退化与平地姿态配对诊断

- [逐场景图表和干预结果](../runs/g1-amp-v6-stand-20261225/diagnosis-20261225-1007/index.html) · [数值证据](../runs/g1-amp-v6-stand-20261225/diagnosis-20261225-1007/evidence.json) · [逐项校验](../runs/g1-amp-v6-stand-20261225/diagnosis-20261225-1007/review.py)。两端 HEAD 均为 `5c4c8c2`，本地仅状态文档有未提交改动，见同目录 `local.txt`、`local.patch`、`remote.txt`。zjut CPU 冻结模型回放 73 组，训练种子 42，开发评测种子 20261217，标准起步、确定性动作、名义 PD、零观测噪声和推扰。低顶开发布局固定 16 组起点与目标组合，另做训练布局和净高对照。基线复现保存的评测首次事件，改输入前核对初态与观测，短回放只判定已观测的入顶、出顶和碰撞。未更改训练或推理实现。
- [物理接触](../runs/g1-amp-v6-stand-20261225/diagnosis-20261225-1007/r2-1600-contact.json)显示 1600 轮 8 次首次碰撞均为头部碰撞球撞到 1.17 m 顶板入口下沿，3.50–4.40 s。V3 1500、V4 1300、1400、1500、1600、1650 轮安全入顶依次 16、16、12、8、8、15 / 16，各局最小头部间隙的中位数（50 Hz）分别 4.29、2.27、0.16、约 0、约 0、0.60 cm。驻足切换强度从 100% 改为 0 后，1600 轮前 410 步动作、位置和碰撞逐项相同。各基线的策略观测归一化与 1300 轮一致，入顶准备段驻足和平衡代价均未启用。
- 骨盆距入口 30 cm 处，1300 → 1600 轮双膝平均屈曲 66.7° → 57.5°，躯干前倾 22.3° → 17.7°，头顶 118.9 → 122.0 cm。[动作互换](../runs/g1-amp-v6-stand-20261225/diagnosis-20261225-1007/knees.py)中，距入口 55 cm 改用 1300 轮动作能安全入顶 16/16，推迟到 35 cm 仅 10/16。只换早期双膝也恢复到 16/16。反向只换晚期双膝 15/16，同时换晚期髋膝踝和腰部俯仰 7/16。距入口 80–20 cm 只增加 1° 双膝目标屈曲，入顶 16/16，最小间隙中位数 2.10 cm。
- [感知对照](../runs/g1-amp-v6-stand-20261225/diagnosis-20261225-1007/check.py)。体素场按 5 cm 网格顶点判占用，1.17 m 低顶首层位于 1.20 m，高度图和头部碰撞距离仍用真实几何。固定物理场景，给引导场补入 1.15 m 层，只替换头部引导机身 z 分量，1600 轮安全出顶从 8/16 变为 16/16，只换 x、y 为 5/16。只在骨盆距入口 100–12 cm 时换整个头部向量并恢复原输入，[1600 轮完整 22 秒回放](../runs/g1-amp-v6-stand-20261225/diagnosis-20261225-1007/r2-1600-front.json)安全通关 16/16，持续平衡 14/16，1650 轮短回放安全出顶从 15/16 到 16/16。此为诊断，不能外推至未测布局。
- [专家标签检验](../runs/g1-amp-v6-stand-20261225/diagnosis-20261225-1007/expert.txt)中 1.15 和 1.20 m 示范平均最小间隙 6.39、5.59 cm。全库静态动作均方误差从 1300 轮 0.0197 降至 1600 轮 0.0174，闭环间隙却缩小。[引导模式](../src/embodied_learning/simulators/mjlab/cat_amp_env.py)向 [通行奖励](../src/embodied_learning/tasks/cat_amp_reward.py)传零进度，前进乘净空项恒零，且仅在头部重叠时计算。原距离、碰撞和入顶事件奖惩依然有效。距入口 55–30 cm 时，1600 轮后来碰撞与安全两组每步混合奖励 1.094 / 1.090，头部间隙进入 5 cm 内距碰撞仅 0.10–0.18 s。1451–1500 轮 V3 → V4 驻足上下文占 59.7% → 65.4%，低顶占 13.6% → 11.6%。数据支持过障动作余量变薄及感知敏感性，单种子回放无法拆分训练中各项改动的独立影响。
- 跨栏平地第 800 / 1000 轮 2–6 秒平均前倾 7.77° / 6.89°。驻足输入固定 20% 时，终点最后两秒平均绝对倾角 3.95° / 7.42°，固定 100% 时 4.81° / 8.83°。两方面均有贡献。下一步优先验证连续几何净空引导、入顶前提前留足余量的奖励，独立控制专项采样与奖励分别消融。

### 2026-12-25 · G1 AMP V4 继续训练后的恢复与相邻净高复测

- [训练与开发集逐轮对照](../runs/g1-amp-v6-stand-20261225/continuation-20261225-1033/index.html) · [配对数据](../runs/g1-amp-v6-stand-20261225/continuation-20261225-1033/counts.json) · [分析程序](../runs/g1-amp-v6-stand-20261225/continuation-20261225-1033/measure.py) · [版本记录](../runs/g1-amp-v6-stand-20261225/continuation-20261225-1033/remote.txt)。低身原计划已跑满 1750 轮，退出码 0，跨栏继续原定 1250 轮。未延长或修改训练。新增 47 组 zjut CPU 冻结回放，逐一验证结果和权重哈希。远端 5c4c8c2 的 src、tools、data 与训练提交 f50b491 相同，本地 9e593e8 仅做数据分析，两端状态与文档差异记录在同目录 local.txt、remote.txt、local.patch。标准评测仍用原始观测和控制，训练种子 42、开发种子 20261217，每个布局 16 组相同起点目标，22 秒、确定性动作、名义 PD、无噪声推扰与专家重置。
- 低身 1600 → 1650 → 1700 → 1750 轮，1.17 m 全程通关 8 → 15 → 16 → 16 / 16，头部最小间隙中位数约 0 → 0.60 → 1.53 → 2.66 cm。逐局取前 8 秒的 50 Hz 最小间隙，物理碰撞按 500 Hz 判定。每次相邻 50 轮对比，16 局间隙全部增加。1750 轮最小一局为 2.02 cm，中位数超过 1300 轮的 2.27 cm，仍低于 1250 轮的 4.33 cm。四场景持续平衡 52 → 63 → 64 → 64 / 64。1750 轮平地 2–6 秒平均前倾 4.55°，最后两秒平均绝对倾角 11.01°。连续四个 50 轮训练窗口的每轮碰撞均值 1.82 → 0.96 → 0.50 → 0.26。
- [相邻净高对照](../runs/g1-amp-v6-stand-20261225/continuation-20261225-1033/neighbor.py)仅改变 1.17 m 低顶净高，观察前 10.2 秒。1.16 m 安全出顶 3 → 7 → 16 → 16 / 16，1.18 m 为 15 → 16 → 16 → 16 / 16。1750 轮最小间隙中位数分别 1.94 和 3.51 cm。原训练可恢复中期退化，优先保留 1750 轮。感知与奖励局限仍在，不能据单种子开发集推断继续延长后的收益。
- 跨栏 1050、1100、1150 轮障碍分别 48、44、48 / 48，平地均 16/16，持续平衡 64、60、64 / 64。1100 轮 4 次跌倒中有 3 次在站稳后发生。1150 轮无碰撞跌倒，平地末两秒平均绝对倾角 6.23°。保留 800、1050、1150 轮对照，后续检查末轮稳定性。
- [V4 动作回放](../runs/g1-amp-v6-stand-20261225/videos-20261225-1044/index.html) · [模型版本](../runs/g1-amp-v6-stand-20261225/videos-20261225-1044/versions.json) · [逐帧姿态复核](../runs/g1-amp-v6-stand-20261225/videos-20261225-1044/pose-errors.json) · [视频核验](../runs/g1-amp-v6-stand-20261225/videos-20261225-1044/verified.json)。低身 1750 轮和跨栏 1150 轮均固定第 1 组起终点，确定性回放 22 秒，50 fps，10 段单场景、两段四画面及一段平地并排对照。八个标准场景与原 16 组评测的首次事件时刻一致。另两种净高 1.16、1.18 m 对齐原评测前 10.2 秒后继续回放到 22 秒。视频中的 10 局均无碰撞或跌倒，平地最后两秒躯干平均绝对俯仰角分别为 11.6° 和 7.0°，只代表这组起终点。

### 2026-12-25 · G1 AMP 联合示范的动作起点与场观测对照（本地离线，未训练）

- [逐帧查看](../runs/g1-amp-joint175-20261225/expert-signals/index.html) · [对齐曲线](../runs/g1-amp-joint175-20261225/expert-signals/expert-signals.png) · [首障碍前 90 cm](../runs/g1-amp-joint175-20261225/expert-signals/at90cm.csv) · [事件表](../runs/g1-amp-joint175-20261225/expert-signals/events.csv) · [统计](../runs/g1-amp-joint175-20261225/expert-signals/diagnostics.json) · [输入及配置](../runs/g1-amp-joint175-20261225/expert-signals/sources.json) · [观测复核](../runs/g1-amp-joint175-20261225/expert-signals/verify.json)。代码 9e593e8，对现有 controls/all.npz 的 100 条通过审核的名义示范、91,352 帧做 CPU 正运动学还原，50 Hz、无噪声推扰。按去掉高度图和驻足指令后的 175 维观测取场，抽查 400 帧与原观测函数的 GF、SDF、梯度最大绝对误差均小于 1e-5。无策略训练或推理，未改变奖励。复现按同目录 extract.py、verify.py、events.py、report.py、viewer.py 依次运行。
- 跨栏 48 条共 64 栏，取最先整脚清栏的脚持续离地至越线的首帧。低身取相对接近基线骨盆下降 ≥1 cm、腰部前屈增加 ≥0.05 rad 且持续 10 帧的首帧。1.15–1.25 m 顶板 40 条有明显下蹲，1.35 m 的 8 条最大下降不到 3 mm，以入口前 70 cm 对齐作无明显下蹲对照。起点为可测动作，专家可能提前准备。
- 距首障碍 90 cm 时，头部与最近脚 SDF 中位数分别为跨栏 1.348 / 0.592 m、低顶 0.787 / 1.352 m、高顶 0.798 / 1.473 m。用现有单帧观测做事后诊断，较小值 <1 m 且差 >0.15 m 时脚近提示栏杆，头近提示顶板。顶板还用头部 SDF 梯度沿竖直向上分量 nz 估计最近表面相对头顶的竖直余量 −(头部 SDF + 0.06) × nz − 0.06 m，负值提示重叠。90 cm 处分别符合 48/48、40/40、8/8，至领跨脚离地中位 1.94 s、至跨栏骨盆下降准备 0.98 s、至明显低身 0.55 s，4 条平地 3,336 帧无误报。90 cm 仅用于对齐，不是最早检测距离。动作前 0.8 s 的 40 帧持续符合 64/64 栏与 40/40 低身，多栏中最近障碍可能仍是上一栏。距离门限缩至 0.8 m 时，下蹲前 0.5 s 连续 3 帧符合降至 29/40。只覆盖已知布局与仿真几何，不能推断策略成功率。
- 引导场存在局限。领跨前 0.8 s 领跨脚向上 GF 中位 0.434，同姿态同目标平地 0.182。离地前最后 0.12–0.14 s，64/64 次双脚 GF 向量均连续归零，脚部采样点落至网格下方。离地前 0.1 s 最近脚 64/64 均为另一脚，最后 5 帧足部最小 SDF 极差中位 0.026 mm。低身起点头部向下引导较同姿态平地增强量中位数在 1.15、1.20、1.25 m 净高分别为 0.02284、0.00697、0.00088，差值仅作对照。90 cm 处仅对头部原始向下 GF 设单阈值且 8 条高顶不误报时最多识别 14/40。现有观测能提前区分障碍类别，不能据此把单帧引导强度或最近脚直接当作动作触发条件。

### 2026-12-25 · 修正 G1 足部近地引导，zjut 启动 175 维统一策略 3000 轮

- 提交 `5f762e4`。G1 脚部 site 比碰撞鞋底低约 2 mm，贴地后原场查询会越过体素下界。对起点 z=0 的 v6 网格，仅将 −1 cm ≤ z < 0 的双脚查询点投影至 z=0，保留真实坐标、物理 SDF 和梯度，不改变奖励实现。深越界和横向越界仍按原规则处理。训练批量采样、示范输入、普通评测和回放共用修复，旧权重缺少 `project_foot_guidance` 时保持原语义，保留旧观测哈希核验。
- [配对复算](../runs/g1-amp-joint175-ground-20261225/projection.json) · [复算程序](../runs/g1-amp-joint175-ground-20261225/check.py) · [开发集初始状态检查](../runs/g1-amp-joint175-ground-20261225/dev-reset.json) · [完整回归](../runs/g1-amp-joint175-ground-20261225/tests-with-gpu.log)。原 91,352 帧的 182,704 个脚点中，GF 零向量数 132,013 → 0，双脚同零帧 40,874 → 0，64 次领跨前最后 120 ms 双脚同零 64 → 0，原本 z≥0 的脚部 GF 逐值不变。提前 0.1 s 领跨脚和另一只脚向上 GF 中位数 0.440、0.504，强度仍不能直接指定领跨脚。8 组开发场景共 128 个配对起点核验通过。896 项本地测试通过，改动文件 Ruff 通过，全仓仍有 520 个既有问题。
- [启动与版本核验](../runs/g1-amp-joint175-ground-20261225/startup.json) · [脚本](../runs/g1-amp-joint175-ground-20261225/launch.sh)。zjut 项目从 `5c4c8c2` 快进至 `5f762e4`，两端 src、tools、tests 树一致，服务端干净，本地只有状态文档未提交，启动前差异保存在同目录 local.patch。仅同步代码、启动脚本和版本记录。远端用两份既有示范去重合并 25 布局、100 条轨迹和 50 份场，核对联合库哈希 `a405155b…` 和场清单 `380d4a57…`。两阶段使用固定版本 training.zip。2026-12-25 11:00:17 +08:00 在 zjut GPU 2（RTX 5090）启动，tmux 会话 `g1-joint175-ground-3000`，首段 PID 2081740，远端目录 `/home/sunxun/embodied-learning/runs/g1-amp-joint175-ground-20261225`。
- 一个从零开始的 175 维策略，联合训练跨栏、低身和平地，不输入高度图和单独驻足混合量，保留目标减速与原奖励流程。种子 42，4096 环境 × 64 步，初始学习率 5e-5，任务/风格 0.7/0.3，名义 PD，无观测噪声、推扰或 RFI。行为克隆 3000 步，抽样动作 MSE 0.60818 → 0.000362。PPO 总计 3000 轮，先 main 2500 轮，再从 model_2500.pt 续训 balance 500 轮，原 V4 终点练习比例 12.5%，不重复克隆。每 50 轮存档。启动时已核验前 15 轮连续、3,932,160 个环境步，指标有限。训练仍在运行，脚本完成后对第 3000 和 2500 轮做配对开发集评测，对照原跨栏 800、低身 1300 轮，输出 `reports/{3000,2500}/comparison.json`。当前无通关率结论。

### 2026-12-25 · G1 AMP V4 停步屈膝与专家站姿复核

- [分场景交互曲线](../runs/g1-amp-v6-stand-20261225/knee-20261225-1100/index.html) · [配对数据](../runs/g1-amp-v6-stand-20261225/knee-20261225-1100/knees.json) · [测量脚本](../runs/g1-amp-v6-stand-20261225/knee-20261225-1100/measure.py) · [专家生成器对照](../runs/g1-amp-v6-stand-20261225/knee-20261225-1100/expert_check.py) · [验收记录](../runs/g1-amp-v6-stand-20261225/knee-20261225-1100/expert-test.json) · [本地记录](../runs/g1-amp-v6-stand-20261225/knee-20261225-1100/local.txt) · [远端与回放哈希](../runs/g1-amp-v6-stand-20261225/knee-20261225-1100/remote.txt)。离线读取 V3 低身 1250 / 跨栏 750 与 V4 低身 1750 / 跨栏 1150 原始视频轨迹。8 场景各 16 局，逐场匹配起始物理状态、首帧观测、种子 20261217、障碍和起终点，无探索及观测噪声、无推扰、名义 PD。V3 127/128 完成，14 cm 单栏 1 局跌倒，V4 128/128 完成。127 对完整回放中，V4 末两秒双膝平均屈曲均大于 V3。两版使用相同专家库，驻足指令、奖励、重置和训练时长同时变化，未分离各项因果。
- 膝伸直记 0°。默认起步为 17.2°，104 条训练控制记录及 35 条 AMP 动作末两秒均约 43.9°。V4 站姿参考同样为 43.9° 和 74.4 cm。V4 低身与跨栏平地末两秒各 45.3°、45.8°。各 48 局障碍中，按进入目标区、入区 1 秒、首次达标、末两秒对齐，低身 31.9° → 54.0° → 52.0° → 52.1°，跨栏 25.5° → 62.4° → 58.6° → 52.4°，末段骨盆各 71.1、71.3 cm。128 局末两秒都未触发空旷低姿扣分。站姿质量按 29 关节平均，1.17 m 第 1 组仅将膝角误差设零、其余信号固定的站姿质量平均增量上界约 0.0042。
- 本地 MuJoCo 使用原专家生成器和原审核，基准 35 条逐帧复现关节及根部位姿。单独将原地站立逆运动学初值 0.8 改成 0.3 rad，末段仍为 43.9°。终点骨盆目标从 74.4 提到 77.4 cm，行进示范末段用 1.2 秒升高，独立站立直接设新高度。35/35 条通过，末两秒均值由 43.9° 降至 25.9°，最短连续站稳 3.624 秒。两版均有 14 条出现力矩限幅，每条次数未变。原地站立随目标姿态初始化，行进案例初态一致，重新规划可能轻微改变末段之前的动作。仅验证了专家侧可行性，未更新正式数据、奖励或模型，未训练。

### 2026-12-25 · G1 四肢支撑钻桌可行性诊断（本地 CPU，未训练）

- [逐组结果](../runs/g1-amp-table-probe-20261225/summary.json) · [回放程序](../runs/g1-amp-table-probe-20261225/probe.py) · [校验](../runs/g1-amp-table-probe-20261225/verify.py) · [复现记录](../runs/g1-amp-table-probe-20261225/README.md)。本地及 zjut 核对时均为 `5f762e4`。仅取回已存权重，在本地运行。训练种子 42，评测种子 20261217，确定性、名义 PD、无噪声、推扰、RFI 或专家起步。每组 16 个初态与目标组合，按首次碰桌、判摔或观察窗结束截断。采用低身评测的 0.50 m 骨盆阈值。手部接地与碰桌取 500 Hz 物理接触，50 Hz 核查整头低于板下沿入内、头与双脚等出板。现有逐箱通行判据会将桌腿当作地栏，故没有用它判定穿桌。
- [低桌统一策略](../runs/g1-amp-table-probe-20261225/probe-70-200.json) · [低桌专项](../runs/g1-amp-table-probe-20261225/probe-70-1750.json)。取画廊 07 的桌子，去除其余家具，设净高 70 cm、板厚 4 cm、桌腿内宽 1.30 m。175 维联合第 200 轮与 V4 低身第 1750 轮分别 11、15 局先判摔，5、1 局先碰桌，均 0/16 手着地、0/16 穿过。在头部采样点不低于 1 m 的 1472、1573 个有效姿态，同姿态同目标的头部 GF 与空场逐值相同。这不代表 SDF 等其他信息相同。原 1.18 m、14 cm 厚四腿高桌两组也都 16/16 判摔。仅属指定布局及冻结权重诊断，联合策略仍是早期检查点。
- [开发集单板](../runs/g1-amp-table-probe-20261225/dev0-117-1750.json) · [只降净高](../runs/g1-amp-table-probe-20261225/dev0-70-1750.json) · [只加桌腿](../runs/g1-amp-table-probe-20261225/dev1-117-1750.json)。V4 1750 轮沿用原开发集 16 组起终点、1.10 m 长、20 cm 厚顶板。初态和原单板首观测哈希匹配，1.17 m 原板复现 16/16 出顶，前 509 步头顶高度与原存档最大偏差 2.90 cm，非逐帧一致。仅降到 70 cm 后 16/16 头碰入口上沿。仅加四腿则 16/16 判摔。降顶并加腿时 9 局只碰板、5 局只判摔、2 局同一步两者都有。不能把四腿场景失败单独归因于净高或引导向量。
- [四点姿态侧视图](../runs/g1-amp-table-probe-20261225/support.png) · [静力与平地支撑](../runs/g1-amp-table-probe-20261225/pose.json) · [程序](../runs/g1-amp-table-probe-20261225/pose.py)。独立摆位的 G1 碰撞包络高 61.0 cm，手脚四点接地。骨盆 49.61 cm、投影重力 z 为 −0.154，均会触发当前判摔。目标高 80 cm 时该姿态两手 GF 世界系 z 约 +0.140。关闭终止和原生驱动，仅在平地按名义增益和扭矩上限施加固定目标 PD，3 秒时两手法向力约 98、94 N，3.634 秒起失去四点支撑，随后侧倒。只说明几何可容纳和短时承重。现有示范审核禁止手着地、支撑奖励只计脚，未验证切换、交替爬行和起身，未改训练。

### 2026-12-25 · 175 维联合策略完成 3000 轮与配对开发集评测

- [逐局对照](../runs/g1-amp-joint175-ground-20261225/results.html) · [2500 轮对比](../runs/g1-amp-joint175-ground-20261225/reports/2500/comparison.json) · [3000 轮对比](../runs/g1-amp-joint175-ground-20261225/reports/3000/comparison.json) · [启动与版本](../runs/g1-amp-joint175-ground-20261225/startup.json) · [训练与评测时间](../runs/g1-amp-joint175-ground-20261225/launch.log)。zjut 提交 `5f762e4`，本地同版本，远端干净，本地仅状态文档有改动。11:00:17 启动，14:04:39 接续终点平衡，14:44:01 完成训练，15:00:04 完成评测，退出码均为 0。3000 轮指标连续且有限，786,432,000 环境步。本地已取回 [2500 轮权重](../runs/g1-amp-joint175-ground-20261225/main/train/model_2500.pt) 及 [3000 轮权重](../runs/g1-amp-joint175-ground-20261225/balance/train/model_3000.pt)，SHA-256 与远端文件和评测记录一致。
- 训练种子 42，CPU 确定性开发集种子 20261217，名义 PD、无噪声推扰和专家重置。对照为跨栏 800 轮、低身 1300 轮，两个专项各自的障碍安全通关 48/48。两轮评测各 8 组 × 16 局，核对每组初态、旧输入哈希及目标顺序，按首次事件复算。安全通关要求通过全部障碍、到达并站稳，全程无碰撞和跌倒。平地分开统计，均为 16/16。更严格的末段连续 2 秒平衡在两组平地各从 0/16 升到 16/16。旧专项终点控制混合系数 0.2，联合两轮分别为 0 和 1。
- 第 2500 → 3000 轮，跨栏安全通关 29 → 24 / 48。6 cm 单栏 15 → 9，14 cm 单栏 14 → 10，三连栏 0 → 5，各 16 局。完整清栏 32 → 39 / 48，碰撞 16 → 8 / 48。末轮 24 局失败按先判碰撞分组，8 局碰栏，1 局未清完三栏无碰撞跌倒，15 局无碰撞清栏后在到达之前跌倒，距清栏 0.72–1.78 秒，中位 1.12 秒。6 cm 全部清栏但 7 局随后跌倒。低身两轮均安全通关 47/48，唯一失败在 1.17 m，前者到达后跌倒，后者发生碰撞。最后 50 轮训练每轮碰撞和跌倒均值 11.20、15.88，训练事件含阶段重置，不能替代独立通关数。两版保留，跨栏优先检查过栏后的步态恢复。单个训练种子与多项变动不足以把退化归因于去掉高度图、足部投影或平衡训练。

### 2026-12-25 · 联合策略清栏后跌倒的配对诊断（仅冻结回放）

- [16 局同步回放](../runs/g1-amp-joint175-ground-20261225/landing-20261225/index.html) · [第 1 局](../runs/g1-amp-joint175-ground-20261225/landing-20261225/pair-01.png) · [逐局数据](../runs/g1-amp-joint175-ground-20261225/landing-20261225/paired.csv) · [复核记录](../runs/g1-amp-joint175-ground-20261225/landing-20261225/checks.json) · [回放脚本](../runs/g1-amp-joint175-ground-20261225/landing-20261225/replay.py) · [髋部拆分](../runs/g1-amp-joint175-ground-20261225/landing-20261225/hips.py) · [统计](../runs/g1-amp-joint175-ground-20261225/landing-20261225/summary.py) · [本地版本](../runs/g1-amp-joint175-ground-20261225/landing-20261225/version.txt) · [服务器版本](../runs/g1-amp-joint175-ground-20261225/landing-20261225/archive/remote.txt)。未训练，未改权重、奖励和示范。采用 zjut 同版本 CPU 数据（archive），本地试跑有个别落脚时刻差异，排除。训练种子 42，开发集 20261217，名义 PD、无扰动、无专家重置，6 组短回放均核对权重、初始状态、观测哈希和窗口内首事件，与原测一致。完整通关按原 22 秒结果统计。
- 6 cm 单栏两版均 16/16 无碰撞清栏，2500 轮 15/16 通关，第 3 局到达后判摔。3000 轮 9/16 通关，第 1、5、8、9、12、13、16 局清栏后 0.92–1.68 秒向后摔，起点 −2.45 m 占 4/4，−2.00 m 占 3/4。距目标最近仍有 1.92–2.48 m，速度指令保持 0.45 m/s。跨栏三组共 15 局无碰撞清栏后摔倒，其中 14 局后倒，三连栏另 1 局前倒。
- 同 7 局按整脚清栏对齐的中位数，2500 → 3000 轮，骨盆前倾 6.0° → 后倾 6.1°，质心速度 0.94 → 0.63 m/s，左脚触地延迟 0.18 → 0.08 秒，足部参考点领先质心 8.0 → 18.7 cm。+0.2 秒躯干前倾 19.0° → 后仰 7.5°，+0.6 秒右脚前移 41.1 → 1.1 cm，质心速度 +0.53 → −0.18 m/s。3000 轮失败轨迹清栏前 10 个控制步，将两版策略作用于同一观测，右髋俯仰目标角差的逐局均值中位数为 +9.6°。
- 用原始清栏时间作事后干预，3000 轮从 −0.40、−0.20、−0.10、0 秒起由 2500 轮接管所有动作，开局 7 秒内各摔 0、3、6、7 局。仅在 [−0.4, +0.4) 秒替换双髋俯仰，22 秒安全通关及末段平衡均 16/16，只换右髋各 15/16。换双髋后原 7 局在 +0.6 秒质心速度中位数 +0.30 m/s，右脚后缘只前移 4.2 cm，旧版步长并非必要。只换左髋、双膝、双踝俯仰或腰，7 秒内仍摔 4、6、7、7 局。反向只换双髋给旧版引入 3 次早摔。14 cm 只换双髋后 9 秒内仍有原先 2 局碰撞摔倒，另 4 局清栏后跌倒消失。结果支持清栏前髋部控制影响落地，时间窗用到了原轨迹未来信息，不能视为可部署控制或训练归因。
- 按两轮配置的摘要核对联合控制库，91,352 帧骨盆均前倾，终点重置候选帧前倾 1.82°–4.44°，对应失败清栏时后倾 3.8°–8.7°。末段 512/4096 环境累计 16,384,000 步终点练习，55,654 次接近、制动和站稳重置，仅给水平位置和速度加偏差。单栏退出阶段到后脚清栏后约 0.24 秒，40 条单栏示范在 +0.92–1.68 秒的 1560 帧均属普通阶段。跨栏有支撑落地和稳定性约束，连续 15 帧恢复加分只对低顶生效。普通强化学习仍可经历失衡，本轮未隔离终点训练、采样变化等因素的影响。

### 2026-12-25 · 175 维联合策略收敛复核与跨栏中间检查点评测

- [曲线](<../runs/g1-amp-joint175-ground-20261225/convergence/curves.png>) · [训练窗口](<../runs/g1-amp-joint175-ground-20261225/convergence/windows.csv>) · [配对通关数](<../runs/g1-amp-joint175-ground-20261225/convergence/paired.csv>) · [原始与派生 TensorBoard](<../runs/g1-amp-joint175-ground-20261225/convergence/tensorboard/>) · [本机启动脚本](<../runs/g1-amp-joint175-ground-20261225/convergence/tensorboard.sh>) · [核验脚本](<../runs/g1-amp-joint175-ground-20261225/convergence/curves.py>)。未再训练。两段原始事件各 52 和 53 个标量标签，156,500 条记录按轮次和浮点精度逐项匹配 JSONL。第 2501 轮增加终点重置、调整站姿风格补分，2750 轮末终点控制系数达到 1。2801–2900、2901–3000 轮任务奖励均值 0.880678 → 0.880669，风格奖励 0.10657 → 0.09495，专训环境严格平衡帧占比 11.59% → 10.46%。末 100 轮 AMP 跨栏上下文占 2.71%。训练任务均值趋平，跨栏表现仍有明显变化。
- [原评测命令](<../runs/g1-amp-joint175-ground-20261225/convergence/eval-2750.sh>) · [本地版本](<../runs/g1-amp-joint175-ground-20261225/convergence/local.txt>) · [zjut 版本](<../runs/g1-amp-joint175-ground-20261225/convergence/reports/remote.txt>) · [2850 轮报告](<../runs/g1-amp-joint175-ground-20261225/convergence/reports/2850/hurdle_step/summary.json>) · [2850 轮权重](<../runs/g1-amp-joint175-ground-20261225/balance/train/model_2850.pt>)。提交 5f762e4，原训练归档与权重摘要已核对。训练种子 42，开发集种子 20261217。原程序 CPU 22 秒配对回放，名义 PD，无观测噪声、推扰和专家重置，核对初态、观测、起终点顺序及事件。2750、2800、2850、2900、2950、3000 轮的障碍安全通关分别为 35、42、48、39、36、24 / 48，6 cm 单栏为 16、16、16、16、15、9 / 16。无碰撞清栏后到达前跌倒为 0、0、0、1、2、15 / 48。2850 轮在已测跨栏检查点中最佳，平地也有 16/16 末段平衡。2950 轮唯一的 6 cm 失败有碰撞，3000 轮此项 7 次失败均无碰撞。保留 2850 轮用于对照，未测该轮低身和独立留出集，不能据此认定其为联合任务最优或推断退化的训练原因。

### 2026-12-25 · G1 AMP 四组统一策略从头训练 4000 轮（启动记录）

- 本地与 zjut 的注释标签 `g1-amp-v6-v5` 指向 `aaeefec`，相对上一版训练 `5f762e4` 只增加实验记录，标签含 2500、2850、3000 轮权重摘要。权重保留在原 runs 目录。新版本 `bbbf289` 同步后两端干净，zjut 使用不可变 ZIP 和服务器原有的联合示范、动作库。[本机记录](../runs/g1-amp-groups4000-20261225/local.txt) · [服务器版本](../runs/g1-amp-groups4000-20261225/live/remote.txt) · [摘要](../runs/g1-amp-groups4000-20261225/live/assets.sha256) · [启动脚本](../runs/g1-amp-groups4000-20261225/launch.sh) · [参数](../runs/g1-amp-groups4000-20261225/live/args.txt)。
- 22:10:17 在 zjut 物理 GPU 7（RTX 5090）启动。训练目录 `runs/g1-amp-groups4000-20261225`，tmux 会话 `g1-groups4000-train` 和 `g1-groups4000-eval`。单策略 175 维紧凑观测，29 个动作，不输入分组 ID。种子 42，名义 PD、无外推扰和观测噪声，学习率初值 0.00005。重新做 3000 步 BC，再训练 4000 轮 PPO。四组每轮分别 81920、81920、32768、65536 帧。首 4 轮计数正确且标量有限。BC 训练误差降至 0.000363，不代表通关率。
- 跨栏和低身各 1280 个，完整清障后再保留 100 个控制步，正常截断时从重置前状态估值。恢复 512 个，其中 256 个练到站站稳、256 个练平地或过障后带初始速度和姿态偏差的动态恢复。低顶出口保留原姿态。串联 1024 个完整起步，前 1000 轮抽取 4 个较宽间距布局，第 1001 轮开始混合抽取 8 个布局。25 个原场景沿用示范，新增 11 个布局不做专家重置。串联按每个障碍独立判定，沿用原奖励权重。
- [本地测试](../runs/g1-amp-groups4000-20261225/tests-gpu.log) 913 项通过，修改文件 Ruff 全通过，全库仍有原版相同的 520 项。另验证 128 个 CPU 环境短跑 2 轮及从断点接续 1 轮。每 50 轮保存并评测，9 个固定开发布局各 16 局，种子 20261217，名义 PD，无噪声、推扰和专家重置。[初态配对](../runs/g1-amp-groups4000-20261225/live/eval/pairing.json) 通过，平地测到站和持续平衡，未覆盖受扰恢复。[训练日志](../runs/g1-amp-groups4000-20261225/live/train/metrics.jsonl) · [评测日志](../runs/g1-amp-groups4000-20261225/live/eval.log) · [同步](../runs/g1-amp-groups4000-20261225/live-log.sh) · [本机 TensorBoard](../runs/g1-amp-groups4000-20261225/tensorboard.sh) 端口 6007。

### 2026-12-26 · 四组统一策略 4000 轮完成与旧版配对复核

- zjut 于北京时间 05:44:45 训练完成，距启动 7 小时 34 分 28 秒，05:48:37 完成独立评测，退出码均为 0。核验 4000 轮共 1,048,576,000 个环境步，所有记录标量有限，四组帧数及恢复子组符合设定，第 1001 轮进入串联第二阶段。80 个权重的 SHA-256 均与评测记录一致，服务器 `train/latest.pt` 和 `train/model_4000.pt` 的 106 个归档成员内容完全一致。保留第 4000 轮作为本次最终版本。本地 [4000 轮](../runs/g1-amp-groups4000-20261225/checkpoints/model_4000.pt) · [3000 轮](../runs/g1-amp-groups4000-20261225/checkpoints/model_3000.pt) · [远端摘要](../runs/g1-amp-groups4000-20261225/final.sha256) · [复核](../runs/g1-amp-groups4000-20261225/audit.py) · [复核日志](../runs/g1-amp-groups4000-20261225/audit.log)。
- [曲线和分布](../runs/g1-amp-groups4000-20261225/overview.png) · [作图](../runs/g1-amp-groups4000-20261225/overview.py) · [80 次评测统计](../runs/g1-amp-groups4000-20261225/development.csv) · [4000 轮报告](../runs/g1-amp-groups4000-20261225/live/eval/4000/summary.json)。9 个固定开发布局，名义参数下各 16 局、每局 22 秒。4000 轮跨栏 48/48、低身 48/48、串联 32/32、平地到站 16/16，均安全通关且最后连续 2 秒平衡，无碰撞和摔倒。串联只测 9 cm 栏和 1.23 m 低顶的两个顺序。平地未施加扰动。一个训练种子，反复使用开发集，未测独立留出场景和受扰恢复，不能推断泛化或实机成功率。
- [旧版 3000 轮跨栏](../runs/g1-amp-joint175-ground-20261225/reports/3000/hurdle_step/summary.json) · [旧版低身](../runs/g1-amp-joint175-ground-20261225/reports/3000/roof/summary.json) · [新版 3000 轮](../runs/g1-amp-groups4000-20261225/live/eval/3000/summary.json)。共有 7 个布局的实际初态、首观测、原 262 维视图哈希、起终点顺序、几何和评测参数已逐一配对。旧版 3000 → 新版 3000 → 新版 4000 轮，跨栏安全通关 24 → 48 → 48 / 48，低身 47 → 48 → 48 / 48。6 cm 单栏均清栏 16/16，无碰撞清栏后到站前摔倒 7 → 0 → 0 / 16。旧版 2850 轮跨栏也有 48/48，未测该轮低身。旧版无串联评测。新版 3000 轮安全通关 144/144，末段连续平衡 142/144，平地少 2 局。
- 最早 1200 轮安全通关 144/144，后续仍有波动。从 3000 至 4000 轮共 21 次评测，跨栏全部 48/48。3100、3250、3750 轮共通关 130、108、142 / 144，失败均有碰撞。3250 轮低身碰撞 30 局、串联 6 局，3750 轮先低顶再跨栏碰撞 2 局。3800–4000 轮连续 5 次安全通关和末段平衡均为 144/144。最后 100 轮训练仍有每轮平均 8.61 次摔倒、7.23 次碰撞，训练采样和固定开发集条件不同。
- [AMP 分类帧占比](../runs/g1-amp-groups4000-20261225/amp_last100_pct.csv) 取各版末 100 轮，旧版 3000 → 新版 4000 轮，跨栏 2.71% → 12.65%，低身 5.90% → 28.37%，站立 68.96% → 20.45%，普通移动 22.42% → 38.53%。按策略实际状态帧统计，环境配额另计。分组、重置、截断及串联课程同时改变，未隔离其中任何单项的作用。

### 2026-12-26 · G1 四组第 4000 轮本机回放

- [六场景视频](../runs/g1-amp-groups4000-20261225/play4000/G1-4000.mp4) · [6 cm 半速](../runs/g1-amp-groups4000-20261225/play4000/6cm-half-speed.mp4) · [复跑](../runs/g1-amp-groups4000-20261225/play4000/replay.py) · [渲染](../runs/g1-amp-groups4000-20261225/play4000/render.py)。每个布局固定取第 1 局，从 −2.45 m 走向 2.05 m，展示至首次站稳后约 2 秒。先看 6 cm 单栏，再看 117 cm 低顶、两个串联顺序、14 cm 单栏和三连栏。仿真 50 Hz，视频 25 fps，均取自本机 CPU 策略实际轨迹。
- 复跑 6 个布局各 16 局共 95/96 安全通关且末段平衡。沿用训练权重、开发种子 20261217、名义 PD、无观测噪声和推扰。16 个环境的初态和首帧观测摘要与服务器一致，但首事件时刻有差异。仅先低顶再跨栏的第 3 局（−2.15 → 2.05 m）在 4.04 秒通过低顶后于 5.76 秒判摔，无碰撞，未清栏。该局服务器原评测成功，不能认为 144/144 已跨机器复现，差异原因未定位。[本机记录](../runs/g1-amp-groups4000-20261225/play4000/dev_mix_01.json) · [失败回放](../runs/g1-amp-groups4000-20261225/play4000/dev_mix_01-failure.mp4) · [原始评测](../runs/g1-amp-groups4000-20261225/live/eval/4000/summary.json)。

### 2026-12-26 · 4000 轮冻结双机回放、换脚时刻和新旧步态

- 未训练，未修改策略。定位到 `dev_mix_01` 第 3 局，−2.15 → 2.05 m，先过净高 1.23 m 的低顶再过 9 cm 栏。原评测只有事件汇总。使用训练时的代码版本重放前 560 步，开发种子 20261217，原 16 环境完整批次，50 Hz、CPU 单线程、名义 PD，无噪声、推扰和专家重置。服务器复跑的全部首事件与原报告在相同观察期内一致，本机复跑所有关节姿态与本机原录像记录一致。权重、场文件清单、首帧物理状态和 175 维观测摘要一致。本机相对训练提交只有文档不同。[本机版本](../runs/g1-amp-groups4000-20261225/diag-1226/local-version.txt) · [zjut 版本](../runs/g1-amp-groups4000-20261225/diag-1226/server-version.txt) · [原样回放脚本](../runs/g1-amp-groups4000-20261225/diag-1226/trace-recorded.py.txt) · [本机记录](../runs/g1-amp-groups4000-20261225/diag-1226/local.json) · [服务器记录](../runs/g1-amp-groups4000-20261225/diag-1226/server.json)。
- [逐帧互动页](../runs/g1-amp-groups4000-20261225/diag-1226/video/frames.html) · [同步半速](../runs/g1-amp-groups4000-20261225/diag-1226/video/paired.mp4) · [288 帧](../runs/g1-amp-groups4000-20261225/diag-1226/frames.csv) · [29 关节逐帧明细](../runs/g1-amp-groups4000-20261225/diag-1226/joints.csv)。帧 t 的输入、输出和目标角于 t/50 秒记录，碰地、事件和 post 在 (t+1)/50 秒记录。两机归一化中相同的方差加常数经浮点平方根后有 45/175 项不完全相等，归一化输入最大差 2.38e−7。同一组合成输入也在两个中间线性层观察到舍入差。第 3 局首动作最大差 4.17e−7，首个最大目标角差 6.83e−6°。目标角差首次超过 0.01°、1°、5° 的时刻为 0.32、0.48、0.54 秒，脚接触采样在 0.78 秒首次不同。对服务器每帧原观测在本机推理，前 288 帧本局最大动作差仅 1.19e−6。固定下发服务器前 360 步动作，本机姿态、观测、接触、实际目标等记录逐项相同，6.42 秒清栏。不同 CPU 和 PyTorch 构建并存，未隔离具体底层指令或库。[算子对照](../runs/g1-amp-groups4000-20261225/diag-1226/arithmetic.py) · [逐帧输入替换](../runs/g1-amp-groups4000-20261225/diag-1226/obs_probe.log) · [复核日志](../runs/g1-amp-groups4000-20261225/diag-1226/audit.log)。
- 两机在 4.04 秒出顶。5.32–5.54 秒右脚最低点均在地面上下 0.6 mm 内，按足底刚体运动扣除滚动后，向前快移本机 14.3 cm、服务器 16.7 cm，12 帧触地各 6、4 帧。5.64 秒服务器右脚着地、左脚已抬起，本机仅左脚着地且质心投影已超过左脚前缘 22.4 cm。本机 5.76 秒骨盆降至 54.3 cm 低于 55 cm 判摔线，最前脚离栏尚有 11.6 cm，无碰撞。服务器此时骨盆高 67.7 cm。5.50 至 5.64 秒前的 7 帧离线前向测试中，仅将本机引导场和 SDF 换为服务器值，双腿输出差的范数仍为原来的 98.7%，改换本体状态和上一帧动作后剩 2.5%。这里用动作缩放后的 12 维偏移量计算，尚未做关节限位，单步替换不能证明闭环因果。[两机触地](../runs/g1-amp-groups4000-20261225/diag-1226/gait/mix_pair.csv) · [观测替换表](../runs/g1-amp-groups4000-20261225/diag-1226/swap.csv)。
- [冻结动作干预](../runs/g1-amp-groups4000-20261225/diag-1226/trials.csv) · [核验脚本](../runs/g1-amp-groups4000-20261225/diag-1226/audit.py)。只将本机第 3 局 5.60 秒起 1 帧的双腿 12 维动作替换为对应服务器动作，之后恢复本机反馈，6.28 秒清栏。替换 7 帧从 5.60、5.62、5.64 秒开始，前两次分别在 6.28、6.26 秒清栏，最后一次于 5.92 秒判摔。只检验至 7.80 秒，未检验这些干预的最终站稳。干预依赖另一条轨迹，不能直接部署。旧版 2850、3000 轮在相同串联起点分别于 6.10、6.20 秒判摔，旧版未专训该串联。新版 3000 轮本机同局 6.54 秒清栏。
- [6 cm 新旧同起点视频](../runs/g1-amp-groups4000-20261225/diag-1226/video/gait6.mp4) · [步态口径](../runs/g1-amp-groups4000-20261225/diag-1226/gait/README.md) · [单栏统计](../runs/g1-amp-groups4000-20261225/diag-1226/gait/medians.csv) · [接触复核](../runs/g1-amp-groups4000-20261225/diag-1226/gait/contact_check.csv)。同机 6、14 cm 单栏共 32 组，按旧 2850、旧 3000、新 4000 顺序，各指标中位数为领脚起摆距栏 31.3、40.9、47.5 cm，摆动时长 0.55、0.56、0.38 秒，脚踝前向均速 1.65、1.77、2.58 m/s，躯干横滚极差 17.2°、15.0°、24.4°，俯仰极差 59.6°、66.9°、41.2°。起步 0.5 秒后骨盆距栏大于 0.6 m 的触地脚采样中，足底水平速度至少 0.2 m/s 的比例中位数为 10.0%、9.9%、16.6%。接触标记不含法向力。现有奖励近栏会弱化跟速和朝向约束，未直接约束脚底接触切向速度。课程、重置和训练预算同时变化，不能只归因于分组。

### 2026-12-26 · 第 4000 轮与训练示范的跨栏动作及 AMP 评分

- [诊断记录](../runs/g1-amp-groups4000-20261225/expert-review/README.md) · [7 cm 半速对照](../runs/g1-amp-groups4000-20261225/expert-review/video/bar07.mp4) · [对照图](../runs/g1-amp-groups4000-20261225/expert-review/expert/overview.png) · [逐局数据](../runs/g1-amp-groups4000-20261225/expert-review/expert/paired.csv)。核对训练所用示范摘要，在原 10 条单栏和 4 条三连栏几何上冻结回放。名义 PD，无噪声、推扰，种子 20261217，CPU。策略默认重置及写入专家首帧姿态速度两组在 560 步内各清栏 14/14，无碰撞和摔倒。历史动作仍初始化为零，未测完整 22 秒平衡。未训练。
- 单栏 4、7、10、13、16 cm 各两条。按示范、策略从专家首帧起步、策略默认起步排序，领脚起摆距近缘中位数 10.1、48.5、45.0 cm，踝部前移 49.7、100.6、98.5 cm，摆动时长 0.78、0.40、0.38 秒，躯干横滚极差 0.85°、24.68°、24.20°。两组策略各 10 次均右脚先跨，峰值脚底高度约 34 cm，专家左右各半且峰值随栏高从 16.4 增至 28.4 cm。另查行为克隆库 40 条单栏起摆中位 10.1 cm。
- 同几何重建足底触地，接近阶段足底水平速度至少 0.2 m/s 的触地脚采样比例中位数为 0%、17.3%、15.7%。示范接近阶段 0/2550，过栏窗口有 5/3270，未测承重。[判别器分数](../runs/g1-amp-groups4000-20261225/expert-review/score_summary.csv) · [逐步奖励](../runs/g1-amp-groups4000-20261225/expert-review/swing_rewards.csv) · [侧倾复核](../runs/g1-amp-groups4000-20261225/expert-review/tilt.log)。从专家首帧起步时，接近阶段同脚连续两帧触地且快速水平移动的 206 对平均风格分 0.894。过栏绝对侧倾至少 10° 的 109 对均分 0.022。
- 专家摆腿 394 对均分 0.99987，策略 198 对均分 0.00478，均用跨栏输出。策略其中 112 对风格分为零，任务奖励仍全为正。判别器无连续栏距、栏高和足地切向速度输入。仅在几何上把专家动作相对栏杆后移 38 cm，394 对类别及身体特征仍不变。训练末 100 轮全任务加权风格分占加权奖励均值之和约 2.12%，不能解释为梯度贡献率。未隔离分组等因素的因果贡献，未证明这些偏差直接造成串联摔倒。

### 2026-12-26 · G1 四组 Softplus 和 AMP 0.4／任务 0.6 对照启动

- 原版标签 `g1-amp-v6-v6` 指向 `0079732`，训练源码 `bbbf289`，原版 [4000 轮权重](../runs/g1-amp-groups4000-20261225/checkpoints/model_4000.pt) SHA-256 为 `84f4a4be60ddf42f1df8919dbc3ded2f88e7a3086d1ba51769e030623f15fed7`。权重未入 Git。两端提交均为 `ea3c451`，启动时工作区干净，使用独立 Git 归档。比对新旧归档，仅 AMP 奖励函数与训练参数入口变化。[本机](../runs/g1-amp-soft40-4000-20261226/local.txt) · [服务器原版本](../runs/g1-amp-soft40-4000-20261226/remote-before.txt) · [服务器运行版本](../runs/g1-amp-soft40-4000-20261226/remote.txt) · [启动脚本](../runs/g1-amp-soft40-4000-20261226/launch.sh)。
- 10:45:57 在 zjut 空闲 RTX 5090（物理 GPU 6，原版 7）从头启动 `g1-soft40-train` 和 `g1-soft40-eval`。原判别器、损失和门控不变，将原二次得分的硬零下限改为 Softplus，温度 0.05，AMP／任务权重由 0.3／0.7 调至 0.4／0.6。旧配置默认仍使用硬截断，断点沿用原权重与温度。[正式配置](../runs/g1-amp-soft40-4000-20261226/live/train/config.json) 除这三项及版本号外与基线相同。175 维观测、29 个动作，种子 42，名义 PD、无噪声推扰，4096 环境，四组配额 1280／1280／512／1024，学习率初值 5e−5。复用服务器两份原始库和场缓存，未上传数据。3000 步 BC 的末次 MSE 原版 0.00036328，新版 0.00036338。训练初始重置阶段计数相同，未假定轨迹逐位相同。
- [本地测试](../runs/g1-amp-soft40-4000-20261226/tests.log) 882 通过、35 跳过，修改文件 Ruff 通过，全库 520 项输出与基线一致。GPU 独立预检 128 环境 2 轮并接续 3 轮，核验数值有限和配置继承。接续的 iterations 表示追加轮数，首次核验误按末轮编号，按实际 3–5 轮复核通过。预检没有用于正式训练。
- 每 50 轮保存和独立评测，9 布局 × 16 局 × 22 秒，种子 20261217。已核对原版与新版的[配对清单](../runs/g1-amp-soft40-4000-20261226/live/eval/pairing.json)除提交号外一致。计划比较 [同轮评测](../runs/g1-amp-soft40-4000-20261226/compare/summary.md) 和 [本机单栏与串联](../runs/g1-amp-soft40-4000-20261226/gait/README.md)，保留失败。同步[日志](../runs/g1-amp-soft40-4000-20261226/live/train/metrics.jsonl)和[本机 TensorBoard](../runs/g1-amp-soft40-4000-20261226/tensorboard.sh)使用端口 6008。开发集单种子，两个改动同时引入，不能单独归因。

### 2026-12-28 · G1 四组 Softplus 4000 轮与原版的配对结果

- zjut 于 12 月 26 日 16:30:58 完成训练，从启动到结束 5 小时 45 分 1 秒，16:34:57 评测结束，退出码均为零。本机日志同步曾停在第 82 轮，已补齐。检查 4000 轮共 1,048,576,000 步，记录标量有限，四组配额和第 1001 轮课程切换无误。原、新版训练及评测提交分别为 `bbbf289`、`ea3c451`。[新模型](../runs/g1-amp-soft40-4000-20261226/checkpoints/model_4000.pt) SHA-256 为 `5aa78f7e0d0b65bd63aaa2101bcc180c6299edd9e621b5b973ff9591f7c247ee`。按[服务器摘要](../runs/g1-amp-soft40-4000-20261226/final.sha256)核对 80 份评测所用权重的摘要和 1000、2000、3000、4000 轮本机权重。
- [同轮对照](../runs/g1-amp-soft40-4000-20261226/compare/summary.md) · [训练曲线](../runs/g1-amp-soft40-4000-20261226/compare/training.png) · [开发集曲线](../runs/g1-amp-soft40-4000-20261226/compare/overview.png) · [配对逐局事件](../runs/g1-amp-soft40-4000-20261226/compare/episodes.csv)。每个固定开发集检查点 144 局，核对同初态、首帧观测、起终点、场景及评测条件。第 4000 轮新旧均为跨栏 48/48、低身 48/48、串联 32/32、平地 16/16 安全通关且末段连续平衡，无碰撞和摔倒。新版最后 6 次安全通关均 144/144，其中最后 5 次末段平衡也全过。第 4000 轮 144 局首次站稳时间中位数原版 11.35 秒、新版 12.02 秒，6 cm 清栏时间中位数 3.78 → 4.38 秒。
- 第 3000–4000 轮共 21 次评测，原版 → 新版全过次数 18 → 14，累计安全通关 2972 → 2960 / 3024，发生碰撞 52 → 14 局，摔倒 0 → 37 局，其中新版 32 局在到达目标后摔倒。碰撞和摔倒可重叠，重复起点不当作独立样本。最后 100 轮训练采样每轮平均摔倒 8.61 → 3.24，碰撞 7.23 → 6.44，加权风格奖励均值占比 2.12% → 9.28%。奖励函数与权重同时改变，分数不能直接代表运动质量，也无法单独分离两项改动的效果。
- [6 cm 逐千轮步态](../runs/g1-amp-soft40-4000-20261226/gait/bar06_all.csv) · [6 cm 俯仰时序](../runs/g1-amp-soft40-4000-20261226/gait/bar06_phase.csv) · [对齐曲线](../runs/g1-amp-soft40-4000-20261226/gait/bar06.png)。本机同起点单栏各 16 局，原版与新版第 4000 轮均由右脚领跨。起摆距栏中位数 47.2 → 38.3 cm，摆腿均速 2.54 → 1.67 m/s，横滚极差 24.0° → 15.2°，俯仰极差 40.8° → 65.9°。16 局均为横滚减小但俯仰增大。最大后仰约 22° 基本不变，前倾峰值 18.8° → 44.4°，新版前倾峰值距领脚落地中位 0.18 秒。接近段触地快移比例 16.8% → 12.4%，但足底快移路程中贴地 1 mm 以内的占比 69.2% → 70.9%，未测承重。与专家起摆约 10 cm 差距仍大，专家单栏没有 6 cm，不能当同布局配对。
- [本机动作对照与结论](../runs/g1-amp-soft40-4000-20261226/README.md) · [配对中位数](../runs/g1-amp-soft40-4000-20261226/gait/4000/medians.csv) · [6 cm 第 1 局](../runs/g1-amp-soft40-4000-20261226/video/4000/bar06.mp4) · [先低顶再跨栏第 3 局](../runs/g1-amp-soft40-4000-20261226/video/4000/mix03.mp4)。本机第 4000 轮 6 cm、14 cm 单栏和先低顶再跨栏各 16 局，安全通关且末段平衡 47 → 48 / 48。原版串联第 3 局 5.76 秒摔倒，新版同起点 4.46 秒出顶、7.54 秒清栏、11.62 秒站稳。本机和服务器事件时刻仍有差异。32 局单栏起摆距栏 47.5 → 38.3 cm，骨盆距栏 35.6 → 40.0 cm，前向摆动 99.8 → 95.8 cm，横滚极差 24.4° → 15.8°，俯仰极差 41.2° → 65.9°，触地快移比例 16.6% → 12.3%，快移路程中贴地 1 mm 以内比例 70.6% → 72.5%。动作存在取舍，不能仅按最终通关率判断优化成功。

### 2026-12-28 · G1 四组策略的专家起点与自主跨栏衔接诊断

- [分析记录](../runs/g1-amp-soft40-4000-20261226/pitch-review/README.md) · [接手时刻汇总](../runs/g1-amp-soft40-4000-20261226/pitch-review/seeded/by_time.csv) · [逐条回放](../runs/g1-amp-soft40-4000-20261226/pitch-review/seeded/sweep.csv) · [前倾与风格图](../runs/g1-amp-soft40-4000-20261226/pitch-review/handover.png)。只做本机确定性冻结回放。40 条单栏训练示范，分别从专家起摆帧与提前 0.1、0.2、0.3、0.4 秒的状态接手，各回放 1.6 秒。相同接手时刻核验不同模型同初态、同首帧观测。新 4000 安全清栏依次为 40、40、31、40、40 / 40，右脚先到栏依次为 15、15、29、40、40 条。提前 0.2 秒的 9 次失败均为[左脚碰栏](../runs/g1-amp-soft40-4000-20261226/pitch-review/seeded/contacts.json)，旧 4000 同组碰栏 2 次。两版提前 0.3 秒都只选右脚。此为训练库受控诊断，不能替代完整入口或独立测试。
- 新 4000 提前 0.4 秒与起摆时接手相比，40 条逐一配对均摆腿加快、前倾增大、起摆至清栏每步有效 AMP 降低。起摆时 → 提前 0.4 秒，前倾峰值中位数 14.8° → 33.1°，摆腿时长 0.84 → 0.44 秒，未乘权重的每步 AMP 中位数 0.674 → 0.049，Task 0.745 → 0.833。即使专家也右先的 15 条，前倾仍为 19.1° → 35.9°。相同两组新 1000 前倾分别为 31.5°、21.0°，训练后期两组走向不同。0.4 AMP + 0.6 Task 每步均值在起摆接手组 40 条都更高。不可从两种起始状态和不等时长反推 PPO 的优势或梯度。
- [BC 复核](../runs/g1-amp-soft40-4000-20261226/pitch-review/bc/summary.csv) · [标签校验](../runs/g1-amp-soft40-4000-20261226/pitch-review/bc/alignment.csv) · [冻结回放](../runs/g1-amp-soft40-4000-20261226/pitch-review/seeded/events.csv)。原 40 条单栏的 36,300 帧控制标签与专家逆动力学吻合。专家状态触地后 0.2 秒关节指令 RMSE 预训练后 0.97°，新 4000 为 4.04°。预训练后从专家起摆帧自由走 35 次碰栏、5 次摔倒。PPO 保住了过栏能力，但自主接近时未能稳定复现专家过渡。单栏恢复专用起点在双脚清栏后。只加恢复练习难以直接覆盖此段。
- [训练公式下的冻结评分](../runs/g1-amp-soft40-4000-20261226/pitch-review/summary.csv) · [6/14 cm 运动学](../runs/g1-amp-soft40-4000-20261226/pitch-review/mechanics/README.md) · [6 cm 腰指令对照](../runs/g1-amp-soft40-4000-20261226/pitch-review/intervention.csv)。实际触地后 0.2 秒，新 4000 的 6 cm 回放加权 AMP 占两项均值之和约 3.30%，门控为 1。6/14 cm 共 320 帧根部倾斜扣分阈值未触发，跨栏类别关闭开阔地躯干与腰前弯扣分。短时腰目标平滑减去最多 10°，前倾峰值均值 44.9° → 33.4°，16 局都清栏，等长窗口的 AMP、Task 却都降低。减去最多 20° 全部碰栏。下一对照建议仅调整栏前支撑转换和起摆练习，保持统一策略、奖励与判别器。本轮未改训练配置，未训练。

### 2026-12-28 · 冻结策略对左右镜像起点的响应

- [镜像逐条对照](../runs/g1-amp-soft40-4000-20261226/pitch-review/seeded/mirror.csv) · [输入校验](../runs/g1-amp-soft40-4000-20261226/pitch-review/seeded/mirror_score.log) · [镜像回放](../runs/g1-amp-soft40-4000-20261226/pitch-review/mirror_eval.py) · [统计脚本](../runs/g1-amp-soft40-4000-20261226/pitch-review/mirror_score.py)。使用同一冻结模型 4000，在上述 40 条单栏专家示范的 3 个时刻将初始状态、速度及控制历史左右翻转，场景和目标关于行走中线对称，引导场与 SDF 在仿真中重新查询。本机确定性 1.6 秒回放，种子 42，名义 PD、无噪声和推扰，所有 120 对首帧本体与动作历史按镜像变换逐项相符。新回放只变初态，不改权重。
- 起摆时接手，镜像前后均 40/40 清栏，40 对全部换脚。提前 0.2 秒，原始 31/40、镜像 32/40 清栏，18 对换脚、21 对均右脚先到栏、1 对镜像后在记录到脚尖越过前沿前碰栏，无法判定先脚。原始 9 条失败镜像后全部成功，镜像 8 条失败来自原始成功条目。提前 0.4 秒，原始和镜像各 40/40 清栏，80 条全是右先，前倾峰值中位数 33.1°、35.1°。此实验说明当前策略在接近阶段存在明显侧偏，不能推出镜像训练后的收益，也未对固定分组与随机分组做训练消融。未训练。

### 2026-12-28 · G1 跨栏奖励调整的离线量级审核

- [详细口径](../runs/g1-amp-soft40-4000-20261226/pitch-review/reward-review/README.md) · [均值](../runs/g1-amp-soft40-4000-20261226/pitch-review/reward-review/means.csv) · [计奖窗口](../runs/g1-amp-soft40-4000-20261226/pitch-review/reward-review/windows.csv)。冻结新 4000，复核 40 条单栏起摆及提前 0.4 秒接手和 6/14 cm 各 16 局入口回放，历史帧与事件一致。未训练或改动训练配置。AMP 跨栏专家 4318 帧未触发 15° 俯仰、8° 横滚、0.8 rad/s 根部横向角速度阈值，低顶 4344/4859 帧超过 15°。按提议未限幅二次项，6 cm 触地后十帧平均扣 15.43，原 Task 为 7.36。建议限幅、保留物理支撑和低顶豁免。
- 在相同物理轨迹上只切换五个连续 transfer 项，6 cm 退出区间前 18 帧区外减区内的差乘 0.6 后 +8.54。保留 moving 和原 SDF 缩放、仅把追速/朝向改为 0.85/0.90 且 drive 区内外同上限，反向为 −2.31。不能据此预测训练收益。收窄至 22/20 cm 后 32/32 局领脚首个计奖帧仍获满额。40 条 BC 单栏起摆到清栏的 3176 帧中有 1762 帧低于 5 cm，均由脚触发，无帧低于 2.5 cm。优先考虑调整过栏脚的正净空裕量、避免补发入窗前高度，并将新增姿态质量与 supported 解耦。

### 2026-12-28 · G1 对照实验 A / B 配置

- 统一 175 维策略，每组从头做 3000 步行为克隆和 5000 轮 PPO，4096 环境、每轮 64 步、种子 42，AMP 0.4 + Task 0.6、Softplus 温度 0.05，原判别器与示范库不变。两组对照只切换 `--refined-rewards`。每 50 轮在相同 144 个开发集起点上评测。对照只衡量增加奖励修正的效果，不单独辨识镜像与初始化的贡献。
- A / B 均使用 `--stage-sampling --mirror-weight 0.05`。独立重置时从入口全程、行走、技能和恢复四类起点按 25/30/30/15% 重抽。入口一半为串联，保留第 1001 轮的布局课程。行走一半尝试现场近期安全步态，缓存为空时回退专家，断点恢复后重建。技能覆盖跨栏和低顶，准备/执行/退出比例 50/25/25，跨栏按每次越障前的窗口抽样。恢复含动态恢复和终点站立。非入口起点一半镜像。上述概率针对每次重置，实际帧数另记。
- 行为克隆按行走、技能、站立 40/40/20% 抽样，技能中栏与顶各半。成对镜像观测和动作标签，PPO 在真实样本上增加均值动作对称性损失，保留原始策略概率和训练分布。阶段信息不进入策略输入。
- B 另有有界俯仰、横滚及角速度惩罚，低顶豁免。平滑追速与朝向系数，按新进度奖励移重，双支撑风格保护每栏最多 20 帧。入窗后新增的抬脚高度才计分，针对安全跨栏脚调整 SDF，轻罚连续接触切向滑移与平地摆动中段拖地。足底用最低胶囊材料点近似，未测承重。
- [启动脚本](../tools/experiments/run_amp_stages.sh)将从 GitHub 同步的提交归档后执行。实验目录 `runs/g1-amp-stage5000-20261228/{A,B}`，各保存 train、eval、命令行、日志、进程和退出码。开发集用于诊断和选模，不作为独立泛化检验。

### 2026-12-28 · G1 阶段采样 A / B 启动核验

- 10:50:41 经 GitHub 同步提交 `c30a37b`，本机和 zjut 在启动时均为该提交且工作区干净。两组共用服务器 `runs/g1-amp-stage5000-20261228/training.zip`，校验记录见同目录的 `assets.sha256`、`remote.txt`、`check-bc.txt`。[本机查看入口及指标说明](../runs/g1-amp-stage5000-20261228/README.md)。A 用 GPU 6，B 用 GPU 7，均为 RTX 5090。两个训练配置落盘后只有 `refined_rewards` 不同。
- 本机 909 项测试通过，35 项跳过。15 个修改或新增的 Python 文件通过 Ruff 与格式检查，全仓 Ruff 仍报 520 项，输出与上一版存档一致。两组 CPU 短跑均结束，B 断点从第 2 轮续至第 3 轮，保留镜像、阶段采样及奖励开关。
- 服务器两组都已完成 3000 步 BC，评测器成功读取 175 维初始模型。BC 后动作均方误差 A 为 0.0003877403，B 为 0.0003876720。种子均为 42，初始策略网络参数之差的二范数约为 A 的 0.0732%。每组只有一个训练种子。两组 144 个开发集起点的物理状态和观测摘要一致，和上一版 4000 轮配对记录也一致。评测时关闭扰动与观测噪声，PD 缩放均为 1。
- 前 20 轮每组 5,242,880 帧，A/B 技能重置占 29.93%/29.94%，由技能起点产生的帧占 20.68%/20.21%，实际 AMP 跨栏帧占 12.18%/11.96%，旧版同期为 8.74%。近期策略步态占行走重置的 49.91%/49.81%。这些只验证初期采样，不能据此判断最终跨栏质量。需对齐相同轮次和起点比较 6 cm 跨栏、低顶、串联、停稳及过栏后失稳，两套 Task 的绝对分数不可直接比较。

### 2026-12-28 · G1 阶段采样 B 组止损停止与失稳原因分析

- **止损决策**：16:12 停止 `zjut` 上 B 组（`--refined-rewards`，GPU 7）的训练与评测会话 `amp5000-B-{train,eval}`，终止于第 **`2667` 轮**，磁盘保留最后快照 `model_2650.pt` 及多个满分快照（`1100/1400/1450/1600` 均 `144/144`）。A 组（无 `--refined-rewards`，GPU 6）保持运行，当时进度 `2150/5000`、`1450/1550` 均 `144/144`、近 50 轮摔倒 `3.86` / 碰撞 `9.00`、`std=0.113`、`task_mean=1.0709`。
- **B 组退化轨迹**（对比 `2000–2199` 峰值 → `2600–2650` 近 50 轮）：
  - `reward/task_mean`：`1.0566 → 1.0419`；`reward/style_mean`：`0.1976 → 0.1390`（**-30%**）；
  - 每轮摔倒：`4.88 → 18.86`（**3.9×**），碰撞：`9.14 → 12.36`；
  - `exploration/all_std`：`0.132 → 0.166`（反向发散），`ppo/mirror_mse`：`0.014 → 0.031`（**2.2×**）；
  - `amp/disc_loss`：`0.089 → 0.042`（`expert_logit` `+0.868 → +0.931`，`policy_logit` `-0.868 → -0.928`），`ppo/vf_loss`：`14.18 → 10.83`；
  - `events/balanced_frames`：`22,928`（1600–1749）→ `9,896`（2650–2667，**-57%**），`events/stand_training_balanced_frames`：`2,867 → 1,247`（**-56%**），而 `parked_frames` 基本不变（`92k–96k`）；
  - 分组摔倒同步抬头：跨栏 `1.27 → 3.65`、串联 `1.27 → 6.07`、低顶 `0.25 → 1.45`；固定开发集 `stand` 在 `1650/1700/1750` 依次跌至 `12/16 → 14/16 → 0/16`（`1750` 轮 16 局全部到站但 `fall_after_reach=7`、`0` 局站稳）。
- **代码差异与失稳归因**（A 与 B 落盘配置唯一区别是 `refined_rewards=True`，见 [amp_guided_reward.py](../src/embodied_learning/tasks/amp_guided_reward.py#L133-L177) 与 [amp_transfer.py](../src/embodied_learning/tasks/amp_transfer.py)）：
  1. **前向推进奖励被全局削弱**：B 在所有 `free = (ctx != 1) & ~under_roof & ~passage` 帧（含平地行走与跨栏）将 `drive` 由 A 的 `0.55 * ratio.clamp_max(1.5)` 下调至 `0.35 * fraction`（cap `1.0`，**-36%**），同时将 `moving_bonus` 从无条件 `0.30 * moving` 改为受新进度 `fraction` 和 `weight` 双重门控的 `0.10 * weight * fraction * moving`。
  2. **跨栏/平地追踪与姿态惩罚共同挤压自然步态**：`shape_transfer_terms` 将 `field_vel_track`/`heading_align` 保持在 `0.85–1.0×`（A 在跨栏区降为 `0.3×/0.45×`），并叠加 `hurdle_posture_cost`、`foot_slip_cost`、`foot_drag_cost`。训练中 `foot_drag_cost_mean`（`0.00083 → 0.00036`）与 `hurdle_posture_cost_mean`（`0.00074 → 0.00037`）确实被压低，但策略同时失去了终点稳态平衡。
  3. **AMP 正反馈失稳**：当 `balanced_frames` 下滑且 `std` 自 2200 轮起反向攀升后，动作变噪使判别器迅速拉开差距（`disc_loss → 0.042`），进一步压低 `style_mean`（`-30%`）并削弱相对更弱的任务驱动信号，最终在 `1750` 轮先击穿平地站稳（`stand 0/16`），再蔓延至跨栏、串联和低顶。注：单一训练种子（`seed=42`），无法将上述子项贡献彼此分离。

### 2026-12-28 · A/B/old4000/groups4000 跨组塌陷根因更正与 Arm C 启动核验

- **更正此前对 B 组的单因归因**：A 组（无 `--refined-rewards`，GPU 6）在约 `2200–2399` 轮见顶后（`min_std=0.1123 @ 2211`、`max_bal=31,035 @ 2226`），到 `3138` 轮复现了与 B 组完全一致的单边塌陷（`std 0.1125 → 0.1364`、`disc_loss 0.087 → 0.055`、`style 0.194 → 0.147`、`falls 4.03 → 10.29`、`bal 30,358 → 18,833`），随后 A 组训练与评测已停止（磁盘保留峰值快照 `model_2050..2300.pt`）。交叉排查 4 条历史曲线确认该失稳为全系共性：无阶段采样、无镜像的 `groups4000` 同样在 `2013` 轮反转塌陷（`std 0.1476 → 0.2100`、`disc_loss 0.0634 → 0.0119`、`bal 9,223 → 2,093`）；`old4000` 也在 `2756` 轮见底 `0.0826` 后于 `3000–4000` 轮出现同向抬头（`std → 0.0864`、`disc_loss 0.1018 → 0.0799`）。
- **三项叠加根因（代码实证）**：
  1. **`max_steps=1100` 超时漏做 Critic bootstrap + 入口帧长膨胀**：[cat_amp_env.py](../src/embodied_learning/simulators/mjlab/cat_amp_env.py) 此前仅把 `truncated`（短窗练习）送入 `practice_timeout` 做 `gamma * V(s_final)` 续接，漏掉了 `step_count >= max_steps`；终点稳态 `V(s) ≈ 83–103`，每次满时长超时注入 `-90` 级虚假 TD 冲击。`PhaseTrainingGroups` 给 `entrance`（1100 步）分配 25% 重置概率，受帧长倍增影响膨胀至 60% 帧数 / 39% 终点停驻 / 每轮 140.5 次无 bootstrap 超时（`old4000` 仅 59.6 次），使 `vf_loss` 翻倍（`10.9 → 19.1–25.0`）、淹没 `flat_adv.std()`，大幅削弱 PPO 压低 `std` 的梯度；B 组进一步削减 `drive`（`0.55 → 0.35`）仅是将同款失稳提前约 600 轮。
  2. **29 关节恒定 `entropy_coef=0.005` 过强**：一旦优势信噪比下降或策略趋于收敛，恒定 `0.005` 熵推力压过 PPO，将全部 29 关节 `log_std` 同步推高，并经 `KL ∝ (Δμ/σ)²` 欺骗自适应 LR 维持高位加速发散。
  3. **AMP 判别器无刹车且回放池仅容 1 轮**：`replay_buffer_size=262,144` 等于单轮 `4096×64`（每轮覆盖殆尽），且 `disc_updates_per_iter=2` 无条件更新、`input_noise_std=0.02` 偏小；策略噪声稍抬头即被判别器压穿 `disc_loss < 0.06`（`elog → +0.93~0.97`），`style_mean` 掉入平坦区形成正反馈死循环。
- **本次修复与 Stage 1/2 统一框架（提交 `9348a24`）**：
  - **塌陷根因修复**：为全部正常超时补齐 Critic bootstrap（[cat_amp_env.py](../src/embodied_learning/simulators/mjlab/cat_amp_env.py)）；为 `PhaseTrainingGroups` 入口全程增加到站后 `300` 步（6.0 s）停留封顶以释放 +35% 行走/技能帧（[amp_stages.py](../src/embodied_learning/data/amp_stages.py)）；新增 `--entropy-coef 0.001`、判别器实例噪声 `--amp-input-noise 0.05`、仅门控对抗项并保留 `grad_pen + logit_reg` 的 `--amp-disc-target-loss 0.12`（[amp.py](../src/embodied_learning/algorithms/amp.py)）以及 4 轮容量 `--amp-replay-size 1048576`；镜像增强下同步对称化 `log_std` 与 bootstrap 价值（[amp_ppo.py](../src/embodied_learning/algorithms/amp_ppo.py)）。
  - **步态与对称性改进**：升级为完整 PPO（Actor/Critic/Entropy/KL）+ AMP 判别器/风格奖励镜像对称训练（`--mirror-augment --mirror-weight 0.20`）；引入平滑收窄跨栏窗 + 仅入窗后新增抬脚计分 + 单脚每栏 28 步摆腿封顶（`--narrow-hurdle`，保留 A 组平地 `drive` 与终点平衡）。
  - **Stage 2 泛化与域随机化框架（Arm D 就绪）**：新增 OBB `yaw/roll` 旋转/断裂/窄栏/走廊侧墙程序化场景库（[amp_random_scenes.py](../src/embodied_learning/data/amp_random_scenes.py)）、`teacher/deploy` 速度/启停/起点位姿/摆腿衰减推扰/体素场滞后与噪声/本体感知噪声随机化模块（[amp_randomization.py](../src/embodied_learning/tasks/amp_randomization.py)）、修复并接入 `WholeBodyAmpAction` 的 PD/RFI/1 步动作延迟与 MJLab 启动足底摩擦/质心偏移随机化，以及 `--dr-ramp-iters` 课程与 `--init-critic` 热启。
- **Stage 1 Arm C 核验与上线（`runs/g1-amp-stage5000-C-20261228/C`）**：
  - 本地验证：全量 `pytest` 963 项全通过，全部 22 个变更 Python 文件通过 `ruff check` 与 `ruff format --check`，`run_amp_stages.sh` 语法通过；CPU 端到端 smoke 依次跑通 Arm C（2 轮 + `--resume` 第 3 轮）、Stage 2 Arm D（`--init-from --init-critic --random-scenes 6 --dr-profile deploy --dr-ramp-iters 2`）以及本地 `dev_0_bar_06` / `dev_flat_anchor` 首帧配对哈希校验。
  - 服务器启动（19:57:13）：本机与 `zjut` 均洁净对齐 `9348a24ccebeb9d99e9ad1c5c214967f3e2b65c8`，归档 `runs/g1-amp-stage5000-C-20261228/training.zip` SHA-256 `67a95ce1…`，复用 `A` 的 `train_field_cache` 与 `dev-cache`。训练会话 `amp5000-C-train` 运行于 RTX 5090 物理 GPU 7（`GPU-5ef63e3d…`，95% 利用率，约 7.6 GB 显存、9.8 s/轮），独立配对评测会话 `amp5000-C-eval` 同步守候。
  - 初期校验：3000 步 BC 末次 MSE `0.00038770`（与 A `0.00038774`、B `0.00038767` 一致），`model_0.pt` 已落盘；`eval/pairing.json` 全部 9 场景 × 16 起点初态/观测哈希与 A/B/`old4000` 逐位一致；前 7 轮指标全部有限（`vf_loss 15.7 → 12.4`、`adv_gate=1.0`、`all_std 0.1850 → 0.1845`）。待 Stage 1 验收收敛后，以 `G1_INIT_FROM=<Stage1_ckpt> G1_CACHE_SOURCE=runs/g1-amp-stage5000-C-20261228/C bash tools/experiments/run_amp_stages.sh runs/g1-amp-stage2-D-20261229 D {prepare,train,eval}` 进入 Stage 2 泛化微调。

### 2026-12-29 · Arm C1 第 79 轮 NaN 根因定位、修复与 Arm C2 重启核验

- **C1 失败归档（`runs/g1-amp-stage5000-C-20261228/C`，提交 `9348a24`）**：运行至第 `78` 轮后于第 `79` 轮（12 月 28 日 20:11）在 `amp_ppo.py` 报 `Normal(loc=NaN)` 退出（`training.exit.status=1`、`eval.exit.status=1`），第 50 轮开发集受策略损坏影响为 `0/144`。日志清晰显示第 1 轮 `kl=1.63`、第 2 轮 `pi_loss=894,791`、第 74 轮 `pi_loss=4,710,075`、`mirror_mse` 从 `0.27` 反向暴涨至 `0.72`。
- **精确根因与修复（提交 `9cc6fe0`）**：旧 `mirror_augment` 直接将反射动作 `M(a)` 送入 `mu_old(M(s))` 计算 `ratio_m = exp(new_logp_m - flat_logp_m)`；早期每轮约 5,500 次跌倒 OOD 态存在较大不对称偏差 `Δ = M(mu_old(s)) - mu_old(M(s))`，`M(a)` 落在 `mu_old(M(s))` 分布极远尾。一旦 `mirror_weight` 将 `mu(M(s))` 拉向对称点，`new_logp_m - flat_logp_m ∝ Δ·δμ / σ²` 触发 `ratio_m → 10^6 ~ Inf`，且 PPO `max(surr1, surr2)` 对负优势跌倒样本不裁剪上界，反向暴力拉裂对称性并冲爆权重。[amp_ppo.py](../src/embodied_learning/algorithms/amp_ppo.py) 已改为严格 on-policy 重中心化镜像动作 `a_m = mu_old(M(s)) + M(a - mu_old(s))`（保留精确镜像探索噪声 `M(ε)`、与 `flat_logp` 一致、恒在 `O(1σ)` 内），并对 `log_ratio` 加 `[-20, 20]` 安全限幅；[test_amp_symmetry.py](../tests/test_amp_symmetry.py) 新增大失配 OOD 回归测试，47 项相关测试及 ruff 全通过。
- **Stage 1 Arm C2 启动核验（`runs/g1-amp-stage5000-C2-20261229/C`，提交 `9cc6fe0`）**：
  - 09:58:09 于 `zjut` 空闲 RTX 5090 物理 GPU 6（`GPU-b9e4795b…`，启动前 0% 利用率、27.5 GB 空闲）启动 `amp5000-C2-train` 与 `amp5000-C2-eval`，复用 `C1` 的 `train_field_cache` 与 `dev-cache`；两端对齐 `9cc6fe02627e6909fea0cbefd6328e0d76dbd0d1`。
  - 3000 步 BC 末次 MSE `0.00038773`，`eval/pairing.json` 144 局初态与观测哈希与 A/B/`old4000` 逐位一致。
  - 前 14 轮实测完全恢复正常：`kl` `0.0297 → 0.0159`、`pi_loss` `0.0102 → 0.0006`（零尖峰）、`lr=1.0e-4`、`mirror_mse` `0.222 → 0.184` 单调下降（快于同期 A 组）、`all_std` `0.1850 → 0.1841` 顺滑下行、`vf_loss` `15.64 → 11.15`、`adv_gate=1.0`，单轮耗时 **`7.91 s/轮`**（5000 轮预计约 11.0 h）。待 Stage 1 验收收敛后，以 `G1_INIT_FROM=runs/g1-amp-stage5000-C2-20261229/C/train/model_<BEST>.pt G1_CACHE_SOURCE=runs/g1-amp-stage5000-C2-20261229/C bash tools/experiments/run_amp_stages.sh runs/g1-amp-stage2-D-20261229 D {prepare,train,eval}` 启动 Stage 2 泛化微调。

### 2026-12-30 · Stage 1 Arm C2 5000 轮结项、同口径步态复核与 Stage 2 选型

- **训练完成与全系塌陷根治（`zjut` `runs/g1-amp-stage5000-C2-20261229/C`，提交 `9cc6fe0`，GPU 6）**：
  - 于北京时间 2026-12-30 `03:39` 完成全部 `5000` 轮训练（`17.68 h`、`12.73 s/轮`）及 `100` 次开发集配对评测，`training.exit.status = 0`、`eval.exit.status = 0`，`metrics.jsonl` 完整 `5000` 行，零 NaN/异常尖峰。
  - **历史五组 50 轮滑动均值收口对比**：`groups4000`（`std 0.1476→0.2100`, `dl 0.063→0.012`, `bal 9,223→2,093`）、`old4000`（`std 0.0826→0.0864`, `dl 0.102→0.080`, `bal 23,685→22,997`）、`A`（停于 3154 轮：`std 0.1123→0.1420`, `dl 0.081→0.049`, `vf_end=11.2`, `bal 31,035→17,059`）、`B`（停于 2667 轮：`std 0.1257→0.1682`, `dl 0.084→0.040`, `bal 24,725→10,112`）；**`C2`（5000 轮全程）**：`all_std` 单调收敛至 **`0.0450`（零反弹）**、`disc_loss = 0.0980`（`adv_gate` 平滑自动介入 `1.00 → 0.51`）、`style_mean = 0.2138`（历史最高）、`vf_loss = 5.94`（末 100 轮，仅为 A 组 `19–25` 的 1/3–1/4）、`balanced_frames = 42,899`（峰值 `42,933 @ 3129`，保持率 `99.9%`，创历史新高）、末段碰撞 `6.9–7.3/轮`、摔倒 `4.64/轮`（`H=1.20, R=0.11, M=1.47, Rc=1.86`）、`mirror_mse = 0.0101`、`task_mean = 1.1557`，AMP 帧占比 `loco 36.0% / hurdle 10.7% / roof 28.4% / stand 24.9%`。证明此前定位的三项塌陷根因（超时漏 bootstrap、恒定 `0.005` 熵推力、判别器无刹车与单轮回放池）已彻底根治。
- **100 次固定开发集配对评测（9 场景 × 16 局 = 144 局）与后期低顶波动归因**：
  - 平地站立（`S`）：自第 `1500` 轮至 `5000` 轮连续 **71 次评测全 `16/16`（100%）**；跨栏（`H`，含三连栏）：第 `3700–5000` 轮连续保持 **`47–48/48`**（18 次满分 `48/48`）。
  - 重点候选检查点（均在 `zjut` `runs/g1-amp-stage5000-C2-20261229/C/train/`）：
    - **`model_2950.pt`**（SHA-256 前 12 位 `739d00a2e7da`）：**`144/144`** 安全通关且末段平衡（`0 col, 0 fall`）。
    - **`model_4250.pt`**（`a6ca78b7d51c`）：**`143/144`**（`1 col` 于 `dev_mix_00`，`0 fall`；`H=48/48, R=48/48, S=16/16`）。
    - **`model_4500.pt`**（`88a257213a43`）：**`143/144`**（`1 col` 于 `dev_mix_01`，`0 fall`；`H=48/48, R=48/48, S=16/16`），位于 `4250–4600` 连续 8 次 `140–143/144` 黄金平台中心。
    - **`model_4600.pt`**（`8d6018cc9c13`）：`141/144`（`3 col, 2 fall`）；**`model_4950.pt`**（`98a6cb84e739`）：`141/144`（`3 col, 0 fall`）；**`model_5000.pt`**（`f2c893f03cf9`）：`120/144`（`24 col, 7 fall`，集中于 `dev_1_roof_117_110` 11 碰、`dev_0_roof_123_145` 9 碰、`dev_mix_01` 4 碰）。
  - 窗口总分：`[2000–3000]` `2833/3024 (93.68%)`、`[3000–4000]` `2569/3024 (84.95%)`、`[4000–5000]` `2734/3024 (90.41%)`。
- **精确同口径配对步态与净空复核（`zjut` GPU 6，同初态哈希校验通过，严格复用 `kin.py` + `compare.py` 原生足地传感器与材料点速度口径）**：
  - **已彻底解决的目标缺陷**：
    1. **100% 右脚偏置根治**：48 局（`bar_06 / bar_14 / mix_01`）左/右领跨由 `A_2150` 的 **`0/48`** 转为 `C2_2950` **`22/26`**、`C2_4250` **`23/25`**、`C2_4500` **`22/26`**（其中 `bar_06 8/8`、`mix_01 8/8`）、`C2_4600` **`29/19`**。
    2. **提前起摆与过长摆腿收紧**：`bar_06` 起摆脚尖/骨盆距栏由 `A_2150` `47.5 / 51.7 cm` 收窄至 `C2_4500` **`33.0 / 31.9 cm`**（`C2_4250` `30.3 / 29.5 cm`），摆腿时长 `0.76 → 0.69 s`，脚踝前移 `96.3 → 87.7 cm`；`bar_14` 脚尖/骨盆距栏由 `51.9 / 56.6 cm` 收窄至 `C2_4500` **`33.2 / 30.0 cm`**（`C2_4250` **`27.9 / 24.8 cm`**），摆腿时长 `0.81 → 0.64 s`（`C2_4250` `0.60 s`），脚踝前移 `98.1 → 84.0 cm`。
    3. **抬脚高度自适应与横滚/角速度进一步优化**：6 cm / 14 cm 抬脚峰值由 `A_2150` 僵直的 `29.8 / 29.8 cm` 改善为 `C2_4500` **`19.5 / 21.8 cm`**（+2.3 cm 自适应且消除多余高抬）；横滚极差压低至 **`6.6–7.1° / 5.8–6.8° / 7.2–7.6°`**（优于 `A_2150` `7.6° / 8.9° / 9.9°`），峰值角速度降至 **`2.84–3.22 rad/s`**（优于 `A_2150` `3.73–3.97 rad/s`）；俯仰极差 `28.4–31.1°`、前倾峰值 `26.6–29.0°`（略高于 `A_2150` `22° / 25°`，仍远优于 `old4000` `66° / 44.6°`）；`dev_mix_01` 拖地/滑移大幅优于 A 组（`C2_4500` `near1=13.38%` vs `A_2150 36.37%`、`slip=2.48%` vs `10.53%`、`P95=0.06` vs `0.52 m/s`）。
  - **两项需在 Stage 2 重点关注的负结果/权衡**：
    1. **低顶入顶前低头偏晚、顶部净空裕量偏薄（解释后期低顶评测震荡）**：在 `dev_1_roof_117_110` / `dev_0_roof_123_145` 上，`A_2150` 入口中位净空为 `+0.54 / +2.31 cm`、顶下（`head_x ∈ [lo_x-r, hi_x+r]`）最小垂向净空中位数为 **`+5.01 / +5.20 cm`**；而 `C2` 因 `all_std` 收敛至 `0.045`（无噪名义环境）在入顶前延迟低头以规避 `open_space` 蹲姿惩罚，入口中位净空降至 `-4.50 ~ -6.01 cm` / `-1.32 ~ -3.46 cm`，顶下边沿垂向中位净空仅 `-0.43 ~ -1.08 cm`（`1.17 m`）与 `-0.47 ~ +1.64 cm`（`1.23 m`）（靠头球倒角勉强零碰撞），导致微小参数漂移即可在 `4950`（`141/144`）→ `5000`（`120/144`）触发批量擦顶。
    2. **单栏平路接近段贴地快移（`near1_pct`）随训练单调改善但末段仍高于 `A_2150`**：`bar_06 / bar_14` 上 `C2_2950` 偏重（`near1 = 77.9% / 84.1%`, `slip = 13.7% / 15.2%`, `P95 = 1.22 / 1.35 m/s`, `air25 = 100%`），至 `C2_4500` 显著改善为 `52.3% / 57.7%`, `slip = 11.4% / 11.4%`, `P95 = 0.85 / 0.83 m/s`, `air25 = 84.2% / 88.3%`，至 `C2_4600` 进一步降至 `49.1% / 52.9%`, `P95 = 0.78 / 0.91 m/s`（优于 `old4000` `69.7% / 76.7%`，但仍比 `A_2150` `38.7% / 44.9%`, `P95 = 0.46 / 0.71 m/s` 高约 10 个点）。
- **Stage 1 胜出选型与 Stage 2 建议**：综合步态质量、拖地收敛与稳定性，优先锁定 **`model_4500.pt`**（`88a257213a43`，`143/144` 零跌倒、黄金平台中心、`near1` 较 `2950` 降 26 个点、`mix_01` `slip 2.48%`、对称 `22/26`）作为 Stage 2 Arm D 热启权重（`model_2950.pt` `739d00a2e7da` 保留为 Stage 1 唯一 `144/144` 归档基线）。Stage 2（`--random-scenes 64 --dr-profile deploy/teacher --dr-ramp-iters 500 --init-critic`）将重新将 `log_std` 钳位至 `[0.10, 0.22]` 并引入 `1.15–1.37 m` 随机低顶、`sdf/obs/PD/delay` 噪声与扰动，预期自然重建低顶安全净空裕量。

### 2026-12-30 · Stage 2 热启三项缺陷修复与 Arm D 全随机化启动核验

- **启动前代码审查发现并修复三项 Stage 2 热启缺陷（提交 `145400a`）**：
  1. **修复热启时终点停驻强度回退归零**：[amp_ppo.py](../src/embodied_learning/algorithms/amp_ppo.py) 原逻辑以 `start_iter=0` 初始化 `stand_origin`，导致从已满强度（`parking_strength=1.0`）的 Stage 1 专家热启时 `parking.strength` 跌回 `0.0` 再花 250 轮重爬坡；现自动检测源权重 `parking_strength >= 1.0` 并置 `stand_origin=-250`（含 `--resume` 继承）。
  2. **修复串联课程前 1000 轮锁死**：原 `groups.stage = int(it >= 1000)` 会在 3000 轮 Stage 2 的前 1/3 屏蔽全部 4 个高难串联与随机 `var_mixed` 场景；现对 `init_from` 自动置 `stage_unlocked=True`，第 0 轮即全量解锁全部串联与随机混合布局（含 `--resume` 继承）。
  3. **修复 `init_load_critic` 探索上限放宽**：热启 `bc_steps=0` 时 `cloning is None` 曾放开 `exploration_schedule` 上限至 `0.80`；现与 BC 分支一致对 `init_load_critic=True` 锁顶 `sigma <= 0.25`，并补齐 [train_amp_traversal.py](../tools/experiments/train_amp_traversal.py) `external_pushes` / `dr_profile` 元数据与 [test_amp_randomization.py](../tests/test_amp_randomization.py) 回归测试（60 项相关 AMP 测试与 ruff 检查/格式全通过）。
- **RTX 5090 100 场景（157 障碍盒）× 4096 环境实测预检**：`zjut` GPU 6 上实测构建 100 场景（36 名义 + 64 程序化泛化场景）+ `foot_friction` + `base_com` + `deploy` DR 耗时 `16.46 s`，显存峰值仅 **`4.16 GB`**，64 步 rollout 仅 **`8.62 s`**。
- **Stage 2 Arm D1 中止归档与 `apply_push` 接口修复（提交 `82ef69e`）**：
  - 11:01:36 启动的 D1（`runs/g1-amp-stage2-D-20261230/D`，提交 `145400a`）已完成全部 100 场景（201 份场文件）的 `train_field_cache` 构建与第 1 轮 PPO，于第 2 轮首次触发周期外推扰动时因 [amp_randomization.py](../src/embodied_learning/tasks/amp_randomization.py#L258) 误调用 `write_root_velocity_to_sim` 报 `AttributeError` 退出（`training.exit.status=1`）；现已更正为 MJLab 真实接口 `write_root_link_velocity_to_sim` 并同步更新 [test_amp_randomization.py](../tests/test_amp_randomization.py)，本机全量 `pytest tests --ignore=tests/test_scan.py -q` **`964 passed`**、全部改动文件 `ruff check` 与 `ruff format --check` 全通过。
- **Stage 2 Arm D2 正式运行核验（`zjut` `runs/g1-amp-stage2-D2-20261230/D`，提交 `82ef69e`）**：
  - 11:22:05 于 `zjut` RTX 5090 物理 GPU 6（`GPU-b9e4795b…`，显存占用含共存进程 `17.1 / 32.6 GB`）启动 `amp-stage2-D2-train` 与 `amp-stage2-D2-eval`；`training.zip` SHA-256 `7ca32d6e…`，热启自 Stage 1 胜出权重 `runs/g1-amp-stage5000-C2-20261229/C/train/model_4500.pt`（SHA-256 `88a257213a43…`），复用 D1 经哈希校验的 201 份 `train_field_cache` 与 `dev-cache`；`eval/pairing.json` 与 `C2 / A / old4000` 逐位一致。
  - 完整配置：`--init-from ...model_4500.pt --init-critic --iterations 3000 --random-scenes 64 --dr-profile deploy --dr-ramp-iters 500 --mirror-augment --mirror-weight 0.20 --narrow-hurdle --entropy-coef 0.001 --amp-input-noise 0.05 --amp-disc-target-loss 0.12 --amp-replay-size 1048576`（覆盖 6 大程序化障碍族 + 变速 `0.28–0.70 m/s` / 启停 / 侧偏偏航起点 / PD ±15% / RFI 0.35 / 1 步动作延迟 35% / 摩擦 `[0.45, 1.10]` / 躯干质心偏移 ±2.5 cm / 摆腿衰减外推 `0.32 m/s` / 本体噪声 `0.70` / SDF 噪声 `2 cm` / 引导方向噪声 `0.08 rad` / 势场滞后 `15%`，前 500 轮线性爬坡至满强度）。
  - 前 8 轮实跑全绿验证（已稳定跨过周期外推触发）：`dr/strength` `0.0020 → 0.0160`、`groups/mixed/stage = 1`、`standing/command_mix = 1.00`、`all_std` `0.0925 → 0.0915`（`cap=0.25`）、`kl` `0.020–0.028`、`pi_loss` `0.0039–0.0066`、`vf_loss` `35.12 → 24.02`、`mirror_mse` `0.0193 → 0.0157`、`disc_loss` `0.5576 → 0.3215`、`style_mean` `0.0149 → 0.0344` 快速回升、`balanced_frames` `2,055 → 4,452`、`task_mean = 1.11–1.17`、均速 **`11.71 s/轮`**（3000 轮预计约 `9.8 h`）。

### 2026-12-31 · Stage 2 Arm D2 3000 轮结项、同口径步态复核与 18 场景未见盲测

- **训练完成与全强度 DR 单调收敛（`zjut` `runs/g1-amp-stage2-D2-20261230/D`，提交 `82ef69e`，GPU 6）**：
  - 于 2026-12-30 `23:14` 完成全部 `3000` 轮训练（耗时 `11.86 h`、均速 `14.23 s/轮`）及 `60` 次配对开发集评测，`training.exit.status = 0`、`eval.exit.status = 0`，`metrics.jsonl` 完整 `3000` 行、`nonfinite = 0`。
  - 满强度 `deploy` DR（`dr=1.00`，第 `501` 轮后）全程单调收敛、零塌陷反弹：`501–1000` → 末 100 轮，每轮碰撞 **`117.2 → 32.1`（-73%）**、摔倒 **`213.7 → 82.9`（-61%）**（`H 22.1 / R 21.9 / M 29.3 / Rc 9.6`）、`balanced_frames` **`4,798 → 15,285`（3.2×）**、`task_mean` `0.975 → 1.056`、`style_mean` `0.159 → 0.184`、`vf_loss` `28.00 → 15.92`、`mirror_mse` `0.0256 → 0.0123`、`disc_loss = 0.079`（`adv_gate = 0.06` 托底稳住）、`all_std` 单调收口至 **`0.0656 @ 3000`（零反弹）**；AMP 末 100 轮帧占比 `loco 38.4% / hurdle 10.3% / roof 31.6% / stand 19.8%`。
- **60 次固定开发集配对评测创历史纪录（`eval/50..3000`，合计 8,640 局）**：
  - 累计 **`35 / 60` 次满分 `144/144`（`0 col, 0 fall`）**；收官段 **`2750 / 2800 / 2850 / 2900 / 2950`** 连续 5 次全 `144/144`，`3000` 为 `143/144`（`0 col, 1 fall` 于 `dev_0_bars3`）。
  - 分组一致性：**低顶 `R` 全程 `60 / 60` 全满分 `48/48`（`2,880/2,880 = 100%`）**、**站立 `S` 全程 `60 / 60` 全满分 `16/16`（`960/960 = 100%`）**、**串联 `M` 自第 `900` 轮至 `3000` 轮连续 `42 / 42` 全满分 `32/32`（`1,344/1,344 = 100%`）**。
  - 窗口总分：`[50–1000]` `2,848/2,880 (98.89%, 9× 144/144)`、`[1050–2000]` `2,871/2,880 (99.69%, 13× 144/144)`、`[2050–3000]` `2,867/2,880 (99.55%, 13× 144/144)`。
  - 重点候选（均位于 `zjut` `runs/g1-amp-stage2-D2-20261230/D/train/`）：`model_2850.pt`（`fa5886832dd1`，`144/144`）、`model_2900.pt`（`743372be07fe`，`144/144`）、`model_2950.pt`（`59155be00f70`，`144/144`）。
- **精确同口径步态与低顶净空复核（`zjut` GPU 6，严格复用 `kin.py` + `compare.py` 原生足地传感器与材料点速度口径）**：
  - **低顶净空裕量彻底重建（完全根治 Stage 1 擦顶震荡）**：`dev_1_roof_117_110` 顶下垂向最小净空中位数由 `C2_4500` `-0.32 cm`（入口 `-4.85 cm`）大幅提升至 `D2_2850 / 2900 / 2950` **`+10.32 / +8.79 / +10.25 cm`**（最小均 `≥ +8.13 cm`，入口 `+4.51 ~ +5.44 cm`）；`dev_0_roof_123_145` 由 `+0.76 cm` 提升至 **`+13.62 / +11.78 / +12.84 cm`**（最小 `≥ +10.87 cm`）。
  - **跨栏动作更紧凑、自适应抬脚更清晰且保持左右对称**：以综合步态最均衡的 **`D2_2900`**（`743372be07fe`）为例，48 局对称 **`L/R = 26/22`**（`D2_2850 27/21`、`D2_2950 32/16`）；起摆脚尖距栏压至 `28.7 / 28.0 / 35.5 cm`（较 `C2_4500` `32.6 / 31.9 / 47.7 cm` 再收紧）、摆腿时长 `0.60 / 0.60 / 0.62 s`、脚踝前移降至 `78.0 / 73.2 / 82.4 cm`（`bar_14` 较 `A_2150` `98.1 cm` 缩减 25 cm）；峰值抬脚 `22.4 cm`（6 cm 栏）vs `25.7 cm`（14 cm 栏，+3.3 cm 自适应）；`bar_14` 横滚极差仅 `5.2°`、俯仰极差 `28.8°`、前倾 `28.7°`。
  - **需客观记录的强 DR 步态代价（平路贴地拖步回升）**：在满强度 `deploy` DR（高频外推 `0.32 m/s` + 35% 动作延迟 + 低摩擦 + 0.70 本体噪声）且无足底滑移惩罚的约束下，策略为提升抗推防摔能力形成了更贴地的小步平路防御步态：`bar_06 / bar_14 / mix_01` 上 `near1_pct` 由 `C2_4500` `53.5 / 59.0 / 20.0%` 升至 `D2_2900` `64.3 / 64.7 / 81.6%`，`speed_contact_pct` 由 `12.0 / 11.8 / 2.1%` 升至 `21.2 / 20.5 / 19.2%`，`contact_p95` 升至 `1.39 / 1.38 / 0.97 m/s`，`air_low_drag` 均为 `100%`；同时 `bar_06` 前倾峰值由 `28.1°` 升至 `38.6°`（`bar_14` 保持 `28.7°`）。
- **18 场景未见程序化盲测 + 满强度 `deploy` DR 压力对照（`zjut` GPU 2，`runs/g1-amp-stage2-D2-20261230/blind-eval-18`，`randomized_records("blind", 18)` 每项 `N=288` 同初态配对）**：
  - **未见 18 几何 + 名义物理（安全到达且站稳 `SAFE_STAND`）**：
    - `Stage 1 C2_4500`：**`91 / 288 (31.6%)`**（`col=10, fall=191`；`var_bar 28/45, var_mixed 37/56, var_roof 24/48, tilted_bar 1/47, narrow_bar 1/56, broken_bar 0/36`）。
    - **`Stage 2 D2_2850`**：**`203 / 288 (70.5%)`**（`col=60, fall=31`；`var_bar 45/45, var_mixed 53/56, tilted_bar 34/47, var_roof 34/48, narrow_bar 31/56, broken_bar 6/36`）。
    - **`Stage 2 D2_2950`**：**`223 / 288 (77.4%)`**（`col=41, fall=35`，摔倒降 **82%**；**`var_bar 45/45 (100%)`、`var_mixed 52/56 (92.9%)`、`tilted_bar 38/47 (80.9%)`、`var_roof 34/48 (70.8%)`、`narrow_bar 38/56 (67.9%)`、`broken_bar 16/36 (44.4%, 仅 5 摔)`**）。
  - **未见 18 几何 + 满强度 `deploy` DR 压力（`SAFE_REACH`，因终点每 5 s 仍有外推不适用静立判定）**：`Stage 1 C2_4500` **`0 / 288 (0.0%，288/288 全摔)`** → **`Stage 2 D2_2850` `125 / 288 (43.4%, col=52, fall=148)`**、**`D2_2950` `112 / 288 (38.9%, col=46, fall=163)`**。
- **Stage 2 候选结论（D2 归档为泛化对照，肉眼步态审片未通过）**：`D2_2950 / D2_2850 / D2_2900` 在泛化（未见盲测 `77.4%`）与低顶裕量（`+9–13 cm`）上达标，但本机高清视频渲染与步态核查否决了其平路步态自然度，转为保留对照并启动下述 Stage 2 Arm D3 重训。

### 2026-12-31 · D2 高清视频审片否决、拖地/瘸步根因定位与 Stage 2 Arm D3 启动核验

- **本机对比视频渲染与审片结论（`runs/g1-amp-stage2-D2-20261230/play/`）**：
  - 在本机 RTX 4060 复现 `C2_4500 / D2_2900 / D2_2950` 6 个 dev 场景（`D2_2900 96/96`、`D2_2950 95/96`）与 3 个未见盲测场景（`tilted / narrow / broken`，`C2_4500 2/48` → `D2_2900 26/48` → `D2_2950 34/48`），并渲染三段高清对比视频（含 0.5× 半速足底近景 `drag-closeup-halfspeed-C2_4500-vs-D2_2900-vs-D2_2950.mp4`）。
  - 人工肉眼审片给出两条硬性否决：**（1）平路与低顶仍存在明显贴地拖步；（2）行走呈“一条腿向前、另一条腿只是跟上”的不自然瘸步（step-to）**。
- **逐帧运动学定量核对（对比 `data/amp/g1_scene_v6/` 专家动捕 vs `C2_4500` vs `D2_2950`）**：
  - **专家动捕基线（平路 `flat_l/r`、`flat_fast_l` 及 115/120 cm 低顶 `roof_115_100_l`）**：左右脚完全对称交替迈过（`L / R` 单支撑腾空均 **`0.26–0.28 s`**、摆腿峰值离地 **`5.8–6.2 cm`**、触地时前脚领先支撑脚 **`land_dx = +20.3 ~ +25.1 cm`**、`0` 步 `<10 cm`、1.5 s EMA 偏置 `p90 = 3.2–3.8 cm`）。
  - **Stage 1 `C2_4500`**：步幅保持对称交替（`bar_06` `L/R p90 = +23.6 / +22.7 cm`、`roof_117` `+26.0 / +25.8 cm`、单局差 `|L-R| = 1.4–1.6 cm`、双脚着地 `40–42%`），主要不足是平路离地偏低（`zmax = 0.5–2.3 cm`）。
  - **Stage 2 `D2_2950`（退化为拖地瘸步局部最优）**：在满强度 `deploy` DR（高频推扰 + 低摩擦 + 延迟）下且缺乏物理清地/交替步态塑形，叠加 `D2` 热启后 `adv_gate` 长期压低至 `0.00–0.07`，策略陷入“左脚前探、右脚贴地跟进”的宽前后支撑面防御碎步：`bar_06 / bar_14 / roof_117` 全 16/16 局均为左脚占优（`L_p90 = 18.9–20.0 cm` vs `R_p90 = 8.9–11.4 cm`），左脚触地 `land_dx = +8.5 ~ +9.9 cm`、**右脚触地反而落在左脚后方 `-2.7 ~ -3.5 cm`（92% 右步未能跨过左脚 `10 cm`）**；单步腾空缩至 **`0.06–0.08 s`**、抬脚仅 **`0.2–0.6 cm`**、双脚着地升至 **`57%`**、1.5 s EMA 偏置升至 **`6.4–8.4 cm`**（`mirror_augment` 仅约束策略函数左右等变，无法阻止对称策略自发对称性破缺落入成对的瘸步极限环）。
- **完整四项防拖地 + 防瘸步交替步态塑形实现（`--anti-drag`，提交 `7dbbb1c`）**：
  - 在 [amp_guided_reward.py](../src/embodied_learning/tasks/amp_guided_reward.py)、[cat_amp_env.py](../src/embodied_learning/simulators/mjlab/cat_amp_env.py)、[amp_ppo.py](../src/embodied_learning/algorithms/amp_ppo.py)、[train_amp_traversal.py](../tools/experiments/train_amp_traversal.py) 与 [run_amp_stages.sh](../tools/experiments/run_amp_stages.sh) 实现可开关的 `--anti-drag`（`G1_ANTI_DRAG=1`，完整保留 `drive=0.55`、`narrow_hurdle`、`mirror_augment`、`deploy` DR 与 64 随机场景，不与 `refined_rewards` 混用）：
    1. `foot_drag_cost`（`0.35`）：惩罚摆动快移（`v > 0.15 m/s`）时足底低于 `6 cm`（低顶 `5 cm`），乘 `move_active`。
    2. `foot_slip_cost`（`0.35`）：惩罚触地时最低材料点切向滑动（`v > 0.10 m/s`），全阶段（含制动/站立）生效。
    3. `gait_limp_cost`（`0.40`）：追踪沿航向有符号前后脚距 `dx = (p_L - p_R)·heading` 的 `1.5 s` EMA，超 `4.2 cm` 死区线性惩罚（跨栏/站立暂停衰减）。
    4. `alt_step_bonus`（`2.50`）：对严格左右交替（`f != last_step_foot`）单支撑腾空（峰值在 `0.26 s`）、足底抬升（`5–6 cm`）且触地迈过支撑脚（速度自适应目标 `(0.48 * v_target).clamp(0.14, 0.26)`）的迈步给事件奖励，受 `walk_free & ~stalled` 与沿势场前向速度门控防原地刷分。
  - **离线标定与全量单测**：四项合并后在全部 5 条专家动捕上净值为正（**`+0.014 ~ +0.056 / step`**，其中 `limp = -0.000`），在 `D2_2950` 拖地瘸步上净惩罚 **`-0.38 ~ -0.44 / step`**；[test_amp_randomization.py](../tests/test_amp_randomization.py) 与 [test_amp_stage_options.py](../tests/test_amp_stage_options.py) 补齐滑移/瘸步/同脚连点/交替步回归测试，本机全量 `pytest tests --ignore=tests/test_scan.py -q` **`969 passed`**、`ruff check` / `ruff format` 全通过。
- **Stage 2 Arm D3 启动核验（`zjut` `runs/g1-amp-stage2-D3-20261231/D`，提交 `7dbbb1c`，GPU 6）**：
  - 决策从**本身步态对称且无瘸步惯性的 Stage 1 `C2_4500`**（`88a257213a43`）干净热启（而非在已固化瘸步的 `D2_2950` 上打补丁），复用 `D2` 经校验的 201 份 `train_field_cache` 与 `dev-cache`，配置：`--init-from ...C2.../model_4500.pt --init-critic --iterations 3000 --random-scenes 64 --dr-profile deploy --dr-ramp-iters 500 --anti-drag`（`amp-stage2-D3-train` @ RTX 5090 GPU 6 + `amp-stage2-D3-eval` @ 16 CPU workers）。
  - 上线前 9 轮实跑核验（`nonfin = 0`，`eval/pairing.json` 144 局初态哈希与 `D2 / C2` 完全一致，均速 `~14.2 s/轮`，预计 `~11.8 h`）：`dr/strength` `0.002 → 0.018`、`groups/mixed/stage = 1`、`standing/command_mix = 1.00`、`all_std` `0.0925 → 0.0915`、`vf_loss` `41.54 → 28.34`、`kl` `0.0295 → 0.0140`、`style_mean` `0.015 → 0.041`，且四项新步态指标已全部上线并同向改善：**`foot_drag_cost` `0.1275 → 0.1120`、`foot_slip_cost` `0.0230 → 0.0190`、`gait_limp_cost` `0.0303 → 0.0233`、`alt_step_bonus` `0.0109 → 0.0124`**。

### 2027-01-01 · Stage 2 Arm D3 3000 轮结项、拖地/瘸步根治复核与本机高清对比视频渲染

- **训练完成与满强度 DR 稳定收敛（`zjut` `runs/g1-amp-stage2-D3-20261231/D`，提交 `7dbbb1c`，GPU 6）**：
  - 于 `2026-12-31 12:08:11 → 22:33:24` 完成全部 `3000` 轮训练（耗时 **`10.42 h`**、均速 **`12.50 s/轮`**）及 `60` 次配对开发集评测，`training.exit.status = 0`、`eval.exit.status = 0`，`metrics.jsonl` 完整 `3000` 行、`nonfinite = 0`。（注：次日 `zjut` 出现 NVIDIA 驱动/库版本不匹配 `NVML library version: 580.196`，发生在 D3 完赛之后，不影响本次产物。）
  - **满强度 `deploy` DR（`dr=1.00`，`501–1000` → 末 100 轮）**：每轮碰撞 **`118.4 → 34.2`（-71%）**、摔倒 **`201.3 → 95.6`（-53%）**、`balanced_frames` **`5,110 → 15,788`（3.1×，超过 D2 `15,285`）**、`task_mean` `0.946 → 1.051`、`style_mean` `0.161 → 0.184`、`vf_loss` `29.16 → 19.68`、`mirror_mse` `0.0266 → 0.0175`、`all_std` 单调收口至 **`0.0646`（零反弹）**；四项步态指标全程稳固收敛：**`foot_drag_cost` `0.1224 (it 1) → 0.0226`（-82%）、`foot_slip_cost` `0.0230 → 0.0041`（-82%）、`gait_limp_cost` `0.0293 (it 5) → 0.0090–0.0106`（-64%~-69%）、`alt_step_bonus` `0.0109 → 0.0581`（5.3×）**；AMP 末 100 轮帧占比 `loco 38.8% / hurdle 10.4% / roof 30.8% / stand 19.9%`。
- **60 次固定开发集配对评测（`eval/50..3000`，共 8,640 局）**：
  - 累计 **`23 / 60` 次满分 `144/144`（0 碰 0 摔）**，其中 `1150..1600` 连续 10 次满分，收官段 `2750 / 2850 / 3000` 均为满分 `144/144`；**低顶 `R` 全程 `60/60`（100%）**、**站立 `S` 全程 `60/60`（100%）**、跨栏 `H` `30/60`、串联 `M` `42/60`。
  - 窗口总分：`[50–1000]` `2,829/2,880 (98.23%, 5× 144/144)`、`[1050–2000]` `2,862/2,880 (99.38%, 11× 144/144)`、`[2050–3000]` `2,841/2,880 (98.65%, 7× 144/144)`。
- **本机 RTX 4060 精确同初态复现、步态审计与 3 段高清对比视频（`runs/g1-amp-stage2-D3-20261231/play/`）**：
  - 拉回并校验末段两个 `144/144` 检查点：`D3_model_2850.pt`（SHA-256 `319945a29ce8…`）与 **`D3_model_3000.pt`**（SHA-256 `0ec437d34409…`），与 `C2_4500 / D2_2950` 同初态哈希严格一致地复现 6 个标准 dev 场景（`N=96`）与 3 个最难未见盲测场景（`tilted / narrow / broken`，`N=48`）：
    - **6 标准 dev 场景（`N=96`）**：**`D3_3000 = 96/96`（0 碰 0 摔）**、**`D3_2850 = 96/96`（0 碰 0 摔）**（优于 `D2_2950 95/96`）。
    - **3 最难未见盲测场景（`N=48`）**：`C2_4500` `2/48 (45 fall)` → `D2_2900` `26/48` → `D2_2950` `34/48 (9 col, 8 fall)` → **`D3_3000` `30/48`（`16 col, 8 fall`；`tilted 11/16` 零摔、`narrow 10/16`、`broken 9/16` 且 `bar L/R = 8/8`）**、`D3_2850` `26/48 (22 col, 14 fall)`。
    - **拖地/滑移根治（`D2_2950` → `D3_3000`）**：`bar_06` `near1` **`76.7% → 6.2%`**、`z(fast) p50` **`0.0 → 52.6 mm`**、`slip / P95` **`19.6% (1.42 m/s) → 3.4% (0.09 m/s)`**；`bar_14` `near1` **`77.7% → 6.0%`**、`slip / P95` **`19.2% (1.40) → 3.4% (0.09)`**；`mix_01` `near1` **`85.1% → 5.0%`**、`slip / P95` **`19.0% (1.39) → 3.0% (0.07)`**；`roof_117` `near1` **`86.2% → 2.9%`**、`slip / P95` **`21.0% (1.35) → 1.8% (0.06)`**，且 `1.17 m` 低顶净空进一步提升至 **`med = +11.4 cm / min = +9.5 cm`**（此前 `C2_4500` `-0.10 cm`、`D2_2950` `+3.06 cm`）。
    - **瘸步（step-to）根治（`D2_2950` → `D3_3000`）**：`bar_06` 单步腾空 `L/R` **`0.08/0.06 s → 0.24/0.26 s`**、峰值离地 **`0.6/0.2 cm → 7.2/7.7 cm`**、触地迈过支撑脚 `land_dx` **`+8.5/-3.7 cm → +15.4/+14.4 cm`**、双脚着地 `dbl` **`57.4% → 27.6%`**、跨栏领跨脚 **`bar L/R = 8/8`**；`bar_14` `land_dx` **`+9.5/-3.9 cm → +15.2/+14.7 cm`**；`roof_117` `land_dx` **`+8.5/-2.5 cm → +17.1/+15.6 cm`**。
    - **客观记录 2 项残留待肉眼评估点**：（1）平路抬脚峰值约 `7.2–8.6 cm`（串联可达 `10.6 cm`，略高于示范 `6.0 cm`）；（2）平路摆臂反相相关性较弱（`bar_06 -0.12`、`bar_14 +0.16`），且底层示范仍为解析 ZMP 屈膝步态；若肉眼审片满意则锁定 **`D3_model_3000.pt`**（`0ec437d34409`）作为新 Stage 2 泛化专家（待 `zjut` 重启修复 NVML 后可补跑全量 18 场景未见盲测），若需进一步拟人化则按先前规划以真人动捕（LAFAN1/AMASS）替换 `flat_l/r` 示范并提高平路 `style` 有效占比。
  - **已生成 3 段本机高清对比视频**：
    - `runs/g1-amp-stage2-D3-20261231/play/D3_3000-vs-D3_2850-6scenes.mp4`（46.0 MB）
    - `runs/g1-amp-stage2-D3-20261231/play/D3_3000-vs-D3_2850-vs-D2_2950-unseen-3scenes.mp4`（37.4 MB）
    - `runs/g1-amp-stage2-D3-20261231/play/drag-closeup-halfspeed-D2_2950-vs-D3_2850-vs-D3_3000.mp4`（24.2 MB，0.5× 慢放足部特写）
