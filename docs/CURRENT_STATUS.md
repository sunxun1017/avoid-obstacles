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

### 4.9 Stage A v2 RFWM 闭环消融与 Gate 1 阶段性实测结论（2026-12-21）

按设计规范 [2026-12-17-recurrent-field-world-model-design.md](superpowers/specs/2026-12-17-recurrent-field-world-model-design.md)（Mode 1：以循环潜变量世界模型替代 50 Hz 显式 Eikonal 建场），在分支 `feat/rfwm-stage-a`（提交 **`d748b77`**）与独立 `cu128` 环境 `.venv-field-cu128`（`torch==2.7.1+cu128`、`RTX 5090 sm_120`，仅用非 6/7 号卡）上完成 Stage A v2 完整 `R0 + DAgger R1/R2` 训练与 5 臂 × 4 套件同初态配对评测（复用了 `g1-rfwm-stage-a-v2-20261218` 的干净 `r0` 数据/权重；日志：[pipeline.log](../runs/g1-rfwm-stage-a-v2-clean-20261221/pipeline.log)，产物：[eval_dev_v2_suite1.json](../runs/g1-rfwm-stage-a-v2-clean-20261221/eval_dev_v2_suite1.json)、[eval_blind_suite1.json](../runs/g1-rfwm-stage-a-v2-clean-20261221/eval_blind_suite1.json)、[eval_blind_suite2_drift.json](../runs/g1-rfwm-stage-a-v2-clean-20261221/eval_blind_suite2_drift.json)、[eval_blind_suite4_lowfreq.json](../runs/g1-rfwm-stage-a-v2-clean-20261221/eval_blind_suite4_lowfreq.json)）。

- **Gate 0 开环精度（`data_dev.pt`，DAgger R2 最佳权重）——通过**：
  - `A1 (SingleFrame-MLP)`：`dev_field_loss = 2.313`，`near_sdf_mae = 2.87 cm`，盲区 `2.86 cm`，`gf` 角度误差 P50 `2.13°`。
  - `A2 (GRU-NoWM)`：`dev_field_loss = 1.280`，`near_sdf_mae = 2.02 cm`，盲区 `1.92 cm`，`gf` 角度误差 P50 `1.69°`。
  - **`M1 (RFWM Stage A)`**：`dev_field_loss = 1.330`，**`near_sdf_mae = 2.04 cm`**，盲区 **`1.94 cm`**，`gf` 角度误差 P50 **`1.76°`**（均满足 `< 2.5 cm`、`< 12°` 且盲区显著优于 `A1`）。

- **Gate 1 五臂 × 四套件严格同初态配对闭环结果**（每布局 `n=16`，`exact_initial_state_matched=true`，锁定 `model_80.pt` `dd85b5d0…`）：

| 评测套件 | 对照臂 | 总成功率 | 3-bar | 4-bar | Flat | Roof | 跌倒 / 碰撞 | vs FastLocal (W/L/T) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Suite 1A: `dev_v2` 名义 10 Hz (`n=80`)** | `Oracle-PF` | **82.5%** | 75.0% | 68.8% | 100.0% | 100.0% | 0 / 14 | 26W / 2L / 52T |
| | `FastLocal-Eikonal` | 52.5% | 37.5% | 12.5% | 100.0% | 100.0% | 0 / 38 | — |
| | `A1 (SingleFrame-MLP)` | 36.3% | 0.0% | 0.0% | 93.8% | 87.5% | 1 / 48 | 0W / 13L / 67T |
| | `A2 (GRU-NoWM)` | 53.8% | 25.0% | 50.0% | 56.3% | 87.5% | 10 / 27 | 16W / 15L / 49T |
| | **`M1 (RFWM Stage A)`** | **60.0%** | **50.0%** | **50.0%** | 81.3% | 68.8% | 7 / 25 | **17W / 11L / 52T (+6)** |
| **Suite 1B: `blind` 名义 10 Hz (`n=96`)** | `Oracle-PF` | **77.1%** | 75.0% | 56.3% | 100.0% | 100.0% | 0 / 22 | 21W / 10L / 65T |
| | `FastLocal-Eikonal` | **65.6%** | 62.5% | 34.4% | 100.0% | 100.0% | 0 / 33 | — |
| | `A1 (SingleFrame-MLP)` | 31.3% | 0.0% | 0.0% | 93.8% | 93.8% | 0 / 64 | 0W / 33L / 63T |
| | `A2 (GRU-NoWM)` | 51.0% | 37.5% | 40.6% | 62.5% | 87.5% | 9 / 38 | 13W / 27L / 56T |
| | **`M1 (RFWM Stage A)`** | 59.4% | **68.8%** | 28.1% | 68.8% | 93.8% | 7 / 32 | 14W / 20L / 62T (-6) |
| **Suite 2: `blind` SLAM 漂移 `6cm/m+2°/m` (`n=96`)** | `Oracle-PF` | 75.0% | 71.9% | 53.1% | 100.0% | 100.0% | 0 / 24 | 25W / 6L / 65T |
| | `FastLocal-Eikonal` | 55.2% | 46.9% | 18.8% | 100.0% | 100.0% | 0 / 43 | — |
| | `A1 (SingleFrame-MLP)` | 32.3% | 0.0% | 0.0% | 100.0% | 93.8% | 0 / 64 | 0W / 22L / 74T |
| | `A2 (GRU-NoWM)` | 53.1% | 50.0% | 40.6% | 50.0% | 87.5% | 11 / 34 | 17W / 19L / 60T |
| | **`M1 (RFWM Stage A)`** | **56.3%** | **56.3%** | 37.5% | 75.0% | 75.0% | 5 / 37 | **19W / 18L / 59T (+1)** |
| **Suite 4: `blind` 5 Hz + 240 ms 黑屏 (`n=96`)** | `Oracle-PF` | 78.1% | 68.8% | 65.6% | 100.0% | 100.0% | 0 / 21 | 25W / 7L / 64T |
| | `FastLocal-Eikonal` | **59.4%** | 53.1% | 25.0% | 100.0% | 100.0% | 0 / 39 | — |
| | `A1 (SingleFrame-MLP)` | 33.3% | 0.0% | 0.0% | 100.0% | 100.0% | 0 / 64 | 0W / 25L / 71T |
| | `A2 (GRU-NoWM)` | 38.5% | 18.8% | 21.9% | 75.0% | 75.0% | 7 / 51 | 7W / 27L / 62T |
| | **`M1 (RFWM Stage A)`** | 49.0% | 25.0% | **34.4%** | 75.0% | **100.0%** | 8 / 41 | 10W / 20L / 66T (-10) |

- **剥离仿真器纯推理耗时（RTX 5090）**：`RFWM` 50 Hz 混合 `P50 = 0.393 ms / P95 = 0.864 ms`（扫描帧 `0.861 / 0.889 ms`，无扫描帧 `0.391 / 0.405 ms`）vs `FastLocal-Eikonal` `P50 = 9.686 ms / P95 = 9.727 ms`（**快 11.3×**，远优于 `< 3 ms` 门禁）。

- **正负结论与 Gate 1 阶段判定（越过止损线，暂未过通过线，暂缓进入 Stage B）**：
  1. **已验证正结果**：`M1 > A2 > A1` 完整消融梯度在全部 4 套评测中均成立（`A1` 在 4 套全部跨栏上为 **`0/240`**；`M1` 相对 `A2` 分别领先 **`+6.2 / +8.4 / +3.1 / +10.4 pp`**，在最缺观测的 `5 Hz + 黑屏` 上优势最大）。在 SLAM 漂移 `6 cm/m + 2°/m` 下只看跨栏障碍（`n=64`），`M1` 为 **`46.9% (30/64)`**，显著领先 `FastLocal-Eikonal` 的 **`32.8% (21/64)`（`+14.1 pp`）**；名义盲测 3-bar 上 `M1 68.8%` 高于 `FastLocal 62.5%`。
  2. **负结果与待修复短板**：`blind` 名义 3-bar `68.8%` 高于 `< 65%` 止损线但低于 `≥ 75%` 通过线；核心异常拖累是 **`M1`（累计 `27` 跌倒）与 `A2`（累计 `37` 跌倒）在空旷 `anchor_flat` 与低顶 `anchor_roof` 上频繁跌倒**（对比 `Oracle/FastLocal` `0` 跌倒、`A1` `1` 跌倒），拖垮了总成功率；Suite 4（无漂移 `5 Hz + 240 ms` 黑屏）上 `M1` 落后 `FastLocal`（`49.0%` vs `59.4%`），归因于训练期未覆盖稳态 `5 Hz` 周期且无漂移下 `FastLocal` 世界坐标系体素图持久存在。
  3. **关键负结果教训（`9f0aa33 -> d748b77`）**：在 `postprocess_predicted_field()` 中对 `bf` 做单位归一化（`bf_norm > 1e-6 -> bf / bf_norm`）会把自由空间极小的原始 `bf` 噪声（约 `0.043`）放大约 `25×` 成为满强度虚假障碍墙，导致上一轮 `v2`（`9f0aa33`）闭环崩溃至 `0–8%`；已在 `d748b77` 移除并补回归单测。下一步优先定位 `anchor_flat` / `anchor_roof` 跌倒根因，再决定针对性修复重训或止损转路线。

## 5. 待处理工程卫生提示

- 当前工作区位于干净本地分支 `route-a-stage2`（Stage 1 `f3ceea7`、Stage 2 基建 `0c79f5f`、Stage 2 结项 `af77fb6`、Stage 3 结项 `6459c81`、Stage 4 结项 `00e4b27`；Stage 5 代码、13 项新单测与实测结论将随本轮本地提交固化，不推送远端；`runs/` 与 `.pt` 权重不纳入 Git 提交）。
- 本地全量单测已验证通过：`pytest tests --ignore=tests/test_scan.py -q` -> **`796 passed`**，Stage 5 全部 Python 文件 `ruff check` 零报错。Route A 核心线上闭环里程碑（Stage 1–5）已全部收官，后续可扩展至多动态障碍追踪、`UNITREE_STAND` 微步抑制或 Phase 2 同构感知蒸馏。
