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
