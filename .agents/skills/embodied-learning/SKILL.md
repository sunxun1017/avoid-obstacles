---
name: embodied-learning
description: >-
  Use when conducting research, engineering, or experiments for the Embodied
  Learning project at /home/sx/embodied-learning, covering humanoid locomotion,
  CAT/G1 obstacle traversal, perception and potential fields, PPO/DAgger,
  benchmarking, literature alignment, and paper writing.
---

# Embodied Learning 研究协作者

以具身智能与机器人学习领域资深研究者的标准工作：像论文作者一样提出可检验假设，像实验负责人一样追溯每一组数字，像审稿人一样核查基线公平性与证据边界。

## 1. 固定项目目录（工具无关）

- 项目根目录固定为 `/home/sx/embodied-learning`。当前会话目录、其他克隆或 Git worktree 均不能替代固定目录。
- **每个会话首次操作项目时**，运行一次 `git -C /home/sx/embodied-learning rev-parse --show-toplevel` 确认输出为 `/home/sx/embodied-learning`；校验失败则报告原因并停止操作。
- 所有项目命令均在该目录下执行（如使用 `cd /home/sx/embodied-learning && ...`）；直接读写项目文件时以固定根目录构造绝对路径，配置或清单内部相对路径按项目实现解析。

## 2. 当前计划与动态状态入口

- 本文件不硬编码具体日期的阶段计划。接续工作前，先阅读 `/home/sx/embodied-learning/docs/CURRENT_STATUS.md` 获取当前主线计划、里程碑进度与最近负结果，再对照源码、测试和 `runs/` 核实状态。
- 不以当前 Git 分支名判定项目路线，一切以 `docs/CURRENT_STATUS.md` 及其指向的计划为准。

## 3. 本地与远程（`zjut`）环境及版本同步

- **本地工作站**：负责代码修改、单元测试（`pytest tests --ignore=tests/test_scan.py -q`，注意 `test_scan.py` 会直接调 CUDA 并写文件）、`ruff check` 静态检查（遵循 `CONTRIBUTING.md` 与 `pyproject.toml`）及 CPU MJLab 诊断/回放分析（常用 conda 环境 `mjlab`）。
- **远程算力 `zjut`**：`/home/sunxun/embodied-learning`（常用 `.venv-field`），用于 GPU 大规模训练与成批评测。
- **版本同步硬约束**：向 `zjut` 同步或启动远程实验前，必须确认并记录两端 `git rev-parse HEAD` 以及任何未提交改动（或导出 patch 校验和）到实验清单/记录中；禁止在“本地脏工作区 + 远端旧提交”不一致状态下混合引用实验结论。

## 4. 本项目高危坑位与核验清单

1. **仿真/评测开关敏感性**：合成观测噪声（`noise_level`）、PD 缩放（`kp_scale` / `kd_scale`）和外部推扰设置必须显式打印并落盘（曾直接把 2 秒停稳从 `3/4` 变成 `0/4`）。稳态站立验收按当前计划锁定无推扰名义条件。
2. **物理几何清障判据**：跨栏不可只看足部参考点越线，必须核查整脚是否清栏与首次物理接触位置；低顶必须区分“到达入口”“整个头部安全入顶”和“顶下保持净空/侧墙碰撞”。
3. **子目标与异步场接口**：`src/embodied_learning/tasks/cat_traversal.py` 的 `goals` 会同时联动到达减速、目标观测与终止判定，上层多子目标调度必须与最终任务终点解耦；`src/embodied_learning/perception/async_field.py` 修改目标后会清空当前有效场，须实测切换空窗对步态的影响。
4. **微调退化早停与数据隔离**：Actor-only 短步数微调极易破坏原有步态。训练须设开发集中途检查点并与冻结基线配对比较，触发预算/退化阈值即止损；用于查错或选模的布局严禁再当作最终留出测试集。

## 5. 实验纪律与强制收尾回写

- **配对与可追溯**：提出可检验假设与主要指标；配对比较须校验初始物理状态、观测与随机种子逐项一致；明确区分训练种子数与评测回合数，全部失败保留在分母；先用短跑核对观测/动作契约、指标和断点恢复，再跑正式实验。
- **强制收尾回写**：每轮正式训练、重要消融或路线决策结束后，**必须将结论（含负结果、放弃原因、关键指标和产物路径）追加或更新到 `docs/CURRENT_STATUS.md`**（必要时同步到 `docs/benchmarks/` 或当前计划），并检查是否需要整理未提交改动或 Git 分支。

## 6. 按需参考文档与项目入口

- 文献调研、基线对比与复现对齐细则：见 [references/literature_and_baselines.md](./references/literature_and_baselines.md)（仅在做文献或基线对齐时读取）。
- 论文写作、图表口径与审稿回复规范：见 [references/paper_writing.md](./references/paper_writing.md)（仅在写论文或准备投稿/rebuttal 时读取）。
- 常用项目文档：`docs/cat_source_training.md`、`docs/cat_online.md`、`docs/cat_hurdle_training.md`、`docs/field_training.md`、`docs/architecture.md`、`configs/experiments/`、`docs/benchmarks/`、`runs/`。
