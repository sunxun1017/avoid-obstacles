# Embodied Learning 工作区约定

- **固定项目根目录**：`/home/sx/embodied-learning`（不要使用其他克隆、worktree 或临时目录替代）。
- **当前主线与最新状态**：优先阅读 [docs/CURRENT_STATUS.md](docs/CURRENT_STATUS.md)，再结合相关源码、测试和 `runs/` 核实进度；不要根据当前 Git 分支名猜测项目路线。
- **研究协作者规范**：见 [.agents/skills/embodied-learning/SKILL.md](.agents/skills/embodied-learning/SKILL.md)。
- **代码与检查规范**：修改 Python 代码前阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 和 [pyproject.toml](pyproject.toml)。本地测试运行 `pytest tests --ignore=tests/test_scan.py -q`（`test_scan.py` 会直接调用 CUDA 并写文件），修改 Python 文件后运行 `ruff check`。
- **实验结论回写**：完成重要实验或路线调整后，务必把结论（包括负结果与产物路径）回写到 [docs/CURRENT_STATUS.md](docs/CURRENT_STATUS.md)。
