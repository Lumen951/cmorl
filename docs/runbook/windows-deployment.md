# 在 Windows 电脑上部署 Hopper 训练

截至 2026-12-26，Hopper 训练主链路可以在 Windows 上运行，优先建议使用 CPU 和仓库锁定的依赖。已经检查的代码条件如下：`scripts/hopper_train.py` 使用 `pathlib` 处理路径，没有发现 `fcntl`、`sched_setaffinity` 或 POSIX-only 调用；配置文件中的相对路径分隔符在 Windows 上也能解析；训练本身不打开图形窗口，MuJoCo 只用于环境步进。CUDA 路径在仓库中尚未实机验证，`device` 写在 `[trainer]` 里；恢复快照时训练器会比较完整配置，包括 `device`，因此不要用 `device="cuda"` 去恢复 CPU 快照。需要跨机器保持可比性时，继续用 `device="cpu"` 和 `torch_threads=1`。

## 必须同步的文件

仓库的 `runs/` 被 `.gitignore` 排除，Windows 端需要额外准备两类文件。第一类是 Hopper 环境资产 `runs/assets/core3-mujoco-17473bc2-20261221/hopper_converted.xml` 及其同目录 XML，整个资产目录约 36 KB；缺少它时 `MOHopperEnv` 会直接报 `FileNotFoundError`，只复制源码不能训练。第二类是恢复训练所需的快照，例如 `runs/hopper-d3-history-s101/snapshots/stage_3_low_forward.pt`；复制后保持相对路径，或在新机器的配置中修改 `restore_snapshot`。不要把旧运行目录覆盖成同名目录，结果应写入新的 `runs/<new-run>`。

截至 2026-12-26，seed 102 的配置和启动记录还在当前工作区未提交，文件包括 `configs/hopper-d3-age3m-history-s102.toml`、`configs/hopper-s102-{1m,1p5m,3m}-energy-jump-50k.toml` 和 `docs/changelog/2026-12-26-hopper-s102-replication-plan.md`。同步源码时应把这些文件一起 commit/push，或者单独复制到 Windows 端；否则新机器只能得到较早的提交版本。

## 安装与冒烟检查

在 Windows 上安装 Git 和 uv，然后在仓库根目录的 PowerShell 中执行。uv 会按 `.python-version` 使用 Python 3.11，不要用系统 Python 直接 pip 安装。

```powershell
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked cmorl-smoke --seed 0 --output runs/smoke-windows.json
uv run --locked python scripts/hopper_train.py --config configs/hopper-d1-link.toml --run-dir runs/hopper-d1-link-windows
```

最后一条只是 10k 步的链路检查，必须使用新的输出目录。若 `import mujoco` 报缺少运行库，安装 Microsoft Visual C++ Redistributable 后重试。检查 GPU 是否可用可以运行 `uv run --locked python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`；即使显示可用，也先用单独的新配置和新的输出目录做短测，再决定是否使用 GPU，不要直接改已有 CPU 快照的恢复配置。

`mjpython` 是 macOS 上启动被动 MuJoCo 查看器的专用入口，训练不需要它。Windows 上如果需要实时查看器，用 `.venv\Scripts\python.exe scripts\hopper_live_viewer.py --run-dir runs\<run>`，训练仍由 `uv run --locked python scripts/hopper_train.py ...` 执行。TensorBoard 的命令相同：`uv run --locked tensorboard --logdir runs --host 127.0.0.1 --port 6006`。

## 长时间持续运行

最简单的后台方式是在 PowerShell 中用 `Start-Process` 启动训练，并把标准输出和标准错误分开保存：

```powershell
Start-Process -FilePath "uv" `
  -ArgumentList @("run", "--locked", "python", "scripts/hopper_train.py", "--config", "configs/hopper-d3-age3m-history-s102.toml") `
  -WorkingDirectory "C:\path\to\CMORL" `
  -RedirectStandardOutput "runs\s102-history.out.log" `
  -RedirectStandardError "runs\s102-history.err.log" `
  -WindowStyle Hidden
```

需要在关闭 PowerShell 后继续运行，或需要机器重启后自动续跑时，用 Windows 任务计划程序创建“登录时”或“启动时”任务。任务的“起始于”必须设为仓库根目录，并且调用完整路径的 `uv.exe`；不要在任务计划程序里依赖交互终端的当前目录。如果笔记本支持 WSL2，也可以在 Ubuntu 子系统中用 uv、`tmux` 或 `nohup` 运行同一命令，这种方式与当前 macOS／Linux 环境更接近。无论哪种方式，完成后都检查目标目录的 `manifest.json` 中 `status` 是否为 `completed`，并保留日志和 `summary.json`。

## 当前训练状态

seed 102 的 3.0M 父历史由后台任务 `bi44xsgtk` 在 macOS 上运行；截至 2026-12-26 20:20，第一段 `forward_energy` 已完成 500k 步并保存 `stage_1_forward_energy.pt`，第二段 `energy_low` 已推进到约 515k 步。后续三个 50k `energy_jump` 分支会在父历史完成后自动执行。Windows 部署不改变这条正在运行的任务；如果要把后续运行迁到 Windows，应在新机器上使用新的输出目录，不要同时在两处写入同一个 run 目录。
