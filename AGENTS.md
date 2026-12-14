# ReplicaPace 项目指令

- `ReplicaPace/` 放置 Planner、控制器、传输和 MoE 实现，`csrc/` 保存 CUDA 扩展，`tests/` 保存验证入口，`benchmarks/` 保存实验入口。
- CPU 验证运行 `PYTHON=python bash benchmarks/run_suite.sh cpu`。GPU 构建运行 `python -m pip install -e . --no-build-isolation`，再设置 `EP_SIZE` 运行 `PYTHON=python bash benchmarks/run_suite.sh gpu`。
- 将 CPU 放置重放、Gloo 多进程、单卡 CUDA 和跨设备 CUDA IPC 结果按实际运行环境记录。原始输出放在 `results/`。
