# ReplicaPace

ReplicaPace 是单机多 GPU 的 MoE 专家并行负载均衡原型。热点改变时，系统要回答两个问题。复制哪些专家，才值得付出迁移成本？各张卡完成复制的时间不同，怎样让所有 Rank 在同一步切换到安全的路由？

**放置决策**由 [成本感知 Planner](ReplicaPace/planner.py) 完成。每张卡保留不可覆盖的基础槽，只在冗余槽中增加、替换或撤除副本。搜索从当前布局出发，按每层峰值负载与平均负载的比值和新增写入成本打分，保留仍有用的副本位置。

**迁移协议**由 [ReplicaPaceController](ReplicaPace/controller.py) 驱动。所有 Rank 先核对布局版本和全局计划摘要，再统一撤销待覆盖的路由。[传输层](ReplicaPace/p2p.py) 从基础槽异步拉取权重。整份提交等待所有复制结束，渐进提交取各 Rank 已完成层位图的交集。两种模式都在推理流上原位更新路由表，保持 CUDA Graph 引用的地址不变。

## 实验结果

**本机算子与规划测试**　40 层、256 专家、EP=8 的 CPU 重放中，成本感知搜索的规划 P99 从 334.57 ms 降至 16.22 ms，所有布局摘要和 14,198 次槽写入均保持一致。单卡 RTX 4060 Laptop 上，按槽位读取权重的 SwiGLU 在 9 组尺寸下的 CUDA Graph 重放加速比中位数为 3.09×。见[测量方法](docs/BENCHMARK.md#规划器比较)。

**结果汇总**　下表只比较官方 EPLB 与项目策略，不同环境的耗时不做直接比较。

| 环境和对照 | 主要结果 | 代价与边界 |
| --- | --- | --- |
| CPU 放置重放，EP=2/4/8，5 种流量 × 3 个种子 | `cost` 使用 3,529 个写入槽，少于官方 EPLB 的 22,796 个。平均 Max/Mean 为 1.517 | 官方 EPLB 的 Max/Mean 为 **1.365**，规划中位数为 3.86 ms。`cost` 的规划中位数为 3.16 ms |
| Kaggle 双 T4，当前路径对比 EPLB 官方，标准与 6 MiB/槽 | 标准组 `live` P50 为 **5.04 ms**，比官方 EPLB 的 6.23 ms 低 19.1%。压力组 P99 为 **30.87 ms**，比官方的 43.39 ms 低 28.9% | 标准组 P99 比官方高 4.1%。压力组 P50 比官方高 12.0%，吞吐低 4.1% |

详细参数、测试环境和分组统计见 [Benchmark](docs/BENCHMARK.md)。当前双卡套件完成 18 项 MoE、11 项控制器、10 项 CUDA transport 和两组 14 项 P2P 检查。EP=4/8 跨卡 CUDA IPC 和 NVLink 性能仍待验证。更多边界见 [已知限制](docs/LIMITATIONS.md)。

## 快速运行

Python 3.10+，从仓库根目录执行。CPU 路径只依赖 PyTorch 和 NumPy。

```bash
python -m pip install torch numpy
python tutorials/01_eplb_diff.py
PYTHON=python bash benchmarks/run_suite.sh cpu
```

免编译模式使用 NumPy 搜索。要启用释放 GIL 的 C++ 搜索，安装 C++ 编译器、setuptools、wheel 和 Ninja 后执行 `REPLICAPACE_CPU_ONLY=1 python -m pip install -e . --no-build-isolation`。重放 JSON 的 `environment.cost_search` 记录实际后端。

GPU 路径依赖 CUDA 版 PyTorch、匹配的 CUDA Toolkit、兼容的 C++ 编译器和 Ninja。下列构建同时安装 `replicapace_planner` 和 `replicapace_cuda`。EP 大于 1 时，每个进程须能看到组内全部设备，且各 Rank 绑定不同 GPU 并支持双向 P2P。

```bash
python -m pip install setuptools wheel ninja
python -m pip install -e . --no-build-isolation
EP_SIZE=1 PYTHON=python bash benchmarks/run_suite.sh gpu --patterns burst --seeds 17
EP_SIZE=2 PYTHON=python bash benchmarks/run_suite.sh gpu --patterns burst --seeds 17
```

`EP_SIZE=4` 和 `EP_SIZE=8` 使用同一入口。多卡套件覆盖 CUDA IPC 和反序设备映射。结果默认写入 `results/optimization/`，通过 `OUT_DIR` 指定独立目录。Nsight 入口为 `bash benchmarks/run_suite.sh nsys` 和 `bash benchmarks/run_suite.sh ncu`。

## 核心代码导读

从[副本替换算例](docs/ARCHITECTURE.md#从一次副本替换读懂主路径)开始。下列核心文件合计约 2,200 行。第一次阅读可先看 NumPy 搜索，再按需对照 C++ 内核。

| 顺序 | 阅读入口 | 需要解释的问题 |
| --- | --- | --- |
| 第一天 · 放置 | [planner.py](ReplicaPace/planner.py) 的 `rank_load`、`plan_cost_aware_redundant`、`_diff_tasks`，以及 [C++ 搜索](csrc/planner.cpp) | 复制一次带来多少降峰收益？哪些候选可以提前排除？ |
| 第一天 · 一致性 | [controller.py](ReplicaPace/controller.py) 的 `on_step`、`_apply_round`、`_begin_copy`、`_commit`、`_disable` | 为什么先撤销再复制？慢 Rank 和中途失败分别怎样处理？ |
| 第二天 · 数据路径 | [p2p.py](ReplicaPace/p2p.py)、[p2p_swapper.cu](csrc/p2p_swapper.cu)、[moe_layer.py](ReplicaPace/moe_layer.py)、[indexed_swiglu.cu](csrc/indexed_swiglu.cu) | IPC 基址、槽位偏移、跨流依赖和固定地址如何配合？ |
| 第二天 · 策略 | [policy.py](ReplicaPace/policy.py) 的 `AdaptiveLoadDetector`、`CopyFeedback`、`adaptive_copy_budget` | 何时需要重排？遇到推理延迟上升时如何限速？ |

用 [Gloo 故障注入测试](tests/test_versioned_controller.py) 追踪延迟、部分发布和全组回退，用 [CUDA 测试](tests/test_cuda_transport.py) 核对事件顺序和地址稳定性。[四组消融](docs/BENCHMARK.md#渐进提交与竞争感知调度) 分别考察渐进提交和延迟反馈。

## 许可证与对照

项目附有 [DeepSeek EPLB](ReplicaPace/eplb_official.py) 全量重排对照及其[许可证](ReplicaPace/EPLB_LICENSE)。`cost` 使用成本感知搜索，`live` 系列表示在线迁移策略。
