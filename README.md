# ReplicaPace

ReplicaPace 是单机多 GPU 的 MoE 专家并行负载均衡原型。热点改变时，系统要回答两个问题。复制哪些专家，才值得付出迁移成本？各张卡完成复制的时间不同，怎样让所有 Rank 在同一步切换到安全的路由？

**放置决策**由 [成本感知 Planner](ReplicaPace/planner.py) 完成。每张卡保留不可覆盖的基础槽，只在冗余槽中增加、替换或撤除副本。搜索从当前布局出发，按每层峰值负载与平均负载的比值和新增写入成本打分，保留仍有用的副本位置。

**迁移协议**由 [ReplicaPaceController](ReplicaPace/controller.py) 驱动。所有 Rank 先核对布局版本和全局计划摘要，再统一撤销待覆盖的路由。[传输层](ReplicaPace/p2p.py) 从基础槽异步拉取权重。整份提交等待所有复制结束，渐进提交取各 Rank 已完成层位图的交集。两种模式都在推理流上原位更新路由表，保持 CUDA Graph 引用的地址不变。

## 实验结果

**本机算子与规划测试**　40 层、256 专家、EP=8 的 CPU 重放中，成本感知搜索的规划 P99 从 334.57 ms 降至 16.22 ms，所有布局摘要和 14,198 次槽写入均保持一致。单卡 RTX 4060 Laptop 上，按槽位读取权重的 SwiGLU 在 9 组尺寸下的 CUDA Graph 重放加速比中位数为 3.09×。见[测量方法](docs/BENCHMARK.md#规划与算子微基准)。

**结果汇总**　下表按实际测试环境记录结果。双 T4 的当前按槽读取权重路径与历史逐 token 路径分别列出，不同环境的耗时不做直接比较。

| 环境和对照 | 主要结果 | 代价与边界 |
| --- | --- | --- |
| CPU 放置重放，EP=2/4/8，5 种流量 × 3 个种子 | 相对 `legacy` Planner，写入槽从 5,674 降到 3,529，减少 **37.8%**。平均 Max/Mean 从 1.544 降到 1.517 | 规划中位数从 1.40 增至 3.16 ms。DeepSeek 全量重排的 Max/Mean 更低，为 1.365，写入 22,796 个槽 |
| Kaggle 双 T4，当前按槽读取权重，标准与 6 MiB/槽 | 标准组 `live` P50 为 **5.04 ms**，压力组 P99 为 **30.87 ms**。相对 `legacy` 的总写入量分别减少 **42.4%** 和 **44.8%** | 标准组 P99 为 13.55 ms，比 `legacy` 高 15.2%。压力组 P50 为 18.19 ms，比 `legacy` 高 3.2% |
| Kaggle 双 T4，历史逐 token 路径，EP=2，6 MiB/槽，突发和周期流量 | `live` 相对同步 `legacy` 的总写入量减少 **46.2%**，合并样本 P99 从 70.37 降到 64.77 ms | 同步 `deepseek` 的 P99 为 86.21 ms，峰值显存比 `live` 高 988.8 MiB |
| 同一双 T4，历史逐 token 路径，标准负载，0.75 MiB/槽 | `live` 的 P50 从 `legacy` 的 6.93 降到 5.67 ms | P99 从 13.05 升至 20.12 ms。异步迁移的收益取决于负载 |
| 双 T4，当前固定形状 CUDA Graph | 5 种策略错误副本槽均为 0，`live` 与 `live-legacy` 零重捕获 | `live` P99 为 36.44 ms，比 `static` 高 18.3%。`stw` 发生 12 次重捕获 |

详细参数、历史环境和分组统计见 [Benchmark](docs/BENCHMARK.md)。当前双卡套件完成 18 项 MoE、11 项控制器、10 项 CUDA transport 和两组 14 项 P2P 检查。EP=4/8 跨卡 CUDA IPC 和 NVLink 性能仍待验证。更多边界见 [已知限制](docs/LIMITATIONS.md)。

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
