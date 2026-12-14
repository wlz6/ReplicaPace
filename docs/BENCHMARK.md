# Benchmark

## 比较口径

`legacy` 使用仓库中的增量 Planner 对照。DeepSeek 对照直接调用 `rebalance_experts`。比较使用相同物理槽容量、初始基础布局、逻辑 token 序列和固定检测参数。DeepSeek 可以重排基础槽。全量重排的迁移计数包括本地和跨 Rank 权重拷贝，报告同时提供跨 Rank 字节数。

`live` 表示 ReplicaPace 当前完整策略，组合成本感知 Planner、自适应热点检测与复制调度、异步 CUDA IPC 权重迁移和原位路由提交。`live-legacy` 只替换为 `legacy` Planner，`live-fixed-schedule` 和 `live-fixed-detection` 分别关闭对应自适应组件，用于隔离端到端收益。

`benchmarks.replay` 只计算布局和权重槽差异，在每次规划后立即切换布局。它测量 CPU 规划时长、估计的 Max/Mean 和需要写入的权重槽。恢复判据为切换后连续四步 Max/Mean ≤ 1.30，错过下一次切换记为未恢复。延迟、显存和带宽需由执行 Benchmark 测量。

## ReplicaPace 验证入口

| 路径 | 验证内容 | 本机结果 |
| --- | --- | --- |
| `PYTHON=python bash benchmarks/run_suite.sh cpu` | 放置、策略、Gloo 版本协议、确定性重放、真实 token 分发 | 24 项放置、10 项策略、11 项版本协议测试通过。495 组重放通过，Gloo EP=2/4/8 每组 3 策略 × 24 步全部校验 |
| `EP_SIZE=1 PYTHON=python bash benchmarks/run_suite.sh gpu` | 固定地址 MoE、控制器、CUDA 扩展、单卡 NCCL | RTX 4060 Laptop 上 18 项 MoE、11 项控制器和 9 项单卡扩展测试通过。跨进程 IPC 测试跳过。扩展至 10 策略的 NCCL 短测每策略 32 步全部校验 |

本机环境为 Python 3.11.15、PyTorch 2.13.0+cu130、NumPy 2.4.6。原始输出位于本地 `results/perf/`。EP=1 无跨设备复制，主要验证调用链。下列性能表各自标注实测平台，跨环境的耗时不直接比较。

## 规划与算子微基准

**成本感知搜索**。单线程 CPU，40 层、256 专家、EP=8，每 Rank 有 4 个冗余槽。Zipf 与突发流量各用三个种子。每个实现共记录 72 次规划，表中为所有调用的分位数。参考实现为逐 Rank 枚举的成本感知搜索，区别于 `legacy` 对照。

| 搜索实现 | P50 ms | P95 ms | P99 ms | 写入槽 | 平均 Max/Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| 逐 Rank NumPy | 42.67 | 319.46 | 334.57 | 14,198 | 2.663 |
| 批量 NumPy | 25.13 | 178.15 | 196.18 | 14,198 | 2.663 |
| C++ | 3.85 | 13.56 | 16.22 | 14,198 | 2.663 |

逐步负载、每次布局摘要和复制量一致。原始输出为 `results/perf/{before,numpy,native}-40.json`。本机的 72 次调用只覆盖两个流量模式，P99 受最慢几次调用影响。规划在后台运行，规划耗时和端到端单步延迟分别统计。

**单卡 SwiGLU**。RTX 4060 Laptop，固定 16 个专家。同一份输入、权重和槽号分别使用逐 token 展开权重、设备指针列表两种方式，先核对输出，再交替计时。每轮使用 CUDA Event 计时 12 次 Graph 重放，取 6 轮的中位数。新增显存取预热后一次 eager 前向期间 PyTorch 分配峰值相对起点的增量，包含输出，排除已有权重、输入及 Graph 私有池。

| H / M | 精度 | token | 展开权重 ms | 指针列表 ms | 展开权重 MiB | 指针列表 MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 256 / 256 | FP32 | 32 | 0.135 | 0.049 | 24.09 | 0.13 |
| 1024 / 512 | FP32 | 128 | 8.731 | 2.823 | 768.75 | 1.26 |
| 2048 / 512 | BF16 | 256 | 16.997 | 5.945 | 1,537.25 | 1.76 |

三种尺寸各测 32、128、256 个 token，9 组加速比中位数为 3.09×。1024 / 512 的 256 token 组中，展开权重路径各轮均值在 16.7–126.8 ms 间波动。完整样本见本地 `results/perf/swiglu-paired.json`。计时不含路由、跨卡通信和迁移。当前实现在 Kaggle 双 T4 上的端到端结果见[当前内核复测](#2026-12-14-当前内核复测)。

```bash
python -m benchmarks.replay --ep-sizes 8 --layers 40 --experts 256 --tokens 128 \
  --redundant 4 --steps 96 --shift-at 32 --period 32 --seeds 17 31 47 \
  --patterns zipf burst --policies legacy deepseek cost --out results/planner_40.json
python -m benchmarks.bench_swiglu --out results/swiglu.json
```

## CPU 放置重放

Python 3.12.16、PyTorch 2.10.0 CPU、NumPy 2.2.6、单线程。4 层、32 个逻辑专家、每 Rank 两个冗余槽、每 Rank 每步 32 个 token。EP=2/4/8，稳定、Zipf、突发、周期和渐进漂移五种流量，种子 17、31、47。11 个策略共 495 次运行，每组重复核对布局摘要与每步负载。

| 策略 | 写入槽 | 平均 Max/Mean | 最后四分之一步平均 Max/Mean | 规划中位数 ms | 恢复阶段 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 静态 | 0 | 2.425 | 2.449 | — | 0/63 |
| `legacy` Planner | 5,674 | 1.544 | 1.587 | 1.40 | 18/63 |
| DeepSeek EPLB | 22,796 | 1.365 | 1.362 | 3.86 | 36/63 |
| 增量 Planner | 3,529 | 1.517 | 1.534 | 3.16 | 17/63 |
| 去掉收益阈值 | 3,531 | 1.517 | 1.534 | 3.29 | 17/63 |
| 去掉迁移惩罚 | 3,699 | 1.516 | 1.532 | 3.22 | 17/63 |
| 去掉复制预算 | 3,563 | 1.506 | 1.531 | 2.71 | 18/63 |
| 增量与自适应检测 | 4,966 | 1.421 | 1.385 | 3.16 | 46/63 |
| 自适应检测去掉快慢 EMA 混合 | 4,352 | 1.483 | 1.484 | 3.40 | 18/63 |
| 自适应检测去掉滞回 | 4,641 | 1.424 | 1.390 | 3.85 | 40/63 |
| 自适应检测改用固定冷却 | 4,126 | 1.451 | 1.435 | 2.26 | 39/63 |

自适应检测在恢复成功的阶段中，恢复步数的中位值为 8。`legacy` 和固定检测的增量 Planner 均为 16。三者达到目标的阶段数不同，端到端迁移恢复仍需要 GPU 实测。自适应检查仍使用固定控制消息节拍。固定与自适应复制调度的端到端消融由多 GPU Benchmark 运行。

40 层补充对照使用 256 专家、EP=8、每 Rank 四个冗余槽、每 Rank 每步 128 token、96 步，同样三个种子及 Zipf/突发两种流量。

| 策略 | 写入槽 | 平均 Max/Mean | 最后四分之一平均 Max/Mean | 规划中位数 ms | 恢复阶段 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `legacy` Planner | 26,841 | 2.575 | 2.015 | 60.08 | 0/6 |
| DeepSeek EPLB | 161,075 | 1.613 | 1.168 | 108.42 | 6/6 |
| 增量 Planner | 14,198 | 2.663 | 1.903 | 78.00 | 0/6 |

40 层增量 Planner 减少 47.1% 的权重槽写入，规划耗时上升，整段流量平均失衡度略高于 `legacy`。`legacy` Planner 的热点切换为 984 个写入槽，DeepSeek 为 11,520 个。

## 实际 token dispatch/combine

各 Rank 按全局布局分配 token，使用 PyTorch `all_to_all_single` 发送激活和槽位，执行 SwiGLU，再用 all-to-all 返回 token，并恢复发送方顺序。验证逐 token 计算和复制后的槽位数据。Gloo 使用 CPU 张量，NCCL 使用 GPU 张量。`legacy`、`deepseek` 和 `cost` 通过同样的同步权重交换应用放置。`live` 系列通过 CUDA IPC 异步复制，可以独立关闭自适应调度或检测。

每步耗时取所有 Rank 中的最大值。CPU 小规模用例为 24 步、两层、16 专家、每 Rank 每步 8 token，全部推理步经参考计算验证。以下为本地 Gloo 延迟，包含 CPU 调度与通信开销。

| EP | 策略 | P50 ms | P95 ms | P99 ms | 权重写入字节 | Max/Mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | `legacy` | 10.17 | 13.13 | 15.04 | 73,728 | 1.466 |
| 2 | DeepSeek | 9.40 | 12.24 | 13.13 | 393,216 | 1.359 |
| 2 | 增量 | 9.85 | 13.80 | 14.21 | 61,440 | 1.466 |
| 4 | `legacy` | 26.44 | 42.46 | 44.50 | 331,776 | 1.919 |
| 4 | DeepSeek | 25.26 | 39.79 | 50.60 | 1,253,376 | 1.805 |
| 4 | 增量 | 23.46 | 35.99 | 46.03 | 282,624 | 1.904 |
| 8 | `legacy` | 64.36 | 108.25 | 116.03 | 761,856 | 2.466 |
| 8 | DeepSeek | 60.33 | 69.79 | 80.82 | 1,708,032 | 2.174 |
| 8 | 增量 | 75.45 | 117.10 | 123.46 | 516,096 | 2.490 |

EP=2 的 1,024 步周期流量试验每个策略校验 65 步并检查全部 token 守恒。`legacy`、DeepSeek、增量策略的 P99 分别为 23.55、18.56、31.30 ms。相同 CPU Benchmark 下，P99 呈现回退。

## 单卡 CUDA

RTX 4060 Laptop 8 GiB，计算能力 8.9。`legacy` 及当前版本的 17 项 CUDA Graph 测试通过。七项单卡原生 CUDA 检查通过，包括拷贝后的原位提交、地址保持、旧读者与传输流排序、计时 Event、GPU 统计快照和关闭。真实跨进程 IPC 在本机失败，独立 CUDA Runtime 测试返回 `400 invalid resource handle`。

NCCL EP=1 的七个策略各完成 32 步和 32 次正确性验证。在 256 MiB 的 PyTorch 分配上限下，显存分配峰值约 8.65 MiB，`live` 路径 P50/P95/P99 为 3.21/9.62/14.25 ms。EP=1 没有权重迁移压力，Graph 指标在 eager harness 为 `null`。原生 Graph 测试一次捕获后完成原位切换，重捕获次数为零。

- Nsight Systems 2023.4.4 使用 PyTorch 2.6 CUDA 12.4 生成单卡报告，包含 64 个 dispatch/compute/combine 和统计规划 NVTX 区间，区间时长中位数分别为 7.04 ms 与 0.54 ms。当前捕获没有 CUDA kernel 表。CUDA 13.0 环境的采集器报告未知 CUDA runtime API 索引。
- Nsight Compute 2024.1.1 采集 12 次单卡 MoE GEMV kernel，持续 3.14–3.52 µs，DRAM 吞吐为理论持续峰值的 5.89%–17.16%。包含多次 replay 的耗时排除在普通推理延迟表之外。

## 双卡 CUDA（Kaggle 2× Tesla T4）

两张 Tesla T4 15 GiB（计算能力 7.5），`nvidia-smi topo -m` 为 `PHB`，`can_device_access_peer` 双向可用，Python 3.13.16、PyTorch 2.11.0+cu130、CUDA 13.0、NCCL 2.28.9（运行时库 2.32.3），`bfloat16`/`float16`/`float32` `torch.bmm` 探测均通过。

- 单元测试全部通过：`test_moe_layer` 17/17、`test_controller` 11/11、`test_cuda_transport`（`REPLICAPACE_TEST_CUDA_IPC=1`，含跨进程偏移 `test_ipc_offsets_across_real_processes`）8/8、`test_p2p` 14/14、`test_p2p --rotate-device`（Rank 与设备反序映射）14/14。
- P2P 带宽教程（`tutorials/03_p2p_bandwidth.py`，6.29 MB/槽，`PHB`）：2/2 Rank 拉取逐位一致；1 槽 `1.736 ms`（`3.6 GB/s`），4 连续槽 `6.892 ms`（`3.7 GB/s`），40 分散槽 `68.416 ms`（`3.7 GB/s`）；`commit_routing_table` 延迟 `40.3 µs`；并发 252 MB 拉取期间单步计算由 `15.671 ms` 增至 `57.495 ms`（`3.67×`）。

### 2026-12-14 当前内核复测

测试基于当前工作树的源码快照。两张 Tesla T4 各 15 GiB，计算能力 7.5，`nvidia-smi topo -m` 为 `PHB`，双向 `can_device_access_peer` 可用。运行环境为 Python 3.13.16、PyTorch 2.11.0+cu130、CUDA 13.0、NCCL 编译版本 2.28.9、运行时 2.32.3+cuda12.9。

构建后 18 项 MoE、11 项控制器和 10 项 CUDA transport 测试通过。跨进程 IPC 与 CUDA 双向 P2P 测试均为 14/14，Rank 与设备顺序映射通过。P2P 读数与对应历史实例一致，1 槽 `1.753 ms`（`3.6 GB/s`），4 连续槽 `6.828 ms`（`3.7 GB/s`），40 分散槽 `68.338 ms`（`3.7 GB/s`），路由表提交 `34.3 µs`。252 MB 迁移期间计算单步为独立运行的 `0.98×`。

标准组使用 4 层、32 专家、每 Rank 2 个冗余槽、每 Rank 每步 32 token、`hidden=256`、`intermediate=256`、`float32`、128 步。`burst` 和 `periodic` 流量各用种子 17、31，共 28 组运行。

| 策略 | P50 ms | P95 ms | P99 ms | token/s | 总写入 MB | 跨卡 MB | 平均 Max/Mean | 最后四分之一 Max/Mean | 峰值显存 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `legacy` | 6.13 | 9.83 | 11.76 | 10,033 | 26.0 | 26.0 | 1.343 | 1.297 | 68.9 |
| `deepseek` | 6.23 | 10.30 | 13.01 | 9,790 | 136.8 | 68.0 | 1.199 | 1.128 | 146.2 |
| `cost` | 6.07 | 9.40 | 10.73 | 10,249 | 18.1 | 18.1 | 1.337 | 1.298 | 66.7 |
| `live` | 5.04 | 10.15 | 13.55 | 10,957 | 14.9 | 14.9 | 1.366 | 1.302 | 62.7 |
| `live-legacy` | 4.53 | 10.60 | 15.30 | 11,501 | 20.1 | 20.1 | 1.425 | 1.326 | 62.7 |
| `live-fixed-schedule` | 4.81 | 7.84 | 9.72 | 11,800 | 14.9 | 14.9 | 1.366 | 1.302 | 62.7 |
| `live-fixed-detection` | 4.54 | 9.20 | 16.52 | 11,835 | 17.7 | 17.7 | 1.411 | 1.339 | 62.7 |

`live` 相对 `legacy` 的 P50 降低 17.8%、吞吐提高 9.2%、总写入降低 42.4%、峰值显存降低 9.1%，P99 上升 15.2%。相对 `deepseek`，`live` 的 P50 降低 19.1%、吞吐提高 11.9%、总写入降低 89.1%、峰值显存降低 57.1%，P99 上升 4.1%。

6 MiB/槽压力组使用 8 层、32 专家、每 Rank 2 个冗余槽、每 Rank 每步 64 token、`hidden=1024`、`intermediate=512`、`float32`、128 步。`burst` 和 `periodic` 流量各用种子 17，共 14 组运行。

| 策略 | P50 ms | P95 ms | P99 ms | token/s | 总写入 MB | 跨卡 MB | 平均 Max/Mean | 最后四分之一 Max/Mean | 峰值显存 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `legacy` | 17.63 | 24.84 | 31.77 | 6,833 | 449.8 | 449.8 | 1.324 | 1.289 | 950.4 |
| `deepseek` | 16.24 | 21.16 | 43.39 | 7,188 | 1,830.8 | 918.6 | 1.169 | 1.119 | 2,144.4 |
| `cost` | 17.89 | 22.91 | 29.91 | 6,891 | 330.3 | 330.3 | 1.309 | 1.270 | 950.4 |
| `live` | 18.19 | 21.70 | 30.87 | 6,894 | 248.5 | 248.5 | 1.364 | 1.278 | 876.5 |
| `live-legacy` | 18.57 | 23.66 | 32.90 | 6,732 | 374.3 | 374.3 | 1.416 | 1.334 | 876.5 |
| `live-fixed-schedule` | 17.93 | 22.67 | 24.07 | 7,007 | 248.5 | 248.5 | 1.341 | 1.278 | 876.5 |
| `live-fixed-detection` | 18.32 | 21.60 | 27.11 | 6,930 | 235.9 | 235.9 | 1.379 | 1.250 | 876.5 |

压力组中，`live` 相对 `legacy` 的 P99 降低 2.8%、总写入降低 44.8%、峰值显存降低 7.8%，吞吐提高 0.9%，P50 上升 3.2%。相对 `deepseek`，P99 降低 28.9%、总写入降低 86.4%、峰值显存降低 59.1%，P50 上升 12.0%，吞吐下降 4.1%。

固定形状 Graph 使用 8 层、64 专家、64 token、`hidden=1024`、`moe_inter=512`、`bfloat16`、160 步，步 60 切换热点。全部策略错误副本槽为 0。

| 策略 | P50 ms | P95 ms | P99 ms | 最慢单步 ms | 提交次数 | Graph 重捕获 | 最后 100 步 Max/Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static` | 30.507 | 30.736 | 30.813 | 30.856 | 0 | 0 | 1.261 |
| `stw` | 30.682 | 32.225 | 43.820 | 48.728 | 6 | 12 | 1.119 |
| `stw_inplace` | 30.676 | 30.970 | 38.625 | 43.921 | 6 | 0 | 1.119 |
| `live-legacy` | 30.643 | 30.894 | 35.038 | 44.792 | 4 | 0 | 1.169 |
| `live` | 30.798 | 31.674 | 36.444 | 38.346 | 7 | 0 | 1.072 |

`live` 的最后 100 步 Max/Mean 比 `static` 低 15.0%，但 P99 高 18.3%。`live` 和 `live-legacy` 均原位提交，不需要重捕获。

```bash
torchrun --standalone --nproc-per-node=2 -m benchmarks.run_moe --backend nccl \
  --policies legacy deepseek cost live live-legacy live-fixed-schedule live-fixed-detection \
  --patterns burst periodic --seeds 17 31 --layers 4 --experts 32 --redundant 2 \
  --tokens 32 --steps 128 --hidden 256 --intermediate 256 --shift-at 48 --period 24 \
  --warmup-steps 16 --threads 2 --verify-every 32 --max-copy-slots 16 \
  --out results/moe-standard.json
torchrun --standalone --nproc-per-node=2 -m benchmarks.run_moe --backend nccl \
  --policies legacy deepseek cost live live-legacy live-fixed-schedule live-fixed-detection \
  --patterns burst periodic --seeds 17 --layers 8 --experts 32 --redundant 2 \
  --tokens 64 --steps 128 --hidden 1024 --intermediate 512 --shift-at 48 --period 24 \
  --warmup-steps 16 --threads 2 --verify-every 64 --max-copy-slots 32 \
  --out results/moe-heavy.json
torchrun --standalone --nproc-per-node=2 benchmarks/run_synthetic_8gpu.py \
  --layers 8 --steps 160 --shift-at 60 --drift 32 --tokens 64 --warmup 10 \
  --check-every 4 --live-planner cost-aware --live-adaptive-detection \
  --live-adaptive-schedule --live-copy-budget 32 --threshold 1.25 \
  --policies static,stw,stw_inplace,live-legacy,live --out results/graph.json
```

原始汇总为 `results/kaggle-t4x2-20261214/results/kaggle-t4x2-20261214/summary.json`，环境、步骤状态和各组日志位于同一目录。

以下为历史矩阵与渐进提交对照。

三张 NCCL 表的延迟分位数先取每一步所有 Rank 的最大值，再合并同组全部运行的单步样本。总写入包含本地复制。同步策略的带宽按全组跨卡字节除以同步交换墙钟时间，异步策略按每个 Rank 的跨卡字节与 CUDA Event 耗时计算，两者的分母不同。固定形状 Graph 计数单列。

### 标准 EP=2 NCCL 矩阵

4 层、32 专家、每 Rank 2 个冗余槽、每 Rank 每步 32 token、`hidden=256`、`intermediate=256`、`float32`、128 步，5 种流量与 3 个种子共 105 组运行（每策略 75 次数值校验全过）。

| 策略 | P50 ms | P95 ms | P99 ms | 最慢单步 ms | 平均 Max/Mean | 最后四分之一 Max/Mean | 恢复阶段 (中位步) | 总写入 MB | 跨卡 MB | 同步 GB/s | IPC GB/s | 峰值显存 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `legacy` | 6.93 | 10.70 | 13.05 | 91.27 | 1.300 | 1.320 | 14/21 (16.0) | 361.0 | 361.0 | 3.20 | — | 110.6 |
| `deepseek` | 6.82 | 10.75 | 16.01 | 25.23 | 1.179 | 1.173 | 18/21 (0.0) | 1,767.9 | 876.1 | 6.23 | — | 176.3 |
| `cost` | 7.06 | 11.22 | 14.74 | 19.78 | 1.291 | 1.308 | 10/21 (14.5) | 286.3 | 286.3 | 3.35 | — | 110.6 |
| `live` | 5.67 | 11.01 | 20.12 | 34.12 | 1.319 | 1.317 | 15/21 (13.0) | 298.8 | 298.8 | — | 5.60 | 110.6 |
| `live-legacy` | 5.21 | 11.18 | 17.01 | 25.96 | 1.347 | 1.342 | 4/21 (21.0) | 232.0 | 232.0 | — | 5.34 | 110.6 |
| `live-fixed-schedule` | 5.54 | 10.09 | 16.71 | 19.22 | 1.319 | 1.317 | 15/21 (13.0) | 306.7 | 306.7 | — | 5.57 | 110.6 |
| `live-fixed-detection` | 5.24 | 9.84 | 16.89 | 21.77 | 1.328 | 1.309 | 5/21 (17.0) | 192.7 | 192.7 | — | 5.30 | 110.6 |

### 6 MiB/槽迁移压力 EP=2 矩阵

8 层、32 专家、每 Rank 2 个冗余槽、每 Rank 每步 64 token、`hidden=1024`、`intermediate=512`（单槽 6 MiB）、`burst` 与 `periodic` × 3 种子共 42 组运行（每策略 12 次数值校验全过）。`live` 较 `legacy` 减少 **46.2%** 迁移字节，较 `deepseek` 减少 **90.5%**。峰值显存与 `legacy` 相同，比 `deepseek` 低 `988.8 MiB`。

| 策略 | P50 ms | P95 ms | P99 ms | 最慢单步 ms | 平均 Max/Mean | 最后四分之一 Max/Mean | 恢复阶段 (中位步) | 总写入 MB | 跨卡 MB | 同步 GB/s | IPC GB/s | 峰值显存 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `legacy` | 42.73 | 57.23 | 70.37 | 137.94 | 1.349 | 1.336 | 14/18 (16.0) | 3,353.3 | 3,353.3 | 6.23 | — | 1,626.1 |
| `deepseek` | 39.23 | 54.76 | 86.21 | 179.40 | 1.162 | 1.121 | 18/18 (0.0) | 19,069.4 | 9,298.8 | 7.92 | — | 2,614.9 |
| `cost` | 43.05 | 56.46 | 71.45 | 77.78 | 1.322 | 1.300 | 15/18 (16.0) | 2,271.2 | 2,271.2 | 6.58 | — | 1,626.1 |
| `live` | 42.28 | 57.40 | 64.77 | 75.28 | 1.371 | 1.327 | 15/18 (13.0) | 1,805.6 | 1,805.6 | — | 4.79 | 1,626.1 |
| `live-legacy` | 50.84 | 57.83 | 61.44 | 63.14 | 1.461 | 1.440 | 3/18 (33.0) | 2,447.4 | 2,447.4 | — | 4.53 | 1,626.1 |
| `live-fixed-schedule` | 42.38 | 57.22 | 63.50 | 71.38 | 1.371 | 1.327 | 15/18 (13.0) | 1,805.6 | 1,805.6 | — | 4.76 | 1,626.1 |
| `live-fixed-detection` | 47.61 | 56.70 | 61.06 | 72.55 | 1.408 | 1.318 | 5/18 (17.0) | 1,736.4 | 1,736.4 | — | 4.43 | 1,626.1 |

复现压力组时，每个策略覆盖 6 次运行，共 768 个最慢 Rank 单步样本。

```bash
torchrun --standalone --nproc-per-node=2 -m benchmarks.run_moe --backend nccl \
  --policies legacy deepseek cost live live-legacy live-fixed-schedule live-fixed-detection \
  --patterns burst periodic --seeds 17 31 47 --layers 8 --experts 32 --tokens 64 \
  --hidden 1024 --intermediate 512 --steps 128 --shift-at 48 --period 24 \
  --verify-every 128 --threads 2 --memory-budget-mib 8192 --out results/moe_nccl_ep2_heavy.json
```

### 1,024 步长周期 EP=2 运行

4 层、32 专家、每 Rank 2 个冗余槽、32 token、`hidden=512`、`intermediate=256`、`periodic` 周期 97、种子 17（每策略 17 次数值校验全过）。`live` 在 10/10 阶段全部恢复且总迁移量较 `legacy` 降 **36.7%**、较 `deepseek` 降 **79.3%**。

| 策略 | P50 ms | P95 ms | P99 ms | 最慢单步 ms | 平均 Max/Mean | 最后四分之一 Max/Mean | 恢复阶段 (中位步) | 总写入 MB | 跨卡 MB | 同步 GB/s | IPC GB/s | 峰值显存 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `legacy` | 7.37 | 10.73 | 13.47 | 93.95 | 1.218 | 1.223 | 10/10 (15.0) | 124.3 | 124.3 | 1.13 | — | 212.9 |
| `deepseek` | 7.40 | 11.04 | 14.06 | 21.89 | 1.127 | 1.124 | 10/10 (0.0) | 380.6 | 165.2 | 6.84 | — | 224.6 |
| `cost` | 7.28 | 11.32 | 14.04 | 17.71 | 1.212 | 1.219 | 10/10 (9.0) | 99.1 | 99.1 | 2.93 | — | 212.9 |
| `live` | 5.90 | 10.96 | 15.15 | 20.38 | 1.221 | 1.223 | 10/10 (12.5) | 78.6 | 78.6 | — | 3.93 | 212.9 |
| `live-legacy` | 5.57 | 9.79 | 13.17 | 15.10 | 1.259 | 1.263 | 9/10 (32.0) | 110.1 | 110.1 | — | 3.87 | 212.9 |
| `live-fixed-schedule` | 5.86 | 9.68 | 13.78 | 17.54 | 1.221 | 1.224 | 10/10 (12.5) | 78.6 | 78.6 | — | 4.02 | 212.9 |
| `live-fixed-detection` | 5.40 | 9.77 | 14.29 | 21.73 | 1.241 | 1.248 | 10/10 (18.5) | 100.7 | 100.7 | — | 4.27 | 212.9 |

### 双卡固定形状 CUDA Graph

8 层、64 专家（每 Rank 32 基础 + 4 冗余槽）、`hidden=1024`、`moe_inter=512`、64 token、`bfloat16`、200 步（步 60 切换热点）。全部策略副本标签校验 `bad = 0`。`stw` 因重捕获出现 11 次图重建（每 Rank 5 或 6 次，每次 5.93–8.09 ms），`stw_inplace`、`live-legacy` 与 `live` 均保持零重捕获；`live` 提交迁移量较 `live-legacy` 降低 **14.8%**。

| 策略 | P50 ms | P95 ms | P99 ms | 最慢单步 ms | 最后 100 步 Max/Mean | 提交次数 | 重捕获总数 | 异步提交 MB | 峰值显存 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static` | 15.954 | 16.138 | 17.355 | 17.468 | 1.310 | 0 | 0 | 0.0 | 880.7 |
| `stw` | 16.081 | 16.262 | 25.027 | 27.014 | 1.143 | 6 | 11 | — | 1,081.3 |
| `stw_inplace` | 16.088 | 16.253 | 18.744 | 20.990 | 1.143 | 6 | 0 | — | 896.9 |
| `live-legacy` | 16.127 | 16.283 | 17.786 | 20.695 | 1.189 | 5 | 0 | 107.0 | 905.1 |
| `live` | 16.137 | 16.409 | 18.362 | 20.082 | 1.165 | 5 | 0 | 91.2 | 913.2 |

历史固定形状试验检查路由指向的权重标签。现行入口还核对最终路由与全局可用布局的一致性，记录每个策略下各 Rank 的峰值分配显存和结束时可用显存。同步策略在全局布局改变时统一提交，撤销副本的 Rank 即使没有本地复制任务也会更新路由。Max/Mean 使用本步推理前的可路由布局，按 EMA 估计。

```bash
torchrun --standalone --nproc-per-node=2 -m benchmarks.run_synthetic_8gpu \
  --layers 8 --hidden 1024 --tokens 64 --steps 200 --shift-at 60 --drift 16 \
  --policies static,stw,stw_inplace,live-legacy,live --live-planner cost-aware \
  --live-adaptive-detection --live-adaptive-schedule --out results/graph_ep2.json
```

## 渐进提交与竞争感知调度

四组对照使用同一份 ReplicaPace 的 Planner、热点检测、控制节拍、初始布局和流量种子。`live` 保留整份计划提交与自适应预算。`live-progressive` 仅启用渐进提交，`live-feedback` 仅启用延迟反馈，`live-both` 同时启用两项。当前源码的渐进模式使用流水复制和位图确认。`legacy` Planner 对照另见前文。

NCCL eager 基准执行真实的 token dispatch、SwiGLU 和 combine。逐步延迟取最慢 Rank，吞吐按所有 Rank 的输入 token 除以这些步的总耗时。计时不含流量生成和参考结果校验。P99、吞吐和表中的迁移量取各次试验指标的中位数。恢复要求切换后连续四步的层平均 Max/Mean 不超过 1.30，计到这四步中的第一步，错过下一次切换记为未恢复。副本启用延迟从计划通过全员确认到新路由提交，以新启用或替换的副本槽为样本。`first_activation_steps` 另记每份计划的首批副本启用时间。毫秒口径扣除计划确认前的时间，累加两个事件间的最慢 Rank 单步耗时。

复现实验需要支持双向 P2P 的两张 CUDA 设备。标准组为 4 层、32 token/Rank、0.75 MiB/槽，分别运行突发与周期切换。压力组改为 8 层、64 token/Rank、6 MiB/槽，运行突发切换。两组均为 192 步、步 64 首次切换、种子 17/31/47。

```bash
modes=(live live-progressive live-feedback live-both)
torchrun --standalone --nproc-per-node=2 -m benchmarks.run_moe --backend nccl \
  --policies "${modes[@]}" --layers 4 --experts 32 --redundant 2 --tokens 32 \
  --steps 192 --shift-at 64 --period 64 --warmup-steps 16 --patterns burst periodic \
  --seeds 17 31 47 --threads 2 --max-copy-slots 16 --verify-every 32 \
  --out results/pipeline/t4x2/eager-standard.json
torchrun --standalone --nproc-per-node=2 -m benchmarks.run_moe --backend nccl \
  --policies "${modes[@]}" --layers 8 --experts 32 --redundant 2 --tokens 64 \
  --steps 192 --shift-at 64 --period 64 --warmup-steps 16 --patterns burst \
  --hidden 1024 --intermediate 512 --seeds 17 31 47 --threads 2 --max-copy-slots 32 \
  --verify-every 48 --out results/pipeline/t4x2/eager-heavy.json
torchrun --standalone --nproc-per-node=2 benchmarks/run_synthetic_8gpu.py \
  --layers 8 --steps 200 --shift-at 60 --drift 32 --tokens 32 --warmup 16 \
  --check-every 4 --live-planner cost-aware --live-adaptive-detection --live-adaptive-schedule \
  --live-copy-budget 32 --threshold 1.25 --policies live,live-progressive,live-feedback,live-both \
  --out results/pipeline/t4x2/graph.json
```

固定形状 Graph 基准使用同一控制器和权重传输，为每个 Rank 记录捕获次数与副本标签校验结果。该基准用本地计算重放固定形状输入，真实 token 通信的延迟和吞吐以 eager 基准为准。

### 流水版双 T4 实测

Gloo EP=2 控制面试验使用两层、每 Rank 每批最多一个槽、每四步确认，权重在 CPU 共享内存中实际复制。串行版与流水版均在第 9 步确认计划。串行版在第 13、17 步各发布一层，流水版在第 13 步一起发布两层。首批副本延迟均为 4 步，最后一层的启用延迟从 8 步降为 4 步。这个试验只比较确认轮次。

本地回归覆盖 34 层跨位图字段、不同 Rank 完成进度的交集、上一层提交时下一批仍在途、后续复制失败后回退 Pinned-Base、只有一个 Rank 有复制任务时各 Rank 计划摘要一致，以及在同一个原生 CUDA Graph 中批量发布非相邻的路由行。495 次 CPU 布局重放与串行版本一致。EP=1 的四组 NCCL 冒烟测试通过。

双 T4 固定形状 Graph 试验中，四组都达到零重捕获、零错误副本槽。按发布轮次计数，整份提交与仅反馈各发布 6 次，流水渐进发布 8 次，流水渐进加反馈发布 7 次。串行渐进与串行渐进加反馈均为 18 次。

双向 P2P 的 Tesla T4 15 GiB，`PHB` 拓扑，PyTorch 2.11.0+cu130，NCCL 运行时 2.32.3。标准组每种模式 6 次，压力组每种模式 3 次。表中各列取各次试验指标的中位数，恢复步数和恢复耗时按恢复成功的切换阶段统计。

| 负载 | 模式 | P99 ms | token/s | 迁移 MiB | 恢复阶段 | 恢复步数 / ms | 首批启用步数 / ms | 副本启用步数 / ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 标准 | 整份 | 17.24 | 10,724 | 18.75 | 12/12 | 18.5 / 128 | 4 / 20.40 | 4 / 20.05 |
| 标准 | 流水渐进 | 17.21 | 10,370 | 18.75 | 12/12 | 17 / 120 | 4 / 19.93 | 4 / 20.38 |
| 标准 | 反馈 | 13.96 | 10,899 | 18.75 | 12/12 | 18.5 / 118 | 4 / 23.23 | 4 / 23.86 |
| 标准 | 流水渐进与反馈 | 15.68 | 10,373 | 18.75 | 12/12 | 20 / 126 | 4 / 21.25 | 4 / 22.42 |
| 6 MiB/槽 | 整份 | 58.63 | 2,860 | 264 | 6/6 | 17 / 917 | 4 / 214.63 | 4 / 218.41 |
| 6 MiB/槽 | 流水渐进 | 59.08 | 2,856 | 264 | 6/6 | 17 / 906 | 4 / 214.86 | 4 / 219.06 |
| 6 MiB/槽 | 反馈 | 59.27 | 2,862 | 264 | 6/6 | 17 / 904 | 4 / 214.36 | 4 / 220.05 |
| 6 MiB/槽 | 流水渐进与反馈 | 60.13 | 2,850 | 264 | 6/6 | 17 / 911 | 4 / 215.51 | 4 / 218.13 |

与串行渐进的历史结果相比，标准组恢复中位数从 27 步降至 17 步，压力组从 33 步降至 17 步。标准组的 12 个切换阶段中有 11 个不慢于对应串行试验。压力组 6 个阶段从 21–41 步降至 13–21 步。首批启用和按副本加权的启用延迟中位数均为 4 步，与整份提交相同。

压力组四种模式的恢复步数相同，这是四步确认周期和现有负载恢复窗口的下限，不是流水提交的独立收益。标准组流水渐进的 P99 中位数与整份提交接近，范围为 12.37–18.67 ms 对 12.69–18.97 ms。压力组范围为 54.36–64.48 ms 对 57.56–61.51 ms。P99 与吞吐在逐种子比较中都有升有降。标准组仅反馈的 P99 中位数最低，压力组流水渐进加反馈的 P99 中位数最高。启用反馈后标准组累计暂停 10 和 22 个 Rank 步，压力组没有触发暂停。

四组共完成 36 次 NCCL eager 试验和 228 次参考推理步校验。双卡构建、8 项 CUDA 传输检查、跨设备 CUDA IPC 的顺序和反序 Rank 映射均通过。测试运行的时间线见 `results/pipeline/t4x2/suite.json`。

### 串行渐进提交的历史双 T4 对照

双向 P2P 的 Tesla T4 15 GiB，`PHB` 拓扑，PyTorch 2.11.0+cu130，NCCL 运行时 2.32.3。标准组每种模式 6 次，压力组每种模式 3 次。表中恢复耗时为恢复成功阶段的中位数。副本启用耗时先在各次试验取中位数，再跨试验取中位数。

| 负载 | 模式 | P99 ms | token/s | 迁移 MiB | 恢复阶段 | 恢复步数 / ms | 首批启用步数 / ms | 副本启用步数 / ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 标准 | 整份 | 16.36 | 10,238 | 18.75 | 12/12 | 17 / 115 | 4 / 22.13 | 4 / 21.95 |
| 标准 | 渐进 | 18.46 | 9,749 | 18.75 | 12/12 | 27 / 173 | 4 / 21.87 | 8 / 41.70 |
| 标准 | 反馈 | 16.29 | 10,617 | 18.75 | 12/12 | 19 / 121 | 5 / 27.89 | 6 / 33.87 |
| 标准 | 渐进与反馈 | 18.08 | 10,160 | 18.75 | 12/12 | 27 / 165 | 4 / 21.63 | 8 / 44.83 |
| 6 MiB/槽 | 整份 | 58.76 | 2,852 | 264 | 6/6 | 17 / 901 | 4 / 215.47 | 4 / 219.47 |
| 6 MiB/槽 | 渐进 | 59.70 | 2,732 | 252 | 6/6 | 33 / 1,668 | 4 / 214.87 | 12 / 654.24 |
| 6 MiB/槽 | 反馈 | 57.76 | 2,852 | 264 | 6/6 | 17 / 912 | 4 / 216.17 | 4 / 218.77 |
| 6 MiB/槽 | 渐进与反馈 | 61.81 | 2,737 | 252 | 6/6 | 33 / 1,667 | 4 / 215.43 | 12 / 655.05 |

每四步进行一次完成确认。整份计划的首批启用中位数已是四步，渐进模式的首层也在四步启用。压力组复制 Event 的 P95 中位数从 7.47 降至 1.76 ms，逐层确认仍延长了后续层的启用时间和负载恢复时间。迁移量从 264 MiB 降至 252 MiB，同时启用副本槽从 44 个降至 42 个，末段 Max/Mean 从 1.174 升至 1.273。

标准组中，反馈模式累计暂停 17 个 Rank 步，渐进与反馈累计暂停 25 个 Rank 步。压力组没有触发暂停。仅反馈的 P99 中位数分别从 16.36 降至 16.29 ms、58.76 降至 57.76 ms。同一流量和种子下有升有降，两组的分位数波动范围均重叠。启用两项后的 P99 中位数在两组都上升。

| 固定形状 Graph 模式 | 提交次数 | 迁移 MiB | 双 Rank 重捕获总数 | 错误副本槽 |
| --- | ---: | ---: | ---: | ---: |
| 整份 | 6 | 288 | 0 | 0 |
| 渐进 | 18 | 318 | 0 | 0 |
| 反馈 | 6 | 288 | 0 | 0 |
| 渐进与反馈 | 18 | 318 | 0 | 0 |

四组共完成 36 次 NCCL eager 试验和 228 次参考推理步校验。双卡构建、8 项 CUDA 传输检查、17 项 Graph 测试及跨设备 CUDA IPC 的顺序和反序 Rank 映射均通过。本地 Gloo EP=2/4/8 与单卡 CUDA 回归通过。跨进程 IPC 在双 T4 验证。

### 小批次上限补测

将复制上限设为每 Rank 每批两个槽，确认间隔设为两步。该配置观察整份计划需要多批复制时，首层是否能提前启用。

首次分配的双 T4 实例未开放 P2P，补测在启动前停止。重新申请的串行补测因持续排队而取消。

```bash
torchrun --standalone --nproc-per-node=2 -m benchmarks.run_moe --backend nccl \
  --policies live live-progressive live-feedback live-both \
  --layers 12 --experts 32 --redundant 2 --tokens 32 --steps 160 --shift-at 48 \
  --period 48 --warmup-steps 16 --patterns burst --seeds 17 31 47 --threads 2 \
  --max-copy-slots 48 --verify-every 40 --check-every 2 --layers-per-step 1 \
  --out results/progressive/t4x2/paced/eager-paced.json
```

## 原始数据与远程实验

原始输出保存在本地 `results/`，由 Git 忽略。下表路径相对 `results/`，未注明子目录的文件位于 `optimization/`。可用 `benchmarks/run_suite.sh cpu` 重建小规模矩阵，`benchmarks.replay --help` 可查看 40 层实验的参数。

```bash
python -m benchmarks.replay --ep-sizes 8 --layers 40 --experts 256 --tokens 128 \
  --redundant 4 --steps 96 --shift-at 32 --period 32 --seeds 17 31 47 \
  --patterns zipf burst --policies legacy deepseek cost \
  --out results/optimization/planner_replay_40layers.json
```

| 文件 | 内容 |
| --- | --- |
| `planner_replay.json`、`planner_replay_40layers.json` | 参数、种子、逐步失衡、迁移字节、规划耗时、布局摘要 |
| `moe_gloo_ep{2,4,8}.json`、`moe_gloo_ep2_long.json` | 各 CPU Rank 时序、正确性检查及集群分位数 |
| `moe_nccl_ep1.json` | 单卡端到端时序及显存峰值 |
| `profile_cu124/moe_ep1.nsys-rep`、`profile/moe_compute_ep1.ncu-rep` | 单卡 CUDA 时间线与 kernel 分析 |
| `kaggle-t4x2-20261214/results/kaggle-t4x2-20261214/` | 当前提交的双 T4 环境、测试日志、标准与 6 MiB/槽 eager 原始时序、CUDA Graph、汇总和步骤状态 |
| `remote/kaggle_t4x2/`（`env_info.json`、`suite_summary.json`、`moe_nccl_ep2*.json`、`graph_ep2.json` 及各测试日志） | Kaggle 2× Tesla T4 环境探测、单/双卡单元测试、P2P 带宽、EP=2 NCCL 矩阵、6 MiB/槽压力、1,024 步长周期及双卡 CUDA Graph 原始数据 |
| `progressive/baseline-cpu/`、`progressive/cpu/` | 改动前后的 CPU 回归。495 次布局重放的逐步结果和计划摘要一致 |
| `progressive/t4x2/` | 串行渐进双 T4 环境、逐 Rank 时序、Graph 计数、构建与 IPC 验证日志及汇总指标 |
| `pipeline/gloo-publication.json`、`pipeline/cpu/` | 流水版确认轮次对照与 CPU 回归 |
| `pipeline/t4x2/` | 流水版双 T4 的逐 Rank 时序、Graph、构建和 IPC 验证日志 |

远程运行使用同一节点、同一 CUDA/NCCL 环境。参考组合为 Python 3.12、PyTorch 2.6.0+cu124、NumPy 2.2.6、CUDA 12.4 Toolkit、兼容的 GCC 与 PyTorch CUDA 缓存分配器。示例使用原生 Linux。可由同一台机器上的虚拟环境为 Baseline 与优化版本分别编译扩展。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu124 'torch==2.6.0+cu124'
.venv/bin/python -m pip install 'numpy==2.2.6' setuptools wheel ninja
.venv/bin/python -m pip install -e . --no-build-isolation

for ep in 2 4 8; do
  EP_SIZE="$ep" PYTHON="$PWD/.venv/bin/python" OUT_DIR="results/remote/ep$ep" \
    bash benchmarks/run_suite.sh gpu --patterns zipf burst periodic drift stable \
      --seeds 17 31 47 --memory-budget-mib 4096
done
```

同机运行 8 卡 Graph 基准时，直接在当前代码库运行 `benchmarks/run_synthetic_8gpu.py`：使用 `--policies static,stw,stw_inplace,live --live-planner legacy` 对照基线放置与传输，再使用 `--policies live --live-planner cost-aware --live-adaptive-detection --live-adaptive-schedule` 测当前方案并逐项关闭自适应选项做消融（在 `benchmarks/run_moe.py` 中对应 `--policies legacy` / `live-legacy` 与 `live` / `live-fixed-schedule` / `live-fixed-detection`），设置相同层数、token 数、热度、阈值、冷却和采样节拍，保留每次 JSON。报告每 Rank 的复制字节、Event 时间、Graph 重捕获和可用显存，按真实设备拓扑解释带宽。EP=4/8 多卡的端到端 P99、NVLink 带宽与长期压力运行尚未验证。
