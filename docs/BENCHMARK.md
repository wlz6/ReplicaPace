# Benchmark

## 比较口径

外部算法对照只使用官方 EPLB，基准策略名为 `deepseek`。实现直接调用
`ReplicaPace/eplb_official.py` 中的 `rebalance_experts`。

项目内部使用以下策略：

- `static`：保持基础专家布局，不做重平衡。
- `cost`：成本感知增量放置，通过同步交换应用权重。
- `live`：成本感知放置、自适应热点检测与复制调度、异步 CUDA IPC 迁移和原位路由提交。
- `live-fixed-schedule`、`live-fixed-detection`：分别关闭自适应复制调度和自适应热点检测。
- `live-progressive`、`live-feedback`、`live-both`：渐进提交与延迟反馈消融。

各组使用相同物理槽容量、初始基础布局、逻辑 token 序列、验证频率和固定检测参数。
官方 EPLB 可以重排基础槽，项目策略保持基础槽固定，只改写冗余槽。

## 验证入口

| 路径 | 验证内容 | 最近结果 |
| --- | --- | --- |
| `PYTHON=python bash benchmarks/run_suite.sh cpu` | 成本感知放置、策略、Gloo 版本协议、确定性重放 | Planner 7/7、策略 10/10、版本协议 11/11 |
| `EP_SIZE=2 PYTHON=python bash benchmarks/run_suite.sh gpu` | 双卡 MoE、控制器、CUDA transport、IPC、NCCL | MoE 18/18、控制器 11/11、transport 10/10、P2P 14/14 |

Kaggle 双 T4 环境为 2×Tesla T4 15 GiB、计算能力 7.5、`PHB` 拓扑、
Python 3.13.16、PyTorch 2.11.0+cu130、CUDA 13.0。双向 CUDA P2P 可用。

## 规划器比较

40 层、256 专家、EP=8，每 Rank 4 个冗余槽。Zipf 与突发流量各用三个种子，
每组记录 72 次规划。`cost` 的 C++ 搜索实现为默认后端。

| 策略 | P50 ms | P95 ms | P99 ms | 写入槽 | 平均 Max/Mean | 最后四分之一 Max/Mean | 恢复阶段 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 官方 EPLB | 3.86 | — | — | 22,796 | 1.365 | 1.362 | 36/63 |
| `cost` | 3.85 | 13.56 | 16.22 | 3,529 | 1.517 | 1.534 | 17/63 |

官方 EPLB 的全量重排获得更低失衡度，但写入槽数是 `cost` 的 6.5 倍。
`cost` 的规划耗时与官方实现接近，搜索结果在 C++ 与 NumPy 后端之间保持一致。

4 层补充对照使用 32 专家、EP=2/4/8、5 种流量和 3 个种子，共 495 次运行。

| 策略 | 写入槽 | 平均 Max/Mean | 最后四分之一 Max/Mean | 规划中位数 ms | 恢复阶段 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `static` | 0 | 2.425 | 2.449 | — | 0/63 |
| 官方 EPLB | 22,796 | 1.365 | 1.362 | 3.86 | 36/63 |
| `cost` | 3,529 | 1.517 | 1.534 | 3.16 | 17/63 |
| `cost` 去掉收益阈值 | 3,531 | 1.517 | 1.534 | 3.29 | 17/63 |
| `cost` 去掉迁移惩罚 | 3,699 | 1.516 | 1.532 | 3.22 | 17/63 |
| `cost` 去掉复制预算 | 3,563 | 1.506 | 1.531 | 2.71 | 18/63 |
| `cost` 加自适应检测 | 4,966 | 1.421 | 1.385 | 3.16 | 46/63 |
| 去掉快慢 EMA 混合 | 4,352 | 1.483 | 1.484 | 3.40 | 18/63 |
| 去掉滞回 | 4,641 | 1.424 | 1.390 | 3.85 | 40/63 |
| 改用固定冷却 | 4,126 | 1.451 | 1.435 | 2.26 | 39/63 |

官方 EPLB 在 CPU 放置重放中达到更低失衡度，`cost` 的主要优势是减少迁移写入。
自适应检测提高恢复阶段覆盖率，代价是写入槽增加。

## 实际 token dispatch/combine

各 Rank 按全局布局分配 token，使用 `all_to_all_single` 发送激活和槽位，
执行 SwiGLU，再通过 all-to-all 返回。Gloo 使用 CPU 张量，NCCL 使用 GPU 张量。
每步耗时取所有 Rank 中的最大值。

| EP | 策略 | P50 ms | P95 ms | P99 ms | 权重写入字节 | Max/Mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 官方 EPLB | 10.17 | 13.13 | 15.04 | 73,728 | 1.466 |
| 2 | `cost` | 9.85 | 13.80 | 14.21 | 61,440 | 1.466 |
| 4 | 官方 EPLB | 26.44 | 42.46 | 44.50 | 331,776 | 1.919 |
| 4 | `cost` | 23.46 | 35.99 | 46.03 | 282,624 | 1.904 |
| 8 | 官方 EPLB | 64.36 | 108.25 | 116.03 | 761,856 | 2.466 |
| 8 | `cost` | 75.45 | 117.10 | 123.46 | 516,096 | 2.490 |

EP=2 的 1,024 步周期流量试验中，官方 EPLB 与 `cost` 的 P99 分别为
18.56 ms 和 31.30 ms。EP=4/8 下 `cost` 的同步调度开销仍然是主要瓶颈。

## Kaggle 双 T4

标准组使用 4 层、32 专家、每 Rank 2 个冗余槽、每 Rank 每步 32 token、
`hidden=256`、`intermediate=256`、`float32`、128 步。
`burst` 和 `periodic` 流量各用种子 17、31。

| 策略 | P50 ms | P95 ms | P99 ms | token/s | 总写入 MB | 跨卡 MB | 平均 Max/Mean | 最后四分之一 Max/Mean | 峰值显存 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 官方 EPLB | 6.23 | 10.30 | 13.01 | 9,790 | 136.8 | 68.0 | 1.199 | 1.128 | 146.2 |
| `cost` | 6.07 | 9.40 | 10.73 | 10,249 | 18.1 | 18.1 | 1.337 | 1.298 | 66.7 |
| `live` | 5.04 | 10.15 | 13.55 | 10,957 | 14.9 | 14.9 | 1.366 | 1.302 | 62.7 |
| `live-fixed-schedule` | 4.81 | 7.84 | 9.72 | 11,800 | 14.9 | 14.9 | 1.366 | 1.302 | 62.7 |
| `live-fixed-detection` | 4.54 | 9.20 | 16.52 | 11,835 | 17.7 | 17.7 | 1.411 | 1.339 | 62.7 |

相对官方 EPLB，`live` 的 P50 降低 19.1%、吞吐提高 11.9%、
总写入降低 89.1%、峰值显存降低 57.1%，P99 上升 4.1%。

6 MiB/槽压力组使用 8 层、32 专家、每 Rank 2 个冗余槽、
每 Rank 每步 64 token、`hidden=1024`、`intermediate=512`、
`float32`、128 步，运行 `burst` 和 `periodic`。

| 策略 | P50 ms | P95 ms | P99 ms | token/s | 总写入 MB | 跨卡 MB | 平均 Max/Mean | 最后四分之一 Max/Mean | 峰值显存 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 官方 EPLB | 16.24 | 21.16 | 43.39 | 7,188 | 1,830.8 | 918.6 | 1.169 | 1.119 | 2,144.4 |
| `cost` | 17.89 | 22.91 | 29.91 | 6,891 | 330.3 | 330.3 | 1.309 | 1.270 | 950.4 |
| `live` | 18.19 | 21.70 | 30.87 | 6,894 | 248.5 | 248.5 | 1.364 | 1.278 | 876.5 |
| `live-fixed-schedule` | 17.93 | 22.67 | 24.07 | 7,007 | 248.5 | 248.5 | 1.341 | 1.278 | 876.5 |
| `live-fixed-detection` | 18.32 | 21.60 | 27.11 | 6,930 | 235.9 | 235.9 | 1.379 | 1.250 | 876.5 |

压力组中，`live` 相对官方 EPLB 降低 P99 28.9%、总写入 86.4% 和
峰值显存 59.1%，P50 上升 12.0%，吞吐下降 4.1%。

### CUDA Graph 与 P2P

固定形状 Graph 检查原位提交、路由一致性和重捕获行为。
`live` 与 `stw_inplace` 均保持零重捕获，所有策略错误副本槽为 0。

Kaggle T4 P2P 带宽为 3.6–3.7 GB/s，路由表提交 34.3 µs。
252 MB 迁移期间计算单步为独立运行的 0.98×。

## 复现

```bash
torchrun --standalone --nproc-per-node=2 -m benchmarks.run_moe --backend nccl \
  --policies deepseek cost live live-fixed-schedule live-fixed-detection \
  --patterns burst periodic --seeds 17 31 --layers 4 --experts 32 --redundant 2 \
  --tokens 32 --steps 128 --hidden 256 --intermediate 256 --shift-at 48 --period 24 \
  --warmup-steps 16 --threads 2 --verify-every 32 --max-copy-slots 16 \
  --out results/moe-standard.json
torchrun --standalone --nproc-per-node=2 -m benchmarks.run_moe --backend nccl \
  --policies deepseek cost live live-fixed-schedule live-fixed-detection \
  --patterns burst periodic --seeds 17 --layers 8 --experts 32 --redundant 2 \
  --tokens 64 --steps 128 --hidden 1024 --intermediate 512 --shift-at 48 --period 24 \
  --warmup-steps 16 --threads 2 --verify-every 64 --max-copy-slots 32 \
  --out results/moe-heavy.json
```

原始汇总位于 `results/kaggle-t4x2-20261214/results/kaggle-t4x2-20261214/summary.json`。
