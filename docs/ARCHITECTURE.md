# 架构与调用约定

```mermaid
flowchart LR
    Counts["各 Rank 的逻辑专家计数"] --> EMA["固定或快慢 EMA"]
    EMA --> Snapshot["Gloo 统计快照与状态确认"]
    Snapshot --> Planner["CPU Planner"]
    Planner --> Agree["校验计划 ID、布局版本和摘要"]
    Agree --> Retract["在推理流统一撤销待覆盖路由"]
    Retract --> Transfer["按收益顺序继续分批复制基础权重"]
    Transfer --> Events["查询各批次 CUDA Event"]
    Events -->|"还有待复制的槽"| Transfer
    Events -->|"按固定节拍报告本地完成位图"| Snapshot
    Snapshot --> Publish["取各 Rank 完成位图交集，原位批量提交"]
    Publish --> Decode["后续推理使用新路由"]
```

## 从一次副本替换读懂主路径

下面的最小算例有两张卡，每张卡两个基础槽、一个冗余槽，每次最多复制一个槽。数组中的数字是逻辑专家编号，`-1` 表示空槽。

```python
import torch
from ReplicaPace import plan_cost_aware_redundant, rank_load, static_phy2log

layout = static_phy2log(1, 2, 2, 1)
for traffic in [[100, 60, 10, 10], [5, 155, 10, 10]]:
    counts = torch.tensor([traffic])
    layout, _, _, tasks = plan_cost_aware_redundant(
        counts, 2, 2, 1, prev_phy2log=layout, max_copy_slots=1)
    print(layout.tolist(), rank_load(layout, counts, 2).tolist(), tasks)
```

| 阶段 | Rank 0 | Rank 1 | 估计负载 |
| --- | --- | --- | --- |
| 第一组流量，初始布局 | `[0, 1, -1]` | `[2, 3, -1]` | 160 / 20 |
| 专家 0 增加副本 | `[0, 1, -1]` | `[2, 3, 0]` | 110 / 70 |
| 第二组流量，仍用旧布局 | `[0, 1, -1]` | `[2, 3, 0]` | 157.5 / 22.5 |
| 复制期间撤销旧副本 | `[0, 1, -1]` | `[2, 3, -1]` | 160 / 20 |
| 专家 1 的副本就绪 | `[0, 1, -1]` | `[2, 3, 1]` | 82.5 / 97.5 |

第二次复制从 Rank 0 的槽 1 写入 Rank 1 的槽 2。这个目标在全局表中是第 5 号槽。复制期间，`phy2log` 仍记录上次提交的专家 0，`routing_phy2log` 已隐藏该槽。若此时继续分发到旧副本，推理会读到正在覆盖的权重。

沿 [控制器](../ReplicaPace/controller.py) 的 `on_step` 追踪这一次替换。先看 `_make_plan` 如何得到目标布局和撤销布局，再看 `_begin_copy`、`_progress`、`_apply_round` 和 `_commit`。最后用 [多进程测试](../tests/test_versioned_controller.py) 的 `progressive-failure` 场景检查部分发布后的回退。

## 放置和槽位

每层为每张卡分配固定的基础槽和冗余槽。基础权重从初始化到退出均保持可用。控制器只读取基础专家作为复制源，最多改写 `层数 × EP Size × 每 Rank 冗余槽数` 个槽位。成本感知增量 Planner（`plan_cost_aware_redundant`）从已提交布局开始，搜索增加、撤除和替换副本，以峰值负载改善扣除复制成本打分；基线增量 Planner（`plan_incremental_redundant`）亦保留用于对照。继续驻留的副本沿用原槽位，阈值与复制槽预算可独立配置。

| 表示 | 编号 |
| --- | --- |
| 全局放置 `phy2log` | `rank × slots_per_rank + slot`，每层独立（`[L, R × spr]`） |
| Rank 内 `shard.log2phy` | `slot`（`[0, spr)`），由 `rank_local_tables` 从 `log2phy_from_phy2log` 的全局编号筛选并压紧 |
| 权重池编号 | `layer × slots_per_rank + slot`，由 `P2PSwapper.local_tasks` 折叠层号，供复制 kernel 寻址 |

### 候选搜索

每一步搜索都从峰值 Rank 出发。若目标是其他 Rank，只有复制峰值 Rank 持有的专家才可能降峰。若目标就是峰值 Rank，只评估撤销和替换。C++ 搜索先计算这两个 Rank 在候选布局中的负载，二者的较大值是全局峰值的下界。下界已无法改进当前解时，就跳过其余 Rank。目标函数相同时依次按写入数、Rank、撤出专家和加入专家的编号择优。

Python 负责归一化、复制预算和保留旧槽位。C++ 在每层的搜索循环内释放 GIL，只写本层独享的占用、计数和负载数组。免编译时由 NumPy 批量评估同一组候选。两条路径共享最小收益阈值和任务生成逻辑。

### 固定地址下的专家计算

Pinned-Base 每个 Rank 至多持有同一专家的一份权重，本地路由表只需一列。允许同卡多副本时，短批次直接计算批内序号，超过 64 个 token 后通过稳定排序、直方图前缀和与逆置换得到序号。

每次 CUDA Graph 重放时，`build_pointers` 依据最新的本地槽号在设备上生成 cuBLAS 的指针数组。相同专家的 token 可以引用同一份权重。连续的 Gate 和 Up 矩阵合并做一次批量矩阵向量乘，随后执行 SiLU、逐元素乘和 Down 投影。中间存储随 `T × (H + M)` 增长，省去 `T × 3 × M × H` 的权重副本。

## 统计和版本协议

所有 Rank 在同一个 Gloo 专用进程组内确认初始配置与基础布局。分布式基准的校验屏障与控制器的后台 all-gather 使用各自的进程组，以保证各组内通信顺序一致。每个逻辑步调用一次 `on_step`，包括只用于对齐 Rank 的空计数步。固定节拍提交统计和元数据，下一逻辑步最多等待配置的超时时间。CPU 线程负责统计交换和规划，GPU 统计先通过 CUDA Event 确认主机缓冲已就绪。快慢 EMA 配置启用时随同一个统计包传输。

统计快照版本为采样逻辑步。计划 ID 取自输入快照版本，同时绑定已提交的布局版本，各 Rank 用摘要核对目标布局和复制顺序。默认整份计划撤销、复制并提交。启用 `progressive_commit=True` 后，仍生成一份全局计划，按当前统计下每层的峰值 Rank 负载降幅排序，同收益按层号排序。控制器仍用一个 `COPYING` 状态和一个在途复制 Event。每批复制按原有预算取任务，可以跨层。

各 Rank 在同一计划确认步统一撤销即将覆盖的槽位，随后各自按预算推进复制。这样即使各 Rank 的复制节奏不同，token dispatch 仍使用一致的全局路由。未被覆盖的有效副本继续服务。

每层的最后一个本地复制槽决定该层完成位，Event 确认后才设置对应位。没有本地写入的层立即就绪。现有控制包携带计划 ID、布局版本和完成位图，每个无符号 32 位字段通过现有的 float64 包精确传输，可覆盖超过 32 层的模型。所有 Rank 对位图按位与，排除已提交层，在同一步用一次原位路由提交发布交集，布局版本递增一次。复制等待下一轮确认时仍可推进。新版本保存在 `phy2log`，`routing_phy2log` 继续隐藏待提交的覆盖槽位。`on_step` 在每个发布步返回 `"commit"`。

## 流依赖和退出

推理、撤销路由和提交路由必须由同一线程在同一 CUDA 流上发出。`P2PSwapper` 在传输流上等待推理流上的旧计算和撤销操作，并在 `exchange_handles` 导出 CUDA 缓存分配器基址偏移与导入对端句柄前预开启 `enable_peer_access`；复制结束后才允许发布新路由，路由更新通过 `commit_routing_table` 在下一次推理前排入同一流。`GraphSafeMoEShard` 与 `MoEStack` 保持 `w_pool`、`log2phy`、`logcnt` 和 `cursor` 地址固定并在加载路由及捕获后断言地址不变。

可报告的规划或复制故障通过控制组传播，各 Rank 只发布基础槽路由并禁用后续迁移。控制通信失效会抛出异常，由进程组管理器退出或重启任务。正常退出时，每个 Rank 先关闭控制器，再关闭传输：等待已提交操作、关闭各自的导入映射、确认所有导入方解绑后释放权重池。

## 自适应策略

`AdaptiveLoadDetector` 通过快慢 EMA 之间的总变差触发热点切换检测。进入和退出使用不同阈值，持续热点遵循逐层冷却和等待时间优先规则。`adaptive_copy_budget` 结合近期推理步耗时、`P2PSwapper` 在传输流上测得的有效带宽、预期负载收益及剩余槽数确定单批复制上限。

启用 `adaptive_schedule=True, contention_aware=True` 后，调用者在 `on_step` 传入最近完成的推理步耗时 `tpot_ms`。从已有的 Gloo 快照统计每层 Pinned-Base 峰值 Rank 负载，总和用作负载估计。相邻空闲样本的估计值相差不超过 10% 时，学习或更新该负载下的无迁移基准。平滑推理延迟与可比基准之比不超过 1.05 时，`feedback_cap` 加一。超过 1.05 至 1.15 时保持，超过 1.15 且小于 1.5 时减半并保留至少一个槽。达到 1.5 时暂停提交新批次，连续七次暂停后提交一个槽探测。其余批次取带宽上限、反馈上限和待复制槽数的最小值。

已提交的 CUDA 复制持续执行。流水复制或提交取得进展时重置迁移超时计时。任何可报告的复制故障都会撤销本计划已启用的副本并恢复 Pinned-Base。
