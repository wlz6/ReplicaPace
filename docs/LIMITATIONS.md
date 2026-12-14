# 适用范围和未验证事项

- CUDA IPC 权重迁移面向单机。各 Rank 绑定不同物理设备，设备需相互可见并支持 CUDA P2P。WSL 验证了单卡 CUDA，Kaggle 双 T4（`PHB` 拓扑）验证了 EP=2 跨进程 IPC 和双卡 CUDA Graph。EP=4/8 和 NVLink 拓扑待验证。云端实例若无 P2P 支持，`P2PSwapper.exchange_handles` 会在初始化时报错。
- C++ 扩展使用 PyTorch CUDA 缓存分配器的分配信息。需使用匹配的 PyTorch 构建与可导出 CUDA IPC 的分配模式。含不可访问 peer 的组在初始化报错。
- 计划搜索限定在 Pinned-Base。严格降峰的单槽搜索可能卡在并列峰值或局部最优。模型用均匀分流估计副本负载，实际路由和单步小 Batch 会偏离估计。
- Gloo 控制组固定节拍交换统计和状态。下一逻辑步可能等待慢 Rank，整份统计的 all-gather 开销随 EP 规模增长。Plan 准备和发布至少跨越两个确认轮次。Gloo 断连、CUDA 上下文损坏或进程退出需由上层重启。
- Python 规划线程无法强制中断执行中的原生计算。迁移超时后停用迁移。应用正常关闭时等待线程完成。
- 流水化渐进提交仍以 Gloo 节拍发布就绪层，慢 Rank 会推迟其负责复制的层。待跨 Rank 确认时，各 Rank 可以继续提交剩余 DMA。计划开始时预先撤销本计划会覆盖的旧副本。预算紧张时，后续层可能在一段时间内依赖基础副本。
- 竞争感知调度依赖有效的 TPOT 和本地批次带宽。负载估计来自已有统计快照，存在采样延迟。延迟反馈也会响应主机调度和推理计算波动。复制启动沿用推理流依赖，没有逐阶段切分 Dispatch、Expert Compute 和 Combine 窗口。
- 独立 MoE Benchmark 使用 top-1 路由、可变长 all-to-all 和逐 token SwiGLU，目的是验证放置、权重解释和通信。可变形状 eager benchmark 的 Graph 重捕获指标标为未测。
- 固定形状 Graph 基准按每个 Rank 可访问的专家筛选和补齐 token。CUDA 指针批处理路径用于连续权重池的 FP32 推理和计算能力 8.0 以上的 BF16 推理。T4 的 BF16、CPU、梯度计算及未加载扩展的环境沿用逐 token 索引权重的 PyTorch 实现。指针批处理仍按 token 计算，多 token 共享权重的分组 GEMM 有待评测。
- 路由采集脚本按阶段保存各层专家计数。`--trace` 从阶段直方图重新采样，保留边际热度分布，丢失逐步时序和 top-k 专家之间的相关性。计数回放只能支持放置分析，不能据此推导完整模型的生成吞吐。
