---
title: L18：GPU 操作系统、显存气球与多租户弹性服务
---

<div markdown="1" class="guide-hero-grid">
<div markdown="1" class="guide-card accent-blue">
<div class="guide-card-title">算力虚拟化 · LithOS (SOSP 2025)</div>

突破 CUDA MPS 尾延迟干扰与 MIG 静态资源浪费，在驱动边界以 **TPC 粒度调度与窃取**、**透明内核原子化（Kernel Atomizer）**、**硬件右尺寸化** 与 **功耗感知调控** 构建面向 ML 工作负载的 GPU 操作系统。
</div>
<div markdown="1" class="guide-card accent-green">
<div class="guide-card-title">显存弹性化 · Prism / kvcached</div>

针对生产集群中多模型**突发群体（Bursty-Group）**流量特征，利用 CUDA 虚拟内存管理 API（`cuMemCreate`/`cuMemMap`）实现 **GPU 显存气球（Memory Ballooning）**，在不修改引擎张量抽象的前提下统一空间共享与时间复用。
</div>
<div markdown="1" class="guide-card accent-amber">
<div class="guide-card-title">冷启动剖析 · Fork in the Road (OSDI 2025)</div>

借镜 Ant Group AFaaS 生产级无服务器系统的冷启动延迟解剖——**控制面路径**、**并发资源竞争**与**用户代码初始化**三大瓶颈，系统映射至 Serverless GPU 多模型权重拉起与快照恢复路径。
</div>
<div markdown="1" class="guide-card accent-red">
<div class="guide-card-title">工程衔接 · MiniEngine 静态池演进</div>

对照课程代码库 `miniengine/kv_memory_pool.py` 的固定显存预分配与 CUDA Graph `SCRATCH_PAGE` 机制，推导单租户引擎向多租户弹性共置架构演进的系统改造成本与约束。
</div>
</div>

---

## <span class="step-badge">Step 1</span> 多租户 GPU 集群的系统困境与统计复用数学模型

在现代推理基础设施中，服务商通常需要同时在线托管数十乃至数百个不同尺寸、不同微调版本的 LLM（包括高频主干模型与低频但不可下线的长尾定制模型）。随着单卡算力与显存成本持续走高、单位 Token 定价持续下行，**为每个模型独占固定 GPU 实例**的做法已不再经济：生产追踪显示，大量长尾模型的平均 GPU 占空比（duty cycle）长期低于 $30\%$，但在流量突发瞬间又对 TTFT 与 TPOT 有严格的 SLO 约束。

然而，与已经历数十年虚拟化演进的 CPU 不同，当前 NVIDIA GPU 软硬件栈在多租户复用上存在结构性断层：GPU 缺乏轻量级硬件抢占（kernel-level preemption）与内核级细粒度空间隔离机制。现有工业方案在**算力复用**与**显存复用**两个维度上均陷入了刚性权衡：

| 机制 / 系统层级 | 资源切分维度 | 隔离粒度与机制 | 核心局限（面向多租户 ML/LLM） |
| :--- | :--- | :--- | :--- |
| **CUDA 默认时间片** | 时间复用 | 上下文切换（毫秒级中断 / 非抢占内核） | 长内核阻塞短内核产生严重队头阻塞（HoL Blocking），尾延迟不可控 |
| **NVIDIA MPS** | 空间+时间共享 | 共享同一 CUDA 上下文与硬件队列；仅支持粗粒度 Active Thread Percentage 上限 | 缺乏细粒度 SM/TPC 隔离与抢占；吞吐型大内核（如长 Prefill 或训练 GEMM）迅速占满硬件队列，导致低延迟推理 P99 飙升数倍至十几倍 |
| **NVIDIA MIG** | 硬件静态空间切分 | 固定切分为若干独立硬件切片（如 A100/H100 的 1g/2g/3g/4g/7g 拓扑） | 分区必须在无负载时静态重配（秒级开销且破坏运行中任务），无法将空闲切片的 SM 或 HBM 动态借给突发租户 |
| **应用层模型换入换出** | 显存时间复用 | 闲置时卸载权重至 Host DRAM/SSD，请求到达时重新 H2D 加载 | 7B–70B 模型跨 PCIe Gen5（约 50–64 GB/s 实测带宽）重载耗时数百毫秒至数秒，直接击穿交互式推理的 TTFT SLO |

<div markdown="1" class="intuition-box">
<div class="box-label">核心系统洞察：为什么 CPU OS 抽象不能直接照搬到 GPU？</div>

CPU 操作系统的核心原语是 **时间片抢占（微秒级时钟中断 + 寄存器上下文保存）** 与 **按需分页虚拟内存（4KB 硬件页表 + Page Fault 缺页中断）**。GPU 的架构设计则围绕吞吐优先：
1. **计算面**：单个 SM 拥有高达 256 KB 的超大寄存器文件与共享内存（SRAM），硬件级抢占保存/恢复整个 SM 上下文的代价极高，因此 GPU 默认采用 **协作式非抢占（run-to-completion）** 的线程块（CTA/Thread Block）调度策略，硬件 GigaThread Engine 一旦将大规模内核发射到队列，上层驱动难以中途干预或动态回收 TPC。
2. **显存面**：虽然 NVIDIA Pascal 及后续架构引入了 Unified Memory 的硬件缺页机制，但 GPU 缺页中断触发跨 PCIe 的页迁移延迟高达数十微秒至毫秒级，且 LLM 服务引擎为了追求极致访存带宽与 CUDA Graph 地址不变性，普遍在启动时一次性 `cudaMalloc` 占满 $85\%\text{–}90\%$ 物理 HBM，导致 OS/Hypervisor 层面完全失去跨进程弹性调度的抓手。
</div>

### 数学推导 1：多租户突发流量下的统计复用收益与相关性折损

为了定量刻画为什么静态切分必然导致严重的资源过度配置（over-provisioning），考察一台（或一组）共享 GPU 托管 $K$ 个异构模型/租户的场景。设模型 $i \in \{1,\dots,K\}$ 在任意观测窗口内的瞬时显存（或算力）需求为随机变量 $X_i$，具有均值 $\mu$ 与标准差 $\sigma$（变异系数 $\text{CV} = \sigma / \mu$，在突发推理流量下通常 $\text{CV} \ge 1$）。为保证单模型在分位数 $1-\alpha$（例如 $99\%$ SLO 达标率，对应标准正态上分位数 $z_\alpha \approx 2.33$）下不发生显存溢出或排队拥塞：

1. **静态独立切分（Static Partitioning）所需总容量**：每个模型必须各自按峰值分位数独立预留，总容量为：

$$C_{\text{static}} = \sum_{i=1}^{K} (\mu + z_\alpha \sigma) = K\mu + K z_\alpha \sigma$$

2. **共享弹性池（Elastic Shared Pool）所需总容量**：当 $K$ 个模型的瞬时需求可在一个共享物理池中按需动态借用，且任意两个不同模型的需求相关系数为 $\rho \in [0, 1]$ 时，聚合需求 $S = \sum_{i=1}^{K} X_i$ 的均值与方差满足：

$$\mathbb{E}[S] = K\mu, \qquad \mathrm{Var}(S) = \sum_{i=1}^{K} \mathrm{Var}(X_i) + \sum_{i \neq j} \mathrm{Cov}(X_i, X_j) = K\sigma^2 + K(K-1)\rho\sigma^2$$

因此，达到相同 $1-\alpha$ 溢出概率保证所需的共享池容量为：

$$C_{\text{shared}}(\rho) = K\mu + z_\alpha \sigma \sqrt{K + K(K-1)\rho}$$

由此可得**统计复用容量节省比（Static-to-Shared Provisioning Ratio）** $\mathcal{G}(K, \rho, \text{CV})$：

$$\mathcal{G}(K, \rho, \text{CV}) = \frac{C_{\text{static}}}{C_{\text{shared}}(\rho)} = \frac{1 + z_\alpha \cdot \text{CV}}{1 + z_\alpha \cdot \text{CV} \cdot \sqrt{\frac{1 + (K-1)\rho}{K}}}$$

<div markdown="1" class="formula-card">
<div class="box-label">渐近边界与生产系统含义（Bursty-Group 效应）</div>

- **完全独立突发（$\rho = 0$）**：峰值缓冲项从 $O(K)$ 压缩至 $O(\sqrt{K})$。当 $K=8$、$\text{CV}=1.5$、$z_\alpha=2.33$ 时，静态切分需要 $8\mu \times (1 + 3.5) = 36\mu$，而共享弹性池仅需 $8\mu \times (1 + 3.5/\sqrt{8}) \approx 17.9\mu$，容量节省比 $\mathcal{G} \approx 2.01\times$（直接节省超过 $50\%$ GPU 集群成本）。
- **突发群体相关性（$\rho > 0$）**：当多个模型属于同一业务链（例如 Agent 工作流中同时触发 Router 模型与 Code 模型，呈现 Prism 论文观测到的 **bursty-group** 相关性）时，随着 $K \to \infty$，分母中根号项收敛于 $\sqrt{\rho}$ 而非 $0$！这意味着**集群调度器必须具备相关性感知放置（anti-correlated placement）**，将低相关或错峰的模型组共置到同一台物理 GPU 上，才能真正兑现弹性虚拟化带来的统计复用红利。
</div>

---

## <span class="step-badge">Step 2</span> LithOS (SOSP 2025)：面向机器学习的细粒度 GPU 操作系统

**论文**：*LithOS: An Operating System for Efficient Machine Learning on GPUs*（Patrick H. Coppock, Brian Zhang, Eliot H. Solomon, Vasilis Kypriotis, Leon Yang 等，CMU & Meta，SOSP 2025，`arXiv:2504.15465`）

### (a) 核心瓶颈与问题定义

当多个 ML 任务（如高优先级的在线推理请求，叠加后台吞吐型推理或训练任务）共置在同一块 GPU 上时，传统方案面临三重失灵：

1. **缺乏细粒度空间隔离与工作窃取**：MIG 的硬件分区粒度粗且静态不可变；MPS 允许共享硬件但无法动态限定某租户只使用指定集合的 **TPC（Texture Processing Cluster，NVIDIA GPU 上由 2 个 SM 构成的硬件调度/隔离基本单元）**，导致重负载任务抢占全部 SM。
2. **长内核造成的不可抢占队头阻塞（HoL Blocking）**：训练反向传播或大 Batch Prefill 启动的单个 CUDA 内核可能包含数千个 Thread Blocks（CTAs），执行时长达数毫秒至数十毫秒。一旦发射至 GPU 硬件队列，高优先级短推理内核即使到达也必须等待正在运行的巨型内核完成或被阻塞在队尾，导致推理 P99 尾延迟恶化一个数量级。
3. **固定资源分配引发的算力过配与功耗浪费**：不同 ML 算子对 SM/TPC 数量的扩展曲线（scaling curve）差异悬殊——小 Batch Decode 算子往往在分配到少量 TPC 时即已触及 HBM 带宽墙，继续分配更多 TPC 既不加速，又阻止了其他租户使用这些空闲 TPC，同时让整卡维持在过高的频率与功耗状态。

### (b) 系统架构与四大核心机制

LithOS 采用 **Rust** 实现，作为一个透明的操作系统抽象层介入 ML 框架（PyTorch / TensorRT / vLLM 等未修改二进制）与底层闭源 GPU 驱动之间，通过拦截 `cuLaunchKernel` 等异步 CUDA 驱动 API 接管所有计算内核的生命周期，彻底摆脱了对源码、PTX 修改或专有编译器插件的依赖。其架构由四大正交机制协同组成：

<div markdown="1" class="compare-grid">
<div markdown="1" class="compare-card">
<h4>1. TPC 调度器与动态 TPC 窃取（TPC Scheduler & Stealing）</h4>

- LithOS 将整卡算力抽象为可独立分配的 **TPC 集合**（类似 CPU OS 管理独立物理核），借助底层硬件 TPC 掩码（TPC mask，类似 `libsmctrl` 的硬件级控制原语）精确限定每个被调度内核允许运行的 TPC 子集。
- 每个租户拥有逻辑配额（guaranteed TPC share），当某租户队列为空或处于 CPU 同步等待间隙时，调度器立刻触发 **TPC Stealing**，将其空闲 TPC 瞬时借给活跃的后台/批处理任务；一旦原租户新请求到达，配合下述原子化机制快速收回 TPC，实现高利用率与强隔离兼得。
</div>
<div markdown="1" class="compare-card">
<h4>2. 透明内核原子化（Transparent Kernel Atomizer）</h4>

- 这是 LithOS 消除 HoL 阻塞的灵魂机制：在驱动层拦截 `cuLaunchKernel(func, gridDim, blockDim, ...)` 后，LithOS 并不把包含 $G$ 个 Thread Blocks 的巨型内核一次性扔进硬件队列，而是**在无需源码/PTX 重编译的前提下，将原内核的网格（grid）切分为若干仅含 $b \ll G$ 个 Thread Blocks 的子任务，称为原子（Atoms）**。
- 每个 Atom 执行时间被严格压缩至微秒至百微秒级。由于调度决策发生在相邻 Atom 边界，LithOS 获得了**执行中段动态抢占与 TPC 重分配（mid-execution reallocation）**的能力——高优先级延迟敏感任务最多等待当前在飞 Atom 完成即可立刻抢回 TPC。
</div>
<div markdown="1" class="compare-card">
<h4>3. 轻量级硬件右尺寸化（Hardware Right-Sizing）</h4>

- 针对 ML 工作负载中同一算子反复执行的周期性特征，LithOS 在线监测每个 Atom 在不同 TPC 数量下的执行时间与边际加速比。
- 当增加 TPC 带来的吞吐收益低于阈值（即算子已受限于 HBM 带宽或片上资源，进入收益递减拐点），右尺寸化模块自动将该 Atom 收缩至**最小必要 TPC 数**，将节省出的物理 TPC 释放给共置租户。
</div>
<div markdown="1" class="compare-card">
<h4>4. 透明功耗管理（Transparent Power Management）</h4>

- 传统 GPU 驱动的 DVFS 策略仅依赖粗粒度全局利用率，对混合多租户负载反应迟钝。
- LithOS 能够观测在飞（in-flight）Atoms 的实时算术强度与执行特征，在不显著拖慢延迟敏感路径的前提下动态调整 GPU 核心频率与功耗上限（power capping），在算力未饱和或访存受限阶段主动削减动态功耗（$P_{\text{dyn}} \propto C V^2 f$）。
</div>
</div>

### (c) 数学推导 2：内核原子化的尾延迟上界与最优原子粒度模型

设一个原始巨型内核包含总计 $G$ 个独立的 Thread Blocks，分配了 $M$ 个物理 TPC，每个 TPC 可并发驻留 $w$ 个 Thread Blocks（由寄存器与共享内存占用决定的 occupancy 决定），单波（wave）Thread Blocks 的执行耗时为 $t_w$。

- **无原子化（标准 MPS / 驱动队列）**：整个内核作为一个不可分割的调度实体进入硬件队列，完成时间（即最坏抢占等待延迟）为：

$$T_{\text{kernel}}(M) = \left\lceil \frac{G}{M \cdot w} \right\rceil t_w$$

若一个训练或长 Prefill 内核的 $T_{\text{kernel}} = 12\text{ ms}$，而共置的在线推理小内核耗时仅 $0.3\text{ ms}$，则推理请求在最坏情况下需承受 $40\times$ 以上的排队阻塞。

- **LithOS 透明原子化**：将 $G$ 个 Thread Blocks 切分为 $N_a = \lceil G / b \rceil$ 个 Atoms，每个 Atom 携带 $b$ 个 Thread Blocks。设调度器分发单个 Atom 的固定软件/驱动开销为 $c_{\text{launch}}$（微秒级）。当高优先级任务到达时，它只需等待当前占用目标 TPC 的**单个在飞 Atom** 执行完毕即可完成 TPC 回收与抢占，因此**抢占尾延迟严格受限于单 Atom 执行时间**：

$$T_{\text{preempt}}(b, M) \le T_{\text{atom}}(b, M) + T_{\text{sched}} = \left\lceil \frac{b}{M \cdot w} \right\rceil t_w + T_{\text{sched}}$$

与此同时，将原内核拆分为 $N_a$ 个 Atoms 会引入两项额外开销：一是 $N_a \cdot c_{\text{launch}}$ 的发射开销，二是当 $b$ 不能被 $M \cdot w$ 整除时在每个 Atom 尾部产生的**波尾量化浪费（wave quantization tail effect）**。总执行时间可建模为：

$$T_{\text{total}}(b, M) = \frac{G}{b} \left( \left\lceil \frac{b}{M \cdot w} \right\rceil t_w + c_{\text{launch}} \right)$$

为了完全消除波尾量化浪费，原子大小 $b$ 应取波宽 $M \cdot w$ 的整数倍，即 $b = k \cdot M w$（$k \in \mathbb{Z}^+$）。代入上式得到相对吞吐开销 $\epsilon(k)$：

$$\epsilon(k) = \frac{T_{\text{total}} - T_{\text{kernel}}}{T_{\text{kernel}}} \approx \frac{c_{\text{launch}}}{k \cdot t_w}$$

<div markdown="1" class="formula-card">
<div class="box-label">最优原子粒度权衡（Latency-Overhead Frontier）</div>

若系统要求原子化带来的吞吐损耗不超过 $\epsilon_{\max}$（例如 $2\%$），且抢占尾延迟不超过目标预算 $\Delta_{\text{SLO}}$，则整数波数 $k$ 必须同时满足双向约束：

$$\frac{c_{\text{launch}}}{\epsilon_{\max} \cdot t_w} \;\le\; k \;\le\; \frac{\Delta_{\text{SLO}} - T_{\text{sched}}}{t_w}$$

例如，当单波耗时 $t_w = 40\;\mu\text{s}$、原子发射开销 $c_{\text{launch}} = 2\;\mu\text{s}$、允许吞吐损耗 $\epsilon_{\max} = 2.5\%$ 时，取 $k = 2$（即每个 Atom 恰好覆盖 2 个满波，耗时 $80\;\mu\text{s}$），即可在吞吐损失仅 $2.5\%$ 的前提下，将最坏抢占延迟从 $12\text{ ms}$ 压低至 $< 100\;\mu\text{s}$，实现 **超过 $100\times$ 的抢占粒度细化**！
</div>

### (d) 实验收益、局限性与权衡分析

在 SOSP 2025 的广泛评测中，LithOS 验证了 GPU OS 抽象在多租户场景下的决定性优势：
- **多模型推理共置（Inference Stacking）**：相比 NVIDIA MPS，LithOS 将尾延迟降低 **$13\times$**；相比此前最优的学术/工业调度方案（best SotA），尾延迟进一步降低 **$3\times$**，同时将聚合吞吐提升 **$1.6\times$**。
- **推理-训练混合共置（Hybrid Inference-Training Stacking）**：相比 MPS，尾延迟降低 **$4.7\times$**；相比 best SotA，尾延迟降低 **$1.18\times$**，同时聚合吞吐提升 **$1.35\times$**。
- **硬件右尺寸化（Right-Sizing）**：以不足 **$4\%$** 的轻微单任务性能代价，平均节省 **$25\%$（四分之一）的 GPU 算力容量**。
- **透明功耗管理**：以 **$7\%$** 的性能代价，平均节省 **$25\%$（四分之一）的 GPU 能耗**。

**系统局限与权衡**：
1. **跨 Thread Block 依赖与持久化内核（Persistent Kernels）**：Kernel Atomizer 的正确性依赖于 CUDA 编程模型中不同 Thread Block 之间无跨块同步依赖的假设。对于使用 `Cooperative Groups` 网格级栅栏（grid-level sync）、跨 CTA 原子锁或 **Persistent Megakernel**（如 L12 的 FlashMoE、部分自研融合解码内核）的算子，强行切分网格会破坏语义或引发死锁，必须退化为非原子化或依赖内核协作让出。
2. **CUDA Graph 捕获与动态拦截冲突**：现代低延迟 LLM 引擎（包括 vLLM、SGLang 与 CS349D-MiniEngine）高度依赖 CUDA Graph 打包发射内核以规避 CPU 发射开销。驱动层对单个 `cuLaunchKernel` 的动态拦截与图内静态节点存在张力，需要图级别的重写或子图拆分支持。
3. **显存隔离缺位**：LithOS 聚焦于**计算（TPC）与功耗**维度的操作系统抽象，但并未解决多 LLM 共置中更棘手的 **HBM 显存容量碎片与 KV Cache 静态锁死**问题——这恰好引出了同讲的另一篇核心论文 **Prism**。

### (e) Seminar 深度讨论问题（LithOS）

> **讨论 1**：LithOS 在驱动层通过拦截 `cuLaunchKernel` 实现透明性，但如果 GPU 硬件厂商在未来架构（如 Blackwell 之后）原生开放细粒度可编程硬件抢占与 TPC 硬件调度器，LithOS 的四大抽象中哪些会下沉到硬件固件，哪些策略（如 Right-Sizing 建模与租户 SLA 策略）仍必须保留在操作系统软件层？
>
> **讨论 2**：在 LLM 解码（Memory-Bound）与长上下文 Prefill（Compute-Bound）同卡混部时，即便 TPC 被 LithOS 完美隔离，两类任务仍共享 **L2 Cache 与 HBM 显存带宽控制器**。这种片外访存通道上的隐性干扰（memory-bandwidth interference）是否会削弱 TPC 隔离的效果？应如何将 HBM 带宽配额纳入 Right-Sizing 模型？

---

## <span class="step-badge">Step 3</span> Prism (`kvcached`)：基于 GPU 显存气球的多模型弹性共置

**论文**：*Prism: Cost-Efficient Multi-LLM Serving via GPU Memory Ballooning*（Shan Yu, Yifan Qiao, Mingyuan Ma, Yangmin Li, Shuo Yang 等，`arXiv:2505.04021`，开源驱动 `github.com/ovg-project/kvcached`，已在超过 **10,000+ GPUs** 的生产环境中部署）

### (a) 核心瓶颈：生产集群的“突发群体”流量与静态显存死锁

通过对大规模生产推理平台的真实追踪分析，Prism 作者揭示了一个决定多模型共置成败的关键流量形态——**突发群体模式（Bursty-Group Pattern）**：并非单个模型孤立波动，而是若干组模型在不同时间窗口内成群活跃并随时间动态迁移；与此同时，大量必须保持热态可用的长尾模型平均利用率极低（GPU 占空比常低于 $30\%$）。

在这一流量形态下，现有的多 LLM 服务引擎（如 vLLM、SGLang）暴露出根本性的显存管理缺陷：
- **静态显存预分配（Static Pre-allocation）导致的空间浪费**：为了避免运行中频繁调用 `cudaMalloc` 引发的显存碎片与同步开销，主流推理引擎在启动时直接将几乎全部剩余显存（例如 `gpu_memory_utilization=0.9`）静态划归自己的 KV Cache 池。当在同一张 80 GB H100 上部署模型 A（16 GB 权重）和模型 B（16 GB 权重）时，运维人员被迫手动将剩余 48 GB 静态切分为 24 GB + 24 GB。一旦模型 A 遭遇突发长上下文请求需要 36 GB KV Cache，即便模型 B 此时仅用 8 GB（闲置 16 GB），模型 A 仍会立刻触发排队阻塞甚至 OOM！
- **模型换出/重载（Model Swapping）导致的时间开销**：若采用时间复用（将空闲模型从 HBM 卸载到 Host DRAM，腾出显存后再加载），不仅每次切换需要数百毫秒至数秒的 PCIe H2D 传输延迟，还会彻底清空被卸载模型的 Prefix KV Cache，严重破坏交互式体验。

### (b) 系统架构与核心机制：`kvcached` GPU 显存气球驱动

Prism 借鉴了经典虚拟机监控器（Hypervisor，如 VMware ESXi / KVM）中的 **Memory Ballooning（内存气球）** 思想，提出一个统一洞察：**弹性 GPU 显存分配可以将空间共享（Spatial Sharing）与时间共享（Temporal Sharing）统一在单一机制之下**。

Prism 的核心基础设施是开源的 GPU 显存气球驱动 **`kvcached`**，它利用 NVIDIA **CUDA 虚拟内存管理 API（CUDA VMM API）** 彻底解耦了推理引擎所见的**虚拟显存地址空间（Virtual Address Space, VA）**与底层实际的**物理 HBM 内存页（Physical HBM Pages）**：

1. **虚拟地址静态保留（Zero-Rewrite Engine Compatibility）**：每个共置的 LLM 引擎（vLLM 或 SGLang）在启动时，通过 `kvcached` 调用 `cuMemAddressReserve` 保留一段足够大的连续虚拟地址空间（例如高达整卡可用显存上限），并将其包装为看似固定尺寸的 KV Cache 张量。**关键优势**：引擎内部的 PagedAttention Block Table 索引、FlashAttention/FlashInfer 内核寻址以及 CUDA Graph 捕获的指针地址全部保持静态不变，无需重写引擎核心代码！
2. **2MB 物理页按需映射与气球伸缩（Balloon Inflation / Deflation）**：`kvcached` 以 **2 MB 物理显存页**（契合 CUDA VMM 硬件物理分配的最小对齐粒度）为基本单位维护全局跨进程物理页池：
   - **按需扩展（Deflate Balloon / Grow KV）**：当模型 A 的并发请求或上下文长度增长、逻辑 KV 页触及未映射区域时，`kvcached` 通过 `cuMemCreate` 分配（或从全局共享池通过 `cuMemImportFromShareableHandle` 导入）2 MB 物理块，并调用 `cuMemMap` 与 `cuMemSetAccess` 将其动态映射到模型 A 的目标虚拟地址段。
   - **弹性回收（Inflate Balloon / Reclaim KV）**：当模型 B 负载回落或高优先级模型 A 产生显存压力时，`kvcached` 触发气球回收机制——通知引擎优先驱逐空闲/低价值前缀 KV 块，随后调用 `cuMemUnmap` 与 `cuMemRelease` 释放对应的 2 MB 物理 HBM 页，归还给全局共享池供其他模型瞬时映射使用。
3. **跨 KV Cache 与模型权重的统一管理**：由于 VMM 页映射对上层张量语义完全透明，Prism 不仅可以在共置热态模型间弹性调度 KV Cache，在极端突发压力下还能将长期休眠模型的权重物理页也纳入统一的回收/再映射管理体系，从而平滑衔接空间共置与时间复用。

<div class="interactive-widget" data-widget="cs349d-balloon-sim"></div>

<div markdown="1" class="intuition-box">
<div class="box-label">交互实验指导：观察静态切分与 Prism 显存气球的临界差异</div>

拖动上方 **80 GB H100 双模型共置模拟器** 中的两个滑块（模型 A 与模型 B 各自占用 16 GB 权重，剩余 48 GB 作为 KV Cache 空间）：
1. **非对称突发场景（默认 A = 36 GB, B = 8 GB）**：总需求仅 $44\text{ GB} \le 48\text{ GB}$，但静态 50/50 切分（每模型上限 24 GB）已在模型 A 侧触发溢出排队，同时浪费了模型 B 闲置的 16 GB；Prism 气球自动将物理页动态划归模型 A，实现 $92\%$ 高利用率且零排队。
2. **同步过载场景（将 A 与 B 同时拉高至 30 GB）**：总需求 $60\text{ GB} > 48\text{ GB}$。此时即便显存气球也无法凭空创造物理 HBM，系统必须触发**优雅背压（Admission Control / KV 驱逐 / 跨节点路由迁移）**——这也印证了 Step 1 中关于“相关系数 $\rho \to 1$ 时统计复用收益受限”的数学结论。
</div>

### (c) 数学推导 3：CUDA VMM 动态页映射开销与静态分配器的量化对比

引入虚拟内存弹性映射必然带来两类潜在代价：**控制面系统调用开销（`cuMemMap` / `cuMemUnmap`）**与**物理页粒度（2 MB）带来的内部碎片**。下面建立精确的代价模型进行定量检验：

1. **单位 Token 的均摊 VMM 映射开销**：
   设单个 CUDA VMM 物理页大小为 $P_{\text{vmm}} = 2\text{ MB}$，一次跨进程物理页获取 + `cuMemMap` + `cuMemSetAccess` 的系统调用总延迟为 $t_{\text{map}}$（典型实测值在数十至百余微秒量级，例如 $t_{\text{map}} \approx 80\;\mu\text{s}$）。
   以典型的 Llama-3-8B（或 Qwen3-8B，GQA 架构，$L = 32$ 层，$H_{\text{kv}} = 8$ 个 KV 头，$d_h = 128$，BF16 每元素 $2\text{ B}$）为例，单个 Token 在全部层的 KV Cache 占用字节数为：

$$s_{\text{tok}} = 2 \cdot L \cdot H_{\text{kv}} \cdot d_h \cdot b_{\text{elem}} = 2 \times 32 \times 8 \times 128 \times 2\text{ B} = 131{,}072\text{ B} = 128\text{ KB/token}$$

   若 `kvcached` 按单层或多层连续虚拟池统一映射，每分配一个 $2\text{ MB}$ 物理块可容纳的 KV Token 容量为：

$$N_{\text{tok/chunk}} = \frac{P_{\text{vmm}}}{s_{\text{tok}}} = \frac{2048\text{ KB}}{128\text{ KB}} = 16\text{ tokens（全层视图）}$$

   （注：若按层独立映射，每层单 Token 为 $4\text{ KB}$，单层一个 $2\text{ MB}$ 页可容纳 $512$ 个 Token，此时跨 $32$ 层一次扩展对应 $32 \times 2\text{ MB} = 64\text{ MB}$，共容纳 $512$ 个 Token。）
   无论采用哪种视图，只要以 $N_{\text{tok/chunk}}$ 为扩展批量，均摊到每个生成 Token 上的 VMM 映射开销为：

$$t_{\text{vmm/tok}} = \frac{t_{\text{map}}}{N_{\text{tok/chunk}}}$$

   以全层聚合映射计，$t_{\text{vmm/tok}} = 80\;\mu\text{s} / 16 = 5\;\mu\text{s/token}$，相较于典型解码单步耗时（TPOT $\approx 15\text{–}40\text{ ms}$）占比不足 **$0.03\%$**；且通过后台异步预映射（pre-mapping watermarks），该延迟可从关键推理路径中几乎完全隐藏！

2. **与传统模型换出/重载（Weight Swapping）的延迟对比**：
   设模型权重大小为 $W$（例如 8B BF16 约 $16\text{ GB}$），PCIe Gen5 有效 H2D 带宽为 $B_{\text{PCIe}} \approx 50\text{ GB/s}$：

$$T_{\text{swap}} = \frac{W}{B_{\text{PCIe}}} + T_{\text{init}} \ge \frac{16\text{ GB}}{50\text{ GB/s}} = 320\text{ ms}\text{（70B 模型则达 }2.8\text{ s 以上）}$$

   而 `kvcached` 的气球收缩与重映射仅操作 GPU 页表，**零物理数据拷贝（zero data movement）**，即使一次性弹性转移 $16\text{ GB}$（$8{,}192$ 个 2 MB 页）的空闲 KV 空间，按需增量映射的瞬时首次响应延迟仍保持在亚毫秒级，比权重换入快 **2–3 个数量级**。

3. **2 MB VMM 物理页 vs PagedAttention 逻辑块的内部碎片约束**：
   若引擎的 PagedAttention 逻辑页大小对应单个 Token 块占用 $s_{\text{blk}} \ll P_{\text{vmm}}$（如 `page_size=16` 对应单层仅 $64\text{ KB}$），当活跃逻辑块稀疏散布在多个 2 MB 物理页上时，只要某个 2 MB 物理页内**哪怕仅有 1 个逻辑块仍被长连接占用**，该 2 MB 物理页就无法被 `cuMemUnmap` 回收（即经典 OS 的“页钉扎 / Page Pinning”碎片问题）。设平均每个 2 MB 物理页包含 $M_{\text{blk}}$ 个逻辑块，若采用随机分配策略，在负载占用率为 $u$ 时，一个 2 MB 物理页完全空闲（可回收）的概率仅为：

$$P_{\text{reclaimable}} = (1 - u)^{M_{\text{blk}}}$$

   当 $M_{\text{blk}} = 32$ 且 $u = 0.2$ 时，随机分配下可回收页比例仅 $(0.8)^{32} \approx 0.08\%$！因此，`kvcached` 必须与引擎的块分配器协同采用 **紧凑优先（Compaction / Best-Fit Physical-Chunk Locality）分配策略**——优先从已部分占用的 2 MB 物理块中分配新逻辑块，将零散生命周期的请求聚集在少数物理块内，使未触及的 2 MB 物理页保持整页空闲以实现高效气球回收。

### (d) 生产验证、局限性与 Seminar 深度讨论

**生产成果**：Prism 的核心驱动 `kvcached` 现已开源并无缝接入 SGLang 与 vLLM，在 **10,000+ GPUs** 的真实生产推理集群中稳定运行，显著提升了多模型共置场景下的 GPU 显存利用率与 SLO 达标率。

**核心局限与系统边界**：
1. **单维度虚拟化风险（显存弹性 ≠ 算力隔离）**：当两个共置模型在 Prism 的显存气球下同时高并发运行时，它们在 HBM 容量上实现了完美共享，但在 **SM/TPC 算力与 HBM 带宽** 上仍依赖底层 MPS 或默认时间片调度——此时若模型 A 涌入大量长 Prefill，模型 B 的解码 TPOT 依然会遭遇严重的计算干扰。因此，**Prism（显存层虚拟化）+ LithOS（算力与功耗层虚拟化）** 的双层正交组合才是完整的 GPU 多租户操作系统蓝图。
2. **层间切分与页对齐约束**：随着模型向 MoE 或超长上下文演进，如何协调跨卡张量并行（TP）下多张 GPU 上 `kvcached` 的同步气球伸缩（避免 8 张 TP 卡中 7 张分配成功而 1 张触发背压导致分布式死锁），是集群级部署必须解决的分布式一致性问题。

> **Seminar 讨论问题（Prism）**：
> 1. 若某租户请求长时间保持多轮对话（Multi-turn Chat）并依赖 RadixAttention 前缀缓存常驻 HBM，在全局显存紧张触发 `kvcached` 气球回收时，系统应该如何在“驱逐模型 B 的热前缀缓存（增加模型 B 未来重算 TTFT）”与“拒绝/延迟模型 A 的新到达请求”之间制定跨租户公平定价或效用函数？
> 2. 对比 `kvcached` 基于 CUDA VMM（2 MB 页）的动态映射方案与硬件 Unified Memory（`cudaMallocManaged` + 缺页迁移），为什么生产级多 LLM 服务引擎宁愿自己维护用户态气球驱动，也不敢依赖硬件自动缺页？

---

## <span class="step-badge">Step 4</span> 选读精要：Fork in the Road (OSDI 2025) 与 Serverless GPU 冷启动解剖

**选读论文**：*Fork in the Road: Reflections and Optimizations for Cold Start Latency in Production Serverless Systems*（Xiaohu Chai 等，清华大学 / 蚂蚁集团 / 上海交通大学，OSDI 2025）

为什么在讲授多租户 GPU 服务的 Lecture 18 中，Christos Kozyrakis 特意将一篇来自蚂蚁集团 **AFaaS**（Ant FaaS，已稳定运行 18 个月以上的生产级 Serverless 平台）的 CPU 无服务器冷启动论文列为选读？

因为当共置模型数量远超单机 GPU 物理显存总容量（即便启用了 Prism 显存气球，也无法将数百个长尾模型的权重全部常驻 HBM）时，多租户推理集群本质上就演变为 **Serverless GPU / Serverless LLM 系统**：绝大多数冷门模型处于缩容至零（scale-to-zero）或挂起状态，请求到达瞬间必须经历完整的冷启动路径。

### 学术界盲区 vs 生产级冷启动的三大真实瓶颈

论文指出，学术界以往大量工作（如各种 `fork` 模板容器、CRIU 内存快照恢复机制）在隔离的微基准测试中往往宣称实现了亚 10 毫秒冷启动；然而一旦部署到超大规模生产环境，端到端冷启动延迟依然高达**数百毫秒至数秒**。作者系统解剖了真实生产中长期被忽视的三大延迟根源，并给出 AFaaS 的全栈优化方案：

| 生产冷启动三大瓶颈（AFaaS / OSDI 2025） | 传统 CPU Serverless 中的根源与 AFaaS 解法 | 精准映射到 Serverless GPU / Multi-LLM 冷启动 |
| :--- | :--- | :--- |
| **1. 控制面路径延迟（Control Path Latency）** | 调度器选点、元数据查询、多跳 RPC、容器编排与节点代理通信堆叠导致数十至数百毫秒开销。AFaaS 引入精简的 **FRI（Function Runtime Interface）** 裁剪控制面冗余交互，缩短关键路径。 | 集群级 KV/模型感知路由器选卡、跨节点调度决策、GPU 设备插件分配、CUDA Context 初始化（`cuCtxCreate` 常耗时 $100\text{–}300\text{ ms}$）以及多卡推理下的 NCCL 通信域重建（耗时可达秒级）。 |
| **2. 并发资源竞争延迟（Resource Contention Latency）** | 高并发突发扩容时，大量新实例同时缺页中断、争抢 CPU 调度、OS 页表锁（`mmap_lock`）及存储 I/O 带宽，导致延迟随并发度非线性恶化。 | 对应 Prism 中的 **bursty-group** 同步冷启动：当一组关联模型同时被唤醒，多个进程并发从 NVMe SSD / 分布式存储 / Host DRAM 通过共享 **PCIe 根复合体（Root Complex）** 与 **CPU-DRAM 通道** 拉取几十 GB Safetensors 权重，引发严重的 I/O 拥塞与主机页缓存锁竞争。 |
| **3. 用户代码初始化延迟（User Code Initialization Latency）** | 应用依赖导入、运行时预热与对象初始化，面临“保留温热快照占内存”与“冷启动重新初始化耗时间”的根本权衡。 | LLM 引擎拉起过程中的 **Python/PyTorch 模块加载、模型权重反序列化与量化重排、KV Pool 显存预分配、FlashInfer/Triton JIT 内核编译**，以及最耗时的 **CUDA Graph 逐 Batch-Size 捕获（常耗时数秒至十几秒）**。 |

<div markdown="1" class="intuition-box">
<div class="box-label">跨领域系统启示：构建毫秒级 Serverless LLM 的三层防线</div>

将 *Fork in the Road* 的生产方法论与本讲的 *LithOS*、*Prism* 融合，即可勾勒出完整的 Serverless LLM 冷启动优化栈：
1. **消灭控制面与 CUDA Context 延迟**：常驻预热 GPU Worker 进程池（保持 CUDA Context 与 NCCL 通信组常驻），通过 `kvcached` 的 `cuMemMap` 仅切换虚拟页映射而非销毁重建进程。
2. **缓解并发 I/O 竞争**：采用分级权重缓存（Host Pinned DRAM + GPUDirect Storage / RDMA P2P 权重广播）并对同步冷启动任务实施带宽整形与分块流水线加载（按 Layer 边加载边执行前几层 Prefill）。
3. **破解初始化权衡**：将 CUDA Graph 捕获改为后台异步增量捕获（冷启动瞬间先用 Eager Mode 接管首包 TTFT），同时复用持久化编译缓存（AOT-compiled FlashInfer / TensorRT 算子库），避免将数秒级初始化暴露在首请求关键路径上。
</div>

---

## <span class="step-badge">Step 5</span> 与 CS349D-MiniEngine 课程作业的架构衔接

回头审视本课程的实战引擎 **`CS349D-MiniEngine`**（尤其是 Milestone 2 引入的分页显存池 `miniengine/kv_memory_pool.py`），我们可以清晰看到单租户教学引擎与生产级多租户基础设施之间的精确代码级接口边界：

```python
# 摘自 upstream-miniengine/miniengine/kv_memory_pool.py（核心设计要点）
class KVMemoryPool:
    """Pre-allocated paged KV cache pool.
    Per layer we keep two tensors:
        K, V : (num_pages, page_size, num_kv_heads, head_dim)
    Page 0 is reserved as a graph-padding scratch sink.
    The cache itself never reallocates.
    """
    SCRATCH_PAGE = 0  # never handed out — graph padding writes here
```

如果今天要求你在同一张 GPU 上同时部署**两个独立的 `MiniEngine` 进程**（分别服务 Qwen3-4B 通用对话模型与一个微调代码模型），直接运行现有代码会立即暴露出本讲三大论文所针对的所有真实痛点：

1. **静态显存池冲突（呼应 Prism / `kvcached`）**：`KVMemoryPool.__init__` 一次性按固定 `num_pages` 分配了全部 `K, V` 物理张量并明确声明 *"the cache itself never reallocates"*。两进程共存时只能硬编码各自减半 `num_pages`，瞬间损失统计复用增益。若将底层张量替换接入 **`kvcached`**：
   - `KVMemoryPool` 的逻辑形状 `(max_num_pages, page_size, num_kv_heads, head_dim)` 与 `SCRATCH_PAGE = 0` 的虚拟地址保持**完全不变**——这意味着 `flash_attn_with_kvcache` 的 block table 逻辑与已捕获的 **CUDA Graph 无需任何改动**！
   - 仅需将 `SCRATCH_PAGE = 0` 对应的首个 2 MB 物理页保持常驻映射（pinned），其余页索引由 `kvcached` 随 `allocate()` / `free()` 调用按 2 MB 粒度动态 `cuMemMap` / `cuMemUnmap`，并将分配器改为物理块聚合策略以防 2 MB 页碎片化。
2. **Prefill/Decode 跨进程算力干扰（呼应 LithOS）**：当进程 A 在 `miniengine/scheduler.py` 中调度一个长 Prompt Prefill（即使开启了 Milestone 3 的 Chunked Prefill），其发射的大矩阵 GEMM 与 Attention 内核仍会与进程 B 的低延迟 Decode 内核在默认 CUDA 驱动队列或 MPS 中相互抢占 SM。将两进程托管于 **LithOS** 之下，通过 TPC 掩码隔离与透明内核原子化，即可在无需修改 `miniengine/engine.py` 任何一行 PyTorch 代码的前提下，将进程 B 的 TPOT P99 尾延迟锁定在单 Atom 边界内。
3. **跨进程前缀缓存与冷启动（呼应 Milestone 4 HiCache 与 Fork in the Road）**：当物理 HBM 在全局高压下触发气球回收时，`miniengine/radix_cache.py` 中的冷前缀叶节点应优先成为气球收缩的驱逐候选，并可进一步卸载至 Milestone 4 的分层主机内存缓存（HiCache）而非直接丢弃，从而在多租户弹性与长上下文命中率之间取得帕累托最优。

---

## <span class="step-badge">Step 6</span> 核心总结与 Seminar 进阶思考题

<div markdown="1" class="takeaway">
<div class="box-label">Lecture 18 全景核心要点（Takeaways）</div>

1. **多租户效率的数学本质**：面对低占空比与突发流量，静态切分的峰值冗余随租户数 $K$ 线性增长（$O(K)$），而弹性共享池在低相关性下可将冗余压缩至 $O(\sqrt{K})$；但生产集群存在 **bursty-group 相关性（$\rho > 0$）**，需要放置调度与弹性底层机制协同发力。
2. **算力与功耗 OS 化（LithOS）**：真正的 GPU OS 必须打破硬件非抢占黑盒。LithOS 通过驱动层透明拦截，以 **TPC 调度与窃取** 解决空间孤岛，以 **Kernel Atomizer** 将尾延迟压制至微秒级单 Atom 边界（推理混部尾延迟降 $13\times$ vs MPS），以 **Right-Sizing**（省 $25\%$ 算力）与 **功耗管理**（省 $25\%$ 能耗）榨干硬件边际效率。
3. **显存弹性化（Prism / `kvcached`）**：通过 CUDA VMM（`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap`）解耦虚拟地址与 2 MB 物理 HBM 页，在保持 vLLM / SGLang / MiniEngine 静态张量与 CUDA Graph 零侵入兼容的前提下，以“显存气球”统一空间共享与时间复用，消除静态切分碎片与秒级模型换入停顿。
4. **冷启动全栈视角（Fork in the Road）**：当模型规模超越显存池上限步入 Serverless GPU 阶段，真正的瓶颈不仅在于快照或 `fork` 机制本身，更在于**控制面路径**、**并发 I/O 与锁竞争**以及**引擎运行时初始化（CUDA Context / CUDA Graph / JIT）**三大生产级隐性延迟。
</div>

### Seminar 量化与系统设计思考题

{% details 思考题 1：Bursty-Group 相关性对多模型集群容量的定量影响 %}
某推理集群计划托管 $K = 16$ 个同规模 LLM 模型，每个模型的瞬时 KV Cache 需求均值 $\mu = 4\text{ GB}$，标准差 $\sigma = 6\text{ GB}$（即 $\text{CV} = 1.5$），SLO 要求 $99\%$ 时刻不发生显存溢出（取 $z_\alpha = 2.33$）。忽略模型权重占位差异，请计算并比较以下三种部署方案所需的总 KV Cache 显存容量：
1. **静态独立切分**（每个模型固定预留其 $99\%$ 分位显存）；
2. **完全独立突发假设（$\rho = 0$）**下的 Prism 共享显存气球池；
3. **强 Bursty-Group 相关性（$\rho = 0.25$）**下的 Prism 共享显存气球池。

基于计算结果，如果单台 GPU 仅能提供 $128\text{ GB}$ 共享 KV 池，系统架构师应如何设计跨节点模型放置策略？

**参考解答**：
1. **静态独立切分**：
   单模型需 $\mu + z_\alpha \sigma = 4 + 2.33 \times 6 = 17.98\text{ GB}$。
   $16$ 个模型总需求：$C_{\text{static}} = 16 \times 17.98 = 287.68\text{ GB}$。
2. **完全独立共享池（$\rho = 0$）**：

$$C_{\text{shared}}(0) = 16 \times 4 + 2.33 \times 6 \times \sqrt{16} = 64 + 55.92 = 119.92\text{ GB}$$

   相比静态切分节省率高达 $1 - 119.92/287.68 = 58.3\%$（节省比 $2.40\times$），单台 $128\text{ GB}$ 共享池即可完全容纳！

3. **Bursty-Group 相关性共享池（$\rho = 0.25$）**：

$$\sqrt{K + K(K-1)\rho} = \sqrt{16 + 16 \times 15 \times 0.25} = \sqrt{76} \approx 8.718$$

$$C_{\text{shared}}(0.25) = 64 + 2.33 \times 6 \times 8.718 \approx 64 + 121.88 = 185.88\text{ GB}$$

   虽然仍比静态切分节省 $35.4\%$，但已显著超出单台 $128\text{ GB}$ 共享池容量！
4. **架构启示**：切勿将属于同一个 Bursty-Group（高正相关 $\rho$，如同一 Agent 应用链路的上下游模型）的模型盲目堆叠到同一张 GPU 上。集群放置调度器应当基于历史共现矩阵（co-occurrence / correlation matrix），采用**负相关或低相关混部（anti-correlated co-location）**，将同一 Bursty-Group 内的模型打散到不同节点，每个节点混合放置不同业务线或不同时区峰值的模型，才能把单机有效 $\rho$ 压低至接近 $0$，最大化 Prism 气球的统计复用收益。
{% enddetails %}

{% details 思考题 2：LithOS Kernel Atomizer 的原子切分粒度与波尾量化计算 %}
假设一块 GPU 共有 $M = 64$ 个 TPC，每个 TPC 在执行某大型训练 GEMM 内核时可并发驻留 $w = 4$ 个 Thread Blocks，单波 Thread Blocks 执行时间 $t_w = 50\;\mu\text{s}$。该 GEMM 内核共发射 $G = 20{,}480$ 个 Thread Blocks。现 LithOS 拦截该内核进行原子化，已知单次 Atom 发射的软件开销 $c_{\text{launch}} = 3\;\mu\text{s}$，调度器抢占响应开销 $T_{\text{sched}} = 15\;\mu\text{s}$。
1. 不进行原子化时，该内核的完整执行时长（即最坏 HoL 阻塞延迟）是多少？
2. 若强行将原子粒度设为 $b = 300$ 个 Thread Blocks，计算此时由于波尾量化（wave quantization）与发射开销共同导致的总吞吐损耗百分比。
3. 若要求共置的在线推理任务最坏抢占延迟不超过 $200\;\mu\text{s}$，且 GEMM 吞吐损耗尽可能小，最优的原子大小 $b^*$ 应选为多少？此时实际吞吐损耗与最坏抢占延迟分别是多少？

**参考解答**：
1. **无原子化执行时长**：
   单满波容纳 $M \cdot w = 64 \times 4 = 256$ 个 Thread Blocks。总波数为 $20{,}480 / 256 = 80$ 波。

$$T_{\text{kernel}} = 80 \times 50\;\mu\text{s} = 4{,}000\;\mu\text{s} = 4.0\text{ ms}$$

2. **$b = 300$ 时的灾难性波尾量化损耗**：
   每个 Atom 需要执行 $\lceil 300 / 256 \rceil = 2$ 波（第 2 波中仅 $44$ 个 Thread Blocks 有效，浪费了 $212$ 个槽位！），单 Atom 耗时 $2 \times 50 + 3 = 103\;\mu\text{s}$。
   总 Atom 数为 $\lceil 20{,}480 / 300 \rceil = 69$ 个（前 68 个各 $300$ 块，最后 1 个 $80$ 块耗 1 波 $+3\;\mu\text{s}$）。
   总耗时 $T_{\text{total}} = 68 \times 103 + 53 = 7{,}057\;\mu\text{s}$，相对 $4{,}000\;\mu\text{s}$ 的吞吐损耗高达 **$(7{,}057 - 4{,}000)/4{,}000 = 76.4\%$**！这说明原子化必须严格对齐硬件波宽 $M \cdot w$。
3. **最优原子粒度 $b^*$**：
   令 $b = k \cdot (M \cdot w) = 256k$ 以彻底消除波尾量化。抢占延迟约束要求：

$$k \cdot t_w + T_{\text{sched}} \le 200\;\mu\text{s} \implies 50k + 15 \le 200 \implies k \le 3.7$$

   取最大整数 $k^* = 3$，即最优原子大小为 $b^* = 3 \times 256 = 768$ 个 Thread Blocks。
   - 此时最坏抢占延迟：$T_{\text{preempt}} = 3 \times 50 + 15 = 165\;\mu\text{s} \le 200\;\mu\text{s}$（相比 $4.0\text{ ms}$ 降低 $24.2\times$）。
   - 共切分为 $\lceil 20{,}480 / 768 \rceil = 27$ 个 Atoms（前 26 个各 3 波，最后 1 个 2 波），总耗时 $26 \times (150 + 3) + (100 + 3) = 4{,}081\;\mu\text{s}$，吞吐损耗仅 **$(4{,}081 - 4{,}000)/4{,}000 = 2.02\%$**！
{% enddetails %}

{% details 思考题 3：Prism (kvcached) 物理块碎片化与 MiniEngine 分配器协同改造 %}
假设我们在 `CS349D-MiniEngine` 中运行 Qwen3-4B（$L=36$ 层，$H_{\text{kv}}=8$，$d_h=128$，BF16），设定 `page_size = 16` 个 Token。如果将 `KVMemoryPool` 迁移至基于 `kvcached` 的 CUDA VMM（物理页粒度 $P_{\text{vmm}} = 2\text{ MB}$），并采用**按层独立的 K/V 虚拟数组**：
1. 计算单层内 1 个 K 逻辑页（16 个 Token）占用的字节数，以及单个 $2\text{ MB}$ CUDA VMM 物理页可容纳多少个逻辑页（$M_{\text{blk}}$）。
2. 若系统当前总 KV 逻辑页占用率为 $u = 15\%$，但在高并发短/长请求交替到达后，逻辑页以均匀随机方式分布在所有已映射的 2 MB 物理页上，计算能够被 `cuMemUnmap` 回收的整空 2 MB 物理页的期望比例。
3. 针对该退化现象，你应该如何修改 `KVMemoryPool` 中的空闲页列表（free list）数据结构与 `SCRATCH_PAGE = 0` 的映射策略，使气球能够高效收缩？

**参考解答**：
1. **单层单逻辑页占用与 $M_{\text{blk}}$**：
   单层 1 个 K 逻辑页大小：

$$s_{\text{blk}} = \text{page\_size} \times H_{\text{kv}} \times d_h \times 2\text{ B} = 16 \times 8 \times 128 \times 2\text{ B} = 32{,}768\text{ B} = 32\text{ KB}$$

   单个 $2\text{ MB}$ CUDA VMM 物理页可容纳逻辑页数：

$$M_{\text{blk}} = \frac{2{,}048\text{ KB}}{32\text{ KB}} = 64\text{ 个逻辑页}$$

2. **随机分配下的整页可回收比例**：

$$P_{\text{reclaimable}} = (1 - u)^{M_{\text{blk}}} = (0.85)^{64} \approx 3.04 \times 10^{-5}\text{（几乎为 0！）}$$

   这意味着即便模型实际上只用了 $15\%$ 的显存，由于剩余 $85\%$ 的空闲逻辑页碎裂在每一个 2 MB 物理块内部，气球驱动几乎一页也回收不了，弹性机制彻底失效！
3. **MiniEngine 分配器协同改造**：
   - **两级物理块感知空闲表（Chunk-Aware Best-Fit Free List）**：将原来的扁平 `free_pages` 栈改造为按 2 MB 物理块编号（`chunk_id = page_id // 64`）分组的优先队列。每次 `allocate()` 优先从**已映射且剩余空闲槽位最少（最满但未满）的物理块**中分配逻辑页（Best-Fit / Highest-Utilization First）；同时在跨进程压力触发回收时，可对仅剩 1–2 个活跃逻辑页的“稀疏物理块”执行轻量级片内拷贝整理（KV page compaction，同步更新对应请求的 block table），整块腾空后立即 `cuMemUnmap`。
   - **固定映射 `SCRATCH_PAGE = 0`**：由于 CUDA Graph 静态绑定了 Page 0 的虚拟地址，必须将 `chunk_id = 0` 标记为 `PINNED` 永不 `cuMemUnmap`（并且优先把常驻的 System Prompt 前缀页也打包放入 `chunk_id = 0` 的其余 63 个槽位，避免白白浪费一个 2 MB 物理页）。
{% enddetails %}

{% details 思考题 4：融合 LithOS + Prism + Fork in the Road 的 Serverless 多模型架构设计 %}
假设你需要为一个拥有 500 个企业级定制微调 LLM（尺寸分布在 7B–32B）的云厂商设计一套多租户 GPU 推理平台。流量呈现典型的 **Bursty-Group** 特征：任意时刻仅约 30 个模型活跃，但突发热点每 5 分钟切换一次，要求热态模型 TPOT P99 $< 40\text{ ms}$，冷启动模型 TTFT P99 $< 800\text{ ms}$。
请综合运用 Lecture 18 三篇论文的核心原语，给出你在以下四个系统边界的协同设计决策，并指出最可能被忽视的一个隐藏性能陷阱：
1. 显存层（热模型共置与权重/KV 弹性边界）；
2. 算力层（热模型解码与新唤醒模型长 Prefill / 权重反序列化之间的干扰隔离）；
3. 冷启动控制面与数据面（规避 AFaaS 揭示的三大冷启动延迟）；
4. 隐藏陷阱分析。

**参考解答**：
1. **显存层（Prism / `kvcached` 统一池）**：单台 8×H100 节点通过 `kvcached` 将 640 GB HBM 统一虚拟化；热态活跃模型的权重与动态 KV 共享物理页池，温态模型权重保留在节点大容量 Host Pinned DRAM（如 2 TB）中，当新热点进入时，气球驱动优先驱逐空闲模型的冷前缀 KV 页并 `cuMemUnmap`，将腾出的 2 MB 物理页秒级重映射到新模型虚拟空间。
2. **算力层（LithOS TPC 隔离 + 内核原子化）**：单卡内划分低延迟 Decode 优先级队列与高吞吐 Prefill 队列；利用 LithOS 的 **Kernel Atomizer** 切分长上下文 Prefill 内核，使共置热模型的解码迭代抢占延迟 $< 100\;\mu\text{s}$，确保 TPOT P99 $< 40\text{ ms}$；同时利用 **Right-Sizing** 回收访存受限解码任务多余的 TPC，供异步加载/解压缩或并行 Prefill 使用。
3. **冷启动路径（AFaaS 三大瓶颈治理）**：
   - *控制面*：预置常驻 GPU Worker 进程池（CUDA Context 与 NCCL 通信域永不销毁），借助类似 FRI 的精简本地 RPC 将调度指令压缩至 $< 5\text{ ms}$；
   - *并发竞争*：对同属一个 Bursty-Group 的模型做跨节点分散放置，并用分层流水线 DMA（边按层 H2D 传输第 $l+1$ 层权重、边计算第 $l$ 层 Prefill）打散 PCIe 带宽尖峰；
   - *用户初始化*：权重以预先对齐 GPU 张量布局的二进制镜像（跳过 Safetensors/PyTorch 反序列化与转置）直接 DMA 到已映射的 VMM 地址，首包使用 Eager Mode 直接推理（跳过数秒级 CUDA Graph 捕获），待后续请求到达再在后台异步捕获 CUDA Graph。
4. **最易被忽视的隐藏陷阱——PCIe/HBM 带宽共享引发的“静默解码抖动”**：
   即便 LithOS 完美隔离了 TPC、Prism 完美实现了零碎片物理页重映射，当冷启动模型以 $50\text{ GB/s}$ 速率通过 DMA 向 HBM 疯狂灌入 32B 权重，并伴随大量 L2/HBM 写流量时，会与同一张卡上热模型的 Decode 访存流争抢 **HBM 显存控制器与 L2 Cache 容量**（以及 PCIe/NVLink 互连带宽），在看似算力未满的情况下悄然拉高热模型的 TPOT 尾延迟。解决该陷阱需要对 H2D 权重加载流实施 **Pacing（带宽限速/令牌桶整形）** 或将其与 Decode 阶段错峰调度。
{% enddetails %}
