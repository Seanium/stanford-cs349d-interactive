在 Stanford CS349D（Spring 2026，*AI Inference Infrastructure*）课程体系中，第 18 讲（Mon Jun 1：**Multi-tenancy**，位于 Week 9 压轴位置，同步对应 **Milestone 4 交付截止节点**，衔接下节 Lecture 19 Project Presentations）承接 [Lecture 01：推理导论与 Clockwork](../lec01-introduction/)、[Lecture 03：现代推理引擎](../lec03-serving-engines/)、[Lecture 06：Prefill-Decode 分离](../lec06-disaggregation/)、[Lecture 09：长上下文缓存管理](../lec09-context-management/)、[Lecture 14：前缀感知路由与负载均衡](../lec14-routing-balancing/) 与 [Lecture 17：大规模 RL 推理](../lec17-rl-serving/)，聚焦生产级多租户 GPU 推理的核心系统难题：**如何在单卡算力与 HBM 硬件成本高企、单位 Token 价格持续下探的双重挤压下，安全、低延迟且高利用率地在同一物理 GPU 集群上共置数十至数百个异构大语言模型（LLM）及混合训练/推理任务**。

本讲围绕 `schedule.js` 指定的三篇前沿系统文献展开完整精研、数学建模与源码级工程综合，并打通至课程实战引擎 `CS349D-MiniEngine` 的多租户改造与 [Milestone 4 高阶赛道](../milestone4-advanced/) 衔接：

| 课程属性 | 文献标题与作者 | 发表 / 链接 | 核心系统与工程贡献 |
| :--- | :--- | :--- | :--- |
| **必读 I** | *LithOS: An Operating System for Efficient Machine Learning on GPUs*（Patrick H. Coppock, Brian Zhang, Eliot H. Solomon, Vasilis Kypriotis, Leon Yang 等；Carnegie Mellon University & Meta） | SOSP 2025，[`arXiv:2504.15465`](https://arxiv.org/abs/2504.15465) | 基于 Rust 的透明 GPU OS 拦截层：**单 TPC 级空间调度与窃取**、**硬件对齐透明内核原子化**（Kernel Atomizer）、**轻量级硬件右尺寸化**与**透明功耗管理**；多模型推理尾延迟较 MPS 降 **13×**，算力与能耗均节省 **25%** |
| **必读 II** | *Prism: Cost-Efficient Multi-LLM Serving via GPU Memory Ballooning*（Shan Yu, Yifan Qiao, Mingyuan Ma, Yangmin Li, Shuo Yang 等；UC Berkeley 等） | [`arXiv:2505.04021`](https://arxiv.org/abs/2505.04021)（开源 [`kvcached`](https://github.com/ovg-project/kvcached)） | 揭示生产集群 **Bursty-Group** 突发规律；提出基于 CUDA VMM 的 GPU **显存气球**驱动 `kvcached` 与两级跨模型调度，统一空间与时间复用；已在 **10,000+ GPUs** 生产部署，TTFT SLO 达标率提升最高 **3.3×**，成本降低 **>2×** |
| **选读** | *Fork in the Road: Reflections and Optimizations for Cold Start Latency in Production Serverless Systems*（Xiaohu Chai, Tianyu Zhou, Keyang Hu 等；蚂蚁集团、清华大学、上海交通大学） | USENIX OSDI 2025，[`osdi25/chai-xiaohu`](https://www.usenix.org/conference/osdi25/presentation/chai-xiaohu) | 基于 18 个月超大规模生产 Serverless 平台 **AFaaS** 复盘，打破“唯快 `fork` 论”，系统解剖**控制面路径**、**并发资源竞争**与**用户代码初始化**三大冷启动瓶颈，为 Serverless GPU / `cudaCheckpoint` 快照分叉提供端到端工程戒律 |

---

## 1. 第一性原理：GPU 多租户的系统断层与统计复用数学模型

在大规模模型推理云平台（如 Hugging Face、阿里云、Novita AI、Hyperbolic 等真实生产环境）中，服务提供商必须同时维持数十、数百乃至数千个模型的全天候在线可用性——其中既包含少量高流量旗舰模型，也包含海量低频但关键的长尾定制模型与微调模型。生产集群的长期追踪数据显示，大量长尾在线模型的平均 GPU **占空比**（Duty Cycle）长期低于 **30%**；然而一旦用户突发请求到达，服务等级目标（SLO）仍要求亚秒级首字延迟（TTFT）与几十毫秒级单步生成延迟（TPOT）。

若按最简单的“一模型一卡”静态独占模式部署，集群将承受超过 70% 的巨额硬件闲置成本；但一旦工程师试图将多个 LLM 服务实例，或将在线低延迟推理（Latency-Critical Inference）与高吞吐批处理/后台训练（Throughput-Oriented Training）混部在同一张物理 GPU 上，现代 GPU 软硬件栈会立刻暴露出深刻的结构性断层。

### 1.1 为什么 CPU 操作系统的虚拟化原语不能直接照搬到 GPU？

经过半个世纪的演进，CPU 操作系统之所以能够丝滑支撑数百个多租户进程共享同一颗多核处理器，依赖两大成熟硬件-软件协同原语：**微秒级时间片抢占**（基于时钟中断与极轻量级的通用寄存器上下文切换）与**按需分页虚拟内存**（基于 4 KB 硬件页表、TLB 与缺页异常）。然而，GPU 的微架构自诞生之初便以**极致数据并行吞吐**为第一设计目标，与 CPU 存在根本性范式背离：

1. **计算平面的非抢占性与巨型片上上下文**：
   现代 NVIDIA 数据中心 GPU（如 A100/H100）的单个流式多处理器（SM）配备高达 $256\text{ KB}$ 的超大寄存器文件与高达 $164\text{–}228\text{ KB}$ 的共享内存/L1 SRAM。一张 H100 SXM（132 个 SM）的片上活跃寄存器与共享内存状态总量超过 **$60\text{ MB}$**，比单核 CPU 的数 KB 寄存器上下文高出四个数量级。在硬件层中断、保存并恢复全部活跃线程块（Thread Block / CTA）的微架构状态代价极高。因此，现役 GPU 默认执行**协作式非抢占**（Run-to-Completion）调度模型：一旦 GigaThread Engine 将一个包含数千个 Thread Blocks 的巨型内核（如长序列 Prefill GEMM 或训练反向传播算子）派发至硬件队列，上层驱动与操作系统便丧失在内核执行中途细粒度抢占或动态回收部分计算单元的能力。
2. **显存平面的静态锁死与高昂缺页代价**：
   尽管自 Pascal 架构起 NVIDIA GPU 提供了统一内存（Unified Memory，`cudaMallocManaged`）的硬件缺页中断支持，但一旦推理内核触及未驻留物理页，硬件缺页异常会触发经由 PCIe 总线向主机端发起的按需页迁移，延迟动辄数十微秒至数毫秒。对于高度受限于显存带宽（Memory-Bound）的 LLM 自回归 Decode 阶段，哪怕极低频率的缺页抖动都会直接击穿 TPOT SLO。为了彻底规避运行期 `cudaMalloc` 的全局同步阻塞、碎片化与缺页抖动，vLLM、SGLang、TensorRT-LLM 以及本课程的 `MiniEngine` 均选择在进程启动时一次性静态买断整张卡 **85%–90%** 的物理 HBM 作为私有 KV Cache 池。这种应用层独占策略导致操作系统和容器编排层完全丧失跨进程动态调度与回收显存的能力。

下表系统对比了现有工业界 GPU 多租户方案在算力与显存维度上的机理与结构性局限：

| 机制 / 系统层级 | 资源切分维度 | 隔离粒度与实现机制 | 面向多租户 ML / LLM 推理的核心局限 |
| :--- | :--- | :--- | :--- |
| **CUDA 默认时间片**（Time-Slicing） | 时间复用 | 驱动级粗粒度上下文切换（毫秒级时间片 / 非抢占内核） | 巨型内核完全垄断硬件队列直至结束，造成严重**队头阻塞**（HoL Blocking），在线 Decode P99 尾延迟失控 |
| **NVIDIA MPS**（Multi-Process Service） | 空间 + 时间共享 | 多进程共享单一 CUDA 上下文与硬件计算队列；仅提供粗粒度 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 静态线程比例上限 | 缺乏细粒度硬件空间（TPC）隔离与执行中段抢占；吞吐型大内核迅速占满硬件队列、L2 缓存与 HBM 带宽，导致共置推理 P99 尾延迟飙升数倍至十余倍 |
| **NVIDIA MIG**（Multi-Instance GPU） | 硬件静态空间切分 | 硬件级将 SM、L2、HBM 通道切分为固定拓扑切片（如 A100/H100 的 `1g`/`2g`/`3g`/`4g`/`7g`） | 分区拓扑刚性且必须在无活跃任务时静态重配（秒级开销并需排空在飞请求）；空闲切片锁死的算力与 HBM 无法动态借给相邻突发租户，显存与算力碎片率高 |
| **应用层模型换入换出**（Swapping / Offloading） | 显存时间复用 | 闲置时将模型权重卸载至 Host DRAM 或本地 SSD，请求到达时重新 H2D 加载 | 7B–70B 模型经 PCIe Gen5（实测有效带宽约 $50\text{–}64\text{ GB/s}$）重载耗时数百毫秒至数秒，并彻底销毁全部热态 Prefix KV Cache，直接击穿 TTFT SLO |

### 1.2 统计复用的数学本质与 Bursty-Group 相关性边界

多租户 GPU 基础设施的经济学根基在于**统计复用**（Statistical Multiplexing）。设单台共享 GPU（或同一节点共享资源池）上共置托管 $K$ 个异构模型/租户，每个模型 $i \in \{1, \dots, K\}$ 在观测窗口内的瞬时显存（或算力）需求为同分布随机变量 $V_i$，其均值为 $\mathbb{E}[V_i] = \mu$，标准差为 $\sigma$，**变异系数**（Coefficient of Variation）记为 $\text{CV} = \sigma / \mu$。为保证单模型以 $1 - \alpha$ 置信度不发生 SLO 违约（例如 99% SLO 对应正态分位数 $z_\alpha \approx 2.33$，99.9% SLO 对应 $z_\alpha \approx 3.09$），单模型峰值需求可近似表示为：

$$V_{i,\max} \approx \mu + z_\alpha \sigma = \mu (1 + z_\alpha\,\text{CV})$$

对比两种资源配置范式的总容量需求：

1. **静态独立切分**（Static Partitioning，如固定 MIG 或静态 `gpu_memory_utilization` 硬切分）：
   每个租户的闲置冗余无法互借，系统必须按各模型独立峰值之和预留物理容量：

$$C_{\text{static}} = \sum_{i=1}^{K} V_{i,\max} = K\mu (1 + z_\alpha\,\text{CV})$$

2. **弹性共享池**（Elastic Shared Pool，如 Prism 显存气球 + LithOS 动态 TPC 窃取）：
   所有共置租户共享同一个物理资源池，系统仅需按聚合随机变量 $S_K = \sum_{i=1}^{K} V_i$ 的 $1 - \alpha$ 分位数配置容量。由期望线性性，聚合均值严格等于各模型均值之和：

$$\mathbb{E}[S_K] = \sum_{i=1}^{K} \mathbb{E}[V_i] = K\mu$$

   设任意两个不同模型需求之间的皮尔逊相关系数为 $\rho = \text{Corr}(V_i, V_j) \in [-\frac{1}{K-1}, 1]$，则聚合方差为：

$$\mathrm{Var}(S_K) = \sum_{i=1}^{K} \mathrm{Var}(V_i) + \sum_{i \neq j} \mathrm{Cov}(V_i, V_j) = K\sigma^2 + K(K-1)\rho\sigma^2$$

   由此导出弹性共享池满足同等 $1 - \alpha$ SLO 所需的总物理容量：

$$C_{\text{shared}}(\rho) = K\mu + z_\alpha \sigma \sqrt{K + K(K-1)\rho} = K\mu \left(1 + z_\alpha\,\text{CV}\sqrt{\frac{1 + (K-1)\rho}{K}}\right)$$

将两者相除，得到共享池相对于静态切分的**容量压缩比**（Capacity Ratio）$\eta(K, \text{CV}, \rho) = C_{\text{shared}}(\rho) / C_{\text{static}}$：

$$\eta(K, \text{CV}, \rho) = \frac{1 + z_\alpha\,\text{CV}\sqrt{\frac{1 + (K-1)\rho}{K}}}{1 + z_\alpha\,\text{CV}}$$

考察该公式在三种典型相关性体制下的渐近行为（取长尾生产典型参数 $\text{CV} = 1.5$，$z_\alpha = 2.33$，即 $z_\alpha\,\text{CV} \approx 3.50$，峰值约为均值的 $4.5\times$）：

| 负载相关性体制 | 峰值缓冲项阶数 | $K = 4$ 容量压缩比 $\eta$ | $K = 16$ 容量压缩比 $\eta$ | $K \to \infty$ 渐近下界 | 工程与架构含义 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **独立突发**（$\rho = 0$） | $O(\sqrt{K})$ | **61.1%**（省 38.9%） | **41.7%**（省 58.3%） | $\frac{1}{1 + z_\alpha\,\text{CV}} \approx \mathbf{22.2\%}$ | 峰值缓冲按 $1/\sqrt{K}$ 坍缩，共享池容量逼近均值之和 $K\mu$ |
| **弱相关 Bursty-Group**（$\rho = 0.25$） | $O(\sqrt{\rho}\,K)$ | **73.6%**（省 26.4%） | **63.0%**（省 37.0%） | $\frac{1 + 0.5\,z_\alpha\,\text{CV}}{1 + z_\alpha\,\text{CV}} \approx \mathbf{61.1\%}$ | 相关性立即抬高渐近地板；即便无限堆叠 $K$ 也无法突破 $\sqrt{\rho}$ 墙 |
| **强同步突发**（$\rho = 0.64$） | $O(\sqrt{\rho}\,K)$ | **88.7%**（省 11.3%） | **85.5%**（省 14.5%） | $\frac{1 + 0.8\,z_\alpha\,\text{CV}}{1 + z_\alpha\,\text{CV}} \approx \mathbf{84.4\%}$ | 单纯单卡弹性共享几乎失效，必须跨节点分散放置同组关联模型 |
| **负相关错峰**（$\rho = -\frac{1}{K-1}$） | $0$ | **22.2%**（省 77.8%） | **22.2%**（省 77.8%） | **22.2%** | 理想互补排布（如昼夜错峰或跨时区租户），彻底抹平波动项 |

上述推导清晰揭示了一条贯穿本讲的铁律：**单机底层弹性虚拟化机制（将静态配额变为动态共享池）是统计复用的必要条件，但绝非充分条件**。在存在显著 **Bursty-Group** 相关性（$\rho > 0$）的真实生产集群中，必须将**单机微架构级弹性复用**（LithOS 算力窃取 + Prism 显存气球）与**集群级反相关性放置调度**（降低同卡共置租户的有效相关系数 $\rho$）结合起来，并在活跃集合突破单机总容量时，借助**端到端毫秒级冷启动栈**（*Fork in the Road* / Serverless GPU）完成弹性扩容。

### 1.3 三维正交问题空间：算力、显存与冷启动生命周期

生产级多租户 AI 推理基础设施面临三个相互正交但彼此牵制的系统平面，恰好对应 Lecture 18 的三篇核心文献：

```text
                       ┌────────────────────────────────────────────────────┐
                       │     集群编排与冷启动生命周期（Fork in the Road）      │
                       │  控制面扁平化(FRI) / 抗并发资源争用 / GPU CoW 快照   │
                       └─────────────────────────┬──────────────────────────┘
                                                 │ 活跃模型放不进单机 HBM 时触发冷启动
                       ┌─────────────────────────▼──────────────────────────┐
                       │      显存平面弹性池化（Prism / kvcached）           │
                       │   CUDA VMM 2 MB 物理页气球 / eTensor 稳定虚拟地址    │
                       │   Cluster-Level 反相关放置 + GPU-Level SLO 配额     │
                       └─────────────────────────┬──────────────────────────┘
                                                 │ 共置多引擎同时发射计算内核时触发竞争
                       ┌─────────────────────────▼──────────────────────────┐
                       │    计算与功耗 OS 抽象层（LithOS, Rust 驱动拦截）     │
                       │   单 TPC 空间窃取 / 透明 Kernel Atomizer 中段抢占    │
                       │   Hardware Right-Sizing 缩容 / 透明 DVFS 功耗管理    │
                       └────────────────────────────────────────────────────┘
```

下文依次深度剖析这三座系统支柱。

---

## 2. 必读论文 I：LithOS（SOSP 2025）——面向机器学习的细粒度 GPU 操作系统

**必读文献**：Patrick H. Coppock, Brian Zhang, Eliot H. Solomon, Vasilis Kypriotis, Leon Yang 等（Carnegie Mellon University & Meta），*LithOS: An Operating System for Efficient Machine Learning on GPUs*，31st ACM Symposium on Operating Systems Principles（SOSP 2025），[`arXiv:2504.15465`](https://arxiv.org/abs/2504.15465)。

### 2.1 研究动机：为何 MIG 与 MPS 无法胜任混合多租户负载

现代数据中心 ML 集群普遍同时承载两类截然不同的工作负载：**延迟敏感型在线推理**（Latency-Critical Inference，对 P99 TTFT/TPOT 有刚性 SLO 约束，且常呈脉冲式到达）与**吞吐导向型批处理或后台训练**（Throughput-Oriented Batch Inference / Training，发射庞大算子以持续吃满算力）。工业界现有两大原生多租户机制在这类混合负载下均陷入僵局：

1. **NVIDIA MIG 的刚性拓扑与资源浪费**：
   MIG 在硬件层将 GPU 的计算集群、L2 缓存切片和显存控制器硬性隔离，虽然具备强确定性，但其切分粒度极粗（例如 H100 最多切分 7 个固定规格实例），且重新配置分区要求目标实例彻底清空在飞任务并经历秒级重置。当高优先级推理实例在低峰期空闲时，其名下被 MIG 锁死的 SM 与显存带宽无法借给相邻的批处理或训练租户，违背了操作系统的**工作守恒**（Work-Conserving）原则。
2. **NVIDIA MPS 的无序争抢与队头阻塞**：
   MPS 允许多个客户端进程共享同一个 CUDA 上下文与硬件计算队列，并允许通过环境变量 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 为客户端设定活跃线程占比上限。但 MPS 存在三大致命缺陷：
   - **缺乏空间物理隔离**：百分比上限仅限制最大并发线程数，并未将不同租户的线程块绑定至互斥的物理计算单元，多个租户的内核依然在共享队列与缓存层级上激烈争抢；
   - **缺乏执行中段抢占**：一旦后台训练任务或长上下文 Prefill 发射了一个包含数千个 Thread Blocks、耗时数毫秒至数十毫秒的巨型 GEMM 内核，硬件调度器会将其完整塞入执行流水线，后续到达的轻量级在线 Decode 内核被迫排队等待，造成严重的**队头阻塞**（Head-of-Line Blocking）；
   - **缺乏算子级弹性缩容与功耗感知**：许多小 Batch Decode 算子在分配 30% 计算单元时就已撞击 HBM 显存带宽天花板，在 MPS 下放任其占满 100% 硬件单元既无加速收益，又阻断共置租户并空耗动态功耗。

此前学术界的 GPU 调度研究（如基于源码重写或 PTX 静态插桩的方案）往往要求修改 PyTorch/TensorFlow 框架、重新编译 CUDA 内核，甚至改写闭源算子库（cuBLAS、cuDNN、FlashAttention）的 PTX 字节码，在真实生产环境中几乎无法落地。

### 2.2 系统定位与 Rust 透明驱动拦截架构

**LithOS** 的核心愿景是迈出构建真正**通用 GPU 操作系统**（GPU OS）的第一步。LithOS 完全采用 **Rust** 编写，以极低的系统开销运行在用户态运行时与闭源 NVIDIA CUDA 驱动的边界之上，对上层 ML 框架（PyTorch、vLLM、SGLang、TensorRT 等）和已编译的闭源 GPU 二进制（包括 cuBLAS/cuDNN/FlashAttention）保持**100% 透明**——无需改动模型代码，无需修改框架，无需重编译内核，也无需篡改 PTX。

LithOS 通过透明拦截 CUDA 驱动层的计算发射与同步 API（核心为 `cuLaunchKernel` 及相关的流管理、事件与上下文原语），将所有租户进程的异步内核发射统一收敛至 LithOS 调度守护进程中。传统“应用直接将巨型内核直灌硬件队列”的黑盒路径，被重构为由四大协同内核子系统组成的精细化操作系统管线：

```text
  Tenant A (在线推理: vLLM/PyTorch)      Tenant B (后台训练 / 批量 Prefill)
              │ cuLaunchKernel(G_A)                  │ cuLaunchKernel(G_B)
              ▼                                      ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │                 LithOS 透明驱动拦截层 (Rust, 零框架/PTX修改)              │
  │                                                                         │
  │  [1] Transparent Kernel Atomizer                                        │
  │      将巨型内核 G 透明切分为硬件对齐的微原子队列 {Atom_1, Atom_2, ...}      │
  │                                  │                                      │
  │  [2] Hardware Right-Sizing       ▼      [3] TPC Scheduler & Stealing    │
  │      在线拟合算子缩放曲线 ──► 确定最小所需 TPC 数 ──► 单 TPC 级物理位图分配  │
  │      裁撤过配算力节省 25%         │      空闲时触发 TPC Stealing 借用      │
  │                                  ▼                                      │
  │  [4] Transparent Power Management                                       │
  │      观测全局在飞 Atoms 特征 ──► 实时调节 DVFS 频率/功耗上限节省 25% 能耗    │
  └──────────────────────────────────┬──────────────────────────────────────┘
                                     │ 绑定精确物理 TPC Mask 的浅队列微原子发射
                                     ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │       闭源 NVIDIA CUDA Driver ──► GPU 硬件 (GPC / TPC_0 ... TPC_{N-1})  │
  └─────────────────────────────────────────────────────────────────────────┘
```

### 2.3 核心机制一：TPC 调度器与动态 TPC 窃取（TPC Scheduler & TPC Stealing）

理解 LithOS 空间调度的前提，是认清现代 NVIDIA GPU 的硬件拓扑层级：一张 GPU 由若干 **GPC**（Graphics Processing Cluster，图形处理集群）构成，每个 GPC 包含若干 **TPC**（Texture Processing Cluster，纹理处理集群），而现代架构中每个 TPC 通常包含 **2 个 SM**（Streaming Multiprocessor，流式多处理器），共享纹理/常量缓存与部分硬件调度基础设施。例如，NVIDIA A100 完整芯片包含 54 个可用 TPC（108 个 SM），H100 SXM 包含 66 个可用 TPC（132 个 SM）。

在硬件底层，NVIDIA GPU 的空间执行屏蔽寄存器正是以 **TPC 为最小物理屏蔽粒度**（而非单个 SM）。LithOS 的 **TPC Scheduler** 充分利用这一微架构原语（与学术界开源底层掩码工具 `libsmctrl` 所揭示的硬件机制同源），实现了两大突破：

1. **个体 TPC 级精确空间调度**：
   LithOS 摒弃了 MPS 的模糊百分比上限与 MIG 的粗粒度实例边界，直接以**单个物理 TPC** 为最小资源分配单位。在每次向硬件提交计算单元之前，TPC Scheduler 都会为其精确配置一个长度等于总 TPC 数的物理位图掩码（**TPC Mask**），将不同租户的并发计算严格锚定在彼此互斥的物理 TPC 集合上。这种物理级空间隔离从根源上消除了 SM 级寄存器/共享内存/Warp Scheduler 争抢。
2. **工作守恒与动态 TPC 窃取**（TPC Stealing）：
   每个租户在调度器中拥有各自保障性的基础配额（Guaranteed TPC Share，取决于优先级或 SLO 权重）。然而，在线推理租户的流量天生具有强间歇性——在请求到达间隙、CPU 端 Tokenize/后处理或网络往返等待期间，其配额内的 TPC 会瞬间闲置。
   此时，LithOS 不会像 MIG 那样让这些 TPC 死等空转，而是立即触发 **TPC Stealing**：将闲置物理 TPC 动态借给正在排队的共置批处理推理或后台训练任务，使整张 GPU 持续保持满载的工作守恒状态。一旦原高优先级推理租户的新请求抵达，调度器立刻撤销借用关系，配合下述 **Kernel Atomizer** 在微秒级窗口内收回被窃取的物理 TPC 并无损归还给原租户。

### 2.4 核心机制二：硬件对齐透明内核原子化（Transparent Kernel Atomizer）

仅有 TPC 空间掩码与 TPC Stealing 并不足以守住低延迟 SLO。设想如下致命竞态场景：在 $t = 0$ 时刻，高优先级推理租户 A 处于短暂空闲，后台训练租户 B 通过 TPC Stealing 借用了整张 GPU 的全部 $N_{\text{TPC}}$ 个 TPC，并发射了一个执行时长高达 $15\text{ ms}$ 的巨型反向传播 GEMM 内核。仅仅 $50\;\mu\text{s}$ 后，租户 A 的在线 Decode 请求到达。尽管 LithOS 调度器希望立刻收回租户 A 的 TPC 配额，但因为现役 GPU 缺乏细粒度硬件抢占能力，正在占据全部 TPC 的 $15\text{ ms}$ 巨型内核无法被驱离，租户 A 仍将遭遇致命的 $15\text{ ms}$ 队头阻塞。

为在无硬件抢占的商用 GPU 上实现**执行中段抢占与动态重分配**（Mid-Execution Preemption and Reallocation），LithOS 引入了 **Transparent Kernel Atomizer**：

1. **透明网格切片**（Transparent Grid Slicing）：
   当应用调用 `cuLaunchKernel(func, gridDim, blockDim, sharedMemBytes, hStream, kernelParams, extra)` 发射一个包含总计 $G = g_x \cdot g_y \cdot g_z$ 个线程块（Thread Blocks / CTAs）的巨型内核时，LithOS 在驱动边界拦截该发射请求。依据 CUDA 编程模型中“同一网格内不同线程块在原则上彼此独立、可按任意顺序执行”的基石语义，Atomizer 无需重编译内核或改写 PTX，将庞大的三维网格拆分为一系列仅包含 $b \ll G$ 个线程块的微型子发射单元，称为 **原子**（Atoms）。
2. **浅硬件队列与执行中段抢占边界**：
   LithOS 将拆分生成的 Atoms 缓存在用户态调度队列中，绝不一次性将全部 $G$ 个线程块倾倒入 GPU 硬件队列，而是仅在硬件队列中保持极浅的在飞（In-Flight）窗口。每个 Atom 的物理执行时间被严格控制在数十至百余微秒量级。每当一个 Atom 执行完毕，控制权即回到 TPC Scheduler 的调度决策点：若此刻有高优先级推理请求到达，LithOS 只需等待当前正在借用 TPC 上运行的**单个在飞 Atom** 退出，即可立即更新后续 Atoms 的 TPC Mask，将物理 TPC 瞬间划回高优先级租户，把原先长达数十毫秒的抢占延迟压缩至单个 Atom 的微秒级边界内。
3. **硬件对齐消除波尾量化浪费**（Hardware-Aligned Atomization）：
   如果随意选择每个 Atom 包含的线程块数量 $b$，会触发 GPU 微架构中著名的**波尾量化效应**（Wave Quantization Tail）：每个 Atom 最后一个未满载的波次（Wave）会导致大量分配给它的 TPC 处于空转状态。

   下面给出严格定量建模。设当前调度器为某内核分配了 $M$ 个物理 TPC，每个 TPC 受限于该内核的寄存器与共享内存占用（Occupancy），同一时刻最多可并发驻留 $w$ 个 Thread Blocks。由此，一个满载并发波次（Full Wave）可同时执行 $M \cdot w$ 个 Thread Blocks，设单波执行时间为 $t_w$，单次 Atom 软件发射与同步开销为 $c_{\text{launch}}$，调度器抢占响应开销为 $T_{\text{sched}}$。

   - **无原子化时原巨型内核的执行时间与最坏阻塞延迟**：

$$T_{\text{kernel}}(M) = \left\lceil \frac{G}{M \cdot w} \right\rceil t_w$$

   - **LithOS 原子化后的抢占尾延迟严格上界**：
     高优先级请求到达时，最坏情况下恰好撞上一个刚刚发射的在飞 Atom（包含 $b$ 个 Thread Blocks），因此抢占等待延迟严格受限于单个 Atom 的物理耗时：

$$T_{\text{preempt}}(b, M) \le \left\lceil \frac{b}{M \cdot w} \right\rceil t_w + T_{\text{sched}}$$

   - **硬件对齐准则与最优波数 $k$ 的闭式区间**：
     若令每个 Atom 的线程块数严格对齐至分配 TPC 的整数倍满波容量，即：

$$b = k \cdot (M \cdot w), \qquad k \in \mathbb{Z}^+$$

     则除全内核最后零头外，每一个 Atom 内部均实现 **100% 满波填充**，彻底消除切分引入的波尾量化浪费。此时共切分为 $N_{\text{atoms}} \approx \frac{G}{k M w}$ 个 Atoms，由切分发射开销引入的相对吞吐损耗 $\epsilon(k)$ 仅为：

$$\epsilon(k) = \frac{T_{\text{total}}(k) - T_{\text{kernel}}(M)}{T_{\text{kernel}}(M)} \approx \frac{N_{\text{atoms}} \cdot c_{\text{launch}}}{N_{\text{atoms}} \cdot k \cdot t_w} = \frac{c_{\text{launch}}}{k \cdot t_w}$$

     同时，若系统要求高优先级租户的抢占等待延迟不超过 $\Delta_{\text{SLO}}$，且允许的吞吐损耗上限为 $\epsilon_{\max}$（例如 $2\%$），则最优整数波数 $k$ 必须满足双边约束不等式：

$$\left\lceil \frac{c_{\text{launch}}}{\epsilon_{\max} \cdot t_w} \right\rceil \;\le\; k \;\le\; \left\lfloor \frac{\Delta_{\text{SLO}} - T_{\text{sched}}}{t_w} \right\rfloor$$

     通过动态选取落在该帕累托可行域内的整数波数 $k$，LithOS 在将吞吐损耗死死锁在 $1\%\text{–}3\%$ 以内的同时，将数毫秒至数十毫秒级的 HoL 阻塞压低了一到两个数量级。

下面的 Rust 风格核心调度伪代码清晰展示了 LithOS 中 Atomizer 与 TPC Scheduler 协同实现执行中段抢占的闭环控制流：

```rust
// LithOS 核心调度循环概念模型：硬件对齐 Atomizer + 动态 TPC 窃取与抢占
struct Atom {
    kernel_id: KernelId,
    cta_offset: u32,
    cta_count: u32,       // b = k * (M * w)，硬件对齐整数波
    tenant_id: TenantId,
    priority: Priority,
}

fn schedule_next_atom(
    scheduler: &mut TpcScheduler,
    right_sizer: &RightSizer,
    power_mgr: &mut PowerManager,
    free_tpcs: &mut TpcMask,
) {
    // 1. 优先响应高优先级（延迟敏感推理）队列；若存在待执行 Atom，立即收回此前借出的 TPC
    let tenant = scheduler.select_highest_priority_runnable();

    // 2. 通过 Hardware Right-Sizing 查询该算子在性能拐点处的最小有效 TPC 需求
    let min_tpcs = right_sizer.optimal_tpc_count(tenant.peek_kernel_id());

    // 3. 决定实际分配的物理 TPC 位图：
    //    - 高优先级租户优先获得其保障配额（必要时按 Right-Sizing 裁剪冗余配额）；
    //    - 吞吐型后台租户在无高优竞争时通过 TPC Stealing 借用所有剩余空闲 TPC，但受限于 min_tpcs 上界
    let target_m = if tenant.is_latency_critical() {
        min_tpcs.min(tenant.guaranteed_tpcs().max(free_tpcs.count()))
    } else {
        min_tpcs.min(free_tpcs.count()) // TPC Stealing：顺手吃满空闲 TPC，但不过度分配
    };

    if target_m == 0 {
        return; // 当前无空闲物理 TPC，等待极短的在飞 Atom 完成回调
    }

    // 4. 硬件对齐切分：根据目标 TPC 数 target_m 与单 TPC 并发波容量 w 生成下一个 Atom
    let allocated_mask = free_tpcs.allocate(target_m);
    let w = scheduler.ctas_per_tpc(tenant.peek_kernel_id());
    let k = scheduler.select_wave_factor(tenant.priority, target_m, w);
    let atom = tenant.pop_hardware_aligned_atom(k * target_m * w);

    // 5. 透明功耗管理：结合当前所有在飞 Atoms 的访存/计算特征动态调整 DVFS 频率与功耗上限
    power_mgr.update_dvfs_for_inflight(&scheduler.inflight_atoms(), &atom);

    // 6. 设置硬件 TPC 掩码并向底层 CUDA 驱动发射单个微原子
    cuda_driver::set_tpc_mask(atom.stream(), allocated_mask);
    cuda_driver::launch_atom_kernel(&atom);
}
```

### 2.5 核心机制三：轻量级硬件右尺寸化（Hardware Right-Sizing）

即便借助 TPC 掩码与 Atomizer 实现了空间隔离与微秒级抢占，真实 ML 工作负载仍存在严重的**算力过配浪费**（Resource Over-Provisioning）。从 GPU 屋顶线（Roofline）第一性原理出发，不同算子随分配 TPC 数量 $M$ 增长的加速比曲线截然不同：

- **计算密集型算子**（如大 Batch Prefill 或训练 GEMM）：执行延迟近似满足 $T(M) \propto 1/M$，具有近乎线性的强扩展性；
- **访存/带宽或缓存受限型算子**（如小 Batch 自回归 LLM Decode、LayerNorm、RoPE、Softmax、Elementwise 激活以及低并发 KV 采样）：当分配的 TPC 数量仅达到整卡的 $25\%\text{–}40\%$ 时，所产生的并发内存访存事务就已彻底饱和 HBM 显存控制器带宽。继续向这类算子分配更多 TPC，不仅执行延迟几乎不再下降，反而会加剧片外显存控制器争抢、白白剥夺共置租户可用的 TPC，并维持无意义的静态/动态功耗。

LithOS 利用深度学习工作负载高度重复的结构特征（同一 Transformer 层循环反复发射完全相同的算子指纹与输入维度），在 Atom 粒度上设计了**轻量级硬件右尺寸化**（Hardware Right-Sizing）机制：

1. **低开销在线剖析与缩放建模**：
   系统无需离线穷举性能表，而是在线观测相同内核/Atom 在不同 TPC 分配规模（例如全量基准 $M_{\text{full}}$ 与受限探测规模 $M < M_{\text{full}}$）下的真实执行耗时 $T(M)$，构建轻量级性能缩放曲线模型；
2. **边际收益拐点裁决**：
   定义增加 TPC 配额带来的边际加速弹性系数；给定用户可接受的微小单任务性能容忍阈值 $\delta$（如 $\delta < 4\%$），Right-Sizing 求解满足下式的最小物理 TPC 数 $M^*$：

$$M^* = \min \left\{ M \in [1, N_{\text{TPC}}] \;\middle|\; \frac{T(M) - T(N_{\text{TPC}})}{T(N_{\text{TPC}})} \le \delta \right\}$$

3. **容量回收红利**：
   将剩余的 $N_{\text{TPC}} - M^*$ 个边际收益趋零的 TPC 立即释放回全局空闲池，供共置租户并发执行。SOSP 2025 评测表明，LithOS 的 Hardware Right-Sizing 仅以**不足 4% 的轻微单任务性能代价**，平均节省了 **25%（四分之一）的 GPU 算力容量**。

### 2.6 核心机制四：透明功耗管理（Transparent Power Management）

随着万卡集群步入百兆瓦级供电瓶颈，单卡能效（Performance-per-Watt）已成为 AI 推理基础设施的一等约束。根据数字集成电路 CMOS 功耗物理定律，GPU 核心总功耗由动态开关功耗与静态漏电功耗构成：

$$P_{\text{total}} = P_{\text{dyn}} + P_{\text{static}} = \alpha C V^2 f + I_{\text{leak}} V$$

由于维持高频 $f$ 需要近线性抬升供电电压 $V$（$V \propto f$），动态功耗呈现陡峭的**立方律**关系（$P_{\text{dyn}} \propto f^3$）。这意味着将 SM 核心频率适度下调 $15\%\text{–}20\%$，可带来高达 $38\%\text{–}49\%$ 的核心动态功耗下降。

然而，NVIDIA 驱动自带的默认 DVFS（动态电压频率调节）机制对上层任务语义是盲目的——只要观测到全局 SM 处于忙碌状态，便盲目将时钟拉升至 Boost 峰值，哪怕当前在飞内核全部处于等待 HBM 数据返回的 Memory-Bound 停顿状态（降低核心频率对访存受限内核的执行时间几乎零影响）。

LithOS 依托自身作为 GPU OS 所掌握的**全部在飞 Atoms 的精确全局视野**，构建了透明功耗管理模块：
- 实时洞察当前所有并发运行 Atoms 的工作负载画像（计算受限 vs 访存受限）与延迟敏感度；
- 当在飞负载处于非计算瓶颈窗口（例如小 Batch Decode 主导，或 Right-Sizing 发现算力未饱和）时，主动平滑调降 GPU 运行频率与功率上限；一旦计算密集型大 Atom 或高优先级紧急负载进入流水线，立刻恢复高频以守住尾延迟。

评测结果显示，LithOS 的透明功耗管理仅付出约 **7% 的轻微性能代价**，即可平均节省 **25%（四分之一）的 GPU 能耗**，为数据中心功率封顶场景打开了直接的 TCO 优化空间。

### 2.7 LithOS 实验评估汇总与系统工程边界

LithOS 在广泛的 ML 多租户环境（覆盖视觉、NLP 与 LLM 推理及训练负载）中，对比了 NVIDIA 原生方案（MPS）与此前学术界最优（Best SotA）调度方案，核心实验数据汇总如下：

| 评测场景 | 对比基线 | 尾延迟（Tail Latency）改善 | 聚合吞吐（Aggregate Throughput）提升 |
| :--- | :--- | :--- | :--- |
| **多模型推理共置**（Inference Stacking） | vs. NVIDIA MPS | **降低 13×** | 显著提升 |
| **多模型推理共置**（Inference Stacking） | vs. Best SotA | **降低 3×** | **提升 1.6×** |
| **推理-训练混合共置**（Hybrid Inference-Training） | vs. NVIDIA MPS | **降低 4.7×** | 显著提升 |
| **推理-训练混合共置**（Hybrid Inference-Training） | vs. Best SotA | **降低 1.18×** | **提升 1.35×** |
| **硬件右尺寸化**（Right-Sizing） | 全量分配基准 | 单任务性能代价 **< 4%** | 平均节省 **25%** GPU 算力容量 |
| **透明功耗管理**（Power Management） | 默认最高频 DVFS | 单任务性能代价 **≈ 7%** | 平均节省 **25%** GPU 能耗 |

**严苛工程审视：LithOS 的三大系统边界**
1. **跨 Thread Block 同步约束**：
   Kernel Atomizer 的透明切分建立在“同一网格内各 CTA 可分批独立执行直至完成”的假设之上。对于使用了 `Cooperative Groups` 网格级同步栅栏（`grid.sync()`）、跨 CTA 全局原子自旋锁，或近年来兴起的**持久化巨型内核**（Persistent Megakernel，如 [Lecture 12：MoE 大规模推理](../lec12-moe-serving/) 中的 FlashMoE 算子，要求所有线程块同时常驻 GPU 并在片上执行生产者-消费者握手）的特殊内核，强制切分为 Atoms 会导致死锁或逻辑错误。对此，拦截器必须识别协作启动 API（如 `cuLaunchCooperativeKernel`）或算子白名单，自动回退至非原子化整核调度。
2. **与 CUDA Graph 静态捕获的架构张力**：
   现代低延迟 LLM 引擎（包括 vLLM、SGLang 与 `CS349D-MiniEngine`）重度依赖 `torch.cuda.CUDAGraph` 将整层 Decode 的数十个微算子录制成单一静态图，以消除微秒级 CPU 发射开销。CUDA Graph 回放时不再逐个触发 `cuLaunchKernel`，而是通过单次 `cuGraphLaunch` 将整张图直接交给硬件执行——这与驱动层按单次内核发射动态切分 Atom、动态切换 TPC Mask 的控制循环存在天然张力，需要图级拦截重放或子图边界拆解协同。
3. **显存平面静态锁死的留白**：
   LithOS 专注于计算单元（TPC）、执行抢占（Atomizer）与能效（Right-Sizing / Power），并未触及多 LLM 共置中最先撞墙的 **HBM 显存容量静态锁定与跨进程 KV Cache 弹性共享**难题——这一核心留白正由本讲第二篇必读论文 **Prism** 彻底补齐。

---

## 3. 必读论文 II：Prism 与 `kvcached`（`arXiv:2505.04021`）——基于 GPU 显存气球的多模型弹性服务

**必读文献**：Shan Yu, Yifan Qiao, Mingyuan Ma, Yangmin Li, Shuo Yang 等（UC Berkeley Sky Computing Lab 等），*Prism: Cost-Efficient Multi-LLM Serving via GPU Memory Ballooning*，2025 年 5 月，[`arXiv:2505.04021`](https://arxiv.org/abs/2505.04021)。其核心开源 GPU 显存气球驱动 **`kvcached`** 发布于 [`github.com/ovg-project/kvcached`](https://github.com/ovg-project/kvcached)，已在真实生产环境中跨 **10,000+ GPUs** 稳定运行。

### 3.1 生产集群追踪洞察：Bursty-Group 突发模式与空间/时间共享两难

Prism 团队深度剖析了来自真实大型推理服务商的生产级多模型调用日志，发现了一个推翻经典独立泊松到达假设的决定性特征——**突发群体模式**（Bursty-Group Pattern）：
- 集群中大量低频但必须全天候在线的长尾模型，其平均 GPU 占空比低于 **30%**；
- 请求突发并非单一模型孤立、随机出现，而是**成组模型**（a group of models）在同一时间窗口内同步爆发，且活跃模型集合随时间动态漂移（例如多步 Agent 编排链路同时拉起路由模型、代码生成模型与安全审核模型，或特定时区业务高峰同时唤醒一组垂直行业微调模型）。

面对高度动态的 Bursty-Group 流量，传统多模型共享策略在**空间共享**（Space Sharing）与**时间共享**（Time Sharing）之间陷入死胡同：

1. **空间共享的静态预分配僵化**：
   vLLM、SGLang 等现代引擎启动时会根据固定比例（如 `--gpu-memory-utilization 0.9` 或 `MiniEngine` 中的 `--mem-fraction-static`）一次性通过 `cudaMalloc` 买断剩余物理 HBM 作为私有 KV Cache 池。举例而言，在一张 80 GB H100 上共置两个各占 16 GB 权重的 8B 模型 A 和 B，管理员被迫将剩余 48 GB 显存静态硬切为 24 GB + 24 GB。当模型 A 突发需要 36 GB KV Cache 时，即便同一张卡上的模型 B 此刻仅使用了 8 GB（手里白白攥着 16 GB 闲置 HBM），模型 A 仍会立刻遭遇请求排队、抢占重算甚至 OOM 崩溃。
2. **时间共享的权重换入/换出高延迟**：
   若试图采用时间复用，在模型闲置时将其完整权重卸载（Evict / Swap）至 Host DRAM 或 NVMe SSD，待突发到达时再重新加载回 GPU，仅 8B–70B 权重跨 PCIe 传输便耗时数百毫秒至数秒，且彻底清空了原模型所有前缀 KV Cache，直接导致交互式 TTFT SLO 崩盘。

### 3.2 统一抽象：GPU 显存气球统一空间共享与时间复用

Prism 提出了一个极具系统美感的统一洞见：**弹性显存分配**（Elastic Memory Allocation）能够将 GPU 的**空间共享**与**时间共享**完全统一在同一个底层机制之下。

借鉴经典虚拟机监控器（Hypervisor，如 VMware ESXi、KVM）中的**内存气球**（Memory Ballooning）思想，Prism 设计并开源了跨进程 GPU 显存气球驱动 **`kvcached`**。在传统 Hypervisor 中，当宿主机内存吃紧时，Hypervisor 指示空闲虚拟机内部的气球驱动“充气”（分配并锁定客户机内的空闲页），并将对应的底层宿主机物理页帧回收转交给突发虚拟机；反之，当需求回落时气球“放气”归还内存。

Prism 将这一原语完整重塑到多租户 GPU 推理引擎中：
- **空间共置弹性伸缩**：共置在同一张物理 GPU 上的多个独立推理引擎进程（甚至可以是异构引擎，例如 **一个 vLLM 进程与一个 SGLang 进程同卡共置**）无需静态划分固定显存配额。所有引擎共享同一个物理 HBM 池，按瞬时请求并发度实时扩张或收缩各自的 KV Cache 物理显存占有量——**零物理数据拷贝、无需重启引擎、无需修改 FlashAttention/FlashInfer 核心内核**（接入 SGLang 等主流引擎仅需约 **20 行代码**）。
- **时间复用无缝衔接**：当突发群体压力超出所有热态模型 KV Cache 可让渡的物理空间上限时，同一套气球回收机制可进一步将长期休眠模型的静态权重物理页解除映射（或卸载至 Host 内存），将腾出的全部 HBM 瞬间供给高活跃模型；待休眠模型重新被访问时再按需重映射拉起，从而在单一架构下无缝统一空间共享与时间共享。

### 3.3 `kvcached` 底层架构：CUDA VMM 原语与两级虚拟地址映射

传统 `cudaMalloc` 之所以彻底锁死多租户弹性，根本原因在于它将**虚拟地址空间保留**（Virtual Address Reservation）与**物理 HBM 页帧分配**（Physical Memory Allocation）死死绑定在同一个不可分割的原子调用里。一旦分配完成，指针地址和背后的物理显存便终身绑定，无法局部归还给其他进程。

`kvcached` 彻底拆解了这一耦合，完全基于底层 **NVIDIA CUDA 虚拟内存管理 API**（CUDA Virtual Memory Management, VMM）重构了推理引擎的 KV Cache 生命周期。其核心原语链条如下：

| CUDA VMM API 原语 | 执行层级与语义 | 在 `kvcached` 显存气球中的核心职责 |
| :--- | :--- | :--- |
| `cuMemAddressReserve` | 虚拟地址层（零物理消耗） | 引擎启动时一次性预留超大连续虚拟地址段（如覆盖整卡可用 HBM），**不消耗 1 字节物理显存** |
| `cuMemCreate` | 物理显存层（2 MB 对齐） | 以硬件最小分配粒度（NVIDIA 数据中心 GPU 上为 **2 MB**）创建物理显存句柄 `CUmemGenericAllocationHandle` |
| `cuMemExportToShareableHandle` / `cuMemImportFromShareableHandle` | 跨进程 IPC 句柄流转 | 在同卡共置的多个独立推理进程（如 vLLM 与 SGLang）之间，安全移交 2 MB 物理显存页的归属权（结合 `/dev/shm` 共享内存全局协调状态） |
| `cuMemMap` + `cuMemSetAccess` | 页表建立（气球放气 / 扩容） | 将 2 MB 物理页句柄零拷贝映射至目标引擎的空闲虚拟地址槽位，并授予 GPU 读写权限 |
| `cuMemUnmap` + `cuMemRelease` | 页表解除（气球充气 / 回收） | 解除虚拟地址与 2 MB 物理页的绑定并释放本地句柄，底层物理页瞬间零拷贝回归全局共享池 |

依托这套 VMM 原语，`kvcached` 构建了**两级虚拟地址映射与模型无关页布局**（Two-Level Virtual Address Mapping & Model-Independent Custom Pages）架构：

1. **上层引擎视图（Engine-Facing Contiguous VA 与弹性张量 `eTensor`）**：
   不同 LLM 架构的 KV 块大小千差万别（例如因层数、GQA 头数与 `page_size` 不同，单逻辑 KV 页可能为 16 KB、48 KB 或 256 KB），绝不可能天然对齐 CUDA VMM 强制要求的 2 MB 物理粒度。为了避免破坏 PagedAttention / RadixAttention 的连续寻址假设，`kvcached` 在每个引擎初始化时调用 `cuMemAddressReserve` 预留一段覆盖最大潜在容量的连续虚拟地址空间，并将其封装为 PyTorch 兼容的**弹性张量**（Elastic Tensor, `eTensor`）暴露给推理引擎。
   这一设计的工程威力在于：**从引擎、PyTorch 张量元数据、FlashAttention/FlashInfer 内核寻址表乃至最脆弱的 CUDA Graph 静态捕获指针视角来看，KV Cache 张量的基址指针、Shape 与 Stride 在整个进程生命周期中绝对静止不变**！引擎永远不需要撕毁或重录 CUDA Graph，也无需修改一行注意力计算代码。
2. **底层物理映射视图（Per-Engine VMM 映射 + `/dev/shm` 全局协调池）**：
   `kvcached` 拦截推理引擎逻辑上的页分配与释放接口（`alloc_kv` / `free_kv`），通过极轻量的进程间共享内存（`/dev/shm` 中的原子协调元数据与锁）追踪全卡物理 HBM 水位：
   - **按需扩容（气球放气）**：当某引擎分配的新逻辑页触及尚未绑定物理页的虚拟地址区段时，`kvcached` 在用户态主动发起协同映射（完全绕过高延迟的硬件缺页中断），从全局池获取空闲 2 MB 物理句柄并执行 `cuMemMap` + `cuMemSetAccess`；
   - **按需回收（气球充气）**：当另一兄弟引擎爆发突发流量导致全局空闲 2 MB 物理页低于安全水位时，全局协调器向拥有大量闲置 KV 块（如低频 Prefix Cache）的兄弟引擎发送收缩信号；后者迅速驱逐冷态逻辑块，待某个 2 MB 虚拟区间内全部逻辑块清零后，立即调用 `cuMemUnmap` 归还物理页给突发引擎。整个跨进程显存腾挪过程**零物理显存拷贝（Zero-Copy）**。

下面通过精炼的 Python/CUDA VMM 架构伪代码完整展示 `kvcached` 显存气球驱动的初始化、扩容映射与零拷贝跨进程回收流程：

```python
# kvcached 核心机制概念实现：基于 CUDA VMM 的两级虚拟地址映射与跨进程显存气球
VMM_GRANULARITY = 2 * 1024 * 1024  # 2 MB 硬件最小物理对齐粒度

class ElasticKVCachePool:
    def __init__(self, max_virtual_bytes: int, page_bytes: int, shm_coordinator):
        # 1. 向上对齐至 2 MB，预留超大连续虚拟地址段（不消耗任何物理 HBM！）
        self.va_size = align_up(max_virtual_bytes, VMM_GRANULARITY)
        self.va_base = cuMemAddressReserve(self.va_size, VMM_GRANULARITY, 0, 0)

        self.page_bytes = page_bytes
        self.pages_per_slab = VMM_GRANULARITY // page_bytes  # 每个 2 MB 物理块容纳 M_blk 个逻辑页
        self.num_slabs = self.va_size // VMM_GRANULARITY
        self.mapped_handles: dict[int, CUmemGenericAllocationHandle] = {}
        self.shm = shm_coordinator  # 基于 /dev/shm 的同卡跨进程全局物理页协调器

        # 2. 将稳定不变的虚拟基址 va_base 包装为 PyTorch 兼容张量（eTensor）
        #    FlashAttention / CUDA Graph 捕获的地址终身固定，无需重录！
        self.e_tensor = wrap_va_as_torch_tensor(self.va_base, shape=...)

    def ensure_slab_mapped(self, slab_id: int) -> None:
        """气球放气（扩容）：按需将 2 MB 物理页零拷贝映射至目标虚拟槽位。"""
        if slab_id in self.mapped_handles:
            return
        # 若全局空闲物理页告急，通知 /dev/shm 触发兄弟进程气球充气（驱逐冷 Prefix 并 unmap）
        handle = self.shm.acquire_2mb_physical_slab(caller_pid=os.getpid())
        va_addr = self.va_base + slab_id * VMM_GRANULARITY
        cuMemMap(va_addr, VMM_GRANULARITY, 0, handle, 0)
        cuMemSetAccess(va_addr, VMM_GRANULARITY, access_desc_rw)
        self.mapped_handles[slab_id] = handle

    def reclaim_empty_slab(self, slab_id: int) -> bool:
        """气球充气（回收）：当 2 MB 物理块内 M_blk 个逻辑页全部空闲时，零拷贝归还全局池。"""
        if slab_id not in self.mapped_handles:
            return False
        va_addr = self.va_base + slab_id * VMM_GRANULARITY
        handle = self.mapped_handles.pop(slab_id)
        # 确保该虚拟区间在当前 GPU 流上无在飞访存读写后，解除页表绑定
        cuMemUnmap(va_addr, VMM_GRANULARITY)
        self.shm.release_2mb_physical_slab(handle)  # 物理页瞬间可供兄弟进程 cuMemMap
        return True
```

### 3.4 关键工程难题与定量分析：VMM 映射开销与 2 MB 物理页钉扎碎片

将 `kvcached` 从优雅构想推进至 10,000+ GPU 生产级稳定落地，必须攻克两道严苛的底层系统工程关口：

#### 1. VMM 页表映射的均摊开销与异步预映射隐藏

单次 2 MB 物理页映射（包含 `cuMemCreate` 或句柄导入 + `cuMemMap` + `cuMemSetAccess`）在现代驱动栈上的同步耗时约为 $t_{\text{map}} \approx 80\;\mu\text{s}$。以标准 Llama-3-8B（$L = 32$ 层，GQA $H_{\text{kv}} = 8$，$d_h = 128$，BF16 每元素 2 字节）为例，单个 Token 跨全模型所有层的总 KV Cache 体积为：

$$s_{\text{tok}}^{\text{Llama3-8B}} = 2 \times L \times H_{\text{kv}} \times d_h \times 2\text{ B} = 2 \times 32 \times 8 \times 128 \times 2\text{ B} = 131{,}072\text{ B} = 128\text{ KB/token}$$

（若是本课程 `MiniEngine` 默认使用的 Qwen3-8B，$L = 36$ 层，$H_{\text{kv}} = 8$，$d_h = 128$，BF16，则单 Token 全层 KV 占用为 $2 \times 36 \times 8 \times 128 \times 2\text{ B} = 144\text{ KB/token}$。）

因此，在全层聚合视图下，单块 $2\text{ MB}$ 物理页可容纳 $2{,}048\text{ KB} / 128\text{ KB} = 16$ 个 Token；若采用逐层独立虚拟地址池（单层每 Token 仅 $4\text{ KB}$），则单块 $2\text{ MB}$ 物理页更可一次性容纳高达 **$512$ 个 Token**。即使按最保守的同步路径计算，均摊至每个 Token 的映射耗时仅为：

$$\bar{t}_{\text{map}} = \frac{80\;\mu\text{s}}{16\text{ tokens}} = 5\;\mu\text{s/token}$$

相较于 $15\text{–}40\text{ ms}$ 的常规解码 TPOT，占比不足 **$0.03\%$**。更进一步，`kvcached` 维护了**后台异步预映射水位线**（Background Pre-Mapping Watermark）：后台线程始终提前为活跃引擎保持少量已映射但未分配的 2 MB 缓冲页，使得前端推理关键路径几乎以 **零同步映射延迟** 推进。

对比时间共享模式下的权重换入：经由 PCIe Gen5（约 $50\text{ GB/s}$ 有效传输速率）重新加载一个 8B（$16\text{ GB}$ BF16）模型权重至少耗时 $320\text{ ms}$，加载 70B（$140\text{ GB}$）模型更是超过 $2.8\text{ s}$；而 `kvcached` 仅操作 GPU 页表，首包显存扩张延迟稳定在**亚毫秒级**，带来 **2–3 个数量级**的响应速度代差。

#### 2. 2 MB 物理页钉扎碎片（Page Pinning）与紧凑分配策略

这是所有基于 CUDA VMM 的弹性 KV 池最容易忽视、却在生产中一击致命的工程陷阱：**粒度失配导致的物理页钉扎**（Page Pinning Fragmentation）。

推理引擎内部的 PagedAttention 逻辑页通常非常小（例如 `page_size = 16` tokens，单层单页仅为 $32\text{–}64\text{ KB}$），远小于 CUDA VMM 强制的 $2\text{ MB}$ 物理页粒度。设每个 $2\text{ MB}$ 物理页（Slab）内切分出 $M_{\text{blk}}$ 个逻辑 KV 页（典型值 $M_{\text{blk}} = 32\text{ 或 }64$）。`cuMemUnmap` 只能在整个 $2\text{ MB}$ 物理页上执行——这意味着**只要该 2 MB 物理页内的 $M_{\text{blk}}$ 个逻辑槽位中仍有哪怕 1 个槽位被一条漫长的活跃对话或锁定的前缀节点占用，整块 2 MB 物理显存就会被死死“钉扎”（Pinned），完全无法回收给兄弟引擎**！

假设引擎沿用朴素的 FIFO/随机空闲列表（正如 `MiniEngine` 原始的 `self._free` 列表），经过多轮变长请求分配与释放后，活跃逻辑页会均匀散落在全部已映射虚拟空间中。设当前模型真实的逻辑 KV 占用率仅为 $u \in (0, 1)$，则任意一个 $2\text{ MB}$ 物理页恰好全部 $M_{\text{blk}}$ 个槽位均为空闲（从而可被气球回收）的概率为：

$$P_{\text{reclaimable}} = (1 - u)^{M_{\text{blk}}}$$

代入一组看似极为宽松的数字即可看到灾难性后果：即便模型真实 KV 占用率已跌至 $u = 15\%$（理论上高达 $85\%$ 的物理显存应当闲置可回收！），当 $M_{\text{blk}} = 64$ 时：

$$P_{\text{reclaimable}} = (1 - 0.15)^{64} = 0.85^{64} \approx 3.04 \times 10^{-5} = \mathbf{0.003\%}$$

超过 $99.99\%$ 的空闲物理页全部因“每块里面夹杂了几个零散活跃页”而被钉死在原引擎手里，显存气球彻底失灵！

为此，`kvcached` 协同推理引擎实施了两项关键内存布局优化：
1. **物理块局部性优先的 Best-Fit 分配器**（Slab-Aware Best-Fit Allocation）：
   将扁平空闲列表升级为按 `slab_id = page_id // M_blk` 分桶的二级索引结构。每当新请求申请逻辑页时，分配器不再随意弹出列表头部，而是**优先从“已映射且剩余空闲槽位最少（最接近满载）”的 2 MB 物理块中分配**。这种“紧缩填坑”策略将所有活跃生命周期自然聚集在少数物理块内，使绝大多数空闲槽位成片聚拢在整空的 2 MB 物理块中。
2. **稀疏物理块轻量级页面整理**（Lightweight Slab Compaction）：
   在面临全局气球强回收压力时，若仍有少量处于半空状态的 2 MB 物理块（例如仅残留 1–3 个活跃逻辑页），引擎可在后台发起极轻量的显存内页拷贝（将寥寥数个几十 KB 逻辑页搬迁至其他高满载物理块的空槽，并原子更新对应请求的 Block Table 条目），瞬间清空整块 2 MB 物理页并执行 `cuMemUnmap` 归还全局池。

### 3.5 Prism 两级协同调度架构（Cluster-Level + GPU-Level）

仅有单卡 `kvcached` 气球驱动仍不足以征服集群级 Bursty-Group 相关性（回溯第 1.2 节公式中的 $\rho$ 项）。Prism 在 `kvcached` 之上构建了**以显存为中心的两级协同调度架构**（Two-Level Memory-Centric Scheduling）：

1. **集群宏平面调度**（Cluster-Level Placement & Load-Aware Routing）：
   - 持续监测各模型的历史流量时间序列与共现突发矩阵，识别出倾向于同时爆发的 Bursty-Group 集合；
   - 执行**反相关性模型放置**（Anti-Correlated Placement），将强正相关突发模型主动打散至不同物理 GPU 节点，将低相关或错峰互补的模型共置同卡，从而从集群层面将单卡有效相关系数 $\rho$ 压低，全局塑形显存压力；
   - 结合负载感知路由，优先将新到达请求导向已驻留该模型热态权重与充足可扩张显存余量的节点，避免无谓的冷启动与跨机抖动。
2. **单卡微平面调度**（GPU-Level SLO-Aware Allocation & Eviction）：
   - 协调同卡共置的所有推理进程（vLLM / SGLang 等）之间的瞬时物理 HBM 配额竞争；
   - 基于各模型的异构延迟 SLO（例如交互式短对话对 TTFT 极度敏感，而离线批处理任务容忍适度排队），在显存吃紧时优先保障高紧迫度请求的 2 MB 物理页映射配额，动态裁剪低紧迫度模型的冷 Prefix Cache 乃至休眠权重页，防止某一突发模型饿死同卡兄弟模型。

### 3.6 生产规模评测及与 LithOS 的全栈正交互补

Prism 使用来自真实生产推理云的调用追踪轨迹，在包含 **58 个不同规模与架构的代表性 LLM**、最高扩展至 **32 张 NVIDIA H100 GPU** 的集群上进行了系统评测，对比了最先进的静态空间共享与时间共享多租户基线：

| 评估维度 | Prism + `kvcached` 核心表现 | 系统机理溯源 |
| :--- | :--- | :--- |
| **TTFT SLO 达标率** | 较最先进基线提升最高 **3.3×** | 消除静态显存死锁引发的排队阻塞与时间共享权重重载冷启动 |
| **TPOT SLO 达标率** | 较最先进基线提升约 **2×** | 弹性扩容物理 KV 页避免 Decode 阶段中途抢占（Retraction）与重算 |
| **端到端服务成本 / 吞吐效率** | 综合硬件服务成本降低 **> 2×**（同等预算下吞吐翻倍） | 将长尾低占空比模型高度压缩共置，充分发挥统计复用红利 |
| **生产环境验证规模** | `kvcached` 已跨 **10,000+ GPUs** 稳定部署 | 零内核修改、兼容 CUDA Graph、~20 行代码接入 vLLM/SGLang |

**与 LithOS 的完美正交互补**：Prism 彻底解决了多模型共置时的 **HBM 显存容量碎片、静态锁死与 Bursty-Group 显存调度**问题，但显存弹性本身并不等价于算力隔离——当同卡共置的 vLLM 与 SGLang 进程同时触发高并发计算（如模型 A 执行长上下文 Prefill、模型 B 执行低延迟 Decode）时，仅凭 Prism 仍会受制于底层 MPS 的计算队头阻塞。将 **Prism / `kvcached`（显存平面气球虚拟化）** 运行在 **LithOS（计算平面 TPC 窃取、内核原子化与功耗管理）** 之上，便拼合出完整的双平面多租户 GPU 操作系统。

---

## 4. 选读论文：Fork in the Road（OSDI 2025）与 Serverless GPU 毫秒级冷启动

**选读文献**：Xiaohu Chai, Tianyu Zhou, Keyang Hu 等（蚂蚁集团、清华大学、上海交通大学），*Fork in the Road: Reflections and Optimizations for Cold Start Latency in Production Serverless Systems*，USENIX OSDI 2025，[`osdi25/chai-xiaohu`](https://www.usenix.org/conference/osdi25/presentation/chai-xiaohu)。

### 4.1 打破“极速 `fork` 幻觉”：为什么学术界微秒原语在生产环境中依然百毫秒起跳？

当推理平台需要托管的模型总数（例如数千个企业定制 LoRA、垂直领域微调模型或长尾多模态小模型）远远超出集群常驻 GPU 的总显存容量上限时，即便拥有 Prism 的显存气球，也无法将全部模型的权重常驻在 HBM 之中。此时系统必然迈向 **Serverless GPU / Serverless LLM** 形态：绝大多数冷门模型处于**缩容至零**（Scale-to-Zero）或休眠卸载态，直到请求到达瞬间再动态拉起执行。

过去数年中，学术界涌现了大量聚焦于微秒级或亚 10 毫秒级进程 `fork()`、轻量级沙箱快照恢复（Snapshot/Restore）与按需惰性加载（Lazy Loading）的论文。然而，蚂蚁集团基于其运行超过 **18 个月**、承载海量真实线上流量的超大规模生产 Serverless 平台 **AFaaS**（Ant FaaS），在 OSDI 2025 发表了这篇极具锋芒的反思性论文 *Fork in the Road*，直指一个残酷的生产真相：**即便底层拥有了毫秒级甚至微秒级的 `fork()` 与内存快照原语，真实生产平台的端到端冷启动延迟依然长期徘徊在数百毫秒至数秒量级！**

论文尖锐剖析了导致学术原型与工业现实出现巨大鸿沟的**三大系统性盲区**：
1. **过度简化的架构假设**：实验室微基准剥离了真实生产平台中必不可少的调度路由、安全隔离、网络编排、可观测性与多租户控制面链路；
2. **孤立组件优化的隧道视野**：只盯着单次 `fork()` 或单步快照加载的微秒级数字，却忽视了端到端全链路中其他环节的串联延迟与交互放大效应；
3. **低估高并发多租户资源争抢**：单并发空载测出来的冷启动延迟毫无生产参考价值——在真实突发流量下，数十至数百个实例在同一宿主机上同步冷启动，引发的内核锁竞争与共享 I/O 拥塞会令尾延迟非线性雪崩。

### 4.2 生产冷启动三大隐形瓶颈与 AFaaS 端到端优化方案

AFaaS 对生产全链路冷启动时间线进行了外科手术级的剖析，定位出三大长期被忽视的主导延迟源，并逐一给出系统级重构方案：

1. **瓶颈一：控制面路径延迟**（Control Path Latency，典型开销 $18\text{–}20\text{ ms}$ 至数百毫秒）：
   - **生产根源**：传统云原生 Serverless 架构（如基于 Kubernetes + containerd + OCI `runc` 的多进程分层工具链）在拉起一个函数实例时，请求必须穿越多层控制面组件、频繁跨进程 RPC 序列化与反序列化，并顺序执行复杂的容器生命周期状态机（镜像挂载、配置落盘、Shim 进程拉起）。即便底层真正的 `fork` 只花 2 ms，臃肿的控制面交互本身就轻松吞噬数十毫秒。
   - **AFaaS 解法**：设计极简、扁平化的本地控制协议 **FRI**（Function Runtime Interface），彻底旁路沉重的通用 OCI 容器多层工具链，将控制面多跳 RPC 压扁为极低开销的本地直接调用，从路径长度上削平控制面固定税。
2. **瓶颈二：并发资源竞争延迟**（Resource Contention Latency，高并发下剧烈非线性飙升）：
   - **生产根源**：在突发扩容波峰中，大量新实例并发创建并瞬间涌入操作系统内核临界区，在 Linux 内核的 **cgroups 层级操作**、**网络命名空间（Network Namespace）创建**、**`veth` 虚拟网卡对配置**、共享文件系统与虚拟内存锁（`mmap_lock`）上发生剧烈锁争用与调度排队，导致冷启动 P99 延迟较单并发恶化一个数量级。
   - **AFaaS 解法**：实施系统性的**资源池化与预创建共享**（Resource Pooling and Sharing）——将 cgroup、网络命名空间与 `veth` 网卡对等高争用内核对象的创建彻底移出冷启动关键路径，交由后台异步预热池预先建好并动态复用绑定，彻底消除并发扩容时的内核锁风暴。
3. **瓶颈三：用户代码初始化延迟**（User Code Initialization Latency，典型范围 $10\text{ ms}$ 至 $> 1\text{ s}$）：
   - **生产根源**：在“保留海量温热快照占用高额常驻内存”与“冷启动重新执行语言运行时导入、依赖初始化与配置加载耗时极长”之间存在根本权衡。
   - **AFaaS 解法**：构建**树状内存种子**（Tree-Structured Memory Seeding）与分级共享快照体系——将不同函数共用的底层运行时与公共依赖抽象为共享的父级种子节点，仅在叶子节点分叉各自差异化的业务状态，通过写时复制（CoW）大幅摊薄常驻内存占用，同时将端到端生产冷启动稳稳压入**毫秒级**区间。

### 4.3 向 Serverless GPU / LLM 推理基础设施的精准映射

*Fork in the Road* 虽立足 CPU Serverless 生产实践，但其揭示的三重瓶颈结构与 Serverless GPU / LLM 冷启动的物理现实呈现出惊人的**一一对应关系**。下表将 AFaaS 的三大洞察精确映射到多租户 GPU 推理栈：

| 生产冷启动瓶颈 | CPU Serverless（AFaaS）根源与解法 | Serverless GPU / LLM 精确对应痛点 | Serverless GPU 端到端破局架构 |
| :--- | :--- | :--- | :--- |
| **1. 控制面路径延迟** | OCI 多进程工具链多跳 RPC（$18\text{–}20\text{ ms}+$）；通过扁平化 **FRI** 接口裁切冗余链路 | 集群 KV 路由选卡、GPU 设备插件挂载、**CUDA Context 初始化**（`cuCtxCreate` 耗时常达 **$100\text{–}300\text{ ms}$**）、以及多卡 TP/PP 下的 **NCCL 通信域重建**（可达秒级） | **常驻预热 Worker 进程池**：永不销毁 CUDA Context 与 NCCL 通信组，将冷启动退化为轻量级本地控制指令，仅切换 VMM 页表映射与模型元数据 |
| **2. 并发资源竞争延迟** | 突发扩容并发创建 cgroup / netns / `veth` 与内核 `mmap_lock` 锁风暴；通过预建资源池与共享消除争用 | 直接撞击 Prism 揭示的 **Bursty-Group 同步唤醒**：同一组关联 LLM 并发冷启动，多个进程同时经共享 **PCIe Root Complex** 与 **CPU-DRAM 通道** 拉取数十 GB 权重，导致主机页锁争用与 PCIe 带宽拥塞雪崩 | 集群反相关错峰放置 + **GPUDirect Storage / RDMA** 绕过主机内核页锁 + **PCIe/HBM DMA 带宽整形**（防止冷启动权重流冲垮同卡热态 Decode 租户） |
| **3. 用户代码初始化延迟** | 语言运行时导入与依赖初始化耗时（$10\text{ ms}$ 至 $>1\text{ s}$）；通过树状内存种子与 CoW 快照权衡内存与耗时 | Python / PyTorch 导入（数秒）、Safetensors 权重反序列化、KV Pool 分配、FlashInfer/Triton JIT 内核编译，以及**极其耗时的 CUDA Graph 逐 Batch-Size 捕获（数秒至十余秒）** | **有状态 GPU 快照 / `cudaCheckpoint` + GPU 显存 CoW 分叉** + **按层流水线异步加载** + **Eager 首包接管与后台异步 CUDA Graph 捕获** |

### 4.4 有状态 GPU 快照与写时复制分叉（`cudaCheckpoint` / GPU CoW Fork）

针对上述第 3 类最为沉重的初始化开销，前沿 Serverless GPU 推理系统正沿着 AFaaS 的“树状种子 + CoW”思想，将有状态检查点与写时复制机制深度推进至 GPU 驱动与显存硬件层面：

1. **有状态 GPU 检查点冻结“黄金模板态”**（Golden Snapshot via `cudaCheckpoint`）：
   在模型离线预热或构建镜像阶段，完整走完 Python/PyTorch 导入、Safetensors 权重反序列化、Triton/FlashInfer 算子 JIT 编译以及静态张量地址对齐流程。随后借助驱动级有状态检查点原语（如 NVIDIA 官方提供的 **`cudaCheckpoint`** API，可在不破坏进程内指针地址的前提下安全挂起 CUDA 上下文并将设备显存状态一致转储至 Host Pinned DRAM，或结合 CUDA VMM 导出共享物理句柄），冻结出一个已完成全部初始化的“黄金模板态”。
2. **GPU 显存写时复制分叉与多 LoRA 只读共享**（GPU Memory CoW Fork）：
   当同基座的多租户请求（例如 20 个共享同一 Llama-3-8B 基座权重、但挂载不同企业微调 LoRA 适配器的租户）触发扩容或唤醒时，无需重复从磁盘读取权重，也无需重跑 `cuCtxCreate`：
   - **基础权重只读零拷贝共享**：所有租户实例直接将同一份驻留 HBM 的只读基座权重物理页映射进各自虚拟地址空间（或在休眠恢复时直接经由 Pinned DRAM 零解析 DMA 灌入预对齐物理页）；
   - **差异化状态按需 CoW / VMM 映射**：仅对各自独立的 LoRA 低秩权重、激活缓冲区与动态增长的 KV Cache（交由 `kvcached` 弹性池管理）分配独立物理页。
3. **按层流水线异步加载 + Eager Mode 首包接管**：
   对于权重必须从 Host Pinned DRAM 搬入 HBM 的冷启动模型，绝不可等待全部 $L$ 层权重传输完毕再启动计算，而应启用**逐层流水线重叠**（Layer-by-Layer Pipelined Streaming）：利用独立的高优先级 Copy Stream 传输第 $l+1$ 层权重的同时，Compute Stream 已开始执行第 $l$ 层的 Prefill 矩阵乘——只要单层传输时间不显著大于单层 Prefill 计算时间，绝大部分权重加载时间即可被隐藏。同时，**严禁在冷启动首请求的关键路径上同步执行 CUDA Graph 全量捕获**（如 `MiniEngine` 默认启动时循环捕获全部 Batch Size 耗时数秒）：冷启动首包必须立刻以 Eager Mode 接管并迅速吐出第一个 Token 守住 TTFT SLO，将 CUDA Graph 录制完全下沉至后台空闲窗口异步渐进完成。

---

## 5. 全景架构综合：构建全栈多租户 AI 推理基础设施

将 Lecture 18 的三篇文献置于整个 CS349D（L01–L18）的系统谱系中审视，可以清晰看到工业级多租户推理集群的全栈分层协作模型：

| 系统层级 | 代表机制 / 论文 | 管控核心资源 | 隔离 / 调度粒度 | 响应 / 抢占延迟量级 | CUDA Graph 兼容性 | 核心局限与下层依赖 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **硬件静态分区层** | NVIDIA MIG | SM + L2 + HBM 通道 | 固定物理切片（1g–7g） | 秒级重配（需排空任务） | 原生完全兼容 | 刚性碎片严重，无法工作守恒借用空闲算力/显存 |
| **驱动共享基线层** | NVIDIA MPS | 共享硬件队列与上下文 | 粗粒度线程百分比上限 | 毫秒级（无中段抢占） | 原生完全兼容 | 无物理空间隔离，严重 HoL 阻塞导致 P99 飙升 |
| **GPU OS 算力/功耗层** | **LithOS**（SOSP '25） | 物理 TPC + DVFS 频率 | 单 TPC 掩码 + 硬件对齐 Atom | **数十至百余微秒**（单 Atom） | 存在图捕获张力，需子图协同 | 不解决 HBM 显存静态锁死与跨进程 KV 池化；不支持跨 CTA 同步内核切分 |
| **GPU 显存气球层** | **Prism / `kvcached`**（'25） | HBM 物理页（KV + 权重） | **2 MB** CUDA VMM 物理页 | **亚毫秒级**（单次映射 ~80 μs） | **100% 原生兼容**（`eTensor` 稳址） | 需防 2 MB 页钉扎碎片；自身不提供微架构算力隔离 |
| **Serverless 生命周期层** | **Fork in the Road**（OSDI '25）+ `cudaCheckpoint` | 进程/上下文/权重/图初始化 | 预热 Worker + 树状 CoW 种子 | **数十毫秒级**端到端冷启动 | 须 Eager 首包接管 + 后台异步录图 | 需防 Bursty-Group 并发拉权重冲垮 PCIe 与主机内存锁 |

**与前序 CS349D 课程模块的深度耦合**：
- **回溯 [Lecture 01：Clockwork](../lec01-introduction/)**：Clockwork 早在 2020 年便提出“自底向上消除底层非确定性以换取严格尾延迟 SLO”，LithOS 正是在现代大模型与闭源驱动生态下，通过 TPC 隔离与透明 Kernel Atomizer 将这一确定性哲学的适用范围从简单 CNN 推理推进到了动态混部 LLM 与混合训练场景；
- **回溯 [Lecture 03：vLLM/SGLang](../lec03-serving-engines/) 与 [Lecture 09：长上下文缓存](../lec09-context-management/)**：PagedAttention 解决了**单引擎内部**的 KV 碎片化，却在**多引擎之间**筑起了静态显存高墙；Prism 的 `kvcached` 本质上是将分页虚拟化再向上推进一层——构建了跨进程的二级硬件页表虚拟化，使不同引擎的逻辑页表共同映射在弹性物理 HBM 池之上；
- **回溯 [Lecture 06：Prefill-Decode 分离](../lec06-disaggregation/) 与 [Lecture 14：前缀感知路由](../lec14-routing-balancing/)**：在多租户混部单卡中，LithOS 通过 TPC 切分与中段抢占实现了“单卡内逻辑 PD 干扰隔离”；而在多机集群中，Prism 的 Cluster-Level 调度器则与 Preble/Dynamo 的 KV 感知路由深度融合，联合优化**前缀命中率**与**反相关突发均衡**；
- **回溯 [Lecture 17：大规模 RL 推理](../lec17-rl-serving/)**：在同步 RLHF/RLVR 训练与推理同卡共置（Colocated）范式中，如何零拷贝快速释放/收回庞大的 KV Cache 显存供训练优化器与激活使用，正是 `kvcached` 气球原语在后训练集群中的直接延伸应用。

---

## 6. 课程实战闭环：`CS349D-MiniEngine` 的多租户演进与 Milestone 4 衔接

为了将 Lecture 18 的三篇论文彻底转化为可落地的代码级工程直觉，我们直接检视课程官方实战代码库 `upstream/miniengine/` 中负责显存预算、分页池与 CUDA Graph 的真实源码，定位单租户静态引擎走向多租户弹性基础设施的精确改造边界。

### 6.1 源码诊断：单租户静态锁死的三个代码现场

#### 现场一：静态显存配额硬锁死（`miniengine/engine.py`）

在 `upstream/miniengine/miniengine/engine.py` 第 286–330 行，引擎在启动时一次性按 `mem_fraction_static` 买断剩余物理 HBM：

```python
# 摘自 upstream/miniengine/miniengine/engine.py (L286-L330)
    def _compute_kv_pool_bytes(
        self,
        mem_fraction_static: float | None,
        kv_pool_gb: float | None,
        activation_reserve_gb: float,
    ) -> int:
        """Resolve the KV-pool byte budget from the various CLI knobs.

        Precedence:
          1. ``kv_pool_gb`` (explicit override) wins.
          2. ``mem_fraction_static`` (the milestone-spec flag): the pool
             gets (total * fraction) - already-allocated weights.
          3. Fall back to ``free GPU memory - activation_reserve_gb``.
        """
        if kv_pool_gb is not None:
            return int(kv_pool_gb * 1e9)

        if not torch.cuda.is_available():
            raise RuntimeError("paged mode requires a CUDA device")
        free, total = torch.cuda.mem_get_info()
        # weights are already allocated by this point, so total - free is a
        # close proxy for "everything else we've claimed so far".
        used = total - free

        if mem_fraction_static is not None:
            static_budget = int(total * mem_fraction_static)
            kv_pool_bytes = max(0, static_budget - used)
            logger.info(
                "mem-fraction-static=%.2f → static budget=%.1f GB, "
                "weights/etc used=%.1f GB → KV pool=%.1f GB",
                mem_fraction_static,
                static_budget / 1e9,
                used / 1e9,
                kv_pool_bytes / 1e9,
            )
            return kv_pool_bytes

        kv_pool_bytes = max(int(1e9), int(free - activation_reserve_gb * 1e9))
        logger.info(
            "GPU free=%.1f GB, activation reserve=%.1f GB → KV pool=%.1f GB",
            free / 1e9,
            activation_reserve_gb,
            kv_pool_bytes / 1e9,
        )
        return kv_pool_bytes
```

当两个 `MiniEngine` 进程同时部署在同一张 GPU（例如单张 24 GB L4 或 80 GB H100）上时，`mem_fraction_static` 立刻暴露出 Prism 论文所痛陈的经典困境：先启动的进程 A 若按默认配置买断整卡剩余显存，进程 B 直接启动 OOM；若人工将两进程各设为 `0.45`，则任一进程遇到突发并发时都无法借用另一进程闲置的 KV 物理页。

#### 现场二：物理分配耦合与扁平空闲列表碎片（`miniengine/kv_memory_pool.py`）

查看 `upstream/miniengine/miniengine/kv_memory_pool.py` 的完整核心实现：

```python
# 摘自 upstream/miniengine/miniengine/kv_memory_pool.py (L39-L128)
class KVMemoryPool:
    """Pre-allocated paged KV cache pool.

    Args:
        num_pages:    Total pages in the pool (capacity).  Page 0 is
                      reserved as a CUDA-graph scratch sink, so the
                      number of pages actually handed out is
                      ``num_pages - 1``.
        page_size:    Tokens per page.  Tunable knob — exposed as
                      ``--page-size`` on the CLI.
        num_layers:   Number of transformer layers.
        num_kv_heads: KV heads per layer (GQA).
        head_dim:     Per-head dimension.
        dtype:        KV dtype (typically bfloat16).
        device:       e.g. ``"cuda"``.
    """

    SCRATCH_PAGE = 0  # never handed out — graph padding writes here

    def __init__(
        self,
        num_pages: int,
        page_size: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: str,
    ) -> None:
        if num_pages < 2:
            raise ValueError(
                f"KV pool needs at least 2 pages (1 scratch + 1 usable), got {num_pages}"
            )

        self.num_pages = num_pages
        self.page_size = page_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device

        shape = (num_pages, page_size, num_kv_heads, head_dim)
        self.k_caches = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
        ]
        self.v_caches = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
        ]

        # Free list: every page except the reserved scratch page.
        self._free: list[int] = list(range(1, num_pages))

    def allocate(self, num_pages: int) -> list[int]:
        """Reserve ``num_pages`` pages and return their indices.

        Raises ``RuntimeError`` if the pool cannot satisfy the request.
        """
        if num_pages < 0:
            raise ValueError(f"num_pages must be non-negative, got {num_pages}")
        if num_pages == 0:
            return []
        if len(self._free) < num_pages:
            raise RuntimeError(
                f"KV pool exhausted: requested {num_pages}, "
                f"have {len(self._free)} free pages"
            )
        out = self._free[:num_pages]
        self._free = self._free[num_pages:]
        return out

    def free(self, page_indices: list[int]) -> None:
        """Return the listed pages to the free pool."""
        if not page_indices:
            return
        self._free.extend(page_indices)
```

这里暗藏三个直接关系到多租户改造的精妙细节：
1. **`torch.zeros(shape, ...)` 的物理绑定**：逐层调用 `torch.zeros` 会瞬间触发 `cudaMalloc` 并将全部物理页清零锁定；
2. **`SCRATCH_PAGE = 0` 的静态写汇约束**：如下文现场三所示，CUDA Graph 填充写入会固定写入 Page 0，因此在切换为 VMM 弹性张量后，Page 0 所在的第一个 2 MB 物理页绝对不可被气球 `cuMemUnmap`，必须永久钉扎；
3. **扁平空闲列表 `self._free` 诱发严重 2 MB 钉扎碎片**：`allocate` 从队头切片、`free` 往队尾追加，在变长请求多轮循环后，活跃页会彻底均匀打散至所有 2 MB VMM 物理块中，令 $P_{\text{reclaimable}} = (1 - u)^{M_{\text{blk}}} \to 0$。

#### 现场三：CUDA Graph 静态指针绑定与冷启动全量捕获税（`miniengine/engine.py`）

查看 `upstream/miniengine/miniengine/engine.py` 第 870–914 行的 `_CudaGraphRunner` 实现：

```python
# 摘自 upstream/miniengine/miniengine/engine.py (L870-L914)
    def capture_all(self) -> None:
        self._mempool = torch.cuda.graph_pool_handle()
        for bs in self.batch_sizes:
            self._capture(bs)
        logger.info("Captured CUDA graphs for batch sizes %s", self.batch_sizes)

    def _capture_flash_attn(self, bs: int) -> None:
        d = self.device
        # Pre-allocated input tensors — shapes fixed at capture, contents
        # rewritten at replay.  All point at the scratch page so a stray
        # capture-time K/V write goes nowhere harmful.
        ids = torch.zeros(1, bs, dtype=torch.long, device=d)
        pos = torch.zeros(1, bs, dtype=torch.long, device=d)
        slot = torch.full(
            (bs,), self.scratch * self.page_size, dtype=torch.long, device=d
        )
        cu = torch.arange(bs + 1, dtype=torch.int32, device=d)
        pt = torch.full((bs, self.max_pages), self.scratch, dtype=torch.int32, device=d)

        kwargs = dict(
            kv_pool_caches=self.engine._kv_pool_caches,
            slot_mapping=slot,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=1,
            max_seqlen_k=self.max_seqlen_k,
            block_table=pt,
        )
        for _ in range(3):
            with torch.inference_mode():
                _ = self.engine.model(ids, pos, **kwargs)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._mempool):
            with torch.inference_mode():
                logits, _ = self.engine.model(ids, pos, **kwargs)
```

这段真实代码同时印证了 Lecture 18 三篇论文的全部核心张力：
- `kv_pool_caches=self.engine._kv_pool_caches` 在 `torch.cuda.graph(graph)` 录制瞬间被固化为绝对虚拟地址指针——这正是为什么 `kvcached` 必须通过 `cuMemAddressReserve` + `eTensor` 保证虚拟基址终身静止不变；
- `capture_all()` 在服务初始化时顺序遍历所有 `batch_sizes` 执行 3 次 Warmup + 1 次同步录制，在真实 GPU 上轻易消耗数秒启动时间——这正是 *Fork in the Road* 剖析的**用户代码初始化延迟**在 LLM 引擎中的精确化身；
- `graph.replay()` 一次性发射整张计算图，绕过逐次 `cuLaunchKernel`，构成了 LithOS Kernel Atomizer 与静态图执行之间的架构协同边界。

### 6.2 `MiniEngine` 多租户改造蓝图：Slab-Aware 弹性 KV 池参考实现

若将多个 `MiniEngine` 进程共置在同一张物理 GPU 上，结合本讲三大系统的演进路线可精准落地为四步改造：

1. **接入 `kvcached` 弹性张量 `eTensor` 与物理块感知 Best-Fit 分配器**：
   将 `KVMemoryPool` 升级为 `ElasticKVMemoryPool`：虚拟容量 `max_num_pages` 按整卡最大可用 HBM 预留连续 VA，永久钉扎 `SCRATCH_PAGE = 0` 所在的 `slab_id = 0`，并将扁平 `self._free` 替换为按 `slab_id` 分桶的紧凑优先分配器：

```python
# MiniEngine 多租户升级参考：2 MB 物理块感知 Best-Fit 分配器 + kvcached VMM 气球接口
from collections import defaultdict

class SlabAwareElasticKVPool:
    """将 KVMemoryPool 改造为物理块感知的弹性池，彻底规避 2 MB VMM 页钉扎碎片。"""

    SCRATCH_PAGE = 0
    VMM_SLAB_BYTES = 2 * 1024 * 1024  # 2 MB CUDA VMM 物理页粒度

    def __init__(
        self,
        max_num_pages: int,
        page_size: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        vmm_backend,  # 封装 kvcached 的 cuMemAddressReserve / cuMemMap / cuMemUnmap
    ) -> None:
        self.page_size = page_size
        self.num_layers = num_layers
        elem_bytes = torch.tensor([], dtype=dtype).element_size()
        # 单层单个逻辑 KV 页（K 或 V 单独张量）字节数
        self.single_tensor_page_bytes = page_size * num_kv_heads * head_dim * elem_bytes
        self.pages_per_slab = max(1, self.VMM_SLAB_BYTES // self.single_tensor_page_bytes)
        self.num_slabs = (max_num_pages + self.pages_per_slab - 1) // self.pages_per_slab

        # 1. 创建连续虚拟地址弹性张量（基址恒定，100% 兼容 _CudaGraphRunner）
        shape = (self.num_slabs * self.pages_per_slab, page_size, num_kv_heads, head_dim)
        self.k_caches = [vmm_backend.create_etensor(shape, dtype) for _ in range(num_layers)]
        self.v_caches = [vmm_backend.create_etensor(shape, dtype) for _ in range(num_layers)]
        self.vmm = vmm_backend

        # 2. 按 2 MB 物理块分桶管理空闲逻辑页
        self._mapped_slabs: set[int] = set()
        self._free_in_slab: dict[int, list[int]] = defaultdict(list)

        # 3. 永久钉扎 slab 0，确保 SCRATCH_PAGE = 0 永不触发未映射写错误
        self._map_slab_all_layers(0)
        self._free_in_slab[0] = list(range(1, self.pages_per_slab))

    def _map_slab_all_layers(self, slab_id: int) -> None:
        if slab_id in self._mapped_slabs:
            return
        for l in range(self.num_layers):
            self.vmm.map_slab(self.k_caches[l], slab_id)
            self.vmm.map_slab(self.v_caches[l], slab_id)
        self._mapped_slabs.add(slab_id)
        if slab_id != 0:
            base = slab_id * self.pages_per_slab
            self._free_in_slab[slab_id] = list(range(base, base + self.pages_per_slab))

    def allocate(self, num_pages: int) -> list[int]:
        """Best-Fit 紧凑分配：优先填满已映射且剩余空闲槽位最少的 2 MB 物理块。"""
        out: list[int] = []
        while len(out) < num_pages:
            # 优先挑选已映射、非空且剩余空闲槽位最少的 slab（紧缩活跃页）
            candidates = [
                (len(free_list), sid)
                for sid, free_list in self._free_in_slab.items()
                if sid in self._mapped_slabs and len(free_list) > 0
            ]
            if not candidates:
                # 所有已映射物理块已 100% 填满，按需向全局共享池申请新 2 MB 物理块（气球放气）
                next_slab = self._pick_unmapped_slab()
                self._map_slab_all_layers(next_slab)
                candidates = [(len(self._free_in_slab[next_slab]), next_slab)]

            _, best_sid = min(candidates)
            take = min(num_pages - len(out), len(self._free_in_slab[best_sid]))
            out.extend(self._free_in_slab[best_sid][:take])
            del self._free_in_slab[best_sid][:take]
        return out

    def free(self, page_indices: list[int]) -> None:
        """释放逻辑页；一旦某个非零 2 MB 物理块彻底清空，立刻满足气球回收条件。"""
        touched_slabs: set[int] = set()
        for pid in page_indices:
            sid = pid // self.pages_per_slab
            self._free_in_slab[sid].append(pid)
            touched_slabs.add(sid)

        for sid in touched_slabs:
            if sid != 0 and len(self._free_in_slab[sid]) == self.pages_per_slab:
                # 整块 2 MB 物理页 100% 空闲：执行 cuMemUnmap 零拷贝归还全局池（气球充气）
                for l in range(self.num_layers):
                    self.vmm.unmap_slab(self.k_caches[l], sid)
                    self.vmm.unmap_slab(self.v_caches[l], sid)
                self._mapped_slabs.remove(sid)
                del self._free_in_slab[sid]

    def _pick_unmapped_slab(self) -> int:
        for sid in range(1, self.num_slabs):
            if sid not in self._mapped_slabs:
                return sid
        raise RuntimeError("Virtual KV address space exhausted")
```

2. **无缝挂载 LithOS 隔离同卡算力干扰**：
   无需修改 `miniengine/engine.py`、`miniengine/model.py` 或 `miniengine/scheduler.py` 的任何 PyTorch 逻辑，直接在两个 `MiniEngine` 进程启动时挂载 LithOS 驱动拦截层。即使进程 A 正在执行大 `--prefill-chunk-size` 的计算密集型 Prefill GEMM，LithOS 的 TPC Stealing 与 Kernel Atomizer 仍能将进程 B 的自回归 Decode 抢占延迟压制在单 Atom 微秒级边界内。
3. **遵循 *Fork in the Road* 消除冷启动阻塞**：
   将 `_CudaGraphRunner.capture_all()` 从同步阻塞初始化路径剥离，改为服务就绪后立即以 Eager Mode 接收首包请求，同时在请求间隙由后台低优先级线程按典型 Batch Size（如 1, 2, 4, 8, 16, 32）渐进录制 CUDA Graph。
4. **与本周截止的 [Milestone 4 高阶赛道](../milestone4-advanced/) 深度协同**：
   - **协同 Track 1（HiCache CPU 分层缓存）**：在 `miniengine/radix_cache.py` 中，当全局物理 HBM 触发气球收缩（Balloon Inflation）信号时，各引擎优先从 `RadixCache` 驱逐最冷的未锁定叶节点（`ref_count == 0`），通过非阻塞专用 CUDA Stream 将其异步 D2H 卸载至 Track 1 的 Pinned Host DRAM 缓冲池，随后将整空的 2 MB 物理页 `cuMemUnmap` 归还给突发兄弟引擎——既释放了物理 HBM，又保住了冷态多轮对话的前缀命中率；
   - **协同 Track 2（投机解码 Speculative Decoding）**：同卡同时加载 `Qwen/Qwen3-8B` Target 模型与 `Qwen/Qwen3-0.6B` Draft 模型本身就是一种轻量级多模型共置场景，利用静态显存统一池化与轻量级算力隔离（Right-Sizing 控制 Draft 模型的 TPC 占用），可避免小模型 Draft 浪费全卡算力；
   - **启发 Track 3（开放自主提案赛道）**：基于 CUDA VMM（`cupy` / C++ 扩展绑定 `cuMemAddressReserve` + `cuMemMap`）在单张 L4/H100 上构建双 `MiniEngine` 进程动态共享 KV 物理池的轻量级 `kvcached` 原型，对比静态 50%/50% 切分在突发不对称流量下的 TTFT/TPOT 与有效吞吐提升，正是一份极佳的 Track 3 与 Lecture 19 Project Presentation 选题。

---

## 7. 深度思考题与定量计算解析

### 思考题 1：统计复用容量边界与 Bursty-Group 相关性 $\rho$ 的经济学临界点

**题目**：某 AI 推理云平台需要在共享 H100 节点上同时在线托管 $K = 16$ 个长尾 LLM 服务。每个模型在 99% SLO（$z_\alpha = 2.33$）下的 KV Cache 动态显存需求服从均值 $\mu = 4\text{ GB}$、变异系数 $\text{CV} = \sigma / \mu = 1.5$（即 $\sigma = 6\text{ GB}$）的分布。忽略静态权重差异，仅比较满足 99% SLO 所需的**动态 KV 显存总容量**：
1. 计算采用**静态独立切分**（Static Partitioning）所需的总 KV 显存 $C_{\text{static}}$；
2. 假设系统部署了 Prism / `kvcached` 弹性共享池，分别计算以下三种相关性场景下所需的总 KV 显存 $C_{\text{shared}}(\rho)$ 及相对于静态切分的显存节约率：
   - （a）所有模型流量完全独立（$\rho = 0$）；
   - （b）存在生产集群常见的 Bursty-Group 关联突发（$\rho = 0.25$）；
   - （c）同一业务链路引发的强同步突发（$\rho = 0.64$）；
3. 若单卡可供这 16 个模型共享的动态 KV 总预算上限为 $200\text{ GB}$，求 Prism 集群宏平面调度器通过**反相关放置**必须将同卡模型的有效平均相关系数 $\rho$ 压低至多少以下，才能在不追加 GPU 卡数的前提下守住 99% SLO？

**解析与推导**：

1. **静态独立切分总容量**：
   每个模型独立峰值需求为 $V_{i,\max} = \mu + z_\alpha \sigma = 4 + 2.33 \times 6 = 17.98\text{ GB}$，16 个模型总计：

$$C_{\text{static}} = 16 \times 17.98\text{ GB} = \mathbf{287.68\text{ GB}}$$

2. **三种相关性下的弹性共享池容量与节约率**：
   聚合均值为 $K\mu = 16 \times 4 = 64\text{ GB}$，标准差缩放因子 $z_\alpha \sigma = 2.33 \times 6 = 13.98\text{ GB}$，代入 $C_{\text{shared}}(\rho) = 64 + 13.98 \sqrt{16 + 16 \times 15 \rho} = 64 + 13.98 \sqrt{16 + 240\rho}$：
   - **（a）独立突发（$\rho = 0$）**：

$$C_{\text{shared}}(0) = 64 + 13.98 \times \sqrt{16} = 64 + 55.92 = \mathbf{119.92\text{ GB}}$$

     相比静态切分节约 $(287.68 - 119.92) / 287.68 = \mathbf{58.31\%}$ 的动态显存；
   - **（b）中等 Bursty-Group（$\rho = 0.25$）**：

$$C_{\text{shared}}(0.25) = 64 + 13.98 \times \sqrt{16 + 60} = 64 + 13.98 \times 8.718 \approx \mathbf{185.87\text{ GB}}$$

     节约率大幅回落至 $(287.68 - 185.87) / 287.68 = \mathbf{35.39\%}$；
   - **（c）强同步突发（$\rho = 0.64$）**：

$$C_{\text{shared}}(0.64) = 64 + 13.98 \times \sqrt{16 + 153.6} = 64 + 13.98 \times 13.023 \approx \mathbf{246.06\text{ GB}}$$

     节约率仅剩 **14.47%**，单机弹性池几乎失去大部分复用红利。

3. **反相关放置的有效相关性上界 $\rho_{\max}$**：
   令 $C_{\text{shared}}(\rho_{\max}) \le 200\text{ GB}$：

$$64 + 13.98 \sqrt{16 + 240 \rho_{\max}} \le 200 \implies \sqrt{16 + 240 \rho_{\max}} \le \frac{136}{13.98} \approx 9.728$$

   两边平方得 $16 + 240\rho_{\max} \le 94.64$，解得：

$$\rho_{\max} \le \frac{78.64}{240} \approx \mathbf{0.328}$$

   **工程结论**：即便单卡已部署零拷贝 `kvcached` 气球，集群调度器仍必须确保共置同卡模型的两两平均突发相关性不超过 $0.328$；否则必须将强正相关模型拆分至不同物理卡上，与错峰模型交叉混部。

---

### 思考题 2：LithOS 硬件对齐 Kernel Atomizer 的波数 $k$ 最优区间与尾延迟压缩核算

**题目**：在一张配备 $N_{\text{TPC}} = 66$ 个物理 TPC 的 NVIDIA H100 GPU 上运行 LithOS。某后台训练租户 B 在空闲窗口通过 TPC Stealing 借用了全部 $M = 66$ 个 TPC，发射一个包含 $G = 31{,}680$ 个 Thread Blocks 的巨型反向传播 GEMM 内核。已知该内核在每个 TPC 上可并发驻留 $w = 4$ 个 Thread Blocks（即单满波容量 $M \cdot w = 264$ 个 Thread Blocks），单波执行时间 $t_w = 50\;\mu\text{s}$。LithOS 每次发射一个 Atom 的额外软件与硬件提交开销为 $c_{\text{launch}} = 4\;\mu\text{s}$，调度器触发抢占与切换 TPC 掩码的响应开销为 $T_{\text{sched}} = 15\;\mu\text{s}$。
1. 计算无原子化（直接发射原巨型内核）时的总执行时间 $T_{\text{kernel}}$，以及高优先级推理租户 A 在此时到达所遭受的最坏队头阻塞延迟；
2. 若系统要求租户 A 的抢占等待延迟严格不超过 $\Delta_{\text{SLO}} = 250\;\mu\text{s}$，同时要求由内核切分引入的后台训练吞吐损耗不超过 $\epsilon_{\max} = 2.5\%$，求满足双边约束的硬件对齐波数 $k$ 的全部可行整数解，并给出对应的 Atom 线程块数 $b$；
3. 取满足条件的最小整数波数 $k_{\min}$ 与最大整数波数 $k_{\max}$，分别核算两者的实际最坏抢占延迟、相对吞吐损耗，以及相对于无原子化基线的尾延迟压缩倍数。

**解析与推导**：

1. **无原子化基线耗时与最坏阻塞延迟**：
   总满波数为 $G / (M \cdot w) = 31{,}680 / 264 = 120$ 个满波，因此整核执行时间与最坏 HoL 阻塞延迟高达：

$$T_{\text{kernel}} = 120 \times 50\;\mu\text{s} = 6{,}000\;\mu\text{s} = \mathbf{6.0\text{ ms}}$$

2. **硬件对齐波数 $k$ 的双边可行域求解**：
   - **吞吐损耗下界**（$\epsilon(k) \approx \frac{c_{\text{launch}}}{k \cdot t_w} \le \epsilon_{\max}$）：

$$k \ge \left\lceil \frac{4\;\mu\text{s}}{0.025 \times 50\;\mu\text{s}} \right\rceil = \left\lceil \frac{4}{1.25} \right\rceil = \lceil 3.2 \rceil = \mathbf{4}$$

   - **抢占尾延迟上界**（$k \cdot t_w + T_{\text{sched}} \le \Delta_{\text{SLO}}$）：

$$k \le \left\lfloor \frac{250\;\mu\text{s} - 15\;\mu\text{s}}{50\;\mu\text{s}} \right\rfloor = \left\lfloor \frac{235}{50} \right\rfloor = \lfloor 4.7 \rfloor = \mathbf{4}$$

   由此得到唯一严格同时满足两大严苛 SLA 约束的最优整数波数 **$k = 4$**（对应每个 Atom 包含 $b = 4 \times 264 = \mathbf{1{,}056}$ 个 Thread Blocks，整个巨型内核被透明切分为 $31{,}680 / 1{,}056 = 30$ 个完美满波对齐的 Atoms，零波尾量化浪费）。

3. **性能收益与权衡核算**：
   - 在 $k = 4$ 处，最坏抢占等待延迟为：

$$T_{\text{preempt}} = 4 \times 50\;\mu\text{s} + 15\;\mu\text{s} = \mathbf{215\;\mu\text{s}}\text{（0.215 ms）}$$

   - 相对于无原子化的 $6.0\text{ ms}$ 队头阻塞，尾延迟直接压缩了 $6{,}000 / 215 \approx \mathbf{27.9\times}$；
   - 后台训练总耗时仅由 $6{,}000\;\mu\text{s}$ 微增至 $30 \times (200 + 4) = 6{,}120\;\mu\text{s}$，相对吞吐损耗精确为 $120 / 6{,}000 = \mathbf{2.0\%}$（严格低于 $2.5\%$ 红线）。若进一步放宽 $\Delta_{\text{SLO}}$ 至 $320\;\mu\text{s}$，则 $k \in \{4, 5, 6\}$ 均可行，取 $k_{\max} = 6$ 可将吞吐损耗进一步压低至 $1.33\%$，同时保持 $315\;\mu\text{s}$ 亚毫秒级抢占响应。

---

### 思考题 3：Prism / `kvcached` 的 2 MB 物理页钉扎概率与 `MiniEngine` 紧凑分配收益核算

**题目**：在单张 80 GB H100 上使用 `CS349D-MiniEngine` 部署 **Qwen3-8B**（$L = 36$ 层，GQA $H_{\text{kv}} = 8$，$d_h = 128$，BF16 每元素 2 字节）。假设单进程逻辑页大小配置为 `page_size = 16` tokens，采用逐层独立 K/V 张量布局（即 `self.k_caches[l]` 与 `self.v_caches[l]` 各自绑定 CUDA VMM 2 MB 物理页）。
1. 计算单层单个 K（或 V）逻辑页的字节大小，以及单块 $2\text{ MB}$ CUDA VMM 物理页内包含的逻辑页槽位数 $M_{\text{blk}}$；
2. 若当前已为该引擎映射了 $N_{\text{slab}} = 200$ 块 $2\text{ MB}$ 物理页（覆盖全模型 $36$ 层 K+V，总计映射显存 $200 \times 2 \times 36 \times 2\text{ MB} = 28.8\text{ GB}$ 的虚拟切片对应容量；或简化为分析单层张量已映射的 $200$ 块 2 MB 物理页，共 $400\text{ MB}$），当突发过去后，该模型真实活跃逻辑 KV 占用率跌落至 $u = 10\%$（理论上 $90\%$ 物理显存处于空闲状态）。分别计算：
   - （a）使用 `MiniEngine` 原始扁平空闲表 `self._free`（活跃页均匀随机分布）时，单块 2 MB 物理页完全空闲可回收的概率 $P_{\text{reclaimable}}$ 以及期望可回收的物理页块数；
   - （b）改用第 6.2 节的 **Slab-Aware Best-Fit 紧凑分配 + 必要轻量级整理** 后，理论上最多可回收多少块 2 MB 物理页（保留 `slab 0` 永久钉扎 `SCRATCH_PAGE`），并计算实际可释放给兄弟模型的显存比例。

**解析与推导**：

1. **单层逻辑页体积与单块 2 MB 物理页槽位数 $M_{\text{blk}}$**：
   单层 K 张量每个逻辑页（`page_size = 16` tokens）的字节数为：

$$s_{\text{page}} = 16 \times 8 \times 128 \times 2\text{ B} = 32{,}768\text{ B} = \mathbf{32\text{ KB}}$$

   因此，每块 $2\text{ MB} = 2{,}048\text{ KB}$ 的 CUDA VMM 物理页内包含的逻辑页槽位数为：

$$M_{\text{blk}} = \frac{2{,}048\text{ KB}}{32\text{ KB}} = \mathbf{64\text{ 个逻辑页/物理块}}$$

2. **两种分配策略下的气球回收率悬殊对比**：
   单层张量总计包含 $200 \times 64 = 12{,}800$ 个逻辑页，其中活跃页为 $10\% \times 12{,}800 = 1{,}280$ 个逻辑页，空闲页高达 $11{,}520$ 个。
   - **（a）原始扁平空闲表（随机散落）**：
     单块 2 MB 物理页 64 个槽位全部避开活跃页的概率为：

$$P_{\text{reclaimable}} = (1 - 0.10)^{64} = 0.9^{64} \approx \mathbf{0.118\%}$$

     在 $200$ 块物理页中，期望能够通过 `cuMemUnmap` 回收的物理页块数仅为：

$$\mathbb{E}[N_{\text{reclaim}}^{\text{flat}}] = 199 \times 0.00118 \approx \mathbf{0.23\text{ 块}} \quad (\text{实际几乎为 } \mathbf{0\text{ 块}}!)$$

     高达 $90\%$ 的空闲显存被零散的 $10\%$ 活跃逻辑页死死钉扎，气球回收率趋近于零。
   - **（b）Slab-Aware Best-Fit 紧凑分配 + 整理**：
     全部 $1{,}280$ 个活跃逻辑页（加上被永久占用的 `SCRATCH_PAGE = 0`，共 $1{,}281$ 个逻辑槽位）最多只需紧凑排布在：

$$N_{\text{used\_slabs}} = \left\lceil \frac{1{,}281}{64} \right\rceil = \mathbf{21\text{ 块 2 MB 物理页}}$$

     其余 $200 - 21 = \mathbf{179\text{ 块}}$ 2 MB 物理页全部实现 100% 整空，可立即执行 `cuMemUnmap` 零拷贝归还全局池，实际物理显存回收率从 **0.12%** 跃升至 $179 / 200 = \mathbf{89.5\%}$，几乎贴合 $90\%$ 的理论物理极限！

---

### 思考题 4：结合 *Fork in the Road* 对 Serverless LLM 端到端冷启动进行全链路定量拆解

**题目**：某 Serverless GPU 推理平台需在单张 H100 上从休眠态冷启动一个 8B BF16 模型（权重总计 $16\text{ GB}$，共 $L = 32$ 层，单层权重 $0.5\text{ GB}$），处理一条长度为 $1{,}024$ tokens 的输入 Prompt，输出首字（TTFT）。假设主机 Pinned DRAM 至 GPU HBM 的实测 PCIe Gen5 单向带宽为 $50\text{ GB/s}$；单层在 H100 上执行 $1{,}024$ tokens Prefill 的实际耗时为 $t_{\text{prefill}}^{(l)} = 0.6\text{ ms}$。对比以下两种工程架构的端到端首请求 TTFT 拆解：
1. **传统无优化冷启动架构**（串行执行）：
   - 通用容器控制面调度与沙箱启动：$60\text{ ms}$；
   - Python/PyTorch 进程启动与依赖导入：$1{,}800\text{ ms}$；
   - `cuCtxCreate` 初始化 CUDA 上下文：$200\text{ ms}$；
   - 从主机盘/页缓存读取并反序列化 Safetensors 权重 + H2D 拷贝（受限于并发主机页锁与磁盘/PCIe 争用，有效综合速率仅 $8\text{ GB/s}$）：$2{,}000\text{ ms}$；
   - 同步执行 `_CudaGraphRunner.capture_all()` 捕获 8 档 Batch Size：$3{,}200\text{ ms}$；
   - 首请求 32 层 Prefill 执行：$32 \times 0.6\text{ ms} = 19.2\text{ ms}$。
2. **AFaaS + GPU 快照全栈优化架构**：
   - 扁平化本地控制面（FRI 思想）选中常驻预热 Worker（已持有 CUDA Context 与 PyTorch 运行时）：$3\text{ ms}$；
   - 通过预对齐 Host Pinned DRAM（黄金快照布局，零反序列化、绕过内核锁）执行**逐层流水线异步 H2D DMA + Compute 重叠**（每传输完一层权重立即开始该层 Prefill 计算）；
   - 首包采用 **Eager Mode 立即接管**（跳过同步 CUDA Graph 捕获，移至后台空闲异步执行）。

分别计算两种架构的端到端 TTFT 与总加速比，并判断在优化架构的逐层流水线中，究竟是 **PCIe 传输受限**还是 **Prefill 计算受限**；若并发冷启动导致同一 PCIe Root Complex 上同时有 4 个模型争抢带宽，分析为何必须引入反相关放置与带宽整形。

**解析与推导**：

1. **传统无优化冷启动端到端 TTFT**：

$$\text{TTFT}_{\text{naive}} = 60 + 1{,}800 + 200 + 2{,}000 + 3{,}200 + 19.2 = \mathbf{7{,}279.2\text{ ms}}\text{（7.28 秒）}$$

   可以清晰看到：真正的首字计算仅占 **$19.2\text{ ms}$（0.26%）**，超过 **99.7%** 的时间全部死于控制面、运行时导入、反序列化与同步 CUDA Graph 捕获——完美印证 *Fork in the Road* 的核心警示。

2. **AFaaS + GPU 快照全栈优化架构的端到端 TTFT 与瓶颈判定**：
   - 单个 Transformer 层（$0.5\text{ GB}$）经由 $50\text{ GB/s}$ PCIe Gen5 的 H2D 传输耗时为：

$$t_{\text{h2d}}^{(l)} = \frac{0.5\text{ GB}}{50\text{ GB/s}} = \mathbf{10.0\text{ ms/layer}}$$

   - 对比单层 Prefill 计算耗时 $t_{\text{prefill}}^{(l)} = 0.6\text{ ms} \ll 10.0\text{ ms}$：**流水线严格受限于 PCIe H2D 传输带宽**（Transfer-Bound）。
   - 逐层流水线重叠总耗时为“全部 32 层连续 H2D 传输时间 + 最后第 32 层的单层 Prefill 尾步耗时”（前 31 层的 $31 \times 0.6 = 18.6\text{ ms}$ 计算全部被隐藏在后继层的权重传输窗口之内）：

$$T_{\text{pipe}} = 32 \times 10.0\text{ ms} + 0.6\text{ ms} = \mathbf{320.6\text{ ms}}$$

   - 叠加 $3\text{ ms}$ 扁平控制面调度，全栈优化后的端到端首字延迟为：

$$\text{TTFT}_{\text{opt}} = 3 + 320.6 = \mathbf{323.6\text{ ms}}$$

   - 相对于传统冷启动实现 $7{,}279.2 / 323.6 \approx \mathbf{22.5\times}$ 的端到端 TTFT 压缩（若再借助同机已有热态基座权重的 **GPU CoW 只读映射** 跳过权重 H2D 传输，仅加载数十 MB LoRA 适配器，更可进一步压至 **$25\text{ ms}$ 级**！）。

3. **Bursty-Group 并发 PCIe 争抢雪崩分析**：
   若缺乏集群级反相关放置，同一台服务器共享同一 PCIe Root Complex 的 4 个模型因 Bursty-Group 同时触发冷启动，每个模型分得的有效 PCIe 带宽骤降至 $50 / 4 = 12.5\text{ GB/s}$，单层 H2D 耗时暴涨 4 倍至 $40\text{ ms}$，端到端 TTFT 立即从 $323.6\text{ ms}$ 恶化至 **$1{,}283.6\text{ ms}$**（同时持续打满 PCIe 通道也会挤占同机热态节点的 KV 卸载/RDMA 通信链路）。因此，必须将 **集群反相关放置（降低同主机并发冷启动度）**、**基座权重 GPU CoW 共享** 与 **DMA 带宽整形** 联合落地，方能在高并发生产流量下兑现真正的毫秒级 Serverless GPU 推理。
