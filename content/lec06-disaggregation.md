在 Stanford CS349D（Spring 2026，*AI Inference Infrastructure*）的课程体系中，第 6 讲（Wed Apr 15：**Disaggregation**）承接 [Lecture 05：批处理演进](../lec05-batching/) 中 Orca 迭代级连续批处理所暴露的跨阶段干扰瓶颈，聚焦大语言模型（LLM）在线推理系统最关键的架构分水岭——**Prefill-Decode 物理分离**（PD Disaggregation）与**同置分块混合批处理**（Colocated Chunked Prefill）。

本讲系统精解两篇必读核心材料——**DistServe**（USENIX OSDI 2024，[`arXiv:2401.09670`](https://arxiv.org/abs/2401.09670)）与 **NVIDIA Dynamo & NIXL**（NVIDIA Developer Blog, 2025），以及两篇选读基石论文——**Splitwise**（ISCA 2024，[`arXiv:2311.18677`](https://arxiv.org/abs/2311.18677)）与 **Sarathi-Serve**（USENIX OSDI 2024），并完整贯通问题建模、带宽感知放置、非阻塞显存直传通信原语、同置与分离的精确量化边界，以及课程实战 `CS349D-MiniEngine` 在 [Milestone 1](../milestone1-batching/)、[Milestone 3](../milestone3-chunked-radix/) 与 [Milestone 4](../milestone4-advanced/) 中的源码级工程落地。

---

## 1. 问题根源：GPU Roofline 剪刀差与同置连续批处理的跨阶段失配

在自回归 Transformer 推理中，单条用户请求天然分裂为两个硬件行为完全相反的执行阶段，且分别对应两条独立的线上服务等级目标（Service Level Objective, SLO）。

### 1.1 Roofline 算术强度分叉的定量推导

现代加速器的片上算力增速远超片外显存带宽增速，形成了显著的**算力-带宽剪刀差**。以数据中心旗舰卡 **NVIDIA H100 SXM** 与课程实验平台 **NVIDIA L4** 为例，硬件屋顶线拐点（Roofline Ridge Point）分别为：

- **NVIDIA H100 SXM**（BF16 峰值算力 $F_{\text{peak}} = 989\text{ TFLOPS}$，HBM3 带宽 $B_{\text{HBM}} = 3.35\text{ TB/s}$）：

$$I_{\text{ridge}}^{\text{H100}} = \frac{F_{\text{peak}}}{B_{\text{HBM}}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295\text{ FLOPs/Byte}$$

- **NVIDIA L4**（BF16 峰值算力 $F_{\text{peak}} \approx 121\text{ TFLOPS}$，GDDR6 显存带宽 $B_{\text{GDDR6}} = 300\text{ GB/s}$）：

$$I_{\text{ridge}}^{\text{L4}} = \frac{121 \times 10^{12}}{300 \times 10^{9}} \approx 403\text{ FLOPs/Byte}$$

对于参数量为 $P$、采用 BF16（每参数 $2\text{ Bytes}$）存储权重的稠密 Transformer，一次前向传播共同处理 $N_{\text{tok}}$ 个活跃 Token 时，全部线性层（QKV 投影、Output 投影与 MLP/FFN）的总浮点计算量约为 $2 P N_{\text{tok}}\text{ FLOPs}$，全量模型权重读取量为 $2 P\text{ Bytes}$。忽略激活与 KV Cache 访存时，线性层的算术强度（Arithmetic Intensity）为：

$$I_{\text{linear}} \approx \frac{2 P N_{\text{tok}}}{2 P} = N_{\text{tok}}\text{ FLOPs/Byte}$$

由此直接导出了 Prefill 与 Decode 两个阶段的硬件物理分裂：

| 维度 | Prefill（预填充阶段） | Decode（自回归解码阶段） |
| :--- | :--- | :--- |
| **每步活跃 Token 数** | 单条 Prompt 即包含 $N_{\text{tok}} = L_{\text{in}}$（常达 $512$–$128\text{K}$） | 每条请求每步仅 $1$ 个新 Token，全批共 $N_{\text{tok}} = B_d$ |
| **核心计算形态** | 高并行矩阵-矩阵乘（GEMM）与因果块注意力 | 单请求退化为矩阵-向量乘（GEMV），依赖大 $B_d$ 凑 GEMM |
| **算术强度与物理瓶颈** | $I_{\text{linear}} \ge 512 > I_{\text{ridge}}$，典型的**计算受限**（Compute-Bound） | 单请求 $I_{\text{linear}} \approx 1 \ll I_{\text{ridge}}$，极端的**显存带宽受限**（Memory-Bandwidth-Bound） |
| **核心用户感知 SLO** | **TTFT**（Time-to-First-Token，首字延迟） | **TPOT**（Time-Per-Output-Token）或 **TBT / ITL**（Token 间生成延迟） |
| **吞吐与并发诉求** | 单条长 Prompt 即可饱和 Tensor Core，无需盲目扩大批大小 | 必须最大化并发批大小 $B_d$ 以摊薄每步全量权重读取开销 |

### 1.2 为什么 Orca 连续批处理仍无法同时守住双 SLO

[Lecture 05](../lec05-batching/) 引入的 **Orca 迭代级连续批处理**（Iteration-Level Continuous Batching）虽然将调度粒度从“请求结束”细化到了“单次前向迭代”，消除了静态批处理高达 $50\%$–$85\%$ 的尾部填充空洞，但在**同置架构**（Colocated Serving，即 Prefill 与 Decode 在同一组 GPU 上共享执行引擎与显存池）下，依然无法逃脱 TTFT 与 TPOT 的零和博弈：

1. **Prefill-Prioritizing 策略**（如早期 vLLM 默认策略）：新请求到达后优先立即执行完整 Prompt 的 Prefill。该策略压低了排队 TTFT，但只要一条长度 $L_{\text{in}} \ge 2048$ 的新请求进入迭代，单步执行耗时就会从数十毫秒骤增至数百毫秒，导致同批所有正在解码的活跃请求整体冻结，产生剧烈的**生成停顿**（Generation Stalls），直接击穿 TPOT / ITL 的 P99 SLO。
2. **Decode-Prioritizing 策略**：为保护在线用户的平滑流式阅读体验，推迟新请求的 Prefill 直至在途 Decode 批次缩水。这不仅导致新请求长时间排队、击穿 TTFT SLO，还使 GPU 长期停留在低算术强度的访存受限泥潭，峰值算力严重闲置。

围绕这一核心矛盾，学术界与工业界在 2024–2025 年分化并演化出两条代表性架构主线：

- **路线 A · 物理分离架构**（PD Disaggregation）：以 **DistServe**（OSDI '24）、**Splitwise**（ISCA '24）与 **NVIDIA Dynamo**（2025）为代表，将 Prefill 与 Decode 物理拆分至独立的 GPU 资源池，解耦并行策略与硬件选型，并通过高速互联（NVLink / GPUDirect RDMA）异步迁移 KV Cache；
- **路线 B · 同置无停顿重构**（Colocated Stall-Free Scheduling）：以 **Sarathi-Serve**（OSDI '24）为代表，在单引擎内部通过**分块预填充**（Chunked Prefills）与统一 Token 预算将长 Prefill 切片“搭便车”混入 Decode，压平单步执行时间波动。

---

## 2. 必读论文一：DistServe（OSDI 2024，`arXiv:2401.09670`）

**核心文献**：Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu 等（北京大学 / UC San Diego），*DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*，USENIX OSDI 2024，[`arXiv:2401.09670`](https://arxiv.org/abs/2401.09670)。

### 2.1 同置部署的两大结构性病灶

DistServe 首先从系统机理上论证：即便现有同置引擎启用了迭代级连续批处理甚至分块预填充，在严格双延迟 SLO 约束下仍存在两大无法根除的结构性矛盾。

#### 病灶一：不可消除的跨阶段干扰（Prefill-Decode Interference）

- **全量混批干扰**：若将完整 Prefill 与正在进行的 Decode 打包入同一迭代步，所有 Decode 请求被迫等待计算量庞大的 Prefill 结束，TPOT 出现成倍脉冲式抖动；反过来，大量并发 Decode 请求占用的显存读取与算子调度时间也会拖慢 Prefill 的完成时刻，拉高 TTFT。
- **分块混批的残留妥协**：即便采用 Chunked Prefill 将长 Prompt 切块，只要迭代中存在 Prefill 分块，单步执行延迟仍会被分块算力消耗抬高。系统被迫在“压小分块尺寸 $C$ 保 TPOT（导致算术强度跌破 $I_{\text{ridge}}$ 且引发显著历史 KV 重读）”与“放大分块保计算效率（劣化 TPOT）”之间做痛苦妥协。与此同时，两类阶段仍共享同一张卡的 HBM 带宽、L2 Cache 与显存容量，在显存压力下彼此挤占。

#### 病灶二：资源分配与并行策略的强制耦合（Coupled Parallelism & Resource Allocation）

即便假设跨阶段干扰为零，Prefill 与 Decode 在最优模型并行拓扑 $(\text{TP}, \text{PP})$ 与硬件副本分配上也天然背道而驰：

1. **Prefill 实例的最优并行策略** $\pi_P = (\text{TP}_P, \text{PP}_P)$：
   - 核心目标是满足 $S_{\text{TTFT}}$ 的同时最大化单卡吞吐。单条长 Prompt 已具备充足算术强度，不必追求大 Batch；
   - 增大**张量并行度**（Tensor Parallelism, TP）可近线性缩短单请求预填充时间，但只要单实例的预填充耗时已经满足 $S_{\text{TTFT}}$，继续提高 TP 会引入每层两次 `AllReduce` 同步通信税，反而降低每张 GPU 的有效吞吐；
   - 因此 Prefill 实例偏好**刚好满足 $S_{\text{TTFT}}$ 的最小 TP**，并将剩余 GPU 资源投入**数据并行**（DP）或**流水线并行**（PP）以线性扩充系统吞吐（PP 仅在阶段边界传输低开销的点对点激活，且长 Prompt 下吞吐效率高于过度切分的 TP）。
2. **Decode 实例的最优并行策略** $\pi_D = (\text{TP}_D, \text{PP}_D)$：
   - 核心目标是满足 $S_{\text{TPOT}}$ 的同时最大化并发批大小 $B_d$ 以摊薄权重访存；
   - 增大 `PP` 可在避免高频率层内 `AllReduce` 的前提下成倍扩展可用 KV Cache 显存池，容纳更大并发批次（适合 TPOT 相对宽松、吞吐优先的场景）；
   - 当 $S_{\text{TPOT}}$ 极其严苛时，Decode 则需要较高的 `TP` 聚合多张 GPU 的 HBM 带宽，将单步权重与 KV 读取时间压至 $S_{\text{TPOT}}$ 以下。
3. **同置强制耦合的代价**：同置架构强迫 Prefill 与 Decode 共享完全一致的 GPU 副本数量、显存配额与 $(\text{TP}, \text{PP})$ 拓扑。为了满足严苛的 TTFT 而拉高 TP 会让 Decode 蒙受不必要的通信开销；为了容纳大 Decode Batch 而采用高 PP 又会拉长单请求 Prefill 延迟——至少一方必然严重偏离帕累托最优前沿。

### 2.2 分离式执行架构与每卡有效吞吐（Per-GPU Goodput）形式化定义

DistServe 将整个推理集群物理拆分为独立管理的 **Prefill 实例池**（P-Instances）与 **Decode 实例池**（D-Instances）。单条请求的端到端生命周期如下：

1. **请求接入与路由**：新请求抵达全局调度器后，依据负载状况被路由至空闲或队列最短的 P 实例；
2. **独立预填充**：P 实例使用专属并行配置 $\pi_P = (\text{TP}_P, \text{PP}_P)$ 对输入 Prompt 执行高吞吐计算，并采样产生第 $1$ 个输出 Token（即完成 TTFT 边界）；
3. **跨池 KV Cache 迁移**：P 实例将预填充产生的整套 **KV Cache** 及首个生成 Token 状态，通过高速互联（节点内 NVLink 或跨节点 InfiniBand RDMA）发送至选定的目标 D 实例；
4. **独立批量解码**：D 实例接收 KV Cache 后，利用专属并行配置 $\pi_D = (\text{TP}_D, \text{PP}_D)$ 将该请求合并入大批量自回归解码循环，直至生成 `<EOS>` 或触达最大输出长度。

为科学衡量在线系统的真实服务能力，DistServe 摒弃了无延迟约束的裸吞吐（Raw Throughput），将**每卡有效吞吐**（Per-GPU Goodput）确立为系统一等优化目标——定义为：在确保集群中至少 $p$（论文默认 $p = 90\%$）的请求**同时满足** TTFT 与 TPOT 两项延迟 SLO 的前提下，单张 GPU 平均所能承受的最大请求到达率 $\lambda$：

$$\text{Goodput} = \max_{(N_P, N_D, \pi_P, \pi_D)} \left\{ \frac{\lambda}{N_P \cdot g_P(\pi_P) + N_D \cdot g_D(\pi_D)} \;\middle|\; \mathbb{P}(\text{TTFT} \le S_{\text{TTFT}}) \ge 0.9,\; \mathbb{P}(\text{TPOT} \le S_{\text{TPOT}}) \ge 0.9 \right\}$$

其中：
- $g_P(\pi_P) = \text{TP}_P \cdot \text{PP}_P$ 与 $g_D(\pi_D) = \text{TP}_D \cdot \text{PP}_D$ 分别为单个 P 实例与单个 D 实例占用的 GPU 数量；
- $N_P, N_D \in \mathbb{Z}^+$ 分别为 P 实例与 D 实例的副本数量；
- 整个集群受**稳态流量守恒约束**支配：

$$N_P \cdot \mu_P(\pi_P) \ge \lambda, \qquad N_D \cdot \mu_D(\pi_D) \ge \lambda$$

这里 $\mu_P(\pi_P)$ 表示单个采用策略 $\pi_P$ 的 P 实例在满足 $\mathbb{P}(\text{TTFT} \le S_{\text{TTFT}}) \ge 0.9$ 条件下所能承载的最大稳态到达率（包含 KV 传输延迟计入 TTFT）；$\mu_D(\pi_D)$ 表示单个采用策略 $\pi_D$ 的 D 实例在满足 $\mathbb{P}(\text{TPOT} \le S_{\text{TPOT}}) \ge 0.9$ 条件下所能承载的最大稳态到达率。

在给定单一最优策略对 $(\pi_P, \pi_D)$ 时，为消除两池之间的木桶瓶颈，理想副本配比满足流率平衡条件：

$$\frac{N_P}{N_D} \approx \frac{\mu_D(\pi_D)}{\mu_P(\pi_P)}$$

### 2.3 分析型性能仿真器与带宽感知放置算法

在拥有数十乃至数百张 GPU 的集群中，联合搜索 $(N_P, N_D, \text{TP}_P, \text{PP}_P, \text{TP}_D, \text{PP}_D)$ 及物理节点映射若依赖真机部署压测，搜索空间开销完全不可接受。DistServe 为此设计了**分析型性能仿真器**（Analytical Simulator）与**双场景带宽感知放置算法**（Bandwidth-Aware Placement Algorithm）。

#### 1. 高精度分析型仿真器

- 对给定模型结构与目标 GPU 硬件，通过轻量级算子微基准标定线性投影（GEMM）、注意力计算、显存搬运与集合通信（`AllReduce` / P2P `Send-Recv`）的时间模型；
- 输入业务工作负载的经验长度分布 $(L_{\text{in}}, L_{\text{out}})$ 与双 SLO 目标 $(S_{\text{TTFT}}, S_{\text{TPOT}})$，仿真器采用离散事件驱动方式模拟请求到达队列、动态组批、每步前向耗时与跨池 KV 传输耗时；
- 通过二分搜索到达率 $\lambda$，在毫秒级时间内准确测算出任意候选并行配置 $\pi_P, \pi_D$ 的单实例最大 SLO 达标吞吐 $\mu_P(\pi_P)$ 与 $\mu_D(\pi_D)$，极大压缩了搜索代价。

#### 2. 两类集群互联带宽下的放置算法

针对模型体积与集群互联拓扑的差异，DistServe 将放置策略清晰划分为两种情形：

1. **高互联带宽集群**（单实例不跨物理节点，或集群具备全双工高速背板如高带宽 NVLink / InfiniBand）：
   - 由于跨池 KV 传输耗时相比计算时间极小且不构成瓶颈，算法将 P 池与 D 池的并行策略搜索空间**彻底解耦**；
   - 分别在 P 候选集中搜索单卡效率 $\mu_P(\pi_P) / g_P(\pi_P)$ 最优的 $\pi_P^*$，在 D 候选集中搜索 $\mu_D(\pi_D) / g_D(\pi_D)$ 最优的 $\pi_D^*$；
   - 按流率平衡关系配平副本数 $(N_P, N_D)$，并在物理映射时优先将存在频繁 KV 交互的 P 实例与 D 实例共置于**同一物理节点内**（走机内 NVLink 零跨机网卡开销）或同一高速交换机域内。
2. **低跨节点带宽集群**（超大模型如 175B 必须跨多节点部署，且跨机网卡带宽受限）：
   - 当单个 P 实例或 D 实例本身就需要跨越多个 8 卡物理节点时，若把完整的 P 实例放于节点 A/B、把 D 实例放于节点 C/D，海量 KV Cache 必须穿越受限的跨节点网卡，引发严重网络拥塞与 TTFT 飙升；
   - DistServe 提出**阶段对齐共置策略**（Stage-Aligned Placement）：将 P 实例的第 $i$ 个流水线阶段（Pipeline Stage $i$）与 D 实例对应的第 $i$ 个流水线阶段放置于**同一物理节点内**（例如节点 0 同时运行 P 的前一半层与 D 的前一半层，节点 1 同时运行 P 的后一半层与 D 的后一半层）；
   - 通过阶段对齐，P 实例第 $i$ 阶段生成的层间 KV Cache 只需经由**节点内部高速 NVLink** 即可直达同节点上的 D 实例第 $i$ 阶段，完全规避了跨节点低速网络瓶颈（跨节点通信仅保留极轻量的流水线层间激活张量）。

### 2.4 KV Cache 跨池迁移体积的精确量化

在物理分离架构中，当长度为 $L_{\text{in}}$ 的 Prompt 在 P 实例计算完毕后，必须向 D 实例迁移的 KV Cache 总字节数为（计入现代分组查询注意力 Grouped-Query Attention, GQA）：

$$V_{\text{KV}}(L_{\text{in}}) = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{elem}} \cdot L_{\text{in}} = s_{\text{kv}} \cdot L_{\text{in}}$$

其中系数 $2$ 对应 Key 与 Value 两个张量，$b_{\text{elem}}$ 为元素字节宽度（FP16 / BF16 下 $b_{\text{elem}} = 2\text{ B}$，FP8 KV 量化下 $b_{\text{elem}} = 1\text{ B}$）。

以生产级典型模型 **Llama-3 70B**（$n_{\text{layers}} = 80$，$n_{\text{kv\_heads}} = 8$，$d_{\text{head}} = 128$，BF16 精度 $b_{\text{elem}} = 2\text{ B}$）为例：

$$s_{\text{kv}} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} = 320\text{ KiB/token}$$

当输入长度 $L_{\text{in}} = 4096$ 时，单条请求需要迁移的 KV Cache 总量为：

$$V_{\text{KV}}(4096) = 4096 \times 320\text{ KiB} = 1{,}310{,}720\text{ KiB} = 1.25\text{ GiB} \approx 1.342\text{ GB}$$

在不同互联硬件上的非流水线整包传输延迟如下：
- **机内 NVLink**（H100 单向有效带宽约 $450\text{ GB/s}$）：$T_{\text{xfer}} = \frac{1.342\text{ GB}}{450\text{ GB/s}} \approx \mathbf{2.98\text{ ms}}$；
- **单口 InfiniBand NDR RDMA**（有效带宽约 $50\text{ GB/s}$）：$T_{\text{xfer}} = \frac{1.342\text{ GB}}{50\text{ GB/s}} \approx \mathbf{26.8\text{ ms}}$；
- **4 卡张量并行聚合 4 口 IB RDMA**（聚合带宽 $200\text{ GB/s}$）：$T_{\text{xfer}} = \frac{1.342\text{ GB}}{200\text{ GB/s}} \approx \mathbf{6.7\text{ ms}}$。

可见，在现代 GQA 模型叠加高速 NVLink / 多口 InfiniBand 集群上，KV 跨池迁移耗时远低于长 Prompt 的数百毫秒预填充耗时，构成了 PD 分离成立的物理基础；但若换成未采用 GQA 的传统 MHA 超大模型（如 OPT-175B，单 Token KV 高达数 MB），或降级至低速以太网，传输开销则会迅速反噬 TTFT。

### 2.5 OSDI '24 实测收益与静态分离的架构局限

- **实证性能收益**：在涵盖多轮聊天（ShareGPT）、代码补全（HumanEval）与长文档摘要（LongBench / Summarization）等真实工作负载、覆盖 OPT-13B / 66B / 175B 等多款模型的集群评测中，DistServe 在保证 $> 90\%$ 请求同时满足 TTFT 与 TPOT 双重 SLO 的前提下，相比 SOTA 同置推理系统（包括 vLLM 与启用了 Chunked Prefill 的系统）实现了最高 **$7.4\times$ 的请求到达率提升**，或在同等到达率下支持 **$12.6\times$ 更严苛的延迟 SLO**。
- **核心架构局限**：
  1. **静态配比引发的资源搁浅**（Resource Stranding）：DistServe 依赖离线标定与稳态流量分布 $(L_{\text{in}}, L_{\text{out}})$ 决定固定的副本配比 $(N_P, N_D)$。在线上流量随昼夜或业务形态剧烈漂移时（如白天短输出长检索 RAG，夜间短输入超长思维链 CoT），固定划分会导致一侧池子排队违约、另一侧池子算力大量闲置。
  2. **超长上下文与前缀缓存协同缺失**：当开启前缀缓存（Prefix Caching）且输入长达 $128\text{K}$ 时，P 实例可能仅计算了未命中的少量后缀 Token，而 D 实例仍需要完整历史前缀的 KV Cache。此时数据流不能再简单简化为“P 算完直推 D”，必须引入全局分层 KV 缓存池与缓存感知路由——这直接指向下文的 **NVIDIA Dynamo** 以及 [Lecture 09：长上下文缓存管理](../lec09-context-management/) 中的 **Mooncake**。

---

## 3. 必读材料二：NVIDIA Dynamo 与 NIXL（NVIDIA, 2025）

**核心文献与工程定位**：NVIDIA Developer Blog，*Introducing NVIDIA Dynamo: A Low-Latency Distributed Inference Framework for Scaling Reasoning AI Models*（2025），面向多节点大规模 GPU 集群（如 H100 集群与 GB200 NVL72 机柜级系统）的开源分布式推理框架，原生兼容 **TensorRT-LLM**、**vLLM** 与 **SGLang** 推理引擎后端。

### 3.1 从学术原型到推理大模型生产集群的三大鸿沟

随着 DeepSeek-R1、o1/o3 等**推理大模型**（Reasoning AI Models）与多步 Agentic 工作流成为线上主流，单次请求的生成长度从数百 Token 跃升至数万 Token（长思维链 Chain-of-Thought, CoT），同时多轮工具调用与检索增强（RAG）产生了海量跨请求重叠的前缀（Shared Prefix）。将 DistServe 这类静态学术原型部署到百卡/千卡级生产集群时，撞上了三道刚性工程壁垒：

1. **非平稳负载剧烈漂移**：同一套推理集群在一天内可能频繁切换于“极高 $L_{\text{in}}/L_{\text{out}}$ 比的长文档检索”与“极低 $L_{\text{in}}/L_{\text{out}}$ 比的长思维链推理”之间，静态 $(N_P, N_D)$ 配比必然陷入严重的资源搁浅与 SLA 违约；
2. **无状态路由摧毁前缀缓存局部性**：传统的四层/七层负载均衡器（如轮询 Round-Robin 或最短队列 Least-Connections）完全无视各 Worker 上已缓存的 KV 状态，把共享同一长系统提示词或知识库文档的请求打散到不同 P-Worker，导致前缀缓存命中率坍塌、重复 Prefill 算力白白浪费；
3. **NCCL 集合通信原语与推理弹性天然冲突**：训练框架成熟的 **NCCL** 要求通信域（Communicator）内全部 Rank 同步初始化并维持强一致状态机。在百节点分离式推理池中，任意单个 P/D Worker 故障宕机或弹性扩缩容都会触发全局通信域重建甚至挂起；此外，NCCL 仅面向 GPU-to-GPU 集合通信，无法原生统一管理 Host DRAM、NVMe SSD 与远端对象存储构成的分层 KV 内存空间。

### 3.2 NVIDIA Dynamo 四大架构支柱深度拆解

NVIDIA Dynamo 将生产级分布式推理运行时解耦为四个正交协同的系统支柱：

#### 支柱一：Disaggregated P/D Serving 与全生命周期 Worker 编排

- **独立并行拓扑与动态卸载阈值**：将 Prefill 与 Decode 拆分为独立扩缩容的 Worker 池，各池独立配置最优模型并行拓扑——例如在 GB200 NVL72 大 NVLink 域内为 Decode 配置超高带宽专家并行（EP）/ 张量并行（TP），或在多机 H100 上为 Prefill 配置低 TP + 高 DP。同时引入动态路由阈值：对于极短 Prompt（计算耗时甚至低于跨池调度与元数据交接开销），允许直接在 D-Worker 本地执行预填充以省去迁移延迟；仅对超过阈值的长 Prompt 卸载至远程 P-Worker。
- **Kubernetes 原生拓扑感知编排**：依托 Kubernetes 生态与拓扑感知编排组件（如实现跨机架 / NVLink 域 Gang Scheduling 的 **Grove Operator**），完整管理 GPU Worker 从冷启动拉取模型权重、向全局 **KV 块管理器**（KV Block Manager, KVBM）注册本地显存槽位，到缩容或角色转换时执行优雅排空（Drain）与资源回收的全生命周期。

#### 支柱二：SLA-Driven Inference Planner（SLA 驱动推理规划器）

- 作为集群级的**闭环控制平面**（Closed-Loop Control Plane），Planner 持续采集全集群的细粒度实时遥测数据：实际观测 TTFT 与 ITL/TPOT 分位数、P 池与 D 池队列等待深度、各节点 KV 显存水位、以及滑动时间窗内的真实输入/输出长度分布 $(L_{\text{in}}, L_{\text{out}})$。
- 基于在线排队与延迟预测模型，Planner 动态求解在当前实时流量分布下守住双 SLA 所需的最少 GPU 数量与最优 $N_P : N_D$ 配比，进而自动触发两类控制动作：
  1. **池级弹性扩缩容**（Autoscaling）：独立增减 P-Worker 或 D-Worker 副本数；
  2. **在线角色重分配**（Online Re-role）：当总卡数固定但业务形态漂移时，将处于空闲状态的 P 节点在线切换为 D 节点（或反向切换），消除资源搁浅并压低集群总拥有成本（TCO）。

#### 支柱三：KV-Aware Smart Router（KV 感知智能路由器）

Smart Router 通过全局 **KV Block Manager**（KVBM）持续追踪所有活跃 Worker 上驻留 KV 块的哈希索引（基于 Token 序列分块哈希构成的全局 Radix / Block-Hash 映射视图）。当新请求 $r$ 抵达时，路由器不再盲目做无状态分发，而是联合权衡**前缀缓存命中节省的预填充计算量**与**目标节点当前的队列拥塞延迟**。

设候选 Prefill 节点集合为 $\mathcal{W}_P$，请求 $r$ 的输入 Prompt 总长度为 $L_{\text{in}}(r)$，在候选节点 $w \in \mathcal{W}_P$ 上可命中的已缓存前缀长度为 $L_{\text{hit}}(r, w)$，路由器求解如下加权路由代价最小化目标：

$$w^* = \arg\min_{w \in \mathcal{W}_P} \Big[ \alpha \cdot T_{\text{prefill}}\!\big(L_{\text{in}}(r) - L_{\text{hit}}(r, w)\big) + (1 - \alpha) \cdot T_{\text{queue}}(w) \Big]$$

该目标函数天然具备两项关键自适应行为：
1. **前缀最大化复用**：当节点 $w$ 命中了绝大部分或全部系统提示词前缀时，剩余未命中计算量 $L_{\text{in}}(r) - L_{\text{hit}}(r, w)$ 趋近于 $0$，几乎完全跳过昂贵的 Prefill 阶段；
2. **热点自动溢出与多副本扩散**：如果某个极热门的系统提示词仅缓存在单一节点 $w_0$ 上，纯粹追求最大化 $L_{\text{hit}}$ 会引发严重热点拥塞。随着 $T_{\text{queue}}(w_0)$ 快速攀升，权衡系数 $\alpha \in (0, 1)$ 会自动促使后续请求溢出到次优空闲节点 $w_1$；一旦 $w_1$ 完成计算并将前缀注册进 KVBM，该热前缀即在集群内自然形成多副本扩散，实现缓存命中率与负载均衡的动态帕累托最优。

#### 支柱四：NIXL（NVIDIA Inference Transfer Library）

**NIXL** 是 Dynamo 专为大规模推理数据面打造的高性能**非阻塞、异步、零拷贝点对点显存与存储传输库**（Zero-Copy Point-to-Point Transfer Library），彻底取代了 NCCL 在分离式 KV 迁移中的角色：

1. **多传输协议与多级介质统一抽象**：NIXL 底层自动探测物理硬件拓扑，为每一对源/目标内存区域动态选择线速最高的数据路径：
   - 同节点 / GB200 NVL72 同机柜内：直接走 **CUDA IPC / NVLink / NVSwitch** 实现极低延迟显存直连；
   - 跨物理节点：通过 **GPUDirect RDMA** 经由 InfiniBand / RoCE / UCX 完成跨机 VRAM-to-VRAM 单边直写，完全绕开主机 CPU 内存拷贝与操作系统内核态中断；
   - 分层缓存与冷数据卸存：原生统一支持 **PCIe**（GPU HBM $\leftrightarrow$ Host Pinned DRAM）、**NVMe-oF** 以及分布式对象存储，将 KV 迁移与分层缓存换入换出统一在同一套内存注册与传输原语之下。
2. **彻底解耦计算与通信、原生支持非对称布局**：
   - 采用无状态点对点内存注册与单边读写，无任何全局集合同步栅栏；任意单节点宕机、扩容或缩容仅影响相关点对点传输句柄，绝不阻塞集群其他在线 Worker；
   - 原生支持**非对称并行拓扑**（例如从 `TP=2` 的 P-Worker 向 `TP=8` 的 D-Worker 传输，或两端采用不同 KV 分页布局）下的细粒度 **Scatter-Gather**（散聚）异步页级传输，且不抢占 GPU SM 计算流。
3. **逐层异步流水线掩盖模型**：
   当 NIXL 开启逐层异步推送（Layer-Wise Async Transfer）时，第 $l$ 层计算完 K/V 投影即刻挂入后台传输流，与第 $l+1$ 层的 GPU 前向计算并行推进。设模型共有 $n_{\text{layers}}$ 层，单层预填充计算耗时为 $t_{\text{layer}}^{\text{prefill}}$，NIXL 推送单层 KV 的传输耗时为 $t_{\text{layer}}^{\text{xfer}}$，则在 TTFT 关键路径上**额外暴露的纯通信延迟**为：

$$T_{\text{exposed}} = \max\!\left(0,\; (n_{\text{layers}} - 1)\!\left(t_{\text{layer}}^{\text{xfer}} - t_{\text{layer}}^{\text{prefill}}\right)\right) + t_{\text{layer}}^{\text{xfer}}$$

只要满足 $t_{\text{layer}}^{\text{xfer}} \le t_{\text{layer}}^{\text{prefill}}$，前 $n_{\text{layers}} - 1$ 层的跨池 KV 传输延迟即被计算 **100% 隐藏**，关键路径仅暴露最后一层的单层传输时间 $t_{\text{layer}}^{\text{xfer}}$。

### 3.3 生产级工程复杂度与三大系统陷阱

将 Dynamo 推向百节点生产环境时，仍必须正面处理三类深层分布式系统挑战：

1. **高驱逐率下的元数据最终一致性**（Metadata Churn & Eventual Consistency）：各 Worker 本地显存池的 LRU 驱逐随时发生，若每次页驱逐都同步强一致广播给所有 Router，控制面网络与锁竞争将瞬间过载。生产系统必须采用异步批量增量上报，并容忍路由视图存在毫秒级轻微陈旧（Eventual Consistency）——即便路由命中判断偶发失效，节点仍可安全退化为本地重算，确保功能绝对正确。
2. **角色切换冷启动与权重重切分窗口**（Re-role Cold Start & Thrashing）：当 SLA Planner 决定将闲置 P 节点在线转为 D 节点时，若两侧并行拓扑不同（例如 P 池 `TP=2`、D 池 `TP=8`），权重重切分或从存储拉取数十至数百 GB 参数会产生数秒乃至数十秒的容量切换窗口；同时必须先将待切换 P 节点置为 **Drain**（排空）状态，通知 Router 摘除其缓存索引并等待在途 NIXL 传输结束，防止引发高频热前缀失效造成的“缓存雪崩”。因此 Planner 必须引入**滞回阈值**（Hysteresis）与滑动趋势预测，防止瞬时流量抖动引发角色来回震荡（Thrashing）。
3. **数据面网络带宽争抢与 QoS 隔离**：若 NIXL 的跨机 RDMA KV 流量与 Decode 池内部 `TP` / `EP` 的高频低延迟集合通信共享同一物理 InfiniBand 网卡与交换机队列，突发的大块 KV 传输会造成网络排队微突发，直接拉抖在线 Decode 的 TPOT 尾延迟。生产集群必须通过硬件流量类别（Traffic Class / QoS 优先级）或专用物理通信平面实现严格隔离。

---

## 4. 选读论文一：Splitwise（ISCA 2024，`arXiv:2311.18677`）

**核心文献**：Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri 等（Microsoft & University of Washington），*Splitwise: Efficient generative LLM inference using phase splitting*，Proceedings of the 51st Annual International Symposium on Computer Architecture（ISCA 2024），[`arXiv:2311.18677`](https://arxiv.org/abs/2311.18677)。

### 4.1 数据中心视角：算力、显存与功耗的三维失衡剖析

与几乎同期发表、聚焦同构集群每卡 Goodput 的 DistServe 不同，微软研究院的 **Splitwise** 从超大规模云数据中心的**硬件采购成本**（TCO）与**机柜供电功耗预算**（Power Budget）切入，对生产级 LLM 推理执行了细粒度的硬件行为画像，揭示了一项关键事实：

- **Prompt 计算阶段**（Prefill）：需要极高的矩阵峰值算力来压低 TTFT，能够充分榨干 NVIDIA H100 等最新旗舰加速卡的 Tensor Core 算力与高热设计功耗（TDP）；
- **Token 生成阶段**（Decode）：即便采用最先进的连续批处理与调度策略，Decode 对 H100 旗舰级峰值算力的利用率依然极低，真正的硬件制约是**显存带宽**与**显存容量**。用昂贵且高功耗的 H100 执行 Decode，本质上是在为大量闲置的 Tensor Core 支付高额硬件折旧与电费。

### 4.2 异构三池集群架构（Prompt Pool + Token Pool + Mixed Pool）

基于上述硬件画像，Splitwise 将“阶段拆分”（Phase Splitting）进一步推进至**异构硬件池化**（Heterogeneous Hardware Pooling），把推理集群逻辑划分为三个互补池：

1. **Prompt Pool（高算力专池）**：部署最新旗舰高算力 GPU（如 **H100**），专职处理计算密集型 Prompt Prefill，以最少卡数压低 TTFT 并最大化每瓦算力产出；
2. **Token Pool（高带宽性价比专池）**：部署硬件成本更低、TDP 功耗更低、但 HBM 显存带宽与容量性价比更优的加速卡（如 **A100** 或专为带宽/能效比优化的推理卡），专职承载大批次访存受限的 Token 自回归解码；
3. **Mixed Pool（弹性混合缓冲池）**：在集群中保留少量可同时执行 Prompt 与 Token 生成的混合节点。当线上流量发生突发峰谷或输入/输出比例短暂偏离稳态时，Mixed Pool 像水库一样弹性承接溢出负载，有效缓解静态双池划分造成的局部过载与资源搁浅。

### 4.3 逐层流水线异步 KV 传输（Layer-Wise Pipelined KV Transfer）

为了避免将完整 Prompt 的 KV Cache 全部积压至最后一层计算完成才启动跨机发送（否则跨机传输延迟会全额串行叠加到 TTFT 上），Splitwise 针对现代数据中心的高速背板互联（InfiniBand / RoCE / NVLink）设计了**逐层异步流水线传输协议**：

- **计算与传输细粒度重叠**：一旦 Prompt 机器完成 Transformer 第 $l$ 层的 Key/Value 投影计算，立即在后台非阻塞地将第 $l$ 层的 KV 状态推送至预先分配好的目标 Token 机器显存，而 Prompt 机器的 GPU 无需等待传输完成，立刻无缝转入第 $l+1$ 层的前向计算；
- **预先路由与显存握手**：控制面在请求进入 Prompt 机器前（或预填充初期）即选定目标 Token 机器并预留 KV 槽位，使逐层推送能够零等待直写目标显存，将整包传输延迟压缩至单层传输量级（即前文推导的 $T_{\text{exposed}}$ 模型）。

### 4.4 ISCA '24 实测收益与互补价值

在涵盖吞吐、硬件采购成本（Cost）与机柜功耗（Power）的三维约束评估中，Splitwise 相比传统同置部署方案取得了极为显著的基础设施效率跃升：
- **降本增效点**：在**降低 $20\%$ 硬件成本**的同时，实现 **$1.4\times$ 的更高吞吐**；
- **同预算极限点**：在**相同的成本与机柜功耗预算**下，实现高达 **$2.35\times$ 的吞吐提升**。

Splitwise 与 DistServe 共同奠定了 PD 分离的理论与系统基石：前者证明了异构硬件匹配与逐层流水传输的 TCO/功耗红利，后者确立了双 SLO Goodput 形式化模型与独立并行策略搜索框架，两者共同演化为 NVIDIA Dynamo 等新一代工业级分离式集群的标准范式。

---

## 5. 选读论文二：Sarathi-Serve（OSDI 2024）

**核心文献**：Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey Tumanov, Ramachandran Ramjee（Georgia Tech & Microsoft Research India），*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*，USENIX OSDI 2024。

在将系统拆分到多台机器并付出跨机 KV 传输与分布式编排代价之前，**Sarathi-Serve** 回答了一个极其锋利的系统问题：**在单引擎同置（Colocated）架构内部，仅靠调度与批处理重构，究竟能把吞吐–延迟权衡推向怎样的极限？**

### 5.1 生成停顿（Generation Stalls）的定量剖析

Sarathi-Serve 系统性剖析了 Orca 与早期 vLLM 在并发请求流中的调度困境，将同置混跑中导致解码尾延迟失控的根因命名为**生成停顿**（Generation Stalls）：

- 在 **Prefill-Prioritizing** 调度器（如早期 vLLM）中，每当一条新请求到达，引擎会暂停在途 Decode 批次，完整执行该新请求的 Prompt Prefill。若一条 $L_{\text{in}} = 4096$ 的 Prompt 耗时 $300\text{ ms}$，所有同批正在以 $30\text{ ms/token}$ 平滑吐字的 Decode 请求都会被生生卡顿 $300\text{ ms}$，TBT（Time Between Tokens）P99 瞬间飙升一个数量级；
- 在 **Decode-Prioritizing** 调度器中，为避免卡顿而延后新请求，则既打爆新用户的 TTFT，又让在途 Decode 长期处于低算术强度的显存带宽空转状态。

### 5.2 核心机制：Chunked Prefills 与 Stall-Free Batching

Sarathi-Serve 提出两项紧密协同的引擎调度机制，从根源上驯服同置架构下的生成停顿：

#### 1. 分块预填充（Chunked Prefills）

将一条长度为 $L_{\text{in}}$ 的长 Prompt 沿序列维度均匀切分为若干个长度不超过上限的子块（Chunks），分散到多个连续的前向迭代步中渐进式完成预填充。每一块在计算注意力时，既计算当前块内的因果自注意力，又通过标准因果掩码回看此前各分块已写入 KV Cache 的历史上下文，保证数学计算结果与整段一次性 Prefill **完全等价**。

- **消除迭代计算尖峰**：把原本独占 GPU 数百毫秒的单次巨型计算，平滑打散为多个耗时可控的均匀迭代步；
- **消除流水线并行气泡**（Pipeline Bubbles）：在跨多卡采用**流水线并行**（Pipeline Parallelism, PP）部署超大模型时，传统系统中包含长 Prefill 的微批次（Micro-batch）与纯 Decode 微批次耗时相差数十倍，导致下游 Stage 出现严重的流水线等待气泡；Chunked Prefill 构造出计算量高度一致的**均匀批次**（Uniform Batches），大幅压缩了 PP 气泡率。

#### 2. 基于 Token 预算的无停顿批处理（Stall-Free Batching）

调度器为每一次前向迭代设定一个严格的**总 Token 预算** $\tau$（亦记作 $B_{\text{tok}}$），并执行确定性的两步装包策略：

1. **第一步（保障 Decode 零停顿）**：优先将当前全部 $B_d$ 条活跃 Decode 请求装入本轮迭代，共消耗 $B_d$ 个 Token 预算（每条 Decode 请求消耗 $1$ 个 Token 槽位）；
2. **第二步（剩余预算填充 Prefill Chunk）**：若 $\tau - B_d > 0$，则从等待队列或正在分块预填充的请求中，按剩余配额截取一个长度为 $C = \min(L_{\text{rem}}, \tau - B_d)$ 的 Prefill 子块，拼入**同一个混合前向批次**（Hybrid Batch）协同执行；若剩余预算仍有盈余，可继续装入下一条待 Prefill 请求的子块直至填满 $\tau$。

#### 算术强度“搭便车”（Piggybacking）原理

Stall-Free Batching 之所以能在守住 TBT 的同时拉升全局吞吐，本质上利用了 GPU Roofline 的**权重访存摊薄效应**：

- 假设当前有 $B_d = 32$ 条 Decode 请求独自运行在 H100 上（$I_{\text{ridge}} \approx 295$），线性层算术强度仅 $I_{\text{linear}} \approx 32 \ll 295$，GPU 绝大部分时间卡在 HBM 权重读取上，Tensor Core 存在巨大的闲置算力裕度；
- 通过将 $C = 480$ 个 Prefill Chunk Token 混入同一混合批次，总活跃 Token 数跃升至 $\tau = B_d + C = 512 > I_{\text{ridge}}$；
- 在这一步前向传播中，全部线性层的模型权重**只需从 HBM 读取一次**，即可同时完成 $32$ 个 Decode Token 与 $480$ 个 Prefill Token 的矩阵计算！Decode 请求近乎“免费”地搭上了 Prefill 计算块的便车，而整个混合迭代的执行延迟被总预算 $\tau$ 严格封顶在 $T_{\text{iter}}(\tau) \le S_{\text{TBT}}$ 以内，彻底消除了长尾停顿。

### 5.3 显存上界收益与历史 KV 重读代价的精确推导

Chunked Prefill 带来了显著的峰值显存收益，但也伴随着不可忽视的访存代价，构成该机制的精确数学边界：

1. **单步激活显存收敛至 $O(C)$**：在单次整段 Prefill 中，单步前向传播的 Query 投影、Attention 中间分数缓冲以及 MLP 中间激活张量随总输入长度 $O(L_{\text{in}})$（并发下为 $O(\sum L_{\text{in},i})$）线性膨胀，在长 Prompt 或高并发下极易击穿显存触发 CUDA OOM；启用分块后，单步前向的活跃 Token 数被严格封顶于 $\tau$（分块上限 $C$），峰值激活显存被硬锁在 $O(C)$。
2. **历史 KV Cache 重复读取膨胀**（Repeated KV Read Penalty）：设一条长度为 $L_{\text{in}}$ 的 Prompt 被切分为 $K = \lceil L_{\text{in}} / C \rceil$ 个分块（为简化表达设 $L_{\text{in}} = K \cdot C$）。当引擎计算第 $k$ 个分块（$k = 1, 2, \dots, K$）的注意力时，除了处理当前块内 $C$ 个新 Token 之外，还必须从 HBM **重新读取**前 $k - 1$ 块已经计算并写入 KV Cache 的全部历史键值对（共 $(k - 1) C$ 个 Token）。因此，整个预填充阶段相对整段一次性 Prefill（$K = 1$）**额外产生的历史 KV 读取总量**为：

$$V_{\text{KV}}^{\text{extra}} = \sum_{k=1}^{K} (k - 1) C \cdot s_{\text{kv}} = \frac{K(K - 1)}{2} C \cdot s_{\text{kv}} = \frac{K - 1}{2} \cdot L_{\text{in}} \cdot s_{\text{kv}}$$

该公式揭示了 Chunked Prefill 的核心约束：如果为了满足极其严苛的 TBT SLO 而把分块尺寸 $C$ 压得过小，分块数 $K$ 线性攀升，历史 KV Cache 的 HBM 重读流量将放大约 $\frac{K - 1}{2}$ 倍，同时每块还需支付额外的算子发射（Kernel Launch）开销，最终反噬 TTFT 与有效吞吐。

### 5.4 OSDI '24 实测收益与工业界遗产

在严格 TBT 延迟 SLO 约束下，Sarathi-Serve 在多款主流模型与硬件配置上实现了显著的有效服务容量（Serving Capacity）跃升：
- **单卡 A100（Mistral-7B）**：有效服务容量提升最高 **$2.6\times$**；
- **双卡 A100（Yi-34B）**：有效服务容量提升最高 **$3.7\times$**；
- **多卡流水线并行（Falcon-180B）**：结合均匀批次消除 PP 气泡，有效服务容量提升高达 **$5.6\times$**。

如今，Sarathi-Serve 开创的 **Chunked Prefill + Token Budget** 调度范式已被 **vLLM V1**、**SGLang** 与 **TensorRT-LLM** 全面吸纳为单实例同置引擎的默认底座，也构成了集群级 PD 分离架构必须超越的强基线。

---

## 6. 核心架构辩论：Colocated Chunked Prefill vs. PD Disaggregation 的精确量化边界

### 6.1 四篇核心系统文献全景横向对照

| 系统 / 论文 | 架构路线 | 核心优化目标 | 并行与硬件策略 | KV 数据面与缓存机制 | 核心权衡与适用边界 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DistServe**（OSDI '24，必读） | 物理 PD 分离（同构集群） | 给定 $(S_{\text{TTFT}}, S_{\text{TPOT}})$ 下最大化**每卡 Goodput** | P/D 独立 $(\text{TP}, \text{PP})$ 协同搜索与分析仿真器；跨机大模型采用 **Stage 对齐共置** | 跨池 P2P KV 传输（机内 NVLink / 跨机 IB RDMA） | 静态离线配比难以适应昼夜负载漂移，易出现资源搁浅 |
| **NVIDIA Dynamo**（2025，必读） | 物理 PD 分离（生产级弹性集群） | 长思维链推理（CoT）与多轮 Agent 的**低延迟 + 动态弹性 SLA** | 独立 P/D 池 + **SLA-Driven Planner** 动态扩缩与在线 Re-role + K8s 拓扑调度 | **NIXL** 非阻塞零拷贝传输（支持多级介质与异构散聚）+ **KV-Aware Router** | 需工程化处理高驱逐率元数据一致、Re-role 权重切换与 RDMA QoS 隔离 |
| **Splitwise**（ISCA '24，选读） | 物理 PD 分离（异构硬件池） | **吞吐 / TCO 成本 / 机柜功耗**三维联合优化 | Prompt 池（H100）+ Token 池（A100/低功耗带宽卡）+ **Mixed Pool** 缓冲 | **逐层异步流水线传输**（Layer $l$ 推送与 Layer $l+1$ 计算重叠） | 依赖高速跨机背板（IB/RoCE），在大规模异构数据中心中性价比优势突出 |
| **Sarathi-Serve**（OSDI '24，选读） | 同置混批（Colocated） | 消除同置 **Generation Stalls**，稳定守住 TBT/TPOT | P/D 共享统一 $(\text{TP}, \text{PP})$，均匀混合批次消除流水线并行气泡 | 零跨机 KV 传输，但存在 $\approx \frac{K-1}{2}\times$ 的历史 KV HBM 重读代价 | 小集群、低速网络、极短输出首选；极严苛 TPOT 下因 $C$ 过小效率坍塌 |

### 6.2 从定性争论到精确数学交叉条件

CS349D 研讨课的核心思辨在于：**既然 Sarathi-Serve 的 Chunked Prefill 已经能在单引擎内用零跨机通信消除生成停顿，在什么定量条件下我们才真正需要升级到 DistServe / Splitwise / Dynamo 的物理 PD 分离？**

设模型总参数量为 $P$，层数为 $n_{\text{layers}}$，隐藏层维度为 $d_{\text{model}}$，单 Token 全层 KV Cache 字节数为 $s_{\text{kv}}$，单卡有效算力为 $F_{\text{gpu}}$，单卡显存带宽为 $B_{\text{HBM}}$，单卡对外互联有效带宽为 $B_{\text{nic}}$。

#### 条件一：逐层流水线完全隐藏 KV 传输的单卡带宽下界

在采用 $T$ 卡张量并行的 Prefill 实例上，处理长度为 $L_{\text{in}}$ 的 Prompt 时，单层前向计算耗时（包含线性投影与因果注意力二次项，系数约 $2(P/n_{\text{layers}}) L_{\text{in}} + 4 d_{\text{model}} L_{\text{in}}^2$）与单层经由 $T$ 条互联通道并行推送 KV 的耗时分别为：

$$t_{\text{layer}}^{\text{prefill}} \approx \frac{2 (P / n_{\text{layers}}) L_{\text{in}} + 4 d_{\text{model}} L_{\text{in}}^2}{T \cdot F_{\text{gpu}}}, \qquad t_{\text{layer}}^{\text{xfer}} = \frac{(s_{\text{kv}} / n_{\text{layers}}) L_{\text{in}}}{T \cdot B_{\text{nic}}}$$

令 $t_{\text{layer}}^{\text{xfer}} \le t_{\text{layer}}^{\text{prefill}}$，等式两边同时消去 $T$、$n_{\text{layers}}$ 与 $L_{\text{in}}$，得到**逐层流水线实现 100% 隐藏通信的精确单卡带宽阈值**：

$$B_{\text{nic}} \ge B_{\text{nic}}^* = \frac{s_{\text{kv}} \cdot F_{\text{gpu}}}{2 P + 4 n_{\text{layers}} d_{\text{model}} L_{\text{in}}}$$

**定量洞察**：代入 **Llama-3 70B**（$P = 70\text{B}$，$n_{\text{layers}} = 80$，$d_{\text{model}} = 8192$，$s_{\text{kv}} = 327{,}680\text{ B/tok}$）在 **H100**（有效算力 $F_{\text{gpu}} = 500\text{ TFLOPS}$）上处理 $L_{\text{in}} = 4096$ 的场景：

$$B_{\text{nic}}^* = \frac{3.2768 \times 10^5 \times 5 \times 10^{14}}{1.4 \times 10^{11} + 4 \times 80 \times 8192 \times 4096} \approx \frac{1.6384 \times 10^{20}}{1.5074 \times 10^{11}} \approx 1.09\text{ GB/s}$$

单卡仅需约 $1.09\text{ GB/s}$（$\approx 8.7\text{ Gbps}$）的有效互联带宽即可完全掩盖逐层传输，远低于单口 InfiniBand（$50\text{ GB/s}$）与 NVLink（$450\text{ GB/s}$）。但若部署的是无 GQA 压缩的旧式 MHA 模型（$s_{\text{kv}}$ 扩大 $8\times$），或运行在多卡争抢共享 $10\text{ GbE}$ 以太网的集群中，一旦跌破 $B_{\text{nic}}^*$，传输积压将直接暴露并严重恶化 TTFT。

#### 条件二：严苛 TPOT 下 Chunked Prefill 的坍塌边界

在同置 Chunked Prefill 引擎中，为了严格守住 $S_{\text{TPOT}}$，每步在扣除 $B_d$ 条 Decode 耗时 $t_{\text{decode}}(B_d)$ 后，允许拼入的最大 Prefill 分块尺寸存在硬上限：

$$C_{\max} \approx \left\lfloor \frac{\big(S_{\text{TPOT}} - t_{\text{decode}}(B_d)\big) \cdot T \cdot F_{\text{gpu}}}{2 P} \right\rfloor$$

当线上 $S_{\text{TPOT}}$ 持续收紧致使 $C_{\max} < I_{\text{ridge}}$（约 $300$ Tokens）时，分块数 $K = \lceil L_{\text{in}} / C_{\max} \rceil$ 急剧增大，同置架构同时遭受双重打击：（i）混合批次算术强度跌破 Roofline 拐点，算力欠饱和；（ii）历史 KV 重读耗时 $\Delta T_{\text{reread}} = \frac{K - 1}{2} \cdot \frac{L_{\text{in}} s_{\text{kv}}}{T \cdot B_{\text{HBM}}}$ 线性膨胀。

#### 条件三：综合架构选型交叉不等式

综合传输开销、离散配比搁浅损失与耦合干扰代价，当且仅当满足如下不等式且平均输出长度 $L_{\text{out}}$ 足够长以摊销分离开销时，PD 分离严格胜出：

$$T_{\text{exposed}}\!\left(L_{\text{in}}, B_{\text{nic}}\right) + \Delta T_{\text{strand}}(N_P, N_D) \;<\; \frac{K - 1}{2} \cdot \frac{L_{\text{in}} s_{\text{kv}}}{T \cdot B_{\text{HBM}}} + \Delta T_{\text{couple}}\!\left(S_{\text{TTFT}}, S_{\text{TPOT}}\right)$$

工程部署决策准则如下：
- **优先选择 Colocated + Chunked Prefill**：小规模集群（$1$–$4$ 卡，离散拆分极易产生资源搁浅）、低速以太网互联（$B_{\text{nic}} < B_{\text{nic}}^*$）、极短输出任务（如分类/打分，$L_{\text{out}} \ll L_{\text{in}}$，搬运海量 KV 仅换取极少解码步难以摊薄成本），或 TPOT SLO 宽松的场景。
- **优先选择 PD Disaggregation（DistServe / Splitwise / Dynamo）**：中大规模高速互联集群（NVLink / InfiniBand RDMA）、双 SLO（TTFT 与 TPOT）同时严苛、高并发长思维链（CoT）或长对话场景、需要 P/D 独立并行拓扑（如 DP Attention + EP），或计划通过异构硬件池化压低数据中心 TCO 与功耗的场景。

---

## 7. 课程实战映射：`CS349D-MiniEngine` 源码剖析与里程碑演进

Lecture 06 的理论直接贯穿 `CS349D-MiniEngine` 从基础连续批处理到高阶特性的全链路演化。

### 7.1 源码直击：MiniEngine 中的 Generation Stall 与单次打包 Prefill 瓶颈

检视 `upstream/miniengine/miniengine/scheduler.py` 中 Milestone 2 的 `_step_paged()` 实现，可以清晰看到同置连续批处理发生跨阶段生成停顿的代码现场：

```python
    def _step_paged(self) -> list[Request]:
        finished: list[Request] = []
        pool = self.engine.pool
        assert pool is not None, "scheduler in paged mode but engine has no KV pool"

        # ── Phase 1: admit + batched paged prefill ──────────────────────
        with self._lock:
            to_prefill: list[Request] = []
            while (
                self.waiting
                and len(self.running) + len(to_prefill) < self.max_running
            ):
                req = self.waiting[0]
                if pool.num_free < pool.pages_needed(len(req.input_ids)):
                    break  # can't fit; wait for pages to free
                to_prefill.append(self.waiting.popleft())

        if to_prefill:
            for req in to_prefill:
                req.status = RequestStatus.RUNNING
            for req, token_id in zip(
                to_prefill, self.engine.paged_batched_prefill(to_prefill)
            ):
                req.output_ids.append(token_id)
                self._stream_token(req, token_id)
                if self._check_finished(req, token_id):
                    self._finish_request(req, finished)
                else:
                    self.running.append(req)

        # ── Phase 2: paged batched decode ───────────────────────────────
        if self.running:
            token_ids = self.engine.paged_batched_decode(self.running)
            # ... stream tokens and retire finished requests ...
```

同时检视 `upstream/miniengine/miniengine/engine.py` 中的 `paged_batched_prefill()`：

```python
    @torch.inference_mode()
    def paged_batched_prefill(self, requests: list[Request]) -> list[int]:
        """Pack N prompts into one varlen forward; sample first token each."""
        if not requests:
            return []
        assert self.pool is not None
        states = [self._state(r) for r in requests]
        for r, s in zip(requests, states):
            s.page_table = self.pool.allocate(self.pool.pages_needed(len(r.input_ids)))
            s.cache_seq_len = 0

        seq_lens = [len(r.input_ids) for r in requests]
        cu = _cu_seqlens(seq_lens, self.device)

        flat_ids = [t for r in requests for t in r.input_ids]
        flat_pos = [p for n in seq_lens for p in range(n)]
        input_ids = _to_long(flat_ids, self.device).unsqueeze(0)  # (1, T) packed
        position_ids = _to_long(flat_pos, self.device).unsqueeze(0)
        last_idx = (cu[1:] - 1).long()
        # ... single packed forward pass over all T = sum(seq_lens) tokens ...
```

这段基线代码同时暴露了本讲讨论的两大真实系统问题：
1. **Prefill-Prioritizing 生成停顿**：在 `_step_paged()`（以及 Milestone 1 的 `_step_batched()`）中，Phase 1 必须等待所有新接纳请求的完整 Prefill 全部执行完毕，才会进入 Phase 2 执行在途请求的 `paged_batched_decode`。一旦新到达的请求携带数千 Token 长 Prompt，Phase 2 的在途解码请求立即遭遇显著的 TPOT 延迟跳变——这正是 Sarathi-Serve 定义的 **Generation Stall** 与 DistServe 剖析的 **跨阶段干扰**。
2. **单次打包 Prefill 引发的激活显存 OOM**：`paged_batched_prefill()` 将所有新接纳请求的所有输入 Token 拼接为单个形状 `(1, T)` 的张量（$T = \sum_{i} L_{\text{in}, i}$）一次性执行前向传播。当在仅有 24 GB 显存的 **NVIDIA L4** 上运行 `Qwen/Qwen3-8B`（权重占 ~16 GB，且 `--mem-fraction-static 0.85` 静态分配给 KV 池后，留给前向激活缓冲的剩余空间极为紧张），大 `--input-len` 叠加高 `--concurrencies` 会导致 $T$ 达数万 Token，激活张量瞬间触发 CUDA OOM。

### 7.2 对应课程四大里程碑的工程演进路径

- **[Milestone 1（连续批处理）](../milestone1-batching/)**：通过重写 `Scheduler.step()` 验证 Orca 迭代级连续批处理相对静态批处理的吞吐收益，并在并发压测中首次定量观测到 Phase 1 阻塞 Phase 2 导致的 TPOT 毛刺。
- **[Milestone 3（分块预填充与 Radix 缓存）](../milestone3-chunked-radix/)**：
  - **Part A（Chunked Prefill）**：直接落地 Sarathi-Serve 核心原语，实现 CLI 参数 `--prefill-chunk-size N`（`0` 表示禁用分块，回退至 Milestone 2 单次整段 Prefill）。核心验收目标包含两项：（1）**OOM 规避验证**——在 L4 + `Qwen/Qwen3-8B` 上构造 `--prefill-chunk-size 0` 触发服务端 CUDA OOM / 客户端 HTTP 5xx 错误的高并发长输入配置，证明启用合理分块后成功跑通；（2）**无回退验证与权衡分析**——选择使分块真正生效的配置（如 `--prefill-chunk-size 512` 配合 `--input-len 4096`，单请求约 8 个分块），证明在 `bench_serving`（并发 1 / 4 / 16 的吞吐、TTFT p50/p99、TPOT）与 `bench_accuracy`（MMLU）上无性能与精度回退，并显式阐述分块过小（kernel launch 与 KV 重读税）与过大（丧失 OOM 保护）之间的定量平衡。
  - **Part B（Radix Prefix Cache）与 Bonus（Retraction）**：将 `radix_cache.py` 页对齐前缀树接入分块预填充路径，并在 Decode 阶段不可预测长度增长耗尽全部未锁定 KV 页时，实现 **Retraction** 抢占回退机制（需妥善处理处于分块预填充中途的受害请求及其锁定的共享前缀页）。
- **[Milestone 4（高阶专题 Track 3）](../milestone4-advanced/)**：官方文档明确将 **Prefill/Decode 分离**与 **SLO 感知优先级调度**列为 Track 3 开放赛道的代表性课题，并给出了严格的三项工程交付门槛：（1）给出真实工作负载/轨迹的强定量动因（避免优化假想稻草人）；（2）在目标场景相对 Milestone 3 默认引擎实现 **$\ge 20\%$ 的吞吐或延迟（p50/p99）提升**；（3）在非目标场景与默认 `bench_serving` 负载上完成回归分析，证明副作用轻微且可接受。

### 7.3 向后续 CS349D 核心专题的演进脉络

Lecture 06 建立的分离式架构思想将在后半学期持续向三个纵深维度扩展：
1. **以 KVCache 为中心的分离式长上下文存储**：[Lecture 09：长上下文缓存管理](../lec09-context-management/)（**Mooncake** / **CacheGen** / **Strata**）将 PD 分离进一步演进为以分布式多级 KVCache 池为中心的架构，利用集群闲置 CPU DRAM / SSD 与网络压缩彻底打通超长上下文下的前缀复用与跨池迁移；
2. **模型内部算子级分离**（Attention-FFN Disaggregation）：[Lecture 12：MoE 大规模推理](../lec12-moe-serving/) 中的 **MegaScale-Infer** 将“物理分离”的思想从请求阶段粒度（Prefill vs. Decode）进一步下沉至单层 Transformer 内部，把访存密集型 Attention 与计算/参数密集型 MoE FFN 拆分为独立异构 GPU 池；
3. **全局前缀感知路由理论化**：[Lecture 14：推理路由与负载均衡](../lec14-routing-balancing/) 中的 **Preble** 与 NVIDIA Dynamo 的 KV-Aware Router 一脉相承，从算法层面系统化解决多副本集群中前缀局部性与热点拥塞的联合最优调度问题。

---

## 8. CS349D 研讨班定量推导与批判性思考题

### 思考题 1：Chunked Prefill 的 KV 历史重读开销定量测算（衔接 MiniEngine Milestone 3）

**题目**：在 `CS349D-MiniEngine` Milestone 3 指定的硬件与模型配置——NVIDIA L4 GPU（GDDR6 显存带宽 $B_{\text{GDDR6}} = 300\text{ GB/s}$）运行 BF16 精度的 `Qwen/Qwen3-8B`（$n_{\text{layers}} = 36$，$n_{\text{kv\_heads}} = 8$，$d_{\text{head}} = 128$）——考虑一条长度 $L_{\text{in}} = 8192$ 的长 Prompt：
1. 计算该模型单 Token 的 KV Cache 字节数 $s_{\text{kv}}$ 以及 $L_{\text{in}} = 8192$ 对应的完整 KV Cache 体积；
2. 分别计算设置 `--prefill-chunk-size` 为 $C = 512$（$K = 16$ 块）与 $C = 2048$（$K = 4$ 块）时，Chunked Prefill 相对单次整段预填充（$K = 1$）**额外产生的历史 KV Cache 读取总量**及其在 L4 显存带宽下的纯访存耗时增量；
3. 说明在 Milestone 3 实验报告中为何不能将 `--prefill-chunk-size` 设为极小值（如 `64`）或极大值（如 `8192`）。

**解析与推导**：

1. **单 Token KV 体积与完整 KV 体积**：

$$s_{\text{kv}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{elem}} = 2 \times 36 \times 8 \times 128 \times 2\text{ B} = 147{,}456\text{ B} = 144\text{ KiB/token}$$

   当 $L_{\text{in}} = 8192$ 时，完整 KV Cache 体积为：

$$V_{\text{KV}}(8192) = 8192 \times 144\text{ KiB} = 1{,}179{,}648\text{ KiB} = 1.125\text{ GiB} \approx 1.208\text{ GB}$$

2. **额外历史 KV 重读量与纯访存耗时增量**：
   代入第 5.3 节公式 $V_{\text{KV}}^{\text{extra}} = \frac{K(K - 1)}{2} C \cdot s_{\text{kv}} = \frac{K - 1}{2} V_{\text{KV}}(L_{\text{in}})$：
   - 当 $C = 512$（$K = 16$）时：

$$V_{\text{KV}}^{\text{extra}}(512) = \frac{15}{2} \times 1.208\text{ GB} = \mathbf{9.06\text{ GB}}, \qquad \Delta t_{\text{mem}} = \frac{9.06\text{ GB}}{300\text{ GB/s}} \approx \mathbf{30.2\text{ ms}}$$

   - 当 $C = 2048$（$K = 4$）时：

$$V_{\text{KV}}^{\text{extra}}(2048) = \frac{3}{2} \times 1.208\text{ GB} = \mathbf{1.81\text{ GB}}, \qquad \Delta t_{\text{mem}} = \frac{1.81\text{ GB}}{300\text{ GB/s}} \approx \mathbf{6.0\text{ ms}}$$

3. **工程参数选择边界**：
   - **过小分块**（如 $C = 64$）：分块数暴增至 $K = 128$，历史 KV 额外重读量飙升至 $\frac{127}{2} \times 1.208 \approx \mathbf{76.7\text{ GB}}$（仅纯访存耗时增量即超过 $255\text{ ms}$）；同时每个分块仅含 $64$ 个 Token，算术强度远低于 L4 的屋顶线拐点 $I_{\text{ridge}}^{\text{L4}} \approx 403$，并叠加 $128\times$ 的 Python 调度与 CUDA Kernel Launch 固定税，导致 TTFT 严重恶化。
   - **过大分块**（如 $C = 8192$ 或 `0` 禁用分块）：单步前向的 Q/K/V 激活与 MLP 中间张量随总 Token 数线性膨胀，在 L4 仅 24 GB 显存且静态预留 `--mem-fraction-static 0.85` 给权重与 Paged KV 池的约束下，极易击穿残余激活显存触发 CUDA OOM，并重新引入严重的 Decode 生成停顿。

---

### 思考题 2：DistServe / Splitwise 逐层流水线 KV 传输的带宽阈值与 10 GbE 退化分析

**题目**：部署 BF16 精度的 **Llama-3 70B**（$P = 70\text{B}$，$n_{\text{layers}} = 80$，$n_{\text{kv\_heads}} = 8$，$d_{\text{head}} = 128$，$d_{\text{model}} = 8192$，$s_{\text{kv}} = 327{,}680\text{ B/tok}$）。Prefill 实例采用 $T = 4$ 张 H100 执行张量并行（单卡有效 BF16 算力 $F_{\text{gpu}} = 500\text{ TFLOPS}$），处理一条 $L_{\text{in}} = 16{,}384$ 的长 Prompt 并向独立的 4 卡 Decode 实例迁移 KV Cache：
1. 若采用**非流水线阻塞传输**（80 层全部计算完成后一次性发送），在单卡 $50\text{ GB/s}$ InfiniBand（4 卡聚合 $200\text{ GB/s}$）与单卡 $450\text{ GB/s}$ NVLink 下的额外 TTFT 增量各是多少？
2. 若启用 **Splitwise / NIXL 逐层异步流水线传输**，使前 79 层传输完全隐藏所需的最小单卡有效互联带宽 $B_{\text{nic}}^*$ 是多少？在 $50\text{ GB/s}$ IB 下关键路径仅暴露多少延迟？
3. 若集群互联降级为每节点共享一条 $10\text{ GbE}$ 普通以太网（整机 4 卡共享总有效带宽仅 $1.0\text{ GB/s}$，即单卡 $0.25\text{ GB/s}$），逐层流水线是否仍能掩盖延迟？暴露传输延迟会达到多少？

**解析与推导**：

1. **非流水线阻塞传输耗时**：
   $L_{\text{in}} = 16{,}384$ 的完整 KV Cache 总字节量为：

$$V_{\text{KV}} = 16{,}384 \times 327{,}680\text{ B} = 5.3687 \times 10^9\text{ B} \approx 5.37\text{ GB}\;(5.0\text{ GiB})$$

   经 4 卡张量并行切分后，每张 GPU 需发送的 KV 分片大小为 $5.3687 / 4 \approx 1.342\text{ GB}$：
   - **单卡 $50\text{ GB/s}$ IB**：$T_{\text{xfer}}^{\text{IB}} = \frac{1.342\text{ GB}}{50\text{ GB/s}} \approx \mathbf{26.8\text{ ms}}$；
   - **单卡 $450\text{ GB/s}$ NVLink**：$T_{\text{xfer}}^{\text{NVL}} = \frac{1.342\text{ GB}}{450\text{ GB/s}} \approx \mathbf{3.0\text{ ms}}$。

2. **逐层流水线最小带宽阈值与暴露延迟**：
   代入第 6.2 节精确阈值公式（分母中线性投影项 $2P = 1.4 \times 10^{11}$，注意力二次项 $4 n_{\text{layers}} d_{\text{model}} L_{\text{in}} = 4 \times 80 \times 8192 \times 16384 \approx 4.295 \times 10^{10}$）：

$$B_{\text{nic}}^* = \frac{s_{\text{kv}} \cdot F_{\text{gpu}}}{2 P + 4 n_{\text{layers}} d_{\text{model}} L_{\text{in}}} = \frac{3.2768 \times 10^5 \times 5 \times 10^{14}}{1.4 \times 10^{11} + 4.295 \times 10^{10}} = \frac{1.6384 \times 10^{20}}{1.8295 \times 10^{11}} \approx \mathbf{0.90\text{ GB/s}}$$

   由于单卡 $50\text{ GB/s}$ IB 远高于 $0.90\text{ GB/s}$，前 79 层的传输延迟被计算 **100% 隐藏**，关键路径仅暴露第 80 层的单层传输耗时：

$$T_{\text{exposed}}^{\text{IB}} = t_{\text{layer}}^{\text{xfer}} = \frac{26.8\text{ ms}}{80} \approx \mathbf{0.34\text{ ms}}$$

3. **低速 $10\text{ GbE}$ 退化场景**：
   此时单卡有效带宽仅 $0.25\text{ GB/s} < B_{\text{nic}}^* = 0.90\text{ GB/s}$，通信彻底成为瓶颈。整段 Prefill 总计算时间约：

$$T_{\text{prefill}} \approx \frac{1.8295 \times 10^{11} \times 16384}{4 \times 5 \times 10^{14}} \approx 1.50\text{ s} \implies t_{\text{layer}}^{\text{prefill}} = \frac{1.50\text{ s}}{80} = 18.75\text{ ms}$$

   而单卡总传输耗时高达 $T_{\text{xfer}} = \frac{1.342\text{ GB}}{0.25\text{ GB/s}} \approx 5.37\text{ s}$（单层 $t_{\text{layer}}^{\text{xfer}} = 67.1\text{ ms}$）。代入暴露延迟公式：

$$T_{\text{exposed}}^{\text{10GbE}} = 79 \times (67.1 - 18.75) + 67.1 \approx \mathbf{3.89\text{ s}}$$

   总 TTFT 从 $1.50\text{ s}$ 暴涨至 $5.39\text{ s}$（恶化 **$3.6\times$**），清晰印证了低带宽互联集群必须坚守同置 Chunked Prefill 路线。

---

### 思考题 3：NVIDIA Dynamo 生产级数据面与动态 P:D 重平衡的系统陷阱

**题目**：结合 NVIDIA Dynamo 架构分析以下两项生产级系统决策：
1. 为什么超大规模 PD 分离集群的数据面 KV 迁移需要 **NIXL** 这类单边点对点非阻塞传输库，而不能直接复用训练阶段高度成熟的 **NCCL** 集合通信库？
2. 设一个 32 节点（每节点 8 卡）的 Dynamo 集群白天承接 RAG 负载（平均 $L_{\text{in}} = 8192,\; L_{\text{out}} = 128$），晚间切换为推理模型 CoT 负载（平均 $L_{\text{in}} = 1024,\; L_{\text{out}} = 4096$）。**SLA-Driven Inference Planner** 应如何动态调整 $N_P : N_D$？在线执行节点角色切换（Re-role）时存在哪些必须规避的工程陷阱？

**分析要点**：

1. **NIXL 相对 NCCL 的三重结构性优势**：
   - **故障域隔离与弹性扩缩**：NCCL `Communicator` 要求全体 Rank 同步握手初始化并维护强一致状态机；百节点推理池中任意单卡故障或扩缩容都会迫使全局重建通信域甚至导致集群阻塞。NIXL 采用无状态点对点内存注册与单边 RDMA 读写，节点增删仅影响局部会话句柄；
   - **非阻塞与非对称布局散聚**：P 池与 D 池常采用不同并行切分（如 `TP=2` $\to$ `TP=8`）与分页布局，NIXL 原生支持异构 Scatter-Gather 异步页级传输，且无需占用 GPU SM 算力或触发全局流同步；
   - **跨介质统一抽象**：NCCL 仅支持 GPU 间通信，而 NIXL 统一封装了 NVLink、InfiniBand RDMA、Host DRAM、NVMe-oF 与对象存储，无缝对接分级 KV 缓存体系。
2. **动态 $N_P : N_D$ 调整与 Re-role 三大工程陷阱**：
   - **配比演进方向**：白天 RAG 负载的输入/输出比高达 $64:1$，集群算力高度倾斜于 Prefill，需分配高占比的 P 池（例如接近 $20\text{P}:12\text{D}$）；晚间 CoT 负载输出长度暴涨 $32\times$，解码显存容量与带宽成为决定性瓶颈，Planner 需大幅缩减 P 池并将大量节点重分配至 D 池（例如调整为 $4\text{P}:28\text{D}$）。
   - **三大工程陷阱与对策**：
     1. *权重重切分冷启动窗口*：若 P/D 池并行度不同，角色切换涉及跨卡权重重切分或重载，易引发短暂容量跌落；可通过预热统一分片权重、借助本地高速 NVMe / RDMA 权重拉取或保留轻量混合过渡节点加以平滑；
     2. *在途请求与热前缀雪崩*：待转换的 P 节点必须先进入优雅排空（Drain）态，立即通知 KV-Aware Router 停止派发新请求并失效其全局块哈希索引，待所有在途 Prefill 及 NIXL 传输完毕后再释放资源；若其承载高频热前缀，需提前在其他 P 节点预热副本以防缓存雪崩；
     3. *控制环路震荡（Thrashing）*：由于角色切换存在秒级滞后，Planner 必须引入滞回死区（Hysteresis）与滑动窗口趋势滤波，防止瞬时流量毛刺引发节点角色频繁来回翻转。

---

### 思考题 4：超长上下文叠加多级存储下的“加载 vs. 远端拉取 vs. 重算”决策边界

**题目**：在启用多级 KV 存储（GPU HBM $\to$ Host Pinned DRAM $\to$ NVMe SSD）的 Dynamo / 分离式集群中，一条长度为 $L_{\text{in}} = 128\text{K}$ 的请求命中了长度为 $L_{\text{hit}} = 120\text{K}$ 的缓存前缀。假设该前缀的 KV 状态当前同时存在两种获取途径：（A）经由 PCIe Gen5（有效带宽 $B_{\text{PCIe}} \approx 50\text{ GB/s}$）从本地 Host DRAM 加载；（B）经由跨机 GPUDirect RDMA（有效带宽 $B_{\text{RDMA}}$）从远端 P-Worker 的 HBM 拉取；（C）直接在本地空闲 P-Worker 上重新执行 Prefill 计算。试推导三者的时间代价模型，并说明 KV-Aware Router 应如何将其统一纳入路由决策。

**分析要点**：

设被命中前缀的完整 KV 体积为 $V_{\text{hit}} = L_{\text{hit}} \cdot s_{\text{kv}}$，在 $T$ 卡并行实例上的每卡加载/拉取/重算耗时分别为：
- **本地 Host DRAM 经 PCIe 加载**：$T_{\text{DRAM}} = \frac{V_{\text{hit}}}{T \cdot B_{\text{PCIe}}} + t_{\text{sched}}^{\text{H2D}}$；
- **远端 HBM 经 RDMA 拉取**：$T_{\text{RDMA}} = \frac{V_{\text{hit}}}{T \cdot B_{\text{RDMA}}} + T_{\text{net\_queue}}$（含跨机网络排队与拥塞抖动）；
- **本地 P-Worker 直接重算**：$T_{\text{recomp}} \approx \frac{2 P L_{\text{hit}} + 2 n_{\text{layers}} d_{\text{model}} L_{\text{hit}}^2}{T \cdot F_{\text{gpu}}}$。

由于重算耗时包含随 $L_{\text{hit}}^2$ 增长的注意力二次项，在 $L_{\text{hit}} = 120\text{K}$ 的超长上下文下，$T_{\text{recomp}}$ 往往高达数秒至十余秒，远大于 PCIe 或 RDMA 的百毫秒级加载耗时，因此**优先避免重算**；而在本地 PCIe 与远端 RDMA 之间，KV-Aware Router 只需将目标函数中的计算项推广为“最优获取前置耗时 + 未命中后缀计算耗时 + 节点队列等待耗时”：

$$w^* = \arg\min_{w} \Big[ \alpha \Big( \min\!\big(T_{\text{HBM}}(w),\; T_{\text{DRAM}}(w),\; T_{\text{RDMA}}(w),\; T_{\text{recomp}}(w)\big) + T_{\text{prefill}}\!\big(L_{\text{in}} - L_{\text{hit}}(w)\big) \Big) + (1 - \alpha) T_{\text{queue}}(w) \Big]$$

当 $B_{\text{PCIe}} \approx B_{\text{RDMA}}$ 时，优先选择本地 Host DRAM 加载不仅可规避跨机网络拥塞与 RDMA QoS 干扰，还能将昂贵的跨机网卡带宽留给真正需要跨池迁移的实时 P $\to$ D 数据流（关于分层存储下的离散页 I/O 碎片优化，详见 [Lecture 09：Mooncake 与 Strata](../lec09-context-management/)）。
