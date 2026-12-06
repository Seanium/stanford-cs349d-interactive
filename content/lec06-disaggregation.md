本讲聚焦大语言模型（LLM）在线服务系统中最核心的架构分水岭——**Prefill-Decode（预填充-解码）分离架构（PD Disaggregation）**与**同置分块混合批处理（Colocated Chunked Prefill）**。在 Lecture 5 引入 Orca 迭代级连续批处理（Iteration-Level Continuous Batching）后，虽然消除了静态批处理的尾部填充空洞，但将计算密集型（Compute-Bound）的 Prefill 与访存带宽密集型（Memory-Bandwidth-Bound）的 Decode 强行混跑在同一组 GPU 上，引发了严重的跨阶段干扰与并行策略耦合。本讲系统精解两篇必读核心文献（**DistServe**、**NVIDIA Dynamo & NIXL**）与两篇选读基石论文（**Splitwise**、**Sarathi-Serve**），完整覆盖问题建模、调度与放置算法、非阻塞显存直传通信原语及生产级闭环控制。

---

## 1. 背景与动因：为什么连续批处理仍无法同时守住 TTFT 与 TPOT

在自回归 Transformer 推理中，单条请求天然分裂为两个硬件行为截然相反的阶段。以 NVIDIA H100 SXM（BF16 峰值算力 $F_{\text{peak}} = 989\text{ TFLOPS}$，HBM3 带宽 $B_{\text{HBM}} = 3.35\text{ TB/s}$）为例，其硬件算术强度拐点（Roofline Ridge Point）为：

$$I_{\text{ridge}} = \frac{F_{\text{peak}}}{B_{\text{HBM}}} \approx \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295\text{ FLOPs/Byte}$$

对于参数量为 $P$、采用 BF16（每参数 $2\text{ Bytes}$）存储权重的稠密模型，忽略 KV Cache 访存时，线性层前向传播处理 $N_{\text{tok}}$ 个活跃 token 的计算量约 $2 P N_{\text{tok}}$ FLOPs、权重读取量约 $2 P$ Bytes，算术强度为：

$$I_{\text{linear}} \approx \frac{2 P N_{\text{tok}}}{2 P} = N_{\text{tok}}\text{ FLOPs/Byte}$$

- **Prefill（预填充）阶段**一次性并行处理长为 $L_{\text{in}}$ 的完整 Prompt（如 $L_{\text{in}} \ge 512$），$I_{\text{linear}} \ge 512 > I_{\text{ridge}}$，算子直接进入 **Compute-Bound（计算受限）** 区间，单条请求即可打满 Tensor Core，用户感知指标为 **TTFT（Time To First Token，首字延迟）**。
- **Decode（解码）阶段**每步仅自回归生成 $1$ 个新 token，单请求退化为矩阵-向量乘（GEMV，$I_{\text{linear}} \approx 1 \ll 295$），受限于 HBM 权重与历史 KV 读取带宽，属于极端的 **Memory-Bandwidth-Bound（访存受限）** 区间，必须靠扩大并发批大小 $B_d$ 才能提升吞吐，用户感知指标为 **TPOT（Time Per Output Token）** 或 **TBT / ITL（Time Between Tokens / Inter-Token Latency）**。

在 Orca 与早期 vLLM 采用的**同置连续批处理（Colocated Continuous Batching）**中，只要一条长 Prompt 的 Prefill 进入当前迭代，单步耗时就会从数十毫秒骤增至数百毫秒，冻结同批所有正在解码的请求，导致 **TPOT 尾延迟抖动**与 **TTFT 排队阻塞**之间的零和博弈。针对这一矛盾，学术界与工业界演化出两条代表性技术路线：

1. **物理分离路线（Disaggregated Serving）**：以 **DistServe**（OSDI '24）、**Splitwise**（ISCA '24）与 **NVIDIA Dynamo**（2025）为代表，将 Prefill 与 Decode 物理拆分为独立资源池，独立配置并行策略与异构硬件，并通过高速互联异步迁移 KV Cache；
2. **同置重构路线（Colocated Stall-Free Scheduling）**：以 **Sarathi-Serve**（OSDI '24）为代表，在单引擎内部通过分块预填充（Chunked Prefills）与 Token 预算控制，压平迭代计算波动。

---

## 2. 必读论文一：DistServe（OSDI 2024，`arXiv:2401.09670`）

**文献信息**：Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu 等（北京大学 / UC San Diego），*DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*，USENIX OSDI 2024。

### 2.1 同置部署的双重结构性病灶

DistServe 首先剖析了现有同置批处理系统（包括启用了 Chunked Prefill 的系统）在同时满足严格 TTFT 与 TPOT 服务等级目标（SLO）时面临的两大不可调和矛盾：

1. **无法根除的跨阶段干扰（Prefill-Decode Interference）**：
   - 若将 Prefill 与 Decode 混批执行，Decode 迭代被迫等待 Prefill 计算完成，导致 TPOT 剧烈膨胀；
   - 即使采用 Chunked Prefill 把 Prefill 切碎，只要存在 Prefill 分块，单步执行延迟依然被分块算力耗时抬高，迫使系统在“缩小分块保 TPOT（导致算子跌出 Compute-Bound 且增加 KV 历史重读）”与“放大分块保吞吐（劣化 TPOT）”之间妥协；同时 Prefill 与 Decode 共享同一 GPU HBM 带宽与缓存空间，彼此争抢访存资源。
2. **资源分配与并行策略的强制耦合（Coupled Parallelism & Resource Allocation）**：
   - **Prefill 阶段的最优并行度**：单条长 Prompt 已具备充足并行度，核心目标是压低 TTFT 并最大化单位 GPU 吞吐。提升**张量并行度（TP）**可线性缩短单请求预填充耗时，但超过刚好满足 TTFT SLO 的最小 TP 后，继续增大 TP 会引入频繁的 AllReduce 同步通信开销，反而降低单卡有效吞吐；因此 Prefill 实例偏好**适度 TP + 数据并行（DP）/ 流水线并行（PP）**。
   - **Decode 阶段的最优并行度**：Decode 单步极度访存受限，必须扩大批大小 $B_d$ 摊薄权重读取。若在同置下为了迎合 Prefill 而受限于显存容量或采用不匹配的 TP/PP，Decode 无法达到最大并发；另一方面，当 TPOT 极其严苛时，Decode 需要较高 TP 聚合多卡 HBM 带宽，而高吞吐宽松 TPOT 场景则偏好高 PP/DP 以减少 AllReduce 同步。
   - 同置系统强制 Prefill 与 Decode 共享完全相同的 GPU 副本数、显存切分与 `(TP, PP)` 拓扑，导致至少一方严重偏离帕累托最优。

### 2.2 系统架构与双 SLO Goodput 形式化定义

DistServe 将整个推理集群物理拆分为两个独立管理池：**Prefill 实例池（P-Instances）**与 **Decode 实例池（D-Instances）**。一条推理请求的完整生命周期如下：

1. 请求到达全局调度器后被路由至空闲或队列最短的 P 实例；
2. P 实例使用专属的并行配置 $\pi_P = (\text{TP}_P, \text{PP}_P)$ 执行 Prompt 预填充，同时生成第 $1$ 个输出 token；
3. P 实例将计算产生的整套 **KV Cache** 与首 token 状态通过高速互联（机内 NVLink 或跨机 InfiniBand RDMA）传输到选定的 D 实例；
4. D 实例利用专属并行配置 $\pi_D = (\text{TP}_D, \text{PP}_D)$ 将该请求合并入大批量自回归解码循环，直至生成 `<EOS>` 结束。

为了客观评估线上有效服务能力，DistServe 摒弃了无约束的裸吞吐指标，提出**每卡有效吞吐（Per-GPU Goodput）**作为一等优化目标——在保证集群中至少 $90\%$（可配置阈值，如 $p = 0.9$）的请求同时满足 TTFT 与 TPOT 双重 SLO 的前提下，单张 GPU 平均所能承受的最大请求到达率 $\lambda$：

$$\text{Goodput} = \max_{(N_P, N_D, \pi_P, \pi_D)} \left\{ \frac{\lambda}{N_P \cdot g_P(\pi_P) + N_D \cdot g_D(\pi_D)} \;\middle|\; \mathbb{P}(\text{TTFT} \le S_{\text{TTFT}}) \ge 0.9,\; \mathbb{P}(\text{TPOT} \le S_{\text{TPOT}}) \ge 0.9 \right\}$$

其中 $g_P(\pi_P) = \text{TP}_P \cdot \text{PP}_P$ 与 $g_D(\pi_D) = \text{TP}_D \cdot \text{PP}_D$ 分别为单个 P 实例与 D 实例占用的 GPU 数量，$N_P, N_D$ 为实例副本数，且系统满足稳态流量守恒约束：

$$N_P \cdot \mu_P(\pi_P) \ge \lambda, \qquad N_D \cdot \mu_D(\pi_D) \ge \lambda$$

这里 $\mu_P(\pi_P)$ 与 $\mu_D(\pi_D)$ 分别表示单个 P 实例在满足 $S_{\text{TTFT}}$ 下的最大稳态请求处理速率，以及单个 D 实例在满足 $S_{\text{TPOT}}$ 下的最大稳态请求处理速率。

### 2.3 分析型性能仿真器与带宽感知放置算法

在拥有数十乃至数百张 GPU 的集群上，若对 $(N_P, N_D, \text{TP}_P, \text{PP}_P, \text{TP}_D, \text{PP}_D)$ 与物理放置位置进行实机穷举测试，搜索代价完全不可接受。DistServe 为此构建了**分析型性能仿真器（Analytical Simulator）**与**分层带宽感知放置（Bandwidth-Aware Placement）算法**：

1. **高性能离线/准在线仿真器**：
   - 将 Transformer 前向传播分解为线性计算（FLOPs）、注意力计算与权重/KV Cache 访存量（Bytes）及集合通信（AllReduce / P2P Send-Recv）开销；
   - 结合目标应用工作负载的输入/输出长度经验分布 $(L_{\text{in}}, L_{\text{out}})$ 与目标双约束 $(S_{\text{TTFT}}, S_{\text{TPOT}})$，在毫秒级内精确预测给定并行配置下的队列等待延迟与单步执行延迟，从而快速标定每个候选配置的最大 SLO 达标速率 $\mu_P(\pi_P)$ 与 $\mu_D(\pi_D)$。
2. **两类集群带宽环境下的放置策略**：
   - **高互联带宽集群（单实例不跨节点，或集群具备全双工高速互联）**：利用节点内 NVLink（如 H100 节点内 $900\text{ GB/s}$ 双向带宽）或高速 RDMA，将 P 实例与 D 实例的并行搜索空间**完全解耦**。算法分别选出帕累托最优的 $\pi_P^*$ 与 $\pi_D^*$，按 $N_P \mu_P(\pi_P^*) \approx N_D \mu_D(\pi_D^*)$ 配平节点比例，并将相互传输 KV 的 P/D 实例优先共置于同一物理节点（享受零跨机网卡开销的 NVLink 传输）或同一交换机域内。
   - **低跨节点带宽集群（大模型如 175B 必须跨多机部署）**：当单个 P 或 D 实例已超出单节点容量（例如跨 2 个 8 卡节点）时，若随意放置会导致大量 KV Cache 跨越瓶颈跨机网卡。DistServe 采用**阶段对齐共置（Stage-Aligned Placement）**：将 P 实例的第 $i$ 个流水线阶段（Pipeline Stage $i$）与 D 实例对应的第 $i$ 个流水线阶段放置在**同一物理节点内**。如此一来，P 实例产生的第 $i$ 阶段层间 KV Cache 仅通过**机内高速 NVLink** 即可直达 D 实例的对应阶段，彻底避开低速跨机通信瓶颈。

### 2.4 KV Cache 跨池迁移体积量化

在物理分离架构中，当一条长度为 $L_{\text{in}}$ 的 Prompt 在 P 实例完成计算后，需要向 D 实例迁移的 KV Cache 总字节数为（考虑现代 Grouped-Query Attention, GQA）：

$$V_{\text{KV}}(L_{\text{in}}) = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{elem}} \cdot L_{\text{in}}$$

以 **Llama-3 70B**（$n_{\text{layers}} = 80,\; n_{\text{kv\_heads}} = 8,\; d_{\text{head}} = 128$，BF16 下 $b_{\text{elem}} = 2\text{ Bytes}$）为例：

$$s_{\text{kv}} = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\text{ Bytes} = 320\text{ KiB/token}$$

当 $L_{\text{in}} = 4096$ 时，单请求需迁移的 KV Cache 体积为 $4096 \times 320\text{ KiB} = 1.25\text{ GiB}$。在 $450\text{ GB/s}$ 单向有效 NVLink 带宽下，传输耗时仅约 $2.9\text{ ms}$；在 $50\text{ GB/s}$ 单口 InfiniBand RDMA 下约为 $25.6\text{ ms}$（若采用 4 卡并行独立网卡聚合 $200\text{ GB/s}$ 则降至 $6.4\text{ ms}$）。

### 2.5 OSDI '24 实测收益与架构局限

- **实测性能提升**：在涵盖聊天对话（ShareGPT）、代码补全（HumanEval）与长文摘要等真实负载、跨多款主流 LLM 的评估中，DistServe 在保证 $>90\%$ 请求同时满足 TTFT 与 TPOT SLO 的条件下，相比 SOTA 同置系统（含 vLLM 与启用 Chunked Prefill 的系统）实现了高达 **7.4× 的请求到达率提升**，或在同等到达率下支持 **12.6× 更严苛的延迟 SLO**。
- **核心局限**：DistServe 的最优实例配比 $(N_P, N_D)$ 依赖静态离线仿真与稳态分布假设。在实际生产环境中，当流量在“重 Prefill（如长文档 RAG）”与“重 Decode（如长思维链推理）”之间快速波动时，固定的 P:D 划分会导致一侧池子排队违约、另一侧池子算力闲置的**资源搁浅（Resource Stranding）**问题。

---

## 3. 必读材料二：NVIDIA Dynamo 与 NIXL（NVIDIA, 2025）

**文献与架构定位**：NVIDIA Developer Blog, *Introducing NVIDIA Dynamo: A Low-Latency Distributed Inference Framework for Scaling Reasoning AI Models*（2025），面向超大规模多节点 GPU 集群（如 H100 集群与 GB200 NVL72 机柜级系统）的开源分布式推理框架，原生兼容 **TensorRT-LLM**、**vLLM** 与 **SGLang** 引擎后端。

### 3.1 从研究原型到推理模型生产集群的三大鸿沟

随着 DeepSeek-R1、o1/o3 等**推理大模型（Reasoning AI Models）**与多步 Agentic 工作流的普及，单请求的生成长度从数百 token 跃升至数万 token（长思维链 CoT），且多轮工具调用会产生大量跨请求重叠的前缀（Prefix）。将早期学术原型（如静态 DistServe）推向千卡生产集群时，暴露出三大刚性障碍：

1. **动态负载剧烈漂移**：线上流量可能在白天（短输出、长检索上下文）与夜间（短输入、超长思维链生成）之间剧烈摆动，静态 $N_P:N_D$ 配比必然失效；
2. **前缀缓存局部性被破坏**：传统无状态轮询（Round-Robin）或最短队列负载均衡会把共享同一系统提示词或文档前缀的请求分散到不同 P-Worker，摧毁 Radix / Prefix KV Cache 命中率；
3. **集合通信原语（NCCL）与推理弹性天然冲突**：NCCL 的 `Communicator` 要求所有 Rank 同步初始化并维持强一致通信状态机。在百卡级分离式推理集群中，任意单节点崩溃或弹性扩缩容都会阻塞整个通信域；此外 NCCL 仅面向 GPU 间通信，无法原生接管 CPU DRAM 与 NVMe SSD 分层 KV 存储。

### 3.2 NVIDIA Dynamo 四大核心支柱与 Worker 生命周期

Dynamo 通过四个解耦的系统组件构建了面向推理模型的高弹性运行时：

#### 支柱一：Disaggregated P/D Serving 与跨架构 Worker 生命周期
- **独立并行与硬件编排**：将 Prefill 与 Decode 拆分为独立扩缩容的 Worker 池，各自选用最适配的模型并行拓扑（如在 GB200 NVL72 大 NVLink 域内为 Decode 配置超高带宽 EP/TP 并行，或多节点 H100 上为 Prefill 配置低 TP + 高 DP），并支持动态路由阈值——极短 Prompt 可在本地直跑以省去迁移延迟，长 Prompt 则卸载至专用 P-Worker。
- **Kubernetes 原生与生命周期管理**：结合 Kubernetes 拓扑感知调度器（如 **Grove Operator** 实现跨机架/NVLink 域的 Gang Scheduling），完整管控 GPU Worker 从冷启动拉取权重、向全局 KV Block Manager（KVBM）注册显存池，到流量降级时进入优雅排空（Drain）与重配（Re-role）的全生命周期。

#### 支柱二：SLA-Driven Inference Planner（SLA 驱动推理规划器）
- 作为集群级**闭环控制平面**，Planner 持续采集全集群的实时遥测指标：实际 TTFT、ITL/TPOT 分位数、P/D 队列等待深度、KV 显存水位以及实时输入/输出长度分布 $(L_{\text{in}}, L_{\text{out}})$。
- 借助内置的在线性能与排队模型，Planner 动态决策何时扩缩 P-Pool 与 D-Pool 的 GPU 实例数，或将空闲的 P 节点在线重分配（Re-role）为 D 节点（反之亦然），在动态流量漂移下持续压低 TCO 并守住 SLA 边界。

#### 支柱三：KV-Aware Smart Router（KV 感知智能路由器）
- Smart Router 并非传统四层/七层负载均衡器，而是通过 **KV Block Manager（KVBM）** 持续追踪所有 Worker 上活跃及已缓存 KV 块的哈希索引（Block-Hash / Radix Tree 重叠映射）。
- 新请求到达时，路由器联合权衡**前缀命中节省的计算量**与**目标节点的当前队列拥塞度**。设候选 Prefill 节点集合为 $\mathcal{W}_P$，请求 $r$ 的总输入长度为 $L_{\text{in}}(r)$，在节点 $w$ 上命中的前缀长度为 $L_{\text{hit}}(r, w)$，路由器求解如下加权路由目标：

$$w^* = \arg\min_{w \in \mathcal{W}_P} \Big[ \alpha \cdot T_{\text{prefill}}\!\big(L_{\text{in}}(r) - L_{\text{hit}}(r, w)\big) + (1 - \alpha) \cdot T_{\text{queue}}(w) \Big]$$

- 当命中全量前缀时可直接跳过 Prefill 计算；而当极热门的系统提示词集中在单一 Worker 导致 $T_{\text{queue}}(w)$ 飙升时，权重 $\alpha$ 会自动促使后续请求溢出至次优空闲节点，自然形成热前缀的多副本扩散。

#### 支柱四：NIXL（NVIDIA Inference Transfer Library）
**NIXL** 是 Dynamo 专为推理数据面打造的**非阻塞、异步、零拷贝（Zero-Copy）点对点显存与存储传输库**：

1. **多介质与多传输后端统一抽象**：自动探测硬件拓扑并选择线速最高路径——节点内/NVL72 机柜内直接走 **CUDA IPC / NVLink / NVSwitch**；跨节点走 **GPUDirect RDMA over InfiniBand / RoCE / UCX**；分级缓存与冷数据卸存走 **PCIe（GPU HBM $\leftrightarrow$ Host DRAM）**、**NVMe-oF** 及分布式对象存储。
2. **彻底解耦 GPU 计算与通信**：完全绕开 CPU 中转拷贝与 NCCL 全局集合同步栅栏，支持非对称并行布局（例如从 `TP=2` 的 P-Worker 向 `TP=8` 的 D-Worker 传输）下的细粒度 **Scatter-Gather（散聚）** 异步页级读写。
3. **非阻塞流水掩盖**：Worker 无需暂停前向计算即可在后台推进 KV 传输，单节点故障或缩容仅影响点对点句柄，不影响集群其余节点的在线服务。

若启用逐层异步传输（共 $n_{\text{layers}}$ 层，单层预填充计算耗时 $t_{\text{layer}}^{\text{prefill}}$，NIXL 单层传输耗时 $t_{\text{layer}}^{\text{xfer}}$），关键路径上暴露的纯通信延迟为：

$$T_{\text{exposed}} = \max\!\left(0,\; (n_{\text{layers}} - 1)\!\left(t_{\text{layer}}^{\text{xfer}} - t_{\text{layer}}^{\text{prefill}}\right)\right) + t_{\text{layer}}^{\text{xfer}}$$

只要 $t_{\text{layer}}^{\text{xfer}} \le t_{\text{layer}}^{\text{prefill}}$，前 $n_{\text{layers}} - 1$ 层的传输延迟即被计算完全掩盖，仅最后一层传输耗时暴露于 TTFT 路径中。

---

## 4. 选读论文一：Splitwise（ISCA 2024，`arXiv:2311.18677`）

**文献信息**：Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri 等（Microsoft & University of Washington），*Splitwise: Efficient generative LLM inference using phase splitting*，ISCA 2024。

与 DistServe 重点关注同构 GPU 集群上的双 SLO Goodput 不同，微软提出的 **Splitwise** 从数据中心基础设施的**总拥有成本（TCO）与机柜功耗预算（Power Budget）**出发，将“阶段拆分（Phase Splitting）”延伸到了**异构硬件池化**领域：

1. **硬件画像与异构池化（Heterogeneous Hardware Pooling）**：
   - Splitwise 对生产级 LLM 推理进行了细粒度功耗与算力利用率剖析，发现即便结合最先进的连续批处理，Token 生成（Decode）阶段对 H100 等旗舰加速卡的峰值 Tensor Core 算力与高热设计功耗（TDP）仍处于严重欠利用状态，真正的瓶颈是 HBM 显存带宽与容量。
   - 因此 Splitwise 提出将集群划分为三个角色池：**Prompt Pool（H100 等高算力卡）**专攻计算密集型 Prefill 以压低 TTFT；**Token Pool（A100 或带宽/能效比更高的低成本卡）**专攻访存密集型 Decode；再辅以少量弹性 **Mixed Pool（混合池）** 同时承担两类任务，用于吸收突发流量峰谷并防止局部池过载或资源闲置。
2. **逐层流水线 KV 传输（Layer-Wise Pipelined KV Transfer）**：
   - 为避免将整个模型的 KV Cache 积压到所有层算完才开始跨机传输，Splitwise 设计了逐层异步流水线协议：当 Prompt 机器刚完成第 $l$ 层的 K/V 投影计算时，后台立即通过 InfiniBand / RoCE / NVLink 将第 $l$ 层的 KV 张量发送至目标 Token 机器，与第 $l+1$ 层的 Prompt 计算完全并行重叠。
3. **ISCA '24 实测收益**：
   - 在吞吐、TCO 成本与数据中心功耗的三维约束评估中，Splitwise 相比传统同置部署方案实现了**在降低 20% 硬件成本的同时提升 1.4× 吞吐**；或者在**相同成本与功耗预算下实现高达 2.35× 的吞吐提升**。

---

## 5. 选读论文二：Sarathi-Serve（OSDI 2024）

**文献信息**：Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey Tumanov, Ramachandran Ramjee（Georgia Tech & Microsoft Research India），*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*，USENIX OSDI 2024。

在将系统拆分到多台机器之前，**Sarathi-Serve** 回答了一个极其重要的问题：**在同置（Colocated）单引擎架构内，究竟能通过调度算法把吞吐-延迟权衡推到多极限？**

### 5.1 问题定量：生成停顿（Generation Stalls）的根源

Sarathi-Serve 指出传统连续批处理（Orca、早期 vLLM）在面对并发流时陷入了两难：
- **Prefill-Prioritizing（预填充优先）**：一旦新请求到来就完整执行其 Prefill，虽然压低了排队 TTFT，但长 Prompt 的单次迭代会把在途所有 Decode 请求冻结数百毫秒，造成严重且不可预测的 **生成停顿（Generation Stalls）**，直接击穿 TBT/TPOT P99 SLO；
- **Decode-Prioritizing（解码优先）**：为了保护在线解码的 TBT 延迟，推迟新请求直至现有 Decode 批次缩水，这不仅打爆新请求的 TTFT，还让 Decode 批次长期停留在低算力利用率的 Memory-Bound 区间。

### 5.2 核心机制：Chunked Prefills 与 Stall-Free Batching

Sarathi-Serve 通过两项紧密协同的机制消除生成停顿：

1. **分块预填充（Chunked Prefills）**：将一条长度为 $L_{\text{in}}$ 的长 Prompt 切分为若干个大小不超过上限的子块（Chunks），分散到多个连续迭代步中逐步完成预填充，从而把单次巨大的计算尖峰平滑成均匀的迭代计算量；在多机流水线并行（PP）下，这种均匀批次（Uniform Batches）还能大幅消除阶段间等待气泡（Pipeline Bubbles）。
2. **基于 Token 预算的无停顿批处理（Stall-Free Batching with Token Budget $\tau$）**：
   - 调度器为每次前向迭代设定一个严格的**总 Token 预算 $\tau$（或记作 $B_{\text{tok}}$）**；
   - 每步调度遵循固定优先级：**第一步**先装入全部 $B_d$ 个活跃 Decode 请求（共消耗 $B_d$ 个 token 预算）；**第二步**若 $\tau - B_d > 0$，则从等待或正在预填充的 Prompt 中截取一个长度为 $C = \min(L_{\text{rem}}, \tau - B_d)$ 的 Prefill Chunk 拼入同一混合批次（Hybrid Batch）。
   - **“搭便车（Piggybacking）”原理**：Decode 阶段本身因算术强度远低于 $I_{\text{ridge}}$ 而存在大量闲置的 Tensor Core 算力裕度；将 Prefill Chunk 混入后，总 token 数接近或跨过 $I_{\text{ridge}}$，模型线性层权重只需从 HBM 读取**一次**即可同时完成 Decode 与 Prefill Chunk 计算，使 Decode 几乎“免费”获得了计算加速，而单步总耗时被严格封顶在 $T_{\text{iter}}(\tau)$ 以内，从根本上消除了长尾停顿。

### 5.3 代价模型与 OSDI '24 实测收益

Chunked Prefill 虽然把单步激活显存上界从 $O(L_{\text{in}})$ 压低到 $O(C)$（有效规避高并发长上下文下的 CUDA OOM），但也带来了 **KV Cache 历史重读代价**：

若长度为 $L_{\text{in}}$ 的 Prompt 被切分为 $K = \lceil L_{\text{in}} / C \rceil$ 个分块，处理第 $k$ 个分块（$k = 1, \dots, K$）时，注意力算子除了计算当前块内自注意力外，还必须从 HBM 重新读取前 $k - 1$ 块已写入的 KV Cache（共 $(k-1)C$ 个 token）。因此，整个 Prefill 过程额外产生的 KV Cache 历史读取总量为：

$$V_{\text{KV}}^{\text{extra}} = \sum_{k=1}^{K} (k - 1) C \cdot s_{\text{kv}} = \frac{K(K - 1)}{2} C \cdot s_{\text{kv}} \approx \frac{K - 1}{2} \cdot L_{\text{in}} \cdot s_{\text{kv}}$$

当为了迎合极严苛的 TBT SLO 而将 $C$ 压得过小时，分块数 $K$ 暴增，历史 KV 重读量会膨胀 $\approx K/2$ 倍并拖慢 TTFT。

- **OSDI '24 实测收益**：在严格 TBT 延迟 SLO 约束下，Sarathi-Serve 在单卡 A100 上为 Mistral-7B 带来了最高 **2.6× 的有效服务容量（Serving Capacity）**提升；在双卡 A100 上为 Yi-34B 带来 **3.7×** 提升；在多卡流水线并行的 Falcon-180B 上带来 **5.6×** 提升。其 **Chunked Prefill + Token Budget** 思想已被 vLLM V1、SGLang 与 TensorRT-LLM 全面采纳为默认同置调度底座。

---

## 6. 四篇系统论文全景对照与实验衔接

下表从部署形态、优化目标、并行与硬件策略、KV 数据面机制及核心边界五个维度，横向总结 Lecture 6 的全部四篇核心文献：

| 系统 / 论文 | 架构路线 | 核心优化目标 | 并行与硬件策略 | KV 传输 / 缓存机制 | 核心权衡与适用边界 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DistServe** (OSDI '24) | 物理 PD 分离 | 给定 $(S_{\text{TTFT}}, S_{\text{TPOT}})$ 下最大化**每卡 Goodput** | P/D 独立 `(TP, PP)` 协同搜索与分析仿真器；Stage 对齐共置 | 整段或异步 P2P 跨池传输 KV（机内 NVLink / 跨机 IB） | 静态稳态配比面临昼夜负载漂移易产生资源搁浅 |
| **NVIDIA Dynamo** (2025) | 物理 PD 分离（生产级） | 长推理链（CoT）与多轮 Agent 的**低延迟 + 弹性 SLA** | 独立 P/D 池 + **SLA-Driven Planner** 动态重平衡/Re-role | **NIXL** 非阻塞零拷贝传输 + **KV-Aware Router**（KVBM 前缀哈希） | 需解决元数据一致、Re-role 权重冷启动与 RDMA QoS 隔离 |
| **Splitwise** (ISCA '24) | 物理 PD 分离（异构池） | **吞吐 / TCO 成本 / 功耗**三维联合优化 | Prompt 池（H100）+ Token 池（A100/低功耗卡）+ **Mixed Pool** | **逐层流水线异步传输**（Layer $l$ 传输与 Layer $l+1$ 计算重叠） | 需跨机高速背板（IB/RoCE）支撑，适合大规模异构数据中心 |
| **Sarathi-Serve** (OSDI '24) | 同置混批（Colocated） | 消除同置 **Generation Stalls**，守住 TBT/TPOT | 统一 `(TP, PP)`，均匀批次消除流水线气泡 | 零跨机 KV 传输，但存在 $\approx \frac{K-1}{2}\times$ 历史 KV HBM 重读 | 小集群/低速网卡首选；极严苛 TPOT 下因 $C$ 过小而效率坍塌 |

### 与课程实验 `CS349D-MiniEngine` 的联系
- **Milestone 1（连续批处理）**：在实现迭代级 `step()` 后，可以直观观测到每当新请求进入 Phase 1 执行完整 Prefill 时，Phase 2 的在途 Decode 请求会出现明显延迟跳变——这正是 Sarathi-Serve 所定义的 **Generation Stall** 与 DistServe 所批判的 **Prefill-Decode 跨阶段干扰**。
- **Milestone 3（Chunked Prefill & Radix Cache）**：通过实现 `--prefill-chunk-size N` 参数，学生直接复现 Sarathi-Serve 的核心调度原语——在受限显存（如 L4 24GB）下，将超长 Prompt 拆块把单步激活显存从 $O(L_{\text{in}})$ 压至 $O(C)$ 以防止 OOM，并结合 `radix_cache.py` 体会前缀复用与分块预填充之间的协同与权衡。
