随着大语言模型（LLM）从单轮短问答演进至百万级上下文文档理解、多轮 Agent 轨迹推演与大规模检索增强生成（RAG），输入序列长度普遍跨越 $32\text{K}\text{–}1\text{M}$ tokens。在此工作负载下，**KV Cache 取代模型权重成为集群中体积最大、生命周期最复杂的一等状态资产**。仅依赖单机 GPU HBM 的前缀缓存（如单机版 PagedAttention 与 RadixAttention）一旦遭遇工作集溢出，便会触发缓存淘汰雪崩并退化为昂贵的 $O(L^2)$ 重复 Prefill。**Lecture 9（Context Management）** 围绕三篇核心系统论文——**Mooncake**（FAST '25 最佳论文）、**CacheGen**（SIGCOMM '24）与 **Strata**（2025），系统剖析如何构建跨集群/跨存储层级的 KV Cache 存储、压缩、I/O 与调度基础设施，并直接衔接到 **CS349D-MiniEngine Milestone 4 Track 1（HiCache）** 编程实践。

---

## 1. 核心问题与系统全景：为什么上下文管理成为一等难题？

在单卡显存容量有限（如 NVIDIA L4 为 $24\text{ GiB}$、H100 为 $80\text{ GiB}$、H200 为 $141\text{ GiB}$）的物理约束下，长上下文推理面临三项相互交织的系统矛盾：

1. **容量墙（Capacity Wall）**：以主流 GQA 架构为例，Llama-3-8B 单 token 的 KV Cache 占用为 $128\text{ KiB}$（`Qwen3-8B` 为 $144\text{ KiB}$，Llama-3-70B 为 $320\text{ KiB}$）。单条 $128\text{K}$ tokens 的上下文即消耗 $16\text{–}40\text{ GiB}$ 显存，极易挤爆单卡 HBM；在多轮并发会话中，历史 KV 很快被 LRU 驱逐，造成跨轮次命中率断崖式下跌。
2. **传输带宽墙（Bandwidth Wall）**：一旦将 KV Cache 卸载（Offload）至主机 DRAM、NVMe SSD 或远端节点，复用缓存便不再免费。系统必须在“拉取远端/低层级已计算好的 KV Cache（耗时呈 $O(L)$）”与“直接发送原始文本并在 GPU 上重新执行 Prefill（耗时包含 $O(L^2)$ 注意力项）”之间权衡。若互联链路带宽过低或存在 I/O 碎片，拉取 KV 反而比现场重算更慢。
3. **调度与过载雪崩（Scheduling & Overload Collapse）**：传统学术研究常假定所有到达请求最终都会被服务，但在生产级长上下文集群中，前缀热度高度偏斜（Prefix Skew），且 Prefill 与 Decode 阶段存在严重资源干扰；当突发流量超出集群 SLO 承载极限时，无保护的先来先服务（FIFO）排队会导致大量已消耗算力的请求最终因超时而作废，使集群有效吞吐（Goodput）骤降至零。

Lecture 9 的三篇论文从三个互补的维度系统性解决了上述瓶颈：

| 论文与出处 | 核心定位 | 解决的关键瓶颈 | 代表性系统技术 | 关键实测收益 |
| :--- | :--- | :--- | :--- | :--- |
| **Mooncake** (`arXiv:2407.00079`, USENIX FAST '25 Best Paper) | **集群级**分离式架构 | 集群 HBM 容量墙、P/D 阶段干扰、热点倾斜、高过载下 Goodput 崩塌 | 全局 CPU DRAM/SSD/RDMA 分布式 KV 池、Chunked 流水线、Conductor 调度器、Early Rejection | 仿真环境 Goodput 最高提升 **525%**；Kimi 生产环境多处理 **75%** 请求 |
| **CacheGen** (`arXiv:2310.07240`, ACM SIGCOMM '24) | **网络传输级**压缩流协议 | 低速通用网络（以太网/跨机架/对象存储）下原始 KV 传输慢于重算 | 锚点差分编码、分层自适应量化、GPU 并行算术编码、带宽自适应流式控制器 | KV 体积压缩 **3.5×–4.3×**；上下文加载与处理总延迟降低 **3.2×–3.7×** |
| **Strata** (`arXiv:2508.18572`, 2025, SGLang 生产实践) | **单机分层 I/O 级**加速引擎 | 分页 KV 布局导致的 PCIe/SSD 严重碎片化（Loading-Bound）与延迟命中停顿 | 主机/GPU 布局解耦、128B 粒度 GPU-Assisted I/O 内核、缓存感知重叠调度 | 相比 vLLM+LMCache TTFT 降低最高 **5×**；相比 TRT-LLM 加速 **3.75×** |

---

## 2. 必读论文一：Mooncake — 以 KVCache 为中心的分离式架构

> **论文信息**：Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu (Moonshot AI / Kimi & 清华大学)，*Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*，USENIX FAST 2025 最佳论文（`arXiv:2407.00079`）。

### 2.1 Kimi 真实生产工作负载剖析（Workload Profiling）

Mooncake 的架构设计源于 Moonshot AI 旗下面向超长上下文的对话服务 **Kimi** 的真实生产观测。与传统短问答基准不同，Kimi 的生产流量呈现出四项显著特征：

1. **极端的输入/输出长度非对称性与高前缀复用率**：用户常上传长篇 PDF、代码仓库或开启数十轮连续对话，输入上下文长度（$L_{\text{in}}$）往往达到数万至数十万 tokens，远大于单轮输出长度（$L_{\text{out}}$）。同一文档或历史对话前缀在短时间内被反复引用，形成极高的潜在 KV Cache 复用率。
2. **严格的双向 SLO 约束**：生产服务必须同时满足首字延迟（**TTFT**, Time-To-First-Token）与字间生成延迟（**TBT**, Time-Between-Tokens）双指标。只要任一指标超时，该请求对有效吞吐（**Goodput**，即严格满足全部 SLO 的吞吐量）的贡献即归零。
3. **计算节点内大量闲置的非 GPU 资源**：在典型 GPU 推理服务器（如 8×H800/H100 节点）中，除 GPU 显存外，往往标配 TB 级 **CPU DRAM**、大容量高速 **NVMe SSD** 以及 **200/400 Gbps RDMA 网卡**。在传统以 GPU 计算为中心的架构中，这些 CPU 内存、磁盘与网卡带宽长期处于严重低利用（Underutilized）状态。
4. **高过载下的 Goodput 雪崩与前缀倾斜**：实际流量具有强烈的突发尖峰（Burstiness），且少量热门知识库文档/系统提示词会引发严重的节点负载倾斜（Skew）。传统“接收全部到达请求并排队”的调度方式，在过载时会让队列中所有请求的排队时间超过 $\text{SLO}_{\text{TTFT}}$，导致 GPU 做了大量无用功。

### 2.2 系统架构：以 KVCache 为中心的 PD 分离集群

Mooncake 彻底重构了“计算节点各自管理本地缓存”的传统范式，将全集群的存储与网络资源抽象为统一的 **KVCache 池**，并围绕该池建立分离式的 Prefill 与 Decode 计算平面：

1. **全局分布式 KVCache 存储池与 Mooncake Transfer Engine（RDMA Direct）**：
   - 将所有 Prefill 和 Decode 服务器上闲置的 **CPU DRAM** 与 **NVMe SSD** 汇集为跨集群共享的分布式 KV Cache 存储层（按固定 token 长度分块并通过前缀哈希寻址，构成全局虚拟 KV 池）。
   - 自研 **Mooncake Transfer Engine（Messenger）**，基于零拷贝 **RDMA Direct（InfiniBand / RoCEv2）** 原语实现任意节点 CPU DRAM、GPU HBM 与远端存储池之间的异步高并发点对点读写，彻底绕开 CPU 协议栈拷贝与上层框架瓶颈。
2. **Prefill 与 Decode 池物理分离 + 分块流水并行（Chunked Pipeline Parallelism, CPP）**：
   - **PD 分离**：Prefill 节点集群专注高算力密度的上下文并行计算，Decode 节点集群专注高 HBM 带宽利用率的自回归生成，彻底消除长 Prefill 对在线 Decode 请求 TBT 的阻塞干扰。
   - **长上下文分块流水并行（CPP）**：当单条超长 prompt（例如 $128\text{K+}$ tokens）超出单组 Prefill 实例的显存或单节点 TTFT SLO 预算时，传统张量并行（TP）跨越节点界限会引入高昂的 AllReduce 通信。Mooncake 采用 **CPP** 将长输入切分为多个连续分块（Chunks），分布到多个 Prefill 节点上形成流水线执行，大幅压低跨机通信量与长序列 TTFT。
3. **逐层异步预填充传输（Layer-wise Prefill Transfer）**：
   - 传统 PD 分离需要在 Prefill 全部 $n_{\text{layers}}$ 层计算完成后，再一次性把整份 KV Cache 传输给 Decode 节点，导致网络传输时间完全串联叠加在 TTFT 上。
   - Mooncake 利用 Transformer 逐层前向传播的依赖特性：**一旦第 $l$ 层的 Prefill 计算完成生成该层的 K/V 张量，立即在后台异步流式通过 RDMA 发送至目标 Decode 节点，同时 GPU 紧接着计算第 $l+1$ 层**。通过精细的传输-计算流水重叠（Overlap），P→D 跨机传输延迟被隐藏在后续各层的 Prefill 计算时间之内。

### 2.3 全局大脑 Conductor：协同缓存命中、负载均衡与早期拒绝

**Conductor** 是 Mooncake 集群的全局调度中枢，实时维护两张全局视图：集群 KV Block 分布索引表与各 Prefill/Decode 实例的排队深度及硬件负载。针对每一个到达请求，Conductor 执行三项协同决策：

#### (1) 前缀命中与负载均衡的联合路由（Overload-Aware Routing）

仅追求最高前缀命中率会将海量请求集中打向少数持有热门前缀的节点，造成严重排队；仅追求最小排队长度又会放弃宝贵的 KV 复用。Conductor 对候选 Prefill 节点 $p \in \mathcal{P}$ 显式估算端到端延迟：

$$\widehat{\text{TTFT}}(r, p) = T_{\text{queue}}(p) + \max\!\Big(T_{\text{RDMA}}\big(L_{\text{rem}}(p)\big),\; T_{\text{overlap}}\Big) + T_{\text{prefill}}\!\big(L_{\text{miss}}(p),\, L\big) + T_{\text{P}\to\text{D}}^{\text{unhidden}}(L)$$

其中 $L_{\text{loc}}(p)$ 为节点 $p$ 本机已有缓存长度，$L_{\text{rem}}(p)$ 为需从集群其他节点 DRAM/SSD 通过 RDMA 拉取的长度，$L_{\text{miss}}(p) = L - L_{\text{loc}}(p) - L_{\text{rem}}(p)$ 为未命中需新算的长度。Conductor 联合选择最优的 `(Prefill 实例, Decode 实例)` 组合：

$$p^* = \arg\min_{p \in \mathcal{P}} \widehat{\text{TTFT}}(r, p) \quad \text{s.t.} \quad \widehat{\text{TTFT}}(r, p) \le \text{SLO}_{\text{TTFT}},\;\; \widehat{\text{TBT}}(d^*) \le \text{SLO}_{\text{TBT}}$$

当某条热点前缀引发单个节点队列过长时，Conductor 不仅立即将新请求分流至低负载节点通过 RDMA 拉取 KV，还会**触发后台异步复制（Asynchronous Hot-Prefix Replication）**，在全集群范围内分散热点缓存副本，而不阻塞任何前台推理请求。

#### (2) 基于预测的早期拒绝策略（Prediction-based Early Rejection）

在传统队列模型中，请求先进入系统执行部分或全部 Prefill，若最终超时则浪费全部算力，形成正反馈拥塞崩溃。Mooncake 在入口处引入**早期拒绝（Early Rejection）**：

- **过载前拦截**：Conductor 在调度瞬间预测请求能否在 $\text{SLO}_{\text{TTFT}}$ 与 $\text{SLO}_{\text{TBT}}$ 内完成；若预测必将违约，则**在分配 GPU 算力和启动 Prefill 之前直接拒绝该请求**，将全部算力集中保留给能够按时交付的请求。
- **动态滞回与平滑抑制震荡**：由于 Prefill 计算时间长且流量存在抖动，如果直接基于瞬时队列长度做二值拒绝，容易出现“刚放行一批请求导致瞬间过载 $\to$ 全部拒绝 $\to$ 队列骤空 $\to$ 再次放行超额批次”的锯齿形震荡。Mooncake 利用基于负载时间窗口的自适应调度反馈机制来平滑拒绝率，使集群始终稳态运行在满足 SLO 约束的最大有效吞吐工作点上。

### 2.4 实验结果与系统收益

- **仿真基准（满足严格 SLO 约束）**：相比常规基于局部缓存或无 PD 分离、无早期拒绝的基线系统，Mooncake 在长上下文工作负载下实现了最高 **+525% 的有效吞吐（Goodput）提升**。
- **Kimi 真实生产负载**：部署 Mooncake 架构后，集群在同等硬件资源与 SLO 保障下能够多承载 **+75% 的真实用户请求**，并大幅降低了突发流量下的尾延迟违约率。

---

## 3. 必读论文二：CacheGen — 面向带宽受限网络的 KV Cache 流式压缩

> **论文信息**：Yuhan Liu, Hanchen Li, Yihua Cheng, Siddhant Ray, Yuyang Huang, Qizheng Zhang, Kuntai Du, Jiayi Yao, Shan Lu, Ganesh Ananthanarayanan, Michael Maire, Henry Hoffmann, Ari Holtzman, Junchen Jiang (芝加哥大学等)，*CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving*，ACM SIGCOMM 2024（`arXiv:2310.07240`）。

### 3.1 问题动机：当没有 400Gbps 无损 RDMA 时怎么办？

Mooncake 的高速跨机拉取高度依赖专用数据中心内部署的 200/400 Gbps 无损 RDMA 网络。然而在大量现实场景中——例如多租户公有云（常规 10–100 Gbps 以太网）、跨机架共享存储、对象存储（S3/OSS）或边缘协同推理——可用网络带宽有限且存在显著的动态波动。当网络带宽低于临界阈值（通常在数 GB/s 量级）时，直接通过网络传输未经压缩的 FP16/BF16 KV Cache 所需时间会超过本地 GPU 重新运行一遍 Prefill 的时间，导致“KV 复用反而变慢”。

**通用压缩器为何失效？** 通用无损字节压缩算法（如 LZ4、Zstd）直接作用于 FP16/BF16 浮点数张量时效果极差（压缩率通常 $< 1.2\times$），因为浮点数尾数位（Mantissa）呈现出高度伪随机的高熵分布；而简单的统一 INT8/FP8 量化最高仅能提供 $2\times$ 压缩，且在长上下文中直接量化所有层容易损害关键细节检索准确率。

### 3.2 三项实证洞察与领域专用 KV 张量编码器

CacheGen 将长上下文的 KV Cache 视作一种类似于高清视频流的**可分层压缩、带宽自适应的网络流式张量资产**。其编码器设计立足于对真实 LLM KV Cache 统计分布的三项关键发现：

1. **Token 维度上的时间/序列局部相关性 $\to$ 锚点差分编码（Anchor-Token Delta Encoding）**：
   - 在同一网络层、同一注意力头的同一特征通道上，相邻 token 的 Key 向量与 Value 向量表现出显著的平滑变化与强局部相关性（即相邻 token 之间的差值远小于原始张量自身的幅值）。
   - CacheGen 将长上下文切分为固定长度的 **Chunks**，在每个 chunk 内每隔固定步长选取若干**锚点 token（Anchor Tokens）**保留完整参考值；对于其余非锚点 token $t$，仅计算并编码其相对于最近前置锚点 $a(t)$ 的残差向量：
     $$\Delta \mathbf{K}_{l,t} = \mathbf{K}_{l,t} - \mathbf{K}_{l,a(t)}, \qquad \Delta \mathbf{V}_{l,t} = \mathbf{V}_{l,t} - \mathbf{V}_{l,a(t)}$$
   - 经差分变换后，张量的动态范围与方差显著收窄，数值高度聚集在 $0$ 附近。
2. **层级（Layer-wise）与 K/V 敏感度非对称性 $\to$ 分层自适应量化（Layer-wise Adaptive Quantization）**：
   - CacheGen 对不同网络层注入量化噪声后的困惑度（Perplexity）与下游任务准确率进行了系统敏感度剖析，发现**越靠近输入端的浅层（Early Layers）对 KV 量化误差越敏感**，而越靠近输出端的深层（Deeper Layers）对量化高度鲁棒。物理直觉在于：浅层的误差会在后续数十层的残差连接与非线性 Softmax 注意力中逐层累积放大；此外，Key 矩阵（直接决定注意力权重指数分布）与 Value 矩阵的量化敏感度亦不相同。
   - 因此，CacheGen **摒弃均匀量化**，为浅层分配更多量化比特（更细密的分箱 bins），为深层分配更少的比特（更粗糙的分箱），在极低平均比特率下保住模型的端到端推理质量。
3. **差分量化后的尖峰分布 $\to$ GPU 并行算术编码（GPU-Parallel Arithmetic Coding, AC）**：
   - 经过锚点差分和分层量化后，离散化整数符号 $Z_l$ 呈现出高度偏态的尖峰分布（绝大部分元素集中于 $0$ 或极小整数区间）。若使用固定比特打包仍存在显著冗余。
   - CacheGen 统计不同层/通道的经验符号概率分布表（CDF），并在 GPU 上设计了高度并行的**算术编码/解码内核（CUDA Arithmetic Coding）**，将最终传输的比特流长度压缩至逼近每层的香农信息熵极限：
     $$H(Z_l) = -\sum_{z} p_l(z)\log_2 p_l(z)$$
   - 在解码端，GPU 可以极高的吞吐并行完成算术解码与反量化（Decompression + Dequantization），将解压耗时降到远低于网络传输节省时间的量级，并可与网络流接收按 chunk 流水重叠。

### 3.3 带宽自适应流式控制器（Bandwidth-Adaptive Streaming）

受视频传输中的自适应码率（ABR, Adaptive Bitrate Streaming）启发，CacheGen 在运行期构建了感知网络状态波动的自适应控制器：

1. **多档位码率与分块编码**：对于高频复用的长上下文（如 RAG 文档库或系统提示词），CacheGen 预先将其切分为 $C$ 个顺序 chunks，并为每个 chunk 编码生成多个不同压缩强度/保真度档位（$q_1, q_2, \dots, q_M$）的比特流版本。
2. **动态切换与无缝回退重算（Adaptive Switching & Recompute Fallback）**：
   - 在向推理 GPU 流式加载这 $C$ 个 chunks 的过程中，控制器持续监测实时有效吞吐量 $\hat{B}_c$ 与剩余 SLO 时间预算：
   - 当网络带宽充足时，拉取低压缩、高保真档位以最大化生成质量；
   - 当网络发生拥塞、带宽下降时，为后续尚未拉取的 chunks 动态切换至更高压缩比档位，保住总加载延迟不超时；
   - 当可用带宽跌破“压缩拉取 vs 现场重算”的交叉临界线时，CacheGen 直接放弃拉取该 chunk 的 KV 比特流，改为传输体积可忽略不计的**原始文本 token IDs**，并在目标 GPU 上现场重算该部分 KV Cache。

### 3.4 实验评估与适用边界

- **端到端评估**：在 Llama-2 / Mistral / LongChat 等模型及 LongBench、NarrativeQA 等长上下文数据集上，CacheGen 相比未压缩的 KV Cache 复用系统：
  - 将 KV Cache 网络传输体积**缩减了 $3.5\times\text{–}4.3\times$**；
  - 将获取并处理上下文的总端到端延迟**降低了 $3.2\times\text{–}3.7\times$**；
  - 在困惑度（PPL）、F1 及准确率等指标上实现几乎无损（Negligible impact on LLM response quality）。
- **工程权衡与适用边界**：
  - **编码开销摊销前提**：算术编码本身存在一定计算成本，因此 CacheGen 最适合“一次编码、多次复用”的共享上下文（如知识库文档、多轮长对话历史与冷存储归档）；对于只使用一次的临时 P→D 中间结果收益不如直接传输。
  - **高速网络边际效应**：当互联带宽达到 400Gbps RDMA 或 NVLink 级别时，网络传输本身耗时已缩至毫秒级，此时 GPU 端解压开销的相对占比上升，不宜使用重度算术编码。

---

## 4. 选读论文：Strata — 分层上下文缓存的 GPU 辅助 I/O 与缓存感知调度

> **论文信息**：Zhiqiang Xie, Ziyi Xu, Mark Zhao, Yuwei An, Vikram Sharma Mailthody, Scott Mahlke, Christos Kozyrakis 等，*Strata: Hierarchical Context Caching for Long Context Language Model Serving*，2025（`arXiv:2508.18572`）。基于 **SGLang** 实现并已部署于大规模生产环境。

### 4.1 被忽视的单机存储墙：为何分层缓存会陷入“Loading-Bound”？

即使在单机内部通过 PCIe 连接主机 CPU DRAM 与本地 NVMe SSD（理论带宽分别达 $32\text{–}64\text{ GB/s}$ 与 $7\text{ GB/s}$），现有的分层 KV 缓存系统（如 vLLM + LMCache、TensorRT-LLM）在长上下文多轮负载下依然严重受制于数据加载延迟，使 GPU 长期处于**“加载受限（Loading-Bound）”而非“计算受限（Compute-Bound）”**状态。Strata 精准定位了两大被忽视的底层软件断层：

1. **Paged KV 布局引发的极端 I/O 碎片化（Fragmented I/O）**：
   - 为避免 GPU 显存内部碎片，推理引擎在 HBM 中采用小粒度非连续分页（如 `page_size = 16` 或 `32` tokens），且每一层（如 36–80 层）的 Key 与 Value 各自独立存放。
   - 当一个 $32\text{K}$ 上下文命中的上千个逻辑页在 GPU 物理池中完全离散分布时，传统 CPU 驱动基于 `cudaMemcpyAsync` 的加载路径面临两难困境：
     - **逐页逐层拷贝**：触发高达数万次的微小 PCIe DMA 事务（每次仅数十 KiB），CPU 驱动提交延迟与微包开销彻底淹没真实传输耗时，PCIe 有效带宽跌至理论值的 $10\%\text{–}30\%$；
     - **引入中转缓冲区（Staging Buffer）**：先由 CPU 线程把非连续页拼装到一块连续缓冲区再整块拷贝到 GPU，或 GPU 分配大块临时显存中转再 Scatter。这不仅使主机内存/显存带宽需求翻倍，还会消耗宝贵的 CPU 算力与紧张的 GPU 显存。
2. **缓存无感知调度导致的延迟命中与 GPU 空转（Delay Hits & GPU Stalls）**：
   - 现有调度器通常假设所有已匹配的前缀均已就绪，或同步等待跨层加载完成后才调度执行。当长上下文请求触发从 DRAM/SSD 回迁（Promote）时，由于缺乏对“I/O 传输仍在途”的感知与重叠编排，GPU Tensor Core 在漫长的加载停顿期被迫空转。

### 4.2 Strata 的两大核心系统创新

#### (1) 存储布局解耦 + 128B 粒度 GPU-Assisted I/O

Strata 打破了“CPU/SSD 端必须镜像 GPU Paged 布局”的思维定式：

- **布局解耦（Layout Decoupling）**：主机 DRAM 与 NVMe SSD 存储层不再按照 GPU 碎片化小页布局组织数据，而是采用面向高带宽顺序读写优化的**连续块布局（Contiguous / Large-Block Layout）**，使 SSD 读取和主机内存访问能稳定跑满硬件顺序带宽。
- **GPU-Assisted I/O（GPU 辅助 I/O 内核）**：Strata 彻底绕开 CPU 侧成千上万次的 `cudaMemcpyAsync` 调用，也无需任何 Staging Buffer。它直接发射**大规模并行定制 CUDA Gather/Scatter 内核**，利用 GPU 海量并发线程（Warps）通过零拷贝映射内存（Mapped Pinned Memory）或 GPUDirect 路径，在 **128 字节粒度（精准对齐 GPU L2 Cache Line 与高速 PCIe TLP 有效载荷边界）** 上直接跨 PCIe 总线从主机连续缓存中异步拉取数据，并依据 `block_table` 一步离散写入 GPU 非连续的 Paged KV 物理槽位中。由于 GPU 拥有极高的内存级并行度（MLP），能够维持极深的 PCIe 未决事务队列，从而在不占用额外显存与 CPU 拷贝算力的前提下将 PCIe 带宽压榨至物理极限。

#### (2) 缓存感知请求调度（Cache-Aware Request Scheduling）

- **联合建模计算与分层 I/O**：调度器对每个候选请求在 HBM、CPU DRAM 与 NVMe SSD 三层上的命中分布进行精确追踪，显式量化跨层数据迁移延迟。
- **识别延迟命中并重叠停顿（Delay-Hit Mitigation & Overlapping）**：当某长上下文请求命中的 KV 尚处于 SSD/DRAM 异步加载途中（Delay Hit）时，调度器不会让 GPU 干等，而是主动挑选**互补的计算密集型任务**（如无需大量跨层 I/O 的短上下文 Prefill 或处于活跃状态的 Decode 批次）与之时间重叠，同时合理约束 I/O 搬运内核的 SM 占用以保护在线 Decode 尾延迟，确保 GPU Tensor Core 始终处于计算饱和状态。

### 4.3 实测效果

在基于 SGLang 构建并经受生产流量验证的评测中，Strata 相比现有分层缓存基线取得了突破性提升：
- 相比 **vLLM + LMCache**，在长上下文工作负载下实现了最高 **5× 的 TTFT 降低**；
- 相比 **NVIDIA TensorRT-LLM**，取得了最高 **3.75× 的端到端加速**；
- 同时对无需跨层加载的**短上下文请求实现零性能退化**。

---

## 5. 课程实验落地：CS349D-MiniEngine Milestone 4 Track 1 (HiCache)

Lecture 9 的分层存储原理直接对应本课程 **CS349D-MiniEngine Milestone 4 Track 1（HiCache: Hierarchical KV Cache）** 的核心工程任务（参考 `upstream-miniengine/milestones/milestone4.md`）。

在 Milestone 3 中，`miniengine/radix_cache.py` 仅将前缀树 `RadixCache` 维护在单卡 HBM 的 `KVMemoryPool`（`miniengine/kv_memory_pool.py`）中。在单卡 NVIDIA L4（$24\text{ GiB}$ 显存）运行 `Qwen/Qwen3-8B`（`--mem-fraction-static 0.85 --page-size 32`）时，扣除模型权重与激活缓冲后，`KVMemoryPool` 仅余约 $3.6\text{ GiB}$（约 $819$ 个可用页、总容量约 $26{,}200$ tokens）。当 `benchmark/bench_cache.py --workload multiturn` 并发驱动多轮对话且工作集突破该容量墙时，纯 GPU LRU 驱逐会导致相邻轮次复用距离超过池容量，使逐轮命中率从第 1 轮的 $\ge 70\%$ 骤降至末轮 $< 20\%$ 的**命中率悬崖（Hit-Rate Cliff）**。

Track 1 要求在 `RadixCache` 之上扩展出支持 **GPU HBM + CPU 锁页内存（Pinned Memory）** 的双层 `HiRadixTree`：
- **CLI 接口**：通过 `--cpu-cache-size-gb N` 配置锁页主机内存池容量（形状对齐 `(num_cpu_pages, page_size, num_kv_heads, head_dim)`），并通过 `--hicache-overlap` 开启独立 CUDA Stream 异步传输重叠。
- **核心生命周期**：GPU `evict` 时不再丢弃节点，而是通过 **D2H 降级（Demote）** 迁入 CPU 池；`match_prefix` 命中 CPU 层级节点时，申请 GPU 空闲页（必要时级联降级更老的 GPU 页）并通过 **H2D 晋升（Promote）** 恢复至 GPU 池；全程严格维持 `inc_lock_ref` / `dec_lock_ref` 锁引用计数与 CUDA Event 同步，防止异步搬运窗口内发生误驱逐或脏读。
- **从 HiCache 到 Strata**：在 L4 的 PCIe Gen4 x16 环境下，若按每页、每层（36 层 × K/V）朴素循环调用非阻塞 `tensor.copy_`，Python 循环与 CUDA 驱动发射开销会显著限制 TTFT 改善幅度——这正是 Strata 论文提出布局解耦与 128B GPU-Assisted I/O 内核的直接动因。
