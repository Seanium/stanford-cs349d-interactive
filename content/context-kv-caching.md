---
title: L9：长上下文 KV 管理、分层缓存与流式压缩
---

现代大语言模型推理已从单轮短问答演进为长文档分析、多轮 Agent 轨迹与大规模 RAG 检索工作负载，上下文长度普遍跨越 $32\text{K}\text{–}1\text{M}$ tokens。在此范式下，**KV Cache 取代模型权重成为集群中体积最大、生命周期最复杂的一等状态资产**：在单卡 HBM 容量仅 $24\text{–}192\text{ GB}$ 的物理约束下，仅依赖单机 GPU 显存的 RadixAttention（SGLang）或 PagedAttention（vLLM）一旦遭遇工作集溢出，便会触发缓存雪崩并退化为昂贵的 $O(L^2)$ 重复 Prefill。Lecture 9（Context Management）系统性探讨了如何将 KV Cache 扩展至**主机 DRAM、NVMe SSD 与跨节点 RDMA 存储池**，并通过网络流式压缩与 GPU 辅助 I/O 突破存储墙与带宽墙。

<div class="guide-hero-grid">
  <div markdown="1" class="guide-card accent-blue">
    <div class="guide-card-title">核心矛盾：重算 vs 拉取</div>
    KV Cache 访问耗时呈 $O(L)$，而 Prefill 重算耗时含 $O(L^2)$ 注意力项。只有当有效链路带宽 $r_{\text{comp}} B_{\text{link}}$ 跨越临界阈值，分层缓存才真正优于现场重算。
  </div>
  <div markdown="1" class="guide-card accent-green">
    <div class="guide-card-title">Mooncake（FAST '25 最佳论文）</div>
    Moonshot AI (Kimi) 生产架构：聚合全集群闲置 CPU DRAM/SSD/RDMA 构建分布式 KV 池，以 Conductor 协同前缀命中与负载均衡，并用 Early Rejection 防止过载崩溃。
  </div>
  <div markdown="1" class="guide-card accent-amber">
    <div class="guide-card-title">CacheGen（SIGCOMM '24）</div>
    将 KV Cache 视作面向带宽波动网络的流式张量资产，融合锚点差分编码、分层自适应量化与 GPU 算术编码，压缩体积 $3.5\times\text{–}4.3\times$。
  </div>
  <div markdown="1" class="guide-card accent-red">
    <div class="guide-card-title">Strata &amp; MiniEngine HiCache</div>
    Strata 以 128B 粒度 GPU-Assisted I/O 消除分页 H2D 碎片并实现最高 $5\times$ TTFT 加速；直接映射至课程作业 Milestone 4 Track 1 的多轮命中率悬崖实战。
  </div>
</div>

## <span class="step-badge">Step 1</span> 分层存储带宽模型与“重算 vs 拉取”交叉边界

在单卡推理引擎中，前缀缓存是否划算几乎无需讨论：命中 HBM 中已缓存的 KV Page 只需修改页表指针（几乎零延迟），直接省去 Prefill 算力。然而，一旦 KV Cache 被卸载（Offload）到本机 CPU DRAM、本地 NVMe SSD，或远端节点的内存池中，复用缓存就不再免费——系统必须在**“跨互联拉取已有 KV（Fetch）”**与**“直接发送文本并在 GPU 上重新执行 Prefill（Recompute）”**之间做出定量权衡。

### 推导一：Recompute vs Fetch 交叉边界条件

设模型共有 $n_{\text{layers}}$ 层，每层有 $n_{\text{kv\_heads}}$ 个 KV 头（GQA/MQA 下远小于查询头数 $n_q$），单头维度为 $d_{\text{head}}$，存储精度为 $b_{\text{dtype}}$ 字节（BF16/FP16 取 $2$ 字节）。单个 token 的 KV Cache 占用字节数为：

$$m_{\text{KV}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{dtype}}$$

以两款典型 8B 模型与一款 70B 模型为例：
- **Llama-3-8B**（$n_{\text{layers}}=32, n_{\text{kv}}=8, d_h=128$, BF16）：$m_{\text{KV}} = 128\text{ KiB/token}$；
- **Qwen3-8B**（CS349D-MiniEngine 目标模型，$n_{\text{layers}}=36, n_{\text{kv}}=8, d_h=128$, BF16）：$m_{\text{KV}} = 144\text{ KiB/token}$；
- **Llama-3-70B**（$n_{\text{layers}}=80, n_{\text{kv}}=8, d_h=128$, BF16）：$m_{\text{KV}} = 320\text{ KiB/token}$。

对于长度为 $L$ tokens 的命中前缀，其原始 KV 体积为 $V_{\text{KV}}(L) = L \cdot m_{\text{KV}}$。若经过压缩率为 $r_{\text{comp}} \ge 1$ 的编码（原生 BF16 时 $r_{\text{comp}}=1$，CacheGen 可达 $3.5\text{–}4.3$），通过有效带宽为 $B_{\text{link}}$ 的链路拉取并在 GPU 端以每 token $\tau_{\text{dec}}$ 的开销解压，则总拉取延迟为：

$$T_{\text{fetch}}(L, B_{\text{link}}, r_{\text{comp}}) = t_0 + \frac{L \cdot m_{\text{KV}}}{r_{\text{comp}} \cdot B_{\text{link}}} + L \cdot \tau_{\text{dec}}$$

其中 $t_0$ 为固定协议/驱动启动延迟。显然，$T_{\text{fetch}}$ 随序列长度 $L$ 呈**线性增长** $O(L)$。

另一方面，在有效算力为 $F_{\text{eff}}$（FLOP/s）的 GPU 上对长度 $L$ 的前缀从头执行因果（Causal）Prefill，其计算量由两项构成：线性投影与 FFN 层的 $2 N_{\text{params}} L$，以及因果 Self-Attention 中 $QK^\top$ 与 $PV$ 的 $2 \cdot n_{\text{layers}} \cdot d_{\text{model}} \cdot L^2$（考虑下三角掩码将完整矩阵减半，每层 $QK^\top$ 与 $PV$ 各占 $d_{\text{model}} L^2$ FLOPs）。故重算延迟为：

$$T_{\text{recompute}}(L) = \frac{2 N_{\text{params}} L + 2 n_{\text{layers}} d_{\text{model}} L^2}{F_{\text{eff}}}$$

<div markdown="1" class="formula-card">
<div class="box-label">核心判据 · Recompute vs Fetch 交叉条件</div>

忽略小量 $t_0$，拉取缓存严格优于重算（$T_{\text{recompute}}(L) > T_{\text{fetch}}(L, B_{\text{link}}, r_{\text{comp}})$）当且仅当逐 token 延迟满足：

$$\underbrace{\frac{2 N_{\text{params}}}{F_{\text{eff}}}}_{c_{\text{lin}}} + \underbrace{\frac{2 n_{\text{layers}} d_{\text{model}}}{F_{\text{eff}}}}_{c_{\text{quad}}} \cdot L \;>\; \frac{m_{\text{KV}}}{r_{\text{comp}} \cdot B_{\text{link}}} + \tau_{\text{dec}}$$

由此推导出两个决定系统架构的关键边界量：

1. **无条件胜出的临界带宽 $B_{\text{crit}}^{(0)}$**（即使 $L \to 0$ 拉取依然快于重算，假设 $\tau_{\text{dec}} \approx 0$）：

$$B_{\text{crit}}^{(0)} = \frac{m_{\text{KV}} \cdot F_{\text{eff}}}{2 N_{\text{params}} \cdot r_{\text{comp}}}$$

2. **当 $B_{\text{link}} < B_{\text{crit}}^{(0)}$ 时的交叉上下文长度 $L^*$**（仅当 $L > L^*$ 时拉取才反超重算）：

$$L^* = \frac{\dfrac{m_{\text{KV}}}{r_{\text{comp}} \cdot B_{\text{link}}} + \tau_{\text{dec}} - \dfrac{2 N_{\text{params}}}{F_{\text{eff}}}}{\dfrac{2 n_{\text{layers}} d_{\text{model}}}{F_{\text{eff}}}}$$

</div>

将典型 8B GQA 模型（$N_{\text{params}} = 8\times 10^9, n_{\text{layers}}=32, d_{\text{model}}=4096, m_{\text{KV}}=128\text{ KiB}$）部署在有效算力 $F_{\text{eff}} = 450\text{ TFLOP/s}$ 的 H100 上，代入可得 $c_{\text{lin}} = 35.56\ \mu\text{s/token}$、$c_{\text{quad}} = 5.83 \times 10^{-4}\ \mu\text{s/token}^2$，从而无压缩时的临界带宽为 $B_{\text{crit}}^{(0)} \approx 3.69\text{ GB/s}$。下表量化了不同存储/网络层级下的性能边界：

| 存储 / 互联层级 | 典型有效带宽 $B_{\text{link}}$ | 原生 BF16 ($r=1$) 单 token 传输耗时 | 8B GQA ($B_{\text{crit}}^{(0)}=3.69\text{ GB/s}$) 判定 | 7B MHA ($m_{\text{KV}}=512\text{ KiB}$, $B_{\text{crit}}^{(0)}=16.9\text{ GB/s}$) 判定 |
| :--- | :--- | :--- | :--- | :--- |
| **PCIe Gen5 x16 (CPU DRAM)** | $\sim 50\text{ GB/s}$ | $2.62\ \mu\text{s}$ | 全长度碾压重算（$>13\times$） | 全长度优于重算（$>3\times$） |
| **400Gb / 200Gb RDMA (IB/RoCE)** | $45 / 25\text{ GB/s}$ | $2.91 / 5.24\ \mu\text{s}$ | 全长度优于重算（Mooncake 根基） | 400Gb 胜出；200Gb 略优于重算 |
| **本地 NVMe SSD（顺序大块读）** | $\sim 7\text{ GB/s}$ | $18.7\ \mu\text{s}$ | 优于重算，但高度依赖顺序布局 | 慢于重算，需长上下文或压缩 |
| **碎片化 SSD / 16Gb 网络** | $\sim 2\text{ GB/s}$ | $65.5\ \mu\text{s}$ | **$L < 51.4\text{K}$ 时拉取反慢于重算！** | 严重慢于重算，几乎不可用 |
| **2 GB/s 链路 + CacheGen ($r=4\times$)** | 等效 $8\text{ GB/s}$ | $16.4\ \mu\text{s}$ (+解码) | **$L^*$ 直接归零，全长度反超重算** | 临界长度大幅左移，恢复可用性 |

<div class="interactive-widget" data-widget="cs349d-hicache-tier"></div>

<div markdown="1" class="intuition-box">
<div class="box-label">系统洞察 · 三篇论文在交叉边界公式中的精准落点</div>

重新审视 $T_{\text{fetch}} = t_0 + \frac{L \cdot m_{\text{KV}}}{r_{\text{comp}} B_{\text{link}}} + L\tau_{\text{dec}}$，Lecture 9 的三篇代表作恰好各自攻克公式中的一个核心项：
- **Mooncake** 将单机孤立的闲置资源升级为高带宽集群池（提升 $B_{\text{link}}$ 至 RDMA 级别并扩展总容量），同时在调度层动态比较“远端拉取 + 排队”与“就地重算”的端到端延迟；
- **CacheGen** 直接放大压缩比 $r_{\text{comp}}$（$3.5\times\text{–}4.3\times$），使低速通用以太网或跨机架共享链路也能跨越 $B_{\text{crit}}^{(0)}$ 门槛；
- **Strata** 消除软件栈中的“带宽虚标”——解决分页布局导致的 $B_{\text{link}}^{\text{eff}} \ll B_{\text{link}}^{\text{peak}}$ 与高 $t_0$ 问题，把实测 PCIe/SSD 吞吐拉回硬件理论上限。
</div>

---

## <span class="step-badge">Step 2</span> Mooncake：以 KVCache 为中心的分离式集群架构（Required · FAST '25 最佳论文）

> **论文**：Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu et al. (Moonshot AI / Kimi & Tsinghua University), *Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*, `arXiv:2407.00079`（USENIX FAST 2025 Best Paper）。

### (a) 核心瓶颈与生产痛点

在 Kimi 等真实超长上下文生产服务中，推理集群面临四重耦合瓶颈：
1. **HBM 容量墙与前缀复用悖论**：超长文档与多轮会话产生海量可复用 KV Cache，但单机 HBM 容量极其有限，很快被活跃解码请求占满，导致历史前缀频繁失效重算；
2. **Prefill 与 Decode 资源干扰**：二者算力/访存特性截然不同（Compute-bound vs Memory-bandwidth-bound），同机混部导致长 Prefill 阻塞 Decode 的 TBT（Time Between Tokens）；
3. **集群热点倾斜（Prefix Skew）**：高频共享的系统提示词或热门文档集中在少数持有该 KV 的节点上，若路由一味追求前缀命中，会导致热点节点严重排队，TTFT 反而飙升；
4. **突发流量下的过载雪崩（Goodput Collapse）**：传统学术系统假定“所有到达请求均被接收处理”，但在真实生产高峰期，当到达率超过集群 SLO 承载极限时，先来先服务（FIFO）会让所有请求都进入漫长排队，耗费巨量 Prefill 算力却全部违反 TTFT/TBT SLO，有效吞吐（Goodput）跌向零。

### (b) 系统架构与核心机制

Mooncake 彻底颠覆了“以计算节点为中心、KV 仅作本地附属缓存”的传统范式，提出**以 KVCache 为中心的分离式架构（KVCache-centric Disaggregated Architecture）**：

1. **全局分布式 KVCache 存储池（Mooncake Store / Transfer Engine）**：GPU 推理集群中通常配备海量闲置的 **CPU DRAM、NVMe SSD 以及高速 RDMA 网卡（200/400 Gbps RoCE/InfiniBand）**。Mooncake 将所有 Prefill 与 Decode 节点的空闲 CPU 内存与 SSD 抽象为统一的全局分布式 KV Cache 池（以定长 KV Block 哈希寻址），通过零拷贝 RDMA 原语（Messenger / Transfer Engine）实现任意节点间的异步点对点拉取与推送，使集群级有效缓存容量扩大数个数量级。
2. **Prefill 与 Decode 物理分离 + 分块流水并行（Chunked Pipeline Parallelism, CPP）**：将集群划分为独立的 Prefill 节点池与 Decode 节点池。面对超长上下文（如 $128\text{K+}$ tokens），单一 Prefill 节点显存不足或单次 TTFT 过长时，Mooncake 采用 **CPP** 将长 prompt 切分为连续 chunk，跨多个 Prefill 节点流水执行（避开昂贵的跨机 Tensor Parallelism AllReduce），并将计算完成的 KV 块按层/按块**异步流式传输**至目标 Decode 节点，实现计算与跨机 RDMA 传输的重叠。
3. **全局调度器 Conductor**：作为系统大脑，Conductor 维护全集群 KV Block 位置元数据与各节点实时负载，为每个请求协同决策三件事：
   - **选定 Prefill 节点**：在“本地前缀命中长度”、“从远端 DRAM/SSD 通过 RDMA 拉取前缀的传输耗时”以及“候选节点当前队列排队时间”之间寻找最优解；
   - **热点去倾斜与异步复制**：当某个高频前缀成为热点时，Conductor 主动将新请求路由至低负载 Prefill 节点并触发后台异步 KV 复制，将热点扩散至多节点而无需停顿前台请求；
   - **选定 Decode 节点**：根据目标 Decode 实例的当前显存余量与 TBT 预测，将请求与 KV 传输路径绑定至满足 TBT SLO 的节点。
4. **基于预测的早期拒绝策略（Prediction-based Early Rejection）**：面对流量尖峰，与其在 Prefill 完成后才发现无法满足 SLO（白白浪费算力并拖垮后续请求），Mooncake 在请求入口处即基于当前集群负载预测其能否在 TTFT/TBT SLO 内完成；若预测必然违约，则在进入 Prefill 前**直接早期拒绝（Early Rejection）**，把宝贵的 Prefill 算力留给能达标的请求。为克服突发流量下负载预测波动引起的“拒绝率震荡”，Mooncake 引入了基于队列动态反馈的自适应拒绝阈值控制。

### (c) 调度与代价数学模型

对于到达请求 $r$（总输入长度 $L$），设候选 Prefill 实例 $p \in \mathcal{P}$ 本地可命中前缀长度 $L_{\text{loc}}(p)$，集群全局 KV 池（经由 RDMA）可补足的远端命中长度为 $L_{\text{rem}}(p)$，剩余未命中需重算长度为 $L_{\text{miss}}(p) = L - L_{\text{loc}}(p) - L_{\text{rem}}(p)$。Conductor 预测请求 $r$ 在节点 $p$ 上的端到端 TTFT 为：

$$\widehat{\text{TTFT}}(r, p) = T_{\text{queue}}(p) + \max\!\Big(\underbrace{T_{\text{RDMA}}(L_{\text{rem}}(p))}_{\text{远端 KV 拉取}},\; T_{\text{overlap}}\Big) + T_{\text{prefill}}\!\big(L_{\text{miss}}(p),\, L\big) + T_{\text{P}\to\text{D}}(L)$$

Conductor 的核心调度目标并非盲目最大化 $L_{\text{loc}}(p) + L_{\text{rem}}(p)$，而是求解：

$$p^* = \arg\min_{p \in \mathcal{P}} \widehat{\text{TTFT}}(r, p) \quad \text{s.t.}\quad \widehat{\text{TTFT}}(r, p) \le \text{SLO}_{\text{TTFT}},\;\; \widehat{\text{TBT}}(d^*) \le \text{SLO}_{\text{TBT}}$$

若 $\min_p \widehat{\text{TTFT}}(r, p) > \text{SLO}_{\text{TTFT}}$ 且全局预测负载超过安全水位，Early Rejection 立即触发。从排队论视角看，设 Prefill 集群服务速率为 $\mu$、到达率为 $\lambda > \mu$：无早期拒绝时，过载导致队列发散、所有请求等待时间 $W_q > \text{SLO}_{\text{TTFT}}$，有效吞吐 $\text{Goodput} \to 0$；启用早期拒绝并将准入率精准钳制在 $\lambda_{\text{admit}} \le \mu_{\text{SLO}}$ 后，集群稳定维持在接近满载的高效工作点，有效吞吐保底于 $\mu_{\text{SLO}}$。

### (d) 实测收益与局限性权衡

- **实测表现**：在长上下文仿真基准测试中，相比基线系统，Mooncake 在满足 SLO 约束下实现了最高 **525% 的有效吞吐量提升**；在 Kimi 真实生产流量下，使集群能够多处理 **75% 的请求**。
- **架构局限与权衡**：
  - **强依赖高带宽无损 RDMA 网络**：跨节点拉取 70B/MoE 模型上百 K 上下文的 KV 动辄数十 GB，若 RDMA 出现跨机架收敛比过高或 PFC 拥塞扩散，传输延迟将迅速击穿 TTFT SLO；
  - **早期拒绝的系统生态副作用**：生产中若客户端收到拒绝后无退避地立即重试，容易诱发**重试风暴（Retry Storm）**，需在 API 网关层配合指数退避或降级队列；
  - **静态 P:D 配比弹性**：Prefill 与 Decode 池比例若静态固定，面对昼夜交替的短输入/长输入流量偏移时易出现局部闲置（后续如 NVIDIA Dynamo 的 SLA-Driven Planner 进一步引入动态 P/D 扩缩容）。

<div markdown="1" class="intuition-box">
<div class="box-label">CS349D Seminar 核心思辨问题 · Mooncake</div>

1. **存储中心化 vs 计算中心化**：当下一代模型全面转向 MLA（DeepSeek-V2/V3，单 token KV 压缩 $10\times$ 以上）或混合 SSM 架构时，Mooncake 庞大的分布式 RDMA KV 池价值是会上升还是萎缩？（提示：单 token KV 变小意味着同样 1TB DRAM 能存 $10\times$ 更多会话上下文，且 RDMA 传输延迟几乎消失，但也降低了临界带宽要求！）
2. **预测误差的代价非对称性**：在 Early Rejection 中，误拒绝（False Positive）只损失当前 1 个请求，而误放行（False Negative）则可能拖慢队列中后续数十个请求导致连锁违约。调度器应如何据此设计非对称风险边界？
</div>

---

## <span class="step-badge">Step 3</span> CacheGen：面向网络的 KV Cache 流式压缩与自适应传输（Required · SIGCOMM '24）

> **论文**：Yuhan Liu, Hanchen Li, Yihua Cheng, Siddhant Ray, Yuyang Huang et al. (University of Chicago), *CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving*, `arXiv:2310.07240`（ACM SIGCOMM 2024）。

### (a) 核心瓶颈：跨网络传输 KV Cache 的带宽墙

并非所有集群都拥有 Mooncake 那样专用的 400Gbps 无损 RDMA 后端网络。在多租户公有云、跨可用区存储（如对象存储/分布式缓存）或常规 $10\text{–}100\text{ Gbps}$ 以太网环境下，如 Step 1 推导所示，直接传输未经压缩的 FP16/BF16 KV Cache 往往比在本地 GPU 上重新执行 Prefill 更慢——**网络传输开销完全吞噬了 KV 复用带来的计算收益**。

### (b) 系统架构与核心机制

CacheGen 从网络系统视角切入，将长上下文 KV Cache 视作一种**可在波动带宽上传输的流式张量资产**，提出包含“领域专用张量编码器”与“带宽自适应流式控制器”的两大模块。其核心立足于对真实 LLM KV Cache 分布的三项关键实证洞察：

1. **Token 维度的局部相关性 $\to$ 锚点差分编码（Anchor-Token Delta Encoding）**：在连续上下文中，相邻 token 在同一层、同一注意力头上的 Key/Value 向量呈现出强烈的局部相似性（数值变化平滑）。CacheGen 将长上下文划分为若干 chunk，在每个 chunk 内按固定步长选取**锚点 token（Anchor Tokens）**保留原始高精度值，其余 token 仅编码其与对应锚点的**差值（Delta）**：
   $$\Delta \mathbf{K}_{l,t} = \mathbf{K}_{l,t} - \mathbf{K}_{l, a(t)}, \qquad \Delta \mathbf{V}_{l,t} = \mathbf{V}_{l,t} - \mathbf{V}_{l, a(t)}$$
   差分后的张量数值高度集中在 $0$ 附近，方差与信息熵大幅低于原始 KV。
2. **层间敏感度差异 $\to$ 分层自适应量化（Layer-wise Adaptive Quantization）**：通过系统敏感度剖析发现，**越靠近输入的浅层（Early Layers）对 KV 量化噪声越敏感**——浅层误差会经由残差连接和非线性注意力逐层放大；而深层（Deeper Layers）对量化高度鲁棒。同时，Key 矩阵（决定 softmax 注意力权重指数分布）与 Value 矩阵的敏感度分布亦有差异。CacheGen 据此为浅层分配更多量化比特（更细的分箱 bins），为深层分配更少比特，在极低平均比特率下保住生成质量。
3. **偏态符号分布 $\to$ GPU 并行算术编码（Arithmetic Coding, AC）**：经过锚点差分与分层量化后，离散符号呈现出极度尖峰分布（大量 $0$ 与 $\pm 1$）。若采用定长比特打包仍会浪费大量空间。CacheGen 利用按通道/层统计的符号概率分布，在 GPU 上执行高度并行的**算术编码与解码**，将比特流长度逼近香农熵极限 $H(X)$，且 GPU 端并行解码耗时微乎其微（可与网络接收流水重叠）。
4. **带宽自适应流式控制器（Bandwidth-Adaptive Streaming）**：网络可用带宽 $B_{\text{avail}}(t)$ 随时间动态波动。CacheGen 将长上下文分块并预先维护多个压缩档位（不同量化精细度对应不同压缩比 $r_q$ 与保真度）。在逐块流式拉取时，控制器实时探测吞吐：
   - 当网络带宽充裕时，拉取低压缩、高保真档位；
   - 当网络发生拥塞、带宽骤降时，动态切换至更高压缩档位以守住加载延迟 SLO；
   - 若带宽跌破最低阈值（即使最高压缩仍慢于重算），则直接回退为传输原始文本（体积比 KV 小数千倍）并在目标 GPU 上现场重算该 chunk。

### (c) 信息论压缩率与流式优化模型

设原始 KV 每个标量占 $b_{\text{raw}} = 16\text{ bit}$，第 $l$ 层经锚点差分与量化后的离散符号随机变量为 $Z_l$，其经验分布为 $p_l(z)$，则该层算术编码后的理论平均码长为香农熵：

$$H(Z_l) = -\sum_{z} p_l(z)\log_2 p_l(z)$$

由于差分显著收窄动态范围、浅层高比特仅占少数层，全模型平均压缩比可达：

$$r_{\text{comp}} = \frac{b_{\text{raw}}}{\dfrac{1}{n_{\text{layers}}}\sum_{l=1}^{n_{\text{layers}}} \big(H(Z_l) + \epsilon_{\text{AC}}\big)}$$

对于被切分为 $C$ 个 chunk 的长上下文，控制器在每个 chunk $c$ 到达前，根据观测带宽 $\hat{B}_c$ 选择动作 $a_c \in \{\text{Fetch}(q_1), \dots, \text{Fetch}(q_M), \text{Recompute}\}$，在保证总上下文加载延迟 $\sum_{c=1}^C T(c, a_c) \le T_{\text{SLO}}$ 的前提下最大化整体生成质量（最小化量化失真），从而将网络传输与计算统一纳入动态决策平面。

### (d) 实测收益与局限性权衡

- **实测表现**：在多种主流 LLM 与长上下文数据集（包括 QA、摘要等任务）评测中，相比未压缩的 KV Cache 复用系统，CacheGen 将 **KV Cache 传输体积压缩了 $3.5\times\text{–}4.3\times$**，将**获取并处理上下文的总延迟降低了 $3.2\times\text{–}3.7\times$**，同时对 LLM 输出质量几乎无损。
- **架构局限与权衡**：
  - **有损压缩的尾部质量风险**：对于“大海捞针（Needle-in-a-Haystack）”或精确数字/代码哈希检索类任务，激进量化仍可能引发关键注意力分数偏移，且分层量化超参需针对不同模型架构离线校准；
  - **编码开销的摊销前提**：算术编码本身存在计算开销，仅当同一段上下文被**多次高频复用**（如共享知识库文档、RAG 热点段落、高频系统提示）时，离线/首次编码成本才能充分摊销；对“写一次、读一次”的纯临时对话 KV（如 Mooncake 的单次 P→D 传输）收益有限；
  - **高速互联上的边际收益递减**：在 400Gbps RDMA 或 900 GB/s NVLink 环境下，原始传输本身已压缩至毫秒级，此时 GPU 端算术解码与反量化的固定开销反而可能抵消部分传输节省。

<div markdown="1" class="intuition-box">
<div class="box-label">CS349D Seminar 核心思辨问题 · CacheGen</div>

1. **为何不能用现成的通用无损压缩（如 LZ4 / Zstd）或纯 FP8 量化替代 CacheGen？** FP16 浮点数尾数位呈现高熵伪随机性，通用字节流压缩器（Zstd/LZ4）对原生 KV 压缩比极低（通常 $<1.2\times$）；而统一 FP8 量化最高仅 $2\times$ 压缩，且未利用 token 间局部相关性与层间敏感度差异。
2. **CacheGen 与 Mooncake 能否组合？** 在 Mooncake 的冷存储层（NVMe SSD 或跨机架共享存储池）中，冷上下文恰好具备“低带宽 + 高容量压力 + 多次复用”三大特征，是部署 CacheGen 的理想层级；而热存储层（机内 DRAM / 机间 400G RDMA）则保持原生或轻量化格式以避免编码延迟。
</div>

---

## <span class="step-badge">Step 4</span> Strata：长上下文分层缓存的 GPU 辅助 I/O 与缓存感知调度（Optional · `arXiv:2508.18572`）

> **论文**：Zhiqiang Xie, Ziyi Xu, Mark Zhao, Yuwei An, Vikram Sharma Mailthody et al., *Strata: Hierarchical Context Caching for Long Context Language Model Serving*, `arXiv:2508.18572`（基于 SGLang 构建并已在生产环境部署）。

### (a) 被忽视的系统断层：为什么分层缓存常常“带宽达不到理论值”？

Step 1 的理论公式假设 PCIe Gen5 可稳定跑出 $50\text{ GB/s}$、SSD 可跑出 $7\text{ GB/s}$。然而 Strata 团队在真实长上下文分层缓存系统（如 vLLM + LMCache、TensorRT-LLM）中剖析发现，**将缓存的 KV 从 CPU DRAM / 存储层重新加载回 GPU（H2D）时，系统极易陷入严重的“加载受限（Loading-Bound）”而非“计算受限（Compute-Bound）”状态**，根源在于两大瓶颈：

1. **分页 KV 布局引发的严重 I/O 碎片化（Fragmented I/O）**：现代服务引擎为消除显存碎片，在 GPU 上采用小粒度非连续分页布局（例如 `page_size` 为 16–64 tokens，且每层 K、V 分散存储）。当一个长上下文命中的数千个逻辑页在 GPU 物理池中不连续时，传统基于 `cudaMemcpyAsync` 的 CPU 编排方案面临两难：
   - **逐页拷贝**：触发数万次微小的 PCIe DMA 事务（每页 × 每层 × K/V），CPU 驱动提交开销巨大，且每次 PCIe 事务载荷过小导致有效带宽暴跌；
   - **引入 Staging Buffer（中转缓冲区）**：先在 CPU 或 GPU 侧聚合到连续大缓冲区再二次拷贝，既增加额外显存/内存带宽消耗，又占用宝贵的 CPU 算力进行 Gather/Scatter。
2. **缓存无感知调度导致的延迟命中与 GPU 空转（Delay Hits & Stalls）**：现有调度器往往在选中请求后才同步等待其 KV 从 CPU/SSD 加载完毕，或者未将缓存加载延迟纳入调度代价评估。结果是当长上下文请求陷入漫长的 H2D/SSD 等待时，GPU 的 Tensor Core 被迫空转，造成严重的流水线气泡。

### (b) Strata 的两大核心机制

1. **解耦主机/GPU 内存布局 + GPU 辅助 I/O（GPU-Assisted I/O）**：
   - **布局解耦（Layout Decoupling）**：主机 DRAM 与存储层不再机械照搬 GPU 的碎片化分页结构，而是采用面向大块顺序 I/O 优化的连续/块状存储布局，最大化 SSD 与主机内存带宽利用率；
   - **128B 粒度 GPU-Assisted I/O 内核**：摒弃 CPU 侧发起海量小 `cudaMemcpyAsync` 的传统路径，Strata 直接发射大规模并行的**定制 CUDA 拷贝内核**，利用 GPU 线程束（Warps）通过零拷贝映射（Mapped Pinned Memory）直接跨越 PCIe 按 **128 字节（单条 Cache Line / 高效 PCIe TLP 载荷）粒度**执行异步 Gather/Scatter，将数据一步从主机连续布局精准写入 GPU 非连续的 Paged KV 页表槽位中。由于 GPU 拥有数千个并发线程能够同时维持极深的 PCIe 读/写未决请求队列（In-Flight Transactions），无需任何中转 Staging Buffer 即可将实测 PCIe 带宽打满至硬件极限。
2. **缓存感知请求调度（Cache-Aware Request Scheduling）**：
   - 调度器显式追踪每个待执行请求在不同存储层（HBM / CPU DRAM / SSD）的命中状态，联合建模**计算耗时**与**跨层 I/O 加载耗时**；
   - 识别并缓解**延迟命中（Delay Hits）**（即请求已命中缓存但数据尚在异步传输途中），将不可避免的 I/O 加载停顿期与互补的计算密集型任务（如短上下文 Prefill 或活跃 Decode 批次）精准重叠，使 GPU 始终维持计算饱和而非等待数据。

### (c) 实测收益与工程权衡

- **实测表现**：在 SGLang 生产框架上实现的 Strata，在长上下文基准测试中相比 **vLLM + LMCache 实现了最高 $5\times$ 的 TTFT 降低**，相比 **NVIDIA TensorRT-LLM 取得了 $3.75\times$ 的加速**，且对短上下文请求性能**零退化**。
- **工程权衡**：GPU-Assisted I/O 拷贝内核本身会占用少量 GPU SM/Warp 资源来发射 PCIe 访存指令，当其与前台 Attention/GEMM 内核并发重叠时，必须审慎控制拷贝内核的 CTA 数量（SM 占比）与 CUDA Stream 优先级，避免 I/O 搬运反向干扰在线解码的 TPOT 尾延迟。

---

## <span class="step-badge">Step 5</span> 多轮对话命中率悬崖与 CS349D-MiniEngine Milestone 4 (HiCache) 实战

Lecture 9 的理论与工业系统设计直接落地在课程编程作业 **CS349D-MiniEngine Milestone 4 Track 1（HiCache）** 中。在 Milestone 3 中，你已在 `miniengine/radix_cache.py` 中实现了纯 GPU HBM 的 `RadixCache`；而在多轮对话（`bench_cache.py --workload multiturn`）下，纯 GPU 缓存会出现剧烈的**命中率悬崖（Hit-Rate Cliff）**。

### 推导二：多轮工作集命中率悬崖模型

假设 `bench_cache.py --workload multiturn` 以轮询/交错方式并发驱动 $N_{\text{sessions}}$ 个用户会话，每个会话进行 $T$ 轮交互。设第 $t$ 轮时单个会话的历史累积前缀长度为 $L_{\text{prefix}}(t) = L_0 + (t-1)\Delta L$（其中每轮新增输入与回复共 $\Delta L = \Delta L_{\text{in}} + \Delta L_{\text{out}}$ tokens），单个会话的 KV 显存占用为 $M_{\text{sess}}(t) = L(t) \cdot m_{\text{KV}}$。

设 GPU 侧 `KVMemoryPool` 的可用容量为 $M_{\text{HBM}}$（由 `--mem-fraction-static` 扣除模型权重与激活后决定）。在纯 GPU LRU 驱逐策略下，所有活跃会话的总工作集为：

$$W(t) = N_{\text{sessions}} \cdot M_{\text{sess}}(t) = N_{\text{sessions}} \cdot L(t) \cdot m_{\text{KV}}$$

由于会话按轮询顺序交替发出请求，同一会话相邻两轮（第 $t-1$ 轮与第 $t$ 轮）之间的**复用距离（Stack Distance）**近似等于其余 $N_{\text{sessions}} - 1$ 个会话的 KV 总量：

$$D(t) \approx (N_{\text{sessions}} - 1) \cdot M_{\text{sess}}(t)$$

<div markdown="1" class="formula-card">
<div class="box-label">核心定理 · LRU 循环抖动与多轮命中率悬崖（Hit-Rate Cliff）</div>

在 LRU 替换策略下，当工作集跨过 HBM 容量墙 $M_{\text{HBM}}$ 时，命中率并非平滑衰减，而是发生**断崖式坍塌（Cyclic Thrashing）**：

$$h_{\text{GPU}}(t) \approx \begin{cases} \dfrac{L_{\text{prefix}}(t)}{L_{\text{prefix}}(t) + \Delta L_{\text{in}}} \approx 85\%\text{–}95\%, & \text{当 } W(t) \le M_{\text{HBM}} \\[12pt] 0\% \text{（仅剩公共系统提示 } L_{\text{sys}}/L(t)\text{）}, & \text{当 } D(t) > M_{\text{HBM}} \end{cases}$$

**物理机制**：一旦 $D(t) > M_{\text{HBM}}$，在会话 $i$ 发出第 $t$ 轮请求之前，其余 $N_{\text{sessions}}-1$ 个会话的新页分配已经刚好将会话 $i$ 在第 $t-1$ 轮缓存的叶节点沿着 LRU 链彻底驱逐出 HBM！于是会话 $i$ 遭遇缓存未命中、被迫全量重算，而其新写入的 KV 页又立即挤掉了会话 $i+1$ 的历史页——所有会话陷入**周而复始的相互驱逐**，缓存命中率从 $\sim 90\%$ 瞬间跌至接近 $0\%$。

</div>

#### 代入 CS349D-MiniEngine 真实硬件参数（`Qwen/Qwen3-8B` @ NVIDIA L4 24GB）

在 Milestone 4 指定的基准配置下：
```bash
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
    --mem-fraction-static 0.85 --page-size 32 \
    --prefill-chunk-size 512 --cpu-cache-size-gb 32
```
- **GPU 可用 KV 池容量**：L4 总显存 $24\text{ GiB}$，静态占比 $0.85$ 对应 $20.4\text{ GiB}$；扣除 `Qwen3-8B` BF16 权重（约 $16.4\text{ GiB}$）及前向激活/CUDA Graph 缓冲后，留给 `KVMemoryPool` 的容量仅约 $M_{\text{HBM}} \approx 3.6\text{ GiB}$；
- **单页体积与总页数**：`Qwen3-8B` 单 token KV 为 $m_{\text{KV}} = 144\text{ KiB}$，在 `--page-size 32` 下，单页大小为 $32 \times 144\text{ KiB} = 4.5\text{ MiB}$（含全部 36 层 K/V）。因此 $M_{\text{HBM}} \approx 3.6\text{ GiB}$ 仅能容纳约 $819$ 个可用页（扣除 `SCRATCH_PAGE = 0` 后约 $26{,}200$ tokens）；
- **悬崖触发点**：只要并发会话数 $N_{\text{sessions}} = 16$ 且各会话上下文增长超过 $\sim 1{,}650$ tokens/session，工作集即击穿 $26{,}200$ tokens 容量墙，纯 GPU 基线的逐轮命中率表（per-turn table）就会从第 1–2 轮的 $\ge 70\%$ 骤降至末轮的 $< 20\%$ 乃至 $0\%$！

### MiniEngine `HiRadixTree` 架构设计与 Strata 的衔接

Milestone 4 Track 1 要求在 `miniengine/radix_cache.py`（或新增 `hicache.py`）基础上构建两级 **`HiRadixTree`（GPU HBM + CPU 锁页内存）**，其五大核心工程不变式（Invariants）如下：

1. **节点层级元数据与预分配锁页 CPU 池**：启动时根据 `--cpu-cache-size-gb` 预分配形状与 GPU `KVMemoryPool` 对齐的每层张量 `(num_cpu_pages, page_size, num_kv_heads, head_dim)`，并强制开启 **`pin_memory=True`**（锁页主机内存是 CUDA DMA 引擎执行异步非阻塞 H2D/D2H 的硬性前提）。启用 `--cpu-cache-size-gb 32` 后，总缓存容量扩大至 $3.6 + 32 = 35.6\text{ GiB}$（$\sim 10\times$，约 $260\text{K}$ tokens），将悬崖门槛整体右移一个数量级。
2. **GPU 驱逐触发 D2H 降级（Demote）**：当 GPU `KVMemoryPool.allocate` 触发 `evict(n)` 时，对选中的无锁 LRU 节点不再直接丢弃，而是向 CPU 池申请等量页槽、发起 **D2H 拷贝**、将节点指针切换至 CPU 层级，再释放 GPU 页回空闲链表。
3. **CPU 命中触发 H2D 晋升（Promote）**：`match_prefix` 遍历前缀树命中 CPU 层级节点时，先申请空闲 GPU 页（必要时先级联驱逐更老的 GPU 页），发起 **H2D 拷贝**将数据回迁至 GPU、更新节点指向 GPU 层级并释放原 CPU 槽位，使后续 Attention 路径对层级迁移完全透明。
4. **并发引用计数锁（Lock Ref-Counting）**：复用 Milestone 3 的 `inc_lock_ref` / `dec_lock_ref` 语义——正在晋升或被在途 Prefill/Decode 借用的路径必须全程持锁，严禁在异步 H2D 未完成或请求未结束前被二次驱逐，杜绝悬挂页表指针。
5. **异步流重叠（`--hicache-overlap`）与 L4 瓶颈反思**：使用独立 CUDA Stream 执行非阻塞 H2D/D2H 并以 CUDA Event 同步，将传输与当前批次计算重叠。值得注意的是，Milestone 4 文档明确指出：**在 NVIDIA L4（PCIe Gen4 x16，实测有效带宽约 $20\text{–}25\text{ GB/s}$）上，若朴素地对每个分页、逐层（36 层 × K/V）循环调用 `tensor.copy_(..., non_blocking=True)`，大量碎片化小拷贝将受限于 Python/驱动发射开销与 PCIe 碎片**，可能出现“命中率恢复至 90%，但端到端 TTFT 未必立刻大幅下降”的现象——这正是前文 **Strata 采用解耦布局与 128B 粒度 GPU-Assisted I/O 内核**所要攻克的真实工业痛点！

### 四大上下文管理系统的横向对比

| 维度 | Mooncake (FAST '25) | CacheGen (SIGCOMM '24) | Strata (`2508.18572`) | MiniEngine HiCache (M4) |
| :--- | :--- | :--- | :--- | :--- |
| **缓存层级范围** | 全集群分布式 DRAM + SSD + HBM | 远端存储/跨节点网络 $\to$ 本地 GPU | 单机多层（HBM $\leftrightarrow$ DRAM $\leftrightarrow$ SSD） | 单机双层（HBM $\leftrightarrow$ Pinned CPU DRAM） |
| **核心攻克瓶颈** | 集群容量墙、P/D 干扰、过载雪崩 | 通用低速网络传输带宽墙 | 分页 KV H2D 碎片、延迟命中停顿 | 多轮对话 HBM 溢出导致的命中率悬崖 |
| **传输优化原语** | 零拷贝 RDMA + 异步分块流水 | 锚点差分 + 分层量化 + GPU 算术编码 | 布局解耦 + 128B GPU-Assisted I/O 内核 | 锁页内存 + 独立 CUDA Stream 异步拷贝 |
| **调度核心机制** | Conductor (TTFT/TBT 预测) + Early Rejection | 带宽自适应档位切换 / 动态回退重算 | Cache-Aware Scheduling（I/O 与计算重叠） | `HiRadixTree` 锁计数 + LRU 升降级 |
| **典型实测收益** | 最高 $+525\%$ 仿真吞吐；Kimi $+75\%$ 请求 | 体积压缩 $3.5\times\text{–}4.3\times$；延迟降 $3.2\times\text{–}3.7\times$ | 比 vLLM+LMCache 快 $5\times$；比 TRT-LLM 快 $3.75\times$ | 多轮命中率从 $<20\%$ 恢复至全程高位 |

---

## <span class="step-badge">Step 6</span> Seminar 深度思考与定量推演

{% details 思考题 1：定量计算 Llama-3-70B 与 8B 的“重算 vs 拉取”交叉边界及 CacheGen 收益 %}

**题目**：考虑 **Llama-3-70B**（$N_{\text{params}} = 70\times 10^9$，$n_{\text{layers}}=80$，$n_{\text{kv\_heads}}=8$，$d_{\text{head}}=128$，$d_{\text{model}}=8192$，BF16）运行在 4×H100（TP=4，聚合有效 Prefill 算力 $F_{\text{eff}} = 1{,}600\text{ TFLOP/s}$）上。
1. 计算该模型的单 token KV 体积 $m_{\text{KV}}$ 及无压缩时的无条件胜出临界带宽 $B_{\text{crit}}^{(0)}$；
2. 若跨节点共享网络仅提供 $B_{\text{link}} = 3\text{ GB/s}$ 有效带宽，在不压缩（$r_{\text{comp}}=1$）时，上下文长度 $L$ 必须超过多少（$L^*$）拉取缓存才比本地重算快？
3. 若启用 CacheGen 达到 $r_{\text{comp}} = 4\times$ 压缩，且 GPU 并行算术解码耗时为 $\tau_{\text{dec}} = 8\ \mu\text{s/token}$，判断此时在 $3\text{ GB/s}$ 链路上拉取是否全长度胜出。

**参考解析**：

1. **单 token KV 体积与临界带宽**：
   $$m_{\text{KV}} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} = 320\text{ KiB/token}$$
   线性重算每 token 耗时与二次注意力斜率分别为：
   $$c_{\text{lin}} = \frac{2 \times 70\times 10^9}{1{,}600\times 10^{12}} = 87.5\ \mu\text{s/token}, \qquad c_{\text{quad}} = \frac{2 \times 80 \times 8192}{1{,}600\times 10^{12}} = 8.192 \times 10^{-4}\ \mu\text{s/token}^2$$
   因此无压缩临界带宽为：
   $$B_{\text{crit}}^{(0)} = \frac{m_{\text{KV}}}{c_{\text{lin}}} = \frac{327{,}680\text{ B}}{87.5 \times 10^{-6}\text{ s}} \approx 3.74\text{ GB/s}$$
   （可见虽然 70B 的单 token KV 比 8B 大 $2.5\times$，但其参数计算量也暴增，配合 GQA 后临界带宽反而保持在仅 $\sim 3.74\text{ GB/s}$！）
2. **$B_{\text{link}} = 3\text{ GB/s}$、无压缩时的交叉长度 $L^*$**：
   单 token 传输耗时为 $327{,}680 / (3\times 10^9) = 109.23\ \mu\text{s/token} > c_{\text{lin}} = 87.5\ \mu\text{s/token}$。代入交叉公式：
   $$L^* = \frac{109.23 - 87.5}{8.192 \times 10^{-4}} \approx 26{,}526\text{ tokens}$$
   即对于长度小于 $\sim 26.5\text{K}$ 的提示词，在 $3\text{ GB/s}$ 链路上拉取原生 KV 反而慢于 4×H100 现场重算。
3. **启用 CacheGen（$r_{\text{comp}} = 4\times, \tau_{\text{dec}} = 8\ \mu\text{s/token}$）**：
   压缩后单 token 传输加解码总耗时为：
   $$\frac{109.23}{4} + 8 = 27.31 + 8 = 35.31\ \mu\text{s/token} \;\ll\; c_{\text{lin}} = 87.5\ \mu\text{s/token}$$
   交叉点 $L^*$ 降为 $0$，在任意长度上拉取压缩流均比现场重算快 $2.5\times$ 以上。

{% enddetails %}

{% details 思考题 2：精确核算 MiniEngine M4 在 L4 GPU 上的多轮悬崖边界与异步重叠条件 %}

**题目**：在 CS349D-MiniEngine Milestone 4 Track 1 中，使用 NVIDIA L4（24 GiB 显存，有效 BF16 Prefill 算力约 $F_{\text{eff}} = 60\text{ TFLOP/s}$，PCIe Gen4 x16 有效锁页 H2D 带宽 $B_{\text{H2D}} = 20\text{ GB/s}$）运行 `Qwen/Qwen3-8B`（$N_{\text{params}} = 8.19\times 10^9, n_{\text{layers}}=36, n_{\text{kv}}=8, d_h=128$，BF16，`--page-size 32`）。假设 `KVMemoryPool` 分配到 $3.6\text{ GiB}$。
1. 若多轮工作负载中每个会话初始 prompt 为 $512$ tokens，每轮新增（用户输入 + 模型输出）共 $\Delta L = 512$ tokens，共 $T = 6$ 轮，轮询并发会话数为 $N_{\text{sessions}} = 20$。请精确计算在哪一轮开始发生 **GPU-only 命中率悬崖**？
2. 启用 `--cpu-cache-size-gb 32` 后，CPU 池可支撑多少个同等长度（6 轮结束时）的并发会话？
3. 在开启 `--hicache-overlap` 时，若当前 GPU 正在执行一个长度为 $512$ tokens 的 Chunked Prefill，判断其计算时间是否足以完全隐藏下一个请求 $2{,}048$ tokens 前缀的 H2D 晋升拷贝时间？

**参考解析**：

1. **GPU-only 悬崖轮次定位**：
   - `Qwen3-8B` 单 token KV 大小为 $m_{\text{KV}} = 2 \times 36 \times 8 \times 128 \times 2 = 144\text{ KiB/token}$，单页（32 tokens）占 $4.5\text{ MiB}$。
   - $M_{\text{HBM}} = 3.6\text{ GiB} = 3{,}686.4\text{ MiB}$，总可用页数 $\lfloor 3686.4 / 4.5 \rfloor - 1 = 818$ 页（扣除 `SCRATCH_PAGE=0`），总容量 $C_{\text{GPU}} = 818 \times 32 = 26{,}176\text{ tokens}$。
   - 第 $t$ 轮结束时单会话累积长度 $L(t) = 512 \cdot t$ tokens，20 个会话总工作集为 $W_{\text{tok}}(t) = 20 \times 512 \cdot t = 10{,}240 \cdot t$ tokens：
     - $t=1$ 结束：$10{,}240 \le 26{,}176$ $\implies$ 第 2 轮全部命中（高命中率）；
     - $t=2$ 结束：$20{,}480 \le 26{,}176$ $\implies$ 第 3 轮开头大部分命中，但在第 3 轮推进过程中总工作集增至 $30{,}720 > 26{,}176$，LRU 开始驱逐早期会话的第 2 轮页；
     - $t=3$ 结束：$30{,}720 > 26{,}176$，此时单会话复用距离 $D = 19 \times 1{,}536 = 29{,}184 > 26{,}176$ $\implies$ **自第 4 轮起全面跌入循环抖动悬崖**，命中率断崖式暴跌！
2. **CPU HiCache 容量上限**：
   - 6 轮结束时单会话占 $3{,}072$ tokens $\times 144\text{ KiB} = 432\text{ MiB}$。
   - 仅 $32\text{ GiB}$ CPU 池即可容纳 $\lfloor 32{,}768 / 432 \rfloor = 75$ 个完整 6 轮会话（加上 GPU 池合计约 $83$ 个会话），轻松覆盖 $N_{\text{sessions}}=20$ 并彻底消除悬崖。
3. **异步 H2D 与 Chunked Prefill 计算重叠测算**：
   - $2{,}048$ tokens 晋升体积：$2{,}048 \times 144\text{ KiB} = 288\text{ MiB} \approx 0.302\text{ GB}$。
   - 在 $20\text{ GB/s}$ 理想连续拷贝下，H2D 耗时 $T_{\text{H2D}} = 0.302 / 20 \approx 15.1\text{ ms}$。
   - $512$ tokens 在 L4（$60\text{ TFLOP/s}$）上的线性 Prefill 计算耗时约为 $T_{\text{comp}} \approx \frac{2 \times 8.19\times 10^9 \times 512}{60\times 10^{12}} \approx 139.8\text{ ms}$。
   - 由于 $15.1\text{ ms} \ll 139.8\text{ ms}$，**理论上**单次 512-token Chunked Prefill 足以将 H2D 晋升延迟完全隐藏（隐藏率 $100\%$）！但在工程实现中，若逐页逐层发起 $64\text{ pages} \times 36\text{ layers} \times 2 = 4{,}608$ 次小拷贝，Python 循环与 CUDA 驱动发射延迟极易超过 $30\text{–}60\text{ ms}$ 并阻塞主线程，这凸显了批量合并/Strata GPU-Assisted I/O 的必要性。

{% enddetails %}

{% details 思考题 3：Mooncake Conductor 的热点迁移条件与 Early Rejection 的重试风暴防护 %}

**题目**：在 Mooncake 架构中，假设某热门 $64\text{K}$-token 文档的 KV Cache 仅缓存在 Prefill 节点 $P_1$ 的本机 DRAM 中。此时突发 10 个引用该文档（各附带 $1\text{K}$ 新提问）的请求同时到达，且另一 Prefill 节点 $P_2$ 当前完全空闲。已知 $P_1$ 处理 1 个 $1\text{K}$ 增量 Prefill 需 $40\text{ ms}$，$P_2$ 通过 200Gb RDMA（$25\text{ GB/s}$）从 $P_1$ DRAM 拉取 $64\text{K}$ KV（8B GQA, $128\text{ KiB/token}$）需耗时 $T_{\text{RDMA}}$。
1. 请计算第 $k$ 个到达的请求（$k=1,\dots,10$）在何时应该由 Conductor 路由至 $P_2$ 拉取远端 KV，而非留在 $P_1$ 排队？
2. 若集群此时触发了 Early Rejection，直接对超出 SLO 的请求返回 `HTTP 429/503`，而上游 Agent 客户端代码写死了“收到错误后立即重试”，会对 Conductor 产生什么系统性后果？应如何设计防线？

**参考解析**：

1. **前缀亲和 vs 队列负载的精确切换点**：
   - $64\text{K}$ tokens 的 KV 总量为 $65{,}536 \times 128\text{ KiB} = 8\text{ GiB} \approx 8.59\text{ GB}$。
   - 经 200Gb RDMA（$25\text{ GB/s}$）传输耗时：$T_{\text{RDMA}} = 8.59 / 25 \approx 343.6\text{ ms}$。
   - 若请求 $k$ 留在 $P_1$ 排队，其 TTFT 为 $k \times 40\text{ ms}$；若路由至空闲的 $P_2$ 拉取远端 KV 后再做 $1\text{K}$ 增量 Prefill，首次拉取后的 TTFT 为 $343.6 + 40 = 383.6\text{ ms}$。
   - 比较单请求代价：当排队时间 $k \times 40 > 383.6 \implies k \ge 10$ 时，单看单个请求已应迁移至 $P_2$；更关键的是，**一旦 $P_2$ 完成一次拉取并将该热点前缀写入自身 DRAM 副本后，后续所有分流到 $P_2$ 的请求均无需再次跨机传输**（$T_{\text{RDMA}} = 0$），总服务速率立即翻倍！因此 Conductor 的异步热点复制机制会在检测到热点队列积压达到阈值（远早于 $k=10$）时提前触发后台复制，以一次性 $343.6\text{ ms}$ 传输成本摊薄后续所有请求的排队延迟。
2. **重试风暴（Retry Storm）机理与防线**：
   - 无退避立即重试会导致入口请求率 $\lambda_{\text{eff}} = \lambda + \lambda_{\text{retry}}$ 指数放大，不仅击穿 Conductor 调度控制面 CPU，还会放大负载预测器的振荡幅度（刚降载放行、瞬间又被积压重试淹没）。
   - 工程防线包括：(i) 服务端返回带抖动建议的 `Retry-After` 响应头，客户端强制实施**带随机抖动的指数退避（Exponential Backoff with Jitter）**；(ii) 网关层引入令牌桶/并发配额（Admission Control Token Bucket）与优先级队列（区分交互式在线请求与离线批处理请求，优先降级后者）；(iii) Mooncake 自身在 Early Rejection 中引入滞回（Hysteresis）与平滑窗口，避免预测值在阈值附近高频抖动。

{% enddetails %}

{% details 思考题 4：Strata 的 128B GPU-Assisted I/O 内核为何能打破 `cudaMemcpyAsync` 瓶颈？ %}

**题目**：假设一次长上下文命中涉及 $L = 32{,}768$ tokens，模型为 36 层、`page_size = 32`（共 $1{,}024$ 个逻辑页），GPU 页表中这 $1{,}024$ 个物理页完全离散分布。请从硬件总线与驱动层对比以下三种 H2D 加载方案的瓶颈：
- 方案 A：CPU 循环调用 `cudaMemcpyAsync` 逐页逐层拷贝；
- 方案 B：CPU 先将非连续数据拷贝拼装进一片连续 Pinned Staging Buffer，再单次 `cudaMemcpyAsync` 传给 GPU 临时显存，最后由 GPU Kernel Scatter 到页表；
- 方案 C：Strata 的布局解耦 + 128B 粒度 GPU-Assisted I/O 内核。

**参考解析**：

- **方案 A（逐页 `cudaMemcpyAsync`）**：需要发射 $1{,}024 \times 36 \times 2 = 73{,}728$ 次独立 CUDA memcpy 调用！即使每次驱动提交仅耗时 $3\text{–}5\ \mu\text{s}$，仅 CPU 端 launch 开销就高达 $220\text{–}368\text{ ms}$，彻底掩盖了 PCIe Gen5 仅需 $\sim 95\text{ ms}$ 的真实传输时间；且每次传输仅 $64\text{ KiB}$（单层单页 K 或 V），难以保持 DMA 队列深度。
- **方案 B（Staging Buffer 二次拷贝）**：解决了 launch 次数问题，但付出三重代价：(1) 主机内存带宽翻倍（CPU memcpy 读一遍、写一遍，消耗大量主机内存带宽与 CPU 核，容易成为多卡机器上的内存带宽瓶颈）；(2) GPU 显存中必须预留巨大的临时 Staging Buffer，挤占本就紧张的活跃 KV 显存池；(3) 多出一次 GPU HBM 内部读+写搬运。
- **方案 C（Strata GPU-Assisted I/O）**：主机侧按连续块存储，无需 CPU 重组；仅需 **1 次或极少数次 CUDA Kernel Launch**（微秒级控制开销），GPU 内数千个线程同时向 PCIe 控制器发起对齐到 **128B（匹配 GPU L2 Cache Line 与 PCIe 有效载荷对齐）**的零拷贝读事务，并直接依据 `block_table` 离散写入目标 GPU 页表槽位。既零 CPU 拷贝、零额外 Staging 显存占用，又通过 GPU 极高的内存级并行度（MLP）将 PCIe 双向带宽压榨到物理上限——这正是 Strata 相对 vLLM+LMCache 取得最高 $5\times$ TTFT 加速的底层硬件根因。

{% enddetails %}

<div markdown="1" class="takeaway">
**本章核心带走（Key Takeaways）**：
1. **统一量化准则**：一切分层 KV 缓存优化都服从不等式 $c_{\text{lin}} + c_{\text{quad}} L > \frac{m_{\text{KV}}}{r_{\text{comp}} B_{\text{link}}^{\text{eff}}} + \tau_{\text{dec}}$。当上下文越长，$O(L^2)$ 注意力重算成本必然胜过 $O(L)$ 数据搬运，但中短上下文下必须靠 GQA/MLA（降 $m_{\text{KV}}$）、高速互联（提 $B_{\text{link}}$）、压缩编码（提 $r_{\text{comp}}$）或底层 I/O 引擎（消碎片）才能守住正收益。
2. **三篇必/选读论文互补成完整系统版图**：**Mooncake** 在集群维度以分布式 KV 池 + Conductor + Early Rejection 解决容量墙、热点倾斜与过载雪崩；**CacheGen** 在网络传输维度以锚点差分 + 分层量化 + 算术编码突破低速链路瓶颈；**Strata** 在单机底层 I/O 维度以布局解耦 + 128B GPU-Assisted I/O + 缓存感知调度消灭分页碎片与加载空转。
3. **实战直通车**：在 **CS349D-MiniEngine Milestone 4 Track 1** 中，通过 `HiRadixTree` + 锁页 CPU 池 + 异步流重叠，你可以亲手复现并消除多轮对话工作集跨越 $M_{\text{HBM}}$ 触发的 LRU 命中率悬崖，并直观观察到 PCIe 碎片如何制约端到端 TTFT 收益。
</div>
