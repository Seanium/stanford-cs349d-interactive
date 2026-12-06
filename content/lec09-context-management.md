在 Stanford CS349D（Spring 2026，*AI Inference Infrastructure*）的课程排期中，第 9 讲（Mon Apr 27：**Context Management**）承接 [Lecture 03：现代推理引擎](../lec03-serving-engines/) 中的单机 PagedAttention / RadixAttention、[Lecture 06：Prefill-Decode 分离](../lec06-disaggregation/) 中的 DistServe / NVIDIA Dynamo 与 [Lecture 08：SGLang 与 RadixArk 生产架构演进](../lec08-sglang-guest/)，系统剖析当输入上下文扩展至 $32\text{K}\text{–}1\text{M}$ Tokens、工作集远超单卡显存容量时，如何将 **KV Cache** 从单机 HBM 内的局部附属状态重构为跨存储层级与跨节点集群的一等基础设施资产。

本讲精解两篇必读核心论文——**Mooncake**（USENIX FAST 2025 最佳论文，[`arXiv:2407.00079`](https://arxiv.org/abs/2407.00079)）与 **CacheGen**（ACM SIGCOMM 2024，[`arXiv:2310.07240`](https://arxiv.org/abs/2310.07240)），以及一篇选读前沿系统论文——**Strata**（2025，[`arXiv:2508.18572`](https://arxiv.org/abs/2508.18572)，SGLang 生产实践），并完整贯通“重算 vs. 拉取”带宽交叉第一性原理、分布式存储与过载控制机制、信息论张量压缩流协议、单机 GPU 辅助分层 I/O，以及课程实战项目 `CS349D-MiniEngine` 在 [Milestone 3（Radix Prefix Cache）](../milestone3-chunked-radix/) 至 [Milestone 4（Track 1：HiCache）](../milestone4-advanced/) 的源码级工程落地。

---

## 1. 第一性原理：长上下文容量墙与“重算 vs. 拉取”带宽交叉定理

当大语言模型（LLM）工作负载从短问答演进至长文档分析、代码库理解、多轮 Agent 轨迹推演与大规模检索增强生成（RAG）时，输入序列长度 $L$ 跨越 $32\text{K}\text{–}1\text{M}$ Tokens，**KV Cache 取代模型权重成为集群中体积最大、生命周期最复杂的一等状态资产**。仅依赖单机 GPU HBM 的前缀缓存（如单机版 PagedAttention 与 RadixAttention）一旦遭遇工作集溢出，便会触发周期性 LRU 驱逐雪崩，迫使系统退化回昂贵的 $O(L^2)$ 重复 Prefill。

### 1.1 单 Token KV 体积与单卡显存容量墙

设 Transformer 架构包含 $n_{\text{layers}}$ 层，每层具备 $n_{\text{kv\_heads}}$ 个 Key/Value 注意力头（采用分组查询注意力 Grouped-Query Attention, GQA 或多查询注意力 MQA 时 $n_{\text{kv\_heads}} \ll n_q$），单头维度为 $d_{\text{head}}$，单元素字节宽度为 $b_{\text{dtype}}$（BF16 / FP16 取 $2\text{ B}$，FP8 取 $1\text{ B}$）。单个 Token 在全层累积的 KV Cache 字节体积为：

$$m_{\text{KV}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{dtype}}$$

代入工业界与本课程代表性模型在 BF16（$b_{\text{dtype}} = 2\text{ B}$）精度下的结构参数：

| 代表模型 | 注意力结构 | $n_{\text{layers}}$ | $n_{\text{kv\_heads}}$ | $d_{\text{head}}$ | 单 Token 体积 $m_{\text{KV}}$ | $128\text{K}$ 上下文总 KV 体积 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Llama-2-7B** | MHA | $32$ | $32$ | $128$ | $512\text{ KiB}$ ($524{,}288\text{ B}$) | $64.0\text{ GiB}$ |
| **Llama-3-8B** | GQA | $32$ | $8$ | $128$ | $128\text{ KiB}$ ($131{,}072\text{ B}$) | $16.0\text{ GiB}$ |
| **Qwen3-8B**（MiniEngine 基准） | GQA | $36$ | $8$ | $128$ | $144\text{ KiB}$ ($147{,}456\text{ B}$) | $18.0\text{ GiB}$ |
| **Llama-3-70B** | GQA | $80$ | $8$ | $128$ | $320\text{ KiB}$ ($327{,}680\text{ B}$) | $40.0\text{ GiB}$ |

在物理显存容量刚性受限的硬件上（NVIDIA L4 为 $24\text{ GiB}$、H100 为 $80\text{ GiB}$、H200 为 $141\text{ GiB}$），扣除模型权重、激活缓冲与 CUDA Graph 静态池后，留给 KV Cache 的可用 HBM 空间极其紧张：单卡 L4 运行 `Qwen3-8B` 时仅余约 $3.6\text{ GiB}$ KV 池（约 $26{,}200$ Tokens）；即便在单卡 H100 上运行 Llama-3-8B，仅数条 $128\text{K}$ 并发会话即可填满全部 HBM。

### 1.2 带宽交叉定理（Bandwidth Crossover Theorem）的严格推导

在纯 GPU 引擎中，命中 HBM 中的前缀几乎零数据搬运开销（只需将对应物理页号追加到请求的页表中）。然而，一旦系统将 KV Cache 卸载（Offload）至本机主机 DRAM、本地 NVMe SSD 或跨节点存储池，**复用缓存就不再免费**。每当长度为 $L$ 的前缀命中非 HBM 层级时，调度器必须在两条路径之间做出严格定量裁决：

- **Fetch 路径**：跨互联链路拉取已缓存的 KV 张量（必要时叠加 GPU 端解压与反量化），时间复杂度为 $O(L)$；
- **Recompute 路径**：仅发送体积可忽略的原始 Token IDs（每 Token 仅 $4\text{ B}$），在本地 GPU 上重新执行因果（Causal）Prefill，时间复杂度为 $O(L + L^2)$。

#### 第一步：建立 Fetch 路径延迟模型

对于长度为 $L$ Tokens 的命中前缀，原始 KV 体积为 $L \cdot m_{\text{KV}}$。设采用压缩倍率为 $r_{\text{comp}} \ge 1$ 的编码格式（原生 BF16 为 $r_{\text{comp}} = 1$，CacheGen 可达 $3.5\text{–}4.3$），经实测有效带宽为 $B_{\text{link}}^{\text{eff}}$ 的互联链路传输，并在 GPU 端以每 Token $\tau_{\text{dec}}$ 秒的速率完成解压与反量化，同时计入固定控制面与驱动/内核发射延迟 $t_0$，则总拉取延迟为：

$$T_{\text{fetch}}\!\left(L, B_{\text{link}}^{\text{eff}}, r_{\text{comp}}\right) = t_0 + \left(\frac{m_{\text{KV}}}{r_{\text{comp}} \cdot B_{\text{link}}^{\text{eff}}} + \tau_{\text{dec}}\right) \cdot L$$

#### 第二步：建立因果 Prefill 重算延迟模型

设目标 GPU 组的有效 Prefill 算力为 $F_{\text{eff}}$（单位 $\text{FLOP/s}$，已计入实际 MFU 利用率），模型非嵌入参数量为 $N_{\text{params}}$，隐藏层维度为 $d_{\text{model}}$。对长度为 $L$ 的前缀从头执行因果自回归前向包含两项核心浮点计算：

1. **线性投影与 FFN 层**（QKV 投影、Output 投影与 SwiGLU MLP）：标准矩阵乘对每个参数贡献 $2$ 次浮点运算（1 次乘 + 1 次加），$L$ 个 Token 共需 $2 N_{\text{params}} L\text{ FLOPs}$；
2. **因果 Self-Attention 层**（$QK^\top$ 与 $PV$）：每层完整 $QK^\top$ 矩阵乘需 $2 L^2 d_{\text{model}}\text{ FLOPs}$，因果下三角掩码使有效计算减半至 $L^2 d_{\text{model}}$；同理 $PV$ 加权求和亦占 $L^2 d_{\text{model}}$。汇总 $n_{\text{layers}}$ 层共需 $2 n_{\text{layers}} d_{\text{model}} L^2\text{ FLOPs}$。

据此，本地 GPU 现场重算耗时为：

$$T_{\text{recompute}}(L) = \underbrace{\frac{2 N_{\text{params}}}{F_{\text{eff}}}}_{c_{\text{lin}}} \cdot L + \underbrace{\frac{2 n_{\text{layers}} d_{\text{model}}}{F_{\text{eff}}}}_{c_{\text{quad}}} \cdot L^2$$

#### 第三步：导出临界带宽与交叉上下文长度

令 $T_{\text{fetch}}(L) < T_{\text{recompute}}(L)$，两边同除以 $L$ 即得到**分层上下文复用严格优于现场重算的充要条件**：

$$c_{\text{lin}} + c_{\text{quad}} \cdot L \;>\; \frac{t_0}{L} + \frac{m_{\text{KV}}}{r_{\text{comp}} \cdot B_{\text{link}}^{\text{eff}}} + \tau_{\text{dec}}$$

忽略微小固定开销 $t_0$，立即导出决定分层缓存架构生死的两项定量判据：

1. **全长度无条件胜出的临界带宽** $B_{\text{crit}}^{(0)}$（令 $L \to 0$ 且 $\tau_{\text{dec}} \approx 0$，即连线性重算项都慢于单 Token 传输）：

$$B_{\text{crit}}^{(0)} = \frac{m_{\text{KV}} \cdot F_{\text{eff}}}{2 N_{\text{params}} \cdot r_{\text{comp}}}$$

2. **链路带宽受限时的交叉上下文长度** $L^*$（当 $B_{\text{link}}^{\text{eff}} < B_{\text{crit}}^{(0)}$ 时，仅当命中前缀长度 $L > L^*$ 时拉取才反超重算）：

$$L^* = \max\!\left(0,\; \frac{\dfrac{m_{\text{KV}}}{r_{\text{comp}} \cdot B_{\text{link}}^{\text{eff}}} + \tau_{\text{dec}} - c_{\text{lin}}}{c_{\text{quad}}}\right)$$

### 1.3 五级物理互联介质横向对标

代入 **Llama-3-8B**（$N_{\text{params}} = 8 \times 10^9$，$n_{\text{layers}} = 32$，$d_{\text{model}} = 4096$，$m_{\text{KV}} = 131{,}072\text{ B}$）与单卡 H100 有效 Prefill 算力 $F_{\text{eff}} = 450\text{ TFLOP/s}$：

- 线性重算斜率：$c_{\text{lin}} = \dfrac{2 \times 8 \times 10^9}{450 \times 10^{12}} = 35.56\ \mu\text{s/token}$；
- 二次注意力斜率：$c_{\text{quad}} = \dfrac{2 \times 32 \times 4096}{450 \times 10^{12}} = 5.825 \times 10^{-4}\ \mu\text{s/token}^2$；
- 原生 BF16 无压缩临界带宽：$B_{\text{crit}}^{(0)} = \dfrac{131{,}072\text{ B}}{35.56 \times 10^{-6}\text{ s}} \approx 3.69\text{ GB/s}$。

若对比未采用 GQA 的传统 7B MHA 模型（$m_{\text{KV}} = 512\text{ KiB/token}$），其原生无压缩临界带宽则飙升至 $B_{\text{crit}}^{(0)} \approx 14.7\text{ GB/s}$。五级物理互联介质的交叉判定如下表所示：

| 存储 / 互联层级 | 典型有效带宽 $B_{\text{link}}^{\text{eff}}$ | 原生 BF16 ($r=1$) 单 Token 耗时 | 8B GQA ($B_{\text{crit}}^{(0)}=3.69\text{ GB/s}$) 判定 | 7B MHA ($B_{\text{crit}}^{(0)}=14.7\text{ GB/s}$) 判定 |
| :--- | :--- | :--- | :--- | :--- |
| **NVLink 4.0（机内卡间）** | $\sim 450\text{ GB/s}$ 双向 | $0.29\ \mu\text{s}$ | **绝对碾压重算**（快 $> 120\times$） | 绝对碾压重算（快 $> 30\times$） |
| **400Gb / 200Gb IB/RoCE RDMA** | $45 / 25\text{ GB/s}$ | $2.91 / 5.24\ \mu\text{s}$ | **全长度优于重算**（Mooncake 物理基石） | 全长度胜出（快 $1.7\times\text{–}3.1\times$） |
| **PCIe Gen5 x16（CPU DRAM）** | $\sim 50\text{ GB/s}$ | $2.62\ \mu\text{s}$ | **全长度优于重算**（快 $> 13\times$） | 全长度优于重算（快 $> 3\times$） |
| **PCIe Gen4 x16（如 L4 Host）** | $\sim 22\text{ GB/s}$ | $5.96\ \mu\text{s}$ | 全长度优于重算，但极易被碎片发射开销拖垮 | 优于重算，强依赖大块对齐传输 |
| **本地 NVMe SSD（顺序大块读）** | $\sim 7\text{ GB/s}$ | $18.7\ \mu\text{s}$ | 优于重算，但要求彻底消除随机小页碎片 | 需 $L > 180\text{K}$ 或压缩才能反超 |
| **16Gb / 10Gb 以太网或碎片化 SSD** | $2.0 / 1.25\text{ GB/s}$ | $65.5 / 104.9\ \mu\text{s}$ | **$L^* \approx 51.4\text{K} / 119.0\text{K}$**：短于此长度拉取更慢 | 远慢于重算，原生 BF16 基本不可用 |
| **10Gb 网络 + CacheGen ($r=4\times$)** | 等效 $5.0\text{ GB/s}$ | $26.2\ \mu\text{s}$ (+ 解压) | **只要 $\tau_{\text{dec}} < 9\ \mu\text{s}$，即实现 $L^* \to 0$ 全长度反超** | $L^*$ 从数十万大幅左移至可用区间 |

### 1.4 Lecture 09 三篇论文与公式三杠杆的精确对应

重新审视带宽交叉不等式 $c_{\text{lin}} + c_{\text{quad}} L > \frac{t_0}{L} + \frac{m_{\text{KV}}}{r_{\text{comp}} B_{\text{link}}^{\text{eff}}} + \tau_{\text{dec}}$，Lecture 09 的三篇论文恰好在三个正交层次上各自撬动一根核心优化杠杆：

| 论文与出处 | 架构层次 | 撬动的物理杠杆 | 核心解决的系统瓶颈 | 关键实测收益 |
| :--- | :--- | :--- | :--- | :--- |
| **Mooncake**（[`arXiv:2407.00079`](https://arxiv.org/abs/2407.00079)，USENIX FAST '25 最佳论文） | **集群级**分离式架构 | 拉升集群级 $B_{\text{link}}$（零拷贝 RDMA 织网）并全局统筹容量与过载 | 单机 HBM 容量墙、P/D 阶段干扰、热点前缀倾斜、高过载下 Goodput 崩塌 | 仿真环境 Goodput 最高提升 **525%**；Kimi 生产环境多承载 **75%** 请求 |
| **CacheGen**（[`arXiv:2310.07240`](https://arxiv.org/abs/2310.07240)，ACM SIGCOMM '24） | **网络传输级**压缩流协议 | 放大压缩比 $r_{\text{comp}}$（$3.5\times\text{–}4.3\times$）并控制 $\tau_{\text{dec}}$ | 通用低速/波动网络下原生 KV 传输慢于本地重算 | KV 传输体积缩减 **$3.5\times\text{–}4.3\times$**；上下文获取与处理总延迟降低 **$3.2\times\text{–}3.7\times$** |
| **Strata**（[`arXiv:2508.18572`](https://arxiv.org/abs/2508.18572)，2025，SGLang 生产实践） | **单机分层 I/O 级**引擎 | 压低固定发射税 $t_0$ 并把 $B_{\text{link}}^{\text{eff}}$ 恢复至物理极限 | Paged KV 布局导致的 PCIe/SSD 极端碎片化（Loading-Bound）与延迟命中停顿 | 相比 vLLM+LMCache TTFT 降低最高 **$5\times$**；相比 TensorRT-LLM 加速 **$3.75\times$** |

---

## 2. 必读论文一：Mooncake——以 KVCache 为中心的分离式架构

**论文信息**：Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu（Moonshot AI / Kimi & 清华大学），*Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*，USENIX FAST 2025 最佳论文，[`arXiv:2407.00079`](https://arxiv.org/abs/2407.00079)。

### 2.1 Kimi 生产级长上下文工作负载剖析

Mooncake 并非面向理想化短文本基准的实验室原型，而是直接衍生自 Moonshot AI 旗下超长上下文服务 **Kimi** 的真实生产集群观测。其工作负载暴露出四项倒逼底层架构彻底重构的硬特征：

1. **极端的输入/输出长度非对称性与高前缀复用**：用户频繁上传数十万字 PDF、完整代码库或开启数十轮深度对话，输入长度 $L_{\text{in}}$ 常达数万至数十万 Tokens，远大于单轮输出长度 $L_{\text{out}}$。同一文档前缀与历史会话上下文在时间窗口内被反复引用，具备极高的潜在 KV 复用收益。
2. **严格的双向 SLO 与有效吞吐（Goodput）定义**：在线服务必须同时满足**首字延迟**（TTFT, Time-To-First-Token）与**字间生成延迟**（TBT, Time-Between-Tokens）双约束。一旦任一指标越界，该请求对集群有效吞吐（Goodput）的贡献即归零。
3. **计算节点内大量闲置的非 GPU 硬件资产**：标准 8 卡 GPU 推理服务器（如 8×H800 / H100 节点）除了昂贵的 HBM 外，普遍标配 **TB 级 CPU DRAM**、大容量高速 **NVMe SSD** 以及 **200/400 Gbps RDMA 网卡**。在传统以 GPU 计算为中心的架构中，这些 CPU 内存、本地磁盘与网卡带宽长期处于严重低利用状态（Underutilized）。
4. **高过载场景下的 Goodput 崩塌与前缀热点倾斜**：传统学术文献常默认“集群能够且必须处理全部到达请求”，但真实生产流量存在剧烈突发尖峰（Burstiness）与显著前缀热度倾斜（Skew）。在无保护的先来先服务（FIFO）排队模型下，一旦到达率突破集群 SLO 承载极限，队列长度无限膨胀，所有请求在耗尽 GPU Prefill 算力后全部因 TTFT 超时作废，导致集群 Goodput 骤降至零。

### 2.2 以 KVCache 为中心的分离式集群架构

Mooncake 颠覆了“每个计算实例独立维护本地缓存”的旧范式，将全集群分散的 CPU DRAM、NVMe SSD 与 RDMA 互联抽象为统一的**全局分布式 KVCache 存储池**，并在其上部署物理分离的 Prefill 与 Decode 计算平面：

```text
                       ┌────────────────────────────────────────────────────────┐
                       │                 Conductor（全局调度大脑）                 │
                       │  • 全局 KV Block 位置元数据表（Prefix Hash -> Node/Tier） │
                       │  • 实时队列深度、硬件负载与 TTFT / TBT 预测器            │
                       │  • Overload-Aware 路由 + 热点异步复制触发器              │
                       │  • Prediction-based Early Rejection（入口早期拒绝）     │
                       └───────────┬───────────────────────────────┬────────────┘
                                   │ 控制面协同调度决策              │
                 ┌─────────────────▼───────────┐     ┌─────────────▼─────────────────┐
                 │      Prefill 节点池 (P)      │     │       Decode 节点池 (D)        │
                 │  • 超长 Prompt: CPP 分块流水 │     │  • 专注 Memory-Bandwidth-Bound │
                 │  • 第 l 层算完即刻异步流式发 │     │  • 保障平滑 TBT，免受长 P 阻塞 │
                 │    Layer-wise Prefill Xfer ─┼─────┼─> 异步接收 KV 并无缝切入 Decode │
                 └──────────────▲──────────────┘     └───────────────▲───────────────┘
                                │ 零拷贝 RDMA Direct (IB / RoCEv2)     │
                 ┌──────────────▼────────────────────────────────────▼───────────────┐
                 │         Mooncake Transfer Engine（Messenger · 零拷贝数据面）       │
                 └──────────────▲────────────────────────────────────▲───────────────┘
                                │                                    │
       ┌────────────────────────┴────────────────────────────────────┴────────────────────────┐
       │                 全局分布式 KVCache 存储池（Mooncake Store · 定长 Block 寻址）          │
       │  [ Node 1 CPU DRAM + SSD ]   [ Node 2 CPU DRAM + SSD ]   ...  [ Node N CPU DRAM + SSD ] │
       │           （聚合全集群 GPU 节点闲置的 TB 级主机内存、NVMe SSD 与 RDMA 网卡带宽）          │
       └──────────────────────────────────────────────────────────────────────────────────────┘
```

数据面的两大底层基石为：

1. **Mooncake Store（全局分布式 KVCache 存储池）**：
   - 将集群内所有 Prefill 与 Decode 服务器上闲置的 **CPU DRAM** 与 **NVMe SSD** 统一池化，形成远大于 HBM 容量的分级虚拟 KV 存储层（将单机数十 GiB 扩展至集群数十 TB 级）。
   - KV Cache 按固定 Token 长度切分为定长 **KV Blocks**，通过内容前缀哈希（Prefix Hash）进行全局寻址与去重；当某节点本地 DRAM 接近上限时，按 LRU 策略将冷 Block 降级至本地 SSD 或释放，无需阻塞任何 GPU 计算线程。
2. **Mooncake Transfer Engine（Messenger，零拷贝 RDMA 数据面）**：
   - 传统基于 TCP 或通用集合通信库（NCCL）的方案要么面临 CPU 协议栈拷贝瓶颈，要么受限于强同步通信域无法应对推理节点动态扩缩与异构存储介质。
   - Transfer Engine 直接封装底层 **GPUDirect RDMA**（InfiniBand / RoCEv2）与多网卡条带化传输，支持全集群任意节点的 GPU HBM、Host DRAM 与 NVMe SSD 之间高并发、非阻塞、零拷贝点对点（P2P）异步读写，将跨机 KV 拉取带宽推升至 $25\text{–}50\text{ GB/s}$ 量级，从物理上越过临界带宽 $B_{\text{crit}}^{(0)}$。

### 2.3 Prefill 侧超长上下文优化：CPP 与逐层异步传输

针对超长上下文（$128\text{K+}$ Tokens）的 TTFT 瓶颈，Mooncake 在分离式 Prefill 池内部实施了两项紧密耦合的执行优化：

#### 1. 分块流水并行（Chunked Pipeline Parallelism, CPP）

对于普通长度 Prompt，单组节点内张量并行（TP）即可在 TTFT SLO 内完成计算。然而，当单条 Prompt 长达 $128\text{K}$ 甚至更长时，单节点的显存容量或单节点算力无法在 TTFT 预算内消化。若简单将 TP 扩展跨越物理节点（如跨 2–4 台机器做 TP=16/32），每层必须执行两次跨节点 `AllReduce`，昂贵的同步通信延迟会严重吞噬多机算力收益。

Mooncake 引入 **CPP**（Chunked Pipeline Parallelism）：将超长序列沿时间维切分为多个连续分块（Chunks），并在多个跨节点流水线阶段（Pipeline Stages）间形成紧凑流水线执行。由于跨节点通信仅发生在流水线阶段边界的点对点激活传输（体积极小且可与分块计算高度重叠），CPP 既规避了跨机 `AllReduce` 通信税，又显著降低了单机激活显存峰值与超长输入 TTFT。

#### 2. 逐层异步预填充传输（Layer-wise Prefill Transfer）

在朴素 PD 分离实现中，Prefill 节点必须等待全部 $n_{\text{layers}}$ 层计算结束后，再将整份 KV Cache 一次性打包发送到 Decode 节点，导致网络传输耗时 $T_{\text{P}\to\text{D}}$ 完整串联叠加在 TTFT 上。

Mooncake 充分利用 Transformer 前向传播的逐层因果结构：**第 $l$ 层的 Prefill 计算一旦产出该层的 K/V 张量，Transfer Engine 立即在独立异步流上通过 RDMA 将第 $l$ 层 KV 推送至目标 Decode 节点，而 GPU 同步无缝推进第 $l+1$ 层的计算**。设单层 Prefill 计算耗时为 $t_l^{\text{comp}}$，单层 RDMA 传输耗时为 $t_l^{\text{xfer}}$，则未被计算隐藏的暴露传输延迟压缩至：

$$T_{\text{P}\to\text{D}}^{\text{unhidden}} = \sum_{l=1}^{n_{\text{layers}}-1} \max\!\left(0,\; t_l^{\text{xfer}} - t_{l+1}^{\text{comp}}\right) + t_{n_{\text{layers}}}^{\text{xfer}}$$

在 200/400 Gbps RDMA 环境下，绝大多数层的 $t_l^{\text{xfer}} \le t_{l+1}^{\text{comp}}$，从而前 $n_{\text{layers}} - 1$ 层的 P $\to$ D 传输延迟被几乎完全隐藏，端到端关键路径上仅暴露最后一层极短的传输尾部。

### 2.4 全局大脑 Conductor：联合路由、热点复制与早期拒绝

**Conductor** 是 Mooncake 的全局控制面调度器，实时维护两张全局视图：（1）全集群 KV Block 前缀哈希到物理节点与存储层级（HBM / DRAM / SSD）的映射索引；（2）各 Prefill 实例与 Decode 实例的实时排队深度、活跃 Batch 与显存水位。

#### 机制一：前缀命中与负载均衡的联合路由（Overload-Aware Routing）

前缀缓存系统面临经典的**局部性—负载均衡悖论**：如果一味把请求发往本地前缀命中率最高的 Prefill 节点，热门知识库文档或高频系统提示词会把海量请求灌入少数几个节点，造成严重排队与 TTFT 违约；反之，如果盲目采用轮询或最短队列调度，又会白白浪费已算好的 KV Cache。

对新到达的长度为 $L$ 的请求 $r$，Conductor 针对每个候选 Prefill 实例 $p \in \mathcal{P}$，将其前缀精确拆分为三段：
- 本机已有缓存长度 $L_{\text{loc}}(p)$（零跨机拉取）；
- 需从集群其他节点 DRAM/SSD 通过 RDMA 拉取的远端命中长度 $L_{\text{rem}}(p)$；
- 全集群均未命中的增量计算长度 $L_{\text{miss}}(p) = L - L_{\text{loc}}(p) - L_{\text{rem}}(p)$。

Conductor 显式估算将请求 $r$ 调度至实例 $p$ 时的端到端预期首字延迟：

$$\widehat{\text{TTFT}}(r, p) = T_{\text{queue}}(p) + T_{\text{RDMA}}^{\text{unhidden}}\!\big(L_{\text{rem}}(p)\big) + T_{\text{prefill}}\!\big(L_{\text{miss}}(p),\, L\big) + T_{\text{P}\to\text{D}}^{\text{unhidden}}(L)$$

并联合选出满足双向 SLO 约束的最优 `(Prefill 实例, Decode 实例)` 组合：

$$(p^*, d^*) = \arg\min_{(p, d) \in \mathcal{P} \times \mathcal{D}} \widehat{\text{TTFT}}(r, p) \quad \text{s.t.} \quad \widehat{\text{TTFT}}(r, p) \le \text{SLO}_{\text{TTFT}},\;\; \widehat{\text{TBT}}(d) \le \text{SLO}_{\text{TBT}}$$

**热点前缀后台异步复制**（Asynchronous Hot-Prefix Replication）：当某条热门前缀触发局部节点队列拉长时，Conductor 会立即将新请求分流至低负载节点 $p'$ 通过 RDMA 拉取远端 KV；一旦拉取完成，这些热块即驻留于 $p'$ 的本地 DRAM 并注册回全局索引表（同时 Conductor 亦可主动触发后台副本扩散）。热点在极短时间内自动散播到多台节点，既打散了队列拥塞，又不阻塞任何前台推理请求。

#### 机制二：基于预测的早期拒绝策略（Prediction-based Early Rejection）

从排队论视角看，当突发到达率 $\lambda$ 超过集群在 SLO 约束下的稳态最大服务能力 $\mu_{\text{SLO}}$ 时，无拒绝保护的队列必然陷入正反馈崩塌：排队延迟 $W_q \to \infty$，每个请求都在吃掉大量 GPU Prefill 算力后以超时告终，导致系统陷入“GPU 100% 满载、有效 Goodput 趋近于 0”的灾难性雪崩。

Mooncake 在入口准入层引入**基于预测的早期拒绝**（Prediction-based Early Rejection）：

```text
Algorithm: Mooncake Conductor Admission & Overload-Aware Scheduling
──────────────────────────────────────────────────────────────────────────
Input:  新到达请求 r (长度 L), Prefill 池 P, Decode 池 D, 约束 (SLO_TTFT, SLO_TBT)
Output: 路由对 (p*, d*) 或 Early Reject

1. 查询全局 KV 块索引，获取请求 r 的最长全集群匹配前缀及其副本分布位置。
2. 对每个候选 Prefill 实例 p ∈ P：
     计算本机命中 L_loc(p)、远端 RDMA 拉取 L_rem(p) 与未命中增量 L_miss(p);
     基于滑动窗口负载预测器估算排队耗时 T_queue(p) 与总预期延迟 TTFT_hat(r, p)。
3. 筛选满足 TTFT_hat(r, p) <= SLO_TTFT 的可行 Prefill 集合 P_feas;
   筛选满足 TBT_hat(d) <= SLO_TBT 且 KV 显存余裕充足的可行 Decode 集合 D_feas。
4. 若 P_feas = ∅ 或 D_feas = ∅：
     触发 Early Rejection（在消耗任何 GPU Prefill 算力前直接拒绝请求 r），
     并更新自适应负载预测器中的过载窗口状态；返回 REJECT。
5. 选择使 TTFT_hat(r, p) 最小（兼顾副本热度与带宽均衡）的 p* ∈ P_feas 与 d* ∈ D_feas：
     若 p* 需远端拉取且该前缀访问频次超过热点阈值，标记在 p* 本地 DRAM 保留副本。
6. 下发异步 RDMA 拉取 + CPP Prefill + 逐层 P->D 流式传输任务；返回 (p*, d*)。
```

**平滑抑制拒绝率震荡**：由于超长 Prefill 耗时可达数百毫秒乃至数秒，且真实负载具有突发性，若直接基于瞬时队列长度做硬阈值二值拒绝，系统极易陷入“刚放行一批请求导致瞬时过载 $\to$ 随后全部拒绝 $\to$ 队列骤空 $\to$ 再次超额放行”的锯齿形控制震荡。Mooncake 引入基于历史时间窗口的**预测性负载平滑反馈机制**，提前感知 Prefill/Decode 池在未来时间窗内的负载曲线，平稳调节准入率，将有效到达率稳定钳制在 $\lambda_{\text{admit}} \le \mu_{\text{SLO}}$ 的最大 Goodput 工作点上。

### 2.5 实验评估与架构边界

- **仿真评测（严格 SLO 约束）**：相较于仅采用局部缓存、无 PD 分离或无早期拒绝的基线架构，Mooncake 在长上下文与高过载场景下实现了最高 **+525% 的有效吞吐（Goodput）提升**。
- **Kimi 真实生产集群**：全面上线 Mooncake 后，在同等 GPU 硬件与 SLO 指标下，Kimi 生产集群能够多处理 **+75% 的真实用户请求**，并大幅削减了突发流量高峰期的尾延迟违约。
- **物理前提与局限**：Mooncake 的零拷贝远端拉取强依赖数据中心内部的高速无损 RDMA 织网（200/400 Gbps InfiniBand 或 RoCEv2）。一旦脱离此类专用集群环境——例如面对 10–25 Gbps 常规以太网、多租户公有云跨机架存储或对象存储（S3 / OSS）——传输未压缩 BF16 KV Cache 就会跌破第 1.3 节推导的临界带宽 $B_{\text{crit}}^{(0)}$，这直接引出了必读论文二 **CacheGen**。

---

## 3. 必读论文二：CacheGen——面向带宽受限网络的 KV Cache 压缩与流式传输

**论文信息**：Yuhan Liu, Hanchen Li, Yihua Cheng, Siddhant Ray, Yuyang Huang, Qizheng Zhang, Kuntai Du, Jiayi Yao, Shan Lu, Ganesh Ananthanarayanan, Michael Maire, Henry Hoffmann, Ari Holtzman, Junchen Jiang（芝加哥大学等），*CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving*，ACM SIGCOMM 2024，[`arXiv:2310.07240`](https://arxiv.org/abs/2310.07240)。

### 3.1 问题动机：当没有 400 Gbps RDMA 时，为何通用压缩与统一量化失效？

当推理集群无法依托专有 200/400 Gbps 无损 RDMA，而是通过通用 $10\text{–}100\text{ Gbps}$ 以太网、跨机架共享存储或对象存储加载预计算的上下文 KV Cache 时，网络可用带宽不仅远低于 $B_{\text{crit}}^{(0)}$，而且会随共享租户流量实时剧烈波动。若要跨越第 1.2 节导出的带宽门槛，必须大幅拉升压缩比 $r_{\text{comp}}$，同时保证 GPU 端解压耗时 $\tau_{\text{dec}}$ 足够低且不损伤模型推理质量。

传统两类直观思路在 KV Cache 上均遭遇瓶颈：

1. **通用无损字节压缩（LZ4 / Zstd / Gzip）彻底失效**：BF16/FP16 浮点数的低位尾数（Mantissa）呈现出高度伪随机的高熵比特分布，字节级字典压缩算法无法捕捉浮点数值的近似连续性，实测压缩率通常**不足 $1.2\times$**，且 CPU 端压缩/解压吞吐远低于 GPU 推理需求。
2. **统一低比特量化（Uniform INT8 / FP8）压缩上限不足且质量脆弱**：统一的 8-bit 量化理论极限仅为 $2\times$ 压缩，在 $10\text{ Gbps}$ 链路上仍不足以反超重算；若粗暴将所有层的 Key 与 Value 统一压至 4-bit 或更低，长上下文“大海捞针”细节检索与推理准确率会迅速崩溃。

### 3.2 三项实证洞察与三阶段领域专用张量编码器

CacheGen 打破了将 KV Cache 当作不透明二进制块的传统做法，将其建模为一种类似高清视频流的**可分层压缩、带宽自适应的领域专用张量比特流**。其编码管道精确利用了真实 LLM KV Cache 分布的三项统计规律：

```text
原始 FP16/BF16 KV 张量 [n_layers, L, n_heads, d_head]
  │
  ▼  阶段 1：锚点差分编码（Anchor-Token Delta Encoding）
  │  • 每隔 S_anc 个 Token 选一个锚点 a(t) 保留完整参考值
  │  • 非锚点 Token 仅编码同层同通道残差 ΔK_{l,t} = K_{l,t} - K_{l,a(t)}
  │  • 利用相邻序列强相关性 ρ，显著收窄数值方差：Var(Δ) = 2σ²(1 - ρ)
  ▼
  │  阶段 2：分层自适应量化（Layer-wise Adaptive Quantization）
  │  • 浅层（Early Layers）误差经后续多层非线性 Attention 放大 -> 分配更多量化分箱/比特
  │  • 深层（Deeper Layers）高度鲁棒 -> 分配更少分箱/比特；且区分 Key 与 Value 敏感度
  │  • 输出高度向 0 聚集的离散整型符号 Z_l = Q_l(Δ)
  ▼
  │  阶段 3：GPU 并行算术编码（GPU-Parallel Arithmetic Coding, AC）
  │  • 统计各层/通道经验概率分布 CDF，捕获符号尖峰偏态分布
  │  • 自定义 CUDA 并行算术编解码内核逼近香农熵极限 H(Z_l)
  ▼
紧凑比特流（体积缩减 3.5×–4.3×，支持按 Chunk 流式传输与 GPU 并行快速解码）
```

#### 阶段一：Token 序列局部相关性与锚点差分编码

实证剖析表明，在同一 Transformer 层、同一注意力头的同一特征通道上，相邻位置的 Key 向量与 Value 向量呈现出强烈的序列平滑性与正相关性（即相邻 Token 间的差值幅值远小于原始张量自身的绝对幅值）。

CacheGen 将长度为 $L$ 的上下文按 Chunk 切分，并在每个 Chunk 内每隔固定步长 $S_{\text{anc}}$（例如每 $10$ 个 Token）选取一个**锚点 Token**（Anchor Token）保留完整精度参考向量；对于其余非锚点 Token $t$，仅计算并编码其相对于最近前置锚点 $a(t)$ 的残差：

$$\Delta \mathbf{K}_{l,t} = \mathbf{K}_{l,t} - \mathbf{K}_{l,a(t)}, \qquad \Delta \mathbf{V}_{l,t} = \mathbf{V}_{l,t} - \mathbf{V}_{l,a(t)}$$

设原始特征通道的平稳方差为 $\sigma^2$，位置 $t$ 与其锚点 $a(t)$ 的相关系数为 $\rho \in (0, 1)$，则残差向量的方差为：

$$\text{Var}\!\left(\Delta \mathbf{K}_{l,t}\right) = \text{Var}\!\left(\mathbf{K}_{l,t}\right) + \text{Var}\!\left(\mathbf{K}_{l,a(t)}\right) - 2\,\text{Cov}\!\left(\mathbf{K}_{l,t}, \mathbf{K}_{l,a(t)}\right) = 2\sigma^2 (1 - \rho)$$

当通道相关性 $\rho > 0.5$ 时，残差方差严格小于原始方差，动态范围剧烈向 $0$ 收敛。锚点步长 $S_{\text{anc}}$ 存在明确的工程权衡：$S_{\text{anc}}$ 过小会使未压缩的锚点占比过高（增加基线体积）；$S_{\text{anc}}$ 过大则会拉远 $t$ 与 $a(t)$ 的距离，导致相关系数 $\rho$ 衰减、残差幅值反弹。

#### 阶段二：层级与 K/V 敏感度非对称性与分层自适应量化

CacheGen 对不同网络层注入受控量化噪声并评估困惑度（Perplexity）与下游问答准确率，发现两项显著的非对称敏感规律：

1. **浅层高度敏感、深层高度鲁棒**：越靠近输入端的浅层（如第 $0$–$10$ 层），其 KV 量化误差 $\epsilon_l$ 会经由后续 $n_{\text{layers}} - l$ 层的非线性 Softmax 注意力权重与残差连接逐层耦合放大，引发输出分布剧烈漂移；而靠近输出端的深层仅影响极少数剩余层，对粗糙量化高度容忍。
2. **Key 与 Value 的非对称敏感性**：Key 张量直接参与缩放点积并进入指数函数 $\text{softmax}(QK^\top / \sqrt{d_h})$，微小扰动可能翻转最高注意力权重所指向的关键历史 Token；Value 张量仅参与线性加权求和，误差表现为温和的线性平滑。

因此，CacheGen **摒弃全模型统一位宽**，采用**分层自适应标量量化**：为第 $l$ 层的 K/V 分别配置差异化的量化分箱步长 $q_l^K, q_l^V$（浅层细密分箱、等效更多比特；深层粗糙分箱、等效极少比特），在极低平均比特率下守住模型生成质量：

$$Z_{l,t} = \mathcal{Q}_l\!\left(\Delta_{l,t}\right) = \text{round}\!\left(\frac{\Delta_{l,t}}{q_l}\right)$$

#### 阶段三：尖峰符号分布与 GPU 并行算术编码（Arithmetic Coding）

经过“锚点差分 + 分层量化”两步变换后，离散整数符号 $Z_l$ 的经验概率质量函数 $p_l(z)$ 呈现出极端尖峰的长尾形态——绝大部分元素高度集中于 $0$ 或 $\pm 1$，仅有极少数离群值落在大整数区间。若仍使用定长比特打包存储，大量高位零填充会造成显著编码冗余。

CacheGen 针对各层及特征通道统计经验累积分布函数（CDF 表），并在 GPU 上实现高度并行的 **CUDA 算术编解码内核**（将独立通道与 Chunk 块映射到海量并行线程块上并发编码/解码）。算术编码可将每元素平均比特数逼近香农信息熵下界：

$$H(Z_l) = -\sum_{z \in \mathcal{Z}_l} p_l(z) \log_2 p_l(z) \quad (\text{bits/element})$$

由此得到全模型端到端压缩倍率的精确解析表达（其中原生精度 $b_{\text{raw}} = 16\text{ bits}$，$\epsilon_{\text{AC}} \approx 0.05\text{–}0.15\text{ bits}$ 为分块算术编码边界与 CDF 元数据开销）：

$$r_{\text{comp}} = \frac{16}{\dfrac{1}{n_{\text{layers}}}\sum_{l=1}^{n_{\text{layers}}} \Big(H(Z_l) + \epsilon_{\text{AC}}\Big)} \;\approx\; 3.5\times\text{–}4.3\times$$

下面用一段紧凑的 PyTorch 参考代码展示 CacheGen 编码前端（锚点差分 + 分层自适应量化 + 经验香农熵与理论压缩比核算）的核心张量变换逻辑：

```python
import math
import torch

def cachegen_encode_frontend(
    kv_tensor: torch.Tensor,          # shape: [num_layers, seq_len, num_heads, head_dim], fp16/bf16
    anchor_stride: int = 10,          # 每隔 S_anc 个 token 设置一个锚点
    layer_bins: list[int] | None = None,  # 各层量化分箱数（浅层多、深层少）
) -> tuple[torch.Tensor, list[torch.Tensor], float]:
    """演示 CacheGen 阶段 1（锚点差分）与阶段 2（分层非对称量化）及熵压缩比估算。"""
    num_layers, seq_len, num_heads, head_dim = kv_tensor.shape
    if layer_bins is None:
        # 示例分层策略：前 1/3 浅层细粒度，中层中等，深层粗粒度
        layer_bins = [
            32 if l < num_layers // 3 else (16 if l < 2 * num_layers // 3 else 8)
            for l in range(num_layers)
        ]

    # 1. 构造每个 token 对应的前置锚点索引 a(t) = (t // S_anc) * S_anc
    pos = torch.arange(seq_len, device=kv_tensor.device)
    anchor_idx = (pos // anchor_stride) * anchor_stride
    anchors = kv_tensor[:, ::anchor_stride].clone()

    # 2. 计算非锚点相对前置锚点的残差张量 Δ = X_t - X_{a(t)}
    delta = (kv_tensor - kv_tensor[:, anchor_idx]).float()

    quantized_layers: list[torch.Tensor] = []
    total_bits = 0.0
    total_elems = num_layers * seq_len * num_heads * head_dim

    # 3. 逐层自适应量化并计算离散符号的香农熵下界
    for l in range(num_layers):
        bins = layer_bins[l]
        half = bins // 2
        d_l = delta[l]
        # 按层最大绝对值确定对称量化步长 q_l
        scale = d_l.abs().max().clamp_min(1e-6) / half
        q_sym = torch.clamp(torch.round(d_l / scale), -half, half).to(torch.int16)
        quantized_layers.append(q_sym)

        # 统计该层符号经验概率分布并计算信息熵 H(Z_l)
        shifted = (q_sym + half).to(torch.int64).reshape(-1)
        counts = torch.bincount(shifted, minlength=bins + 1).float()
        probs = counts[counts > 0] / shifted.numel()
        entropy_bits = float(-(probs * torch.log2(probs)).sum().item())
        total_bits += entropy_bits * shifted.numel()

    # 计入锚点原始存储开销（FP16 每元素 16 bits）与熵编码极小元数据开销
    anchor_bits = anchors.numel() * 16.0
    avg_bits_per_elem = (total_bits + anchor_bits) / total_elems + 0.10
    est_compression_ratio = 16.0 / avg_bits_per_elem
    return anchors, quantized_layers, est_compression_ratio
```

### 3.3 类 ABR 的带宽自适应流式控制器

现实云网络带宽并非恒定常量，而是随交叉流量与共享链路竞争动态波动。受高清视频流传输中**自适应码率**（ABR, Adaptive Bitrate Streaming）的启发，CacheGen 在运行期引入了**带宽自适应流式控制器**：

1. **多档位离线预编码**：对于高频复用的长上下文（如 RAG 知识库文档或长系统提示词），CacheGen 将其沿序列切分为 $C$ 个顺序 Chunks，并为每个 Chunk 预先编码生成 $M$ 个不同压缩强度/保真度档位 $\{q_1, q_2, \dots, q_M\}$ 的比特流版本（$q_1$ 保真度最高、体积最大；$q_M$ 压缩率最高、体积最小）。
2. **动态档位切换与无缝回退重算**（Adaptive Switching & Recompute Fallback）：在按序向推理 GPU 流式拉取第 $c = 1, \dots, C$ 个 Chunk 的过程中，控制器持续监测实时有效吞吐 $\hat{B}_c$ 与剩余延迟预算，在动作空间 $a_c \in \{\text{Fetch}(q_1), \dots, \text{Fetch}(q_M), \text{Recompute}\}$ 上求解受时间预算约束的质量最大化问题：

$$\max_{\{a_c\}_{c=1}^C} \sum_{c=1}^C \text{Quality}(c, a_c) \quad \text{s.t.} \quad \sum_{c=1}^C T\!\left(c, a_c, \hat{B}_c\right) \le T_{\text{SLO}}$$

- **带宽充裕时**：拉取低压缩、高保真档位 $q_1$，保住最高响应质量；
- **网络拥塞带宽下滑时**：为后续尚未下载的 Chunks 动态降级至高压缩档位（如 $q_M$），确保总上下文加载延迟不击穿 SLO；
- **带宽跌破重算交叉线时**：即使最高压缩档位的传输 + 解压耗时仍慢于 GPU 现场重算，控制器果断放弃拉取该 Chunk 的 KV 比特流，改为传输体积几乎为零的**原始 Token IDs**，交由本地 GPU 现场执行增量重算（与先前已解压就绪的 Chunks 无缝拼接）。
- **流式流水重叠**：网络线程接收第 $c+1$ 个 Chunk 压缩比特流的同时，GPU 算术解码内核并行解压第 $c$ 个 Chunk，大幅压缩端到端加载墙钟时间。

### 3.4 实验评估与工程适用边界

在 Llama-2（7B / 13B / 70B）、Mistral 与 LongChat 等模型以及 LongBench、NarrativeQA 等真实长上下文数据集上的系统评测表明，相比传输未压缩 KV Cache 的基准复用系统：

- **传输体积压缩**：KV Cache 网络传输字节量缩减 **$3.5\times\text{–}4.3\times$**；
- **端到端延迟加速**：获取并处理长上下文的总延迟（Fetching + Processing Delay）降低 **$3.2\times\text{–}3.7\times$**；
- **精度近乎无损**：在困惑度（PPL）、F1 与准确率指标上对回复质量的影响可忽略不计（Negligible Impact）。

在生产架构选型中，必须清醒认识 CacheGen 的**两条适用边界**：

1. **编码开销摊销前提**：尽管 GPU 算术解码速度极快，但离线多档位编码仍需一定计算与存储成本。因此 CacheGen 最适用于“**一次编码、高频复用**”的共享上下文资产（如企业 RAG 文档库、高频长系统提示词、多轮长对话冷归档）；对于只消费一次的临时 P $\to$ D 中间态，直接通过高速互联传输更合算。
2. **高速互联的边际收益递减**：当集群配备 400 Gbps InfiniBand RDMA 或机内 NVLink 时，原生 BF16 传输耗时本身已缩减至数毫秒级，此时 GPU 端算术解码延迟 $\tau_{\text{dec}}$ 反成不可忽视的瓶颈，更适合直接使用 Mooncake 的零拷贝原生 RDMA 传输或轻量化 FP8 量化。

---

## 4. 选读论文：Strata——分层上下文缓存的 GPU 辅助 I/O 与缓存感知调度

**论文信息**：Zhiqiang Xie, Ziyi Xu, Mark Zhao, Yuwei An, Vikram Sharma Mailthody, Scott Mahlke, Christos Kozyrakis 等（Stanford / SGLang 团队），*Strata: Hierarchical Context Caching for Long Context Language Model Serving*，2025，[`arXiv:2508.18572`](https://arxiv.org/abs/2508.18572)。该系统已基于 **SGLang** 实现并部署于大规模生产环境。

### 4.1 被忽视的单机存储墙：为何分层缓存陷入“Loading-Bound”？

从第 1.3 节的理论带宽核算来看，单机内部的 PCIe Gen4/Gen5 总线（有效带宽 $22\text{–}50\text{ GB/s}$）与本地 NVMe SSD（顺序读带宽 $\sim 7\text{ GB/s}$）均已显著高于 8B/70B GQA 模型的临界带宽 $B_{\text{crit}}^{(0)} \approx 3.7\text{ GB/s}$。然而，现有工业级分层 KV 缓存方案（如 vLLM + LMCache、NVIDIA TensorRT-LLM 分层缓存）在长上下文多轮工作负载下，实测加载带宽往往只有理论值的零头，致使昂贵的 GPU Tensor Core 长时间空转等待数据，整个系统退化为“**加载受限**”（Loading-Bound）而非“**计算受限**”（Compute-Bound）。

Strata 剖析了导致这一现象的两道底层软件与调度断层：

#### 断层一：Paged KV 布局引发的极端 I/O 碎片化（Fragmented I/O）

为根除 GPU 显存内部碎片，现代推理引擎在 HBM 中将 KV Cache 切分为小粒度离散物理页（如 `page_size = 16` 或 `32` Tokens），且每一层（36–80 层）的 Key 与 Value 分别存储于独立张量中。当一条 $32\text{K}$ 上下文命中的上千个逻辑页在 GPU 物理页池中完全离散分布时，传统的 CPU 驱动加载路径被迫陷入两难死胡同：

- **路径 A（逐页逐层调用 `cudaMemcpyAsync`）**：以 80 层模型、$32\text{K}$ 上下文（`page_size = 32` 共 $1{,}024$ 页）为例，需发射多达 $1{,}024 \times 80 \times 2 = 163{,}840$ 次微小 PCIe DMA 事务（单次仅数十 KiB）。每次 CPU CUDA 驱动 API 提交耗时 $3\text{–}8\ \mu\text{s}$，控制面发射税彻底淹没实际传输耗时，PCIe 未决队列极浅，有效吞吐暴跌至硬件上限的 $10\%\text{–}30\%$；对 NVMe SSD 而言，海量随机小块读更会引发 IOPS 瓶颈与严重写放大。
- **路径 B（引入 CPU/GPU 中转 Staging Buffer）**：先由 CPU 多线程将离散页拼装到一块连续的 Pinned Staging Buffer，做一次大块 PCIe DMA 拷贝到 GPU 临时中转显存，再由 GPU 内核 Scatter 写入目标 Paged KV 槽位。这种做法虽然减少了 DMA 次数，却使**主机内存带宽与显存带宽消耗翻倍**，同时抢占宝贵的 CPU 算力（拖慢 Python 调度主循环）与稀缺的 GPU 显存。

#### 断层二：缓存无感知调度导致的延迟命中停顿（Delay Hits & GPU Stalls）

现有推理调度器大多隐式假定“前缀一旦命中即刻位于 HBM 就绪”，或在命中主机 DRAM / NVMe SSD 时同步停顿等待跨层晋升（Promote）完成再启动执行。当某长上下文请求触发耗时数十至数百毫秒的**延迟命中**（Delay Hit，即前缀已匹配但数据尚在低速存储回迁途中）时，若调度器不感知该异步 I/O 窗口，GPU 计算流水线就会白白暴露出巨大的空闲气泡。

### 4.2 核心创新一：存储布局解耦与 128B 粒度 GPU-Assisted I/O

Strata 打破了“主机 DRAM 与 SSD 必须镜像 GPU Paged 布局”的思维定式，从存储格式与数据搬运执行体两层彻底重构 H2D / D2H 数据通路：

```text
方案 A：传统 CPU 逐页逐层 cudaMemcpyAsync（碎片化发射灾难）
  [Host 离散页] ──(数万次微包 DMA 提交, 每次 3~8 μs CPU 驱动开销)──> [GPU Paged KV]
  结果：CPU 发射线程打满、PCIe 事务队列浅，实测带宽暴跌至理论值 10%–30%！

方案 B：CPU/GPU 双端 Staging Buffer 中转（带宽与显存双重浪费）
  [Host 离散页] ─(CPU memcpy Gather)─> [Pinned Staging] ─(大块 DMA)─> [GPU 中转池] ─(Scatter)─> [GPU Paged KV]
  结果：Host 内存与 GPU 显存带宽需求翻倍，额外占用 CPU 核与紧缺 HBM 空间！

方案 C：Strata 存储布局解耦 + 128B 粒度 GPU-Assisted I/O（榨干 PCIe 物理上限）
  [Host DRAM / SSD 连续大块存储] ═══(单次 Kernel Launch · 海量 GPU Warps 以 128B 粒度 Zero-Copy Gather)═══> [GPU Paged KV]
                                     ▲ 精准对齐 GPU L2 Cache Line (128 B) 与 PCIe TLP 有效载荷边界
                                     ▲ 零 Staging Buffer、零 CPU 拷贝、极深未决 PCIe 并发事务队列
```

两大协同设计要点为：

1. **存储布局解耦**（Memory Layout Decoupling）：
   - GPU HBM 维持面向零碎片动态分配与高效 FlashAttention / FlashInfer 访存的 **Paged KV 布局**；
   - Host DRAM 与 NVMe SSD 则完全解耦，采用面向高带宽顺序读写的**连续大块布局**（Contiguous / Large-Block Layout），将同一上下文块跨层或连续页的数据紧密组织在一起，使 NVMe SSD 顺序读取与主机内存访问稳定跑满硬件带宽上限。
2. **128B 粒度 GPU-Assisted I/O 内核**：
   - 彻底绕开 CPU 侧成千上万次的 `cudaMemcpyAsync` 调用，也不分配任何 Staging Buffer。
   - 引擎仅需发起**单次（或极少数次）定制 CUDA Gather/Scatter 内核启动**，利用 GPU 海量并行线程束（Warps）通过零拷贝映射锁页内存（Mapped Pinned Memory）或 GPUDirect 路径，在 **128 字节粒度**上直接跨 PCIe 总线从主机连续大块缓存中拉取数据，并依据请求的物理页表 `block_table` 一步离散写入 GPU 非连续的 Paged KV 物理槽位。
   - **128B 粒度的硬件微架构动因**：$128\text{ B}$ 既精准对齐 GPU L2 缓存行（Cache Line）宽度以保证合并访存（Coalesced Memory Access）不产生带宽浪费，又完美匹配高速 PCIe TLP（Transaction Layer Packet）有效载荷边界；加之 GPU 拥有远超 CPU DMA 引擎的**内存级并行度**（MLP），海量并发线程可以同时维持极深的未决 PCIe 读事务队列，从而在不消耗 CPU 拷贝算力与额外 HBM 的前提下将 PCIe 带宽压榨至硬件极限。

### 4.3 核心创新二：缓存感知请求调度（Cache-Aware Request Scheduling）

解决了物理总线带宽瓶颈后，Strata 在调度平面构建了**缓存感知请求调度器**以消除不可避免的跨层延迟停顿：

1. **多级命中全视图与联合代价建模**：调度器精细追踪每条请求在 GPU HBM、Host DRAM 与 NVMe SSD 三层缓存上的精确命中区间，联合建模其跨层 I/O 搬运时间与后续增量 Prefill 计算时间。
2. **延迟命中识别与互补任务重叠**（Delay-Hit Mitigation & Overlapping）：
   - 当某条长上下文请求命中 DRAM/SSD 触发异步回迁（Delay Hit）时，调度器不会原地阻塞等待其数据就绪，而是将其挂入异步预取队列，同时在当前 GPU 计算周期内主动挑选**计算密集、无需大额跨层 I/O 的互补任务**（例如短上下文 Prefill 或正在进行的活跃 Decode 批次）与之时间重叠执行；
   - **SM 资源隔离保护**：由于 GPU-Assisted I/O 内核本身需要占用少量流多处理器（SM）执行跨 PCIe 搬运，Strata 精细约束搬运内核所占用的 SM 数量与块并发度，防止 I/O 内核抢占计算流资源而劣化在线 Decode 请求的 TPOT 尾延迟。

### 4.4 生产级评测结果

在基于 **SGLang** 构建并经受大规模生产流量检验的评测中，Strata 取得了显著突破：

- 相比 **vLLM + LMCache**，在长上下文基准下实现了最高 **$5\times$ 的 TTFT 降低**；
- 相比 **NVIDIA TensorRT-LLM**，取得了最高 **$3.75\times$ 的端到端加速**；
- 面对无需触发跨层回迁的**短上下文请求，实现零性能退化**（Zero Degradation）。

---

## 5. 三大系统的设计空间全景对比与生产组合架构

将 Lecture 09 的三篇代表作与课程单卡实战基线 **MiniEngine HiCache** 置于同一坐标系下横向拆解，可以清晰界定各自的工程生态位：

| 对比维度 | Mooncake（FAST '25 最佳论文） | CacheGen（SIGCOMM '24） | Strata（2025, SGLang） | MiniEngine HiCache（M4 Track 1） |
| :--- | :--- | :--- | :--- | :--- |
| **核心作用范围** | 跨机 PD 分离大集群 | 跨低速/波动网络（端到端/跨机架/对象存储） | 单机 GPU HBM + Host DRAM + NVMe SSD | 单卡 L4 GPU HBM + Host Pinned DRAM |
| **主导解决的瓶颈** | 集群 HBM 容量墙、热点倾斜、高过载 Goodput 崩塌 | 通用网络带宽 $< B_{\text{crit}}^{(0)}$ 且动态波动 | Paged KV 导致 PCIe/SSD 严重 I/O 碎片与 Delay Hit 空转 | 多轮对话纯 GPU LRU 循环抖动悬崖 |
| **核心数据布局** | 定长全局前缀哈希 KV Block | 分 Chunk 多档位差分 + 分层量化 + 算术编码比特流 | Host/SSD 连续大块布局 $\leftrightarrow$ GPU Paged 布局解耦 | CPU/GPU 对称页布局 `(num_pages, page_size, H_kv, d_h)` |
| **关键数据面引擎** | Transfer Engine（零拷贝 GPUDirect RDMA） | CUDA 并行算术编解码内核 + ABR 流式控制器 | 128B 粒度 GPU-Assisted I/O Gather/Scatter 内核 | 独立 CUDA `copy_stream` + `pin_memory=True` + Event |
| **核心调度策略** | Conductor（缓存+负载联合选路、热点异步复制、Early Rejection） | 动态码率切换 + 极端拥塞回退重算 | Cache-Aware Scheduling（延迟命中与互补计算重叠） | `HiRadixTree` 两级 LRU（Demote / Promote + 路径加锁） |
| **精度特性** | 严格无损（原生精度） | 极轻量有损压缩（端到端质量几乎无损） | 严格无损（原生精度） | 严格无损（原生精度） |
| **最适生产场景** | 配备 200/400G RDMA 的万亿参数超长上下文集群（如 Kimi） | 通用以太网、跨区对象存储分发的高复用知识库/RAG | 任意配备大容量 DRAM/NVMe 的单机与集群推理节点 | 教学与轻量级单机分层前缀缓存原型验证 |

### 现代生产集群的“三位一体”正交组合

在 2025–2026 年的工业级超大规模推理基础设施（例如 SGLang HiCache + Strata 引擎底座 + Mooncake Transfer Engine / NVIDIA NIXL）中，三类技术并非互斥替代，而是呈现清晰的**正交分层组合**：

1. **节点内部（HBM $\leftrightarrow$ DRAM $\leftrightarrow$ NVMe SSD）**：采用 **Strata** 的布局解耦与 128B GPU-Assisted I/O 内核榨干单机 PCIe 与本地 SSD 带宽，并借助缓存感知调度隐藏延迟命中；
2. **集群内部（跨节点 PD 池与分布式存储池）**：采用 **Mooncake**（或 NVIDIA Dynamo + NIXL）将全集群闲置 DRAM/SSD 通过零拷贝 RDMA 连成全局 KV 池，并用 Conductor 实现热点异步复制、逐层流式 P $\to$ D 传输与高过载早期拒绝；
3. **跨数据中心 / 低速冷存储层（对象存储 S3/OSS、边缘协同）**：引入 **CacheGen** 风格的领域专用差分 + 分层量化 + 熵编码格式归档高频共享语料，在带宽波动或跌破临界线时自动切换压缩档位或回退重算。

---

## 6. 课程实验落地：CS349D-MiniEngine Milestone 4 Track 1（HiCache）源码级全解析

Lecture 09 的分层存储理论直接落地于课程核心编程实战 **CS349D-MiniEngine Milestone 4 Track 1（HiCache: Hierarchical KV Cache）**（详见 `upstream/miniengine/milestones/milestone4.md` 与 [Milestone 4 指南](../milestone4-advanced/)）。该赛道要求在 Milestone 3 的纯 GPU `RadixCache` 之上扩展出支持 **GPU HBM + CPU 锁页内存**的双层 `HiRadixTree`。

### 6.1 多轮对话工作集与纯 GPU LRU“循环抖动悬崖”的定量推导

在 Milestone 3 中，`miniengine/radix_cache.py` 将所有前缀节点完全存放在 GPU `KVMemoryPool` 中。当运行官方缓存压测脚本 `benchmark/bench_cache.py --workload multiturn` 时，系统并发驱动 $N_{\text{sessions}}$ 个独立会话（每个会话通过 `session_system_prompt(sid)` 持有独立系统提示以避免跨会话污染），每个会话顺序推进 $T$ 轮对话；第 $t$ 轮的 Prompt 嵌入了此前所有轮次的用户提问与模型回复，使单会话长度逐轮增长：

$$L(t) = L_0 + t \cdot \Delta L, \qquad M_{\text{sess}}(t) = L(t) \cdot m_{\text{KV}}$$

其中全系统活跃工作集为 $W(t) = N_{\text{sessions}} \cdot M_{\text{sess}}(t)$。由于多个并发会话交替发起请求，同一个会话在第 $t-1$ 轮与第 $t$ 轮之间的**栈复用距离**（Stack Reuse Distance）近似等于其余 $N_{\text{sessions}} - 1$ 个并发会话在此期间写入与访问的 KV 总量：

$$D(t) \approx (N_{\text{sessions}} - 1) \cdot M_{\text{sess}}(t)$$

设 GPU `KVMemoryPool` 的可用显存容量为 $M_{\text{HBM}}$。在纯 GPU LRU 驱逐策略下，逐轮前缀命中率 $h_{\text{GPU}}(t)$ 会发生剧烈的非线性相变——**循环抖动悬崖**（Cyclic Thrashing Cliff）：

$$h_{\text{GPU}}(t) \approx \begin{cases} \dfrac{L_{\text{prefix}}(t)}{L_{\text{prefix}}(t) + \Delta L_{\text{in}}} \approx 75\%\text{–}95\%, & \text{当 } W(t) \le M_{\text{HBM}} \\[14pt] \approx 0\% \text{（全量重算）}, & \text{当 } D(t) > M_{\text{HBM}} \end{cases}$$

**物理机理**：一旦 $D(t) > M_{\text{HBM}}$，在会话 $i$ 发出第 $t$ 轮请求之前，其余 $N_{\text{sessions}} - 1$ 个并发会话的新页分配已经沿着 LRU 链把会话 $i$ 第 $t-1$ 轮刚写入的叶节点全部逐出 GPU！于是会话 $i$ 命中失败、被迫从头重算，而其新写入的 KV 页又紧接着挤出下一个会话的历史页——全系统陷入周期性相互驱逐，逐轮命中率从早期轮次的 $\ge 70\%$ 骤跌至末轮的 $< 20\%$。

#### 官方课程硬件容量精确核算（`Qwen/Qwen3-8B` @ NVIDIA L4 24 GiB）

在官方 Milestone 4 启动配置下：

```bash
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
    --mem-fraction-static 0.85 --page-size 32 \
    --prefill-chunk-size 512 --cpu-cache-size-gb 32
```

- **可用 HBM 预算** $M_{\text{HBM}}$：单卡 NVIDIA L4 总显存 $24\text{ GiB}$，`--mem-fraction-static 0.85` 预留 $20.4\text{ GiB}$ 给静态张量；扣除 `Qwen/Qwen3-8B` BF16 权重（约 $16.4\text{ GiB}$）与运行时开销后，留给 `KVMemoryPool` 的显存预算仅约 $3.6\text{ GiB}$（$3{,}686.4\text{ MiB}$）。
- **页几何容量墙**：`Qwen/Qwen3-8B`（$n_{\text{layers}} = 36$，$n_{\text{kv\_heads}} = 8$，$d_{\text{head}} = 128$，BF16）单 Token 占 $144\text{ KiB}$；在 `--page-size 32` 下，每页占 $32 \times 144\text{ KiB} = 4.5\text{ MiB}$。因此 $3.6\text{ GiB}$ 池共切分为 $\lfloor 3{,}686.4 / 4.5 \rfloor = 819$ 页；再扣除 `KVMemoryPool.SCRATCH_PAGE = 0`（CUDA Graph 填充专用吸收页）后，实际可用仅 **$818$ 页（容量墙仅 $26{,}176$ Tokens）**。
- **叠加 CPU HiCache 后**：配置 `--cpu-cache-size-gb 32` 后，CPU 锁页池额外提供 $\lfloor 32{,}768 / 4.5 \rfloor = 7{,}281$ 页（约 $233{,}000$ Tokens），总缓存容量扩张近 **$10\times$**（达 $\sim 260\text{K}$ Tokens），彻底消除多轮悬崖。

### 6.2 现有源码接口契约剖析（`KVMemoryPool` 与 `RadixCache`）

动手扩展 `HiRadixTree` 之前，必须严格遵守上游 `miniengine/kv_memory_pool.py` 与 `miniengine/radix_cache.py` 确立的内存布局与锁引用不变量。

首先是 `miniengine/kv_memory_pool.py` 中确立的页主序（Page-Major）存储布局与保留页契约：

```python
class KVMemoryPool:
    """Pre-allocated paged KV cache pool."""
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
        shape = (num_pages, page_size, num_kv_heads, head_dim)
        self.k_caches = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
        ]
        self.v_caches = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
        ]
        # Free list: every page except the reserved scratch page.
        self._free: list[int] = list(range(1, num_pages))
```

其次是 `miniengine/radix_cache.py` 中确立的前缀树节点结构、页对齐约束与 SGLang 风格锁引用计数契约：

```python
class RadixNode:
    __slots__ = ("parent", "children", "key", "pages", "ref_count", "last_access")

    def __init__(self) -> None:
        self.parent: RadixNode | None = None
        self.children: dict = {}
        self.key: list[int] = []
        self.pages: list[int] = []
        self.ref_count: int = 0
        self.last_access: float = time.monotonic()

@dataclass
class MatchResult:
    matched_pages: list[int] = field(default_factory=list)
    matched_tokens: int = 0
    last_node: RadixNode | None = None
```

核心不变式包括：
1. **严格页对齐**：`len(node.key)` 必须始终是 `page_size` 的整数倍，且 `len(node.pages) == len(node.key) // page_size`，严禁缓存或共享未写满的尾部残页；
2. **自底向上锁引用计数**：`inc_lock_ref(last_node)` 沿 `parent` 指针向上递增整条路径的 `ref_count`，`evict()` 仅允许驱逐 `ref_count == 0` 的叶节点；请求结束后 `dec_lock_ref(last_node)` 递减计数并刷新 `last_access` 时间戳；
3. **可观测性埋点**：`CacheMetrics`（`total_lookups`、`total_query_tokens`、`total_hit_tokens`、`total_inserted_pages`、`total_evicted_pages`）直接对接 `/cache_stats` 接口与 `bench_cache.py` 汇报逻辑。

### 6.3 `HiRadixTree` 双层架构与完整参考设计

根据 `milestone4.md` 规范，扩展 `miniengine/radix_cache.py`（或新增 `miniengine/hicache.py`）实现双层 `HiRadixTree` 需落地五个核心机制与两个 CLI 参数（`--cpu-cache-size-gb N` 与可选的 `--hicache-overlap`）：

1. **启动期预分配锁页 CPU 池**（`CPUKVPool`）：按 `--cpu-cache-size-gb` 计算 `num_cpu_pages`，为每一层预分配与 GPU 池形状对称的张量 `(num_cpu_pages, page_size, num_kv_heads, head_dim)`，**必须显式传入 `pin_memory=True`**（`device="cpu"`），且维护完全独立的 CPU 空闲页链表（严禁与 GPU 页号混淆）。
2. **节点层级追踪**：在 `HiRadixNode` 中增加 `tier: Literal["gpu", "cpu"]` 字段（以及异步晋升时的 `ready_event: torch.cuda.Event | None`），标识该节点当前 `pages` 列表所指向的物理池地址空间。
3. **GPU 驱逐触发 D2H 降级（Demote）**：当 GPU `KVMemoryPool` 空闲页不足触发 `evict(n)` 时，选取 `ref_count == 0` 且 `tier == "gpu"` 的最老 LRU 叶节点；不再直接丢弃，而是从 `CPUKVPool` 申请等量 CPU 槽位（若 CPU 池亦满，先按 LRU 彻底淘汰丢弃最老的 `tier == "cpu"` 节点），执行 **D2H 异步拷贝**将各层 K/V 迁入 CPU 槽位，更新 `node.tier = "cpu"`、`node.pages = cpu_pages`，再将原 GPU 页归还 `KVMemoryPool.free()`。
4. **CPU 命中触发 H2D 晋升（Promote）**：当 `match_prefix(tokens)` 沿树向下遍历命中 `tier == "cpu"` 的节点时，先对已匹配的整条路径加锁，再向 GPU 池申请物理页（不足时级联 Demote 其他未加锁 GPU 节点），执行 **H2D 拷贝**回迁各层 K/V，更新 `node.tier = "gpu"`、`node.pages = gpu_pages`，并归还原 CPU 槽位。
5. **独立 CUDA Stream 异步重叠（`--hicache-overlap`）**：将 D2H / H2D 拷贝发射至专用 `self.copy_stream = torch.cuda.Stream()`；在 H2D 拷贝发射完毕后立即记录 `ev = torch.cuda.Event(); ev.record(self.copy_stream)`，并在该请求即将执行 Attention 前由默认计算流执行 `torch.cuda.current_stream().wait_event(ev)` 实现精准细粒度同步，避免使用阻塞全卡流水线的 `torch.cuda.synchronize()`。

下面给出 `CPUKVPool` 与 `HiRadixTree` 核心状态迁移的工程参考骨架：

```python
from __future__ import annotations

import time
from typing import Literal
import torch

class CPUKVPool:
    """Pre-allocated pinned-memory CPU KV pool aligned with GPU KVMemoryPool."""

    def __init__(
        self,
        num_pages: int,
        page_size: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
    ) -> None:
        self.num_pages = num_pages
        self.num_layers = num_layers
        shape = (num_pages, page_size, num_kv_heads, head_dim)
        # 必须 pin_memory=True，否则 non_blocking=True 会静默退化为同步阻塞拷贝
        self.k_caches = [
            torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
            for _ in range(num_layers)
        ]
        self.v_caches = [
            torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
            for _ in range(num_layers)
        ]
        self._free: list[int] = list(range(num_pages))

    @property
    def num_free(self) -> int:
        return len(self._free)

    def allocate(self, n: int) -> list[int]:
        if len(self._free) < n:
            raise RuntimeError(f"CPUKVPool exhausted: need {n}, free {len(self._free)}")
        pages = self._free[:n]
        self._free = self._free[n:]
        return pages

    def free(self, pages: list[int]) -> None:
        if pages:
            self._free.extend(pages)


class HiRadixNode:
    __slots__ = (
        "parent", "children", "key", "pages",
        "ref_count", "last_access", "tier", "ready_event",
    )

    def __init__(self, tier: Literal["gpu", "cpu"] = "gpu") -> None:
        self.parent: HiRadixNode | None = None
        self.children: dict[tuple[int, ...], HiRadixNode] = {}
        self.key: list[int] = []
        self.pages: list[int] = []
        self.ref_count: int = 0
        self.last_access: float = time.monotonic()
        self.tier: Literal["gpu", "cpu"] = tier
        self.ready_event: torch.cuda.Event | None = None


def copy_pages_between_tiers(
    src_k: list[torch.Tensor],
    src_v: list[torch.Tensor],
    dst_k: list[torch.Tensor],
    dst_v: list[torch.Tensor],
    src_pages: list[int],
    dst_pages: list[int],
    copy_stream: torch.cuda.Stream | None = None,
) -> torch.cuda.Event | None:
    """在 GPU 与 CPU 锁页池之间批量迁移多页 KV（支持独立异步流重叠）。"""
    assert len(src_pages) == len(dst_pages)
    if not src_pages:
        return None

    non_blocking = copy_stream is not None
    ctx = torch.cuda.stream(copy_stream) if copy_stream is not None else torch.cuda.stream(torch.cuda.current_stream())

    if copy_stream is not None:
        # 确保源数据在默认计算流上的写入已对 copy_stream 可见
        copy_stream.wait_stream(torch.cuda.current_stream())

    with ctx:
        for l in range(len(src_k)):
            # 工程优化：将连续段合并为切片拷贝，大幅减少 Python-to-CUDA 发射次数
            for sp, dp in zip(src_pages, dst_pages):
                dst_k[l][dp].copy_(src_k[l][sp], non_blocking=non_blocking)
                dst_v[l][dp].copy_(src_v[l][sp], non_blocking=non_blocking)
        if copy_stream is not None:
            ev = torch.cuda.Event()
            ev.record(copy_stream)
            return ev
    return None
```

### 6.4 Milestone 4 Track 1 验收标准与五大高频工程 Bug 陷阱

官方 `milestone4.md` 为 Track 1 制定了清晰的评测与加分阶梯（全量评测统一在 **NVIDIA L4 + `Qwen/Qwen3-8B`** 上运行 `benchmark/bench_cache.py --workload multiturn`）：

- **满分基线三要件（Full-Credit Bar）**：
  1. **复现 GPU-only 命中率悬崖**：在 HiCache 关闭（Milestone 3 默认基线）下，调校 `--num-sessions` / `--turns-per-session` 并记录 `--mem-fraction-static`，在逐轮报告表中清晰展现命中率从早轮 $\ge 70\%$ 骤跌至末轮 $< 20\%$ 的坍塌曲线；
  2. **启用 HiCache 恢复全轮高命中率**：开启 `--cpu-cache-size-gb`（容量 $\ge 10\times$ GPU 池）复跑完全相同的多轮负载，并排对比逐轮命中率表，证明全轮次保持高命中率无坍塌；
  3. **端到端正确性与稳定性**：整轮压测正常完成，输出 Token 级语义与 MMLU 精度校验无回归，双层池零 OOM、零死锁挂起。
- **加分项（Bonus Points）**：
  - 实现 `--hicache-overlap` 并给出真实异步重叠证据（如 Nsight Systems 时间线或实测 Promote 延迟隐藏比例）；
  - 相对 Milestone 3 默认引擎，在至少一组多轮配置下取得 **$> 20\%$ 的吞吐量或 $> 20\%$ 的 TTFT 真实端到端收益**。

工程实现中务必规避以下**五大高频 Bug 陷阱**：

1. **陷阱一：忘记 `pin_memory=True` 导致异步流静默失效**——PyTorch 对非锁页主机内存调用 `.copy_(..., non_blocking=True)` 时，驱动必须在底层先同步拷贝到内部临时锁页缓冲再发起 DMA，导致 `--hicache-overlap` 彻底退化为阻塞拷贝。
2. **陷阱二：级联驱逐反向破坏正在晋升的路径**——假设一条命中路径包含 4 个节点，前 2 个在 GPU、后 2 个在 CPU。若在晋升第 3 个节点申请 GPU 页时触发了 `evict()`，而此前尚未对整条路径调用 `inc_lock_ref`，驱逐器极易把刚刚匹配到的第 1 或第 2 个 GPU 节点降级回 CPU，造成无限乒乓抖动甚至读取非法页！正确做法是：**在触发任何 H2D 晋升之前，先行对整条匹配路径自底向上持锁（`inc_lock_ref`）**，并在整个 Prefill 周期结束后再统一释放。
3. **陷阱三：跨 Stream 同步缺失导致脏读，或误用全局同步锁死流水线**——异步 H2D 发射在 `copy_stream` 上，而 Attention 运行在默认 `compute_stream` 上。遗漏 `compute_stream.wait_event(ev)` 会让 Attention 读到未搬完的脏 KV 造成乱码；反之，在主循环直接调 `torch.cuda.synchronize()` 会强制清空整个 GPU 计算流水线，摧毁重叠收益。
4. **陷阱四：破坏页对齐不变量与 `SCRATCH_PAGE = 0` 隔离**——严禁将未满 `page_size` 的尾部残页插入或升降级；同时确保 `KVMemoryPool.SCRATCH_PAGE = 0` 永远不进入空闲池、不被任何 `HiRadixNode` 持有。
5. **陷阱五：Python 逐页逐层拷贝发射瓶颈（直面 Strata 核心痛点）**——在 `Qwen3-8B`（36 层）上晋升 $100$ 个离散页（$3{,}200$ Tokens）时，若逐页逐层循环调用 `.copy_()`，会触发 $100 \times 36 \times 2 = 7{,}200$ 次独立 CUDA 驱动发射，仅 CPU 提交耗时即可达 $20\text{–}50\text{ ms}$，出现“命中率恢复至 90%，但 TTFT 反而无改善”的典型反直觉现象。工程上可在 CPU/GPU 端尽可能打包合并连续页段、将每层 K/V 合并为单张量减少一半发射次数，或进一步编写 Triton / CUDA Gather-Scatter 内核——这也从一线代码视角印证了 **Strata 论文 128B GPU-Assisted I/O** 在工业级引擎中的根本价值。

### 6.5 向后续 CS349D 专题的演进脉络

Lecture 09 构建的分层上下文管理体系将在后半学期与四个前沿专题深度交汇：

1. **高效注意力算子协同**：[Lecture 10：高效注意力内核](../lec10-efficient-attention/) 中的 FlashAttention 与 FlashInfer 直接决定了 `KVMemoryPool` 物理页布局与变长分页读取效率，是 Strata 布局解耦在 GPU 端的另一半约束；
2. **混合状态架构的前缀缓存难题**：[Lecture 11：混合 LLM 与线性状态推理](../lec11-hybrid-llms/) 中的 **Marconi** 指出，当模型引入 Mamba / SSM 递归状态层后，递归隐状态原地覆写且无法像 KV Cache 那样按 Token 廉价切分回滚，必须重新设计面向混合状态的准入与驱逐策略；而 **DeepSeek-V3.2** 的 MLA 与稀疏注意力则从模型侧大幅压低 $m_{\text{KV}}$；
3. **多副本集群全局缓存感知路由**：[Lecture 14：推理路由与负载均衡](../lec14-routing-balancing/) 中的 **Preble** 与 Mooncake Conductor / Dynamo Router 一脉相承，从算法层面形式化求解前缀局部性与多副本负载均衡的联合最优问题；
4. **超越显式 KV 的长期语义与压缩记忆**：[Lecture 16：Agent 长期记忆](../lec16-memory/) 中的 **Cartridges**（通过离线 Self-Study 上下文蒸馏将海量文档压缩为极小固定体积的 KV Cache，节省 $38.6\times$ KV 显存）与 **mem0 / MemGPT** 探索了在上下文超越百万 Token 后，从“无损分层存储 KV”迈向“可学习压缩状态与外部语义图记忆”的新范式。

---

## 7. CS349D 研讨班定量推导与批判性思考题

### 思考题 1：定量核算 Llama-3-70B 的“重算 vs. 拉取”交叉边界及 CacheGen 逆转效应

**题目**：考虑 BF16 精度的 **Llama-3-70B**（$N_{\text{params}} = 70 \times 10^9$，$n_{\text{layers}} = 80$，$n_{\text{kv\_heads}} = 8$，$d_{\text{head}} = 128$，$d_{\text{model}} = 8192$）部署于 $4\times\text{H100}$ 节点（TP = 4，聚合有效 Prefill 算力 $F_{\text{eff}} = 1{,}600\text{ TFLOP/s}$）。
1. 计算单 Token KV 体积 $m_{\text{KV}}$ 以及无压缩（$r_{\text{comp}} = 1$）下的全长度无条件胜出临界带宽 $B_{\text{crit}}^{(0)}$；
2. 若跨节点通用网络仅提供 $B_{\text{link}}^{\text{eff}} = 2.5\text{ GB/s}$ 有效带宽，在原生 BF16 传输下，命中前缀长度 $L$ 必须超过多少（$L^*$）时拉取 KV 才快于本地重算？
3. 若启用 CacheGen 达到 $r_{\text{comp}} = 4\times$ 压缩，且 GPU 端算术解码 + 反量化耗时为 $\tau_{\text{dec}} = 8\ \mu\text{s/token}$，判断在 $2.5\text{ GB/s}$ 链路上拉取能否全长度胜出；并对一个 $L = 32{,}768$ Tokens 的上下文核算端到端节省的绝对延迟与加速比。

**解析与推导**：

1. **单 Token 体积与临界带宽**：

$$m_{\text{KV}} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} = 320\text{ KiB/token}$$

   线性重算斜率与二次注意力斜率分别为：

$$c_{\text{lin}} = \frac{2 \times 70 \times 10^9}{1{,}600 \times 10^{12}} = 87.50\ \mu\text{s/token}, \qquad c_{\text{quad}} = \frac{2 \times 80 \times 8192}{1{,}600 \times 10^{12}} = 8.192 \times 10^{-4}\ \mu\text{s/token}^2$$

   由此导出原生 BF16 全长度无条件胜出的临界带宽：

$$B_{\text{crit}}^{(0)} = \frac{m_{\text{KV}}}{c_{\text{lin}}} = \frac{327{,}680\text{ B}}{87.50 \times 10^{-6}\text{ s}} \approx \mathbf{3.745\text{ GB/s}}$$

   尽管 70B 模型参数量与计算量较 8B 暴增 $8.75\times$，但由于 GQA 同样将 $n_{\text{kv\_heads}}$ 压缩至 $8$，其无压缩临界带宽依然维持在 $\approx 3.75\text{ GB/s}$ 这一温和门槛。

2. **$B_{\text{link}}^{\text{eff}} = 2.5\text{ GB/s}$ 无压缩时的交叉长度** $L^*$：
   原生单 Token 传输耗时为 $\frac{327{,}680}{2.5 \times 10^9} = 131.07\ \mu\text{s/token} > c_{\text{lin}} = 87.50\ \mu\text{s/token}$。代入交叉长度公式：

$$L^* = \frac{131.07 - 87.50}{8.192 \times 10^{-4}} \approx \mathbf{53{,}186\text{ tokens}}$$

   即在 $2.5\text{ GB/s}$ 网络上，任何短于 $\sim 53.2\text{K}$ Tokens 的上下文直接传输未压缩 BF16 KV 都会比 4×H100 现场重算更慢。

3. **启用 CacheGen（$r_{\text{comp}} = 4\times,\; \tau_{\text{dec}} = 8\ \mu\text{s/token}$）的逆转效应**：
   压缩后单 Token 传输与解压总耗时为：

$$\frac{131.07}{4} + 8 = 32.77 + 8 = \mathbf{40.77\ \mu\text{s/token}} \;\ll\; c_{\text{lin}} = 87.50\ \mu\text{s/token}$$

   交叉长度 $L^* = 0$，实现**全长度无条件胜出**。针对 $L = 32{,}768$ Tokens 上下文：
   - 本地重算延迟：$T_{\text{recompute}} = 32768 \times 87.50\ \mu\text{s} + 32768^2 \times 8.192 \times 10^{-4}\ \mu\text{s} \approx 2.867\text{ s} + 0.880\text{ s} = \mathbf{3.747\text{ s}}$；
   - 原生无压缩拉取延迟：$T_{\text{fetch}}^{\text{raw}} = 32768 \times 131.07\ \mu\text{s} \approx \mathbf{4.295\text{ s}}$（比重算还慢 $0.55\text{ s}$）；
   - CacheGen 拉取 + 解压延迟：$T_{\text{fetch}}^{\text{CG}} = 32768 \times 40.77\ \mu\text{s} \approx \mathbf{1.336\text{ s}}$。

   相较现场重算端到端直接节省 **$2.411\text{ s}$**（加速 **$2.80\times$**），相较原生拉取提速 **$3.21\times$**。

---

### 思考题 2：Mooncake Conductor 热点分流、异步复制与 Early Rejection 过载稳定性

**题目**：在 Mooncake 集群中，设某 $64\text{K}$-Token 热门文档的 KV Cache（Llama-3-8B，$m_{\text{KV}} = 128\text{ KiB/token}$）当前仅驻留在 Prefill 实例 $P_1$ 的本机 DRAM 中。此刻突发 $12$ 个引用该文档并各附带 $1\text{K}$ 新问题的请求同时到达，且另一 Prefill 实例 $P_2$ 完全空闲。已知 $P_1$ 与 $P_2$ 处理单条 $1\text{K}$ 增量 Prefill 均耗时 $40\text{ ms}$，跨机 200Gb RDMA 有效带宽为 $25\text{ GB/s}$。
1. 计算 $P_2$ 从 $P_1$ DRAM 拉取该 $64\text{K}$ KV 所需的传输时间 $T_{\text{RDMA}}$；分别对比“全部留在 $P_1$ 排队”“无副本扩散静态分流”与“Mooncake 异步热点复制”三种策略下的批次总完成时间（Makespan）；
2. 若集群突发过载（到达率 $\lambda = 30\text{ req/s}$，满足 TTFT SLO 的服务极限为 $\mu_{\text{SLO}} = 20\text{ req/s}$），说明无早期拒绝为何导致 Goodput 归零，并给出生产级防止被拒客户端触发“重试风暴（Retry Storm）”的系统防线。

**解析与推导**：

1. **热点拉取与异步复制的定量对比**：
   - $64\text{K}$ Tokens 的 KV 体积为 $65{,}536 \times 131{,}072\text{ B} = 8\text{ GiB} \approx 8.590\text{ GB}$；
   - 经 $25\text{ GB/s}$ RDMA 传输耗时：

$$T_{\text{RDMA}} = \frac{8.590\text{ GB}}{25\text{ GB/s}} \approx \mathbf{343.6\text{ ms}}$$

   - **策略 A（全部留在 $P_1$ 串行排队）**：$12$ 条请求顺序执行，第 $k$ 条完成时刻为 $40k\text{ ms}$，总完成时间为 $12 \times 40 = \mathbf{480\text{ ms}}$；
   - **策略 B（静态分流但不保留副本）**：单条分流到 $P_2$ 的耗时为 $343.6 + 40 = 383.6\text{ ms}$，仅当队列中第 $k \ge 10$ 条（留在 $P_1$ 需 $\ge 400\text{ ms}$）时分流才看似划算，且无法加速后续请求；
   - **策略 C（Mooncake 异步热点复制）**：$t = 0$ 瞬间触发 $P_2$ 异步拉取并在拉取完成后将副本驻留于 $P_2$ 本地 DRAM。在最初的 $343.6\text{ ms}$ 传输窗口内，$P_1$ 连续消化完前 $8$ 个请求（$320\text{ ms}$）并启动第 $9$ 个请求（于 $360\text{ ms}$ 完成）；$t = 343.6\text{ ms}$ 时 $P_2$ 副本就绪，与 $P_1$ 并行接管剩余 $3$ 个请求——$P_2$ 消化 2 个（完成时刻 $343.6 + 80 = 423.6\text{ ms}$），$P_1$ 消化最后 1 个（完成时刻 $400\text{ ms}$），总完成时间压缩至 **$\mathbf{423.6\text{ ms}}$**。若突发队列增至 $30$ 个请求，总完成时间将从 $1{,}200\text{ ms}$ 骤降至 $\approx 772\text{ ms}$，且此后所有新到达请求在 $P_1 / P_2$ 上享受无损双倍吞吐。

2. **过载 Goodput 归零机理与重试风暴防护**：
   - 当 $\lambda = 30 > \mu_{\text{SLO}} = 20$ 时，待处理队列长度以 $+10\text{ req/s}$ 净速率线性发散；不久后每条新入队请求的排队时间 $W_q$ 均远超 $\text{SLO}_{\text{TTFT}}$。尽管 GPU 100% 满载执行 Prefill，但所有交付结果均已超时违约，$\text{Goodput} \to 0$。启用 Early Rejection 后，Conductor 在准入端主动丢弃约 $10\text{ req/s}$ 的超额流量，将实际进入计算池的负载钳制在 $\le 20\text{ req/s}$，完整守住 $20\text{ req/s}$ 的有效吞吐。
   - **防重试风暴三道防线**：(a) 拒绝响应携带带随机抖动的 `Retry-After` 提示，要求客户端实施带 Jitter 的指数退避（Exponential Backoff）；(b) 接入网关按租户 Token Bucket 配额与 SLA 优先级（交互对话优先于离线批量任务）做分级限流与降级；(c) Conductor 在内部预测阈值上施加滞回区间（Hysteresis）与滑动时间窗平滑，杜绝临界点锯齿形震荡。

---

### 思考题 3：精确测算 MiniEngine M4 在 L4 上的悬崖轮次、异步重叠率与 Strata I/O 对比

**题目**：在 `CS349D-MiniEngine` Milestone 4 Track 1 中，单卡 NVIDIA L4（$24\text{ GiB}$ 显存，有效 Prefill 算力 $F_{\text{eff}} = 60\text{ TFLOP/s}$，PCIe Gen4 x16 理想锁页带宽 $B_{\text{H2D}} = 20\text{ GB/s}$）运行 `Qwen/Qwen3-8B`（$N_{\text{params}} \approx 8.19 \times 10^9$，$n_{\text{layers}} = 36$，$n_{\text{kv\_heads}} = 8$，$d_{\text{head}} = 128$，BF16，`--page-size 32`），`KVMemoryPool` 分得 $3.6\text{ GiB}$。
1. 在 `bench_cache.py --workload multiturn` 中，设并发会话数 $N_{\text{sessions}} = 20$，初始轮长度 $512$ Tokens，此后每轮新增（用户输入 + 模型生成）共 $\Delta L = 512$ Tokens，共 $T = 6$ 轮。精确计算纯 GPU 基线从**第几轮**开始跌入命中率悬崖；
2. 开启 `--cpu-cache-size-gb 32` 后，CPU 锁页池单独最多可完整容纳多少个走完 6 轮的会话？
3. 在开启 `--hicache-overlap` 时，若 GPU 正在执行一个长度为 $512$ Tokens 的 Chunked Prefill，计算其计算耗时理论上能否完全覆盖下一个请求 $2{,}048$ Tokens 前缀的 H2D 晋升传输时间；并定量解释为何朴素 Python 逐页逐层 `.copy_()` 仍会拖垮 TTFT，而 Strata 如何根治该问题。

**解析与推导**：

1. **纯 GPU 悬崖轮次精确核算**：
   - `Qwen3-8B` 单 Token 占 $144\text{ KiB}$，单页（32 Tokens）占 $4.5\text{ MiB}$；
   - $M_{\text{HBM}} = 3.6\text{ GiB} = 3{,}686.4\text{ MiB}$，总页数 $\lfloor 3686.4 / 4.5 \rfloor = 819$ 页，扣除 `SCRATCH_PAGE = 0` 后可用容量为 **$818$ 页（$26{,}176$ Tokens）**；
   - 第 $t$ 轮结束时单会话累积长度 $L(t) = 512 \cdot t$，$20$ 个会话总工作集 $W_{\text{tok}}(t) = 20 \times 512 \cdot t = 10{,}240 \cdot t$ Tokens：
     - $t = 1$ 结束：$W_{\text{tok}}(1) = 10{,}240 \le 26{,}176$ $\implies$ 第 2 轮**全部命中**；
     - $t = 2$ 结束：$W_{\text{tok}}(2) = 20{,}480 \le 26{,}176$ $\implies$ 第 3 轮初始全部命中，但推进期间总工作集爬升至 $30{,}720 > 26{,}176$，LRU 开始驱逐最早会话的历史页；
     - $t = 3$ 结束：单会话栈复用距离 $D_{\text{tok}}(3) = 19 \times 1{,}536 = 29{,}184 > 26{,}176$ $\implies$ **自第 4 轮起全面跌入循环抖动悬崖**，逐轮命中率骤降至接近 $0\%$。

2. **CPU HiCache 容量上限**：
   - 走完 6 轮的单个会话累积 $3{,}072$ Tokens $= 96$ 页 $= 432\text{ MiB}$；
   - $32\text{ GiB} = 32{,}768\text{ MiB}$ 的 CPU 池单独即可完整容纳 $\lfloor 32{,}768 / 432 \rfloor = \mathbf{75}$ 个完整 6 轮会话（叠加 GPU 池总共可容纳约 $83$ 个会话），轻松兜住 $20$ 个并发会话并彻底消除悬崖。

3. **异步重叠比与碎片发射瓶颈**：
   - **理论重叠比**：$2{,}048$ Tokens 的晋升体积为 $2{,}048 \times 144\text{ KiB} = 288\text{ MiB} \approx 0.302\text{ GB}$。在 $20\text{ GB/s}$ 连续 PCIe 带宽下，理论传输耗时 $T_{\text{H2D}} = \frac{0.302}{20} \approx \mathbf{15.1\text{ ms}}$。同时，执行 $512$ Tokens 的线性 Prefill 计算耗时约为：

$$T_{\text{comp}} \approx \frac{2 \times 8.19 \times 10^9 \times 512}{60 \times 10^{12}} \approx \mathbf{139.8\text{ ms}}$$

   由于 $T_{\text{H2D}} \ll T_{\text{comp}}$，**物理上单次 Chunked Prefill 计算足以将 H2D 延迟 100% 隐藏**。
   - **朴素循环发射瓶颈与 Strata 破局**：$2{,}048$ Tokens 对应 $64$ 个离散物理页；若用 Python 循环逐页逐层调用 `.copy_()`，共需发射 $64 \times 36 \times 2 = \mathbf{4{,}608}$ 次独立 CUDA memcpy！按每次驱动提交 $4\text{–}8\ \mu\text{s}$ 估算，仅 CPU 主线程发射 API 就要阻塞 **$18\text{–}37\text{ ms}$**，既拖慢调度器又无法填满 PCIe 队列。**Strata** 则在主机侧采用连续大块布局，并仅用 **1 次 CUDA Kernel Launch** 驱动海量并发线程以 128B 粒度跨 PCIe 直接完成 Gather 写入，将控制发射开销压至数微秒级，真正释放上述 $100\%$ 重叠潜力。

---

### 思考题 4：当模型演进至 DeepSeek MLA 与混合 SSM/Attention 时，三篇论文的收益边界如何迁移？

**题目**：上述推导均基于标准稠密 GQA Transformer。若推理集群部署的模型演进为：（A）采用 **Multi-Head Latent Attention**（MLA，如 DeepSeek-V2/V3/V3.2，将单 Token KV Cache 压缩至极低维潜向量，体积缩减 $5\times\text{–}10\times$）；或（B）采用 **Hybrid SSM/Attention**（如 Jamba / Nemotron-H，多数层为固定大小递归隐状态、仅少数层为 Attention）。试从带宽交叉不等式与状态数据结构出发，分析 Mooncake、CacheGen 与 Strata 的收益边界各自会发生什么偏移。

**分析要点**：

1. **DeepSeek MLA 架构下（$m_{\text{KV}}$ 骤降一个数量级）**：
   - 带宽交叉公式中的无条件临界带宽 $B_{\text{crit}}^{(0)} = \frac{m_{\text{KV}} F_{\text{eff}}}{2 N_{\text{params}} r_{\text{comp}}}$ 随 $m_{\text{KV}}$ **同比例暴跌**（可降至 $< 0.5\text{ GB/s}$）。
   - **对 Mooncake 极度利好**：同等集群 CPU DRAM / SSD 容量可缓存的 Token 总数瞬间放大 $5\times\text{–}10\times$，且 RDMA 传输与逐层 P $\to$ D 迁移的带宽压力剧减，甚至普通以太网也能轻松跑赢重算；
   - **对 CacheGen 边际收益收敛**：由于 MLA 已在模型潜空间完成端到端低秩压缩（潜向量各维正交性更高、序列冗余大幅下降），额外施加锚点差分与算术编码的可压空间缩小，且在绝大多数数据中心链路上原生 MLA 拉取已足够快，无需承担算术编解码税；
   - **对 Strata 提出更细粒度 I/O 要求**：单页字节数随 $m_{\text{KV}}$ 缩小，若仍按传统 CPU 逐页 `cudaMemcpyAsync` 拷贝，微包占比进一步恶化；Strata 的主机连续大块布局解耦与 128B 精细粒度 GPU-Assisted I/O 的相对优势反而更加突出。
2. **Hybrid SSM / Attention 架构下（引入不可切片的原地递归状态）**：
   - SSM/Mamba 层的隐状态是固定体积矩阵，与序列长度 $L$ 无关，但每推进一个 Token 都会原地更新，**无法像 KV Cache 那样按页任意切片回滚**——若某请求只命中缓存前缀的一半，无法直接截断复用，必须重新从上一个精确检查点（Checkpoint）开始推进。
   - 因此，Mooncake 的定长 Block 索引、Strata 的连续块布局以及 MiniEngine 的 `HiRadixTree` 都不能再假设“任意页边界皆可自由分割与部分命中”，而必须结合 [Lecture 11：混合 LLM 与线性状态推理](../lec11-hybrid-llms/) 中的 **Marconi** 机制，在分层存储中显式存储稀疏状态检查点并重构基于重算节省/显存占用的准入与驱逐策略。
