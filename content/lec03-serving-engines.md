在大规模语言模型（LLM）推理基础设施中，**服务引擎（Serving Engines）**位于分布式并行策略（Lecture 2）与集群多租户调度之间，直接决定了单节点（或单个张量并行组）在给定显存预算下能够承载的并发批大小、前缀计算复用率以及结构化输出吞吐。对应 Stanford CS349D Spring 2026 第 3 讲（Mon Apr 6: *Serving Engines*），本章完整梳理并精译两篇奠定现代开源推理引擎架构基石的必读论文：**PagedAttention / vLLM**（SOSP 2023，`arXiv:2309.06180`）与 **SGLang**（NeurIPS 2024，`arXiv:2312.07104`），系统呈现从“操作系统级 KV Cache 显存虚拟化”到“语言模型程序前端与基数树/压缩有限状态机后端协同设计”的完整技术体系。

---

## 一、PagedAttention 与 vLLM：面向 LLM 服务的高效显存管理

**文献出处**：Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica (UC Berkeley), *Efficient Memory Management for Large Language Model Serving with PagedAttention*, Proceedings of the 29th Symposium on Operating Systems Principles (SOSP 2023), `arXiv:2309.06180`.

### 1.1 研究动机：自回归推理的显存墙与批处理瓶颈

现代大语言模型推理以自回归（Autoregressive）方式逐 Token 生成输出：给定输入提示词（Prompt）$(x_1, \dots, x_n)$，引擎首先执行一次并行度极高的 **Prefill（提示词阶段）**，随后循环执行 **Decode（解码阶段）**，每步基于历史所有上下文生成下一个 Token $x_{n+t}$，直至遇到 `<EOS>` 或达到最大长度限制。

为避免在每次 Decode 步重新计算所有历史 Token 的 Key 和 Value 投影矩阵，推理系统将已计算的注意力中间张量缓存于 GPU 显存中，即 **KV Cache**。在服务吞吐受限于单步权重读取开销的 Decode 阶段（memory-bandwidth bound），**尽可能增大并发批大小（Batch Size）是提升 GPU 利用率与吞吐的核心手段**。然而，KV Cache 的存储体量与动态特征构成了严重的系统瓶颈：

1. **体量庞大且随请求线性膨胀**：以 13B 参数量的模型（如 LLaMA-13B / OPT-13B，FP16 精度）为例，模型权重本身仅占约 $26\text{ GB}$；但在 40 GB A100 上剩余的可用显存中，单个最大长度 2048 的请求其 KV Cache 就可高达 **$1.7\text{ GB}$**（以 40 层、$d=5120$ 计算：$2 \times 40 \times 5120 \times 2\text{ B} \times 2048 \approx 1.68\text{ GB}$）。即便在 80 GB 显存下，若管理不善，KV Cache 很快耗尽全部动态显存。
2. **生命周期与最终长度高度不可预测**：由于每个请求的生成长度取决于模型语义输出（可能在几十个 Token 结束，也可能达到上限），分配器无法在请求到达时预先知晓所需的精确显存大小。

### 1.2 传统引擎显存浪费的三重根源定量诊断

在 vLLM 提出之前，以 **FasterTransformer** 与 **Orca** 为代表的早期主流推理引擎依赖深度学习框架（PyTorch/TensorFlow）的张量抽象，要求每个请求的 KV Cache 必须保存在一块**物理连续的 GPU 显存区域**中。由于无法低成本地在每次长度增长时执行显存重分配与拷贝，这些系统不得不在请求进入时按模型允许的最大可能序列长度（`max_seq_len`，如 2048）一次性静态预分配连续缓冲区。

Kwon 等人在真实在线推理轨迹上对传统连续分配策略进行了细粒度剖析，发现**仅有 $20.4\%$–$38.2\%$ 的 KV Cache 显存真正用于存储有效的历史状态，高达 $61.8\%$–$79.6\%$ 的显存被结构性浪费**。这种惊人浪费由三类相互叠加的内存开销构成：

| 浪费类型 | 产生机理 | 典型规模与影响 |
| :--- | :--- | :--- |
| **保留槽位（Reserved Slots）** | 为正在运行中的请求预留、供未来可能生成但当前尚未写入的连续尾部空间 | 在整个请求生命周期内持续锁定，即便后续只生成少量 Token 也无法借给其他并发请求使用 |
| **内部碎片（Internal Fragmentation）** | 由于无法预知输出何时遇到 `<EOS>`，按 `max_seq_len` 静态分配的缓冲区在请求提前结束后，尾部空间从未被使用即随请求销毁 | 在实际生成长度均值远小于 `max_seq_len` 的线上场景（如平均总长 400–750 vs 上限 2048），静态预留直接浪费超过半数显存 |
| **外部碎片（External Fragmentation）** | 在连续分配模型下（尤其是类似 Orca 按提示长度或分桶变长分配时），不同请求申请的连续块尺寸各异；随着请求到达与退出，空闲显存被切割成大量不相邻的小块空洞 | 虽然剩余显存总量充足，却因缺乏足够大的单个连续区间而无法接纳新请求，迫使系统提前拒绝并发 |

此外，在涉及多条输出共享同一前序上下文的复杂解码模式（如 Parallel Sampling 并行采样、Beam Search 束搜索）中，传统连续张量设计要求为每条独立分支复制一份完整的连续历史 KV Cache，进一步加剧了显存冗余。

### 1.3 PagedAttention 算法与显存虚拟化架构

受经典操作系统**虚拟内存（Virtual Memory）**与**分页（Paging）**机制的启发，vLLM 提出了 **PagedAttention** 注意力算法与底层分布式块管理引擎，将“连续的逻辑序列视图”与“非连续的物理显存存储”彻底解耦。

#### 核心抽象与数据结构

1. **逻辑 KV 块（Logical KV Blocks）**：每条请求的 KV Cache 在逻辑上被切分为固定容量的连续块，每个块存储固定数量 $B$ 个 Token 的 Key 和 Value 向量（论文默认块大小 $B = 16$）。序列增长时，逻辑块从 $0, 1, 2, \dots$ 顺序编号追加；只有最后一个逻辑块允许处于未填满（partially filled）状态。
2. **物理 KV 块（Physical KV Blocks）**：系统初始化时在 GPU HBM 上预分配一块全局统一的 KV Cache 显存池，并将其切分为大量大小完全相同的固定物理块（Physical Block Frames），由全局 **Block Manager** 统一维护空闲块列表。物理块在显存中不需要连续相邻。
3. **块表（Block Table）**：类似于操作系统的页表（Page Table），Block Engine 为每条活跃请求维护一张轻量级 Block Table，记录其第 $i$ 个逻辑块所映射的物理块编号 `physical_block_idx` 以及该块当前已写入的有效 Token 数 `num_filled`（其中除尾块外其余块均为 $B$）。

#### PagedAttention 分块注意力计算公式

设当前步需要计算 Query 向量 $q_i \in \mathbb{R}^{1 \times d_h}$ 对其全部历史上下文的注意力输出。传统 Self-Attention 假定历史 Key 矩阵 $K \in \mathbb{R}^{L \times d_h}$ 与 Value 矩阵 $V \in \mathbb{R}^{L \times d_h}$ 连续存储；而 PagedAttention 将序列按块大小 $B$ 划分为 $M = \lceil i / B \rceil$ 个物理块，第 $j$ 个逻辑块对应的物理 Key 块与 Value 块分别为 $K_j \in \mathbb{R}^{B \times d_h}$ 与 $V_j \in \mathbb{R}^{B \times d_h}$（各行向量记为 $k_{j,1}, \dots, k_{j,B}$ 与 $v_{j,1}, \dots, v_{j,B}$）。PagedAttention 的核心计算过程定义为：

$$a_{ij} = \frac{\exp\!\big(q_i K_j^T / \sqrt{d_h}\big)}{\sum_{t=1}^{M} \exp\!\big(q_i K_t^T / \sqrt{d_h}\big) \mathbf{1}_B}, \qquad o_i = \sum_{j=1}^{M} K_{\text{block\_table}[j]}^{V\text{-load}} \longrightarrow o_i = \sum_{j=1}^{M} V_j^T a_{ij}^T$$

规范写成矩阵行向量形式，即对每个物理块 $j$ 分别从非连续物理地址读取 $K_j$ 和 $V_j$：

$$A_{ij} = \frac{\exp\!\left(q_i K_j^T / \sqrt{d_h}\right)}{\sum_{t=1}^{M} \sum_{\tau=1}^{B} \exp\!\left(q_i k_{t,\tau}^T / \sqrt{d_h}\right)}, \qquad o_i = \sum_{j=1}^{M} \sum_{\tau=1}^{B} A_{ij,\tau}\, v_{j,\tau}$$

在 GPU 内核执行过程中，Attention Kernel 根据 Block Table 直接跳转到各个非连续的物理块地址读取 $K_j$ 与 $V_j$ 并在片上寄存器/共享内存内完成在线归一化累加（Online Softmax / 分块归约），**全程无需将散落的物理块预先拷贝拼接成连续张量**。

#### 显存映射运行生命周期示例

1. **Prefill 阶段**：假设输入 Prompt 共有 7 个 Token（$B=4$ 为例）。Block Manager 分配 2 个物理块（如物理块 `7` 与 `1`），将前 4 个 Token 的逻辑块 `0` 映射至物理块 `7`，后 3 个 Token 的逻辑块 `1` 映射至物理块 `1`（剩余 1 个槽位暂空但属于同一已分配尾块）。
2. **Decode 第 1 步**：新生成第 8 个 Token 时，由于逻辑块 `1` 仍有 1 个空槽位，直接写入物理块 `1` 的第 4 槽位（`num_filled` 从 3 更新为 4），无需分配新物理块。
3. **Decode 第 2 步**：逻辑块 `1` 已满，生成第 9 个 Token 时，Block Manager 从空闲列表按需分配逻辑块 `2` 对应的物理块（如物理块 `3`），写入第 1 槽位。

通过这种按需分页策略，**外部碎片完全归零**（所有物理块等大且可任意互换），**保留槽位浪费完全归零**（未用到的块绝不预留），仅在每条序列的最后一个未写满物理块中产生微小的内部碎片，平均尾块浪费不超过 $B/2$ 个 Token（总显存浪费率被压低至 **$4\%$ 以下**）。

### 1.4 内存共享与写时复制（Copy-on-Write, CoW）

由于逻辑块与物理块之间通过 Block Table 间接寻址，多条逻辑序列可以天然地将各自的逻辑块指针指向**同一组物理块**。vLLM 在每个物理块元数据上维护一个引用计数 **`ref_count`**，实现了无需显存拷贝的跨序列共享与块级 **Copy-on-Write（写时复制）**：

1. **Parallel Sampling（并行采样）**：对于同一个 Prompt 生成 $k$ 条候选回答的请求（例如 `n = 4`），全部 $k$ 条分支在初始阶段共享相同的 Prompt 逻辑块映射，对应物理块的 `ref_count` 置为 $k$。当多条分支开始独立 Decode 第 1 个新 Token 时：
   - 若 Prompt 的最后一个逻辑块已写满，则每条分支各自申请一个新物理块写入自己的新 Token，历史 Prompt 物理块保持只读共享；
   - 若最后一个逻辑块尚未写满（`ref_count > 1`），第 1 条尝试追加写入的分支会触发 **块级 Copy-on-Write**：Block Manager 分配一个新的物理块，将原共享尾块中已有的 Prompt KV 数据拷贝至新块，原块 `ref_count` 减 $1$，该分支的 Block Table 更新为指向新块并写入新 Token；其余分支同理或在最后一分支时因 `ref_count == 1` 而直接原地写入。
2. **Beam Search（束搜索）**：在束宽（Beam Width）为 $B_{\text{beam}}$ 的束搜索中，每步每个候选序列会展开多个子分支并在得分排序后仅保留前 $B_{\text{beam}}$ 个。利用逻辑-物理映射与 `ref_count`，存活的候选序列不仅共享原始 Prompt 块，还能共享此前解码步生成的共同祖先前缀块；被淘汰的候选分支只需对其独占的逻辑块递减 `ref_count`，当计数归零时物理块即刻归还空闲池，彻底消除了传统方案每步重排 Beam 时高达上 GB 的显存张量拷贝开销。
3. **Shared Prefix（共享系统提示词）**：对于携带统一长系统提示词或 Few-shot 示例的多条独立请求，系统可预先将该前缀的逻辑块冻结并映射至只读物理块供后续请求共享。论文指出，在复杂的并行采样与束搜索负载下，CoW 共享机制可额外节省高达 **$55\%$ 的 KV Cache 显存**，使吞吐再获显著跃升。

### 1.5 抢占调度与恢复：Swapping vs. Recomputation

由于 vLLM 采用按需分配而非按最坏情况静态预留，当大量活跃请求在 Decode 阶段同步增长时，全局物理块池仍可能出现瞬时耗尽。此时，调度器必须执行**抢占（Preemption）**，即暂时挂起部分正在执行的请求，释放其占用的物理 KV 块，待其他请求完成释放资源后再恢复执行。

#### 调度与抢占原则

- **FCFS 与 Sequence Group 全有或全无（All-or-Nothing）抢占**：vLLM 在常规调度中优先遵循先来先服务（FCFS）以防止饥饿，而在抢占时采取“后进先抢占（优先驱逐最新到达的请求）”的反向策略。更重要的是，对于并行采样或束搜索等共享物理块的请求组（Sequence Group），必须实施 **All-or-Nothing 原子抢占**——将同一请求组的所有分支作为一个整体同时抢占或同时恢复，避免仅抢占其中一条分支却因共享块仍被同组其余分支锁定（`ref_count > 0`）而无法释放出预期显存的窘境。

#### 两种恢复机制的工程权衡

被抢占的请求在释放 GPU 物理块后，vLLM 提供了两种互补的恢复路径：

1. **Swapping（换出至 CPU 内存）**：当物理块不足时，将受害请求占用的物理块通过 PCIe 异步拷贝至 CPU 主存（DRAM），待 GPU 有足够空闲块时再将其换回 GPU 显存继续 Decode。
2. **Recomputation（丢弃并重计算）**：直接释放受害请求的全部物理 KV 块，并将其目前已生成的所有输出 Token 拼接在原始 Prompt 末尾作为一条新的输入序列放回等待队列；当重新获得调度机会时，以一次高并行的 Prefill 前向传播一次性重新计算出完整 KV Cache。

论文深入剖析了两者的性能拐点：
- **小块尺寸（如 $B < 16$）下 Recomputation 显著优于 Swapping**：因为小物理块导致 CPU↔GPU PCIe 传输退化为大量零碎的小包内存拷贝，难以打满 PCIe 带宽；而 GPU 重算只需一次批量 Prefill，充分吃满计算单元。
- **中等块尺寸（$B = 16$–$64$）下两者接近或视序列长度而定**：Recomputation 的重算延迟仅随总长呈线性/亚二次缓慢增长且不受 PCIe 瓶颈限制；当块尺寸很大（如 $B \ge 64$）且请求极长时，Swapping 可打满 PCIe 带宽从而占优，但此时仍受限于主机侧可用 DRAM 容量及换入换出队列排队。因此，在默认配置（$B=16$）中，Recomputation 往往能提供更低且更稳定的恢复延迟。

### 1.6 分布式架构与 GPU 内核优化

#### 中心化控制、分布式执行（张量并行协同）

在需要多张 GPU 执行 Megatron-LM 风格**张量并行（Tensor Parallelism, TP）**的大模型（如 OPT-66B / OPT-175B）上，每个 Attention 层的多头在多张 GPU 间按注意力头维度切分，每张 GPU Worker 仅保存分配给自己的那部分 KV 头状态。vLLM 采用了**单控制面 + 多分布式执行引擎**架构：
- **中心化 Scheduler 与 Block Manager**：位于控制器端，维护唯一的全局逻辑-物理块映射表（Block Table）。因为所有 Worker 在同一计算步处理的请求批次完全一致，各 GPU 同一物理块索引号对应相同的 Token 切片。
- **零 KV 数据跨卡传输的控制广播**：调度器在每步推理前，仅需向各 GPU Worker 广播极小的整型元数据（包括本步调度请求 ID 列表、对应逻辑-物理 Block Table 以及写入槽位列表），各 GPU Worker 的本地 Cache Engine 独立依据该映射表读写各自 HBM 中的物理块，彻底消除了控制面同步 KV 状态的通信负担。

#### 面向非连续物理块的 GPU 内核优化

在 FasterTransformer 等连续引擎的 Attention 内核基础上，vLLM 实施了三项关键底层优化以压低间接寻址带来的性能损耗：
1. **融合 Reshape 与块写入（Fused Reshape and Block Write）**：将新生成的 Key/Value 投影输出与按 Block Table 映射写入分散物理块的操作融合为单个 CUDA 内核，避免多一次全局显存读写往返。
2. **并行读块与合并访存（Memory Coalescing）**：在构建 PagedAttention 内核时，令 GPU Thread Block 内的不同 Warp 并行读取不同的物理块，而单个 Warp 内的相邻线程在同一个物理块内部沿 `head_dim` 连续维度对齐读取（例如将物理块布局设计为 `(num_blocks, num_kv_heads, head_dim // x, block_size, x)` 等矢量友好的排布），保证单次 128-bit 合并访存事务。
3. **融合块级拷贝（Fused Block Copy）**：当发生 CoW 或多块迁移时，将多个非连续小块的拷贝指令打包融合进单个 CUDA Kernel 批量发射，大幅削减频繁调用 `cudaMemcpyAsync` 的驱动启动开销。

> 注：即便经过上述优化，在极小批或裸微基准测试中，由于每次访存需先查 Block Table 做间接寻址以及分块规约的寄存器压力，vLLM 的原生 PagedAttention 内核相比高度调优的连续访存 FasterTransformer 内核仍有约 **20%–26% 的单算子内核延迟开销**——但通过将批大小提升 $2\times$–$5\times$ 所获得的端到端吞吐红利远远掩盖了这一微小算子税。

### 1.7 SOSP '23 核心实证评估结果

Kwon 等人在 Google Cloud A100（40GB / 80GB）集群上针对 OPT-13B、OPT-66B、OPT-175B 与 LLaMA-13B，在 ShareGPT（长文本真实对话分布）和 Alpaca（偏短指令分布）两大代表性负载上对比了 FasterTransformer、Orca（按不同预留策略配置的 Oracle / Pow2 / Max 版本）与 vLLM：

- **常规对话吞吐（Basic Sampling）**：在同等满足低延迟 SLA（Normalized Latency，即每生成 Token 耗时）的前提下，vLLM 相比 Orca（Oracle）取得 **$1.7\times$–$2.7\times$** 吞吐提升，相比 Orca（Max）与 FasterTransformer 取得高达 **$2\times$–$4\times$ 甚至更高的吞吐优势**（在序列更长、输入输出方差更大的 ShareGPT 上可达 **22×** 相比静态最大预留系统的峰值优势）。
- **并发批大小实测**：在 OPT-13B 上，FasterTransformer 平均并发批大小仅能达到个位数（如 1.4–2.2），Orca（Max）约 4–8，而 vLLM 将有效并发批大小直接推高至 **30–40 以上**，将 GPU 算力从极度饥饿的带宽受限区推向更高利用率区。
- **复杂解码（Parallel Sampling & Beam Search）**：在 `n=4` 或 `n=6` 的 Parallel Sampling 与 Beam Search 负载中，由于 CoW 共享消除了副本冗余，vLLM 额外节省了 **$37.6\%$–$55.2\%$** 的 KV 显存，吞吐相对 Orca 提升达到 **$2.3\times$–$4.8\times$**。
- **块大小（Block Size）消融实验**：对比 $B \in \{8, 16, 32, 64, 128\}$ 发现，$B = 16$ 与 $B = 32$ 在所有测试集上达到了最佳平衡点——既将尾块内部碎片压缩在极低水平，又避免块过小引发的 GPU Warp 并行度不足与循环控制开销。

---

## 二、SGLang：结构化语言模型程序的前后端协同执行引擎

**文献出处**：Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng (UC Berkeley / Stanford), *SGLang: Efficient Execution of Structured Language Model Programs*, Advances in Neural Information Processing Systems (NeurIPS 2024), `arXiv:2312.07104`.

### 2.1 研究动机：从孤立单轮请求到复合语言模型程序（LMPs）

随着大模型从简单的“单次提问-回答”走向复杂的 Agent 工作流、检索增强生成（RAG）、思维树（Tree-of-Thought）、Self-Consistency 多路径投票以及严格遵循 JSON Schema 的工具调用，应用层不再只是发送互不相关的孤立 Prompt，而是运行包含控制流、并行分支、状态复用与语法约束的**语言模型程序（Language Model Programs, LMPs）**。

然而，传统的推理生态将“前端编排框架（如 LangChain、Guidance、AutoGen）”与“后端推理引擎（如 vLLM、TensorRT-LLM）”硬性割裂在**无状态的 HTTP 请求边界**两侧：前端把每一步生成拆分成独立请求发送给后端，后端引擎对程序的全局结构一无所知。这种割裂直接引发两大严峻的性能瓶颈：

1. **大面积冗余前缀重算（Redundant KV Computation）**：无论是多轮对话不断追加的历史上下文、Few-shot 评测中反复出现的相同示例、RAG 共享的检索文档，还是 Agent 并行探索多个分支的共同前缀，传统引擎在请求结束后即销毁其 KV Cache，迫使后续请求重复执行高昂的 $O(L^2)$ Prefill。
2. **受限结构化解码的逐 Token 空转（Wasted Decoding Steps on Deterministic Tokens）**：当使用正则表达式或 JSON Schema 约束输出格式时，传统掩码解码框架（如 Outlines / Guidance）在每一个 Decode 步仅通过计算合法 Token 掩码防止非法采样，但在输出高度确定的结构化骨架（如 `{"summary": "`, `", "confidence": `）时，引擎依然必须一步一停地读取数十 GB 模型权重执行自回归前向传播。

SGLang 的核心哲学是**协同设计前端嵌入式领域特定语言（DSL）与后端运行时引擎（Runtime）**，打破无状态请求边界，使程序级的数据依赖与语法约束直接转化为底层显存复用与算子跳过加速。

### 2.2 前端 DSL 与流式异步执行模型

SGLang 将 LMP 原语直接嵌入 Python 之中，使用 `@sgl.function` 装饰器声明模型程序，提供一组精简而完备的语言原语：

| 原语 / 语法 | 语义功能 | 后端调度映射 |
| :--- | :--- | :--- |
| `s += "..."` | 向当前上下文状态追加静态提示文本或变量 | 标记为潜在共享前缀节点进入基数树 |
| `s += sgl.gen("var", max_tokens=..., regex=...)` | 触发自回归文本生成，可选长度、停止词与正则/JSON 约束 | 若存在正则约束则编译并绑定 Compressed FSM |
| `s += sgl.select("choice", choices=[...])` | 计算一组候选字符串在当前上下文下的条件对数概率并择优 | 合并共享前缀，在最后一步并行打分 |
| `forks = s.fork(n)` | 将当前对话/程序状态无拷贝逻辑分叉为 $n$ 条并行执行流 | 共享全部已生成前缀的 RadixTree 物理 KV 页 |
| `sgl.image(img)` / `sgl.video(...)` | 插入多模态视觉编码输入 | 统一纳入前缀树与批处理流水线 |

#### 解释器–运行时流式流水线（Interpreter-Runtime Pipelining）

在常规 Python 同步执行流中，若程序连续调用多个 `gen` 或 `fork` 分支，Python 主线程在等待第一个 `gen` 返回结果期间会彻底阻塞，无法提前把后续分支或独立语句提交给 GPU 做并发批处理。为此，SGLang 采用了**异步流式执行（Stream Execution）**与类似 Future 的代理对象设计：
- 调用 `@sgl.function` 时，Python 解释器在一个独立线程中极速向前推进，将每个 `gen`、`select`、`fork` 操作非阻塞地提交为后台 Runtime 的**异步计算图节点**，立即返回一个状态占位句柄（`StreamExecutor`）；
- 仅当用户的 Python 代码显式读取生成结果字符串（如 `state["answer"]` 或用于常规 Python `if/else` 条件判断）时，才在读取点发生轻量同步等待；
- 这一设计使整个多分支程序（如 Tree-of-Thought 或并行摘要提取）的所有分支在尚未读取结果前便全部涌入后端调度队列，最大化批处理并发度并自动隐藏解释器端控制开销。

#### 面向闭源 API 的投机执行（API Speculative Execution）

当 SGLang 前端程序驱动无法访问内部 KV Cache 与 Logits 的闭源商业模型（如 OpenAI GPT-4）时，连续多个结构化字段原本需要多次高延迟 HTTP 往返。SGLang 创新性地在 API 后端支持**投机执行**：在第一次调用时允许模型越过模板提示词多生成一段后续 Token，前端解释器检查模型提前生成的内容是否匹配后续固定提示模板——若匹配则直接截取填入结果，免去一次完整 API 网络往返与重复输入计费。

### 2.3 RadixAttention：基于全局基数树的自动前缀缓存

为彻底解决跨越“多轮对话、Few-shot、Tree-of-Thought、RAG 与系统提示词”等任意形态下的 KV Cache 自动复用问题，SGLang 抛弃了传统引擎“请求完成即释放物理块”的模型，提出了 **RadixAttention**。

#### 1. 核心数据结构：压缩基数树（Radix Tree）

RadixAttention 在底层依然依托 PagedAttention 的等大物理 KV 块显存池，但将全局缓存索引组织为一棵**基数树（压缩前缀 Trie）**：
- **边（Edge）**：树中的每条边标注一段**变长 Token 序列**（不再限于单个 Token），避免深层前缀导致路径过长和指针跳跃开销；
- **节点（Node）**：每个节点存储对应边上 Token 序列已经计算完成的物理 KV 块指针列表，以及用于锁定保护和淘汰统计的元数据（`ref_count` 与 `last_access` 时间戳）。

#### 2. 生命周期、锁页保护与 LRU 驱逐策略

1. **持久化驻留与最长前缀匹配（Longest Prefix Match）**：当一个请求完成生成后，SGLang **不释放**其 Prompt 与生成结果对应的 KV 物理页，而是将该条完整 Token 路径插入并保留在 Radix Tree 中。当后续新请求到达时，调度器自根节点向下按 Token 匹配遍历，以 $O(L)$ 时间（按公共前缀快速比对）找到**最长公共前缀节点**，直接复用沿途全部已有 KV 页，仅对未命中的后缀 Token 执行 Prefill；若新序列在某条边的中间位置发生分叉，则在分叉点执行**边分裂（Edge Split）**操作，将原节点拆分为父子两个节点。
2. **引用计数锁页（`inc_lock_ref` / `dec_lock_ref`）**：正在执行 Prefill 或 Decode 的在飞（in-flight）请求绝不允许其依赖的共享 KV 页被中途驱逐。因此，请求进入运行态时沿其匹配路径向根节点递增引用计数 `ref_count`（表示该子树当前被多少在飞请求锁定）；请求完成或退出时再递减 `ref_count` 并刷新 `last_access` 时间戳。
3. **LRU 递归驱逐（LRU Eviction）**：当 GPU 物理显存池空闲页不足以分配给新请求或 Decode 增长时，触发驱逐器：系统仅从当前**所有 `ref_count == 0` 的未锁定叶子节点**中，依据 `last_access` 选出**最近最少使用（LRU）**的叶子节点，将其占用的物理 KV 页归还空闲池并从树中摘除；若其父节点因此变成新的无子节点且 `ref_count == 0` 的叶子，则继续纳入下一轮候选队列递归淘汰。

#### 3. 缓存感知调度（Cache-Aware Scheduling）

在引入前缀树之后，传统的**先来先服务（FCFS）**调度器在混合多租户负载下会导致严重的**缓存抖动（Cache Thrashing）**：假设系统依次收到来自不同共享前缀集合 $A$ 和 $B$ 的交替请求流 $A_1, B_1, A_2, B_2, \dots$，且显存一次仅够驻留一个前缀集合。若按 FCFS 严格交替调度，每次切换都会迫使系统驱逐刚建好的另一集合前缀树，导致命中率暴跌至接近零。

SGLang 提出**缓存感知调度器**：在每个调度周期内，计算等待队列中各请求与当前基数树的**最长匹配前缀长度（Matched Prefix Length）**，并**优先按最长匹配前缀降序调度请求**（仅当无法匹配或需防止冷请求长期饿死时配合公平老化机制）。这一策略自然将共享同一前缀的请求聚簇（Cluster）连续执行，显著压低驱逐颠簸并最大化前缀命中率。在理论分析上，Zheng 等人指出：在单机或简单场景中，该调度器对总缓存命中数给出了有界近似保证（在标准模型下保持接近最优的缓存局部性）。

### 2.4 压缩有限状态机（Compressed FSM）：跳跃式受限结构化解码

针对 JSON Schema、正则表达式与 CFG（上下文无关文法）等受限解码场景，常规方案（如 Outlines）的工作流程是：提前将正则/语法编译为有限状态机（FSM），在每步 Decode 采样之前查询当前状态节点允许转移的合法字符/Token 集合，构造二进制 Logit Mask 将非法 Token 概率置零（$-\infty$）后采样。尽管保证了 $100\%$ 语法合法性，但该过程仍需逐 Token 串行运行模型。

#### 奇异转移链压缩与 Jump-Forward 机制

SGLang 观察到，绝大多数结构化输出格式（尤其是 JSON 对象）中充斥着大量**确定性语法骨架**（例如字段键名 `{"city": "`、分隔符 `", "population": `、闭合括号 `}`）。在 FSM 状态图中，这些片段表现为一连串**出度严格为 $1$ 的状态节点**——即不管模型内部概率分布如何，唯一合法的后继路径已经完全确定（称为**奇异转移链，Singular Transition Chains**）。

SGLang 对 FSM 执行图压缩优化：
1. **边压缩（Edge Compression）**：离线/编译期扫描 FSM，将所有连续的单一合法转移边合并为一条标注有完整多字符（进而映射为多 Token）字符串的**跳转边（Jump-Forward Edge）**；
2. **跳跃前向（Jump-Forward Decoding）**：当解码进程进入一个经过压缩的确定性跳转状态时，运行时直接暂停逐 Token 采样循环，**把整条跳转边上的确定性字符串拼接到当前已生成序列中**，将其作为一个小规模连续块送入模型执行**单步 Prefill（或并入下一批前向传播）**以一次性补齐该片段对应的全部 KV Cache，随后直接将 FSM 状态推进至下一个存在多分支选择的自由生成节点。

#### 分词边界对齐挑战（Tokenization Boundary Misalignment）

Jump-Forward 在 BPE / SentencePiece 等子词分词器（Tokenizer）下必须精细处理一个隐蔽陷阱：**模型实际自回归输出的 Token 边界，往往跨过语法分隔符与内容字符粘连**（例如模型可能将 `": "` 合并为一个 Token，或将 `"` 与后续英文单词首字母合并为一个 Token ` "Alice`）。如果简单按字符串拼接并在跳转后强行把后续字符串独立分词，会造成分词序列与正常自回归采样不一致，从而扭曲模型真实条件概率分布甚至引发生成退化。

SGLang 通过维护准确的**字符到 Token 前缀匹配与必要时的边界回退重分词（Re-tokenization）**机制解决这一难题：在跳转前检查已生成文本末尾字符与待跳转骨架的合并边界，确保拼接后的整体字符串重新分词与流式推进一致，在保留 **数学等价解码质量** 的前提下彻底消除无效 Decode 步。

### 2.5 NeurIPS '24 核心实证评估结果

Zheng 等人在 LLaMA-7B / 70B、Mixtral-8x7B（MoE）与 LLaVA-v1.5-7B（多模态）上，构建了覆盖广泛现实应用的 LMP 基准测试套件（包括 MMLU 5-shot、HellaSwag、Tree-of-Thought 24点求解、文档摘要与并行提炼、JSON Schema 解码、多轮对话、RAG 流水线与 ReAct Agent 工具调用），并将 SGLang 与 **vLLM（v0.2）**、**Guidance**、**LMQL** 及 **Outlines** 进行系统对比：

1. **端到端吞吐最高提升 $6.4\times$**：在多分支控制流、Few-shot 评测（大量共享示例前缀）、多轮对话与 Tree-of-Thought 任务中，得益于 RadixAttention 消除重复 Prefill 与前端流式异步流水线释放高并发批处理，SGLang 相比当时的 vLLM 和 Guidance 取得 **$1.5\times$–$6.4\times$ 的吞吐提升**。
2. **结构化 JSON 解码提速近 $2\times$**：在严格 JSON Schema 抽取任务上，Compressed FSM 的 Jump-Forward 机制相比普通逐 Token 掩码基线（Outlines / vLLM+FSM）直接跳过了 $30\%$–$50\%$ 的前向 Decode 步数，实现 **$1.6\times$–$2.3\times$** 的吞吐与延迟改进，且准确率与无损基线完全一致。
3. **Cache-Aware Scheduling 消融收益**：在混合前缀并发流中，开启缓存感知调度相比纯 FCFS 调度将 RadixAttention 前缀命中率从不到 $20\%$ 拉升至 $75\%$–$95\%$ 以上，端到端完成时间缩短超过 $2\times$；同时系统引入队列等待计数与防饿死权重，确保冷门前缀请求不会无限期延迟。
4. **低运行时开销**：在 LLaMA-70B 与高并发压力下，RadixTree 匹配与节点分裂/驱逐引入的 CPU 元数据开销仅占总推理时间的 **不到 $1\%$**，而并发树共享带来的额外 HBM 节省使系统能稳定维持更大批大小。

---

## 三、双引擎技术范式对比与课程体系演进桥梁

PagedAttention（vLLM）与 SGLang 分别从**底层系统资源虚拟化**与**高层程序–运行时协同设计**两个维度重塑了现代 LLM 推理引擎的技术标准：

| 对比维度 | PagedAttention / vLLM (`arXiv:2309.06180`) | SGLang (`arXiv:2312.07104`) |
| :--- | :--- | :--- |
| **核心隐喻与出发点** | **操作系统虚拟内存与分页**：把动态变长的 KV Cache 映射为固定尺寸非连续物理块 | **编译器/语言与运行时协同设计**：把多步、有状态、受约束的 LMP 提升为一等执行对象 |
| **解决的核心瓶颈** | 连续预分配导致的内部碎片、保留浪费与外部碎片（浪费高达 60%–80%） | 无状态请求边界导致的跨轮/跨分支前缀重算，以及受限解码的确定性 Token 空转 |
| **KV 共享与复用机制** | 请求内/组内显式拓扑共享（Parallel Sampling / Beam Search）与块级 Copy-on-Write | **RadixAttention** 全局压缩基数树，统一跨请求与跨程序分支的隐式/显式复用，配合 LRU 驱逐 |
| **调度与解码加速** | FCFS + All-or-Nothing 序列组抢占（Swapping vs Recomputation） | **Cache-Aware Scheduling**（防抖动聚簇）+ **Compressed FSM**（Jump-Forward 跳步）+ 流式异步执行 |
| **代表性性能提升** | 相比 FasterTransformer / Orca 取得 **$2\times$–$4\times$ 吞吐提升**，显存浪费 $< 4\%$ | 相比 vLLM / Guidance / Outlines 取得最高 **$6.4\times$ 吞吐提升**，JSON 解码提速 ~$2\times$ |

### 演进脉络：从 Lecture 3 通向后续全栈课程与 MiniEngine 实战

这两篇论文奠定的架构底座将在本课程后续模块中不断深化与扩展：
- **批处理与 PD 分离（L05–L06）**：在 PagedAttention 实现高效混合批的基础上，Lecture 5 回溯 Orca 迭代级调度，Lecture 6（DistServe / SarathiServe / Dynamo）则进一步剖析混合 Prefill 与 Decode 在同一批中互相干扰时如何通过 Chunked Prefill 或 PD 分离实现 TTFT/TPOT 解耦；
- **工业级演进与上下文分层（L08–L10）**：Lecture 8（Ying Sheng / RadixArk）揭示 SGLang 如何通过**零开销异步重叠调度器**与 **DP Attention + EP** 压榨 H100/B200 极限；Lecture 9（Mooncake / Strata）与 Lecture 10（FlashInfer）则专门攻克“RadixTree 超出单卡 HBM 容量向 DRAM/SSD 扩展时的分层 I/O 碎片”以及“Paged KV 分块访存时的模板化高性能内核”；
- **CS349D-MiniEngine 官方编程里程碑**：在课程实战代码库中，**Milestone 2**（`miniengine/kv_memory_pool.py`）要求你亲手实现基于预分配固定页池与 `SCRATCH_PAGE = 0` 的 PagedAttention 与 CUDA Graph 捕获；**Milestone 3**（`miniengine/radix_cache.py`）则要求你在页池之上完整构建页对齐的 `RadixCache`（包含 `match_prefix`、`inc_lock_ref`/`dec_lock_ref`、分配期按需 LRU 驱逐及进阶 Decode OOM **Retraction** 抢占恢复）。
