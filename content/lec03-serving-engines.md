在 Stanford CS349D（Spring 2026，*AI Inference Infrastructure*）的课程体系中，第 3 讲（Mon Apr 6：**Serving Engines**）承接 [Lecture 02：分布式推理并行](../lec02-parallelism/) 的跨设备切分与屋顶线分析，将工程视角聚焦于单实例（或单个张量并行组）内部的**推理服务引擎**设计。服务引擎直接决定给定 GPU 显存预算下系统能够承载的最大并发批大小、跨请求前缀复用率以及受限结构化生成的有效吞吐。

本讲精读两篇确立现代开源大模型推理引擎架构基石的必读论文：**PagedAttention / vLLM**（SOSP 2023，[`arXiv:2309.06180`](https://arxiv.org/abs/2309.06180)）与 **SGLang**（NeurIPS 2024，[`arXiv:2312.07104`](https://arxiv.org/abs/2312.07104)），并直接对应课程实战项目 CS349D-MiniEngine 中的 [Milestone 2：Paged KV 与编译加速](../milestone2-paged-kv/) 与 [Milestone 3：分块预填充与 Radix 缓存](../milestone3-chunked-radix/)。下文完整展开两篇论文的问题诊断、数学建模、核心数据结构、调度与内核优化、实证评估结果，以及 MiniEngine 源码级的工程落地规范。

---

## 1. PagedAttention 与 vLLM：面向 LLM 服务的高效显存管理（Required 1）

**核心文献**：Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica（UC Berkeley），*Efficient Memory Management for Large Language Model Serving with PagedAttention*，Proceedings of the 29th Symposium on Operating Systems Principles（SOSP 2023），[`arXiv:2309.06180`](https://arxiv.org/abs/2309.06180)。

### 1.1 研究动机：自回归推理的显存墙与批处理吞吐瓶颈

现代大语言模型（Large Language Model, LLM）以**自回归**（Autoregressive）方式逐 Token 生成文本：给定输入提示词序列 $(x_1, x_2, \dots, x_n)$，推理引擎依次经历两个计算与访存特征迥异的阶段：

1. **提示词预填充阶段**（Prefill / Prompt Phase）：一次性并行处理全部 $n$ 个输入 Token，计算所有 Transformer 层的 Key 与 Value 投影向量并缓存，随后采样生成首个输出 Token $x_{n+1}$。该阶段矩阵乘批量大、算术强度高，通常属于**计算受限**（Compute-Bound）。
2. **自回归解码阶段**（Decode / Generation Phase）：每一步仅将上一步刚生成的单个 Token $x_{n+t-1}$ 送入模型，计算其 Query/Key/Value 向量，并与全部历史 $n+t-1$ 个 Token 的 Key/Value 缓存执行注意力计算，进而采样 $x_{n+t}$，直至命中 `<EOS>` 或触达最大输出长度上限。该阶段每步需要从 GPU HBM 搬运全量模型权重，但仅对每个请求执行 1 个 Token 的前向计算，属于典型的**显存带宽受限**（Memory-Bandwidth-Bound）。

在带宽受限的 Decode 阶段，多个并发请求共享同一次模型权重 HBM 读取，因此**尽可能扩大并发批大小**（Batch Size）是提升算术强度、压榨 GPU 吞吐的核心手段。然而，缓存历史注意力状态的 **KV Cache** 在显存占用与生命周期上呈现出极为棘手的系统特性：

#### KV Cache 体积的精确建模

对于层数为 $N_{\text{layers}}$、KV 注意力头数为 $H_{\text{kv}}$、单头维度为 $d_h$、数据类型字节宽度为 $b_{\text{kv}}$（FP16 / BF16 下 $b_{\text{kv}} = 2\text{ B}$）的 Transformer 模型，单条长度为 $L$ 的序列所占用的全层 KV Cache 字节量为：

$$M_{\text{kv}}(L) = 2 \cdot N_{\text{layers}} \cdot H_{\text{kv}} \cdot d_h \cdot b_{\text{kv}} \cdot L$$

以论文重点剖析的 **OPT-13B / LLaMA-13B**（标准多头注意力 MHA，$N_{\text{layers}} = 40$，$H_{\text{kv}} d_h = d_{\text{model}} = 5120$，FP16 精度 $b_{\text{kv}} = 2\text{ B}$）为例：
- 单个 Token 的全层 KV Cache 体积为 $2 \times 40 \times 5120 \times 2\text{ B} = 819{,}200\text{ B} = 800\text{ KB}$；
- 单条达到最大序列长度 $L = 2048$ 的请求，其 KV Cache 体积高达 $2048 \times 800\text{ KB} = 1.68\text{ GB}$（论文中记约 $1.7\text{ GB}$）。

在一张 **NVIDIA A100 40GB** GPU 上部署 13B FP16 模型时，显存占用大致呈三段式分布：
- **模型权重**：约 $26\text{ GB}$（占总显存约 $65\%$），在服务期间恒定不变；
- **动态 KV Cache 空间**：约 $12\text{ GB}$（占总显存约 $30\%$ 以上），用于承载全部并发请求的动态上下文状态；
- **前向激活缓冲与框架开销**：不足 $2\text{ GB}$（$< 5\%$），且仅在单步执行期间短暂存活。

由此可见，KV Cache 空间直接决定了系统并发上限。更致命的是，KV Cache 具有**高度动态且长度不可预测**的生命周期：引擎在请求进入系统时仅知道输入 Prompt 长度，完全无法预先知晓模型何时会生成 `<EOS>`，请求可能在 20 个 Token 后结束，也可能一路增长至 2048 个 Token。

### 1.2 传统连续分配引擎的三重显存浪费定量诊断

在 vLLM 提出之前，以 **FasterTransformer** 与 **Orca**（OSDI 2022，详见 [Lecture 05：批处理演进](../lec05-batching/)）为代表的早期推理系统直接复用 PyTorch / TensorFlow 的标准张量抽象，强制要求每条请求的 KV Cache 必须存放在一块**物理地址连续的 GPU 显存缓冲区**中。由于在每次 Decode 步重新申请更大连续缓冲区并执行全量拷贝的代价过高，传统引擎只能在请求接纳时按模型允许的最大可能序列长度（如 `max_seq_len = 2048`）或按预设桶尺寸静态预留连续显存。

Kwon 等人在真实在线推理轨迹上对传统连续分配器进行了细粒度追踪，揭示了一个惊人的事实：**在现有主流引擎中，仅有 $20.4\%$ 至 $38.2\%$ 的 KV Cache 显存真正存储了有效 Token 状态，高达 $61.8\%$ 至 $79.6\%$ 的显存被结构性浪费。** 这种显存黑洞由三类相互叠加的机制造成：

| 浪费类型 | 产生机理 | 典型规模与系统后果 |
| :--- | :--- | :--- |
| **保留槽位**（Reserved Slots） | 为正在运行的请求预留、留待未来可能生成但当前尚未写入的连续尾部槽位 | 在请求的整个生命周期内被持续独占锁定，哪怕此时其他排队请求急需显存也无法借用 |
| **内部碎片**（Internal Fragmentation） | 因无法预知 `<EOS>` 出现位置，按最大长度静态预分配的连续缓冲区在请求提前结束后，未曾写入的尾部空间随请求销毁而彻底作废 | 在实际平均总长度（如 400–750 Token）远低于上限（2048 Token）的线上流量中，静态预留直接白白消耗超半数显存 |
| **外部碎片**（External Fragmentation） | 在支持变长连续分配的系统（如按长度分桶或 Orca 变长预留）中，不同请求申请和释放的连续块尺寸各异，导致空闲显存被切割为大量不相邻的细碎空洞 | 即使全局空闲显存总和足以容纳新请求，却因找不到足够大的单块连续区间而被迫拒绝调度 |

为全面评估传统连续分配的天花板，Kwon 等人在论文中构造了三个不同严格程度的 Orca 对比基线：
- **Orca（Oracle）**：假设系统拥有“先知”能力，提前精确获知每个请求最终生成的输出长度，仅按精确最终长度连续预留（消除了内部碎片，但依然存在保留槽位与外部碎片）；
- **Orca（Pow2）**：按大于等于真实长度的最小 2 的幂次方预留连续显存（最多浪费约 $50\%$ 内部碎片）；
- **Orca（Max）**：现实系统默认做法，统一按模型最大上下文上限 `max_seq_len` 预留。

即便是在现实中无法实现的理想基线 **Orca（Oracle）** 下，保留槽位与外部碎片依然吞噬了可观显存；更进一步，当应用采用 **Parallel Sampling**（并行采样，同一提示词生成多条候选回答）或 **Beam Search**（束搜索）等高级解码算法时，连续张量布局迫使引擎为每条独立分支复制完整的前序 KV Cache，使得显存冗余进一步成倍恶化。

### 1.3 PagedAttention 算法与虚拟内存分页架构

受经典操作系统**虚拟内存**（Virtual Memory）与**分页机制**（Paging）的启发，vLLM 提出了 **PagedAttention** 注意力算法与底层块管理架构，彻底打破“逻辑序列连续”必须对应“物理显存连续”的刚性耦合。

#### 操作系统虚拟内存与 vLLM 分页映射对照

| 操作系统虚拟内存概念 | vLLM / PagedAttention 对应抽象 | 工程语义 |
| :--- | :--- | :--- |
| 进程（Process） | 生成序列 / 请求（Sequence / Request） | 拥有独立的逻辑地址空间视图 |
| 虚拟页（Virtual Page） | **逻辑 KV 块**（Logical KV Block） | 按固定块大小 $B$ 顺序切分的逻辑 Token 切片（编号 $0, 1, 2, \dots$） |
| 物理页帧（Physical Frame） | **物理 KV 块**（Physical KV Block） | GPU HBM 全局显存池中大小完全一致的离散物理存储块 |
| 页表（Page Table） | **块表**（Block Table） | 记录每个逻辑块映射的 `physical_block_idx` 以及该块已写入有效 Token 数 `num_filled` |
| 写时复制（Copy-on-Write） | **块级 CoW**（Block-level CoW） | 依托物理块引用计数 `ref_count`，多条序列只读共享历史物理块，仅在追加写入未满共享尾块时按需复制 |
| 换页（Swapping） | **KV 块换出 / 重算**（Swap / Recompute） | 物理块池枯竭时挂起低优先级请求，将其物理块换出至 CPU DRAM 或丢弃后重新 Prefill |

#### PagedAttention 精确数学定义

传统自回归单步注意力计算假设历史 Key 矩阵 $K = (k_1, \dots, k_i) \in \mathbb{R}^{i \times d_h}$ 与 Value 矩阵 $V = (v_1, \dots, v_i) \in \mathbb{R}^{i \times d_h}$ 连续排布。在 PagedAttention 中，我们将历史序列按固定**块大小**（Block Size）$B$ 切分为 $M = \lceil i / B \rceil$ 个 KV 块。第 $j$ 个逻辑块（$j \in \{1, \dots, M\}$）对应的物理 Key 块 $K_j \in \mathbb{R}^{B \times d_h}$ 与 Value 块 $V_j \in \mathbb{R}^{B \times d_h}$ 分别包含连续 $B$ 个 Token 的键值向量（尾块 $j = M$ 仅前 $i - (M-1)B$ 个槽位有效）：

$$K_j = \big(k_{(j-1)B+1},\; \dots,\; k_{jB}\big), \qquad V_j = \big(v_{(j-1)B+1},\; \dots,\; v_{jB}\big)$$

记第 $i$ 步的 Query 向量为 $q_i \in \mathbb{R}^{1 \times d_h}$。PagedAttention 在执行时无需将非连续物理块拷入连续缓冲区，而是直接通过块表指针 $\text{block\_table}[j]$ 跳转到第 $j$ 个物理块地址，分块计算第 $j$ 块对应的归一化注意力权重行向量 $A_{ij} = (a_{i,(j-1)B+1}, \dots, a_{i,jB}) \in \mathbb{R}^{1 \times B}$ 及最终输出向量 $o_i \in \mathbb{R}^{1 \times d_h}$：

$$A_{ij} = \frac{\exp\!\left(\dfrac{q_i K_j^T}{\sqrt{d_h}}\right)}{\displaystyle\sum_{t=1}^{M} \exp\!\left(\dfrac{q_i K_t^T}{\sqrt{d_h}}\right) \mathbf{1}_B}, \qquad o_i = \sum_{j=1}^{M} A_{ij} V_j$$

其中 $\mathbf{1}_B \in \mathbb{R}^{B \times 1}$ 为全 $1$ 列向量（尾块中未填充的空槽位在 Softmax 前置掩码为 $-\infty$）。展开为逐 Token 标量累加形式即为：

$$a_{i,(j-1)B+\tau} = \frac{\exp\!\left(q_i k_{j,\tau}^T / \sqrt{d_h}\right)}{\displaystyle\sum_{t=1}^{M} \sum_{\tau'=1}^{B} \exp\!\left(q_i k_{t,\tau'}^T / \sqrt{d_h}\right)}, \qquad o_i = \sum_{j=1}^{M} \sum_{\tau=1}^{B} a_{i,(j-1)B+\tau}\, v_{j,\tau}$$

在 GPU 内核执行层面，PagedAttention 结合数值稳定的 **Online Softmax**（或分块最大值归约）直接遍历各物理块完成 $q_i K_j^T$ 与 $A_{ij} V_j$ 的片上累加，全程零中间全局张量拼接拷贝。

#### 请求全生命周期的块表动态映射示例

假设块大小 $B = 4$，全局物理块池维护空闲物理块列表。一条请求输入了 7 个 Prompt Token（如 `"Four score and seven years ago our"`）：

1. **Prefill 阶段**：输入长度为 7，所需逻辑块数为 $\lceil 7 / 4 \rceil = 2$。Block Manager 从空闲列表按需分配 2 个物理块（例如物理块 `7` 与物理块 `1`，无需相邻）：
   - 逻辑块 `0` $\to$ 物理块 `7`（写入前 4 个 Token，`num_filled = 4`，已满）；
   - 逻辑块 `1` $\to$ 物理块 `1`（写入后 3 个 Token，`num_filled = 3`，剩余 1 个槽位空闲）。
2. **Decode 第 1 步**（生成第 8 个 Token `"fathers"`）：调度器检查逻辑块 `1` 尚有空槽位，直接将该 Token 的 K/V 写入物理块 `1` 的第 4 个槽位，`num_filled` 更新为 4，**不申请新物理块**。
3. **Decode 第 2 步**（生成第 9 个 Token `"brought"`）：逻辑块 `1` 已满，Block Manager 为逻辑块 `2` 按需分配一个新物理块（例如物理块 `3`），写入第 1 个槽位（`num_filled = 1`）。

#### 碎片上界推导与块大小 $B$ 的系统权衡

在按需分页分配模型下：
- **外部碎片严格为 $0$**：所有物理块尺寸完全相同且可任意互换，释放任意物理块后即可立即分配给任意新请求；
- **保留槽位浪费严格为 $0$**：引擎绝不提前为尚未生成的未来 Token 预留物理块；
- **仅存在尾块内部碎片**：只有每条序列的**最后一个逻辑块**可能未填满，浪费的槽位数均匀分布在 $\{0, 1, \dots, B-1\}$，期望单序列浪费为 $\frac{B-1}{2}$ 个 Token。对于平均总长度为 $\bar{L}$ 的请求流，期望显存浪费率为：

$$W(B, \bar{L}) = \frac{(B - 1) / 2}{\bar{L} + (B - 1) / 2}$$

代入典型值 $B = 16$、$\bar{L} \approx 400$，期望内部碎片率仅为 $\frac{7.5}{407.5} \approx 1.84\%$，在几乎所有真实负载中总显存浪费率被压低至 **$4\%$ 以下**（相比传统系统 $61.8\%$–$79.6\%$ 的浪费实现了一个数量级以上的压缩）。

块大小 $B$ 的选择本质上是在**内部碎片 / 共享粒度**与**GPU 访存效率 / 页表开销**之间寻找平衡点：
- **$B$ 过小**（如 $B = 1$ 或 $4$）：尾块内部碎片趋近于 0，但 Block Table 条目数按 $O(L/B)$ 暴增，且每个物理块内连续 Token 过少，导致 GPU Warp 难以填满并行计算单元与实现高效合并访存，内核循环控制开销显著上升；
- **$B$ 过大**（如 $B = 128$ 或 $256$）：页表极小且块内访存高度连续，但期望尾块内部碎片按 $O(B)$ 线性放大，同时降低了跨请求前缀共享的对齐命中粒度。

SOSP '23 消融实验表明，**$B = 16$ 与 $B = 32$** 在全系列测试集上处于最佳帕累托拐点（vLLM 默认 $B = 16$，CS349D-MiniEngine 默认 `--page-size 32`）。

### 1.4 内存共享与块级写时复制（Copy-on-Write, CoW）

逻辑块与物理块之间的间接寻址天然支持**多对一映射**——多条逻辑序列可以将各自的逻辑块表项指向同一组物理块。vLLM 在每个物理块元数据上维护整型引用计数 **`ref_count`**，实现了跨序列零拷贝内存共享与细粒度块级 **Copy-on-Write**（写时复制）：

1. **并行采样**（Parallel Sampling）：针对同一个输入 Prompt 同时采样生成 $k$ 条独立候选输出（例如 OpenAI API 中的 `n = 4` 或代码生成 `Best-of-N`）：
   - Prefill 完成后，全部 $k$ 条分支的逻辑块映射完全一致，对应 Prompt 物理块的 `ref_count` 初始化为 $k$；
   - 进入 Decode 第 1 步，各分支各自采样出不同 Token 并准备追加写入：
     - 若 Prompt 的最后一个逻辑块已填满（`num_filled == B`），则所有 Prompt 物理块自动转为只读共享，每条分支只需各自申请一个新物理块写入新 Token；
     - 若 Prompt 的最后一个逻辑块未填满且 `ref_count > 1`（例如 $B=4$、Prompt 长 7，尾块 `1` 尚余 1 个槽位），第 1 条尝试写入的分支触发**块级 CoW**：Block Manager 分配一个新物理块（如物理块 `3`），将物理块 `1` 中已有的 3 个 Token KV 拷贝至物理块 `3`，将原物理块 `1` 的 `ref_count` 减 1，将该分支的块表项改指物理块 `3` 并写入第 4 个槽位；后续分支依次触发 CoW，直至最后一条分支发现此时原块 `ref_count == 1`，便可直接**原地写入**无需再拷贝！
2. **束搜索**（Beam Search）：在束宽为 $k$ 的束搜索中，每一步从 $k$ 条现有候选扩展出多个子分支，按累积对数概率筛选出新的前 $k$ 条存活路径：
   - 存活路径不仅共享原始 Prompt 块，还沿着动态演化的解码树共享此前各步生成的共同祖先物理块；
   - 被淘汰的候选分支仅需对其独占物理块递减 `ref_count`，计数归零即瞬间回收至空闲池；
   - 这一机制彻底根除了传统连续引擎每一步为了重组存活 Beam 而执行高达数 GB 的全量历史 KV 张量搬运拷贝的顽疾。
3. **共享前缀**（Shared Prefix）：对于拥有共同长系统提示词（System Prompt）或固定 Few-shot 示例的多条独立用户请求，服务引擎可预先计算该共享前缀的 KV 块并将其冻结（保留物理块供只读映射），后续请求直接将其前段逻辑块指向这些物理块，仅对用户差异化输入执行 Prefill。

论文定量评估显示，在复杂解码场景（Parallel Sampling / Beam Search）下，块级内存共享与 CoW 可在消除碎片之外**额外节省 $37.6\%$ 至 $55.2\%$ 的 KV Cache 显存**。

### 1.5 抢占调度与恢复机制：Swapping vs. Recomputation

正因为 vLLM 取消了按最坏长度 `max_seq_len` 静态预留显存的做法，当大量活跃请求在 Decode 阶段同时持续生成时，全局物理块池仍可能遭遇瞬时耗尽。此时调度器必须触发**抢占**（Preemption）——暂时驱逐部分正在执行的请求以回收物理 KV 块，保障其余请求继续推进至完成，待显存释放后再恢复被抢占的请求。

#### 调度顺序与 All-or-Nothing 原子抢占原则

- **FCFS 正常接纳 + LIFO 反向抢占**：vLLM 在常规排队中遵循**先来先服务**（First-Come, First-Served, FCFS）防止早期请求饥饿；一旦发生物理块枯竭，优先抢占**最新到达**（已投入计算最少）的请求。
- **Sequence Group 全有或全无抢占**（All-or-Nothing Preemption）：对于 Parallel Sampling 或 Beam Search 等由多条共享物理块的序列组成的请求组（Sequence Group），调度器必须将整组序列作为一个不可分割的原子单元同时抢占或同时恢复。原因在于：如果仅抢占组内一条分支，它与同组其他活跃分支共享的物理块 `ref_count` 仍然大于 0，无法释放出预期物理块，反而会导致系统反复抢占却无法解困。

#### 两种恢复路径的代价模型与拐点分析

被抢占请求释放 GPU 物理块后，vLLM 设计了两种互补的恢复机制：

1. **换出至 CPU 内存**（Swapping）：当触发抢占时，Block Manager 将受害请求占用的全部物理块通过 PCIe 异步拷贝（`cudaMemcpyAsync`）至主机 CPU DRAM 中的预留交换空间；当 GPU 空闲块恢复充足时，再将其换回 GPU 显存，随后无缝恢复 Decode。CPU 交换区容量上限受限于物理块总数配置，避免主机内存耗尽。
2. **丢弃并重计算**（Recomputation）：直接释放受害请求的全部物理块归还空闲池，将受害请求此前已经生成的全部输出 Token 拼接在原始 Prompt 末尾，构造成一条新的待 Prefill 序列放回等待队列头部；当重新获得调度时，通过一次高并行的 Prefill 前向传播一次性重新计算整条序列的完整 KV Cache。

假设受害请求总长度为 $L$，块大小为 $B$，共有 $M = \lceil L / B \rceil$ 个物理块，则两种恢复路径的延迟代价对比可由物理硬件参数直接刻画：
- **Swapping 代价**：需要跨 PCIe 执行一次“GPU $\to$ CPU 换出”加一次“CPU $\to$ GPU 换入”，双向总传输字节量为 $2 M_{\text{kv}}(L)$，但受限于每个离散块独立发起传输的有效 PCIe 带宽 $B_{\text{PCIe}}^{\text{eff}}(B)$：

$$T_{\text{swap}}(L, B) \approx \frac{2 \cdot M_{\text{kv}}(L)}{B_{\text{PCIe}}^{\text{eff}}(B)} + 2 M \cdot t_{\text{launch}}$$

- **Recomputation 代价**：在 GPU 上执行一次长度为 $L$ 的并行 Prefill 前向计算（算力受限，且无需跨 PCIe 传输），时间约为单步高算力利用率矩阵乘耗时：

$$T_{\text{recomp}}(L) \approx \frac{2 P \cdot L + 2 N_{\text{layers}} d_{\text{model}} L^2}{F_{\text{GPU}}^{\text{eff}}}$$

Kwon 等人通过系统级微基准剖析了二者的性能拐点：
- **小块尺寸**（$B < 16$）：每个物理块仅包含数 KB 至数百 KB 数据，Swapping 退化为大量零碎小包 PCIe 传输，有效带宽 $B_{\text{PCIe}}^{\text{eff}}(B)$ 远低于理论峰值，此时 **Recomputation 显著快于 Swapping**；
- **中等块尺寸**（$B = 16$ 至 $32$，即 vLLM 生产默认区间）：Recomputation 与 Swapping 延迟处于同一量级，但在常规序列长度与单步高并发重算下，Recomputation 既不受 PCIe 带宽争抢制约，又无需占用主机侧海量 DRAM 换出空间，表现更为稳健；
- **大块尺寸且超长序列**（$B \ge 64$ 且 $L$ 极大）：单块体积足够打满 PCIe 有效带宽，同时 Prefill 二次项注意力重算成本上升，Swapping 开始取得优势。

### 1.6 分布式张量并行架构与 GPU 融合内核优化

#### 中心化控制面 + 分布式执行面（张量并行协同）

针对必须跨多张 GPU 采用 Megatron-LM 风格**张量并行**（Tensor Parallelism, TP）部署的超大模型（如 OPT-66B / OPT-175B），每张 GPU Worker 仅切分保存属于自己那部分注意力头的 KV Cache。vLLM 采用**单中心调度控制器 + 多分布式执行 Worker** 的清晰解耦架构：

- **全局唯一元数据真相源**：中心节点的 Scheduler 与 Block Manager 统一管理全集群唯一的逻辑块 $\to$ 物理块映射表（Block Table）。由于同一计算步中所有 TP Worker 同步处理完全相同的请求批次，所有 GPU 上的物理块编号严格保持一一同步。
- **零 KV 数据跨卡同步**：在每个解码步开始前，中心控制器仅需向各 GPU Worker 广播极轻量级的控制元数据（本步调度序列 ID、输入 Token ID、整型 Block Table 以及写入槽位索引）。各 GPU Worker 本地的 Cache Engine 依据同一套整型索引直接并行读写各自 HBM 中的物理块分片，控制面与执行面之间完全不需要传输任何 KV 张量。

#### 面向非连续分页访存的三大 CUDA 内核优化

由于原始 FasterTransformer 等内核只支持连续 KV 张量，vLLM 围绕非连续块寻址设计了三项关键底层 CUDA 优化：

1. **融合 Reshape 与块写入**（Fused Reshape and Block Write）：在每层自注意力投影算出新 Token 的 Key/Value 之后，直接将形状重排（Reshape）与按 `slot_mapping` 写入离散物理块的操作融合为单个 CUDA 内核，消除一次额外的全局显存读写往返。
2. **Warp 级并行读块与 128-bit 合并访存**（Memory Coalescing）：在自定义 PagedAttention 内核中，将不同物理块的读取任务并行分派给 Thread Block 内的不同 GPU Warp；同时在单个物理块内部，精心设计物理 Key 缓存张量的内存排布为 `(num_blocks, num_kv_heads, head_dim // x, block_size, x)`（其中 `x = 16 // sizeof(dtype)`，FP16 下 `x = 8`），使同一个 Warp 内的相邻线程在单条指令周期内沿 `x` 维连续执行 **128-bit 向量化合并访存**，最大化 HBM 带宽利用率。
3. **融合块级拷贝**（Fused Block Copy）：当同一步中触发多次块级 Copy-on-Write 或跨块迁移时，如果逐块调用 `cudaMemcpyAsync` 会产生严重驱动发射开销。vLLM 将同一批中所有 `(src_block, dst_block)` 拷贝对打包送入单个自定义融合拷贝内核批量并行执行。

> **算子微基准税 vs. 端到端吞吐红利**：即便经过上述深度优化，在单算子微基准测试中，由于每次访存需先查 Block Table 做间接寻址以及分块 Softmax 归约引入的额外寄存器与控制流开销，vLLM 原生 PagedAttention 内核相比高度调优的连续访存 FasterTransformer 内核仍存在约 **$20\%$ 至 $26\%$ 的单算子延迟开销**。但这一算子级微损耗在整个端到端前向传播中占比极小，而分页管理将并发批大小放大 $2\times$ 至 $5\times$ 所释放的吞吐收益远远盖过了这层内核税。

### 1.7 SOSP '23 实证评估结果与架构局限性

Kwon 等人在 Google Cloud NVIDIA A100（40GB / 80GB）集群上，使用 **OPT-13B、OPT-66B、OPT-175B** 以及 **LLaMA-13B**，在 **ShareGPT**（真实多轮长对话，输入输出长度均值大、方差极高）与 **Alpaca**（短指令问答）两大真实数据集上系统评测了 vLLM 与 FasterTransformer、Orca（Oracle / Pow2 / Max）：

1. **常规单样本解码吞吐**（Basic Sampling）：在维持同等低归一化延迟（Normalized Latency，即端到端请求延迟除以生成 Token 数）的 SLA 约束下，vLLM 相比理想先知基线 **Orca（Oracle）** 依然实现 **$1.7\times$ 至 $2.7\times$** 的吞吐提升，相比 **Orca（Max）** 与 **FasterTransformer** 实现 **$2\times$ 至 $4\times$** 的主流吞吐优势；在序列长、长度方差大的 ShareGPT 轨迹上，相比静态最大预留基线甚至可达 **$22\times$** 的峰值吞吐增益。
2. **有效并发批大小实测**：在 OPT-13B 评测中，FasterTransformer 受限于静态预留与请求级批处理，平均并发批大小仅停留在 **1.4 至 2.2**；Orca（Max）提升至 **4 至 8**；而 vLLM 将平均并发批大小直接拉升至 **30 至 40 以上**，使 GPU 彻底摆脱极度饥饿的低并发泥潭。
3. **复杂解码场景**（Parallel Sampling & Beam Search）：在 `n = 4` 或 `n = 6` 的并行采样与束搜索负载中，块级共享与 CoW 额外节省 **$37.6\%$ 至 $55.2\%$** 的 KV 显存，推动吞吐相比 Orca 跃升 **$2.3\times$ 至 $4.8\times$**。
4. **块大小消融实验**：对比 $B \in \{8, 16, 32, 64, 128\}$ 验证了 $B = 16$ 与 $B = 32$ 在全部模型和负载下稳定处于最优性能平台。

#### vLLM / PagedAttention 原始论文遗留的三项结构性局限

从后续 CS349D 课程演进视角审视，SOSP '23 版 vLLM 暴露了三项关键系统瓶颈，直接催生了后续多讲的核心工作：
1. **无跨请求持久化前缀复用**：原始 vLLM 在一条请求生成结束后即刻释放其全部物理 KV 块，无法在多轮对话、RAG 或 Agent 多分支调用间自动复用共同前缀的 Prefill 计算——这正是 **SGLang / RadixAttention** 攻克的首要战场；
2. **间接寻址内核开销与格式异构**：原生 PagedAttention 内核存在约 $20\%$–$26\%$ 的微基准开销，且难以统一适配前缀树、滑动窗口与混合块稀疏注意力——后续由 [Lecture 10：高效注意力内核（FlashInfer）](../lec10-efficient-attention/) 提出可组合块稀疏模板加以根治；
3. **细粒度分页加剧跨层存储 I/O 碎片**：当长上下文 KV Cache 超出单卡 HBM 容量需要向 CPU DRAM / SSD 分层换出或跨节点 RDMA 传输时，离散小块页会引发严重的碎片化小包 I/O——这一难题将在 [Lecture 09：长上下文缓存管理（Mooncake / Strata）](../lec09-context-management/) 中得到专门解决。

---

## 2. SGLang：结构化语言模型程序的前后端协同执行引擎（Required 2）

**核心文献**：Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng（UC Berkeley / Stanford University），*SGLang: Efficient Execution of Structured Language Model Programs*，Advances in Neural Information Processing Systems（NeurIPS 2024），[`arXiv:2312.07104`](https://arxiv.org/abs/2312.07104)。

### 2.1 研究动机：从孤立单轮请求到复合语言模型程序（LMPs）

随着 LLM 应用从简单的单轮问答迅速演进为 **Agent 工具调用循环**、**检索增强生成**（RAG）、**思维树**（Tree-of-Thought）、**自洽多路径投票**（Self-Consistency）以及严格遵循 **JSON Schema** 的结构化信息抽取，应用层向模型发送的不再是互不相干的孤立 Prompt，而是包含复杂控制流、动态分支并行、跨步状态共享与形式化语法约束的**语言模型程序**（Language Model Programs, LMPs）。

然而，传统推理技术栈将“前端编排框架”（如 LangChain、Guidance、LMQL、AutoGen）与“后端推理引擎”（如 vLLM、TensorRT-LLM）硬生生割裂在**无状态的 HTTP 请求边界**两侧：前端将复合程序逐句拆解成彼此孤立的文本请求发送，后端引擎对整个程序的控制流、状态继承关系及输出语法结构一无所知。这种前后端割裂直接造成两大系统级性能灾难：

1. **海量冗余前缀重复计算**（Redundant KV Computation）：多轮对话逐轮追加的历史上下文、Few-shot 基准测试中成百上千条样本共享的示范前缀、RAG 系统中同一批检索文档被多个子问题反复引用、以及思维树 / Agent 并行分叉探索的共同推理路径，在无状态引擎中每次请求结束即销毁 KV Cache，迫使 GPU 反复重算高昂的 $O(L^2)$ Prefill。
2. **受限结构化解码的逐 Token 串行空转**（Wasted Decoding Steps on Deterministic Tokens）：当任务要求输出严格符合正则表达式或 JSON Schema 时，常规掩码解码框架（如 Outlines / Guidance）在每个 Decode 步仅通过计算合法 Token 集合构建 Logit Mask，将非法 Token 概率置为 $-\infty$。然而，在输出完全确定的固定语法骨架（如 `{"name": "`, `", "score": `）时，模型仍被迫一字一顿地反复搬运数十 GB 权重执行低效的自回归 Decode 步。

**SGLang 的核心设计哲学**在于**协同设计前端嵌入式领域特定语言**（Frontend DSL）**与后端高性能运行时**（Backend Runtime），打破无状态请求隔离壁垒，将程序级的数据依赖、并行分支结构与形式化语法直接下沉为底层显存复用与算子跳跃加速。

### 2.2 前端嵌入式 DSL、流式异步执行与 API 投机执行

SGLang 将 LMP 原语轻量级地嵌入 Python 中，开发者通过 `@sgl.function` 装饰器编写结构化模型程序。核心原语及其与后端运行时的协同映射如下表所示：

| 前端原语 / 语法 | 编程语义 | 后端运行时协同机制 |
| :--- | :--- | :--- |
| `s += "..."` | 向当前上下文状态 `s` 追加静态文本提示词或变量 | 标记为可共享 Token 序列片段并映射入全局基数树 |
| `s += sgl.gen("var", max_tokens=..., stop=..., regex=...)` | 触发自回归生成并将结果绑定至命名槽位 `"var"`，支持长度、停止词及正则 / JSON 语法约束 | 若附带 `regex` 或 JSON Schema，自动编译并挂载 **Compressed FSM** 启用跳跃解码 |
| `s += sgl.select("choice", choices=[...])` | 计算一组候选选项在当前上下文下的条件对数概率并择优返回 | 复用共同前缀 KV，将所有候选后缀打包并行打分 |
| `forks = s.fork(n)` | 将当前上下文状态零拷贝逻辑分叉为 $n$ 条独立并行执行流 | 共享截至分叉点的全部 RadixTree 物理 KV 页，并发发射 $n$ 条分支进入批调度队列 |
| `sgl.image(img)` / `sgl.video(vid)` | 在对话上下文中插入多模态图像 / 视频视觉编码输入 | 将视觉 Token 序列纳入统一的前缀缓存与连续批处理管线 |

以下是一段典型的 SGLang 多分支结构化分析程序示例，直观展示了 `fork`、`gen`（含正则约束）与 `select` 的组合用法：

```python
import sglang as sgl

@sgl.function
def multi_dimensional_essay_judge(s, essay):
    s += "Please evaluate the following essay:\n" + essay + "\n"
    # 逻辑分叉 3 条并行评估流，共享长文章 essay 的全部 Prefill KV Cache
    forks = s.fork(3)
    dimensions = ["clarity", "originality", "evidence"]
    for f, dim in zip(forks, dimensions):
        f += f"Evaluate the {dim} in JSON format:\n"
        f += sgl.gen(
            "critique",
            max_tokens=128,
            regex=r'\{"score": [1-5], "reason": "[^"]+"\}',
        )
    # 汇总各分支结果（仅在此处读取 f["critique"] 时发生按需同步）
    for f, dim in zip(forks, dimensions):
        s += f"Dimension ({dim}): " + f["critique"] + "\n"
    s += "Final verdict: " + sgl.select("verdict", choices=["Accept", "Revise", "Reject"])
```

#### 解释器–运行时流式异步执行（Interpreter-Runtime Pipelining）

如果在标准同步 Python 解释器中执行上述程序，主线程会在第一个 `forks[0]` 的 `sgl.gen(...)` 处彻底阻塞等待 GPU 返回文本，导致后续两条独立分支无法被提前提交给后端合并批处理，并发度瞬间退化为 1。

SGLang 创新地采用**流式异步执行模型**（Stream Execution）与类似 Future 的代理句柄（`StreamExecutor`）：
- 调用 `@sgl.function` 时，解释器在独立后台线程中极速向前推进 Python 控制流，遇到 `gen`、`select`、`fork` 等原语时**非阻塞地向后端运行时提交异步执行节点**，并立即返回一个尚未就绪的状态句柄；
- 只有当用户的 Python 代码显式读取具体生成文本（例如访问 `f["critique"]` 进行字符串拼接或执行常规 Python `if/else` 分支判断）时，解释器才在该同步点阻塞等待后端返回结果；
- 因此，在多分支 Tree-of-Thought、并行文档摘要或 Agent 批量探索程序中，全部并发分支得以第一时间齐刷刷涌入后端调度队列，实现最大化的 GPU 批处理合并，并自动隐藏前端解释器开销。

#### 面向闭源商业 API 的投机执行（API Speculative Execution）

当 SGLang 前端程序驱动无法访问内部 KV Cache 与 Logits 的闭源商业模型 API（如 OpenAI GPT-4）时，连续填写多个固定模板字段原本需要多次串行 HTTP 网络往返并重复为整个上文 Prompt 付费。SGLang 在 API 后端引入**提示词级投机执行**：在第一次 API 调用时，运行时忽略中间停止模板，允许模型多生成一段额外文本；前端解释器随即校验模型多生成的文本是否命中后续程序语句中的固定提示模板——若前缀匹配，直接从单次响应中截取后续字段结果，从而省去多次网络往返延迟与重复 Input Token 计费。

### 2.3 RadixAttention：基于全局基数树的自动前缀缓存

为统一解决多轮对话、Few-shot 评测、RAG 共享文档、Tree-of-Thought 分叉以及系统提示词等所有形态下的 KV Cache 跨请求自动复用问题，SGLang 彻底放弃了传统引擎“请求完成即销毁 KV 块”的生命周期模型，提出了 **RadixAttention**。

#### 1. 核心数据结构：压缩基数树（Radix Tree）

RadixAttention 在底层沿用 PagedAttention 的等大物理 KV 块显存池，但在管理层维护一棵全局**基数树**（Radix Tree，即路径压缩的前缀字典树）：
- **边标签**（Edge Label）：树中的每条边标注一段**变长 Token ID 序列**（而非单 Token），避免数千 Token 长的公共前缀产生数千层深的链表式指针跳转；
- **节点载荷与元数据**（Node Payload & Metadata）：每个节点保存与该边 Token 序列精确对应的物理 KV 块索引列表 `pages`，以及用于并发锁页保护和缓存淘汰的两个核心字段——引用计数 **`ref_count`** 与最近访问时间戳 **`last_access`**。

#### 2. 四大核心树操作机制

1. **持久化驻留与最长前缀匹配**（Longest Prefix Match）：当一条请求完成生成后，SGLang **绝不释放**其 Prompt 与新生成 Output 对应的物理 KV 块，而是将整条完整 Token 路径插入并常驻在 Radix Tree 中。当后续新请求到达时，调度器自根节点向下按 Token 序列逐边比对，以 $O(L)$ 时间（按边长快速切片比对）找出**最长已缓存公共前缀节点**，直接复用沿途全部物理 KV 页，仅对未命中的后缀 Token 执行 Prefill。
2. **边分裂**（Edge Split）：当新插入序列或匹配路径在某条现有边的中间位置发生分叉（例如已有边为 `[A, B, C, D]`，新请求路径为 `[A, B, E, F]`）时，运行时在公共前缀末尾位置执行原子**边分裂**，将原节点拆分为父节点 `[A, B]`（持有前段物理页）与原后缀子节点 `[C, D]`（持有后段物理页），再在父节点下挂接新分支 `[E, F]`。
3. **在飞请求引用计数锁页**（`inc_lock_ref` / `dec_lock_ref`）：正在 GPU 上执行 Prefill 或 Decode 的在飞（in-flight）请求依赖其借用的共享前缀物理页，运行期间绝不允许被驱逐器回收。请求被调度接纳时，沿匹配路径自底向上直至根节点递增 `ref_count`；请求完成或退回等待队列时，沿路径递减 `ref_count` 并刷新 `last_access` 时间戳。
4. **未锁定叶节点递归 LRU 驱逐**（Recursive LRU Eviction）：当物理显存池空闲页不足以满足新请求分配或活跃请求 Decode 增长时，触发驱逐器。驱逐器从当前所有满足 **`ref_count == 0` 的未锁定叶子节点**中维护最小堆（按 `last_access` 排序），优先淘汰最久未使用的叶子节点并将其占用的物理页归还空闲池；若某叶节点被摘除后其父节点变成新的无子节点且 `ref_count == 0`，则顺势将该父节点压入候选堆继续递归淘汰，直至释放出足够页数。

下面给出 RadixAttention 核心查找、分裂与递归 LRU 驱逐逻辑的精简算法伪代码：

```python
import heapq
import time

class RadixNode:
    def __init__(self, key=(), pages=(), parent=None):
        self.key = list(key)          # 边上的变长 Token 序列
        self.pages = list(pages)      # 对应的物理 KV 块索引列表
        self.parent = parent
        self.children = {}            # 首 Token (或首页键) -> RadixNode
        self.ref_count = 0            # 锁定该子树的在飞请求计数
        self.last_access = time.monotonic()

def match_prefix(root: RadixNode, tokens: list[int]):
    node = root
    matched_pages = []
    pos = 0
    while pos < len(tokens):
        child = node.children.get(tokens[pos])
        if child is None:
            break
        # 计算当前边与剩余 tokens 的最长公共前缀长度 lcp
        lcp = common_prefix_len(child.key, tokens[pos:])
        if lcp < len(child.key):
            # 在边中间分叉：执行边分裂（按页边界对齐）
            split_node = split_edge(child, lcp)
            matched_pages.extend(split_node.pages)
            node = split_node
            pos += lcp
            break
        matched_pages.extend(child.pages)
        node = child
        pos += lcp
    return matched_pages, pos, node

def evict_lru(root: RadixNode, num_pages_needed: int, free_pool: list[int]) -> int:
    # 收集所有 ref_count == 0 的未锁定叶子节点构建按 last_access 排序的最小堆
    heap = []
    for leaf in iter_unlocked_leaves(root):
        heapq.heappush(heap, (leaf.last_access, id(leaf), leaf))

    freed = 0
    while freed < num_pages_needed and heap:
        _, _, leaf = heapq.heappop(heap)
        if leaf is root or leaf.ref_count > 0 or leaf.children:
            continue
        free_pool.extend(leaf.pages)
        freed += len(leaf.pages)
        parent = leaf.parent
        del parent.children[leaf.key[0]]
        # 若父节点沦为新的未锁定叶节点，递归加入淘汰候选堆
        if parent is not root and not parent.children and parent.ref_count == 0:
            heapq.heappush(heap, (parent.last_access, id(parent), parent))
    return freed
```

#### 3. Prefix Caching 对 Prefill FLOPs 与 TTFT 的定量削减模型

设一条新到达请求的完整输入序列长度为 $L = L_{\text{hit}} + L_{\text{miss}}$，其中 $L_{\text{hit}}$ 为 RadixTree 命中的已缓存前缀长度，$L_{\text{miss}}$ 为未命中的增量后缀长度，定义前缀命中率 $\eta_{\text{hit}} = L_{\text{hit}} / L$：
- **线性投影与 FFN 计算量**：仅需对 $L_{\text{miss}}$ 个新 Token 执行 $QKV$、$W_O$ 与 FFN 投影，计算量从 $O(L d^2)$ 严格缩减至 $O(L_{\text{miss}} d^2)$；
- **因果自注意力计算量**：全量重算需覆盖完整下三角矩阵面积 $\frac{1}{2} L^2$，而增量 Prefill 仅需计算 $L_{\text{miss}}$ 个新 Query 对全部历史 $L_{\text{hit}}$ 个已缓存 Key 与自身 $L_{\text{miss}}$ 个因果 Key 的**梯形注意力区域**：

$$\text{FLOPs}_{\text{attn}}^{\text{radix}} \propto 2 N_{\text{layers}} d_{\text{model}} \left(L_{\text{hit}} L_{\text{miss}} + \frac{1}{2} L_{\text{miss}}^2\right)$$

在绝大多数常规上下文长度下（线性投影与 FFN 主导 Prefill 耗时），首字延迟（TTFT）随未命中比例近似线性缩减，且生成的条件概率分布与全量重算在数学上**完全等价**（零精度损失）：

$$\frac{\text{TTFT}_{\text{radix}}}{\text{TTFT}_{\text{full}}} \approx \frac{L_{\text{miss}}}{L_{\text{hit}} + L_{\text{miss}}} = 1 - \eta_{\text{hit}}$$

#### 4. 缓存感知调度（Cache-Aware Scheduling）

在引入持久化前缀树后，传统推理引擎默认的**先来先服务**（FCFS）调度策略会在多租户混合工作负载下引发严重的**缓存抖动**（Cache Thrashing）。

考虑一个直观的对抗场景：系统同时服务两个各自带有庞大共享系统提示词前缀的应用 $A$ 和 $B$，且 GPU HBM 剩余显存一次仅够容纳其中一个前缀集合。若到达队列按 $A_1, B_1, A_2, B_2, \dots, A_k, B_k$ 交替排列：
- 在 **FCFS 调度**下，执行 $A_1$ 加载前缀 $A$ $\to$ 执行 $B_1$ 迫使驱逐前缀 $A$ 并加载前缀 $B$ $\to$ 执行 $A_2$ 又驱逐前缀 $B$ 并重算前缀 $A$……整个系统的缓存命中率暴跌至 **$0\%$**；
- 在 **SGLang 缓存感知调度**下，调度器在每个调度步为等待队列中的所有请求计算其与当前基数树的**最长匹配前缀长度**（Longest Shared Prefix Match Length），并按匹配长度**降序排列**优先调度（将相同前缀簇的请求 $A_1, A_2, \dots, A_k$ 连续聚簇执行完毕，再统一切换至 $B_1, B_2, \dots, B_k$）。

Zheng 等人在论文中从组合优化角度对批量静态请求下的前缀树调度进行了形式化分析：给定一批请求形成的公共前缀树，最优缓存复用顺序等价于对树的深度优先遍历（DFS）聚簇顺序；而 SGLang 的在线**最长匹配前缀优先**启发式在标准缓存容量模型下可实现接近最优的缓存局部性（对可实现的缓存命中收益具备有界近似保证，在静态树遍历下可达到至少 $1/2$ 的近似比界）。为防止高频热门前缀导致冷门请求长期饿死，生产调度器同时叠加基于等待时间的**老化权重**（Aging / Starvation Prevention），在最大化吞吐与保障尾部 TTFT 公平性之间取得平衡。

### 2.4 压缩有限状态机（Compressed FSM）与跳跃式受限解码

在工具调用、结构化数据抽取与代码生成等任务中，应用常使用正则表达式或 JSON Schema 严格约束模型输出语法。以 **Outlines** 为代表的常规受限解码方案虽然能够保证 $100\%$ 语法合法性，但其执行方式存在根本效率瓶颈：离线将正则/文法编译为确定性有限状态机（Deterministic Finite Automaton, FSM），在每一个自回归 Decode 步查询当前状态节点允许转移的合法 Token 集合，构造词表级二进制 Logit Mask 将非法 Token 的 Logits 置为 $-\infty$ 后再采样——这意味着**哪怕接下来的连续 15 个字符完全没有任何自由选择余地，模型依然要逐 Token 串行执行多次完整前向传播**。

#### 1. 奇异转移链压缩与 Jump-Forward 解码机制

SGLang 洞察到：在 JSON Schema 等结构化格式中，大量输出内容属于**完全确定的语法骨架**（如字段名 `{"summary": "`、分隔符 `", "confidence": `、布尔与闭合结构等）。反映在 FSM 状态转移图上，这些骨架表现为一连串**出度严格等于 1** 的单向链式状态节点——论文称之为**奇异转移链**（Singular Transition Chains）。无论模型内部神经网络给出何种概率分布，经过掩码后唯一合法的后继路径在编译期就已完全敲定。

SGLang 对 FSM 实施图压缩与跳跃解码两步优化：

1. **离线边压缩**（Edge Compression）：扫描编译后的 FSM 状态图，将所有连续的奇异转移节点折叠合并为一条单一的**跳转边**（Jump-Forward Edge），边上直接标注整段确定的多字符字符串（例如 `", "confidence": `）。
2. **运行时跳跃前向**（Jump-Forward Decoding）：解码过程中，一旦 FSM 状态落入一条压缩跳转边的起点，引擎立即暂停低效的逐 Token 采样循环：
   - 直接将该跳转边携带的整段确定性字符串拼接到已生成序列末尾；
   - 将这段新增字符串分词后作为一次**批量单步 Prefill**（或直接并入下一轮前向批次）一次性完成整段文本的 KV Cache 计算；
   - 将 FSM 状态直接推进至跳转边终点（即下一个出度 $>1$、需要模型真正做语义自由生成的节点），恢复正常解码。

#### 2. 受限解码步数压缩的定量模型

设目标结构化输出总长度为 $L_{\text{out}}$，其中比例 $\rho \in (0, 1)$ 的 Token 落在确定性语法骨架中，压缩后每条奇异跳转边平均跨越 $m$ 个 Token（典型 JSON 键名与标点骨架下 $m \approx 4\text{–}8$）。传统掩码方案必须执行 $L_{\text{out}}$ 次串行 Decode 前向步，而启用 Compressed FSM 跳跃解码后，所需前向步数缩减为：

$$N_{\text{steps}}^{\text{FSM}} = (1 - \rho) L_{\text{out}} + \frac{\rho}{m} L_{\text{out}} = \left(1 - \rho + \frac{\rho}{m}\right) L_{\text{out}}$$

举例而言，在字段密集的 JSON 抽取任务中（设 $\rho = 0.5$，$m = 5$），模型前向传播步数直接减少 $40\%$；由于自回归 Decode 步数在带宽受限区近乎线性决定单请求生成延迟，系统吞吐与端到端延迟随之获得近线性跃升。

#### 3. 分词边界对齐陷阱（Tokenization Boundary Misalignment）

在现代 BPE / SentencePiece 子词分词器（Tokenizer）体系下，Jump-Forward 解码隐藏着一个极易破坏输出质量的微妙陷阱：**真实自回归逐 Token 采样产生的子词切分边界，往往会跨越语法分隔符与自由文本内容发生粘连合并**。

例如，假设模型自由生成的英文值以引号结尾，紧接 JSON 语法骨架 `", "age": `。在标准自回归过程中，BPE 分词器很可能将末尾字符与标点合成为一个跨边界 Token（如 `",` 或 `":`），或者将后继自由文本的开头空格/引号与首字母合并为一个 Token（如 `"Alice` 或 ` 42`）。如果运行时草率地将跳步字符串独立分词并生硬拼接在旧 Token 序列之后，就会产生与模型训练分布偏离的异常分词序列（Out-of-Distribution Tokenization），进而显著扭曲条件概率分布甚至引发生成质量退化。

SGLang 通过**细粒度字符–Token 边界校验与按需局部回退重分词**（Re-tokenization）彻底化解这一难题：在执行字符串拼接跳转前后，检查已生成序列末尾 Token 与跳转骨架边界是否存在更长的合法合并子词；若触发边界错位，仅需将受影响的极少数（通常 1–2 个）尾部 Token 与跳转字符串合并重新分词，并在随后的单步 Prefill 中连同该重分词片段一并刷新 KV 状态。该机制在消除无效 Decode 步的同时，严格守住了**数学等价无损生成质量**的底线。

### 2.5 NeurIPS '24 实证评估结果与系统权衡

Zheng 等人在 **LLaMA-7B / 70B**、**Mixtral-8x7B**（MoE 架构）与 **LLaVA-v1.5-7B**（多模态视觉语言模型）上，围绕涵盖现实复合工作流的综合 LMP 评测套件（MMLU 5-shot、HellaSwag、Tree-of-Thought 24 点推理、多维度文档并行提炼与摘要、JSON Schema 严格抽取、多轮对话、RAG 流水线以及 ReAct Agent 工具调用），全面对比了 **SGLang** 与 **vLLM（v0.2）**、**Guidance**、**LMQL** 及 **Outlines**：

1. **端到端吞吐最高提升 $6.4\times$**：在 Few-shot 评测、多轮对话、Tree-of-Thought 与多分支文档提炼等共享前缀密集且具备分支并行的 LMP 任务上，RadixAttention 复用与前端异步流式流水线协同发力，使 SGLang 相比同期 vLLM 与 Guidance 取得 **$1.5\times$ 至 $6.4\times$** 的吞吐提升。
2. **结构化 JSON 解码提速近 $2\times$**：在严格遵循复杂 JSON Schema 的抽取基准上，Compressed FSM 的 Jump-Forward 机制直接跳过了 **$30\%$ 至 $50\%$** 的前向 Decode 步，相比常规逐 Token 掩码基线（Outlines / vLLM+FSM）实现 **$1.6\times$ 至 $2.3\times$** 的吞吐与延迟提升，且任务准确率与无损基线完全一致。
3. **缓存感知调度消融收益**：在多前缀混合到达的并发测试流中，启用 Cache-Aware Scheduling 将 RadixAttention 前缀命中率从纯 FCFS 下的 **不足 $20\%$** 拉升至 **$75\%$ 至 $95\%$ 以上**，将端到端任务完成时间缩短超过 **$2\times$**。
4. **极低的运行时元数据开销**：在 LLaMA-70B 与高并发压力下，RadixTree 路径匹配、边分裂、锁页维护与 LRU 驱逐带来的 CPU 侧管理开销仅占总推理墙钟时间的 **不到 $1\%$**。

#### SGLang 原始架构的三项工程权衡

1. **缓存局部性与长尾公平性的权衡**：激进的最长匹配前缀优先调度能把吞吐推向极限，但若缺乏严格的老化提升（Aging）或公平性配额，冷门前缀请求可能在高负载下遭遇严重排队饥饿与 P99 TTFT 恶化；
2. **字节/字符级边界维护复杂度**：对于高度灵活的上下文无关文法（CFG）与动态词表，离线 FSM 压缩与边界重分词的工程实现复杂度显著高于无约束解码；
3. **单卡 HBM 容量上限**：当多租户长对话与企业级 RAG 文档库总规模远远超过单节点 GPU 显存时，纯 HBM 内的 RadixTree 仍会频繁发生淘汰抖动，必须向多级分层缓存（HBM $\to$ CPU DRAM $\to$ NVMe SSD）与集群前缀感知路由演进（详见 [Lecture 08：SGLang/RadixArk 生产演进](../lec08-sglang-guest/)、[Lecture 09：长上下文缓存管理](../lec09-context-management/) 与 [Lecture 14：前缀感知路由](../lec14-routing-balancing/)）。

---

## 3. CS349D-MiniEngine 官方工程落地对照（Milestone 2 & 3）

在 Stanford CS349D 课程实战仓库（[`CS349D-miniengine`](https://github.com/stanford-mast/CS349D-miniengine)）中，PagedAttention 与 RadixAttention 并非纸上谈兵，而是被提炼为两份结构高度清晰的核心模块源码骨架。理解其中的工程不变量，是打通“学术论文 $\to$ 生产推理引擎”的关键一步。

### 3.1 Milestone 2：`KVMemoryPool` 与页对齐 PagedAttention 契约

在 [Milestone 1](../milestone1-batching/) 的朴素批处理实现中，每个 Decode 步都通过 `torch.cat` 动态拼接增长每条请求的 KV 张量，既造成严重的 PyTorch 分配器碎片与指针漂移，又缺乏全局显存预算上限导致高并发下不可控 OOM。**Milestone 2**（`miniengine/kv_memory_pool.py`）要求将其全面替换为**静态预分配分页 KV 显存池**：

```python
class KVMemoryPool:
    SCRATCH_PAGE = 0  # 永久保留页：永不分配给真实请求，专门吸收 CUDA Graph Padding 写入

    def __init__(self, num_pages, page_size, num_layers, num_kv_heads, head_dim, dtype, device):
        # 页主序张量布局 (Page-Major Layout)，生命周期内指针地址恒定不变
        shape = (num_pages, page_size, num_kv_heads, head_dim)
        self.k_caches = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        self.v_caches = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        # 空闲页表跳过 0 号保留页，实际可用页数为 num_pages - 1
        self._free: list[int] = list(range(1, num_pages))
```

该实现精准体现了生产引擎的四项核心设计决策：

1. **页主序张量布局与零转置内核对接**：每层预分配形状为 `(num_pages, page_size, num_kv_heads, head_dim)` 的固定 `K/V` 张量池。该布局与 `flash-attn` 库的 `flash_attn_varlen_func`（用于无 Padding 打包变长 Prefill）和 `flash_attn_with_kvcache`（用于分页 Decode）所期望的 `block_table` 寻址布局 **100% 匹配**，在注意力内核边界实现零 `reshape`、零 `transpose` 开销。
2. **扁平化全局槽位映射写入**：将前两维展平为 `view(-1, num_kv_heads, head_dim)` 后，任意 Token 对应的全局槽位索引为 $\text{slot\_mapping} = \text{page\_idx} \times \text{page\_size} + \text{offset}$，单条 `index_copy_` 即可直接将新算出的 K/V 精准写入物理页槽位。
3. **指针恒定性与 `SCRATCH_PAGE = 0` 保留页**：预分配池在引擎启动后永不重分配，满足 **CUDA Graph 捕获对张量设备指针地址恒定不变的刚性要求**。更精妙的是，由于 CUDA Graph 仅针对离散捕获批大小（如 $B \in \{1, 2, 4, 8, 16, 32\}$）回放，当实际活跃请求数为 11 时必须回放 $B=16$ 的图，多出的 5 个 Padding 槽位仍会向 KV Pool 写入无效 K/V——专用保留页 **`SCRATCH_PAGE = 0`** 专门用作这些 Padding 写入的安全垃圾吸收槽，彻底杜绝垃圾数据静默覆写真实请求 KV 状态或引发非法访存。
4. **确定性显存预算推导**（`from_budget`）：给定静态显存预算 `bytes_budget`（由 `--mem-fraction-static` 推导）及 CLI 可调参数 `--page-size`（默认 32），按单页全层字节数计算总页数：

$$\text{bytes\_per\_page} = 2 \cdot N_{\text{layers}} \cdot H_{\text{kv}} \cdot \text{page\_size} \cdot d_h \cdot b_{\text{kv}}, \qquad N_{\text{pages}} = \left\lfloor \frac{\text{bytes\_budget}}{\text{bytes\_per\_page}} \right\rfloor$$

### 3.2 Milestone 3：`RadixCache` 不变量与 Decode OOM Retraction

**Milestone 3**（`miniengine/radix_cache.py`）在 `KVMemoryPool` 之上叠加 `--prefill-chunk-size` 分块预填充与 SGLang 风格的 `RadixCache` 前缀树，明确规定了四项工业级工程不变量：

```python
class RadixNode:
    __slots__ = ("parent", "children", "key", "pages", "ref_count", "last_access")

@dataclass
class MatchResult:
    matched_pages: list[int] = field(default_factory=list)
    matched_tokens: int = 0
    last_node: RadixNode | None = None
```

1. **严格页对齐匹配**（Page-Aligned Matching）：强制任意 `RadixNode` 满足 `len(key) % page_size == 0` 且 `len(pages) == len(key) // page_size`，`match_prefix` 绝不返回半页命中。如果允许不同请求共享同一物理页的前半段，两条请求在向该页后半段写入各自不同的后缀 Token 时会立刻发生数据冲突，且破坏 FlashAttention 分页元数据假设。
2. **Prompt + Generation 联合缓存**：请求完成时不仅缓存输入 Prompt，还将模型生成的完整输出 Token 拼接一并调用 `insert_and_return(tokens, pages)` 插入基数树，确保多轮对话下一轮带着上轮回复回来时能够直接命中历史回复。若多个并发请求同时计算了相同前缀，后插入者会通过 `redundant_pages` 返回值识别出树中已存在的重复页，并立即归还给 `KVMemoryPool` 防止显存泄漏。
3. **锁页保护与分配期按需驱逐**（Eviction-on-Allocate）：缓存树持有的页**不在** `KVMemoryPool._free` 中。活跃请求通过与 SGLang 同名的 `inc_lock_ref` / `dec_lock_ref` 沿匹配路径维护 `ref_count`（记录子树中被锁定的叶节点数）。仅当 `pool.allocate(n)` 发现空闲页不足时，才自动回调 `cache.evict(n)` 按 `last_access` 淘汰未锁定 LRU 节点，释放对应物理页供本次分配使用。
4. **Decode 期显存枯竭与 Retraction**（进阶挑战）：即便启用了分块预填充与前缀缓存，当所有在飞请求均处于 Decode 阶段持续增长、且所有缓存页均被在飞请求锁死（`num_evictable_pages() == 0`）时，下一步页分配仍会触发 OOM。标准解法是实现 **Retraction**（与 vLLM Recomputation 异曲同工）：
   - 依据启发式策略（如选择最年轻或剩余工作量最大的受害请求）从运行集合中选中 Victim；
   - 调用 `dec_lock_ref` 解除该请求对共享前缀节点的锁（**绝不可释放**仍被同批其他活跃请求锁定且 `ref_count > 0` 的共享根页），仅回收该受害者独占的私有 KV 页归还空闲池；
   - 将其已生成 Token 拼接回原始 Prompt，重置预填充进度后放回等待队列头部；
   - 若受害者恰好处于 **Chunked Prefill 执行中途**，必须一并清理其已分配但尚未插入基数树的中间私有页并安全回滚 `prefill_offset = 0`，避免页泄漏或孤儿锁计数。

---

## 4. 双引擎技术范式对比与 CS349D 课程演进脉络

PagedAttention（vLLM）与 SGLang 分别从**底层系统资源虚拟化**与**高层程序–运行时协同设计**两条正交维度，奠定了现代 LLM 推理引擎的工业标准架构：

| 对比维度 | PagedAttention / vLLM（`arXiv:2309.06180`） | SGLang（`arXiv:2312.07104`） |
| :--- | :--- | :--- |
| **核心系统隐喻** | **操作系统虚拟内存与分页**：解耦逻辑序列连续视图与非连续物理显存块 | **语言–运行时协同设计**：将多步、有状态、受约束的 LMP 提升为一等执行对象 |
| **攻克的首要瓶颈** | 静态连续预留造成的保留槽位、内部碎片与外部碎片（浪费 $61.8\%$–$79.6\%$） | 无状态 HTTP 请求边界导致的跨轮/跨分支前缀重算，以及受限解码确定性 Token 空转 |
| **KV 共享与复用机制** | 请求内 / 序列组内显式共享（Parallel Sampling / Beam Search）与块级 **Copy-on-Write** | **RadixAttention** 全局压缩基数树，统一跨请求与跨分支隐式/显式复用，配合锁页与 LRU 驱逐 |
| **核心调度与加速原语** | FCFS 正常调度 + LIFO **All-or-Nothing** 序列组抢占（Swapping vs. Recomputation） | **Cache-Aware Scheduling**（防抖动聚簇）+ **Compressed FSM**（Jump-Forward 跳步）+ 异步流式执行 |
| **代表性实证增益** | 相比 FasterTransformer / Orca 吞吐提升 **$2\times$–$4\times$**，显存浪费压低至 **$< 4\%$** | 相比 vLLM v0.2 / Guidance / Outlines 吞吐最高提升 **$6.4\times$**，JSON 解码提速约 **$2\times$** |
| **MiniEngine 实战映射** | [Milestone 2](../milestone2-paged-kv/)：`KVMemoryPool`、`SCRATCH_PAGE = 0`、打包 Prefill 与 CUDA Graph | [Milestone 3](../milestone3-chunked-radix/)：页对齐 `RadixCache`、`inc_lock_ref`/`dec_lock_ref`、Chunked Prefill 与 Retraction |

### 课程全景演进脉络

Lecture 03 构建的单机推理引擎底座，将沿着三条主线向后续 CS349D 核心专题不断延展：

1. **批处理调度与 PD 分离演进**：[Lecture 05：批处理演进](../lec05-batching/) 回溯 Orca 迭代级调度与 Clipper 自适应批处理的理论渊源；[Lecture 06：Prefill-Decode 分离](../lec06-disaggregation/)（DistServe / Sarathi-Serve / Dynamo）进一步剖析混合 Prefill 与 Decode 在同一引擎内互相干扰引发的“生成停顿”问题，通过 Chunked Prefill 或物理 PD 集群分离实现 TTFT 与 TPOT 双 SLA 解耦。
2. **工业级调度重叠、分层上下文与高性能注意力内核**：[Lecture 08：特邀报告（Ying Sheng / RadixArk）](../lec08-sglang-guest/) 深度拆解生产级 SGLang 如何通过**零开销 CPU 重叠调度器**隐藏数毫秒级调度气泡，并面向 DeepSeek MoE 落地 **DP Attention + EP**；[Lecture 09：长上下文缓存管理](../lec09-context-management/)（Mooncake / CacheGen / Strata）解决 RadixTree 溢出单卡 HBM 后的分级存储与离散页 I/O 碎片问题；[Lecture 10：高效注意力内核](../lec10-efficient-attention/)（FlashAttention 1–4 / FlashInfer）彻底扫清 PagedAttention 原始内核的间接寻址开销。
3. **多机前缀路由与多租户虚拟显存演进**：[Lecture 14：前缀感知路由与负载均衡](../lec14-routing-balancing/)（Preble）将单机 RadixTree 缓存感知调度推广至分布式多节点集群；[Lecture 18：GPU 多租户与资源隔离](../lec18-multitenancy/)（Prism / `kvcached`）则重新审视硬件虚拟内存 API，在多模型共置场景下实现跨引擎弹性 KV 显存气球回收。

---

## 5. CS349D 研讨班定量分析与批判性思考

### 思考题 1：为什么 vLLM 采用“软件页表 + 自定义内核”而非直接使用 GPU 硬件虚拟内存（`cuMemMap`）？

- **分析要点**：CUDA 虚拟内存管理 API（`cuMemAddressReserve` / `cuMemMap`）受限于 GPU 硬件页表（MMU）粒度，最小物理分配粒度通常为 **$2\text{ MB}$ 大页**。以常见 GQA 模型（如 Qwen3-8B，$L=36, H_{\text{kv}}=8, d_h=128$, BF16）计算，单个 Token 全层 KV 仅为 $144\text{ KB}$，而在单层视角下更仅有 $4\text{ KB}$——硬件 $2\text{ MB}$ 映射粒度对单层逻辑块而言过于粗糙，会造成极其严重的跨层内部碎片与低效前缀共享粒度；此外，每次动态 `cuMemMap` 涉及驱动层页表修改与 TLB 刷新开销，无法满足 Decode 阶段毫秒级高频动态增删与块级 CoW 需求。
- **架构演进反转**：但在**跨多个独立推理引擎实例共享整卡 HBM** 的多租户场景（[Lecture 18：Prism / `kvcached`](../lec18-multitenancy/)）中，实例级显存池扩容缩容的粒度天然在数十 MB 至 GB 级别且频次较低，此时启用底层 `cuMemMap` 硬件虚拟内存“气球机制”反而能实现跨进程透明弹性显存共享——这完美体现了系统设计中“粒度决定抽象层级”的第一性原理。

### 思考题 2：CS349D-MiniEngine 中 `page_size = 16` 与 `page_size = 64` 的显存容量与并发对比

考虑在单张 80 GB H100 上使用 **CS349D-MiniEngine** 部署 BF16 精度的 Qwen3-8B（权重约占 $16\text{ GB}$，设置 `--mem-fraction-static 0.85`，额外预留 $4\text{ GB}$ 给激活缓冲与 CUDA 上下文；模型结构 $N_{\text{layers}} = 36$，$H_{\text{kv}} = 8$，$d_h = 128$），线上平均请求总长度为 $\bar{L} = 384$ Token：

1. **单 Token KV 体积与总可用页数**：
   - 单 Token 全层 KV 体积：$c_{\text{kv}} = 2 \times 36 \times 8 \times 128 \times 2\text{ B} = 147{,}456\text{ B} = 144\text{ KB}$；
   - KV 静态池预算：$\text{Budget}_{\text{KV}} = 80 \times 0.85 - 16 - 4 = 48\text{ GB} \approx 5.033 \times 10^7\text{ KB}$；
   - 理论可存储总 Token 槽位数：$\lfloor 5.033 \times 10^7 / 144 \rfloor \approx 349{,}525\text{ tokens}$；
   - **`page_size = 16`**：总页数 $\lfloor 349{,}525 / 16 \rfloor = 21{,}845$ 页，扣除永久保留页 `SCRATCH_PAGE = 0` 后，**可用页数为 $21{,}844$ 页**；
   - **`page_size = 64`**：总页数 $\lfloor 349{,}525 / 64 \rfloor = 5{,}461$ 页，扣除 `SCRATCH_PAGE = 0` 后，**可用页数为 $5{,}460$ 页**。
2. **期望内部碎片率与最大并发请求数**：
   - **`page_size = 16`**：期望尾块浪费 $7.5$ Token，碎片率 $W_{16} = \frac{7.5}{384 + 7.5} = 1.92\%$，平均每请求占 $391.5$ 槽位，最大并发约 **$892$ 请求**；
   - **`page_size = 64`**：期望尾块浪费 $31.5$ Token，碎片率 $W_{64} = \frac{31.5}{384 + 31.5} = 7.58\%$，平均每请求占 $415.5$ 槽位，最大并发降至约 **$841$ 请求**（并发容量损失约 $5.7\%$，同时 Milestone 3 中 `RadixCache` 页对齐前缀匹配粒度变粗 $4\times$）。

### 思考题 3：RadixAttention 锁页引发 Decode OOM 与 Retraction 账本追踪

设 `KVMemoryPool` 共有 $1000$ 个可用页。当前有 $20$ 个多轮对话请求同时在飞（均处于 Decode 阶段），全部共享占用 $200$ 页的系统提示词根节点 $R$，且每个请求各自额外持有 $40$ 页私有历史与生成 KV：

1. **显存账本与死锁诱因**：当前已分配物理页总计 $200 + 20 \times 40 = 1000$ 页，空闲页数为 $0$。由于 $20$ 个请求全部在飞，根节点 $R$ 的 `ref_count = 20 > 0`，私有页尚未提交缓存树，故 **`num_evictable_pages() == 0`**。下一步只要任意请求的尾页写满并申请第 41 页，`pool.allocate(1)` 回调 `cache.evict(1)` 返回 0 页，立即触发 OOM。
2. **Retraction 安全回收量**：选中一条受害请求执行 Retraction 时，先调用 `dec_lock_ref` 将根节点 $R$ 的 `ref_count` 从 $20$ 递减为 $19$（仍 $> 0$，绝不可释放 $R$ 的 $200$ 页），安全回收该受害者独占的 **$40$ 页私有页**归还空闲池；同时将其已生成 Token 拼接回 `prompt_tokens` 重置进度放回等待队列。待显存充裕重新接纳该请求时，它仍可直接命中常驻的根节点 $R$，仅需重算这 $40$ 页私有上下文，将抢占恢复开销降至最低。
