---
title: L5–L6：批处理调度演进与 Prefill-Decode 分离架构
---

<div markdown="1" class="guide-hero-grid">
<div markdown="1" class="guide-card accent-blue">
<div class="guide-card-title">Lecture 5 · 批处理调度演进</div>

从 **Clipper**（NSDI 2017）的 AIMD 延迟约束自适应批处理，演进至 **Orca**（OSDI 2022）的迭代级连续批处理（Iteration-Level Scheduling）与选择性批处理（Selective Batching），彻底打破静态批处理的尾部填充浪费。
</div>
<div markdown="1" class="guide-card accent-amber">
<div class="guide-card-title">Colocated 干扰缓解</div>

**Sarathi-Serve**（OSDI 2024）量化了混合批处理中的“生成停顿（Generation Stalls）”，提出 **Chunked Prefills** 与 **Stall-Free Batching**，利用预填充计算块“搭便车”掩盖解码访存，并与 `CS349D-MiniEngine` Milestone 3 直接对应。
</div>
<div markdown="1" class="guide-card accent-green">
<div class="guide-card-title">Lecture 6 · Prefill-Decode 物理分离</div>

**DistServe**（OSDI 2024）与 **Splitwise**（ISCA 2024）揭示同置部署的双重病灶——跨阶段干扰与并行度强耦合，通过独立 P/D 池、带宽感知放置、异构硬件匹配与逐层 KV 流水传输最大化双 SLO Goodput。
</div>
<div markdown="1" class="guide-card accent-red">
<div class="guide-card-title">生产级分布式框架</div>

**NVIDIA Dynamo**（2025）以四大支柱将 PD 分离落地到超大规模推理集群：分离式 P/D 池、**SLA-Driven Inference Planner**、**KV-Aware Router** 以及 **NIXL** 非阻塞零拷贝显存直传库。
</div>
</div>

---

## <span class="step-badge">Step 1</span> GPU Roofline 瓶颈与批处理调度演进（Lecture 5）

自回归大语言模型（LLM）推理之所以必须围绕**批处理（Batching）**重构整个运行时，根源在于现代 GPU 的**算力-带宽剪刀差（Roofline 拐点）**。以 NVIDIA H100 SXM（BF16 峰值算力 $F_{\text{peak}} = 989\text{ TFLOPS}$，HBM3 带宽 $B_{\text{HBM}} = 3.35\text{ TB/s}$）为例，其硬件算术强度拐点（Ridge Point）高达：

$$I_{\text{ridge}} = \frac{F_{\text{peak}}}{B_{\text{HBM}}} \approx \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295\text{ FLOPs/Byte}$$

对于参数量为 $P$、采用 BF16（每参数 2 字节）存储权重的稠密 Transformer，一次前向传播处理 $N_{\text{tok}}$ 个新 token 时，所有线性层（QKV 投影、Output 投影与 MLP）的总计算量约为 $2 P N_{\text{tok}}$ FLOPs，权重访存量为 $2 P$ Bytes。忽略 KV Cache 访存时，线性层的算术强度为：

$$I_{\text{linear}} \approx \frac{2 P N_{\text{tok}}}{2 P} = N_{\text{tok}}\text{ FLOPs/Byte}$$

<div markdown="1" class="intuition-box">
<div class="box-label">系统本质 · 为什么 Prefill 与 Decode 处于截然不同的硬件区域</div>

- **Prefill（预填充）阶段**：单条长度 $L_{\text{in}} \ge 512$ 的 Prompt 即可使 $N_{\text{tok}} = L_{\text{in}} > I_{\text{ridge}}$，算子直接落入 **Compute-Bound（计算受限）** 区间，单请求即可拉满 Tensor Core 利用率。
- **Decode（解码）阶段**：单条请求每步仅生成 1 个 token，退化为矩阵-向量乘（GEMV），$I_{\text{linear}} \approx 1\text{ FLOP/Byte} \ll 295$，属于极端 **Memory-Bandwidth-Bound（访存带宽受限）**。只有将 $B$ 条并发请求的解码步打包成矩阵-矩阵乘（GEMM），把权重读取开销摊薄到 $B$ 个 token 上，才能将算术强度提升至 $O(B)$。
</div>

### 1.1 Clipper（NSDI 2017）：延迟 SLO 约束下的自适应批处理

**论文定位**：Crankshaw et al., *Clipper: A Low-Latency Online Prediction Serving System* (USENIX NSDI 2017) — **Lecture 5 必读论文**。

**(a) 核心瓶颈与问题**
在通用机器学习在线预测服务（如跨 TensorFlow、Caffe、PyTorch、Spark 容器部署图像分类或推荐模型）中，增大批大小 $b$ 能提高 GPU/SIMD 吞吐，但会同步增加两项延迟：请求在队列中等待凑齐批次的**排队等待延迟**，以及更大张量执行的**前向计算延迟**。静态批大小配置在低负载时会因长时间等待凑批导致 SLO 违约，在高负载下又会错失吞吐潜力；此外，异构后端还面临多副本长尾慢节点（Straggler）拖垮整体 P99 延迟的问题。

**(b) 系统架构与核心机制**
Clipper 在客户端与模型容器之间引入薄层调度代理（Model Abstraction Layer），并构建了三项核心机制：
1. **AIMD 自适应批处理（Adaptive Batching）**：借鉴 TCP 拥塞控制的**加性增、乘性减（Additive Increase, Multiplicative Decrease）**思想，在无需离线拟合硬件延迟曲线的前提下在线探测最优最大批大小 $b_{\max}$；同时结合**延迟批处理（Delayed Batching）**，当队列非空但未凑满 $b_{\max}$ 时，仅在剩余延迟预算允许的极短时间窗内短暂等待新请求到达。
2. **预测结果缓存（Prediction Caching）**：在请求进入模型队列前维护基于输入哈希的 LRU 预测缓存，对高频重复输入直接短路返回，以 $O(1)$ 内存查表替代昂贵的神经网络前向计算。
3. **慢节点缓解（Straggler Mitigation）**：在集成学习（Ensemble）或多模型组合场景下，采用“随时预测（Anytime Prediction）”机制，若某个模型副本未能在截止时间前返回，直接丢弃慢响应并基于已到达的子集输出结果，截断尾延迟。

**(c) 数学模型与成本分析**
Clipper 将单次请求的端到端延迟分解为排队凑批延迟 $T_{\text{wait}}(b)$ 与批执行延迟 $T_{\text{exec}}(b)$。对于固定结构的前馈 DNN，执行延迟近似为批大小的线性函数 $T_{\text{exec}}(b) \approx \alpha b + \beta$（其中 $\beta$ 为固定内核启动与权重读取开销，$\alpha$ 为单样本增量耗时）。在延迟预算 $T_{\text{SLO}}$ 约束下，AIMD 控制器在每个采样周期按如下规则更新最大批上限 $b_{\max}$：

$$b_{\max}^{(t+1)} = \begin{cases} b_{\max}^{(t)} + \delta, & \text{if } T_{\text{exec}}\!\left(b_{\max}^{(t)}\right) \le T_{\text{SLO}} - T_{\text{margin}} \\ \max\!\left(1,\; \left\lfloor \gamma \cdot b_{\max}^{(t)} \right\rfloor\right), & \text{otherwise} \quad (\delta \ge 1,\; \gamma \in (0, 1)) \end{cases}$$

当硬件负载波动、容器争抢或后台噪声导致某批次超时时，乘性减（如 $\gamma = 0.9$ 或 $0.5$）迅速将队列拉回安全区；平稳期则通过加性增缓慢试探吞吐上限。

**(d) 实测收益与局限性**
Clipper 在严格延迟 SLO（如 20 ms 级）下相对单样本推理实现了一个数量级的吞吐提升，同时对底层框架完全透明。但将 Clipper 直接搬到自回归 LLM 推理时会彻底失效：**Clipper 假设每次推理是无状态、固定执行时长的单次前向调用（Request-Level Execution）**；而 LLM 的单个请求由变长 Prefill 与未知步数的多轮自回归 Decode 组成，请求级批处理无法处理序列长度与完成时刻的剧烈异质性。

> **Seminar 讨论问题（Clipper）**：如果将 Clipper 的 AIMD 批大小控制器直接套用在 LLM Decode 批上限上，由于 KV Cache 长度随每轮迭代动态增长，线性模型 $T_{\text{exec}}(b) \approx \alpha b + \beta$ 的哪些假设会被破坏？是否会出现持续振荡？

---

### 1.2 Orca（OSDI 2022）：迭代级连续批处理与选择性批处理

**论文定位**：Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models* (USENIX OSDI 2022) — **Lecture 5 必读论文**。

**(a) 核心瓶颈与问题**
早期 LLM 推理系统（如 Triton + FasterTransformer）沿用请求级静态批处理（Request-Level / Static Batching），带来两类严重吞吐损失：
1. **尾部填充空洞（Trailing Slot Waste）**：同批请求的生成长度差异极大，提前输出 `<EOS>` 的短请求无法释放槽位，必须继续执行无效计算并占用显存，直到同批最长请求结束。
2. **队头阻塞（Head-of-Line Blocking）**：在旧批次完全排空之前，新到达的请求无法加入执行，即使此时 GPU 算力与显存已有大量空余，直接拉高 TTFT。
3. **变长张量不兼容**：即使想在每步动态换入新请求，处于 Prefill 的请求一次输入 $L_{\text{in}}$ 个 token、历史 KV 为 0，而不同 Decode 请求各自拥有互不相同的历史 KV 长度 $L_i$，无法简单堆叠为规则的 3D 张量送入 Attention。

**(b) 系统架构与核心机制**
Orca 通过将调度粒度从“整个请求完成”细化到“单次 Transformer 前向迭代”，提出了现代 LLM 推理引擎的两大基石：
1. **迭代级调度（Iteration-Level Scheduling / Continuous Batching）**：引擎每次仅执行**一轮（Single Iteration）**前向传播即把控制权交还调度器。调度器立即回收本轮生成 `<EOS>` 或达到最大长度的请求槽位，并在下一轮迭代直接从未调度队列中接纳新请求填补空位，使批次组成在每个 token 步动态演进。
2. **选择性批处理（Selective Batching）**：精细拆解 Transformer 层内算子的数据依赖：
   - **非 Attention 算子**（QKV 投影、Output 投影、MLP/FFN、LayerNorm/RMSNorm、残差连接）均为 **Token-Wise（逐 token 独立）** 运算，不跨序列交互。Orca 将同批中所有请求本轮待处理的 token 直接沿序列维展平拼接为统一二维矩阵 $[\sum_{i=1}^{B} n_i,\; d_{\text{model}}]$（Prefill 请求贡献 $n_i = L_{\text{in},i}$ 行，Decode 请求贡献 $n_i = 1$ 行），一次性执行高效大 GEMM。
   - **Attention 算子**则插入 `Split` 与 `Merge` 边界：拆分为逐请求独立计算各自的变长 Self-Attention（按各自 KV 长度访存），算完后再 `Merge` 回展平张量送入后续 Output 投影与 MLP。

<div markdown="1" class="formula-card">
<div class="box-label">数学推导 · 静态批处理填充浪费率（Padding / Bubble Waste）</div>

设一个静态批次包含 $B$ 条并发请求，其输出 token 长度分别为 $L_1, L_2, \dots, L_B$。静态批处理必须运行 $L_{\max} = \max_{1 \le i \le B} L_i$ 步，总计消耗 $B \cdot L_{\max}$ 个槽位-步（slot-iterations），而实际有效产出仅为 $\sum_{i=1}^{B} L_i$ 个 token，因此静态批处理的槽位浪费率为：

$$\text{Waste}_{\text{static}}(B) = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot \max_{1 \le i \le B} L_i}$$

若 $L_i$ 独立同分布服从均匀分布 $\text{Uniform}[1, L_{\text{cap}}]$，则 $\mathbb{E}[L_i] \approx \frac{1}{2} L_{\text{cap}}$ 且 $\mathbb{E}[\max_i L_i] \approx \frac{B}{B+1} L_{\text{cap}}$，当 $B$ 增大时：

$$\mathbb{E}\!\left[\text{Waste}_{\text{static}}(B)\right] \approx 1 - \frac{B + 1}{2B} \xrightarrow{B \to \infty} 50\%$$

在真实生产对话分布（如重尾分布或双峰分布）下，极少数超长回复会使 $\max_i L_i \gg \bar{L}$，静态批处理的槽位浪费率常突破 **70%–85%**。而在迭代级连续批处理下，只要等待队列非空，有效槽位利用率逼近 $100\%$，理论有效吞吐提升可达 $\frac{B \cdot \max_i L_i}{\sum_i L_i}$ 倍。
</div>

**(d) 实测收益与局限性**
在 OSDI 2022 评测中，Orca 在同等延迟下相对 FasterTransformer 实现了高达一个数量级以上的吞吐提升（在 GPT-3 175B 负载下相同延迟的吞吐最高可达 36.9×）。但 Orca 遗留了两个关键系统瓶颈，直接催生了后续两代架构：
1. **显存连续预分配碎片**：Orca 仍为每条请求预留连续的 KV Cache 缓冲区，并发上限受内部/外部显存碎片严重制约（随后由 Lecture 3 的 vLLM **PagedAttention** 解决）。
2. **Prefill-Decode 迭代间干扰**：当一个包含数千 token 的新请求以完整 Prefill 形态通过 Selective Batching 混入正在执行的 Decode 批次时，该次迭代的执行时间会从 ~20 ms 骤增至数百毫秒，所有正在解码的请求被迫整体停顿，引发严重的 **TPOT 尾延迟抖动**。

> **Seminar 讨论问题（Orca）**：Selective Batching 把 Attention 拆成逐请求 kernel 启动（在 Orca 原始实现中以多 stream 或串行方式执行），当批大小增至 $B = 256$ 且采用短序列时，Attention 阶段的 CPU kernel launch 与 GPU SM 波次碎片开销如何演变为新瓶颈？现代引擎（如 FlashInfer / FlashAttention varlen）是如何消除 `Split/Merge` 显式拷贝的？

---

### 1.3 与课程实验衔接：`CS349D-MiniEngine` Milestone 1

课程实验 **Milestone 1（Batching & Continuous Batching）** 正是对 Lecture 5 理论的最小闭环复现，分为两个递进阶段：

- **Part A（Batched Forward Pass）**：在 `miniengine/engine.py` 实现 `batched_decode(requests)`，将每条在途请求最新生成的 token 堆叠为 `(batch, 1)`，在 `miniengine/model.py` 中贯通 `attention_mask` 参数。由于尚未引入 Paged KV 显存池，需将异构长度 KV Cache（如 `[100, 200, 150]`）沿序列维填充至批次最大值 `200`（拼接新 token 后总长 `201`，掩码形状 `(batch, 1, 1, 201)`），同时**严格按每条请求的真实长度传入 `position_ids`** 以保证 RoPE 旋转位置编码正确，前向结束后再沿真实长度切片提取 `[:, :, :L, :]` 与 `[:, :, -1:, :]` 拼接。在 `Qwen/Qwen3-4B-Instruct-2507` 上，仅靠批处理把 GEMV 转为 GEMM，并发 16 即可相对串行基线取得 **5–7×** 的解码吞吐提升。
- **Part B（Iteration-Level Continuous Batching）**：重写 `miniengine/scheduler.py` 的 `step()`：Phase 1 逐条 Prefill 新接纳请求，Phase 2 将所有活跃请求（含刚完成 Prefill 的请求）统一送入 `batched_decode`，本轮结束的请求立即移出并释放槽位，下一轮即可接纳新请求。这不仅直观验证了 Orca 消除静默等待槽位、压低 TTFT 与完成尾延迟的收益，同时也直接暴露了 Phase 1 阻塞 Phase 2 的**跨阶段干扰现象**——为 Milestone 3 的 Chunked Prefill 埋下伏笔。

---

## <span class="step-badge">Step 2</span> Colocated 混合批处理的破局：Sarathi-Serve（Optional）

**论文定位**：Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve* (USENIX OSDI 2024) — **Lecture 6 选读核心论文**。

在彻底将 Prefill 与 Decode 拆到不同机器之前，系统界首先回答了一个关键问题：**能否在同置（Colocated）单引擎内，通过重构批处理调度消除 Orca 式的生成停顿？**

**(a) 核心瓶颈：生成停顿（Generation Stalls）**
Sarathi-Serve 系统性量化了连续批处理下的两难困境：
- **Prefill-Prioritizing 策略**（如早期 vLLM）：优先接纳新请求做完整 Prefill，每次长 Prefill 都会冻结所有在途 Decode 请求，产生剧烈的**生成停顿（Generation Stalls）**，直接击穿 TBT / TPOT SLO。
- **Decode-Prioritizing 策略**：等待现有 Decode 批次缩减后再运行 Prefill，则导致新请求长时间排队，击穿 TTFT SLO，且 Decode 阶段 Tensor Core 长期处于低算力利用率状态。

**(b) 核心机制：Chunked Prefills 与 Stall-Free Batching**
Sarathi-Serve 提出两项紧密耦合的调度技术：
1. **分块预填充（Chunked Prefills）**：将长度为 $L_{\text{in}}$ 的长 Prompt 切分为若干固定上限为 $C$ 个 token 的子块（Chunks），每次迭代仅计算其中一个子块，避免单次迭代独占 GPU 数百毫秒。
2. **无停顿混合批处理（Stall-Free Batching）**：为每次前向迭代设定统一的**总 Token 预算（Token Budget）** $B_{\text{tok}}$。调度器先纳入全部活跃的 $B_d$ 条 Decode 请求（共消耗 $B_d$ 个 token 预算），再利用剩余预算 $C = B_{\text{tok}} - B_d$ 装入待处理 Prompt 的一个 Prefill 子块。

<div markdown="1" class="intuition-box">
<div class="box-label">算术强度“搭便车（Piggybacking）”原理</div>

当 $B_d = 32$ 条 Decode 请求独自运行时，线性层算术强度仅 $\approx 32 \ll 295$，GPU 花费大量时间从 HBM 搬运权重，Tensor Core 大量空转。将 $C = 480$ 个 Prefill chunk token 拼入同一迭代后，总 token 数达到 $B_{\text{tok}} = 512 > I_{\text{ridge}}$：线性层权重只需从 HBM 读取**一次**即同时服务 Prefill 与 Decode！Decode 请求相当于近乎“零额外计算延迟”地搭上了 Prefill 计算块的便车，同时单轮迭代时间被严格封顶在 $T_{\text{iter}}(B_{\text{tok}})$ 以内，消除了长 Prefill 引发的 TPOT 尖峰。
</div>

**(c) 代价模型：KV Cache 重复读取膨胀与激活显存上界**
Chunked Prefill 并非免费午餐，它在节省峰值激活显存的同时引入了 **KV Cache 二次重读开销（Repeated KV Read Penalty）**：
- **激活显存收益**：单步前向的 Q 激活、Attention 中间缓冲区及 MLP 中间张量大小从 $O(L_{\text{in}})$ 严格收敛到 $O(C)$，彻底防止超长 Prompt 叠加高并发触发 CUDA OOM。
- **KV 重读代价**：若长度为 $L_{\text{in}}$ 的 Prompt 被切分为 $K = \lceil L_{\text{in}} / C \rceil$ 块，处理第 $k$ 块（$k = 1, \dots, K$）时，Attention 不仅要计算块内自注意力，还必须从 HBM 读取前 $k-1$ 块已写入的 KV Cache（共 $(k-1) C$ 个 token）。因此整个 Prefill 期间额外产生的 KV Cache 历史读取量为：

$$V_{\text{KV}}^{\text{extra}} = \sum_{k=1}^{K} (k - 1) C \cdot s_{\text{kv}} = \frac{K(K - 1)}{2} C \cdot s_{\text{kv}} \approx \frac{K - 1}{2} \cdot L_{\text{in}} \cdot s_{\text{kv}}$$

其中 $s_{\text{kv}}$ 为单 token KV Cache 字节数。可见当分块数 $K$ 过大（例如为迎合极严苛的 TPOT 而把 $C$ 压得很小）时，Prefill 阶段的 HBM 带宽读取量会膨胀 $\approx K/2$ 倍，反而拉长 TTFT 并增加 kernel launch 开销。

**(d) 与 `CS349D-MiniEngine` Milestone 3 衔接**
在 `upstream-miniengine/milestones/milestone3.md` 的 **Part A（Chunked Prefill）** 中，学生需要在 `Qwen/Qwen3-8B` + L4 GPU 环境下实现 `--prefill-chunk-size N` 参数：
- 当 `--prefill-chunk-size 0` 时，Milestone 2 的单次 packed varlen prefill 在大 `--input-len` + 高并发下会因激活张量超出空闲显存而触发 CUDA OOM；开启合理分块（如 `--prefill-chunk-size 512` 对应 `--input-len 4096` 约 8 个分块）后，不仅成功规避 OOM，还能在精度（MMLU）与常规吞吐/TTFT/TPOT 上保持无回退。
- 同时，Milestone 3 的 **Bonus（Retraction）** 揭示了同置引擎在动态解码期的另一隐性边界：即便用 Chunked Prefill 锁住了预填充激活显存，Decode 阶段未知长度的逐页增长仍可能耗尽 KV 显存池，此时必须触发抢占回退（Retraction）——挑选牺牲请求（如最年轻或剩余工作量最大的请求），释放其全部 KV 页并重新入队重算。

---

## <span class="step-badge">Step 3</span> Prefill-Decode 物理分离：DistServe 与 Splitwise（Lecture 6）

尽管 Chunked Prefill 缓解了生成停顿，但它无法根治同置部署的两个深层结构性矛盾。**Lecture 6** 的核心范式跃迁是将 Prefill 与 Decode 物理分离到独立的 GPU 池上。

### 3.1 DistServe（OSDI 2024 / `2401.09670`）：面向双 SLO Goodput 的 PD 分离与协同优化

**论文定位**：Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu et al., *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving* (OSDI 2024, arXiv `2401.09670`) — **Lecture 6 必读论文**。

**(a) 核心瓶颈：双重病灶（干扰 + 并行策略耦合）**
DistServe 指出，哪怕采用最先进的 Chunked Prefill，将 Prefill 与 Decode 同置在同一组 GPU 上仍然受制于两大本质矛盾：
1. **无法根除的跨阶段干扰（Prefill-Decode Interference）**：将 Decode 塞入 Prefill 块会增加 HBM 带宽争抢并拉长 TTFT；反过来，只要存在 Prefill 分块，单轮迭代耗时就被分块计算量拖高，迫使系统在“缩小分块保 TPOT（牺牲 Tensor Core 利用率并放大 KV 重读）”与“放大分块保吞吐（劣化 TPOT）”之间妥协。
2. **资源配比与并行策略的强制耦合（Coupled Parallelism & Resource Allocation）**：
   - **Prefill 实例**以压低 **TTFT** 为核心，单条长 Prompt 即可吃满算力，不需要大 batch；增加**张量并行度（TP）**能线性切分单请求计算时间，但在达到 TTFT SLO 后继续增大 TP 会因 AllReduce 通信而降低单卡吞吐，因此应选择“刚好满足 TTFT 的最小 TP”并把其余 GPU 用于数据并行（DP）或流水线并行（PP）扩充吞吐。
   - **Decode 实例**以压低 **TPOT** 并最大化并发为目标，单请求极度访存受限，必须尽可能放大 batch size 来摊薄权重读取。扩大 KV 显存容量以容纳大 batch 往往偏好更高的 **PP / DP**（避免跨节点 TP AllReduce 同步开销），或在极严苛 TPOT 下使用更大 TP 聚合 HBM 带宽。
   - 同置架构被迫让 P 和 D 共享同一套 `(TP, PP)` 拓扑与相同的 GPU 副本数，必然导致至少一个阶段严重偏离帕累托最优。

**(b) 系统架构与核心机制**
DistServe 将推理集群逻辑拆分为独立的 **Prefill 实例池（P-Instances）** 与 **Decode 实例池（D-Instances）**，每条请求先在 P 实例完成 Prompt 预填充并生成首个 token，随后通过高速互联将新生成的 KV Cache 异步传输至分配好的 D 实例继续自回归解码。在此基础上，DistServe 设计了**双阶段带宽感知放置与并行协同搜索算法**：
1. **高带宽集群（机内 NVLink 充裕）**：利用集群内高速互联将 P 与 D 的搜索空间**解耦**——针对目标工作负载分布 $(L_{\text{in}}, L_{\text{out}})$ 与双延迟约束 $(S_{\text{TTFT}}, S_{\text{TPOT}})$，分别枚举 P 实例和 D 实例的候选并行配置 `(TP_P, PP_P)` 与 `(TP_D, PP_D)`，通过仿真器测定单实例在满足各自 SLO 下的最大可承载请求率 $\mu_P$ 与 $\mu_D$，按流量守恒配比 $N_P \mu_P \approx N_D \mu_D$ 计算出全局每卡最大 Goodput 方案，并优先将耦合的 P/D 实例共置于同一节点内以享受 NVLink 传输。
2. **低带宽/跨节点场景**：当模型过大（如 175B）使得 P 或 D 单实例已跨节点时，DistServe 将对应流水线阶段（Stage $i$ of P 与 Stage $i$ of D）共置在同一物理节点或相邻高速链路上，保证每层 KV 仅走机内 NVLink 而不跨越瓶颈跨机网卡。

<div markdown="1" class="formula-card">
<div class="box-label">数学模型 · DistServe 双 SLO Goodput 与 KV 传输体积公式</div>

DistServe 将系统优化目标严格定义为**每卡有效吞吐（Per-GPU Goodput）**——在同时保证超过 90% 请求满足 TTFT 与 TPOT 双重 SLO 的前提下，集群单位 GPU 可承受的最大请求到达率：

$$\text{Goodput} = \max_{(N_P, N_D, \pi_P, \pi_D)} \left\{ \frac{\lambda}{N_P \cdot g_P + N_D \cdot g_D} \;\middle|\; \mathbb{P}(\text{TTFT} \le S_{\text{TTFT}}) \ge 0.9,\; \mathbb{P}(\text{TPOT} \le S_{\text{TPOT}}) \ge 0.9 \right\}$$

其中 $g_P, g_D$ 为单个 P/D 实例占用的 GPU 数，$\pi_P, \pi_D$ 为各自独立的并行策略，且受稳态流守恒约束 $N_P \cdot \mu_P(\pi_P) \ge \lambda$ 与 $N_D \cdot \mu_D(\pi_D) \ge \lambda$。

跨池迁移时，单条长度为 $L_{\text{in}}$ 的请求所需传输的 KV Cache 总字节数为（含 GQA 分组查询注意力）：

$$V_{\text{KV}}(L_{\text{in}}) = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{elem}} \cdot L_{\text{in}}$$

以 **Llama-3 70B**（$n_{\text{layers}} = 80,\; n_{\text{kv\_heads}} = 8,\; d_{\text{head}} = 128$，BF16 下 $b_{\text{elem}} = 2\text{ Bytes}$）为例，单 token KV 体积为：

$$s_{\text{kv}} = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\text{ Bytes} = 320\text{ KB/token}$$

当 $L_{\text{in}} = 4096$ 时，单请求 KV 体积为 $1.25\text{ GiB}$；在有效带宽 $B_{\text{link}}$ 下，非流水线传输耗时为 $T_{\text{xfer}} = V_{\text{KV}}(L_{\text{in}}) / B_{\text{link}}$（450 GB/s NVLink 下仅约 $2.9\text{ ms}$，而 50 GB/s 单口 IB 下约为 $25.6\text{ ms}$）。
</div>

你可以使用下方交互式测算器，直观观察 Prompt 长度 $L_{\text{in}}$、Output 长度 $L_{\text{out}}$ 以及集群互联带宽 $B_{\text{link}}$ 如何共同决定 8 节点集群的最优 **P:D 节点配比** 与 KV 迁移延迟：

<div class="interactive-widget" data-widget="cs349d-pd-goodput"></div>

**(d) 实测收益与局限性**
在 `2401.09670` 的多模型、多应用（聊天、代码补全、摘要）评测中，DistServe 相比同置 SOTA 引擎在保持 $>90\%$ 请求满足双 SLO 的前提下，能够承载高达 **7.4× 更高的请求到达率**，或在相同负载下支持 **12.6× 更严苛的延迟 SLO**。
**局限性**：DistServe 的静态 P:D 划分依赖离线稳态流量分布假设；在真实线上业务昼夜波动（例如白天以短输出 RAG 为主、夜间切换为长输出 CoT 推理）时，固定的 $N_P:N_D$ 配比会导致某一池过载而另一池算力闲置（Resource Stranding）。

> **Seminar 讨论问题（DistServe）**：当系统采用极长上下文（如 $L_{\text{in}} = 128\text{K}$）且开启前缀缓存（Prefix Caching）时，Prefill 实例只计算了未命中的后缀部分，但 Decode 实例却需要完整前缀的 KV Cache。此时 DistServe 的 KV 传输路径与全局缓存放置策略应如何重构？（提示：对比 Lecture 9 的 Mooncake 与下文 NVIDIA Dynamo。）

---

### 3.2 Splitwise（ISCA 2024 / `2311.18677`, Microsoft）：异构硬件相位拆分与逐层流水传输

**论文定位**：Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri et al., *Splitwise: Efficient generative LLM inference using phase splitting* (ISCA 2024, arXiv `2311.18677`) — **Lecture 6 选读核心论文**。

与几乎同期发表的 DistServe 侧重“同构 GPU 集群的 Goodput 与并行解耦”不同，微软的 **Splitwise** 从数据中心**硬件成本（TCO）与功耗（Power Budget）**视角切入，提出了极具互补性的系统洞见：

1. **异构硬件配对（Heterogeneous Hardware Specialization）**：实测表征表明，即便配合最先进的连续批处理，Token 生成（Decode）阶段对高端 GPU（如 H100）的峰值 Tensor Core 算力与高 TDP 功耗仍严重欠利用。Splitwise 将 Prompt 池部署在高算力机器（如 H100）上压低 TTFT，而将 Token 池部署在**成本更低、功耗更省但显存带宽/容量性价比更高的 GPU**（如 A100 或带宽优化型加速器）上，并辅以弹性 **Mixed Pool（混合池）** 吸收突发流量波动。
2. **逐层流水线 KV 传输（Layer-Wise Pipelined KV Transfer）**：为消除跨机 KV 传输对 TTFT 的串行叠加，Splitwise 不等待全部 $n_{\text{layers}}$ 预填充完毕才启动发送，而是在第 $l$ 层刚算完 K/V 投影时，立即通过后台高速互联（InfiniBand / NVLink）将该层 KV 异步推送至目标 Token 机器，与第 $l+1$ 层的 GPU 计算完全重叠。
3. **实测收益（`2311.18677`）**：在吞吐、成本与功耗三维优化目标下，Splitwise 可在**降低 20% 硬件成本的同时提升 1.4× 吞吐**；或在**相同成本与功耗预算下实现 2.35× 更高吞吐**。

---

## <span class="step-badge">Step 4</span> 生产级分布式推理架构：NVIDIA Dynamo 与 NIXL（Lecture 6）

**论文/架构定位**：NVIDIA, *Introducing NVIDIA Dynamo: A Low-Latency Distributed Inference Framework for Scaling Reasoning AI Models* (2025) — **Lecture 6 必读材料**。

**(a) 核心瓶颈：从研究原型到超大规模推理集群的鸿沟**
推理模型（Reasoning LLMs，如 DeepSeek-R1、o1/o3 类长思维链工作流）将集群推向了新边界：单请求输出长度从数百 token 飙升至数万 token，多轮 Agent 调用产生海量跨请求共享前缀，流量在“重 Prefill 的 RAG”与“重 Decode 的长链推理”之间剧烈摆动。静态 PD 分离（如原始 DistServe）以及基于集合通信（NCCL AllReduce/SendRecv）的原型实现面临三大生产障碍：
1. 固定 $N_P:N_D$ 配比无法应对动态 $L_{\text{in}}/L_{\text{out}}$ 漂移；
2. 无状态轮询负载均衡会摧毁局部前缀 KV 缓存命中率；
3. 传统 NCCL 通信组强耦合所有 Rank，任何节点的动态扩缩容或故障都会阻塞整个通信域，且无法原生对接 CPU DRAM / NVMe SSD 分层 KV 存储。

**(b) 系统架构：NVIDIA Dynamo 四大支柱**
NVIDIA Dynamo 开源分布式框架（兼容 TensorRT-LLM、vLLM、SGLang 后端）通过四个解耦组件构建了生产级 PD 分离运行时：

1. **分离式 Prefill / Decode 工作池（Disaggregated P/D Serving）**：将预填充与解码彻底拆分为独立扩缩容的 Worker 池，各池独立采用最适配的并行拓扑（如 Prefill 侧重低 TP/DP 或序列并行，Decode 侧重高 EP/TP 或大 batch DP），并通过动态阈值决定短 Prompt 是否本地直跑、长 Prompt 是否卸载至远程 P-Worker。
2. **SLA 驱动的推理规划器（SLA-Driven Inference Planner）**：作为集群级闭环控制平面，持续采集实时 TTFT、ITL/TPOT、等待队列深度、KV 缓存水位及输入/输出长度分布，基于在线性能模型动态调整 $N_P$ 与 $N_D$ 的 GPU 分配（按需扩缩容或重排节点角色），在非平稳流量下持续守住双 SLA 并避免算力搁浅。
3. **KV 感知路由器（KV-Aware Router）**：在全局路由层维护跨所有 Worker 的 KV 块哈希索引（Radix / Block-Hash 元数据树）。新请求到达时，路由器不再盲目按最小队列分发，而是综合评估每个 Worker 的**已有前缀 KV 命中重叠度**与**当前计算/显存负载**，将请求精准导向“缓存温热且不拥塞”的节点，成倍削减重复 Prefill 计算。
4. **NIXL（NVIDIA Inference Transfer Library）**：专为推理数据面打造的**非阻塞、零拷贝（Zero-Copy）点对点传输引擎**。NIXL 统一抽象了 NVLink、NVSwitch、InfiniBand GPUDirect RDMA、RoCE、PCIe 以及分层内存/存储介质（GPU HBM $\leftrightarrow$ Host DRAM $\leftrightarrow$ NVMe SSD $\leftrightarrow$ 远端分布式对象存储），实现 VRAM-to-VRAM 直接异步读写，彻底绕开 CPU 缓冲拷贝与全局集合同步栅栏，支持工作节点毫秒级弹性上下线与细粒度页级/层状 KV 散聚传输（Scatter-Gather）。

<div markdown="1" class="formula-card">
<div class="box-label">数学模型 · KV-Aware Router 路由评分与 NIXL 流水线暴露延迟</div>

**1. KV-Aware Router 路由代价函数**
设请求 $r$ 的 Prompt 长度为 $L_{\text{in}}(r)$，在候选工作节点 $w$ 上可命中的缓存前缀长度为 $L_{\text{hit}}(r, w)$，则路由器最小化加权总预期延迟（缓存命中收益 vs 节点拥塞代价）：

$$w^* = \arg\min_{w \in \mathcal{W}_P} \Big[ \alpha \cdot T_{\text{prefill}}\!\big(L_{\text{in}}(r) - L_{\text{hit}}(r, w)\big) + (1 - \alpha) \cdot T_{\text{queue}}(w) \Big]$$

当某热门系统提示词只缓存在单一节点时，纯粹最大化 $L_{\text{hit}}$ 会引发热点拥塞（$T_{\text{queue}}(w)$ 飙升）；通过权重系数 $\alpha$ 联合权衡，路由器可在热点超过阈值时主动溢出到空闲节点并自然形成多副本热点扩散。

**2. NIXL 逐层异步传输的关键路径暴露延迟**
假设模型共有 $n_{\text{layers}}$ 层，单层 Prefill 计算耗时为 $t_{\text{layer}}^{\text{prefill}}$，NIXL 异步推送单层 KV 的传输耗时为 $t_{\text{layer}}^{\text{xfer}}$。由于第 $l$ 层的传输与第 $l+1$ 层的计算并行重叠，整个 Prefill-to-Decode 交接在关键路径上**额外暴露的纯通信延迟**为：

$$T_{\text{exposed}} = \max\!\left(0,\; (n_{\text{layers}} - 1)\!\left(t_{\text{layer}}^{\text{xfer}} - t_{\text{layer}}^{\text{prefill}}\right)\right) + t_{\text{layer}}^{\text{xfer}}$$

当且仅当单层传输快于单层计算（$t_{\text{layer}}^{\text{xfer}} \le t_{\text{layer}}^{\text{prefill}}$）时，前 $n_{\text{layers}} - 1$ 层的跨机 KV 传输被**100% 隐藏**，关键路径仅暴露最后一层的单层传输耗时 $t_{\text{layer}}^{\text{xfer}}$！
</div>

**(d) 工程权衡与局限性**
Dynamo 将 PD 分离推向了生产可用，但也引入了新的分布式系统复杂度：（1）**元数据一致性开销**：KV-Aware Router 需要追踪集群内频繁发生驱逐（Eviction）的 KV 块状态，高 churn 场景下需采用周期性增量同步与容忍轻微陈旧（Eventual Consistency）；（2）**角色切换冷启动**：SLA Planner 将空闲 Decode 节点切换为 Prefill 节点（或改变 TP/PP 并行度）时，若涉及权重重新加载或重切分，会产生数秒至数十秒的切换窗口；（3）**网络带宽争抢**：当 NIXL 的跨机 RDMA KV 传输与同一网卡上的 TP/EP 集合通信共享 InfiniBand 链路时，必须实施 QoS 流量隔离或专用传输平面，避免拉抖在线 Decode 的 TPOT。

> **Seminar 讨论问题（NVIDIA Dynamo）**：在启用多级存储（HBM $\to$ CPU DRAM $\to$ SSD）的场景下，当请求的长上下文前缀命中在本地 CPU DRAM 而非远端 P-Worker 的 HBM 时，NIXL 应该选择通过 PCIe 从本地 DRAM 加载、通过 RDMA 从远端 HBM 拉取，还是直接由 P-Worker 重算？如何将该决策纳入 KV-Aware Router？

---

## <span class="step-badge">Step 5</span> 深度架构辩论：Chunked Prefill（同置）vs PD 分离

在 CS349D 的研讨课中，最核心的系统设计辩论之一正是：**既然 Sarathi-Serve 的 Chunked Prefill 已经能在单引擎内用 Stall-Free Batching 消除长 Prefill 停顿且无需跨机搬运 KV Cache，什么时候我们才真正需要 DistServe / NVIDIA Dynamo 式的 PD 物理分离？**

<div markdown="1" class="compare-grid">
<div markdown="1" class="compare-card">
<h4>路线 A · Colocated + Chunked Prefill（Sarathi-Serve）</h4>

- **架构特征**：所有 GPU 运行统一引擎与统一并行配置；按每步 Token 预算 $B_{\text{tok}}$ 将 Decode 与 Prefill Chunk 打包在同一前向迭代中。
- **核心优势**：**零跨机 KV 传输开销**；不存在离散 GPU 配比导致的资源搁浅（天然随流量平滑自适应 P/D 计算占比）；部署运维架构极简，小集群（1–4 卡）下无额外通信成本。
- **结构性短板**：
  1. 严苛 TPOT SLO 迫使缩小块尺寸 $C$，导致 Prefill 阶段产生 $\approx \frac{K-1}{2}\times$ 的 **HBM KV 历史重读开销**，并降低计算利用率；
  2. P 与 D 共享同一 `(TP, PP)` 拓扑，无法分别优化 TTFT 与大 batch 解码吞吐；
  3. 无法采用异构硬件（如 Splitwise 的 H100 + 带宽优化卡组合）。
</div>
<div markdown="1" class="compare-card">
<h4>路线 B · PD Disaggregation（DistServe / Splitwise / Dynamo）</h4>

- **架构特征**：P-Pool 与 D-Pool 物理隔离，独立选择最优并行拓扑与批大小，通过 NVLink / GPUDirect RDMA（NIXL）异步迁移 KV Cache。
- **核心优势**：**彻底根除跨阶段干扰**（TTFT 与 TPOT 完全解耦）；P/D 各自独立锁定帕累托最优并行度与异构硬件；在双 SLO 同时收紧的大规模集群中，每卡 Goodput 显著跃升。
- **结构性短板**：
  1. 强依赖高速互联（NVLink / 高带宽 IB RDMA），在普通低速以太网下 KV 迁移会反噬 TTFT；
  2. 短输出任务（$L_{\text{out}} \ll L_{\text{in}}$）中，搬运海量 KV 仅换取极少解码步，迁移成本难以摊销；
  3. 需要复杂的动态控制面（SLA Planner + KV-Aware Router）避免节点配比失衡与缓存击穿。
</div>
</div>

<div markdown="1" class="formula-card">
<div class="box-label">定量边界推导 · Colocated Chunked Prefill vs PD Disaggregation 的精确交叉条件</div>

设模型总参数量为 $P$，层数为 $n_{\text{layers}}$，隐藏维度为 $d_{\text{model}}$，单 token KV 字节数为 $s_{\text{kv}}$，单卡有效计算算力为 $F_{\text{gpu}}$，单卡 HBM 带宽为 $B_{\text{HBM}}$，单卡对外互联有效带宽为 $B_{\text{nic}}$。

**条件 1：逐层流水线完全隐藏 KV 传输的带宽下界**
在 $T$ 卡张量并行的 Prefill 实例上，处理长度为 $L_{\text{in}}$ 的 Prompt 时，单层计算耗时（线性投影 + 注意力二次项）与单层经由 $T$ 条互联并行发送 KV 的耗时分别为：

$$t_{\text{layer}}^{\text{prefill}} \approx \frac{2(P / n_{\text{layers}}) L_{\text{in}} + 4 d_{\text{model}} L_{\text{in}}^2}{T \cdot F_{\text{gpu}}}, \qquad t_{\text{layer}}^{\text{xfer}} = \frac{(s_{\text{kv}} / n_{\text{layers}}) L_{\text{in}}}{T \cdot B_{\text{nic}}}$$

令 $t_{\text{layer}}^{\text{xfer}} \le t_{\text{layer}}^{\text{prefill}}$，两边消去 $T$ 与 $L_{\text{in}}$，得到**逐层流水线无停顿传输的精确单卡带宽阈值**：

$$B_{\text{nic}} \ge B_{\text{nic}}^* = \frac{s_{\text{kv}} \cdot F_{\text{gpu}}}{2 P + 4 n_{\text{layers}} d_{\text{model}} L_{\text{in}}}$$

*量化洞察*：由于现代 GQA/MLA 模型大幅压缩了 $s_{\text{kv}}$（如 Llama-3 70B 仅 $320\text{ KB/tok}$），在 H100（$F_{\text{gpu}} \approx 500\text{ TFLOPS}$）与 $L_{\text{in}} = 4096$ 下，$B_{\text{nic}}^* \approx 1.08\text{ GB/s}$（约 9 Gbps/卡），远低于 InfiniBand（50 GB/s）与 NVLink（450 GB/s）！但对于无 GQA 的传统 MHA 模型或低速共享 10 GbE 网络，一旦 $B_{\text{nic}} < B_{\text{nic}}^*$，传输队列积压将直接暴露在 TTFT 上。

**条件 2：严苛 TPOT 约束下 Chunked Prefill 的坍塌阈值**
在同置 Chunked Prefill 中，为守住 $S_{\text{TPOT}}$，每步允许塞入的最大分块尺寸存在硬上界（受线性计算与块内访存制约）：

$$C_{\max} \approx \left\lfloor \frac{\big(S_{\text{TPOT}} - t_{\text{decode}}(B_d)\big) \cdot T \cdot F_{\text{gpu}}}{2 P} \right\rfloor$$

当 $S_{\text{TPOT}}$ 收紧导致 $C_{\max} < I_{\text{ridge}}$（约 300 tokens）且分块数 $K = \lceil L_{\text{in}} / C_{\max} \rceil$ 增大时，同置方案同时承受（i）Tensor Core 算力欠饱和，（ii）额外 $\frac{K-1}{2} \cdot \frac{L_{\text{in}} s_{\text{kv}}}{T \cdot B_{\text{HBM}}}$ 的 KV 重读耗时。当且仅当 **PD 分离的暴露通信耗时 + 离散配比搁浅损失** 小于 **Chunked Prefill 的 KV 重读膨胀 + 并行耦合与干扰损失**：

$$T_{\text{exposed}}\!\left(L_{\text{in}}, B_{\text{nic}}\right) + \Delta T_{\text{strand}}(N_P, N_D) \;<\; \frac{K - 1}{2} \cdot \frac{L_{\text{in}} s_{\text{kv}}}{T \cdot B_{\text{HBM}}} + \Delta T_{\text{couple}}\!\left(S_{\text{TTFT}}, S_{\text{TPOT}}\right)$$

且**输出长度 $L_{\text{out}}$ 足够长**以使独立 D-Pool 的大 batch 收益覆盖节点拆分成本时，PD 分离严格胜出；反之，在**小规模集群（$N \le 4$ 卡）、低带宽互联、极短输出（$L_{\text{out}} \ll L_{\text{in}}$）或宽松 TPOT SLO** 下，同置 Chunked Prefill 往往具备更高的性价比与更低的系统复杂度。
</div>

<div markdown="1" class="takeaway">
**全章架构演进总结**：从 **Clipper**（SLO 感知的动态批大小控制）$\to$ **Orca**（迭代级连续批处理与选择性批处理）$\to$ **Sarathi-Serve**（同置分块预填充消除生成停顿）$\to$ **DistServe / Splitwise**（物理分离消除干扰、解耦并行度并引入异构硬件与逐层流水传输）$\to$ **NVIDIA Dynamo**（SLA Planner 动态配比 + KV-Aware Router + NIXL 零拷贝数据面），LLM 推理系统的演进主线本质上是**不断把硬件 Roofline 约束与延迟 SLO 拆解到更细粒度的时空调度维度**。
</div>

---

## <span class="step-badge">Step 6</span> CS349D 研讨课定量与系统设计思考题

{% details 思考题 1：重尾分布下静态批处理 vs Orca 连续批处理的槽位利用率推导 %}
**题目**：某 LLM 推理服务处于饱和负载，并发批大小固定为 $B = 16$。请求的输出 token 长度独立服从双峰分布：80% 为短回复（$L = 64$），20% 为长回复（$L = 1024$）。忽略 Prefill 耗时，试求：
1. 静态批处理（Request-Level Batching）下，单批次期望执行步数 $\mathbb{E}[\max_{1 \le i \le 16} L_i]$ 与期望有效槽位利用率；
2. 采用 Orca 迭代级连续批处理后，相比静态批处理的理论解码吞吐提升倍率；
3. 结合 `CS349D-MiniEngine` Milestone 1，解释为何 Part A（仅实现 `batched_decode`）在此分布下仍存在严重尾延迟与算力浪费，而 Part B（`step()` 迭代级换入换出）如何解决它。

**参考解答**：
1. **单批期望长度与槽位利用率**：
   16 条请求全为短回复（$L = 64$）的概率为：

   $$p_{\text{all-short}} = 0.8^{16} \approx 0.02815 \quad (2.815\%)$$

   因此至少包含 1 条长回复（$\max L_i = 1024$）的概率高达 $1 - 0.8^{16} \approx 97.185\%$。单批次期望执行步数为：

   $$\mathbb{E}[\max L_i] = 64 \times 0.02815 + 1024 \times 0.97185 \approx 1.80 + 995.17 = 996.97\text{ steps}$$

   单条请求的期望有效输出长度为：

   $$\mathbb{E}[L] = 0.8 \times 64 + 0.2 \times 1024 = 51.2 + 204.8 = 256\text{ tokens}$$

   因此静态批处理的期望有效槽位利用率仅为：

   $$\eta_{\text{static}} = \frac{B \cdot \mathbb{E}[L]}{B \cdot \mathbb{E}[\max L_i]} = \frac{256}{996.97} \approx 25.68\%$$

   换言之，超过 **74.3%** 的 GPU 解码槽位-步都在执行无效填充空转！
2. **Orca 连续批处理理论加速比**：
   队列饱和时，每条请求生成 `<EOS>` 后立即释放槽位并由新请求填补，有效槽位利用率 $\eta_{\text{orca}} \to 100\%$。理想解码吞吐提升倍率为：

   $$\text{Speedup} = \frac{\eta_{\text{orca}}}{\eta_{\text{static}}} \approx \frac{996.97}{256} \approx \mathbf{3.89\times}$$

3. **与 Milestone 1 对照**：
   在 Milestone 1 Part A 中，一旦某个批次同时接纳了长短请求，短请求生成结束后若不立即踢出，不仅浪费线性层计算槽位，还把 `max_cache_len` 锁定在长请求的长度上，导致 `batched_decode` 的 KV padding 拷贝与 attention mask 覆盖大量无用内存；Part B 在每个 `step()` 末尾立即移除已完成请求并在下一轮从等待队列补位，既消除了空转槽位，又显著缩短了后续到达短请求的排队 TTFT。
{% enddetails %}

{% details 思考题 2：Chunked Prefill 的 KV 历史重读开销定量测算（衔接 MiniEngine Milestone 3） %}
**题目**：在 `CS349D-MiniEngine` Milestone 3 指定的硬件与模型配置——NVIDIA L4 GPU（HBM/GDDR6 显存带宽 $B_{\text{HBM}} = 300\text{ GB/s}$）运行 `Qwen/Qwen3-8B`（$n_{\text{layers}} = 36,\; n_{\text{kv\_heads}} = 8,\; d_{\text{head}} = 128$，BF16 存储）——考虑一条长度 $L_{\text{in}} = 8192$ 的长 Prompt。
1. 计算该模型单 token 的 KV Cache 字节数 $s_{\text{kv}}$ 以及 $L_{\text{in}} = 8192$ 对应的完整 KV 体积；
2. 分别计算设置 `--prefill-chunk-size` 为 $C = 512$（$K = 16$ 块）与 $C = 2048$（$K = 4$ 块）时，Chunked Prefill 相对单次预填充（$K=1$）**额外产生的历史 KV Cache 读取总量**及其在 L4 带宽下的纯访存时间增量；
3. 为什么在 Milestone 3 实验报告中不能无脑将 `--prefill-chunk-size` 设得极小（如 `64`）或极大（如 `8192`）？

**参考解答**：
1. **单 token KV 与总 KV 体积**：

   $$s_{\text{kv}} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times b_{\text{elem}} = 2 \times 36 \times 8 \times 128 \times 2 = 147{,}456\text{ Bytes} = 144\text{ KiB/token}$$

   长度为 $8192$ 时完整 KV 体积为：

   $$V_{\text{KV}}(8192) = 8192 \times 144\text{ KiB} = 1{,}179{,}648\text{ KiB} = 1.125\text{ GiB} \approx 1.208\text{ GB}$$

2. **额外历史 KV 重读量与耗时增量**：
   由 Step 2 推导公式 $V_{\text{KV}}^{\text{extra}} = \frac{K(K-1)}{2} C \cdot s_{\text{kv}} = \frac{K-1}{2} V_{\text{KV}}(L_{\text{in}})$：
   - 当 $C = 512$（$K = 16$）时：

     $$V_{\text{KV}}^{\text{extra}}(512) = \frac{15}{2} \times 1.208\text{ GB} = \mathbf{9.06\text{ GB}}, \qquad \Delta t_{\text{mem}} = \frac{9.06\text{ GB}}{300\text{ GB/s}} \approx \mathbf{30.2\text{ ms}}$$

   - 当 $C = 2048$（$K = 4$）时：

     $$V_{\text{KV}}^{\text{extra}}(2048) = \frac{3}{2} \times 1.208\text{ GB} = \mathbf{1.81\text{ GB}}, \qquad \Delta t_{\text{mem}} = \frac{1.81\text{ GB}}{300\text{ GB/s}} \approx \mathbf{6.0\text{ ms}}$$

3. **工程权衡边界**：
   - 若 $C$ 过小（如 `64`）：$K = 128$ 导致历史 KV 重读量暴涨至 $63.5 \times 1.208 \approx 76.7\text{ GB}$（纯重读耗时超 255 ms），且每个 chunk 算术强度跌破计算饱和点，伴随 $128\times$ 的 Python 调度与 CUDA kernel launch 固定开销，TTFT 严重劣化。
   - 若 $C$ 过大（如 `8192` 或 `0` 禁用分块）：单步 packed varlen prefill 的 Q/K/V 激活与 MLP 中间缓冲随并发数与总 token 数线性膨胀，在 L4 仅 24 GB 显存（且已预留 `--mem-fraction-static 0.85` 给权重与 paged KV 池）的条件下，极易击穿剩余激活显存触发 CUDA OOM，同时重新引入严重的 Decode 生成停顿。
{% enddetails %}

{% details 思考题 3：DistServe / Splitwise 逐层流水线 KV 传输的带宽阈值与网络瓶颈分析 %}
**题目**：部署 **Llama-3 70B**（$P = 70\text{B},\; n_{\text{layers}} = 80,\; n_{\text{kv\_heads}} = 8,\; d_{\text{head}} = 128,\; d_{\text{model}} = 8192$，BF16 存储，$s_{\text{kv}} = 320\text{ KiB/tok} = 327{,}680\text{ B/tok}$）。Prefill 实例采用 $T = 4$ 张 H100 做张量并行（单卡有效 BF16 算力 $F_{\text{gpu}} = 500\text{ TFLOPS}$），处理一条 $L_{\text{in}} = 16{,}384$ 的长 Prompt 并将 KV Cache 迁移至独立的 4 卡 Decode 实例。试求：
1. 若采用**非流水线阻塞传输**（80 层全部算完后一次性发送），在单卡 50 GB/s InfiniBand（4 卡聚合 200 GB/s）与机内 450 GB/s NVLink 下的额外 TTFT 增量各是多少？
2. 若启用 **Splitwise / NIXL 逐层异步流水线传输**，使前 79 层 KV 传输完全掩盖在计算中所需的**最小单卡有效互联带宽 $B_{\text{nic}}^*$** 是多少？在此条件下，仅暴露的最后一层传输耗时（50 GB/s IB 下）是多少？
3. 如果将集群互联降级为每节点共享一条 10 GbE 普通以太网（整机 4 卡共享总有效带宽仅 $1.0\text{ GB/s}$，即单卡 $0.25\text{ GB/s}$），逐层流水线是否仍能掩盖延迟？暴露传输时间会达到多少？

**参考解答**：
1. **非流水线阻塞传输耗时**：
   $L_{\text{in}} = 16{,}384$ 的完整 KV Cache 体积为：

   $$V_{\text{KV}} = 16{,}384 \times 327{,}680\text{ B} = 5.369 \times 10^9\text{ B} \approx 5.37\text{ GB} \quad (5.0\text{ GiB})$$

   4 卡并行切分后每卡需发送 $5.37 / 4 = 1.342\text{ GB}$：
   - 50 GB/s 单卡 IB（4 卡聚合 200 GB/s）：$T_{\text{xfer}}^{\text{IB}} = \frac{1.342\text{ GB}}{50\text{ GB/s}} \approx \mathbf{26.8\text{ ms}}$；
   - 450 GB/s 单卡 NVLink（4 卡聚合 1800 GB/s）：$T_{\text{xfer}}^{\text{NVL}} = \frac{1.342\text{ GB}}{450\text{ GB/s}} \approx \mathbf{3.0\text{ ms}}$。
2. **逐层流水线最小带宽阈值与暴露延迟**：
   代入 Step 5 推导的精确阈值公式（分母含线性投影 $2P = 1.4 \times 10^{11}$ 与注意力二次项 $4 n_{\text{layers}} d_{\text{model}} L_{\text{in}} = 4 \times 80 \times 8192 \times 16384 \approx 4.295 \times 10^{10}$）：

   $$B_{\text{nic}}^* = \frac{s_{\text{kv}} \cdot F_{\text{gpu}}}{2 P + 4 n_{\text{layers}} d_{\text{model}} L_{\text{in}}} = \frac{3.2768 \times 10^5 \times 5 \times 10^{14}}{1.4 \times 10^{11} + 4.295 \times 10^{10}} \approx \frac{1.6384 \times 10^{20}}{1.8295 \times 10^{11}} \approx \mathbf{0.90\text{ GB/s}}$$

   50 GB/s 单卡 IB 远高于 $0.90\text{ GB/s}$，前 79 层传输被 100% 隐藏，关键路径仅暴露第 80 层的单层传输耗时：

   $$T_{\text{exposed}}^{\text{IB}} = t_{\text{layer}}^{\text{xfer}} = \frac{26.8\text{ ms}}{80} \approx \mathbf{0.34\text{ ms}}$$

3. **低速 10 GbE 退化场景**：
   单卡仅分得 $0.25\text{ GB/s} < B_{\text{nic}}^* = 0.90\text{ GB/s}$，传输成为绝对瓶颈。总 Prefill 计算时间约为 $T_{\text{prefill}} = \frac{1.8295 \times 10^{11} \times 16384}{4 \times 5 \times 10^{14}} \approx 1.50\text{ s}$（单层 $18.75\text{ ms}$），而单卡总传输耗时高达 $T_{\text{xfer}} = \frac{1.342\text{ GB}}{0.25\text{ GB/s}} \approx 5.37\text{ s}$（单层 $67.1\text{ ms}$）。代入暴露公式：

   $$T_{\text{exposed}}^{\text{10GbE}} = 79 \times (67.1 - 18.75) + 67.1 \approx \mathbf{3.89\text{ s}}$$

   此时 PD 分离不仅完全丧失低延迟优势，还会使 TTFT 恶化 3.6 倍，印证了低带宽互联下必须回退到同置 Chunked Prefill。
{% enddetails %}

{% details 思考题 4：NVIDIA Dynamo 生产级容错与动态 P:D 重平衡的系统陷阱 %}
**题目**：结合 Lecture 6 的 NVIDIA Dynamo 架构回答以下两个生产级系统问题：
1. 为什么大规模 PD 分离集群的数据面 KV 迁移需要 **NIXL** 这类单边/点对点非阻塞 RDMA 传输库，而不能直接复用训练阶段成熟的 **NCCL** 集合通信原语？
2. 假设一个 32 节点（每节点 8 卡）的 Dynamo 集群白天服务 RAG 负载（平均 $L_{\text{in}} = 8192,\; L_{\text{out}} = 128$），晚间切换为推理模型 CoT 负载（平均 $L_{\text{in}} = 1024,\; L_{\text{out}} = 4096$）。**SLA-Driven Inference Planner** 应如何调整 $N_P : N_D$？在将若干 Prefill 节点在线转换（Re-role）为 Decode 节点的过程中，会面临哪些在途请求、KV 缓存与模型权重层面的工程陷阱？

**参考解答**：
1. **NIXL 相对 NCCL 的结构性优势**：
   - **故障域与弹性隔离**：NCCL 通信域（Communicator）要求所有参与 Rank 同步初始化并维持强一致状态机；在多百节点的线上推理池中，任意单个 P/D Worker 崩溃或 SLA Planner 动态扩缩容都会触发全局通信域重建甚至挂死。NIXL 采用无状态点对点内存注册与单边 RDMA Read/Write，节点增删仅影响局部连接。
   - **非阻塞与非对称内存布局**：Prefill 与 Decode 实例可能采用不同的 TP/PP 并行切分及分页块大小，NIXL 原生支持异构散聚（Scatter-Gather）异步拷贝且不占用 GPU SM 算力或触发全节点流同步，不阻塞在线推理循环。
   - **跨介质统一抽象**：NCCL 仅面向 GPU 间通信，而 NIXL 统一封装了 NVLink、IB RDMA、CPU DRAM 与 NVMe SSD 分层 KV 存储路径。
2. **动态 $N_P : N_D$ 重平衡与 Re-role 工程陷阱**：
   - **配比调整方向**：白天 RAG 场景输入/输出比高达 $64:1$，算力高度倾斜于 Prefill，需分配高占比的 P 节点（例如接近 $20\text{P}:12\text{D}$）；晚间 CoT 场景输出长度激增 $32\times$，解码显存容量与带宽成为绝对瓶颈，SLA Planner 必须迅速缩减 P 池并将大量节点转为 D 池（例如调整为 $4\text{P}:28\text{D}$）。
   - **三大工程陷阱与应对**：
     1. *权重重切分冷启动*：若 P 池（如 TP=2）与 D 池（如 TP=8）并行策略不同，节点角色切换需要重新加载或跨卡重切分（Resharding）数十至数百 GB 权重，易在切换窗口造成短暂容量塌陷；工业界常通过预热备用权重副本、统一基础模型权重分片或借助高速本地 NVMe/RDMA 权重拉取压低切换耗时。
     2. *在途请求与 KV-Aware Router 缓存失效*：待转换的 P 节点必须先进入“排空（Drain）”状态，通知 KV-Aware Router 停止路由新请求并吊销该节点上的全局前缀索引条目，同时等待在途 Prefill 及其 NIXL 传输全部完成后方可释放资源；若该节点缓存了高频热前缀，还需平滑迁移或由其他 P 节点预热承接，防止出现“缓存雪崩”导致剩余 P 池 TTFT 飙升。
     3. *控制环路震荡（Thrashing）*：由于角色切换存在秒级滞后，SLA Planner 需引入滞回阈值（Hysteresis）与滑动窗口预测，避免因瞬时流量尖峰频繁来回切换节点角色。
{% enddetails %}
