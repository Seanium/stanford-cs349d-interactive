---
title: Lecture 05：批处理演进——Clipper 自适应批与 Orca 迭代级调度
---

**Lecture 05（Batching，Mon Apr 13）** 系统探讨机器学习与大语言模型推理服务中最核心的运行时调度原语——**批处理（Batching）**。在现代 GPU 架构上，将多条并发请求打包执行是从“显存带宽受限（Memory-Bandwidth-Bound）”跨向“计算受限（Compute-Bound）”的唯一通用手段；但批大小的扩张天然伴随排队凑批延迟与单批执行耗时的上升，从而与线上服务的延迟 SLO（Service Level Objective）产生直接冲突。本讲精研两篇奠基性 USENIX 系统论文：**Clipper**（NSDI 2017，面向通用无状态 ML 模型的 SLO 感知自适应批处理服务层）与 **Orca**（OSDI 2022，面向自回归生成式 Transformer 的迭代级调度与选择性批处理引擎），并建立它们与课程实战 **CS349D-MiniEngine Milestone 1（`milestone1-batching/`）** 的直接代码映射。

---

## 1. 硬件背景：算力-带宽剪刀差与批处理的吞吐-延迟权衡

现代 AI 加速器的算力增速远高于片外高带宽显存（HBM / GDDR）的带宽增速，形成了日益扩大的“算力-带宽剪刀差”。以课程基准涉及的两款代表性 GPU 为例：

- **NVIDIA H100 SXM**：BF16 Tensor Core 峰值算力 $F_{\text{peak}} = 989\text{ TFLOPS}$，HBM3 显存带宽 $B_{\text{HBM}} = 3.35\text{ TB/s}$，硬件算术强度拐点（Ridge Point）为：

$$I_{\text{ridge}}^{\text{H100}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295\text{ FLOPs/Byte}$$

- **NVIDIA L4（MiniEngine 实验平台）**：BF16 峰值算力 $F_{\text{peak}} \approx 121\text{ TFLOPS}$，GDDR6 显存带宽 $B_{\text{HBM}} = 300\text{ GB/s}$，硬件拐点高达：

$$I_{\text{ridge}}^{\text{L4}} = \frac{121 \times 10^{12}}{300 \times 10^{9}} \approx 403\text{ FLOPs/Byte}$$

对于参数量为 $P$、采用 BF16（2 字节/参数）存储权重的稠密神经网络：
1. **单样本推理（$B = 1$）**：前向传播读取 $2P$ 字节权重仅执行 $2P$ 次浮点乘加（线性层退化为矩阵-向量乘 GEMV），算术强度约为 $I \approx 1\text{ FLOP/Byte} \ll I_{\text{ridge}}$。此时 GPU 超过 99% 的时间在等待显存搬运权重，Tensor Core 几乎完全空转。
2. **批处理推理（$B > 1$）**：若将 $B$ 条输入打包为矩阵-矩阵乘（GEMM），权重仍只需从显存读取一次（$2P$ 字节），而计算量线性扩大为 $2PB$ 次 FLOPs，线性层算术强度直接跃升至 $I \approx B\text{ FLOPs/Byte}$。

然而，在生产级在线推理服务中，**批处理并非“批越大越好”**，而是受制于三重矛盾：
- **排队凑批延迟（Batching / Queueing Delay）**：在低负载时段强行等待凑齐大 batch，会让早到达的请求干等，直接击穿端到端延迟上限；
- **批执行延迟膨胀（Execution Latency Inflation）**：当 $B$ 逼近或越过硬件拐点后，单步前向时间随 $B$ 线性上升，单次调用本身就可能超出紧迫的延迟 SLO；
- **自回归长度异质性（Autoregressive Length Heterogeneity）**：传统前馈神经网络（如 ResNet 图像分类）单次推理耗时几乎确定，而生成式 LLM 的每个请求包含变长输入（Prefill）与未知步数的多轮自回归输出（Decode），使得传统静态批处理发生严重的空洞浪费与队头阻塞。

---

## 2. 必读论文 I：Clipper（NSDI 2017）——通用低延迟在线预测服务系统

> **论文信息**：Daniel Crankshaw, Xin Wang, Giulio Zhou, Michael J. Franklin, Joseph E. Gonzalez, Ion Stoica. *Clipper: A Low-Latency Online Prediction Serving System*. USENIX NSDI 2017.

### 2.1 核心动机与设计目标

在 Clipper 提出之前，机器学习系统研究高度集中在**离线训练吞吐**（如 Spark、TensorFlow、Caffe），而将训练好的模型部署到生产环境面临四大工程痛点：
1. **框架异构与隔离需求**：不同业务团队使用 TensorFlow、Caffe、Scikit-Learn、Spark MLlib 或原生 C++/Python 代码构建模型，难以强行统一运行时；同时多模型需要强隔离以防依赖冲突或单模型崩溃波及全站。
2. **吞吐与低延迟 SLO 的冲突**：在线应用（如广告排序、欺诈检测、语音/视觉识别）要求 10–50 ms 级别的严格端到端延迟 SLO，同时还需利用向量化与 GPU SIMD 批处理能力降低服务成本。
3. **尾部慢节点（Stragglers）**：硬件噪声、JVM GC、OS 调度或后台干扰导致单个后端副本偶发慢响应，拖垮 P99 尾延迟。
4. **模型选择与反馈闭环**：生产系统往往同时维护多个候选模型或集成模型（Ensembles），需要根据实时准确率和延迟反馈动态路由或加权组合。

### 2.2 分层系统架构：Model Abstraction Layer 与 Model Selection Layer

Clipper 采用清晰的两层解耦架构，将复杂的线上服务系统共性问题（批处理、缓存、容错、路由）下沉到与具体机器学习框架无关的代理层中：

1. **模型抽象层（Model Abstraction Layer）**：
   - 负责统一封装所有异构模型，每个模型及其副本运行在独立的 **Docker 容器**中，通过轻量级 RPC 与共享内存环形缓冲区（Shared-Memory Ring Buffer）和 Clipper 调度核心通信。
   - 对上层而言，每个模型容器只暴露统一的批预测接口 `predict(batch_inputs) -> batch_outputs`，彻底屏蔽底层是 TensorFlow Session、Spark RDD 还是 Caffe Net。
   - **预测缓存（Prediction Caching）**与**自适应批处理队列（Adaptive Batching Queue）**均位于这一层。
2. **模型选择层（Model Selection Layer）**：
   - 位于模型抽象层之上，直接对接客户端查询与在线真实标签反馈（Feedback）。
   - 负责在多个候选模型或集成模型之间做路由决策、输出融合，并通过**随时预测（Anytime Prediction）**机制对抗慢节点，保障延迟 SLO。

### 2.3 预测结果缓存（Prediction Caching）

现实生产流量的输入往往呈现高度偏斜分布（例如热门商品图像、高频查询特征或重复推荐上下文）。Clipper 在请求进入模型批处理队列之前，维护了一个基于 `(model_id, model_version, input_hash)` 的内存 **LRU 预测缓存**：
- 请求到达时首先计算输入特征哈希并查询缓存；
- 命中则直接以 $O(1)$ 内存读取耗时短路返回结果，完全省去序列化、跨容器通信以及模型前向计算；
- 未命中才将请求投入对应模型的批处理队列，待后端返回结果后异步回填缓存。

### 2.4 自适应批处理（AIMD）与延迟批处理（Delayed Batching）

对于绝大多数向量化/GPU 推理容器，随着批大小 $b$ 增加，执行固定规模矩阵算子的总耗时近似服从仿射线性关系：

$$T_{\text{exec}}(b) \approx \alpha \cdot b + \beta$$

其中 $\beta$ 表示单次批调用的固定开销（IPC/RPC 通信、输入序列化、CUDA kernel launch 与权重读取），$\alpha$ 表示每增加一个样本带来的增量计算耗时。由于固定开销 $\beta$ 的存在，适当增大批大小 $b$ 能显著摊薄单位请求成本、提高吞吐；但如果 $b$ 过大，$T_{\text{exec}}(b)$ 以及凑批等待时间将击穿延迟 SLO（$T_{\text{SLO}}$）。

#### (1) AIMD 自适应批大小控制器

由于不同硬件（CPU/GPU 型号）、不同模型复杂度与实时混部负载下的 $(\alpha, \beta)$ 难以通过离线一次标定固定下来，Clipper 借鉴 TCP 拥塞控制的**加性增、乘性减（Additive-Increase, Multiplicative-Decrease, AIMD）**机制，在线动态探索当前环境下的**最大安全批大小上限 $b_{\max}$**：

$$b_{\max}^{(t+1)} = \begin{cases} b_{\max}^{(t)} + \delta, & \text{if } T_{\text{exec}}\!\left(b_{\max}^{(t)}\right) \le T_{\text{SLO}} - T_{\text{margin}} \\ \max\!\left(1,\; \left\lfloor \gamma \cdot b_{\max}^{(t)} \right\rfloor\right), & \text{otherwise} \end{cases}$$

其中：
- **加性增（Additive Increase, $+\delta$，通常 $\delta = 1$）**：只要最近一个批次的执行（含通信）延迟仍安全低于目标预算 $T_{\text{SLO}} - T_{\text{margin}}$，控制器就温和地将批上限加 1，持续向右试探更高的硬件吞吐；
- **乘性减（Multiplicative Decrease, $\times \gamma$，通常 $\gamma \in [0.5, 0.9]$）**：一旦观测到某批次耗时逼近或超过延迟阈值（例如后台进程争抢导致容器变慢），控制器立刻成比例大幅削减 $b_{\max}$，迅速退出过载区间并守住 SLO。

#### (2) 延迟批处理（Delayed Batching）

仅有上限 $b_{\max}$ 还不够。若当前模型容器空闲、队列中有 $k < b_{\max}$ 个待处理请求，调度器面临两难：立刻发射小批会损失吞吐，死等凑满 $b_{\max}$ 则可能在低流量时段让首条请求超时。

为此，Clipper 引入**延迟批处理（Delayed Batching）**：
- 为队列中每个请求记录其剩余截止时间预算（Deadline Slack $= t_{\text{arrival}} + T_{\text{SLO}} - T_{\text{now}}$）；
- 当容器就绪但队列尚未凑满 $b_{\max}$ 时，调度器仅在**确保队列最老请求不违约**的极短冗余时间窗（Slack Window，如估计的 $T_{\text{exec}}(b_{\max})$ 之外剩余的几毫秒）内延迟派发以吸收并发请求；
- 一旦达到 $b_{\max}$ 或最老请求触及剩余时间预算下限，立即打包发往模型容器执行。

### 2.5 慢节点缓解（Straggler Mitigation）与 Anytime Prediction

在分布式多副本或集成学习场景下，单次用户请求往往需要聚合多个底层模型的预测结果。传统同步等待屏障（Barrier）会被最慢的一个容器副本（Straggler）拖垮 P99 延迟。

Clipper 提出**随时预测（Anytime Prediction）**机制：
- 调度器为整次查询分配全局延迟截止时间 $t_{\text{deadline}}$；
- 向各模型容器并行派发任务后，选择层持续收集已返回的预测结果；
- 若在 $t_{\text{deadline}}$ 到期时仍有少数慢节点未返回，Clipper **不再继续阻塞等待**，而是立即基于已按时抵达的模型结果子集完成聚合（例如对分类概率取均值或加权投票），截断慢响应，将原本的“高尾延迟尖峰”转化为可接受的微小精度降级。

### 2.6 多模型集成与多臂老虎机选择（Bandit-Based Model Selection）

当多个不同架构或不同版本的模型共同服务同一预测任务时，Clipper 在模型选择层引入**在线多臂老虎机（Multi-Armed Bandit）策略**（如 Exp3、UCB 以及基于在线错误率反馈的权重更新算法）：
- **Single-Model Selection（单模型动态路由）**：在探索（Exploration）与利用（Exploitation）之间自动平衡，逐步将更多流量路由至在线反馈准确率最高且满足延迟预算的模型，并能迅速感知概念漂移（Concept Drift）切换模型；
- **Ensemble Combination（多模型集成融合）**：为集成中的各个基模型维护动态置信权重，通过在线反馈持续更新线性组合权重；结合 Anytime Prediction，即使丢弃超时的慢模型分支，其余快速分支的加权输出依然具备高准确率；
- **精度-吞吐微调**：Clipper 还探讨了针对特定模型家族的轻量级降载（如决策树剪枝、模型量化或集成子集裁剪），用于在极端过载下保住延迟 SLO。

### 2.7 Clipper 实测收益与面向 LLM 的结构性失效

在 NSDI 2017 的实验中，Clipper 在 20 ms 级严格延迟 SLO 下，相比无批处理或固定静态配置实现了 **一个数量级以上（>10×）的吞吐提升**，同时显著压低了 P99 尾延迟，且跨 TensorFlow、Spark、Caffe 与 Scikit-Learn 引入的代理层额外延迟极低（亚毫秒级）。

**然而，将 Clipper 的抽象直接套用到大语言模型（LLM）服务时会彻底失效**，原因在于 Clipper 依赖三个在自回归生成模型中完全不成立的前提：
1. **无状态单步执行假设**：Clipper 假定每个请求只需执行一次前向传播即可结束，请求之间完全无状态；而 LLM 单个请求由“1 次变长 Prefill + 几十至数千次迭代 Decode”组成，且每步必须读写跨步持久化的 **KV Cache**。
2. **静态输入尺寸与线性耗时假设**：对于固定尺寸图像分类模型，$T_{\text{exec}}(b) \approx \alpha b + \beta$ 高度稳定；而 LLM 批次内每条请求的历史 KV 长度不同且每轮都在增长，单步延迟随上下文长度剧烈变化，AIMD 控制器将因非平稳延迟观测而发生剧烈振荡。
3. **请求级批量凑齐导致巨大气泡**：在请求级批处理下，把多条长度差异巨大的生成请求绑定在同一批次中，早结束的请求无法释放资源，直接催生了第二篇必读论文 **Orca**。

---

## 3. 必读论文 II：Orca（OSDI 2022）——生成式 Transformer 的迭代级与选择性批处理

> **论文信息**：Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, Byung-Gon Chun. *Orca: A Distributed Serving System for Transformer-Based Generative Models*. USENIX OSDI 2022.

### 3.1 为什么请求级静态批处理在生成式 Transformer 上彻底失效？

在 Orca 之前，主流分布式推理框架（如 NVIDIA Triton Inference Server 搭配 FasterTransformer）直接沿用了传统 DNN 的**请求级批处理（Request-Level / Static Batching）**范式：调度器从等待队列凑齐 $B$ 条请求组成一个批次，交给推理引擎执行完整的自回归生成循环，直到**该批次全部 $B$ 条请求都生成完毕**，才返回结果并接纳下一批请求。

这种设计在生成式 LLM 负载下暴露出三大致命缺陷：

1. **早结束空洞（Early-Finish Bubble / Trailing Slot Waste）**：
   不同请求的实际生成长度 $L_1, L_2, \dots, L_B$（直至输出 `<EOS>` 为止）相差悬殊。假如批内 7 条请求仅生成 20 个 token 即结束，第 8 条请求生成 500 个 token，前 7 条请求对应的显存槽位和计算槽位在后续 480 步中**无法释放**，必须继续填充空 token 陪跑计算直至第 500 步整批结束。
   设静态批内请求的输出长度为 $L_1, \dots, L_B$，系统总计消耗了 $B \cdot \max_{1 \le i \le B} L_i$ 个槽位-步（slot-iterations），而有效产出仅 $\sum_{i=1}^{B} L_i$ 个 token，槽位浪费率为：

   $$\text{Waste}_{\text{static}}(B) = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot \max_{1 \le i \le B} L_i}$$

   即使在最温和的均匀分布 $L_i \sim \text{Uniform}[1, L_{\text{cap}}]$ 下，当 $B$ 增大时浪费率也渐近趋近 **50%**；在包含短问答与长代码/长推理的真实重尾生产分布下，槽位浪费率常超过 **70%–85%**。

2. **晚到达队头阻塞（Late-Join / Head-of-Line Blocking）**：
   当新请求到达时，即使当前批次已有多个槽位因提前结束而空转、GPU 算力与显存尚有充足余量，新请求也**不能中途加入**正在运行的批次，必须一直排队等到旧批次最长的那条请求彻底结束后才能开始 Prefill，严重推高排队延迟与首字时间（TTFT）。

3. **张量形状异质性阻碍直接合批**：
   假设我们想在每步动态替换已完成请求，立即遇到张量维度冲突：刚加入的新请求需要一次性处理完整输入提示词（Prefill，输入长度 $L_{\text{in},i} > 1$，历史 KV 长度为 $0$），而原本就在批内的请求每步只输入 $1$ 个新生成的 token（Decode），且各条 Decode 请求各自积累了互不相同的历史 KV 长度（如 $45, 128, 310$）。传统推理内核要求批量输入张量具有规则的 `[batch_size, seq_len, d_model]` 形状，完全无法直接把 Prefill 和不同进度的 Decode 塞进同一个 3D 张量。

### 3.2 核心创新一：迭代级调度（Iteration-Level Scheduling）

Orca 的第一项突破是将引擎与调度器之间的执行契约从**“按请求调度（Request-Level）”重构为“按单次迭代调度（Iteration-Level）”**：

- **控制流反转（`schedule()` $\to$ `execute()` 循环）**：
  引擎不再持有整条请求从头跑到尾的 `while` 循环，而是暴露一个仅执行**单次前向迭代（Single Transformer Iteration）**的接口。调度器在每个迭代周期执行三步闭环：
  1. **`schedule()` 准入与组批**：检查当前在途活跃请求集合。若存在空闲槽位且等待队列非空，立即从队列头部取出新请求填入空位（赋予其执行本轮 Prefill 所需的元数据），与尚未结束的在途请求共同组成当前迭代的运行批次；
  2. **`execute()` 单步前向**：向分布式推理引擎下发当前批次（包含刚准入的 Prefill 请求以及正在 Decode 的请求），引擎执行**恰好 1 轮**全层前向计算与采样，为每条请求产出 1 个新 token 并流式推送给客户端；
  3. **即时回收（Early Retirement）**：本轮执行结束后控制权立刻交还调度器。调度器检查各请求是否生成 `<EOS>` 或达到 `max_tokens`；一旦满足终止条件，**立刻释放该请求的槽位与 KV Cache**，使空位在**紧接着的下一次迭代**马上可以被新请求接管。

迭代级调度（如今业界更常称之为 **Continuous Batching，连续批处理**）从根本上消除了早结束空洞与晚到达队头阻塞：只要系统内存在待处理工作量，所有计算槽位持续保持满载。

### 3.3 核心创新二：选择性批处理（Selective Batching）

为了在同一个迭代内既能把 Prefill 请求和 Decode 请求、以及不同历史长度的 Decode 请求打包在一起，又不需要低效的零填充（Padding），Orca 深入解剖了 Decoder-Only Transformer 每一层的计算图，提出了**选择性批处理（Selective Batching）**：

#### 算子维度的本质二分法

在标准 Transformer 层中，算子按跨 token 数据依赖可分为两类：
1. **Token-Wise（逐 token 独立）算子**：
   包括 `QKV Linear Projection`、`Attention Output Linear Projection`、`MLP / FFN`（含第一层升维、GeLU/SiLU 激活与第二层降维）、`LayerNorm / RMSNorm` 以及残差相加（`Residual Add`）。这些算子只对单个 token 的隐向量 $h \in \mathbb{R}^{d_{\text{model}}}$ 做独立变换，**完全不依赖同序列中的其他 token，也不依赖历史 KV Cache**。
2. **Sequence-Wise（序列内交互）算子**：
   即 **`Self-Attention` 算子**。每条请求 $i$ 的查询向量 $Q_i$ 只能与请求 $i$ 自己的历史键/值缓存（$K_i, V_i$）做点积、因果掩码（Causal Mask）与 Softmax 归一化。不同请求的注意力矩阵形状互异（Prefill 为 $[L_{\text{in},i},\; L_{\text{in},i}]$，Decode 为 $[1,\; L_{\text{ctx},i}]$），在物理内存与语义上完全隔离。

#### 展平张量流与 `Split` / `Merge` 边界

基于上述洞察，Orca 不再把整个 Transformer 层强行捆绑在统一批维度上，而是**仅对 Token-Wise 算子做批处理，对 Attention 算子则拆分为逐请求独立执行**：

1. **展平拼接（Pack / Flatten）**：
   设本轮迭代共有 $B$ 条活跃请求，第 $i$ 条请求本轮待处理的 token 数为 $n_i$（若处于 Prefill 阶段则 $n_i = L_{\text{in},i}$，若处于 Decode 阶段则 $n_i = 1$）。Orca 在不填充任何零元素的前提下，将所有请求的输入隐向量直接沿行方向拼接为一个紧凑的**二维展平张量**：

   $$X_{\text{flat}} \in \mathbb{R}^{N_{\text{tok}} \times d_{\text{model}}}, \qquad N_{\text{tok}} = \sum_{i=1}^{B} n_i$$

2. **批量执行非注意力线性层（Batched Linear / Norm / GeLU）**：
   `LayerNorm`、`QKV 投影` 直接在 $[N_{\text{tok}}, d_{\text{model}}]$ 的二维大张量上执行单次高效 GEMM。这意味着即使批次中只有 1 条长 Prefill 和 15 条单步 Decode，全部 15 条 Decode token 也与 Prefill token 共享同一次权重读取，直接将线性层推进高算术强度区间。
3. **`Split` $\to$ 逐请求 Attention $\to$ `Merge`**：
   - **`Split` 操作**：在进入 Self-Attention 前，引擎依据各请求的边界偏移 $[n_1, n_2, \dots, n_B]$ 将投影得到的 $Q_{\text{flat}}, K_{\text{flat}}, V_{\text{flat}}$ 拆分为 $B$ 份独立请求片段；
   - **独立 Attention 计算**：对每条请求 $i$ 单独调用 Attention 内核（Prefill 请求执行因果自注意力并写入初始 KV Cache；Decode 请求将新算出的 1 个 $K_i, V_i$ 追加到自身历史 KV Cache 后执行单步注意力查询），彼此无需任何长度对齐或 Padding；
   - **`Merge` 操作**：Attention 计算完成后，再把 $B$ 份输出张量沿行方向重新拼接回 $[N_{\text{tok}}, d_{\text{model}}]$ 的二维紧凑张量，继续以单次大 GEMM 批量执行后续 `Output Projection`、`LayerNorm` 与两层 `MLP`。

### 3.4 分布式并行扩展：层内张量并行与层间流水线并行

对于无法放入单卡显存的千亿级模型（如 GPT-3 175B），Orca 将迭代级选择性批处理无缝结合到**二维混合并行架构（Intra-Layer Tensor Parallelism + Inter-Layer Pipeline Parallelism）**中：

1. **层内张量并行（Tensor Parallelism, TP）**：
   - 采用 Megatron-LM 切分方案：每层 QKV 投影与 MLP 升维矩阵按列切分（Column-Parallel），Output 投影与 MLP 降维矩阵按行切分（Row-Parallel）并在各步之后执行一次 `AllReduce`；
   - Attention 阶段按注意力头维度（$H_q, H_{kv}$）均匀切分到各个 TP Rank，每个 Rank 本地维护所属注意力头的 KV Cache 并独立执行 `Split` 后的逐请求 Attention，无需额外通信；
   - **关键兼容性**：由于展平矩阵 $X_{\text{flat}} \in \mathbb{R}^{N_{\text{tok}} \times d_{\text{model}}}$ 在所有 TP Rank 上的形状完全一致，`AllReduce` 规约操作对混合了 Prefill 与 Decode 的任意批次完全透明。
2. **层间流水线并行（Pipeline Parallelism, PP）**：
   - 将模型的 $n_{\text{layers}}$ 层均匀切分到 $P$ 个流水线节点组（Workers），前向激活值沿 Stage $1 \to 2 \to \dots \to P$ 流水传递；
   - 在传统请求级批处理中，当一个包含多个微批的静态批次接近尾声时，部分请求提前结束会导致后期流水线阶段严重空泡；
   - 在 Orca 中，控制平面以迭代为单位向流水线持续注入多个并发的**迭代微批（Iteration Micro-batches）**。由于每个微批内的空余槽位都会在下一轮立即被新请求补齐，各个流水线 Stage 的计算负载长期保持均衡与紧凑，近乎消除了流水线尾部气泡。同时，Orca 通过分离轻量级控制消息与数据张量传输（仅传输 $[N_{\text{tok}}, d_{\text{model}}]$ 激活张量而不跨机传递全量调度元数据结构），将调度控制开销压到极低。

### 3.5 OSDI 2022 评测结果与遗留系统边界

在 USENIX OSDI 2022 的实验评测中（覆盖 GPT-3 345M、13B 与 175B 模型及真实变长生产追踪负载）：
- **极致的吞吐-延迟帕累托突破**：在保持同等平均延迟或严格 P99 尾延迟约束下，Orca 相比基于请求级批处理的 SOTA 基线 FasterTransformer 实现了高达 **36.9× 的有效吞吐提升**（GPT-3 175B 负载）；在同等吞吐压力下，端到端延迟降低了一个数量级以上。
- **机制消融验证**：实验证明“迭代级调度”与“选择性批处理”必须协同生效——若只做迭代级换入换出而不拆分 Attention（强行 Padding），变长开销会抵消批处理收益；反之若不做迭代级替换，静态长尾空洞依然会摧毁有效利用率。

**Orca 遗留的三大系统演进方向（直接引出后续课程）**：
1. **连续 KV Cache 预分配导致的显存碎片**：Orca 为每条请求预分配连续的最大序列长度缓冲区（Contiguous Pre-allocation），造成大量内部与外部显存浪费，严重限制了最大可并发批大小 $B$。该问题在一年后由 **vLLM（PagedAttention，Lecture 3）** 通过虚拟分页 KV Cache 彻底解决。
2. **长 Prefill 混入带来的生成停顿（Generation Stalls）**：虽然 Selective Batching 允许把一条包含数千 token 的新 Prompt 与正在生成的 Decode 拼在同一迭代里，但这次包含几千行矩阵乘法的迭代耗时可能从 ~20 ms 骤增至数百毫秒，导致同批所有正在生成的 Decode 请求在同一轮被迫全部卡顿（TPOT 尖峰）。这一矛盾直接催生了 **Sarathi-Serve 的 Chunked Prefills** 与 **DistServe / NVIDIA Dynamo 的 Prefill-Decode 物理分离（Lecture 6）**。
3. **`Split/Merge` 显式内存拷贝与碎裂 Kernel Launch**：在极高并发（如 $B = 256$）且包含大量短请求时，逐请求串行或分流发射 Attention 内核会引入不可忽视的 CPU launch 延迟与张量切片/合并开销。现代推理引擎借助 **FlashAttention `varlen` 接口** 与 **FlashInfer（Lecture 10）** 的 ragged/paged 融合内核，已经完全消除了显式的 `Split/Merge` 内存重组。

---

## 4. 横向对比与课程实验衔接（CS349D-MiniEngine Milestone 1）

### 4.1 Clipper vs Orca 系统特性对照

| 系统维度 | Clipper（NSDI 2017） | Orca（OSDI 2022） |
| :--- | :--- | :--- |
| **目标工作负载** | 通用无状态 ML 预测（图像分类、推荐、特征打分） | 自回归生成式 Transformer（GPT 系列 / 现代 LLM） |
| **执行形态假设** | 单次前向调用即完成，样本间无跨步持久状态 | 变长 Prefill + 未知步数迭代 Decode，强依赖 KV Cache |
| **批处理调度粒度** | **请求级（Request-Level）**：按队列凑批一次执行完 | **迭代级（Iteration-Level）**：单步前向后立即回收与补位 |
| **核心批处理算法** | **AIMD 自适应批上限** + **Delayed Batching** 时间窗凑批 | **Continuous Batching** + **Selective Batching（展平 + Split/Merge）** |
| **变长序列处理** | 同模型假定固定输入形状或独立请求执行 | 非 Attention 展平为 $[\sum L_i, d]$，Attention 逐请求独立计算 |
| **容错与尾部优化** | LRU 预测缓存 + Anytime Prediction 丢弃慢副本 + Bandit 路由 | 消除早结束气泡与队头阻塞 + 2D 并行（TP + PP）微批流水 |
| **遗留关键瓶颈** | 无法处理多轮自回归状态与动态变长 KV Cache | 连续 KV 预分配内存碎片（$\to$ PagedAttention）；混批 Prefill 停顿（$\to$ Chunked / PD 分离） |

### 4.2 直接衔接：CS349D-MiniEngine Milestone 1（`milestone1-batching/`）

课程官方实战作业 **Milestone 1: Batching & Continuous Batching** 正是对 Lecture 5 核心理论的最小化端到端工程复现。在起始代码（Baseline）中，`miniengine/scheduler.py` 的 `_step_baseline()` 每次仅从 `waiting` 队列取出 1 条请求，完成 `prefill` 后在 `while` 循环里逐个 token 调用 `decode_step` 直到结束，导致 GPU Decode 阶段长期以 $B = 1$ 的 GEMV 模式空转。

Milestone 1 分两个递进阶段将单请求引擎改造为 Orca 风格连续批处理引擎（详细源码拆解见 [Milestone 1 实战指南](../milestone1-batching/)）：

1. **Part A — 批量解码前向通道（Batched Forward Pass）**：
   - 在 `miniengine/engine.py` 中新增 `batched_decode(requests)` 方法：将每条在途请求最新生成的 token 堆叠为 `(batch, 1)`，将异构长度的历史 KV Cache（如 `[100, 200, 150]`）在序列维右填充至批次最大值 `max_cache_len = 200`；
   - 在 `miniengine/model.py` 中将 `attention_mask` 参数贯通至 `Attention → TransformerBlock → TransformerModel → CausalLM`，构造 `(batch, 1, 1, max_cache_len + 1)` 浮点掩码屏蔽中间无效填充区间 `[cl, max_cache_len)`，并严格传入每条请求的**真实长度 `position_ids`** 保证 RoPE 旋转位置编码正确；
   - 前向结束后再切片剔除填充区间，仅保留 `[:, :, :cl, :]` 与 `[:, :, -1:, :]` 拼接。在 `Qwen/Qwen3-4B-Instruct-2507` 模型、并发度 16 下，仅把线性层从 GEMV 转为 GEMM 即可取得 **5–7×** 的解码吞吐提升。

2. **Part B — 迭代级连续批处理（Iteration-Level Continuous Batching）**：
   - 重写 `miniengine/scheduler.py` 中的 `_step_batched()`，把原有的“单请求跑到底”拆分为单步调度契约：
     - **Phase 1（准入与逐条 Prefill）**：只要 `len(self.running) + len(to_prefill) < self.max_running`，立刻从 `waiting` 队列准入新请求并逐条执行 `engine.prefill(req)`，产出首 token 后立即加入 `self.running`；
     - **Phase 2（联合 Batched Decode 与即时回收）**：在同一 `step()` 内对全部 `self.running`（含刚完成 Prefill 的新请求）执行一次 `engine.batched_decode(self.running)`，并在循环末尾立刻移除已生成停止符或达到长度上限的请求，空出槽位在下一迭代直接承接新请求。
   - **向后继里程碑的演进伏笔**：Milestone 1 通过真实运行 `bench_serving.py` 验证了 Orca 消除静默空洞与降低排队 TTFT 的巨大收益，同时也让开发者亲眼观察到两个现象——每步 `F.pad` + `torch.cat` 引起的分配器碎片与内存上限缺失（Milestone 2 **PagedAttention** 解决），以及 Phase 1 同步逐条 Prefill 导致 Phase 2 Decode 整体卡顿（Milestone 3 **Chunked Prefill** 解决）。
