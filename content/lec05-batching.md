在 Stanford CS349D（Spring 2026，*AI Inference Infrastructure*）课程体系中，第 5 讲（Mon Apr 13：**Batching**）承接 [Lecture 03：现代推理引擎](../lec03-serving-engines/) 的显存分页与前端运行时架构，回归推理服务最核心的运行时调度原语——**批处理**（Batching）。在现代 GPU 架构上，将多条并发请求打包执行是把推理内核从**显存带宽受限**（Memory-Bandwidth-Bound）推向**计算受限**（Compute-Bound）的唯一通用手段；然而批大小的扩张天然伴随凑批排队延迟与单步执行耗时上升，与线上服务的延迟 **SLO**（Service Level Objective，服务等级目标）产生根本冲突。

本讲精研两篇奠基性 USENIX 系统论文：**Clipper**（NSDI 2017，面向通用无状态 ML 模型的 SLO 感知自适应批处理服务层，[`usenix.org/nsdi17`](https://www.usenix.org/conference/nsdi17/technical-sessions/presentation/crankshaw)）与 **Orca**（OSDI 2022，面向自回归生成式 Transformer 的迭代级调度与选择性批处理引擎，[`usenix.org/osdi22`](https://www.usenix.org/conference/osdi22/presentation/yu)），并建立两篇论文与课程实战仓库 `CS349D-MiniEngine` 中 [Milestone 1：基础引擎源码与连续批处理](../milestone1-batching/) 的源码级映射。

---

## 1. 硬件第一性原理：算力–带宽剪刀差与批处理的 Roofline 建模

### 1.1 现代 GPU 的算术强度拐点

现代 AI 加速器的矩阵计算算力增速远高于片外显存（HBM / GDDR）带宽增速，形成了持续扩大的“算力–带宽剪刀差”。依据 Roofline 性能模型，硬件的**屋顶线拐点**（Ridge Point）定义为峰值算力 $F_{\text{peak}}$ 与显存带宽 $B_{\text{mem}}$ 之比：

$$I_{\text{ridge}} = \frac{F_{\text{peak}}}{B_{\text{mem}}}$$

以 CS349D 课程基准与实战平台涉及的两款代表性 GPU 为例：

| 加速器型号 | 精度与峰值算力 $F_{\text{peak}}$ | 显存规格与带宽 $B_{\text{mem}}$ | 算术强度拐点 $I_{\text{ridge}}$ | 课程定位 |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA H100 SXM** | BF16 Tensor Core $989\text{ TFLOPS}$ | $80\text{ GB}$ HBM3，$3.35\text{ TB/s}$ | $\approx 295\text{ FLOPs/Byte}$ | 生产集群与前沿论文基准 |
| **NVIDIA L4** | BF16 Tensor Core $\approx 121\text{ TFLOPS}$ | $24\text{ GB}$ GDDR6，$300\text{ GB/s}$ | $\approx 403\text{ FLOPs/Byte}$ | `CS349D-MiniEngine` 官方实验卡 |

具体算术强度拐点计算如下：

$$I_{\text{ridge}}^{\text{H100}} = \frac{989 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ B/s}} \approx 295.2\text{ FLOPs/Byte}$$

$$I_{\text{ridge}}^{\text{L4}} = \frac{121 \times 10^{12}\text{ FLOP/s}}{300 \times 10^{9}\text{ B/s}} \approx 403.3\text{ FLOPs/Byte}$$

### 1.2 从 GEMV 到 GEMM：线性层与 KV Cache 的双带宽约束

考虑一个参数量为 $P$、采用 BF16（字节宽度 $b_w = 2\text{ B}$）存储权重的稠密 Transformer 模型。在自回归 **Decode**（解码）阶段，批大小为 $B$（每条活跃请求本步输入 $1$ 个新 Token）时：

1. **线性投影层**（`QKV_proj`、`O_proj` 与 `MLP`）：权重矩阵只需从显存读取一次（总计 $2P$ 字节），同时与 $B$ 个 Token 的激活向量相乘，总浮点运算量为 $2PB$ 次 FLOPs（每次乘加记为 $2$ FLOPs）。忽略相对极小的激活读写字节数，线性层的算术强度为：

$$I_{\text{linear}}(B) = \frac{2PB}{2P + 2B \cdot d_{\text{act}}} \approx B\text{ FLOPs/Byte}$$

   - 当 **$B = 1$** 时，线性层退化为**矩阵–向量乘**（GEMV），$I_{\text{linear}}(1) \approx 1\text{ FLOP/Byte} \ll I_{\text{ridge}}$。在 NVIDIA L4 上，有效算力利用率不足 $1 / 403 \approx 0.25\%$，Tensor Core 超过 $99\%$ 的时间在等待显存搬运权重。
   - 当 **$B > 1$** 时，线性层转化为**矩阵–矩阵乘**（GEMM），权重读取在 $B$ 条请求间完全摊销，算术强度随 $B$ 线性攀升，直到逼近 $I_{\text{ridge}}$ 才跨入计算受限区。

2. **自回归注意力层与 KV Cache 访存约束**：与通用无状态 DNN 不同，LLM 解码每步还必须为批内全部 $B$ 条请求从显存读取各自私有且无法跨请求摊销的历史 **KV Cache**。设模型层数为 $N_{\text{layers}}$、KV 头数为 $H_{\text{kv}}$、头维度为 $d_h$、KV 精度字节宽为 $b_{\text{kv}} = 2\text{ B}$，平均上下文长度为 $\bar{L}$，则单步解码的整模型总显存访存量与总计算量分别为：

$$\text{Bytes}_{\text{step}}(B, \bar{L}) = \underbrace{2P}_{\text{模型权重（共享）}} + \underbrace{B \cdot \bar{L} \cdot (2 N_{\text{layers}} H_{\text{kv}} d_h b_{\text{kv}})}_{\text{全批 KV Cache（按请求线性膨胀）}}$$

$$\text{FLOPs}_{\text{step}}(B, \bar{L}) = \underbrace{2PB}_{\text{线性层 GEMM}} + \underbrace{4 B \cdot \bar{L} \cdot N_{\text{layers}} H_q d_h}_{\text{Attention } QK^T \text{ 与 } PV}$$

其中 $H_q$ 为 Query 注意力头数，令 GQA 分组比为 $G = H_q / H_{\text{kv}}$。观察 Attention 自身的算术强度：

$$I_{\text{attn}} = \frac{4 B \bar{L} N_{\text{layers}} H_q d_h}{2 B \bar{L} N_{\text{layers}} H_{\text{kv}} d_h b_{\text{kv}}} = \frac{2 G}{b_{\text{kv}}} = G\text{ FLOPs/Byte}\quad (b_{\text{kv}} = 2\text{ B})$$

该式揭示了一个至关重要的物理事实：**增大批大小 $B$ 能线性提升线性层的算术强度，但无法提升常规 Decode Attention 的算术强度**（因为每条请求独占一份历史 KV Cache，算术强度恒被锁死在 GQA 分组比 $G$ 处，如 $G = 4$ 或 $G = 8$，远低于 $I_{\text{ridge}}$）。单步解码的最小理论延迟可写为：

$$T_{\text{step}}(B, \bar{L}) \ge \max\!\left(\frac{\text{Bytes}_{\text{step}}(B, \bar{L})}{B_{\text{mem}}},\; \frac{\text{FLOPs}_{\text{step}}(B, \bar{L})}{F_{\text{peak}}}\right)$$

对应的系统解码总吞吐为 $\text{Throughput}(B, \bar{L}) = B / T_{\text{step}}(B, \bar{L})$。

### 1.3 批处理在在线推理服务中的三重固有矛盾

即便批处理是榨取硬件利用率的必经之路，在线推理系统绝非“批越大越好”，而是始终受制于三重矛盾：

1. **排队凑批延迟**（Batching / Queueing Delay）：在低到达率 $\lambda$ 区间，为凑齐目标批大小 $B$，最早到达的请求必须等待后续 $B - 1$ 条请求抵达，期望凑批等待时间为 $\frac{B - 1}{2\lambda}$，极易击穿紧迫的端到端延迟预算。
2. **单步执行延迟膨胀**（Execution Latency Inflation）：随着 $B$ 增大，一方面 KV Cache 读取体积随 $B \cdot \bar{L}$ 线性攀升，另一方面当 $B$ 接近 $I_{\text{ridge}}$ 时线性层进入计算受限区，单次前向时间 $T_{\text{step}}$ 开始随 $B$ 线性抬升，直接推高单请求的 **TPOT**（Time-per-Output-Token）与端到端延迟。
3. **自回归序列长度异质性**（Autoregressive Length Heterogeneity）：传统视觉/分类 DNN 的单次请求输入尺寸固定、仅需执行一次前向传播，耗时高度确定；而生成式 LLM 的每条请求包含变长输入（Prefill）与事先不可知的变长自回归输出（Decode），使得传统请求级静态批处理爆发严重的空洞浪费与队头阻塞。

这两大时代（通用无状态 ML 服务 vs. 自回归生成式 LLM 服务）的批处理范式演化，正对应本讲精读的两篇里程碑论文——**Clipper** 与 **Orca**。

---

## 2. 必读论文 I：Clipper（NSDI 2017）——通用低延迟在线预测服务系统

**核心文献**：Daniel Crankshaw, Xin Wang, Giulio Zhou, Michael J. Franklin, Joseph E. Gonzalez, Ion Stoica（UC Berkeley RISELab），*Clipper: A Low-Latency Online Prediction Serving System*，Proceedings of the 14th USENIX Symposium on Networked Systems Design and Implementation（NSDI 2017），[`usenix.org/nsdi17`](https://www.usenix.org/conference/nsdi17/technical-sessions/presentation/crankshaw)。

### 2.1 研究背景与生产部署的四大工程痛点

在 Clipper 提出之前，机器学习系统社区几乎将全部精力投入在**离线训练系统**（如 TensorFlow、Caffe、MXNet、Spark MLlib），缺乏面向线上生产的通用预测服务基础设施。直接把训练框架接入在线交互式应用面临四大严峻挑战：

1. **框架高度异构与运行隔离需求**：实际业务中，同一家公司可能同时上线 Scikit-Learn 逻辑回归、Spark MLlib 梯度提升树、TensorFlow / Caffe 深度卷积网络以及纯 C++/Python 自定义模型。不同框架依赖冲突严重且缺乏统一服务接口，必须通过进程/容器隔离防止单模型崩溃或内存泄漏波及全站，同时又不能牺牲跨进程通信延迟。
2. **严苛延迟 SLO 与硬件批处理吞吐的冲突**：在线推荐、广告竞价、欺诈检测与视觉识别通常要求 **$10\text{–}50\text{ ms}$** 级别的端到端延迟 SLO；但底层 CPU SIMD 向量化指令与 GPU 必须依靠批处理才能释放高吞吐，静态硬编码批大小在硬件变更、模型替换或混部干扰下极易要么浪费算力、要么大面积违约 SLO。
3. **分布式尾部慢节点**（Stragglers）：当预测服务以多副本或模型集成（Ensemble）方式水平扩展时，个别容器遭遇操作系统调度抖动、垃圾回收（GC）或网络拥塞就会拖垮全局 P99 尾延迟。
4. **线上模型选择与准确率反馈闭环**：生产环境的数据分布会随时间漂移（Concept Drift），系统往往需要同时维护多个模型版本或跨框架集成模型，依据在线真实观测反馈（Feedback）动态调整路由或融合权重，而无需人工反复下线重训与切换。

### 2.2 两层解耦架构：模型抽象层与模型选择层

Clipper 的核心架构哲学是**关注点分离**（Separation of Concerns）：将批处理、预测缓存、容错与动态模型选择等所有模型无关的系统共性机制，下沉到一个用高性能 C++ 编写的统一代理层中，形成上下解耦的两层架构：

```text
Client Queries ──▶ ┌─────────────────────────────────────────────────────┐
                   │        Model Selection Layer（模型选择层）           │
Feedback Loop  ──▶ │  • Single-Model Selection (Exp3 / UCB / Bandit)      │
                   │  • Ensemble Combination & Weight Adaptation          │
                   │  • Anytime Prediction (Global Deadline Straggler Cut)│
                   └─────────────────────────┬───────────────────────────┘
                                             │  Unified Query Dispatch
                                             ▼
                   ┌─────────────────────────────────────────────────────┐
                   │        Model Abstraction Layer（模型抽象层）         │
                   │  • Prediction Cache: LRU(model_id, ver, input_hash)  │
                   │  • Per-Model Adaptive Batching Queue (AIMD + Delay)  │
                   │  • Lightweight RPC / Shared-Memory Ring Buffer       │
                   └──────┬──────────────────┬───────────────────┬───────┘
                          ▼                  ▼                   ▼
                   ┌──────────────┐   ┌──────────────┐    ┌──────────────┐
                   │ Docker Cont. │   │ Docker Cont. │    │ Docker Cont. │
                   │ TensorFlow   │   │ Caffe (GPU)  │    │ Spark/PyTorch│
                   │ predict(B)   │   │ predict(B)   │    │ predict(B)   │
                   └──────────────┘   └──────────────┘    └──────────────┘
```

1. **模型抽象层**（Model Abstraction Layer）：
   - **容器化隔离与零侵入封装**：每个部署的模型（及其水平扩展的多个副本）运行在独立的 **Docker 容器**中，容器内仅运行极简的语言适配器（Model Container Adapter），向 Clipper 核心暴露统一的窄接口 `predict(batch_inputs) -> batch_outputs`。无论底层是 TensorFlow Session、Caffe Net、Spark RDD 还是 Scikit-Learn 管道，对上层调度器完全透明。
   - **低开销跨容器通信**：模型容器与 Clipper 代理核心之间通过轻量级 RPC 与共享内存 / 异步套接字通信，避免臃肿的 HTTP/JSON 序列化开销；输入输出采用紧凑二进制编码，确保代理层引入的额外延迟保持在**亚毫秒级**。
   - **缓存与自适应批处理队列**：预测缓存与每个模型专属的自适应批处理队列均驻留在该层，统一服务所有后端框架。
2. **模型选择层**（Model Selection Layer）：
   - 位于抽象层之上，直接面向客户端请求与应用层回传的真实标签反馈（如点击/未点击、真实分类标签）。
   - 维护**单模型选择策略**与**多模型集成融合策略**，并基于全局截止时间（Deadline）实现**随时预测**（Anytime Prediction），在遇到慢节点时截断长尾等待。

### 2.3 预测结果缓存（Prediction Caching）

现实线上推理流量的输入特征普遍服从高度偏斜的幂律分布（例如电商热点商品图像、高频重复的用户画像特征或相同广告上下文）。Clipper 在请求进入模型批处理队列之前设置了一个高速内存 **LRU 预测缓存**：

- **缓存键设计**：以三元组 `(model_id, model_version, input_hash)` 为键（对于部分非精确特征可结合标准化哈希），存储对应的预测输出向量。
- **执行路径**：
  - 缓存命中（Hit）：代理层直接以 $O(1)$ 内存读取耗时短路返回预测结果，完全绕过输入序列化、跨容器 RPC、批处理排队以及后端模型前向计算；
  - 缓存未命中（Miss）：请求被压入对应模型的批处理队列，待模型容器完成批量推理返回结果后，将结果返回上层并异步写回 LRU 缓存。
- **跨层协同收益**：在集成模型场景下，即使某条查询的 $k$ 个基模型中只有部分命中缓存，Clipper 也能仅向未命中的模型容器派发子请求，进一步削减后端算力消耗。

### 2.4 自适应批处理（AIMD）与延迟批处理（Delayed Batching）

这是 Clipper 对推理系统领域最深远的贡献之一。对于绝大多数支持向量化或 GPU 并行的模型容器，处理大小为 $b$ 的批次所需的总执行时间（含跨容器传输、反序列化与模型前向）可高度近似地建模为仿射线性函数：

$$T_{\text{exec}}(b) \approx \alpha \cdot b + \beta$$

其中：
- $\beta > 0$ 代表**单次批调用的固定开销**（RPC 往返延迟、内核启动开销、缓存冷启动与权重读取基线耗时）；
- $\alpha > 0$ 代表**单样本增量计算开销**。

由此可得该批次下的有效吞吐量为：

$$\text{Throughput}(b) = \frac{b}{\alpha b + \beta} = \frac{1}{\alpha + \beta / b}$$

当 $b$ 从 $1$ 增大时，固定开销 $\beta / b$ 被迅速摊薄，吞吐量单调递增并渐近趋近于理论上限 $1 / \alpha$；但与此同时，单批执行延迟 $T_{\text{exec}}(b)$ 线性上升，且凑批等待时间增加。由于 $(\alpha, \beta)$ 强烈依赖于底层硬件（CPU 核数、GPU 型号）、框架实现、模型复杂度以及宿主机实时资源争抢，**无法通过离线静态标定一劳永逸地固定最优批大小**。

#### (1) AIMD 自适应批大小探索算法

Clipper 创造性地借鉴了 TCP 拥塞控制的**加性增、乘性减**（Additive-Increase, Multiplicative-Decrease, AIMD）反馈控制律，在运行时为每个模型容器动态探索并追踪当前环境下的**最大安全批大小上限** $b_{\max}$：

$$b_{\max}^{(t+1)} = \begin{cases} b_{\max}^{(t)} + \delta, & \text{if } T_{\text{obs}}^{(t)} \le T_{\text{SLO}} - T_{\text{margin}} \\[6pt] \max\!\left(1,\; \left\lfloor \gamma \cdot b_{\max}^{(t)} \right\rfloor\right), & \text{if } T_{\text{obs}}^{(t)} > T_{\text{SLO}} - T_{\text{margin}} \end{cases}$$

其中 $T_{\text{obs}}^{(t)}$ 为第 $t$ 次批处理实际观测到的往返执行延迟，$T_{\text{SLO}}$ 为该模型分配的延迟预算，$T_{\text{margin}}$ 为安全裕量：

- **加性增**（Additive Increase，典型取 $\delta = 1$）：只要最新一个满载批次的实际执行延迟仍安全处于截止时间预算之内，控制器就以固定步长温和增加 $b_{\max}$，持续向右试探吞吐更高的工作点；
- **乘性减**（Multiplicative Decrease，典型取 $\gamma \in [0.5, 0.9]$，Clipper 默认 $\gamma = 0.9$ 或 $0.5$ 依策略配置）：一旦某次观测延迟越过安全阈值（例如因宿主机后台任务抢占 CPU/GPU 导致 $\alpha$ 或 $\beta$ 突增），控制器立刻成比例大幅缩减 $b_{\max}$，迅速退出过载区，防止队列雪崩与连续 SLO 违约。

当系统环境稳定时，$b_{\max}$ 会收敛并在满足 $T_{\text{exec}}(b^*) \le T_{\text{SLO}} - T_{\text{margin}}$ 的最优最大安全批大小 $b^*$ 附近呈现经典的**锯齿状稳态振荡**（Sawtooth Equilibrium），无需任何人工调参即可自动适配从 CPU 到 GPU、从逻辑回归到 ResNet 的任意异构后端。

#### (2) 延迟批处理（Delayed Batching）

仅靠 AIMD 维护最大批上限 $b_{\max}$ 仍无法解决**低负载凑批困境**：当模型容器空闲且等待队列中当前有 $k$ 条请求满足 $0 < k < b_{\max}$ 时：
- 若立刻派发这 $k$ 条请求，高固定开销 $\beta$ 会导致单位吞吐偏低，且容器在执行这批小请求的 $T_{\text{exec}}(k)$ 时间内无法响应紧随其后到达的并发请求；
- 若强行死等凑满 $b_{\max}$，当流量稀疏时队列头部最早到达的请求可能干等超时，直接违背延迟 SLO。

Clipper 为此引入**延迟批处理**（Delayed Batching）机制：
1. 队列中每条请求 $r_i$ 携带到达时间戳 $t_{\text{arr}, i}$ 与全局截止时间 $t_{\text{dl}, i} = t_{\text{arr}, i} + T_{\text{SLO}}$；
2. 设队列头（最老请求）的剩余可用延迟裕量（Deadline Slack）为：

$$S_{\text{head}}(t_{\text{now}}) = t_{\text{dl}, \text{head}} - t_{\text{now}} - \hat{T}_{\text{exec}}(b_{\max})$$

3. 当模型容器就绪但队列长度 $k < b_{\max}$ 时，若 $S_{\text{head}} > 0$，调度器并不立即派发，而是短暂延迟等待最多 $\min(S_{\text{head}}, \tau_{\text{delay}})$ 的微小时间窗（例如几毫秒），以“吸收”随后抵达的并发请求并扩大实际批大小；
4. 一旦**队列凑满 $b_{\max}$** 或**最老请求的延迟裕量耗尽**（$S_{\text{head}} \le 0$），调度器立即触发派发，确保严格守住最老请求的延迟底线。

### 2.5 慢节点缓解与随时预测（Anytime Prediction）

在生产环境中，一次客户端查询往往需要并行调用多个底层模型（例如集成模型 Ensemble）或多个冗余副本。传统的同步屏障（Synchronization Barrier）必须等全部 $M$ 个后端全部返回才能聚合响应，只要其中任意一个副本发生 GC 停顿、网络丢包或硬件抖动（Straggler），整次请求的端到端延迟就会被拉升至最慢副本的耗时，造成严重的 P99 尾延迟毛刺。

Clipper 提出**随时预测**（Anytime Prediction）抽象来根治慢节点放大效应：

- **全局硬截止时间约束**：模型选择层为每次用户查询设定严格的全局截止时间 $t_{\text{deadline}}$，向所有关联模型并行下发异步查询；
- **渐进收集与超时截断**：选择层持续接收率先返回的模型输出。当 $t_{\text{now}}$ 逼近 $t_{\text{deadline}}$ 时，即使仍有少数慢模型容器未返回预测结果，Clipper **绝不再继续阻塞等待**，而是立刻使用已按时抵达的结果子集 $\mathcal{S} \subseteq \{1, \dots, M\}$ 完成最终决策融合并返回客户端；
- **概率/精度平滑降级**：在多模型集成（如 $M$ 个基分类器加权投票）中，丢弃 1–2 个超时基模型对整体准确率的损失通常微乎其微（往往不足 $0.5\%$），却能把原本高达数百毫秒的 P99 尾延迟尖峰彻底削平在 SLO 预算以内。如果极端情况下没有任何模型按时返回，选择层还可以降级返回一个基于先验分布或轻量本地回退模型的默认预测（Default Prediction）。

### 2.6 多臂老虎机模型选择与在线集成（Bandit-Based Selection）

为了应对现实流量中常见的数据分布漂移与多候选模型择优问题，Clipper 的模型选择层内置了基于**在线学习与多臂老虎机**（Multi-Armed Bandit）的路由和集成策略：

1. **单模型动态选择**（Single-Model Selection）：
   - 将每个候选模型 $m \in \{1, \dots, K\}$ 视作老虎机的一条臂，利用 **Exp3**（针对非平稳/对抗环境的指数权重探索–利用算法）或 **UCB**（置信上界算法），依据业务侧异步回传的真实反馈持续更新各模型的选择概率分布；
   - 在**探索**（Exploration，以小概率试探备选模型以感知漂移）与**利用**（Exploitation，将绝大多数流量路由至当前线上表现最佳的模型）之间自动平衡。当线上数据特征发生漂移、原先最优模型准确率下滑时，Bandit 策略无需人工干预即可自动完成平滑流量切换。
2. **多模型集成融合**（Ensemble Combination）：
   - 将同一查询并行发往多个异构基模型（例如深度网络 + 梯度提升树 + 线性模型），选择层维护一组动态置信权重 $w = (w_1, \dots, w_K)$，最终输出为已返回模型子集 $\mathcal{S}$ 的加权组合：

   $$\hat{y}(x) = \frac{\sum_{m \in \mathcal{S}} w_m \cdot f_m(x)}{\sum_{m \in \mathcal{S}} w_m}$$

   - 收到真实标签反馈后，通过在线权重更新算法（如 Exp4 或在线最小二乘 / 感知机更新）自动提高准确基模型的权重、压低劣化模型的权重。
3. **模型特定降载优化**（Straggler-Aware / Model-Specific Optimizations）：
   - 论文同时探讨了在集成内部引入异构快/慢模型组合，以及在极端高负载下动态裁剪集成规模或切换轻量近似模型，在准确率与延迟 SLO 之间实现连续可控的帕累托权衡。

### 2.7 NSDI '17 实证结果与面对 LLM 时的结构性失效

在 USENIX NSDI 2017 的系统评测中（涵盖 TensorFlow、Caffe、Spark MLlib 与 Scikit-Learn 等多种框架及图像分类、手写数字识别、推荐打分等真实任务）：
- **吞吐量跃升超一个数量级**：在严格的 **$20\text{ ms}$ 延迟 SLO** 下，借助 AIMD 自适应批处理与 Delayed Batching，Clipper 相比无批处理或保守静态批配置实现了 **$> 10\times$ 的吞吐提升**，同时接近各框架手调最优离线批处理的硬件吞吐极限；
- **极低代理开销与尾延迟削峰**：容器化代理层与共享内存通信仅引入**亚毫秒级**额外延迟；在人为注入慢节点干扰的集成推理实验中，Anytime Prediction 成功将 P99 尾延迟牢牢锁死在 SLO 线内，而分类准确率下降几乎可忽略；
- **动态漂移自适应**：在模拟概念漂移流上，Bandit 选择层迅速识别出新环境下的最优模型，显著超越静态固定路由。

**然而，当我们将 Clipper 的系统抽象直接迁移到自回归大语言模型（LLM）服务时，会遭遇三大结构性失效**：

1. **“无状态单步执行”前提彻底崩塌**：Clipper 假定每条请求经由一次 `predict(x)` 调用即结束生命周期，请求之间无跨步持久状态；而 LLM 单条请求包含“$1$ 次变长 Prefill + 数十至数千次自回归 Decode”，且每一步都强依赖持续增长的跨步显存状态 **KV Cache**。
2. **仿射线性耗时模型 $T_{\text{exec}}(b) \approx \alpha b + \beta$ 失效**：在无状态图像分类中，固定分辨率输入使 $(\alpha, \beta)$ 高度平稳；在 LLM 服务中，批次内各请求的 Prompt 长度与已生成 KV 长度千差万别且每步都在变化，单次迭代耗时呈剧烈非平稳波动。若强行套用 AIMD 控制器，非平稳延迟抖动会触发频繁误判与乘性减振荡，彻底丧失控制稳定性。
3. **请求级批处理绑定引发海量空洞与队头阻塞**：Clipper 以整条请求为原子粒度凑批派发、整批返回。若将多条生成长度悬殊的 LLM 请求绑定在同一静态批次中，早结束请求无法释放 GPU 槽位，新到达请求无法中途插入——这一痛点直接催生了生成式大模型服务系统的开山之作 **Orca**。

---

## 3. 必读论文 II：Orca（OSDI 2022）——生成式 Transformer 的迭代级与选择性批处理

**核心文献**：Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, Byung-Gon Chun（Seoul National University / FriendliAI），*Orca: A Distributed Serving System for Transformer-Based Generative Models*，Proceedings of the 16th USENIX Symposium on Operating Systems Design and Implementation（OSDI 2022），[`usenix.org/osdi22`](https://www.usenix.org/conference/osdi22/presentation/yu)。

### 3.1 诊断：为什么请求级静态批处理在生成式 LLM 上彻底失效？

在 Orca 诞生之前，业界最强的开源分布式 Transformer 推理组合是 **NVIDIA Triton Inference Server + FasterTransformer**。这类系统沿用了传统 DNN 的**请求级批处理**（Request-Level / Static Batching）契约：调度器从等待队列凑齐 $B$ 条请求组成一个静态批次，一次性移交给执行引擎；引擎内部运行完整的自回归生成循环，直到**批次中全部 $B$ 条请求都生成 `<EOS>` 或达到最大长度上限**，才将整批结果返回给客户端，并腾出引擎接纳下一批请求。

```text
Request-Level Static Batching (Batch Size = 4)
Step:    1   2   3   4   5   6   7   8
Req 1: [ P | D | D |<E>| · | · | · | · ]   ← 第4步结束，后4步槽位全部空转浪费！
Req 2: [ P | D | D | D | D | D | D |<E>]   ← 长尾请求绑架整个批次至第8步
Req 3: [ P | D |<E>| · | · | · | · | · ]   ← 第3步结束，后5步空转！
Req 4: [ P | D | D | D |<E>| · | · | · ]   ← 第5步结束，后3步空转！
Req 5: (t=2 到达) ─────── 阻塞排队，直到 Step 8 整批结束后才能开始 Prefill ───────▶ [ P | ...

Iteration-Level Continuous Batching (Orca, Max Batch Size = 4)
Step:    1   2   3   4   5   6   7   8
Slot 0: [R1:P|R1:D|R1:D|R1:E|R6:P|R6:D|R6:D|R6:E]  ← R1 结束，下一步立即由 R6 顶替
Slot 1: [R2:P|R2:D|R2:D|R2:D|R2:D|R2:D|R2:D|R2:E]  ← R2 持续推进，不阻塞他人
Slot 2: [R3:P|R3:D|R3:E|R5:P|R5:D|R5:D|R5:E|R7:P]  ← R3 第3步结束，R5 第4步立刻插入！
Slot 3: [R4:P|R4:D|R4:D|R4:D|R4:E|R8:P|R8:D|R8:D]  ← 零空洞、零队头阻塞，满载运行
```

Yu 等人在论文中精准剖析了请求级静态批处理在生成式 Transformer 上的**三大致命缺陷**：

#### 缺陷 1：早结束空洞（Early-Finish Bubble / Trailing Slot Waste）

由于自回归生成长度 $L_i$（直至输出停止符 `<EOS>`）具有高度随机性与长尾特征，同批内各请求的实际步数往往相差一个数量级。设一个静态批次包含 $B$ 条请求，它们的实际生成步数分别为 $L_1, L_2, \dots, L_B$。在请求级批处理下，系统必须执行 $L_{\max} = \max_{1 \le i \le B} L_i$ 步，总计消耗 $B \cdot L_{\max}$ 个“槽位–迭代”（Slot-Iterations），但真正产出有效 Token 的槽位–迭代数仅为 $\sum_{i=1}^B L_i$。因此，静态批处理的**槽位浪费率**为：

$$\text{Waste}_{\text{static}}(B) = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot \max_{1 \le i \le B} L_i}$$

- **均匀分布下的理论下界**：即使假设输出长度服从非常温和的连续均匀分布 $L_i \stackrel{\text{i.i.d.}}{\sim} \text{Uniform}(0, L_{\text{cap}})$，由顺序统计量性质知 $\mathbb{E}[L_i] = \frac{1}{2} L_{\text{cap}}$ 且 $\mathbb{E}[\max_{1 \le i \le B} L_i] = \frac{B}{B+1} L_{\text{cap}}$，因此期望有效利用率仅为 $\frac{B+1}{2B}$，浪费率渐近趋近于：

$$\lim_{B \to \infty} \left(1 - \frac{B + 1}{2B}\right) = 50\%$$

- **真实重尾分布下的灾难性浪费**：在真实的线上 LLM 对话与代码生成轨迹中，请求输出长度呈高度偏斜的重尾分布（大量 10–30 Token 的简短回复与少量 500–2048 Token 的长文/推理混杂）。只要批次中混入 1 条超长请求，其余 $B - 1$ 条早结束请求就必须持续填充无意义的 Padding Token 陪跑计算且霸占 KV Cache 显存，**真实槽位浪费率常高达 $70\%$ 至 $85\%$ 以上**。

#### 缺陷 2：晚到达队头阻塞（Late-Join / Head-of-Line Blocking）

在请求级静态批处理下，一旦批次启动，引擎大门即对等待队列彻底关闭。即使第 3 步时已有 6 个槽位因提前结束而空转、GPU 算力与显存存在大量富余，第 2 步刚到达的新请求（哪怕只需要生成 10 个 Token）也**无法中途加入**当前批次，必须死等旧批次里最长的那条请求彻底跑完后才能开启 Prefill。这不仅直接推高了新请求的排队延迟与 **TTFT**（Time-to-First-Token），还会在波谷期拉低系统的平均并发度。

#### 缺陷 3：变长张量形状冲突阻碍直接合批

即便调度器强行允许新请求在任意迭代中途插入正在运行的批次，底层执行引擎会立刻遭遇严峻的**张量维度异质性冲突**：
- **刚加入的新请求**处于 **Initiation（Prefill）阶段**：需要一次性输入完整的提示词序列（长度 $L_{\text{in},i} > 1$，例如 512 个 Token），且历史 KV Cache 长度为 $0$；
- **原本在途的旧请求**处于 **Increment（Decode）阶段**：每步仅输入 $1$ 个刚生成的 Token，但不同请求积累的历史 KV Cache 长度互不相同（例如 $45, 128, 310$）。

传统框架（如 PyTorch / TensorFlow 常规前向或 FasterTransformer）的批量算子要求输入张量具备规则的三维形状 `[batch_size, seq_len, d_model]`。如果为了把长度为 $512$ 的 Prefill 请求和 $15$ 条长度为 $1$ 的 Decode 请求塞进同一个 `[16, 512, d_model]` 张量而强行**零填充**（Zero-Padding），则 $15 \times 511 = 7{,}665$ 个填充位置全部在做无效计算，计算浪费比超过 $93\%$，彻底抵消批处理收益。

### 3.2 核心创新一：迭代级调度（Iteration-Level Scheduling）

Orca 的第一项突破，是将调度器（Scheduler）与执行引擎（Execution Engine）之间的控制契约从“**按整条请求执行**”彻底重构为“**按单次迭代执行**”——即如今大模型推理业界通行的 **Continuous Batching**（连续批处理）。

#### 控制流反转与核心伪代码

在 Orca 中，执行引擎不再内部循环运行自回归 `while` 直到请求完成，而是向上层暴露一个原子的单步前向接口 `RunIteration(batch_requests)`。中央调度器掌控全生命周期的迭代循环：

```python
# Orca Iteration-Level Scheduling 主控循环（逻辑还原自 OSDI '22 Algorithm 1）
def orca_scheduler_loop(engine, request_pool, max_batch_size):
    running_requests = []
    while True:
        # 1. Select: 按 FCFS + 显存/槽位容量预算，从等待池准入新请求补齐空位
        selected_batch = select_requests(
            running_requests, request_pool, max_batch_size
        )
        if not selected_batch:
            wait_for_new_request()
            continue

        # 2. Schedule: 构造轻量级迭代控制元数据（区分 Prefill / Decode 与各自长度）
        batch_metadata = build_iteration_metadata(selected_batch)

        # 3. Execute: 下发给分布式引擎，恰好执行 1 轮全层 Transformer 前向 + 采样
        #    - 新准入请求完成完整 Prompt 的 Prefill（Initiation）并产出第 1 个输出 Token
        #    - 在途老请求完成 1 个新 Token 的 Decode（Increment）并产出下 1 个输出 Token
        generated_tokens = engine.run_single_iteration(batch_metadata)

        # 4. Process & Early Retire: 立即流式返回 Token，并即时回收已完成请求的槽位与 KV 显存
        next_running = []
        for req, tok in zip(selected_batch, generated_tokens):
            req.append_token(tok)
            stream_token_to_client(req, tok)
            if tok == EOS_TOKEN or req.output_len >= req.max_tokens:
                engine.free_kv_cache(req)   # 立刻释放槽位与 KV Cache
                req.mark_completed()
            else:
                next_running.append(req)
        running_requests = next_running
```

这一看似简洁的架构反转，同时根除了前文诊断的前两大顽疾：
1. **消除早结束空洞**：任意请求一旦产出 `<EOS>`，在当前迭代结束后的毫秒内立刻退休并释放计算槽位与 KV Cache，紧接着的**下一次迭代**即可被新请求填满；
2. **消除晚到达队头阻塞**：只要活跃槽位未满（且显存预算允许），新到达的请求无需等待任何在途老请求完成，在**下一个迭代边界**即可立即切入系统开始 Prefill 并流式输出首字。

#### 原版 Orca 的准入与显存上限约束（`max_tokens` 保守预留）

必须特别指出一个连接 Lecture 05 与 [Lecture 03](../lec03-serving-engines/) 的关键历史细节：为了防止在途请求在持续 Decode 过程中突然耗尽 GPU 显存导致 OOM，原版 Orca 在 `select_requests()` 准入检查时，对每条请求按其声明的**最大可能序列总长度** $L_{\text{in},i} + L_{\text{max\_gen},i}$ 提前预留一块连续的 KV Cache 缓冲区，确保 $\sum_{i \in \text{running}} M_{\text{kv}}(L_{\text{in},i} + L_{\text{max\_gen},i}) \le M_{\text{KV\_budget}}$。这种保守连续预留虽然保证了运行时零 OOM，却埋下了严重的显存内部/外部碎片隐患——一年后，vLLM / PagedAttention 正是针对原版 Orca 的这一显存管理短板实现了 $2\times$–$4\times$ 的进一步吞吐跃升。

### 3.3 核心创新二：选择性批处理（Selective Batching）

为了破解缺陷 3（将变长 Prefill 与不同历史长度的 Decode 塞入同一迭代且**零 Padding**），Orca 深入解剖了 Decoder-Only Transformer 层的计算图结构，提出了**选择性批处理**（Selective Batching）。

#### Transformer 层算子的本质二分法

在标准 Decoder-Only Transformer 的每一层中，全部算子按照**是否存在跨 Token 序列内依赖**，可以严格划分为截然不同的两大类：

| 算子类别 | 代表算子 | 数学特征与输入依赖 | 能否跨异构请求无 Padding 合并批处理？ |
| :--- | :--- | :--- | :--- |
| **Token-Wise**（逐 Token 独立算子） | `LayerNorm` / `RMSNorm`、`QKV Linear Projection`、`Attention Output Projection`、`MLP / FFN`（含 GeLU / SwiGLU）、`Residual Add`、`LM Head` | 对每个 Token 的隐状态向量 $h \in \mathbb{R}^{d_{\text{model}}}$ 独立施加相同的线性/逐元素变换，完全不依赖同序列其他 Token 或历史 KV Cache | **可以！** 只需沿 Token 维度展平拼接为紧凑 2D 矩阵，执行单次大 GEMM，零 Padding |
| **Sequence-Wise**（序列内交互算子） | **`Self-Attention`**（含 $QK^T$、因果掩码、Softmax、$PV$ 及 KV Cache 读写） | 请求 $i$ 的查询矩阵 $Q_i$ 只能与请求 $i$ 自己的历史键值缓存 $(K_i, V_i)$ 交互，各请求形状互异（Prefill 为 $[L_{\text{in},i}, L_{\text{in},i}]$，Decode 为 $[1, L_{\text{ctx},i}]$） | **不可直接合并！** 在原版 Orca 中拆分为逐请求独立调用 Attention 内核 |

#### 展平张量流与 `Split` / `Merge` 执行剖析

基于上述二分法，Orca 放弃了“将整个 Transformer 层统一套在 `[batch, seq_len, d_model]` 壳子里”的传统思路，转而**仅对非 Attention 的 Token-Wise 算子做紧凑批处理，在 Attention 算子边界执行 `Split` 与 `Merge`**：

设本轮迭代共有 $B$ 条活跃请求，第 $i$ 条请求在本轮待处理的输入 Token 数为 $n_i$：
- 若请求 $i$ 处于 **Prefill（Initiation）阶段**，$n_i = L_{\text{in},i}$（完整提示词长度，如 $n_1 = 512$）；
- 若请求 $i$ 处于 **Decode（Increment）阶段**，$n_i = 1$（上一步生成的单个新 Token）。

本轮迭代的全局打包 Token 总数为：

$$N_{\text{tok}} = \sum_{i=1}^{B} n_i$$

单层 Transformer 的完整数据流分为四个步骤：

1. **展平拼接**（Pack / Flatten）：不插入任何零填充，直接将全部 $B$ 条请求的输入隐状态沿行方向拼接为紧凑二维张量：

   $$X_{\text{flat}} \in \mathbb{R}^{N_{\text{tok}} \times d_{\text{model}}}$$

2. **批量执行前置 Token-Wise 算子**：在 $[N_{\text{tok}}, d_{\text{model}}]$ 上一次性执行 `LayerNorm` 与合并的 `QKV Linear Projection`：

   $$[Q_{\text{flat}}, K_{\text{flat}}, V_{\text{flat}}] = \text{LN}(X_{\text{flat}}) W_{QKV} \in \mathbb{R}^{N_{\text{tok}} \times (d_q + 2 d_{kv})}$$

   由于 $N_{\text{tok}} = \sum_{i=1}^B n_i$ 将所有 Prefill 与 Decode Token 汇集成单个大矩阵乘，线性层的算术强度直接跃升至 $I \approx N_{\text{tok}}\text{ FLOPs/Byte}$。**即使批内只有 $1$ 条长 $512$ 的 Prefill 请求和 $15$ 条单步 Decode 请求，$N_{\text{tok}} = 527 > I_{\text{ridge}}$，这 $15$ 条 Decode Token 全部免费搭上了 Prefill 权重读取的“顺风车”，瞬间摆脱了 GEMV 显存墙！**
3. **`Split` $\to$ 逐请求独立 `Attention` $\to$ `Merge`**：
   - **`Split`**：依据各请求边界长度 $[n_1, n_2, \dots, n_B]$ 将 $Q_{\text{flat}}, K_{\text{flat}}, V_{\text{flat}}$ 切分为 $B$ 个独立张量片段 $(Q_i, K_i, V_i)$，其中 $Q_i \in \mathbb{R}^{n_i \times d_q}$；
   - **逐请求 `Attention`**：对每条请求 $i \in \{1, \dots, B\}$ 独立执行各自的注意力内核（在 GPU 上可借由独立 CUDA Stream 或轻量化核函数发射）：
     - 若为 Prefill 请求（$n_i = L_{\text{in},i}$）：计算因果自注意力 $\text{Softmax}\!\left(\frac{Q_i K_i^T}{\sqrt{d_h}} + M_{\text{causal}}\right) V_i$，并将 $(K_i, V_i)$ 写入请求 $i$ 的初始 KV Cache；
     - 若为 Decode 请求（$n_i = 1$）：先将新算出的 $(K_i, V_i)$ 追加写入请求 $i$ 历史 KV Cache 末尾（长度从 $L_{\text{ctx},i}-1$ 增至 $L_{\text{ctx},i}$），再执行单步向量–矩阵注意力 $\text{Softmax}\!\left(\frac{q_i K_{i,1:L_{\text{ctx},i}}^T}{\sqrt{d_h}}\right) V_{i,1:L_{\text{ctx},i}}$；
   - **`Merge`**：将 $B$ 条请求各自产出的注意力输出张量 $O_i \in \mathbb{R}^{n_i \times d_{\text{model}}}$ 重新沿行方向拼接回紧凑二维张量 $O_{\text{flat}} \in \mathbb{R}^{N_{\text{tok}} \times d_{\text{model}}}$。
4. **批量执行后置 Token-Wise 算子**：在 $[N_{\text{tok}}, d_{\text{model}}]$ 上继续以单次大 GEMM 执行 `Attention Output Projection`、`Residual Add`、`Post-Attention LayerNorm`、两层 `MLP / FFN` 以及末层的 `LM Head`（注意：仅需对每条请求的**最后一个 Token** 提取 logits 进行采样，可进一步省去 Prefill 非尾 Token 的词表投影计算）。

```text
Input Tokens: [Req1: 4 tok (Prefill)] + [Req2: 1 tok (Decode)] + [Req3: 1 tok (Decode)]
                                    │
                                    ▼  Pack (Zero Padding)
                   X_flat: shape [N_tok = 6, d_model]
                                    │
                                    ▼  Batched LayerNorm + QKV GEMM (单次大矩阵乘)
               Q_flat, K_flat, V_flat: shape [6, d_q/kv]
                                    │
                    ┌───────────────┼───────────────┐   Split (按 [4, 1, 1] 切分)
                    ▼               ▼               ▼
             [Req1: Attn]    [Req2: Attn]    [Req3: Attn]
             Prefill 4×4     Decode 1×L2     Decode 1×L3
             Write KV_1      Append KV_2     Append KV_3
                    │               │               │
                    └───────────────┼───────────────┘   Merge (重新拼接)
                                    ▼
                   O_flat: shape [N_tok = 6, d_model]
                                    │
                                    ▼  Batched O_proj + Residual + LN + MLP (单次大矩阵乘)
                  Output: shape [N_tok = 6, d_model]
```

### 3.4 分布式二维并行架构：层内张量并行与层间流水线并行

千亿级大模型（如论文核心评测对象 **GPT-3 175B**，FP16 权重高达 $350\text{ GB}$）无法装入单张 GPU，必须采用多机多卡分布式并行。Orca 将迭代级调度与选择性批处理无缝融入**二维混合并行**（Intra-Layer Tensor Parallelism + Inter-Layer Pipeline Parallelism），并解决了传统静态流水线的严重气泡问题。

#### 1. 层内张量并行（Intra-Layer Tensor Parallelism, TP）

Orca 沿用 Megatron-LM 风格的张量切分方案（详见 [Lecture 02：分布式推理并行](../lec02-parallelism/)）：
- **Column-Parallel（列切分）**：`QKV Projection` 权重与 `MLP` 第一层升维权重沿输出通道维均匀切分到 $T$ 个 TP Rank；
- **本地逐头独立 Attention**：注意力头维度（$H_q, H_{\text{kv}}$）沿 $T$ 个 TP Rank 天然正交切分，每个 Rank 仅维护所属注意力头的局部 KV Cache，并在 `Split` 后本地独立执行逐请求 Attention，全程零跨卡通信；
- **Row-Parallel（行切分）+ `AllReduce`**：`Output Projection` 与 `MLP` 第二层降维权重沿输入通道维切分，计算完毕后执行一次跨 TP Rank 的 `AllReduce` 规约汇总。
- **与选择性批处理的天然兼容性**：由于展平张量 $X_{\text{flat}} \in \mathbb{R}^{N_{\text{tok}} \times d_{\text{model}}}$ 在所有 TP Rank 上具有完全相同的 Token 行数 $N_{\text{tok}}$ 与隐藏维度 $d_{\text{model}}$，无论当前批次混合了多少条变长 Prefill 与 Decode 请求，`AllReduce` 规约通信完全透明，无需任何额外同步或填充。

#### 2. 层间流水线并行（Inter-Layer Pipeline Parallelism, PP）与迭代微批流水

将模型的 $N_{\text{layers}}$ 层均匀切分到 $P$ 个流水线阶段（Pipeline Stages / Workers，每个 Stage 内部可由 $T$ 张卡组成 TP 组）：

- **传统静态批处理的流水线空泡难题**：在请求级批处理中，即使将大批次拆为多个微批注入流水线，当靠后步数中部分微批里的请求提前结束时，后半程的流水线各 Stage 会出现大面积不均衡空转（Trailing Pipeline Bubbles）。
- **Orca 的多并发迭代微批**（Concurrent Iteration Micro-Batches）：
  - 中央调度器同时维护 $K$ 个并发在飞的迭代批次（通常令 $K = P$，恰好等于流水线阶段数），以迭代为单位源源不断向 Stage 1 注入新的混合微批；
  - 当微批 $b_1$ 在 Stage 1 完成前 $N_{\text{layers}}/P$ 层计算并将紧凑的 $[N_{\text{tok}}, d_{\text{model}}]$ 激活张量通过 NCCL `Send/Recv` 推给 Stage 2 时，Stage 1 立刻开始处理微批 $b_2$；
  - 当微批 $b_1$ 走出末级 Stage $P$ 并完成采样后，控制权立刻返回调度器：调度器在微秒级内回收 $b_1$ 中已结束的请求、立刻从等待池补充新请求，并将更新后的新微批重新推入 Stage 1；
  - 由此，所有 $P$ 个流水线 Stage 始终被满载且紧凑的微批填满，几乎彻底消除了流水线尾部气泡。

#### 3. 控制平面与数据平面彻底解耦

在分布式执行中，Orca 严格分离了**控制消息**（Control Messages）与**张量数据流**（Data Flow）：
- **控制平面**：中央调度器通过轻量级异步 RPC（如 gRPC）向各个 Worker 发送极小的控制指令（仅包含本次迭代批次的请求 ID 列表、各请求所处阶段 Prefill/Decode、Token 长度及新增 Token ID），字节数极小且可提前流水下发；
- **数据平面**：各 Worker 之间仅通过高速 GPU 互联（NVLink / InfiniBand NCCL）点对点传输纯粹的浮点激活张量 $[N_{\text{tok}}, d_{\text{model}}]$，不在数据通道中夹带复杂元数据，确保分布式调度开销相对于模型计算几乎可以忽略。

### 3.5 OSDI '22 实证评测结果与三大历史遗留边界

在 USENIX OSDI 2022 的系统评测中，Yu 等人在单卡至多机 16 卡（NVIDIA A100）环境下，覆盖 **GPT-3 345M、13B、101B 与 175B** 模型以及基于真实追踪构造的变长请求到达流，将 **Orca** 与业界 SOTA 请求级批处理基线 **FasterTransformer** 进行了全面对比：

1. **吞吐–延迟帕累托前沿数量级突破**：在 GPT-3 175B（多机 TP + PP 分布式部署）负载下，在保持**同等端到端延迟约束**时，Orca 实现了高达 **$36.9\times$ 的有效吞吐量提升**；在同等请求到达率下，Orca 将端到端平均延迟与 P99 尾延迟同时压低了一个数量级以上。
2. **双机制协同的消融验证**：论文消融实验证实，“迭代级调度”与“选择性批处理”缺一不可：
   - 仅启用迭代级调度而缺乏选择性批处理（强行 Padding 合并 Prefill 与 Decode），庞大的零填充计算会吞噬绝大部分吞吐收益；
   - 仅启用选择性批处理而停留在请求级静态批，长尾早结束空洞与晚到达队头阻塞依然会摧毁有效利用率。

#### Orca 遗留的三大系统边界（直接驱动 CS349D 后续课程演进）

作为开启现代 LLM 推理系统时代的先驱，原版 Orca 仍有三处尚未解决的结构性瓶颈，而它们恰好勾勒出了 2023–2026 年整个 AI 推理基础设施演进的主轴：

1. **连续 KV Cache 预分配导致的严重显存碎片**：
   - **症结**：原版 Orca 按请求最大可能长度 `max_seq_len` 预分配物理连续 KV 缓冲区，导致超过 $60\%$ 的显存被保留槽位与内/外部碎片白白锁死，严重压低了最大并发批大小 $B$。
   - **演进方向**：**vLLM / PagedAttention**（SOSP 2023，[Lecture 03](../lec03-serving-engines/) 与 [Milestone 2](../milestone2-paged-kv/)）通过操作系统虚拟分页思想彻底根除碎片，将 KV 显存浪费压缩至 $4\%$ 以下。
2. **长 Prefill 混入引发的“生成停顿”**（Generation Stalls / Prefill-Decode Interference）：
   - **症结**：Orca 的选择性批处理把一整条长达数千 Token 的新 Prompt（Prefill）与几十条正在流式输出的 Decode 请求打包在同一迭代内。虽然这极大提升了线性层吞吐，但该轮迭代耗时可能从纯 Decode 的 $\sim 20\text{ ms}$ 瞬间暴涨至数百毫秒甚至秒级，导致同批**全部正在生成的 Decode 请求在同一轮被迫卡顿**，造成极其严重的 TPOT / ITL 尾延迟尖峰。
   - **演进方向**：[Lecture 06：Prefill-Decode 分离](../lec06-disaggregation/) 给出两条主流解法——单池内通过 **Sarathi-Serve 的 Chunked Prefills**（分块预填充，亦是 [Milestone 3](../milestone3-chunked-radix/) 的核心任务）将长 Prompt 切分为受 Token 预算约束的小块逐步混批；或集群级通过 **DistServe / Splitwise / NVIDIA Dynamo** 将 Prefill 与 Decode 物理分离至独立 GPU 池，彻底解耦 TTFT 与 TPOT 的 SLA 干扰。
3. **显式 `Split / Merge` 内存重组与碎裂内核发射开销**：
   - **症结**：原版 Orca 在每层 Attention 前后显式执行张量 `Split` 与 `Merge`，并对批内 $B$ 条请求逐一发射 Attention 内核。当并发度升至 $B = 128\text{–}256$ 且大量请求较短时，CPU 侧内核发射延迟（Kernel Launch Overhead）与碎片化显存拷贝开销迅速成为新瓶颈。
   - **演进方向**：现代推理引擎借助 **FlashAttention `varlen` 接口**（`flash_attn_varlen_func` 配合前缀和偏移 `cu_seqlens_q` / `cu_seqlens_k`）与 **FlashInfer**（[Lecture 10：高效注意力内核](../lec10-efficient-attention/)）的 Ragged/Paged 融合内核，将全批所有异构请求的变长注意力融合成**单次 GPU Kernel Launch**，彻底消灭了显式 `Split / Merge`。

---

## 4. CS349D-MiniEngine 官方源码级工程映射（Milestone 1）

Stanford CS349D 课程实战仓库（[`CS349D-miniengine`](https://github.com/stanford-mast/CS349D-miniengine)）的 **Milestone 1: Batching & Continuous Batching**（完整实战指南见 [Milestone 1 源码剖析](../milestone1-batching/)）正是对 Lecture 05 批处理理论的端到端工程复现。官方里程碑刻意保持显存管理简单（沿用 PyTorch 默认 CUDA 分配器的逐请求连续 KV 张量，不做内存池与分页），让开发者将注意力纯粹集中在“**从 $B=1$ 串行基线 $\to$ 批量解码前向通道 $\to$ 迭代级连续批处理调度**”的演进机理上。

### 4.1 基线剖析：为什么 `_step_baseline()` 导致 GPU 严重空转？

在 `miniengine/scheduler.py` 中，朴素基线模式 `_step_baseline()` 每次仅从 `waiting` 队列弹出 $1$ 条请求，串行执行完 `prefill` 后陷入封闭的 `while` 循环逐 Token 调用 `decode_step` 直到请求彻底结束：

```python
# miniengine/scheduler.py — Baseline 串行调度（每次仅 1 条请求跑到底）
def _step_baseline(self) -> list[Request]:
    """One request to completion per step. Maximally naive."""
    finished: list[Request] = []

    with self._lock:
        if not self.waiting:
            return finished
        req = self.waiting.popleft()

    req.status = RequestStatus.RUNNING
    token_id = self.engine.prefill(req)
    req.output_ids.append(token_id)
    self._stream_token(req, token_id)

    while not self._check_finished(req, token_id):
        token_id = self.engine.decode_step(req)
        req.output_ids.append(token_id)
        self._stream_token(req, token_id)

    self._finish_request(req, finished)
    return finished
```

在并发度 `concurrency = 16` 的线上负载下，该基线同时叠加了两重灾难：
1. **单请求 GEMV 带宽饥饿**：每个 `decode_step` 输入形状为 `(1, 1)`，NVIDIA L4 上算术强度仅 $\approx 1\text{ FLOP/Byte}$，GPU 算力利用率不足 $0.3\%$；
2. **极端队头阻塞**：第 2 至第 16 条请求被迫在 `self.waiting` 中干等前一条请求跑完整个 256 步生成循环，端到端完成延迟随并发度呈灾难性线性放大。

### 4.2 Part A：批量解码前向通道（`Engine.batched_decode` 与 `Attention` 掩码贯通）

为了在不修改底层注意力内核（先沿用 PyTorch 原生 `F.scaled_dot_product_attention`）的前提下把多条长度各异的 Decode 请求合批执行，Milestone 1 Part A 设计了清晰的**右填充 + 浮点掩码 + 独立 RoPE 位置 + 事后切片剔除**通道。

#### 1. `miniengine/engine.py` 中的 `batched_decode(requests)` 源码拆解

```python
# miniengine/engine.py — Milestone 1 Part A 批量解码核心实现
@torch.inference_mode()
def batched_decode(self, requests: list[Request]) -> list[int]:
    if not requests:
        return []

    batch_size = len(requests)
    num_layers = len(requests[0].kv_cache)

    # 1. 堆叠每条请求上一步刚生成的最新 Token → (batch, 1)
    input_ids = torch.tensor(
        [[req.output_ids[-1]] for req in requests],
        dtype=torch.long,
        device=self.device,
    )

    # 2. 提取每条请求的真实历史 KV 长度，作为各自的 RoPE 位置索引（绝不可用填充后的长度！）
    cache_lens = [req.kv_cache[0][0].shape[2] for req in requests]
    max_cache_len = max(cache_lens)
    position_ids = torch.tensor(
        [[cl] for cl in cache_lens],
        dtype=torch.long,
        device=self.device,
    )

    # 3. 逐层将异构长度 KV Cache 在序列维右侧零填充至 max_cache_len 并拼接为批张量
    #    形状: (batch, num_kv_heads, max_cache_len, head_dim)
    padded_kv_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer_idx in range(num_layers):
        k_list, v_list = [], []
        for req in requests:
            k, v = req.kv_cache[layer_idx]
            pad_len = max_cache_len - k.shape[2]
            if pad_len > 0:
                k = F.pad(k, (0, 0, 0, pad_len))
                v = F.pad(v, (0, 0, 0, pad_len))
            k_list.append(k)
            v_list.append(v)
        padded_kv_caches.append(
            (torch.cat(k_list, dim=0), torch.cat(v_list, dim=0))
        )

    # 4. 构造浮点注意力掩码 (batch, 1, 1, max_cache_len + 1)：
    #    前向时新 Token 的 K/V 会拼接在末尾索引 max_cache_len 处，
    #    故仅需屏蔽中间无效填充区间 [cl, max_cache_len) 为 -inf（0 表示允许关注）
    attention_mask = torch.zeros(
        batch_size, 1, 1, max_cache_len + 1,
        device=self.device, dtype=self.dtype,
    )
    for i, cl in enumerate(cache_lens):
        attention_mask[i, 0, 0, cl:max_cache_len] = float("-inf")

    # 5. 执行单次全层批量前向传播（QKV / O_proj / MLP 全部由 GEMV 跃升为 GEMM）
    logits, new_kv_caches = self.model(
        input_ids,
        position_ids,
        kv_caches=padded_kv_caches,
        attention_mask=attention_mask,
    )

    # 6. 事后切片剔除中间填充空洞，保留真实历史 [:cl] + 最新位置 [-1:]，并逐条采样
    token_ids: list[int] = []
    for i, req in enumerate(requests):
        cl = cache_lens[i]
        per_req_kv = []
        for layer_idx in range(num_layers):
            k_full = new_kv_caches[layer_idx][0][i : i + 1]
            v_full = new_kv_caches[layer_idx][1][i : i + 1]
            k_new = torch.cat([k_full[:, :, :cl, :], k_full[:, :, -1:, :]], dim=2)
            v_new = torch.cat([v_full[:, :, :cl, :], v_full[:, :, -1:, :]], dim=2)
            per_req_kv.append((k_new, v_new))
        req.kv_cache = per_req_kv
        token_ids.append(
            sample_token(
                logits[i : i + 1, -1, :], req.sampling_params, req.output_ids
            )
        )
    return token_ids
```

#### 2. `miniengine/model.py` 中的关键数值不变量

在 `miniengine/model.py` 中，需要将可选参数 `attention_mask` 沿 `CausalLM → TransformerModel → TransformerBlock → Attention` 逐层贯通至注意力计算出口：

```python
# miniengine/model.py — Attention.forward 中的 KV 追加与掩码分支
# Append to KV cache: 历史 padded KV (len = max_cache_len) + 当前新 Token (len = 1)
if kv_cache is not None:
    k = torch.cat([kv_cache[0], k], dim=2)
    v = torch.cat([kv_cache[1], v], dim=2)
new_kv = (k, v)

# GQA: 扩展 KV 头至与 Q 头对齐
if self.num_kv_groups > 1:
    k = k[:, :, None, :, :].expand(-1, -1, self.num_kv_groups, -1, -1)
    k = k.reshape(bsz, self.num_heads, -1, self.head_dim)
    v = v[:, :, None, :, :].expand(-1, -1, self.num_kv_groups, -1, -1)
    v = v.reshape(bsz, self.num_heads, -1, self.head_dim)

# Batched decode 传入显式浮点掩码；单请求 prefill/decode 回退至原生 is_causal 路径
if attention_mask is not None:
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
else:
    is_causal = kv_cache is None and seq_len > 1
    out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
```

该实现包含四项绝不可出错的**工程不变量**（以批次历史长度 `[100, 200, 150]` 为例）：

1. **中间空洞屏蔽窗口**：右填充至 `max_cache_len = 200` 后，模型在序列维拼接新 Token，总 KV 长度变为 `201`。此时请求 0（真实长度 `100`）的有效位置是 `[0, 100)` 与 `[200]`，无效填充夹在中间区间 **`[100, 200)`**！因此 `attention_mask` 必须精准置 `[cl : max_cache_len]` 为 `-inf`，绝不可错掩末尾新 Token 位置 `200`。
2. **RoPE 旋转位置编码严格对齐真实长度**：旧缓存中的 K/V 在当初计算时已经携带了正确的 RoPE 相位，中间填充槽位已被 `-inf` 掩盖不影响 Softmax 权重；而当前新 Token 必须严格传入每条请求**各自的真实缓存长度 `position_ids = [[100], [200], [150]]`**，若误传 `max_cache_len = 200`，短序列的旋转位置相位将发生灾难性跳变导致输出乱码。
3. **事后紧缩防空洞累积**：如果不把 `k_full[:, :, :cl, :]` 与 `k_full[:, :, -1:, :]` 拼回紧凑长度 `cl + 1`，那么每次 Decode 后各请求 KV 缓存里都会残留上一步的零填充空洞，不仅显存爆炸，而且会破坏后续步的 `cache_len` 计算。
4. **Prefill 保持暂不合批的务实权衡**：因为不同 Prompt 长度差异大且需要二维变长因果掩码，Part A 刻意保留逐条 `prefill`，优先收割占比最大的 Decode 阶段吞吐红利（真正无 Padding 的打包变长 Prefill 由 Milestone 2 借助 `flash_attn_varlen_func` 实现）。

### 4.3 Part B：迭代级连续批处理调度（`Scheduler._step_batched`）

在具备 `batched_decode` 能力后，Milestone 1 Part B 重写 `miniengine/scheduler.py` 的 `_step_batched()`，把控制流彻底改造为 Orca 风格的**两阶段单步迭代契约**：

```python
# miniengine/scheduler.py — Milestone 1 Part B 迭代级连续批处理调度
def _step_batched(self) -> list[Request]:
    """
    Iteration-level batched step:
      Phase 1 — admit waiting requests and prefill them (per-request).
      Phase 2 — batched decode: one token for every running request.
    Newly prefilled requests join the decode batch in the same step.
    """
    finished: list[Request] = []

    # ── Phase 1: 准入空位 + 逐条 Prefill ────────────────────────────────
    with self._lock:
        to_prefill: list[Request] = []
        while (
            self.waiting and len(self.running) + len(to_prefill) < self.max_running
        ):
            to_prefill.append(self.waiting.popleft())

    for req in to_prefill:
        req.status = RequestStatus.RUNNING
        token_id = self.engine.prefill(req)
        req.output_ids.append(token_id)
        self._stream_token(req, token_id)
        if self._check_finished(req, token_id):
            self._finish_request(req, finished)
        else:
            self.running.append(req)

    # ── Phase 2: 全量在途请求联合 Batched Decode + 即时退休 ─────────────
    if self.running:
        token_ids = self.engine.batched_decode(self.running)
        still_running: list[Request] = []
        for req, token_id in zip(self.running, token_ids):
            req.output_ids.append(token_id)
            self._stream_token(req, token_id)
            if self._check_finished(req, token_id):
                self._finish_request(req, finished)
            else:
                still_running.append(req)
        self.running = still_running

    return finished
```

对照 Orca 论文机制，观察 `_step_batched()` 的运行细节：
- **同一步即刻合流**：Phase 1 中刚完成 Prefill 并吐出第 1 个 Token 的新请求（只要未单步结束），**在同一个 `step()` 内**立刻进入 `self.running`，并在紧随其后的 Phase 2 与所有老请求共同执行一次 `batched_decode` 产出第 2 个 Token；
- **即时释放与下步补位**：Phase 2 末尾一旦检测到某条请求生成停止符或达到 `max_new_tokens`，立即调用 `_finish_request()` 将其 `req.kv_cache = None` 释放 GPU 显存并移出 `self.running`。在下一次 `step()` 的 Phase 1 中，`len(self.running) < self.max_running` 立即成立，等待队列中的新请求无缝接管空位；
- **官方基准验证与性能预期**：按照 `milestones/milestone1.md` 规范，在 `Qwen/Qwen3-4B-Instruct-2507`（BF16）上启动服务并运行压测：

```bash
# 启动 MiniEngine 服务
python -m miniengine --model Qwen/Qwen3-4B-Instruct-2507 --dtype bfloat16

# 运行多并发基准压测
python -m benchmark.bench_serving --input-len 512 --output-len 256 --concurrencies 1,4,8,16
```

  在 `concurrency = 16` 下，仅将线性层（`q_proj / k_proj / v_proj / o_proj / gate_proj / up_proj / down_proj`）从 16 次独立的 `(1, ...)` GEMV 合并为 1 次 `(16, ...)` GEMM，生成吞吐量即可较 Baseline 取得 **$5\times$ 至 $7\times$ 的实测提升**，同时显著压低高并发下的完成延迟 P50 与队列排队 TTFT。

### 4.4 从 Milestone 1 走向 Milestone 2 & 3 的精准痛点暴露

运行完 Milestone 1 的 `bench_serving.py` 后，开发者会直接观测到两个与原版 Orca 完全一致的真实工程痛点，自然引出后续里程碑：

1. **每步 `F.pad` + `torch.cat` 拷贝开销与显存无上限风险**（$\to$ [Milestone 2：Paged KV 与编译加速](../milestone2-paged-kv/)）：
   - `batched_decode` 每一步都要在全部 $N_{\text{layers}}$ 层上把所有请求的 KV Cache 拷贝拼接为大临时张量，前向结束后再逐请求重新 `torch.cat` 拷贝切片。不仅引入巨额显存带宽浪费与 PyTorch CUDA 分配器碎片，而且 `_step_batched()` 仅以 `max_running` 限制并发数而未核算真实显存占用，长序列高并发下极易直接 OOM；
   - 对比 `scheduler.py` 中的 `_step_paged()` 可以看到，Milestone 2 引入预分配静态 `KVMemoryPool`（按 `pool.num_free >= pool.pages_needed(...)` 准入控制）、无 Padding 的 `paged_batched_prefill` 与支持 CUDA Graph 的 `paged_batched_decode`，彻底消除了上述拷贝与碎片。
2. **Phase 1 同步逐条 Prefill 引发 Phase 2 Decode 停顿**（$\to$ [Milestone 3：分块预填充与 Radix 缓存](../milestone3-chunked-radix/)）：
   - 当突发到达 4 条长 Prompt（如每条 $4096$ Token）且恰好有 4 个空槽位时，Phase 1 会连续同步执行 4 次长 Prefill，期间已经在 `self.running` 中等待生成下一个 Token 的老请求被整体冻结数百毫秒——这就是标准的 **Generation Stall**。Milestone 3 通过 `--prefill-chunk-size` 分块预填充将长 Prompt 拆散到多个迭代中，同时配合 `RadixCache` 复用共享前缀，彻底驯服尾延迟尖峰。

---

## 5. 四代批处理范式全景对照与课程脉络

将 Clipper、静态批处理、原版 Orca、MiniEngine Milestone 1 与现代生产级批处理（Chunked Prefill / PD 分离）置于同一坐标系下横向对照，可以清晰看清十年来推理调度范式的演进逻辑：

| 对比维度 | 传统静态批处理（Triton / FT） | Clipper（NSDI 2017） | Orca（OSDI 2022） | MiniEngine M1（`_step_batched`） | 现代引擎（vLLM / SGLang / Dynamo） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **目标工作负载** | 通用 DNN / 早期静态生成 | 通用无状态 ML 预测（视觉、推荐、树模型） | 自回归生成式 Transformer（GPT-3 等） | 教学级单卡 LLM 推理（Qwen3-4B） | 生产级长上下文 / MoE / Agentic LLM |
| **调度粒度** | **请求级**：整批凑齐、整批跑完 | **请求级**：按 SLO 凑批单次前向返回 | **迭代级**：单步前向后立即回收与补位 | **迭代级**：Phase 1 Prefill + Phase 2 Decode | **Token 预算级**（Chunked Prefill）或 **PD 物理分离** |
| **核心批处理算法** | 固定静态批 + 尾部长等 Padding | **AIMD 自适应批上限** + **Delayed Batching** | **Continuous Batching** + **Selective Batching** | 右填充 + 浮点掩码 `batched_decode` + 连续补位 | **Stall-Free 混合批**（Sarathi）+ Paged Varlen 内核 |
| **异构序列处理** | 强行零填充至批内最长，严重空转 | 假定同模型固定输入维度或独立单步 | 非 Attention 展平 $[\sum n_i, d]$，Attention `Split/Merge` | Prefill 逐条执行；Decode 右填充后事后切片 | FlashAttention `varlen` / FlashInfer 单次融合内核，零拷贝 |
| **KV 显存管理** | 静态连续预留 | 无状态（无跨步 KV Cache） | 按 `max_seq_len` 静态连续预留（高碎片） | 按请求 `torch.cat` 动态连续张量（高拷贝） | 虚拟分页 `KVMemoryPool` + `RadixCache` 前缀复用 |
| **尾延迟与容错手段** | 无（严重受长尾请求绑架） | LRU 预测缓存 + **Anytime Prediction** + Bandit | 消除早结束空洞与队头阻塞 + 2D TP/PP 微批流水 | 消除串行队头阻塞，降低高并发完成延迟 | 零开销 CPU 重叠调度 + Retraction 抢占 + PD 解耦 SLA |
| **核心遗留瓶颈** | 50%–85% 槽位空洞 + 极高排队延迟 | 无法处理多步自回归状态与非平稳变长延迟 | 连续 KV 碎片；长 Prefill 混批导致 Decode 卡顿 | `F.pad`/`cat` 碎片拷贝；Phase 1 长 Prefill 阻塞 | 跨节点 KV 传输带宽与多租户 Agent 工作流调度 |

### 在 CS349D 课程中的承前启后

- **承前**：[Lecture 01：推理导论](../lec01-introduction/) 的 Roofline 物理建模解释了“为何必须批处理”；[Lecture 02：分布式推理并行](../lec02-parallelism/) 的 TP/PP 切分为 Orca 的二维并行微批流水提供了通信模型；[Lecture 03：现代推理引擎](../lec03-serving-engines/) 的 PagedAttention 直接修补了原版 Orca 连续预留 KV Cache 的显存碎片短板。
- **启后**：[Lecture 06：Prefill-Decode 分离](../lec06-disaggregation/)（DistServe、Splitwise、Sarathi-Serve、NVIDIA Dynamo）直接攻克 Orca 混合批带来的 Generation Stalls；[Lecture 10：高效注意力内核](../lec10-efficient-attention/)（FlashAttention / FlashInfer）彻底消除了 Orca 的 `Split/Merge` 与 MiniEngine M1 的右填充开销；[Lecture 15：Agentic 工作流调度](../lec15-agentic-workflows/)（Autellix、Parrot）则进一步把调度粒度从“单条 LLM 请求的迭代”提升至“整个多步 Agent 程序”。

---

## 6. CS349D 研讨班定量分析与批判性思考

### 思考题 1：NVIDIA L4（MiniEngine 平台）与 H100 SXM 上 Decode 临界批大小与 KV 带宽瓶颈定量推导

考虑部署 BF16 精度（$b_w = b_{\text{kv}} = 2\text{ B}$）的 **Qwen3-4B** 模型（参数量 $P \approx 4 \times 10^9$，$N_{\text{layers}} = 36$，$H_q = 32$，$H_{\text{kv}} = 8$，$d_h = 128$），平均上下文长度 $\bar{L} = 1024$ Token。试分别计算在 **NVIDIA L4**（$F_{\text{peak}} = 121\text{ TFLOPS}$，$B_{\text{mem}} = 300\text{ GB/s}$，$24\text{ GB}$ VRAM）与 **NVIDIA H100 SXM**（$F_{\text{peak}} = 989\text{ TFLOPS}$，$B_{\text{mem}} = 3.35\text{ TB/s}$，$80\text{ GB}$ VRAM）上：
1. 单条请求的 KV Cache 体积，以及当批大小从 $B = 1$ 增至 $B = 16$ 时的理论解码步延迟与吞吐提升倍数；
2. 计入 KV Cache 显存读取后，系统能否通过增大 $B$ 真正达到计算受限区（Compute-Bound）？

**定量解答**：

1. **单步访存与计算账本**：
   - 模型权重体积：$M_w = 2P = 8.0\text{ GB}$；
   - 单 Token 全层 KV Cache 体积：
     $$c_{\text{kv}} = 2 \times 36 \times 8 \times 128 \times 2\text{ B} = 147{,}456\text{ B} = 144\text{ KB}$$
   - 单条 $\bar{L} = 1024$ 请求的 KV Cache 体积：$M_{\text{kv}}(1024) = 1024 \times 144\text{ KB} \approx 147.5\text{ MB}$；
   - 在 **NVIDIA L4** 上：
     - $B = 1$ 时：总访存量 $8.0 + 0.1475 = 8.15\text{ GB}$，访存受限步延迟 $T_{\text{step}}(1) \approx \frac{8.15\text{ GB}}{300\text{ GB/s}} \approx 27.2\text{ ms}$，吞吐约 **$36.8\text{ tok/s}$**；
     - $B = 16$ 时：总访存量 $8.0 + 16 \times 0.1475 = 10.36\text{ GB}$，计算量 $\approx 2PB + 4 B \bar{L} N_{\text{layers}} H_q d_h \approx 128\text{ GFLOPs} + 9.66\text{ GFLOPs} \approx 137.7\text{ GFLOPs}$（计算耗时仅 $1.14\text{ ms}$，仍深度处于访存受限区）。此时访存受限步延迟 $T_{\text{step}}(16) \approx \frac{10.36\text{ GB}}{300\text{ GB/s}} \approx 34.5\text{ ms}$，总吞吐达 $16 / 0.0345 \approx$ **$463.3\text{ tok/s}$**，理论加速比为 **$12.6\times$**（在 Milestone 1 实测中，由于 `F.pad` + `torch.cat` 拷贝开销及 Python 调度损耗，实测加速比通常落在官方预期的 **$5\times$–$7\times$** 区间）。
   - 在 **NVIDIA H100 SXM** 上：
     - $B = 1$ 时：$T_{\text{step}}(1) \approx 8.15 / 3350 \approx 2.43\text{ ms}$，吞吐约 $411\text{ tok/s}$；
     - $B = 16$ 时：$T_{\text{step}}(16) \approx 10.36 / 3350 \approx 3.09\text{ ms}$，总吞吐约 $5{,}178\text{ tok/s}$。

2. **KV Cache 带宽天花板与临界批大小分析**：
   令整步总算术强度等于硬件拐点 $I_{\text{ridge}}$：

   $$\frac{2PB + 4 B \bar{L} N_{\text{layers}} H_q d_h}{2P + B \cdot M_{\text{kv}}(\bar{L})} = I_{\text{ridge}}$$

   解出临界批大小 $B^*$：

   $$B^* = \frac{2P \cdot I_{\text{ridge}}}{2P + 4 \bar{L} N_{\text{layers}} H_q d_h - I_{\text{ridge}} \cdot M_{\text{kv}}(\bar{L})}$$

   代入数值检验分母项：
   - 分子所需算力贡献每请求仅 $2P + 4 \bar{L} N_{\text{layers}} H_q d_h \approx 8.0 + 0.604 = 8.604\text{ GFLOPs}$；
   - 而在 **NVIDIA L4** 上（$I_{\text{ridge}} \approx 403$），单请求 KV 带宽要求对应的算力需求高达 $403 \times 0.1475\text{ GB} \approx 59.4\text{ GFLOPs} \gg 8.604\text{ GFLOPs}$！
   - 在 **H100 SXM** 上（$I_{\text{ridge}} \approx 295$），该项亦达 $295 \times 0.1475 \approx 43.5\text{ GFLOPs} \gg 8.604\text{ GFLOPs}$！

   **深刻系统推论**：分母为负意味着**在 $\bar{L} = 1024$ 下，无论把批大小 $B$ 扩大到多大（即便显存无限大），Decode 阶段全模型总算术强度都永远无法触及硬件屋顶线拐点 $I_{\text{ridge}}$！** 当 $B$ 足够大时，KV Cache 读取带宽会取代模型权重读取成为绝对主导瓶颈，系统吞吐渐近上限完全由 $B_{\text{mem}} / M_{\text{kv}}(\bar{L})$ 锁死。这从第一性原理上解释了为何大模型演进出 **GQA / MQA**、**DeepSeek MLA**（压缩 $c_{\text{kv}}$，[Lecture 11](../lec11-hybrid-llms/)）、**FP8/INT4 KV 量化** 以及 **PagedAttention 释放更多显存容纳大 $B$** 等核心技术。

### 思考题 2：重尾分布下的静态批空洞浪费与迭代级调度收益定量对比

某在线代码助手服务收到一批并发度 $B = 8$ 的请求，其中 $7$ 条为简短行内补全请求（每条生成 $L_{\text{short}} = 16$ Token），$1$ 条为完整模块生成请求（生成 $L_{\text{long}} = 512$ Token）。假设输入提示词耗时忽略不计、单步前向在 $B \le 8$ 时受权重带宽主导恒为 $t_0 = 25\text{ ms}$，且等待队列中有源源不断的同分布后续短请求随时待命。试对比**请求级静态批处理**与 **Orca 迭代级连续批处理**在该 $512$ 步时间窗口内的：
1. 有效产出 Token 总数与槽位浪费率；
2. 吞吐量比值与后续到达短请求的平均首字等待延迟。

**定量解答**：

1. **静态批处理（Request-Level Static Batching）**：
   - 整批必须运行 $\max L_i = 512$ 步，总耗时 $T_{\text{win}} = 512 \times 25\text{ ms} = 12.8\text{ s}$；
   - 总消耗槽位–迭代数：$8 \times 512 = 4{,}096$；
   - 有效产出 Token 数：$7 \times 16 + 1 \times 512 = 624\text{ tokens}$；
   - 槽位浪费率：
     $$\text{Waste}_{\text{static}} = 1 - \frac{624}{4{,}096} = 84.77\%$$
   - 有效吞吐量：$624 / 12.8\text{ s} = 48.75\text{ tok/s}$；
   - 在 $t \in [0, 12.8\text{ s})$ 期间新到达的短请求必须全部在队列外干等至整批结束，平均排队等待延迟高达 $12.8 / 2 = \mathbf{6.4\text{ s}}$（远超其自身仅 $16 \times 25\text{ ms} = 0.4\text{ s}$ 的实际执行时间）。

2. **Orca 迭代级连续批处理（Iteration-Level Continuous Batching）**：
   - 在同样的 $512$ 步（$12.8\text{ s}$）窗口内：槽位 $0$ 持续执行该长请求（产出 $512$ Token）；其余 $7$ 个槽位每运行 $16$ 步完成一条短请求后，在下一步立刻无缝接纳新的短请求，每个槽位在 $512$ 步内连续完成 $512 / 16 = 32$ 条短请求；
   - 有效产出 Token 数：$512 + 7 \times 32 \times 16 = 4{,}096\text{ tokens}$，槽位浪费率为 **$0\%$**；
   - 有效吞吐量：$4{,}096 / 12.8\text{ s} = \mathbf{320\text{ tok/s}}$，为静态批处理的 **$6.56\times$**；
   - 只要队列深度不超过槽位周转速度，新到达的短请求平均仅需等待不到 $1$ 步（$\approx 12.5\text{ ms}$）至下一次迭代槽位释放即可立即准入，排队延迟降低超过 **$500\times$**。

### 思考题 3：为什么 Clipper 的 AIMD 控制器在 LLM 混合批中会失效？Orca 混合批的“免费搭便车”与“生成停顿”定量权衡

假设某推理节点采用 Orca 风格的选择性批处理服务 Llama-3-8B（H100 SXM，BF16 权重 $16\text{ GB}$，$F_{\text{peak}} = 989\text{ TFLOPS}$，$B_{\text{mem}} = 3.35\text{ TB/s}$），线上 TPOT SLO 要求单步延迟 $\le 25\text{ ms}$。
1. 当当前在途有 $B_{\text{dec}} = 32$ 条 Decode 请求（平均上下文 $\bar{L} = 1024$，单 Token KV 为 $128\text{ KB}$）时，计算纯 Decode 步延迟；
2. 若此时新到达 $1$ 条长度为 $L_{\text{in}} = 4096$ Token 的长 Prompt，并由原版 Orca 一次性混入同一迭代执行（不分块），估算该混合迭代的总延迟，并解释为何既提升了系统总吞吐又击穿了 TPOT SLO；
3. 若在此系统之上强行套用 Clipper 的 AIMD 批大小控制器（观测到步延迟 $> 25\text{ ms}$ 就乘性减半 `max_batch_size`），系统会发生什么退化行为？

**定量解答**：

1. **纯 Decode 步延迟**：
   - 权重读取 $16\text{ GB}$ + KV 读取 $32 \times 1024 \times 128\text{ KB} = 4.19\text{ GB}$，总访存 $20.19\text{ GB}$；
   - 访存受限耗时 $\approx \frac{20.19\text{ GB}}{3.35\text{ TB/s}} \approx \mathbf{6.0\text{ ms}}$（远低于 $25\text{ ms}$ SLO，线性层算术强度仅 $\sim 32 \ll 295$，Tensor Core 利用率仅 $\sim 11\%$）。

2. **Orca 不分块混合批的“搭便车”与“生成停顿”**：
   - 新混入 $L_{\text{in}} = 4096$ 的 Prefill 后，总打包 Token 数 $N_{\text{tok}} = 4096 + 32 = 4128$；
   - 线性层计算量骤增至 $2P \cdot N_{\text{tok}} = 2 \times 8 \times 10^9 \times 4128 \approx 66.05\text{ TFLOPs}$，加上长 Prefill 自身的因果注意力计算 $2 N_{\text{layers}} H_q d_h L_{\text{in}}^2 \approx 2 \times 32 \times 32 \times 128 \times 4096^2 \approx 4.40\text{ TFLOPs}$，总计算量约 $70.45\text{ TFLOPs}$；
   - 在 H100 实际有效算力（按峰值 $65\%$ 计约 $643\text{ TFLOPS}$）下，本轮计算受限延迟飙升至 $\frac{70.45}{643} \approx \mathbf{109.6\text{ ms}}$（较纯 Decode 暴涨 **$18\times$**）；
   - **正反双面效应**：
     - **吞吐收益**：那 $32$ 条 Decode Token 仅额外贡献了 $32 / 4128 \approx 0.77\%$ 的计算量，却借着 Prefill 的权重读取免费完成了自身这一步解码，省去了单独跑一次 $6\text{ ms}$ 纯 Decode 迭代的权重访存；
     - **延迟代价**：全部 $32$ 条在途 Decode 请求在同一轮被迫卡顿 **$109.6\text{ ms}$**，直接击穿 $25\text{ ms}$ 的 TPOT SLO（4.4 倍违约），产生剧烈 Generation Stall。

3. **Clipper AIMD 控制器误判与容量崩溃**：
   - AIMD 假设延迟违约是由“并发批大小 $b$ 过大”引起的。当这条 $4096$-Token 的 Prefill 触发 $109.6\text{ ms} > 25\text{ ms}$ 延迟违约时，AIMD 会盲目地将最大并发批大小 `max_batch_size` 从 $32$ 乘性削减为 $16$（若连续到来两条长 Prompt 则直接跌至 $8 \to 4 \to 2$）；
   - 然而，哪怕把并发数压到 $B = 1$，单条 $4096$-Token 的 Prefill 自身依然耗时 $> 100\text{ ms}$！AIMD 不仅完全无法消除长 Prefill 违约，反而把后续原本极其健康的纯 Decode 并发度压垮，造成**吞吐崩盘 + 排队雪崩**。
   - **正确解法**（承接 [Lecture 06](../lec06-disaggregation/) 与 [Milestone 3](../milestone3-chunked-radix/)）：控制变量不应是简单的请求数 $B$，而应是**每步最大 Token 预算 $N_{\text{budget}}$**（如设定 $N_{\text{budget}} = 512$，通过 **Chunked Prefill** 将 $4096$-Token Prompt 切分为 $8$ 个 $512$-Token 分块，每轮混合批耗时严格稳定在 $\sim 14\text{ ms} < 25\text{ ms}$），或者通过 **PD 分离**将长 Prefill 隔离至专属 Prefill 节点池，彻底消除对 Decode 节点延迟的干扰。
