在 Stanford CS349D 模块 I（L01–L06）的演进主线中，[Lecture 02](../lec02-parallelism/) 解决了多卡空间切分（TP / PP / SP），[Lecture 03](../lec03-serving-engines/) 解决了变长 KV Cache 的物理显存分页（PagedAttention / RadixAttention），而 **Lecture 05（Batching，Mon Apr 13）** 直面推理引擎最核心的**时间维度调度问题**：在 GPU 算力与 HBM 带宽极度失衡、请求到达与生成长度高度随机的条件下，运行时如何动态组织执行批次，同时最大化硬件吞吐并守住延迟 SLO。本精学指南从 GPU Roofline 与排队论第一性原理出发，系统拆解两篇必读论文 **Clipper**（USENIX NSDI 2017）与 **Orca**（USENIX OSDI 2022），并逐行映射到 `CS349D-MiniEngine` [Milestone 1](../milestone1-batching/) 真实源码。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. Roofline 拐点与气泡推导</div>
    <p>严格推导 H100（$B^* \approx 295$）与 L4（$B^* \approx 403$）的线性层批扩展律、长上下文 Attention KV 访存退化墙，以及静态批处理在均匀与重尾分布下的槽位浪费率。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">2. Clipper 控制论与服务层</div>
    <p>拆解双层解耦架构、LRU 预测缓存、AIMD 锯齿极限环与 Delayed Batching 松弛窗口、Anytime Prediction 慢节点截断、多臂老虎机路由，以及 $M/G/1$ 排队公式揭示的 LLM 失效机理。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">3. Orca 迭代级与选择性批处理</div>
    <p>剖析控制流反转（Continuous Batching）、Token-Wise 与 Sequence-Wise 算子二分法、$[\sum n_i, d]$ 无填充展平张量流、2D 并行微批流水，以及 $36.9\times$ 吞吐跃升与三大演进边界。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. MiniEngine Milestone 1 源码</div>
    <p>精确对应 <code>engine.py</code> 右填充 <code>batched_decode</code> 与缝隙掩码、<code>model.py</code> 掩码透传、<code>scheduler.py</code> <code>_step_batched()</code> 迭代闭环及五大工程排错陷阱。</p>
  </div>
</div>

---

## 一、硬件第一性原理：GPU Roofline 拐点、KV 带宽退化与静态批气泡

### 1.1 算力-带宽剪刀差与线性层批大小扩展律

现代 AI 加速器的峰值算力增速远超片外显存（HBM / GDDR）带宽增速，形成悬殊的**硬件算术强度拐点**（Roofline Ridge Point，$I_{\text{ridge}} = F_{\text{peak}} / B_{\text{HBM}}$）。下表列出 CS349D 论文基准与实验平台涉及的两款代表性 GPU：

| GPU 平台 | 典型定位 | BF16 Tensor Core 峰值算力 $F_{\text{peak}}$ | 显存带宽 $B_{\text{mem}}$ | 硬件算术强度拐点 $I_{\text{ridge}}$ |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA H100 SXM** | 生产集群与论文基准卡 | $989\text{ TFLOPS}$ | $3.35\text{ TB/s}$（HBM3） | $\approx \mathbf{295.2}\text{ FLOPs/Byte}$ |
| **NVIDIA L4** | MiniEngine 官方实验卡 | $121\text{ TFLOPS}$ | $300\text{ GB/s}$（GDDR6） | $\approx \mathbf{403.3}\text{ FLOPs/Byte}$ |

批处理之所以是从**显存带宽受限**（Memory-Bandwidth-Bound）跨入**计算受限**（Compute-Bound）的唯一通用原语，根源在于权重矩阵可在同一批输入间复用而无需重复从 HBM 搬运。

<div class="formula-card">

<div class="box-label">核心推导 1 · Decode 阶段线性层算术强度 $I_{\text{linear}}(B) \approx B$ 与 Roofline 相变</div>

设稠密 Decoder-Only Transformer 总参数量为 $P$（线性层权重参数 $P_{\text{lin}} \approx P$），以 BF16 存储（每参数 $b_w = 2\text{ Bytes}$）。在 **Decode 阶段**，批内 $B$ 条请求每步各输入 $1$ 个最新生成的 Token，送入各线性层（`QKV` 投影、`O` 投影及 `MLP` 的 `gate/up/down` 投影）的激活矩阵形状等效为 $X \in \mathbb{R}^{B \times d_{\text{in}}}$：

1. **单步线性层总浮点计算量**（FLOPs）：
   对单个权重矩阵 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$，矩阵乘法 $X W \in \mathbb{R}^{B \times d_{\text{out}}}$ 需计算 $B \cdot d_{\text{out}}$ 个内积，每个内积含 $d_{\text{in}}$ 次乘加（$2 d_{\text{in}}$ FLOPs），故单矩阵计算量为 $2 B d_{\text{in}} d_{\text{out}}$。对全模型所有线性权重求和（$\sum d_{\text{in}} d_{\text{out}} = P_{\text{lin}} \approx P$）：

   $$\text{FLOPs}_{\text{linear}}(B) = \sum_{\ell} 2 B \cdot d_{\text{in},\ell} d_{\text{out},\ell} \approx 2 P B$$

2. **单步线性层总显存访存量**（Bytes）：
   无论批大小 $B$ 是 $1$ 还是 $256$，每层权重矩阵 $W$ 只需从 HBM **读取一次**，装入片上 SRAM / 寄存器后与全部 $B$ 行输入复用。总访存量包含权重读取与中间激活读写两项：

   $$\text{Bytes}_{\text{linear}}(B) = b_w P + c_{\text{act}} \cdot B \cdot n_{\text{layers}} \cdot d_{\text{model}} \cdot b_{\text{act}} \approx 2 P\text{ Bytes}$$

   由于 $P = \Theta(n_{\text{layers}} d_{\text{model}}^2)$，只要 $B \ll d_{\text{model}}$（例如 $d_{\text{model}} = 4096$–$8192$ 而 $B \le 512$），激活访存量相对权重低 $2$–$3$ 个数量级，可安全忽略。

3. **算术强度、单步耗时与吞吐相变**：
   将 FLOPs 与访存字节数相除，BF16 下线性层算术强度恰好等于批大小 $B$（若权重量化至 FP8 / INT8 使 $b_w = 1\text{ B}$，则 $I_{\text{linear}}(B) \approx 2B$）：

   $$I_{\text{linear}}(B) = \frac{\text{FLOPs}_{\text{linear}}(B)}{\text{Bytes}_{\text{weight}}} \approx \frac{2 P B}{b_w P} = \frac{2 B}{b_w} \xlongequal{b_w = 2} B\text{ FLOPs/Byte}$$

   在 Roofline 模型下，线性层单步执行耗时与系统解码吞吐 $\Theta(B) = B / T_{\text{linear}}(B)$ 满足分段律：

   $$T_{\text{linear}}(B) \approx \max\!\left(\frac{2 P}{B_{\text{mem}}},\; \frac{2 P B}{F_{\text{peak}}}\right), \qquad \Theta(B) \approx \min\!\left(\frac{B \cdot B_{\text{mem}}}{2 P},\; \frac{F_{\text{peak}}}{2 P}\right)$$

   令两项相等即得线性层临界批大小（Ridge Point）：

   $$B^* = \frac{b_w}{2} \cdot \frac{F_{\text{peak}}}{B_{\text{mem}}} \xlongequal{\text{BF16}} I_{\text{ridge}} \approx \begin{cases} \mathbf{295.2}, & \text{NVIDIA H100 SXM} \\ \mathbf{403.3}, & \text{NVIDIA L4} \end{cases}$$

   - **访存带宽受限区**（$1 \le B < B^*$）：当 $B = 1$ 时线性层退化为矩阵-向量乘（GEMV），$I \approx 1\text{ FLOP/Byte} \ll B^*$，GPU 超过 $99\%$ 的时间在等待 HBM 搬运权重；在 $B$ 从 $1$ 攀升至 $B^*$ 的整个区间内，$T_{\text{linear}}(B) \approx 2P / B_{\text{mem}}$ 为**与 $B$ 无关的常数**，系统吞吐 $\Theta(B)$ 随 $B$ **近似线性扩展**。
   - **计算受限区**（$B \ge B^*$）：Tensor Core 彻底饱和，$T_{\text{linear}}(B)$ 转为随 $B$ 线性膨胀，而吞吐 $\Theta(B)$ 封顶于 $F_{\text{peak}} / (2P)$，继续扩大 $B$ 只会劣化单步延迟 TPOT，不再换取额外算力收益。

</div>

#### 高阶硬件修正：长上下文下 Attention KV Cache 如何拉低实际拐点？

上述推导仅统计了线性层权重。在真实 Decode 迭代中，每条请求还必须读取自己长度为 $\bar{L}$ 的历史 KV Cache。设模型共 $n_{\text{layers}}$ 层、查询头数 $H_q$、KV 头数 $H_{\text{kv}}$（GQA 分组比 $g = H_q / H_{\text{kv}}$）、头维度 $d_h$、元素精度 $b_{\text{elem}}$ 字节，则单 Token 全层 KV 体积为：

$$s_{\text{kv}} = 2 \cdot n_{\text{layers}} \cdot H_{\text{kv}} \cdot d_h \cdot b_{\text{elem}}$$

<div class="formula-card">

<div class="box-label">核心推导 2 · Decode Attention 算术强度硬上限与 KV 带宽主导临界点</div>

1. **纯 Decode Attention 的算术强度与 $B, \bar{L}$ 无关**：
   批内每条请求在每层执行 $q K^T$（$2 H_q d_h \bar{L}$ FLOPs）与 $P V$（$2 H_q d_h \bar{L}$ FLOPs），全层总计算量为 $4 n_{\text{layers}} H_q d_h B \bar{L}$；由于不同请求的 KV Cache **物理隔离、不可跨请求共享**，总 KV 读取量随 $B$ 与 $\bar{L}$ 双线性膨胀为 $B \cdot \bar{L} \cdot s_{\text{kv}}$。两者相除，$B$ 与 $\bar{L}$ **完全消去**：

   $$I_{\text{attn}}^{\text{decode}} = \frac{4 n_{\text{layers}} H_q d_h B \bar{L}}{2 n_{\text{layers}} H_{\text{kv}} d_h b_{\text{elem}} B \bar{L}} = \frac{2 g}{b_{\text{elem}}}$$

   在 BF16（$b_{\text{elem}} = 2$）下，$I_{\text{attn}}^{\text{decode}} = g$：传统 MHA（$g = 1$）恒为 $1\text{ FLOP/Byte}$；即便采用 GQA-8（如 Llama-3 70B，$g = 8$），上限也仅 $8\text{ FLOPs/Byte} \ll 295$，无论如何增大 $B$ 都无法使 Decode Attention 脱离访存带宽受限区。

2. **整步联合算术强度与 KV 退化临界条件**：
   将线性层与 Attention 合并，整步 Decode 前向的联合算术强度为：

   $$I_{\text{step}}(B, \bar{L}) \approx \frac{2 P B + 4 n_{\text{layers}} H_q d_h B \bar{L}}{2 P + B \cdot \bar{L} \cdot s_{\text{kv}}}$$

   当并发批大小与上下文乘积越过 **KV 主导临界条件**：

   $$B \cdot \bar{L} \cdot s_{\text{kv}} \ge 2 P \quad \Longleftrightarrow \quad B \cdot \bar{L} \ge \frac{2 P}{s_{\text{kv}}}$$

   此时每步读取 KV Cache 的显存流量反超模型权重本身，且 $I_{\text{step}}(B, \bar{L})$ 在 $B \to \infty$ 时被死死封顶在 $\frac{2 P + 4 n_{\text{layers}} H_q d_h \bar{L}}{\bar{L} s_{\text{kv}}}$ 以下，线性层不再是唯一瓶颈。这从底层硬件上解释了为什么 **Orca 必须将可共享权重的线性层与不可共享 KV 的 Attention 解耦执行**。

</div>

然而，在生产级在线推理服务中，批处理绝非“批越大越好”，而是受制于三重结构性矛盾：

| 系统矛盾 | 物理与调度成因 | 对线上指标的直接冲击 |
| :--- | :--- | :--- |
| **排队凑批延迟**（Queueing / Coalescing Delay） | 低负载时段强行等待凑齐大 Batch，早到达请求在队列中空等 | 直接推高端到端延迟与首字时间 TTFT，击穿 SLO |
| **批执行延迟膨胀**（Execution Latency Inflation） | $B$ 越过 $B^*$ 或 KV 读取量膨胀后，单步前向时间随 $B$ 线性上升 | 单次前向耗时本身突破 TPOT / 端到端延迟上限 |
| **自回归长度异质性**（Length Heterogeneity） | 传统 DNN 单次前向耗时稳定；LLM 包含变长 Prefill 与未知步数 Decode | 静态请求级批处理产生严重槽位空洞与晚到达队头阻塞 |

### 1.2 静态请求级批处理的槽位气泡浪费率严格推导

在传统请求级静态批处理（Request-Level / Static Batching）中，调度器一次接纳 $B$ 条请求并锁死全部槽位，直至**整批全部输出 `<EOS>` 结束**才统一释放。

<div class="formula-card">

<div class="box-label">核心推导 3 · 静态批处理浪费率在均匀、双峰重尾与指数分布下的闭式解</div>

设批内 $B$ 条请求的输出长度分别为 $L_1, L_2, \dots, L_B$，令最长序列为 $M = \max_{1 \le i \le B} L_i$。整批共执行 $M$ 步，消耗总槽位-步数（slot-iterations）为 $B \cdot M$，而有效产出的 Token 总量为 $\sum_{i=1}^{B} L_i$，因此单批气泡浪费率为：

$$\text{Waste}_{\text{static}}(B) = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot \max_{1 \le i \le B} L_i}, \qquad \eta_{\text{static}}(B) \approx \frac{\mathbb{E}[L]}{\mathbb{E}[M]}$$

展开三种典型长度分布的期望最大值 $\mathbb{E}[M]$：

1. **均匀分布**（$L_i \stackrel{\text{i.i.d.}}{\sim} \text{Uniform}(0, L_{\text{cap}})$）：
   最大值 $M$ 的累积分布函数（CDF）与概率密度函数（PDF）分别为：

   $$F_M(x) = \mathbb{P}\!\left(\max_{1 \le i \le B} L_i \le x\right) = \prod_{i=1}^{B} \mathbb{P}(L_i \le x) = \left(\frac{x}{L_{\text{cap}}}\right)^B, \qquad f_M(x) = F'_M(x) = \frac{B}{L_{\text{cap}}^B} x^{B-1}$$

   积分求期望最大值：

   $$\mathbb{E}[M] = \int_{0}^{L_{\text{cap}}} x \cdot \frac{B}{L_{\text{cap}}^B} x^{B-1}\,\mathrm{d}x = \frac{B}{L_{\text{cap}}^B} \left[\frac{x^{B+1}}{B+1}\right]_{0}^{L_{\text{cap}}} = \frac{B}{B+1} L_{\text{cap}}$$

   结合 $\mathbb{E}[L] = \frac{1}{2} L_{\text{cap}}$，代入得有效利用率与浪费率：

   $$\eta_{\text{uniform}}(B) = \frac{\mathbb{E}[L]}{\mathbb{E}[M]} = \frac{B+1}{2B}, \qquad \text{Waste}_{\text{uniform}}(B) = 1 - \frac{B+1}{2B} = \frac{B-1}{2B} \xrightarrow{B \to \infty} \mathbf{50\%}$$

   即便在毫无极端长尾的最温和均匀分布下，大并发静态批处理也必然白白吞噬接近一半的计算与显存带宽槽位。

2. **生产重尾 / 双峰分布**（概率 $1-p$ 为短输出 $L_s$，概率 $p$ 为长输出 $L_l \gg L_s$）：
   整批全为短请求的概率仅为 $(1-p)^B$，至少混入一条长请求的概率高达 $1 - (1-p)^B$：

   $$\mathbb{E}[M] = L_s (1 - p)^B + L_l \big(1 - (1 - p)^B\big), \qquad \mathbb{E}[L] = (1 - p) L_s + p L_l$$

   代入典型对话与代码混合负载（$p = 0.1, L_s = 50, L_l = 1000, B = 32$）：$(1-p)^{32} = 0.9^{32} \approx 3.43\%$，$\mathbb{E}[M] \approx 967.4$ 而 $\mathbb{E}[L] = 145$，槽位浪费率瞬间飙升至 **$85.0\%$**。

3. **指数分布**（$L_i \stackrel{\text{i.i.d.}}{\sim} \text{Exp}(\mu_L)$，均值 $1/\mu_L$）：
   由无记忆性，前 $B$ 条并行序列中首次结束的等待时间为 $\text{Exp}(B \mu_L)$，剩余 $B-1$ 条的次短等待时间为 $\text{Exp}((B-1)\mu_L)$，依此类推得：

   $$\mathbb{E}[M] = \sum_{k=1}^{B} \frac{1}{k \mu_L} = \frac{H_B}{\mu_L} \approx \frac{\ln B + \gamma_{\text{EM}}}{\mu_L} \quad \Longrightarrow \quad \eta_{\text{exp}}(B) \approx \frac{1}{H_B} \xrightarrow{B \to \infty} 0$$

   无界长尾分布下，随 $B$ 增大静态批有效利用率按调和级数倒数持续衰减，浪费率趋近 **$100\%$**。

</div>

---

## 二、必读论文 I：Clipper（NSDI 2017）——SLO 约束下的自适应预测服务层

**文献出处**：Daniel Crankshaw, Xin Wang, Giulio Zhou, Michael J. Franklin, Joseph E. Gonzalez, Ion Stoica (UC Berkeley RISELab), *Clipper: A Low-Latency Online Prediction Serving System*, USENIX NSDI 2017.

### 2.1 四大生产痛点与两层解耦架构

在 Clipper 提出之前，机器学习基础设施几乎完全围绕**离线训练吞吐**（Spark、TensorFlow、Caffe）构建，面向在线低延迟推理部署暴露出四大工程痛点：
1. **框架异构与故障隔离**：不同业务混用 TensorFlow、Caffe、Scikit-Learn、Spark MLlib 与 C++/Python 代码，无法强行统一运行时，且需容器级隔离防止依赖冲突或单模型崩溃波及全站。
2. **吞吐与严格低延迟 SLO 冲突**：广告排序、欺诈检测、语音/视觉识别要求 $10$–$50\text{ ms}$ 级端到端延迟上限，同时又需要借助向量化与 GPU SIMD 批处理摊薄服务成本。
3. **分布式尾延迟慢节点**（Stragglers）：硬件噪声、JVM GC、OS 线程调度或后台混部争抢会导致个别模型副本偶发慢响应，直接拉爆 P99。
4. **多模型选择与在线反馈闭环**：生产环境常同时维护多个候选模型或集成模型（Ensembles），需要依据实时准确率与延迟反馈动态路由或加权融合。

Clipper 通过**两层解耦代理架构**，将缓存、批处理、容错与路由等系统共性能力下沉到与具体 ML 框架无关的薄层中：

```text
Client Query & Online Ground-Truth Feedback
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Model Selection Layer (模型选择层)                                       │
│   • Bandit Routing (Exp3 / UCB / 误差反馈权重)                            │
│   • Ensemble Combination (多模型加权融合)                                 │
│   • Anytime Prediction (全局截止时间截断慢节点，丢弃 Straggler)            │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │ 统一预测请求
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Model Abstraction Layer (模型抽象层)                                     │
│   • LRU Prediction Cache: (model_id, version, input_hash) -> O(1) 命中   │
│   • Adaptive Batching Queue: AIMD 探测 b_max + Delayed Batching 时间窗    │
│   • 轻量级 RPC + Shared-Memory Ring Buffer (零拷贝跨进程传输)              │
└───────────┬──────────────────────┬───────────────────────┬──────────────┘
            │ predict(batch)       │ predict(batch)        │ predict(batch)
            ▼                      ▼                       ▼
   [ Docker: TensorFlow ]   [ Docker: Caffe/GPU ]   [ Docker: Spark/Sklearn ]
```

### 2.2 预测结果缓存（Prediction Caching）

生产流量中的输入查询往往呈现高度偏斜（如热门商品图片、高频推荐特征或重复查询上下文）。Clipper 在请求进入自适应批处理队列之前，维护一张以 `(model_id, model_version, input_hash)` 为键的内存 **LRU 预测缓存**：
- 请求抵达时先计算输入特征哈希并查表；
- **命中**则以 $O(1)$ 内存访问延迟短路返回结果，完全省去序列化、跨容器 RPC 与神经网络前向计算；
- **未命中**才投入对应模型的批处理队列，后端返回后异步回填缓存。

### 2.3 AIMD 自适应批控制与 Delayed Batching 动力学

对于固定输入形状的前馈网络（CNN / MLP / 集成树），容器批执行耗时高度服从**仿射线性模型**：

$$T_{\text{exec}}(b) \approx \alpha \cdot b + \beta$$

其中 $\beta$ 为单次批调用的固定开销（IPC/RPC 通信、输入序列化、CUDA kernel launch 与权重读取），$\alpha$ 为每增加一个样本的增量计算耗时。由于不同硬件型号、模型复杂度与实时混部负载下的 $(\alpha, \beta)$ 难以离线一次性标定，Clipper 借鉴 TCP 拥塞控制的 **AIMD**（加性增、乘性减）机制在线闭环探测最大安全批上限 $b_{\max}$，并结合 **Delayed Batching** 避免低流量下的凑批饥饿。

<div class="formula-card">

<div class="box-label">核心推导 4 · Clipper AIMD 锯齿极限环（Sawtooth Limit Cycle）与松弛窗口公式</div>

**1. 理论最优安全批上限与 AIMD 状态转移律**：
给定目标延迟上限 $T_{\text{SLO}}$ 与安全裕量 $T_{\text{margin}}$（吸收通信抖动与排队余量），满足 $T_{\text{exec}}(b) \le T_{\text{SLO}} - T_{\text{margin}}$ 的理论最大安全批大小为：

$$b^* = \left\lfloor \frac{T_{\text{SLO}} - T_{\text{margin}} - \beta}{\alpha} \right\rfloor$$

AIMD 控制器无需事先获知 $(\alpha, \beta)$，在每个控制周期根据实测批执行耗时更新 $b_{\max}$：

$$b_{\max}^{(t+1)} = \begin{cases} b_{\max}^{(t)} + \delta, & \text{if } T_{\text{exec}}\!\left(b_{\max}^{(t)}\right) \le T_{\text{SLO}} - T_{\text{margin}} \\ \max\!\left(1,\; \left\lfloor \gamma \cdot b_{\max}^{(t)} \right\rfloor\right), & \text{otherwise} \end{cases}$$

通常取 $\delta = 1$、$\gamma \in [0.5, 0.9]$：
- **加性增**（$+\delta$）：未触及预算红线时以线性斜率温和攀升，持续逼近 $b^*$；
- **乘性减**（$\times \gamma$）：一旦越过 $b^*$ 或遭遇瞬时 OS / GC 抖动导致实测耗时超限，立即成比例退避，在单个控制周期内退出过载区。

**2. 锯齿极限环的平均容量效率**：
在平稳硬件环境下，$b_{\max}$ 会在区间 $[\lfloor \gamma b^* \rfloor,\; b^*]$ 内呈周期性**锯齿振荡**。每次触发乘性减回退后，线性爬回 $b^*$ 所需周期数为：

$$K_{\text{recover}} = \left\lceil \frac{(1 - \gamma) b^*}{\delta} \right\rceil$$

一个完整锯齿周期内的平均批上限为：

$$\bar{b}_{\max} \approx \frac{\gamma b^* + b^*}{2} = \frac{1 + \gamma}{2}\, b^*$$

- 取 $\gamma = 0.9$ 时，稳态平均批容量可达理论上限的 **$95\%$**，但面对严重干扰时退避较慢；
- 取 $\gamma = 0.5$ 时，突发过载退避极快，但稳态平均批上限跌至 **$75\%$**，且恢复步数拉长 $5\times$。

**3. Delayed Batching 松弛时间窗**：
当后端模型容器空闲且当前队列积压 $0 < k < b_{\max}$ 时，立刻发射小批会浪费吞吐，死等凑满 $b_{\max}$ 又会让早到请求超时。Clipper 为队列中**最老请求** $r_{\text{oldest}}$ 计算剩余截止时间松弛量（Deadline Slack）：

$$T_{\text{slack}} = \big(t_{\text{arrival}}(r_{\text{oldest}}) + T_{\text{SLO}}\big) - t_{\text{now}} - \hat{T}_{\text{exec}}(b_{\max}) - \Delta_{\text{net}}$$

调度器仅在 $\max(0, T_{\text{slack}})$ 的极短窗口内延迟派发以汇聚新请求；一旦队列凑满 $b_{\max}$ 或最老请求触及 $T_{\text{slack}} = 0$，立即打包派发，在低负载与高负载间平滑过渡。

</div>

### 2.4 慢节点截断（Anytime Prediction）与多臂老虎机路由

- **随时预测**（Anytime Prediction）：当单次查询需聚合多个基模型或集成副本的预测结果时，同步等待屏障（Barrier）会被最慢副本（Straggler）拖垮 P99 尾延迟。Clipper 为查询设定全局截止时间 $t_{\text{deadline}}$，并行派发后持续收集结果；一旦到期仍有慢节点未返回，立即停止等待并基于**已按时抵达的子集**完成聚合（如概率均值或加权投票），用极微小的精度降级换取确定性的尾延迟截断。
- **多臂老虎机模型选择**（Bandit-Based Model Selection）：模型选择层借助在线多臂老虎机算法（如 Exp3、UCB 及基于在线误差反馈的权重更新），在探索（Exploration）与利用（Exploitation）间平衡：
  - **Single-Model Selection**：持续将流量偏向在线反馈准确率最高且满足延迟 SLO 的候选模型，并能感知概念漂移（Concept Drift）自动切换；
  - **Ensemble Combination**：动态维护各基模型的置信权重，与 Anytime Prediction 协同确保丢弃慢分支后加权输出依然稳健；
  - **精度-吞吐降载旋钮**：针对特定模型家族支持决策树剪枝、量化或集成子集裁剪，在极端过载下保住延迟 SLA。
- **NSDI 2017 实测收益**：在 $20\text{ ms}$ 级严格延迟 SLO 下，Clipper 相对无批处理或固定静态配置取得 **$>10\times$ 吞吐提升**，显著压低 P99 尾延迟，且跨 TensorFlow、Spark、Caffe 与 Scikit-Learn 的代理层额外开销处于亚毫秒级。

### 2.5 排队论诊断：为什么 Clipper AIMD 会在 LLM 推理中彻底崩溃？

将 Clipper 直接套用到自回归 LLM 推理时会发生结构性失效，原因在于 Clipper 依赖的三个核心前提——**无状态单步执行**、**固定输入尺寸与平稳仿射耗时**、**请求级打包执行**——在 LLM 上全部崩塌。借助经典 $M/G/1$ 排队论，我们可以从数学上精确刻画其崩溃机理。

<div class="formula-card">

<div class="box-label">核心推导 5 · Pollaczek-Khinchine ($M/G/1$) 排队雪崩与 AIMD 振荡坍塌</div>

设在线推理系统外部请求泊松到达率为 $\lambda$（req/s），集群有效服务率为 $\mu = 1 / \mathbb{E}[S]$（req/s），系统负载率 $\rho = \lambda / \mu$。维持稳态队列不发散的必要条件与 Little's Law 为：

$$\rho = \frac{\lambda}{\mu} < 1, \qquad N_{\text{active}} = \lambda \cdot \mathbb{E}[T_{\text{req}}]$$

由随机服务时间 $S$ 的二阶矩恒等式 $\mathbb{E}[S^2] = \operatorname{Var}(S) + (\mathbb{E}[S])^2 = (1 + C_S^2)(\mathbb{E}[S])^2$（其中 $C_S^2 = \operatorname{Var}(S) / (\mathbb{E}[S])^2$ 为平方变异系数），代入 $M/G/1$ 队列的 **Pollaczek-Khinchine 期望排队等待时间公式**：

$$\mathbb{E}[W_q] = \frac{\lambda \cdot \mathbb{E}[S^2]}{2(1 - \rho)} = \frac{\lambda (1 + C_S^2) (\mathbb{E}[S])^2}{2(1 - \rho)} = \frac{\rho}{1 - \rho} \cdot \frac{1 + C_S^2}{2} \cdot \mathbb{E}[S]$$

对比该式，在自回归 LLM 上强行使用 Clipper 式请求级 AIMD 批处理会触发双重雪崩：

1. **非平稳执行耗时触发 AIMD 负反馈失控**：
   有状态 LLM 的单步迭代耗时不再仅由批大小 $b$ 决定，还剧烈依赖于批内新准入的 Prefill 集合 $\mathcal{P}$ 与所有请求不断增长的历史 KV 长度 $\{L_{\text{ctx},i}\}$：

   $$T_{\text{iter}}\!\left(b, \{L_{\text{ctx},i}\}, \mathcal{P}\right) \approx \beta + \alpha_{\text{lin}} \sum_{i \in \mathcal{P}} L_{\text{in},i} + \alpha_{\text{kv}} \sum_{i=1}^{b} L_{\text{ctx},i}$$

   即使固定 $b$，随着 Decode 推进 $\sum L_{\text{ctx},i}$ 单调爬升，或某步突发混入一条长 Prefill（$\sum L_{\text{in},i}$ 骤增），都会使实测 $T_{\text{iter}}$ 瞬间超时。AIMD 控制器将此误判为“硬件过载”，立刻对 $b_{\max}$ 执行乘性减；而削减 $b_{\max}$ 又立刻把 GPU 打回访存受限低吞吐区，导致真实服务率 $\mu$ 暴跌、$\rho = \lambda / \mu$ 反向上冲。

2. **重尾服务时间方差 $C_S^2 \gg 1$ 放大队列爆炸**：
   请求级批处理使整批占用时间 $S \propto \max_{1 \le i \le b} L_i$：一方面拉大 $\mathbb{E}[S]$ 压低有效服务率 $\mu$，将分母 $(1 - \rho)$ 推向 $0$；另一方面长短请求混杂制造出极大的 $C_S^2 \gg 1$，与分母 $(1 - \rho)^{-1}$ 叠乘，导致排队延迟与 TTFT 呈指数级发散。

</div>

---

## 三、必读论文 II：Orca（OSDI 2022）——迭代级调度与选择性批处理

**文献出处**：Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, Byung-Gon Chun (Seoul National University & FriendliAI), *Orca: A Distributed Serving System for Transformer-Based Generative Models*, USENIX OSDI 2022.

### 3.1 请求级静态批处理在生成式 Transformer 上的三大致命缺陷

Orca 之前的分布式 LLM 推理系统（如 NVIDIA Triton Inference Server + FasterTransformer）沿用请求级静态批处理：凑齐 $B$ 条请求送入引擎，跑完整个自回归生成循环直到全部结束才释放批次。这种架构暴露出三大硬伤：
1. **早结束空洞**（Early-Finish Bubble / Trailing Slot Waste）：批内短请求提前输出 `<EOS>` 后无法释放算力与显存槽位，必须填充空 Token 陪跑直至同批最长请求结束（如 1.2 节推导，真实重尾分布下浪费率高达 **$70\%$–$85\%$**）。
2. **晚到达队头阻塞**（Late-Join Head-of-Line Blocking）：新到达请求即使在旧批次已出现大量空转槽位时也无法中途加入，被迫干等整批排空才能启动 Prefill，急剧推高 TTFT。
3. **变长张量维度冲突**：若试图在每步动态替换请求，刚准入的 Prefill 请求一次输入 $L_{\text{in},i} > 1$ 个 Token 且历史 KV 为 $0$，而在途 Decode 请求每步仅输入 $1$ 个 Token 且各自持有互不相同的历史 KV 长度（如 $45, 128, 310$），无法打包进传统框架要求的规则三维张量 `[batch_size, seq_len, d_model]`。

### 3.2 核心创新一：迭代级调度（Iteration-Level Scheduling）

Orca 首先重构了调度器与推理引擎之间的控制契约，将执行粒度从**请求级**下沉到**单次前向迭代**（业界统称 **Continuous Batching**，连续批处理）：

- **控制流反转**：推理引擎不再持有从头跑到尾的 `while` 循环，而是仅暴露执行**恰好一轮**全层前向与采样的接口 `execute()`；
- **三步调度闭环**：
  1. **`schedule()` 动态准入与组批**：每轮迭代开始前检查在途活跃请求集合；只要存在空闲槽位且等待队列非空，立即从队头拉取新请求（携带其 Prefill 元数据）与尚未结束的 Decode 请求共同组成当前迭代批次；
  2. **`execute()` 单步前向与流式输出**：向引擎下发当前批次执行 $1$ 次前向传播与采样，为每条请求产出 $1$ 个新 Token 并即时流式推送客户端；
  3. **即时回收**（Early Retirement）：控制权立即交还调度器；凡本轮产出 `<EOS>` 或触及 `max_tokens` 的请求**当场释放槽位与 KV Cache**，空出槽位在**紧接着的下一轮迭代**立刻被新请求接管。

回到 $M/G/1$ 视角：迭代级调度一方面通过消灭无效空转大幅拉高有效服务率 $\mu$（压低负载率 $\rho$），另一方面把调度切换粒度压缩到单步 Token 级别，彻底消除了长短请求间的队头阻塞。

### 3.3 核心创新二：选择性批处理（Selective Batching）

为了在同一轮迭代中无填充地混合 Prefill 与不同历史长度的 Decode 请求，Orca 从算子数据依赖出发，对 Decoder-Only Transformer 单层计算图实施了**本质二分法**：

| 算子类别 | 包含算子 | 跨 Token / 跨序列依赖特性 | Orca 选择性批处理策略 |
| :--- | :--- | :--- | :--- |
| **Token-Wise**（逐 Token 独立） | `LayerNorm / RMSNorm`、`QKV Linear`、`Output Linear`、`MLP / FFN`、`Residual Add` | 仅对单个隐向量 $h \in \mathbb{R}^{d_{\text{model}}}$ 做独立变换，**不依赖同序列其他 Token 或历史 KV** | 沿行维无填充展平拼接为 $[N_{\text{tok}}, d_{\text{model}}]$，执行**单次大 GEMM**，全批共享权重读取 |
| **Sequence-Wise**（序列内交互） | `Self-Attention`（因果掩码点积 + Softmax + 加权和） | 请求 $i$ 的 $Q_i$ 只能与请求 $i$ 自己的历史 $(K_i, V_i)$ 交互，Prefill $[L_{\text{in},i}, L_{\text{in},i}]$ 与 Decode $[1, L_{\text{ctx},i}]$ 形状互异且内存隔离 | 插入 `Split` 边界按请求拆开，逐请求独立计算变长 Attention，算完后经 `Merge` 重新拼回 $[N_{\text{tok}}, d_{\text{model}}]$ |

设本轮活跃批次共 $B$ 条请求，第 $i$ 条请求本轮输入 Token 数为 $n_i$（Prefill 取 $n_i = L_{\text{in},i}$，Decode 取 $n_i = 1$），则展平输入矩阵总行数为：

$$X_{\text{flat}} \in \mathbb{R}^{N_{\text{tok}} \times d_{\text{model}}}, \qquad N_{\text{tok}} = \sum_{i=1}^{B} n_i$$

下面的时间线与单步张量流图直观对比了静态请求批处理与 Orca 迭代级选择性批处理。设系统最大并发槽位数为 $3$，初始队列为 $R_1$（生成 $2$ tokens）、$R_2$（生成 $5$ tokens）、$R_3$（生成 $3$ tokens），在 $t = 2$ 时新请求 $R_4$（Prompt 含 $4$ tokens，需生成 $2$ tokens）到达：

```text
================================================================================
(A) Static Request-Level Batching (如 Triton + FasterTransformer)
================================================================================
Slot \ Iter │  t=1   │  t=2   │  t=3   │  t=4   │  t=5   │  t=6   │  t=7   │
────────────┼────────┼────────┼────────┼────────┼────────┼────────┼────────┤
Slot 0      │  R1_1  │ R1_EOS │ [BUBBLE│ [BUBBLE│ [BUBBLE│ R4_P.. │  R4_1  │
Slot 1      │  R2_1  │  R2_2  │  R2_3  │  R2_4  │ R2_EOS │  idle  │  idle  │
Slot 2      │  R3_1  │  R3_2  │ R3_EOS │ [BUBBLE│ [BUBBLE│  idle  │  idle  │
────────────┴────────┴────────┴────────┴────────┴────────┴────────┴────────┘
  痛点 1 (Early-Finish Bubble): R1(t=2)、R3(t=3) 结束后槽位被 [BUBBLE] 锁死到 t=5
  痛点 2 (Late-Join HoL Blocking): R4 在 t=2 到达，被迫干等至 t=6 才开始 Prefill

================================================================================
(B) Orca Iteration-Level Scheduling + Selective Batching
================================================================================
Slot \ Iter │  t=1   │  t=2   │  t=3 (R4 立即补位!)  │  t=4   │  t=5   │
────────────┼────────┼────────┼──────────────────────┼────────┼────────┤
Slot 0      │  R1_1  │ R1_EOS │ R4_P(4tok) -> R4_1   │ R4_EOS │  ...   │
Slot 1      │  R2_1  │  R2_2  │        R2_3          │  R2_4  │ R2_EOS │
Slot 2      │  R3_1  │  R3_2  │       R3_EOS         │ [新请求立即补位] │
────────────┴────────┴────────┴──────────────────────┴────────┴────────┘

  [放大看 t=3 单次迭代内部的 Selective Batching 张量流]:
    输入拼接 (Pack / Flatten，零 Padding!):
      R4 (Prefill, 4 tokens) ──┐
      R2 (Decode,  1 token)  ──┼──▶ X_flat: [4 + 1 + 1, d] = [6, d]
      R3 (Decode,  1 token)  ──┘
                                       │
                                       ▼  (1) Token-Wise 共享大 GEMM
                         [ LayerNorm + QKV Linear ] ──▶ Q, K, V: [6, d]
                                       │
                                       ▼  (2) Split 边界 (按 [4, 1, 1] 切分)
               ┌───────────────────────┼───────────────────────┐
               ▼                       ▼                       ▼
       Attn(R4: 4×4 Causal)    Attn(R2: 1×L2 KV)       Attn(R3: 1×L3 KV)
       写入 R4 4-tok KV        追加并读取 R2 KV         追加并读取 R3 KV
               │                       │                       │
               └───────────────────────┴───────────────────────┘
                                       ▼  (3) Merge 边界
                                [6, d] 紧凑输出张量
                                       │
                                       ▼  (4) Token-Wise 共享大 GEMM
                      [ Out Linear + LayerNorm + MLP ] ──▶ [6, d]
```

### 3.4 分布式 2D 混合并行扩展（TP + PP）与并发度政权迁移

面向无法装入单卡显存的千亿参数模型（如 GPT-3 175B），Orca 将迭代级选择性批处理无缝融入**层内张量并行 + 层间流水线并行**（2D Parallelism）：

1. **层内张量并行**（Intra-Layer TP）：
   - 沿用 Megatron-LM 切分：每层 `QKV` 投影与 `MLP` 升维按列切分，`Out` 投影与 `MLP` 降维按行切分并在其后执行 `AllReduce`；
   - Attention 按头维度（$H_q, H_{\text{kv}}$）均匀切分到各 TP Rank，各卡本地保存所属头的 KV Cache 并独立完成 `Split` 后的逐请求注意力，无跨卡 KV 同步；
   - **天然维度兼容**：所有 TP Rank 接收完全相同的二维展平形状 $[N_{\text{tok}}, d_{\text{model}}]$，使 `AllReduce` 对混杂任意比例 Prefill 与 Decode 的批次完全透明。
2. **层间流水线并行**（Inter-Layer PP）：
   - 将 $n_{\text{layers}}$ 层均匀切分到 $P$ 个流水线阶段（Workers），激活值沿 Stage $1 \to 2 \to \dots \to P$ 逐段前传；
   - 传统静态批处理在批次尾声因部分请求提前结束导致各 Stage 出现严重尾部气泡；Orca 以迭代为单位向流水线持续注入多个并发**迭代微批**（Iteration Micro-batches），每个微批的空槽在下轮立即被新请求填满，各 Stage 负载持续饱和；
   - **控制面与数据面分离**：跨阶段仅传输紧凑激活张量 $[N_{\text{tok}}, d_{\text{model}}]$，调度器通过极轻量控制消息广播请求元数据，将分布式控制开销压至最低。

连续批处理把系统有效并发度（Concurrency）从传统静态批的个位数解放至数十乃至上百，而并发度本身又会直接改写多卡集群的最优并行拓扑（回连 [Lecture 02](../lec02-parallelism/)）。拖动下方交互实验中的**并发请求数**（从 `4` 拉升至 `64+`）与**输入上下文长度**（从 `16 K` 拉升至 `64 K`），观察当 Orca 抬高并发批大小后，8×H100 集群的最优并行策略如何从低并发延迟优先的 `TP=8` 迁移至高并发吞吐优先的 `DP=4 × TP=2` 或 `Arctic Shift Parallelism`：

<div class="interactive-widget" data-widget="cs349d-parallel-tradeoff"></div>

### 3.5 OSDI 2022 实测结果与三大遗留演进边界

在 USENIX OSDI 2022 评测中（覆盖 GPT-3 345M、13B、175B 模型及真实变长生成追踪）：
- **数量级帕累托突破**：在相同延迟约束下，Orca 相对请求级批处理 SOTA 基线 FasterTransformer 取得高达 **$36.9\times$** 的有效吞吐提升（GPT-3 175B 负载）；在同等吞吐压力下，端到端延迟降低一个数量级以上。
- **机制消融结论**：迭代级调度与选择性批处理必须协同生效——若仅做迭代级换入换出却不做 Attention 拆分（强行 Padding 对齐），变长零填充开销会吞噬批处理收益；反之若不做迭代级替换，静态长尾气泡依旧会摧毁硬件利用率。

同时，Orca 清晰地暴露出三大遗留系统边界，直接定义了此后三年 LLM 推理基础设施的主演进路线：

| Orca 遗留边界 | 底层物理与系统根因 | 后续破局架构与课程衔接 |
| :--- | :--- | :--- |
| **1. 连续 KV 预分配显存碎片** | 为每条请求按最大长度预留连续 KV 缓冲区，内部/外部碎片吃掉 $60\%$–$80\%$ 显存，严重锁死最大并发批大小 $B$ | [Lecture 03](../lec03-serving-engines/)：**vLLM PagedAttention** 以虚拟分页显存将碎片压至 $<4\%$，释放 $2\times$–$5\times$ 并发上限 |
| **2. 混批长 Prefill 引发生成停顿** | Selective Batching 把一条数千 Token 的完整 Prefill 塞进正在 Decode 的迭代，单步耗时从 $\sim 20\text{ ms}$ 骤增至数百毫秒，整批 Decode 出现 TPOT 尖峰（Generation Stalls） | [Lecture 06](../lec06-disaggregation/)：**Sarathi-Serve Chunked Prefill** 封顶单步 Token 预算，**DistServe / Dynamo** 实施 Prefill-Decode 物理池分离 |
| **3. `Split / Merge` 拷贝与碎裂 Kernel Launch** | 原论文 `Split` / `Merge` 隐含物理切片拷贝，且逐请求发射 Attention Kernel 在高并发（如 $B = 256$）下产生严重 CPU launch 延迟与 GPU SM 波次碎片 | [Lecture 10](../lec10-efficient-attention/)：**FlashAttention `varlen`** 与 **FlashInfer** 通过 `cu_seqlens` 与 `block_table` 融合为单 Kernel，零物理拷贝 |

<div class="intuition-box">

<div class="box-label">微架构演进 · 从 Orca 显式 Split / Merge 到 FlashAttention varlen / FlashInfer 单内核融合</div>

Orca 原始实现中，每层 Transformer 都要在 Attention 前后执行物理 `Split`（切出 $B$ 个独立张量）与 `Merge`（拼回 $[N_{\text{tok}}, d]$），并循环发起 $B$ 次独立 Attention CUDA Kernel。当批大小扩大到 $B = 256$ 且序列较短时，每次几微秒的 CPU Kernel Launch 累加即可达到毫秒级，且单个短请求填不满 GPU 全部 SM（例如 H100 有 $132$ 个 SM），造成严重的波次量化空转（Wave Quantization）。

现代推理引擎（vLLM V1、SGLang、TensorRT-LLM）保留了 Orca 的**逻辑选择性批处理思想**，但在算子层彻底消灭了物理 `Split / Merge`：前向输入始终保持紧凑展平的 Ragged 布局 `[N_tok, H, d_h]`，只需附带极小的整型累积偏移数组 `cu_seqlens = [0, n_1, n_1+n_2, ...]` 与分页块表 `block_table`。单一融合 CUDA Kernel（`flash_attn_varlen_func` 或 `FlashInfer`）在 GPU 线程块调度阶段直接把所有请求的注意力 Tile 统一映射到全部 SM 并行计算，输出直接原位写回展平缓冲区，实现零切片拷贝与单次内核发射。

</div>

为了直观体会 Orca 遗留的第 2 条边界——当长 Prompt 涌入导致同置混批停顿、迫使集群走向 [Lecture 06](../lec06-disaggregation/) 的 **Prefill-Decode 物理分离**时，其工程权衡点位于何处——请调节下方测算器中的**平均 Prompt 长度 $L_{\text{in}}$**（从 `4096` 拉至 `16384+`）、**Output 长度 $L_{\text{out}}$** 与**集群互联带宽**（对比 `50 GB/s` IB 与 `450 GB/s` NVLink），观察 70B 模型 KV 迁移延迟与最优 **P:D 节点配比**如何发生政权切换：

<div class="interactive-widget" data-widget="cs349d-pd-goodput"></div>

---

## 四、横向全景对照：Clipper vs. Orca vs. 现代推理调度栈

| 系统维度 | Clipper（NSDI 2017） | Orca（OSDI 2022） | 现代 LLM 引擎栈（vLLM / SGLang / Sarathi / Dynamo） |
| :--- | :--- | :--- | :--- |
| **目标工作负载** | 通用无状态 ML 预测（图像分类、推荐、特征打分） | 自回归生成式 Transformer（GPT 系列） | 超长上下文 LLM、多轮 Agent 与长思维链推理模型 |
| **执行状态模型** | 无状态单次前向调用，样本间无跨步持久显存 | 有状态多轮自回归，跨步读写连续 KV Cache | 有状态分页 KV Cache + 跨请求 Radix 前缀共享树 |
| **批处理调度粒度** | **请求级**（Request-Level）：队列凑批一次跑完 | **迭代级**（Iteration-Level）：单步回收与补位 | **迭代级 + Token 预算级**（Chunked Prefill / Stall-Free） |
| **核心批处理算法** | **AIMD** 自适应批上限 + **Delayed Batching** 时间窗 | **Continuous Batching** + **Selective Batching**（展平 + Split/Merge） | 连续批处理 + Chunked Prefill + PD 物理池分离 |
| **变长序列与内核** | 同模型默认固定形状或独立容器执行 | 非 Attention 展平 $[\sum n_i, d]$，Attention 逐请求执行 | 全程 Ragged / Paged 零拷贝融合内核（FlashAttention varlen / FlashInfer） |
| **尾部与容错机制** | LRU 预测缓存 + Anytime Prediction 丢弃慢副本 + Bandit 路由 | 消除早结束气泡与队头阻塞 + TP/PP 迭代微批流水 | KV 感知路由 + CUDA Graph 降噪 + 显存抢占（Retraction / Swap） |
| **历史定位与局限** | 确立 SLO 闭环自适应批范式；无法适配多步有状态 LLM | 奠定现代 LLM 连续批骨架；遗留 KV 碎片与长 Prefill 停顿 | 融合三代思想，向多租户、MoE 分离与程序级调度演进 |

<div class="takeaway">

<div class="box-label">系统架构核心结论 · Clipper 与 Orca 留下的永恒设计原则</div>

- **Clipper 确立了控制论原则**：永远不要把批大小写成静态硬编码常量；面向线上延迟 SLO，必须构建**闭环反馈控制**（AIMD + 松弛窗口延迟凑批），并利用前缀/结果缓存与截止时间截断保护 P99 长尾。
- **Orca 确立了执行契约原则**：在自回归生成负载中，**请求生命周期与硬件批处理生命周期必须解耦**——以单步迭代为原子调度单位（消除气泡与队头阻塞），以算子数据依赖为界限实施选择性批处理（最大化线性层权重复用而不引入零填充）。

</div>

---

## 五、课程实战直连：`CS349D-MiniEngine` Milestone 1 源码剖析

课程官方作业 [Milestone 1: Batching & Continuous Batching](../milestone1-batching/) 是 Lecture 05 理论的最小闭环工程复现。在起始 Baseline 代码中，`miniengine/scheduler.py` 的 `_step_baseline()` 每次仅从 `self.waiting` 取出 $1$ 条请求，执行 `prefill` 后在 `while` 循环里逐 Token 调用 `decode_step` 直至结束，致使 GPU Decode 长期锁死在 $B = 1$ 的 GEMV 低效区。

Milestone 1 暂不引入 `KVMemoryPool`（留待 [Milestone 2](../milestone2-paged-kv/)），各请求仍持有 PyTorch 默认 CUDA 分配器管理的独立连续 `kv_cache`（每层张量形状 `(1, num_kv_heads, cache_len, head_dim)`），分两阶段修改三个核心文件完成改造：

| 目标源码文件 | 核心改造内容 | 对应论文机制 |
| :--- | :--- | :--- |
| `miniengine/model.py` | 将可选参数 `attention_mask` 沿 `CausalLM → TransformerModel → TransformerBlock → Attention` 全链路透传；非 `None` 时调用 `F.scaled_dot_product_attention(..., attn_mask=attention_mask)`，否则回退 `is_causal` 逻辑 | 变长历史 KV 序列掩码隔离 |
| `miniengine/engine.py` | 新增 `batched_decode(requests)`：堆叠最新 Token `(B, 1)`、按真实长度构造 `position_ids`、右填充 KV 并构造缝隙掩码、单次前向后切片剔除中间 Padding | 线性层 GEMV $\to$ GEMM 权重复用 |
| `miniengine/scheduler.py` | 重写 `_step_batched()`：Phase 1 准入并逐条 Prefill，Phase 2 联合对全部 `self.running` 执行一次 `batched_decode` 并即时回收已完成请求 | Orca 迭代级连续批处理闭环 |

### 5.1 Part A：`engine.py` 的 Right-Padded `batched_decode` 与缝隙掩码协议

当活跃批次中 $3$ 条 Decode 请求的历史 KV 长度分别为 `cache_lens = [100, 200, 150]` 时，`engine.py` 中的 `batched_decode(requests)` 必须严格遵守如下张量对齐协议：

```text
请求 0 (cl=100): [  Valid KV (0..99)  ][   PAD (100..199)   ][New Tok @ 200]
请求 1 (cl=200): [           Valid KV (0..199)              ][New Tok @ 200]
请求 2 (cl=150): [     Valid KV (0..149)    ][ PAD (150..199)][New Tok @ 200]
                    ▲                            ▲                  ▲
         合法历史 [0, cl)             mask = -inf [cl, 200)     新 Token @ 200
```

按 `miniengine/engine.py` 真实执行路径分解为五步：

1. **输入堆叠与真实 RoPE 位置编码**：
   - 将各请求最新生成的 Token 堆叠为 `input_ids = torch.tensor([[req.output_ids[-1]] for req in requests])`，形状 `(B, 1)`；
   - 收集各请求真实历史长度 `cache_lens = [req.kv_cache[0][0].shape[2] for req in requests]`，构造 **`position_ids = [[cl] for cl in cache_lens]`**（如 `[[100], [200], [150]]`）。**绝不能填入 `max_cache_len`**——历史缓存中的 Key 在先前步骤已绑定正确旋转角，新 Token 必须严格按自身真实序号 `cl` 施加 RoPE，而中间填充区随后会被掩码彻底屏蔽，其位置值不参与输出。
2. **每层 KV Cache 沿序列维右填充**：
   - 令 `max_cache_len = max(cache_lens)`（本例为 `200`）；对每层将长度不足的张量用 `F.pad(k, (0, 0, 0, max_cache_len - cl))` 右填充至 `200`，再沿第 $0$ 维 `torch.cat` 拼成 `(B, num_kv_heads, 200, head_dim)`。
3. **构造缝隙注意力掩码**（Gap Attention Mask）：
   - 进入 `Attention.forward` 后，新生成的 $1$ 个 Token 的 K/V 会拼接在 `padded_kv_caches` 的最末尾，使总 KV 序列长度变为 **`max_cache_len + 1 = 201`**，从而把无效填充区夹在**历史有效区 `[0, cl)` 与新 Token 下标 `max_cache_len` 之间**；
   - 因此分配全零浮点掩码 `(B, 1, 1, max_cache_len + 1)`，仅将中间缝隙窗口置为负无穷：
     ```python
     attention_mask = torch.zeros(
         batch_size, 1, 1, max_cache_len + 1, device=self.device, dtype=self.dtype
     )
     for i, cl in enumerate(cache_lens):
         attention_mask[i, 0, 0, cl:max_cache_len] = float("-inf")
     ```
4. **剔除中间填充并还原紧凑 KV**：
   - 前向返回的 `new_kv_caches` 形状为 `(B, num_kv_heads, max_cache_len + 1, head_dim)`，中间仍夹杂无效零填充；必须逐请求切片取出有效前缀 `[:, :, :cl, :]` 与末尾新 Token `[:, :, -1:, :]` 重新拼接写回 `req.kv_cache`：
     ```python
     k_new = torch.cat([k_full[:, :, :cl, :], k_full[:, :, -1:, :]], dim=2)
     v_new = torch.cat([v_full[:, :, :cl, :], v_full[:, :, -1:, :]], dim=2)
     ```
5. **为何 Milestone 1 保持 Prefill 逐条执行**：
   - 变长 Prompt 联合 Prefill 需处理二维因果填充掩码或 Ragged Varlen 核（留待 Milestone 2 实现）；且 Prefill 是一次性计算受限开销，Decode 才是吞吐瓶颈所在。在 `Qwen/Qwen3-4B-Instruct-2507` 上仅将并发 $16$ 的 Decode 从 GEMV 升级为 GEMM，即可实测取得 **$5\times$–$7\times$** 的生成吞吐跃升。

### 5.2 Part B：`scheduler.py` 的 `_step_batched()` 迭代级调度闭环与压测验证

重写 `miniengine/scheduler.py` 中的 `_step_batched()`，落地 Orca 风格的单步调度契约：
- **Phase 1（动态准入与逐条 Prefill）**：持锁检查 `self.waiting`，只要 `len(self.running) + len(to_prefill) < self.max_running`，立即取出等待请求逐条调用 `self.engine.prefill(req)` 生成第 $1$ 个 Token 并流式输出；若该首 Token 尚未触发停止条件（`_check_finished` 为 `False`），**在同一 `step()` 内直接追加进 `self.running`**，无需等待整批排空。
- **Phase 2（联合 Batched Decode 与即时回收）**：若 `self.running` 非空，对全体活跃请求（含 Phase 1 刚完成 Prefill 的新请求）一次性调用 `self.engine.batched_decode(self.running)` 各推进 $1$ 个 Token；遍历采样结果，已结束请求立即调用 `_finish_request()` 移出队列，释放的槽位在紧接着的下一次 `step()` 即可立刻承接新请求。

**官方验证与双轨回归命令**：

```bash
# 启动 MiniEngine 服务（默认 Qwen3-4B-Instruct-2507，BF16 精度）
python -m miniengine --model Qwen/Qwen3-4B-Instruct-2507 --dtype bfloat16

# 性能压测：重点观测 conc=16 时 Generation Throughput（目标 5–7×）与 Completion Latency p50 降幅
python -m benchmark.bench_serving --input-len 512 --output-len 256 --concurrencies 1,4,8,16

# 精度回归：确认 RoPE 位置编码与缝隙掩码未引入静默掉点（MMLU / GSM8K）
python -m benchmark.bench_accuracy
```

{% details Milestone 1 源码实战 5 大高频 Bug 排查清单 %}

1. **Bug 1：`position_ids` 误传 `max_cache_len` 导致 RoPE 位置跳变**
   - 若批内所有请求共用 `max_cache_len = 200` 作为位置 ID，实际长度 `cl = 100` 的短序列新 Token 会拿到第 `200` 位的旋转角，与第 `0..99` 位历史 Key 之间凭空多出 `100` 步相对位置偏移，造成生成语义瞬间崩坏、`bench_accuracy.py` 大幅掉点。
2. **Bug 2：`attention_mask` 尾长漏掉 `+ 1` 或切片越界触发 `NaN`**
   - 拼接新 Token 后的总 KV 长度为 `max_cache_len + 1`。漏掉 `+ 1` 会导致 `F.scaled_dot_product_attention` 维度不匹配报错；若误写成 `attention_mask[i, 0, 0, cl:] = float("-inf")`，会把下标 `max_cache_len` 处的新 Token 自身也屏蔽掉（若 `cl == 0` 甚至整行全 `-inf` 导致 Softmax 溢出 `NaN`）。
3. **Bug 3：前向结束后未剔除中间 Padding 直接写回 `req.kv_cache`**
   - 若直接保存 `k_full`，下轮迭代中该请求的 `cache_lens[i]` 会虚增为 `max_cache_len + 1`，不仅令后续每步 `position_ids` 错乱，更会把全零垃圾向量永久混入有效历史窗口 `[0, cl)`。
4. **Bug 4：Phase 1 首 Token 即触发终止条件的边界漏判**
   - `prefill(req)` 产出第 $1$ 个 Token 后，若其本身就是 `<EOS>` 或满足 `max_new_tokens == 1`，必须当场执行 `_finish_request()` 而**不能**塞进 `self.running`——否则 Phase 2 会对其多执行 $1$ 步冗余 Decode，破坏输出长度契约。
5. **工程边界认知：Milestone 1 与完整生产引擎的两道鸿沟**
   - **显存复制与碎片瓶颈**：每轮 `F.pad` + `torch.cat` 反复分配并拷贝整批 KV 张量，在长上下文高并发下开销剧增且缺乏全局显存上限，将在 [Milestone 2](../milestone2-paged-kv/) 以静态预分配 `KVMemoryPool` + PagedAttention 根治；
   - **Phase 1 阻塞 Phase 2 停顿**：Phase 1 同步逐条 `prefill` 在长 Prompt 到达时会冻结整批 Phase 2 的 `batched_decode`（即 Orca 经典生成停顿现象），将在 [Milestone 3](../milestone3-chunked-radix/) 以 `--prefill-chunk-size` 分块预填充解决。

{% enddetails %}

---

## 六、深度定量自测与 Seminar 讨论精解

{% details 自测题 1：H100 线性层 Ridge Point、Llama-3 70B 长上下文 KV Cache 退化临界点计算 %}

**题目**：在单卡 **NVIDIA H100 SXM**（BF16 峰值算力 $F_{\text{peak}} = 989\text{ TFLOPS}$，HBM3 带宽 $B_{\text{HBM}} = 3.35\text{ TB/s}$）等效硬件条件下，考察 **Llama-3 70B**（总参数 $P = 70 \times 10^9$，层数 $n_{\text{layers}} = 80$，查询头数 $H_q = 64$，GQA KV 头数 $H_{\text{kv}} = 8$，头维度 $d_h = 128$，BF16 精度 $b_w = b_{\text{elem}} = 2\text{ B}$；假设忽略跨卡通信开销）。试求：
1. 仅考虑线性层权重访存与计算时，临界批大小 $B^*$ 是多少？当批大小从 $B = 1$ 扩至 $B = 128$ 时，仅看线性层的理论吞吐提升倍率是多少？
2. 计算该模型单 Token 全层 KV Cache 体积 $s_{\text{kv}}$，以及 Decode Attention 的纯算术强度硬上限 $I_{\text{attn}}^{\text{decode}}$。
3. 当并发批大小 $B = 256$、平均历史上下文长度 $\bar{L} = 4096$ 时，计算每步迭代中 **KV Cache 读取总量**与**模型权重读取总量**之比，并分别估算整步显存访存耗时与计算耗时，判断当前系统受限于权重访存、KV 访存还是 Tensor Core 算力。在 $B = 256$ 下，KV 流量开始反超权重流量的临界上下文长度 $\bar{L}_{\text{cross}}$ 是多少？

**参考解答**：

1. **线性层 Ridge Point 与理论扩展倍率**：
   $$B^* = I_{\text{ridge}}^{\text{H100}} = \frac{989 \times 10^{12}\text{ FLOPs/s}}{3.35 \times 10^{12}\text{ Bytes/s}} \approx \mathbf{295.2}$$
   因为 $B = 128 < 295.2$，在 $[1, 128]$ 区间内线性层全程处于 HBM 带宽受限平直区，权重搬运耗时恒为：
   $$T_{\text{weight}} = \frac{2 \times 70 \times 10^9\text{ B}}{3.35 \times 10^{12}\text{ B/s}} = \frac{140\text{ GB}}{3.35\text{ TB/s}} \approx 41.8\text{ ms}$$
   每步产出 Token 数扩大 $128\times$ 而线性层耗时不变，故仅考虑线性层时理论吞吐提升倍率为 **$128\times$**（实际引擎因存在内核启动、激活读写与 Attention 耗时而略低）。

2. **单 Token KV 体积与 Decode Attention 算术强度硬上限**：
   $$s_{\text{kv}} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ Bytes} = \mathbf{320\text{ KiB/token}}$$
   GQA 分组比 $g = H_q / H_{\text{kv}} = 64 / 8 = 8$，故纯 Decode Attention 算术强度硬上限为：
   $$I_{\text{attn}}^{\text{decode}} = \frac{2 g}{b_{\text{elem}}} = \frac{2 \times 8}{2} = \mathbf{8\text{ FLOPs/Byte}} \ll 295.2$$

3. **长上下文高并发瓶颈判定与临界长度**：
   在 $B = 256$、$\bar{L} = 4096$ 下：
   - 权重读取量：$\text{Bytes}_{\text{weight}} = 2 \times 70 \times 10^9 = \mathbf{140.0\text{ GB}}$；
   - KV Cache 读取量：$\text{Bytes}_{\text{KV}} = 256 \times 4096 \times 327{,}680\text{ B} = 343{,}597{,}383{,}680\text{ B} \approx \mathbf{343.6\text{ GB}}$；
   - KV 与权重读取量之比：$\frac{343.6}{140.0} \approx \mathbf{2.45 : 1}$；
   - 总 HBM 访存理论下界耗时：$T_{\text{mem}} = \frac{140.0 + 343.6}{3350} \approx \mathbf{144.4\text{ ms}}$；
   - 全步总计算量：
     $$\text{FLOPs}_{\text{step}} = 2 \cdot 70\times 10^9 \cdot 256 + 4 \cdot 80 \cdot 64 \cdot 128 \cdot 256 \cdot 4096 = 35.84\text{ TFLOPs} + 2.75\text{ TFLOPs} = 38.59\text{ TFLOPs}$$
     在 $989\text{ TFLOPS}$ 下纯计算耗时仅 $T_{\text{comp}} = \frac{38.59}{989} \approx \mathbf{39.0\text{ ms}} \ll 144.4\text{ ms}$。
   - **瓶颈结论**：此时整步前向**由 Attention KV Cache HBM 带宽绝对主导**（占总访存的 $71.1\%$），远非算力受限！
   - 令 $B \cdot \bar{L}_{\text{cross}} \cdot s_{\text{kv}} = 2 P$，得 $B = 256$ 下 KV 流量反超权重的临界长度：
     $$\bar{L}_{\text{cross}} = \frac{140 \times 10^9}{256 \times 327{,}680} \approx \mathbf{1{,}669\text{ tokens}}$$

{% enddetails %}

{% details 自测题 2：重尾分布下的静态批处理浪费率、Orca 加速比与 M/G/1 排队稳定性检验 %}

**题目**：某在线对话服务采用静态批大小 $B = 32$ 打包处理请求，用户输出长度 $L_i$ 独立同分布：$90\%$ 为短问答（$L = 50\text{ tokens}$），$10\%$ 为长代码生成（$L = 1000\text{ tokens}$）。假设每步全批 Decode 耗时恒为 $T_{\text{step}} = 25\text{ ms}$，忽略 Prefill 耗时与批间切换间隙。试求：
1. 静态批处理下，单批期望执行步数 $\mathbb{E}[\max_{1 \le i \le 32} L_i]$、期望槽位利用率 $\eta_{\text{static}}$、气泡浪费率以及有效解码吞吐率 $\mu_{\text{static}}$（分别以 tokens/s 与 requests/s 计）；
2. 切换为 Orca 迭代级连续批处理（保持满载并发槽位 $B = 32$）后，有效吞吐率 $\mu_{\text{orca}}$ 及相对静态批处理的理论加速比；
3. 当外部请求以泊松到达率 $\lambda = 3.0\text{ req/s}$ 涌入时，分别检验两种调度的队列稳定性条件（$\rho = \lambda / \mu < 1$）。

**参考解答**：

1. **静态批处理期望步数、浪费率与吞吐**：
   - 批内 $32$ 条请求全为短问答的概率：$p_{\text{all-short}} = 0.9^{32} \approx 0.03434$；至少含 $1$ 条长请求的概率：$1 - 0.9^{32} \approx 0.96566$。
   - 单批期望执行步数：
     $$\mathbb{E}\!\left[\max_{1 \le i \le 32} L_i\right] = 50 \times 0.03434 + 1000 \times 0.96566 = 1.72 + 965.66 = \mathbf{967.38\text{ steps}}$$
   - 单条请求期望有效输出长度：
     $$\mathbb{E}[L] = 0.9 \times 50 + 0.1 \times 1000 = 45 + 100 = \mathbf{145\text{ tokens}}$$
   - 有效槽位利用率与浪费率：
     $$\eta_{\text{static}} = \frac{145}{967.38} \approx \mathbf{14.99\%}, \qquad \text{Waste}_{\text{static}} = 1 - 14.99\% = \mathbf{85.01\%}$$
   - 单批平均耗时 $T_{\text{batch}} = 967.38 \times 0.025\text{ s} = 24.185\text{ s}$，共完成 $32$ 条请求、产出 $32 \times 145 = 4{,}640$ 个有效 Token：
     $$\mu_{\text{static}}^{\text{tok}} = \frac{4640}{24.185} \approx \mathbf{191.9\text{ tok/s}}, \qquad \mu_{\text{static}}^{\text{req}} = \frac{32}{24.185} \approx \mathbf{1.323\text{ req/s}}$$

2. **Orca 连续批处理吞吐与加速比**：
   每步 $25\text{ ms}$ 推进的 $32$ 个槽位全部为有效 Token：
   $$\mu_{\text{orca}}^{\text{tok}} = \frac{32}{0.025\text{ s}} = \mathbf{1{,}280\text{ tok/s}}, \qquad \mu_{\text{orca}}^{\text{req}} = \frac{1280}{145} \approx \mathbf{8.828\text{ req/s}}$$
   吞吐加速比为：
   $$\text{Speedup} = \frac{\mu_{\text{orca}}^{\text{tok}}}{\mu_{\text{static}}^{\text{tok}}} = \frac{967.38}{145} \approx \mathbf{6.67\times}$$

3. **稳态排队条件检验（$\lambda = 3.0\text{ req/s}$）**：
   - **静态批处理**：$\rho_{\text{static}} = \frac{3.0}{1.323} \approx \mathbf{2.27 > 1}$，严重违背稳态条件 $\rho < 1$，等待队列将随时间线性发散，最终必然因超时或 OOM 崩盘；
   - **Orca 连续批处理**：$\rho_{\text{orca}} = \frac{3.0}{8.828} \approx \mathbf{0.340 < 1}$，系统处于极低负载稳态，且新请求无需等待长尾旧批排空，在下一个 $25\text{ ms}$ 步即可立即准入。

{% enddetails %}

{% details 自测题 3：Orca Selective Batching 张量形状、Milestone 1 填充开销与 Clipper AIMD 坍塌推演 %}

**题目**：某轮迭代中，引擎同时运行 $4$ 条请求：$R_1$ 为刚准入的 Prefill 请求（Prompt 长度 $L_{\text{in},1} = 512$），$R_2, R_3, R_4$ 为正在 Decode 的请求，当前各自历史 KV 长度分别为 $100, 200, 150$。模型隐藏维 $d_{\text{model}} = 3584$，KV 头数 $H_{\text{kv}} = 8$，头维 $d_h = 128$，层数 $L = 36$，BF16 精度。试回答：
1. 在 **Orca Selective Batching** 下，进入该轮 `QKV` 投影与 `MLP` 的展平张量 $X_{\text{flat}}$ 形状是什么？`Split` 后四条请求执行 Attention 时的 `[seq_q, seq_kv]` 逻辑维度各是多少？
2. 若仅将其中的 $3$ 条 Decode 请求 $[R_2, R_3, R_4]$ 送入 **MiniEngine Milestone 1 (`batched_decode`)**：构造的 `position_ids` 具体值、`attention_mask` 形状及每行置为 `-inf` 的索引区间分别是什么？本次右填充相对无填充浪费了多少占比的历史 KV 槽位读取与拷贝？
3. 将 Clipper 的 AIMD 控制器（$\delta = 1,\; \gamma = 0.5,\; T_{\text{SLO}} - T_{\text{margin}} = 35\text{ ms}$）强行套用于纯 Decode 仿射模型 $T(b) = 15 + 0.5 b\text{ ms}$。求无扰动稳态上限 $b^*$；当突发 $1$ 条长 Prefill 使某轮实测耗时跳升至 $120\text{ ms}$ 时，AIMD 将把 $b_{\max}$ 削减至多少、需要多少轮才能恢复？若连续两轮混入 Prefill 会发生什么？

**参考解答**：

1. **Orca Selective Batching 张量布局**：
   - 展平总 Token 数 $N_{\text{tok}} = 512 + 1 + 1 + 1 = \mathbf{515}$，故共享 `QKV` / `MLP` 输入张量形状为 **`[515, 3584]`**；
   - `Split` 按偏移 `[512, 1, 1, 1]` 切分后，四条请求独立 Attention 的 `[seq_q, seq_kv]` 逻辑维度分别为：
     - $R_1$（Prefill）：`[512, 512]`（因果自注意力，写入 $512$ 个初始 KV）；
     - $R_2$（Decode）：`[1, 101]`（含新追加第 $101$ 个 Token）；
     - $R_3$（Decode）：`[1, 201]`；
     - $R_4$（Decode）：`[1, 151]`。

2. **MiniEngine Milestone 1 (`batched_decode`) 精确状态与填充浪费**：
   - `position_ids` 必须为真实历史长度：**`[[100], [200], [150]]`**；
   - `attention_mask` 形状为 **`(3, 1, 1, 201)`**：
     - 行 0（$R_2$）：索引 `[100:200]` 置为 `-inf`，保留 `[0..99]` 与 `200`；
     - 行 1（$R_3$）：全 `0.0`（`[200:200]` 为空区间）；
     - 行 2（$R_4$）：索引 `[150:200]` 置为 `-inf`，保留 `[0..149]` 与 `200`；
   - 填充浪费占比：有效历史槽位共 $100 + 200 + 150 = 450$，右填充后张量覆盖 $3 \times 200 = 600$ 个历史槽位，无效零填充占 **$150 / 600 = \mathbf{25\%}$**（额外产生 $25\%$ 的 `F.pad` 拷贝与 SDPA 读带宽开销）。

3. **Clipper AIMD 控制坍塌推演**：
   - 无扰动稳态上限：$b^* = \lfloor (35 - 15) / 0.5 \rfloor = \mathbf{40}$；
   - 单轮突发 Prefill 导致实测 $120\text{ ms} > 35\text{ ms}$，触发乘性减（$\gamma = 0.5$），$b_{\max}$ 瞬间从 $40$ 暴砍至 **$\mathbf{20}$**，按 $\delta = 1$ 需整整 **$20$ 轮纯 Decode 迭代**才能缓慢爬回 $40$；
   - 若连续两轮出现新 Prefill，$b_{\max}$ 进一步坍塌至 $20 \to \mathbf{10}$（三轮则跌至 $5$），把 GPU 长期压回带宽受限低效区。这证明非平稳多阶段负载不能依赖黑盒单轮总时延 AIMD 控制，必须转向引擎内部的 **Token 预算分块（Chunked Prefill）** 或 **PD 池物理分离**。

{% enddetails %}

{% details Seminar 深度思辨：Orca Split / Merge 在 B = 256 下的微观瓶颈与现代融合内核解法 %}

**课堂研讨问题**：在 Orca 原论文实现中，Selective Batching 将 Attention 拆为逐请求独立的内核调用（串行或借助多 CUDA Stream 并发）。当批大小扩至 $B = 256$ 且批内混杂大量短序列时，Attention 阶段的开销会如何演变为新的系统瓶颈？现代推理引擎（[Lecture 10](../lec10-efficient-attention/) 的 FlashAttention `varlen` 与 FlashInfer）如何从根本上消除这一瓶颈？

**核心分析**：

1. **高并发逐请求 Launch 的三大微观税**：
   - **Host 端 CPU Kernel Launch 序列化**：单次 CUDA Kernel 发射开销约 $3$–$10\;\mu\text{s}$；$B = 256$ 条请求跨 $L = 36$–$80$ 层对应每步 $9{,}216$–$20{,}480$ 次独立 Attention 发射，仅 CPU 调度提交即达数十毫秒，彻底压垮 GPU 执行流水线；
   - **SM 波次量化空转**（Wave Quantization）：单条短序列 Decode 的 Attention 并行度仅由注意力头数 $H_q$（如 $32$ 或 $64$）决定，远小于 H100 的 $132$ 个 SM；单独发射每条请求时大量 SM 闲置，多 Stream 并发又受限于硬件 Hyper-Q 队列深度（默认 $32$ 个硬件工作队列）与上下文切换开销；
   - **显式 `Split / Merge` 显存带宽浪费**：每层前后各做一次非原地切片与拼接，额外引入 $2\times$ 激活张量全局显存读写往返。

2. **现代融合内核（`FlashAttention varlen` / `FlashInfer`）的消除机理**：
   - **元数据替代物理切片**：保持展平张量 `[N_tok, H, d_h]` 原位不动，仅向单次 Kernel 传入轻量偏移数组 `cu_seqlens`（表示每条请求在展平张量中的起止行）与分页块表 `block_table`；
   - **持久化 / 负载均衡 Tile 调度**：单次 Launch 将全部 $B$ 条请求的所有 `(request_id, head_id, kv_tile_id)` 工作单元摊平打包到一个统一 Grid 中（FlashInfer 进一步引入 Split-KV 负载均衡调度器防止超长序列单卡拖尾），一次填满全部 SM，彻底消除逐请求 Launch 税与 `Split / Merge` 全局显存拷贝。

{% enddetails %}
