本精学版带你从硬件 Roofline 第一性原理出发，彻底打通 Lecture 6 最核心的工程辩论：**同置分块混合批处理（Colocated Chunked Prefill：Sarathi-Serve / vLLM V1）** 与 **物理分离架构（PD Disaggregation：DistServe / Splitwise / NVIDIA Dynamo）** 究竟谁更快、什么时候交叉、如何用数学不等式精准界定架构拐点。

<div markdown="1" class="guide-hero-grid">
<div markdown="1" class="guide-card accent-blue">
<div class="guide-card-title">L5 → L6 系统栈承接</div>

Lecture 5 用 **Orca 迭代级连续批处理** 消除了静态批的尾部空洞，却把 Compute-Bound 的 Prefill 与 Memory-Bound 的 Decode 关进了同一个调度循环。Lecture 6 正是解决这一“阶段冲突”的分水岭。
</div>
<div markdown="1" class="guide-card accent-amber">
<div class="guide-card-title">同置改良 · Sarathi-Serve</div>

用 **Chunked Prefill + Token Budget ($\tau$)** 让 Decode“搭便车”共用一次权重 HBM 读取并封顶单步延迟，代价是产生 $\frac{K-1}{2}\times$ 历史 KV 重读与统一并行拓扑耦合。
</div>
<div markdown="1" class="guide-card accent-green">
<div class="guide-card-title">分离破局 · DistServe & Splitwise</div>

物理拆分 P 池与 D 池：彻底消除跨阶段干扰、允许独立 `(TP, PP)` 与 **H100/A100 异构池化**，并借助**逐层流水线传输**把跨机 KV 搬运隐藏在计算之中。
</div>
<div markdown="1" class="guide-card accent-red">
<div class="guide-card-title">生产落地 · NVIDIA Dynamo & NIXL</div>

面对动态 $L_{\text{in}}/L_{\text{out}}$ 漂移与千卡故障域，以 **SLA Planner + KV-Aware Router + NIXL 零拷贝单边 RDMA/NVLink 传输** 替代静态配比与阻塞式 NCCL。
</div>
</div>

---

## <span class="step-badge">Step 1</span> 硬件 Roofline 根因与双阶段冲突全景

要看透 Lecture 6 四篇论文的所有设计决策，必须先抓住一条硬件级定量主线——**算力-带宽剪刀差（Roofline Ridge Point）**。

以 **NVIDIA H100 SXM**（BF16 Tensor Core 峰值算力 $F_{\text{peak}} = 989\text{ TFLOPS}$，HBM3 带宽 $B_{\text{HBM}} = 3.35\text{ TB/s}$）为例，其硬件算术强度拐点为：

$$I_{\text{ridge}} = \frac{F_{\text{peak}}}{B_{\text{HBM}}} = \frac{989 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ Bytes/s}} \approx 295\text{ FLOPs/Byte}$$

对于参数量为 $P$、BF16（$2\text{ Bytes/param}$）存储权重的稠密 Transformer，一次前向迭代处理 $N_{\text{tok}}$ 个活跃 token 时，线性层总计算量约 $2 P N_{\text{tok}}$ FLOPs，权重访存量约 $2 P$ Bytes。忽略 KV Cache 访存时，线性层的算术强度恰好等于活跃 token 数：

$$I_{\text{linear}} \approx \frac{2 P N_{\text{tok}}}{2 P} = N_{\text{tok}}\text{ FLOPs/Byte}$$

```text
计算吞吐 (TFLOPS)
  989 ┼───────────────────────────────●───────────  Compute-Bound 饱和平台
      │                             ╱ │ (Prefill: N_tok >= 512)
      │                           ╱   │
      │                         ╱     │
      │                       ╱       │  斜率 = B_HBM = 3.35 TB/s
      │                     ╱         │
      │     ● B_d=32      ╱           │  Memory-Bandwidth-Bound 爬坡区
      │   ● B_d=1       ╱             │  (Decode: I_linear ≈ B_d << 295)
    0 └───┴───────────┴───────────────┴──────────► 算术强度 I (FLOPs/Byte)
          1          32             295 (I_ridge)
```

这直接解释了为什么同一份模型权重在推理周期的两个阶段拥有完全对立的系统诉求：
- **Prefill（追求低 TTFT）**：单条长度 $L_{\text{in}} \ge 512$ 的 Prompt 即可跨过 $I_{\text{ridge}} = 295$，算力打满。此时应选取**刚好满足 TTFT SLO 的最小张量并行度 $\text{TP}_P$**，把其余卡留给 **DP/PP** 扩大吞吐。
- **Decode（追求低 TPOT 与高并发）**：单步每条请求仅贡献 $1$ 个 token，即使并发 $B_d = 32$ 也远低于拐点。因此 Decode 需要**大批量 $B_d$ + 充裕 KV 显存容量**来摊薄权重读取；若 TPOT 极严苛则需较大 $\text{TP}_D$ 聚合多卡 HBM 带宽，若 TPOT 宽松则偏好高 $\text{DP}_D/\text{PP}_D$ 规避跨卡 AllReduce 同步损耗。

---

## <span class="step-badge">Step 2</span> 交互实验室：DistServe / Dynamo 节点配比与 KV 迁移测算

在物理分离架构中，系统架构师面临的首要直觉问题是：**给定目标业务的平均输入长度 $L_{\text{in}}$、输出长度 $L_{\text{out}}$ 与集群互联带宽 $B_{\text{link}}$，8 节点集群应该划分成几台 P 节点、几台 D 节点？跨池搬运一次 KV Cache 到底有多贵？**

调整下方滑块，实时观察 **Llama-3 70B（GQA 压缩后 $s_{\text{kv}} = 320\text{ KiB/token}$）** 的单请求 KV 体积、非流水线传输耗时以及静态 P:D 节点配比的漂移规律：

<div data-widget="cs349d-pd-goodput"></div>

<div class="callout" markdown="1">
**从交互实验得出的两条核心工程直觉**：

1. **输出越长（如 DeepSeek-R1 / CoT 推理，$L_{\text{out}} = 4096$），D 池占比越重，且迁移成本越易摊销**：此时单请求生成上千步，一次性搬运 KV 的开销被分摊到数千个解码 token 上微乎其微，而独立大 batch D 池带来的带宽利用率红利极大。
2. **带宽决定传输是否“必须流水线化”**：在 $450\text{ GB/s}$ NVLink 下搬运 $4096$ tokens 的 70B KV 仅需约 $2.8\text{ ms}$；但在 $50\text{ GB/s}$ 单口 IB 下则需要 $25\text{ ms}$ 以上——若不做 **Splitwise / NIXL 逐层异步流水线掩盖**，这部分延迟将直接裸露叠加在 TTFT 上。
</div>

---

## <span class="step-badge">Step 3</span> 核心架构辩论：Chunked Prefill（同置）vs PD 分离

这是 CS349D Lecture 6 研讨课最具含金量的系统级辩论：**既然 Sarathi-Serve / vLLM V1 的 Chunked Prefill 已经在单引擎内靠“搭便车”消除了长 Prefill 引发的生成停顿，且不需要跨机搬运任何 KV Cache，我们为什么还要费尽周折引入 DistServe / Dynamo 的物理分离？**

下面我们用**硬件时序对比图**与**精确交叉边界数学推导**来给出毫不含糊的定量回答。

### 3.1 硬件时序可视化：三种范式的真实时间轴

```text
(1) 传统同置连续批处理 (Orca / 早期 vLLM):
    GPU 0..7: [ Decode B_d ][====== 完整长 Prefill (300ms) ======][ Decode B_d ]
                            |<------- TPOT 严重停顿违约! ------->|

(2) 同置 Chunked Prefill (Sarathi-Serve, Token Budget = τ):
    GPU 0..7: [D + Chunk1][D + Chunk2][D + Chunk3][D + Chunk4] ...
               └─ 每步严格 <= T_iter(τ), 但每次重读前 k-1 块 KV, 且共用同一 (TP,PP)

(3) 物理 PD 分离 + 逐层异步流水线 (DistServe / Splitwise / Dynamo NIXL):
    P-Pool (TP=2, H100):  [ L1 ][ L2 ][ L3 ] ... [ L_n ]  (无任何 Decode 干扰)
                            │     │     │           │
        NIXL 异步推送 KV ───┴──►──┴──►──┴──► ... ───┴──► (前 n-1 层与计算 100% 重叠!)
                            ▼     ▼     ▼           ▼
    D-Pool (TP=4, 大Batch): [============= 高并发持续 Decode 循环 =============]
```

### 3.2 定量边界推导一：Chunked Prefill 的坍塌阈值（Token Budget 与 KV 重读）

在 Sarathi-Serve 中，为保证在途 Decode 请求满足单步延迟上限 $S_{\text{TPOT}}$，每次混合迭代所能容纳的总 token 预算 $\tau$ 受限于计算能力与 $S_{\text{TPOT}}$。若当前已有 $B_d$ 条活跃 Decode 请求，留给 Prefill Chunk 的最大尺寸为：

$$C_{\max} \approx \left\lfloor \frac{\big(S_{\text{TPOT}} - t_{\text{decode}}(B_d)\big) \cdot T \cdot F_{\text{gpu}}}{2 P} \right\rfloor$$

当用户要求极严苛的 TPOT（例如 $S_{\text{TPOT}} = 15\text{ ms}$）且在线并发 $B_d$ 较高时，$C_{\max}$ 会被剧烈压缩到 $C_{\max} < I_{\text{ridge}}$（例如 $< 256$ tokens）。此时同置方案同时触发**双重劣化**：
1. **算子退回带宽受限**：每个微小的 Prefill Chunk 自身都无法打满 Tensor Core，Prefill 算力效率断崖下跌；
2. **历史 KV 呈平方级重读膨胀**：长度为 $L_{\text{in}}$ 的 Prompt 被拆为 $K = \lceil L_{\text{in}} / C_{\max} \rceil$ 块后，第 $k$ 块计算 Attention 时必须从 HBM 重新读取前 $k-1$ 块的全部历史 KV。整个 Prefill 额外消耗的 HBM 访存量为：

$$V_{\text{KV}}^{\text{extra}} = \sum_{k=1}^{K} (k - 1) C_{\max} \cdot s_{\text{kv}} = \frac{K(K - 1)}{2} C_{\max} \cdot s_{\text{kv}} \approx \frac{K - 1}{2} \cdot L_{\text{in}} \cdot s_{\text{kv}}$$

其中 $s_{\text{kv}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{elem}}$。当 $K = 16$ 时，HBM 读取量等价于把整条 Prompt 的 KV Cache 额外反复读取 **7.5 遍**，直接拖慢 TTFT！

### 3.3 定量边界推导二：逐层流水线 KV 传输的带宽隐藏条件

再来看 PD 分离的致命担忧——跨节点搬运 KV Cache 会不会拖垮 TTFT？设模型总层数为 $n_{\text{layers}}$、隐藏维度 $d_{\text{model}}$、Prefill 采用 $T$ 卡张量并行（单卡有效算力 $F_{\text{gpu}}$、单卡有效对外互联带宽 $B_{\text{nic}}$）。

首先看**整体迁移时间必须小于整体预填充计算时间**的粗粒度条件（Splitwise / DistServe 的基本前提）：

$$\frac{L_{\text{in}} \cdot s_{\text{kv}}}{T \cdot B_{\text{nic}}} < T_{\text{prefill}} \approx \frac{2 P L_{\text{in}} + 4 n_{\text{layers}} d_{\text{model}} L_{\text{in}}^2}{T \cdot F_{\text{gpu}}}$$

更进一步，在 **Splitwise / NIXL 逐层异步流水线**下，第 $l$ 层的 KV 传输与第 $l+1$ 层的计算完全重叠。第 $l$ 层的计算耗时与传输耗时分别为：

$$t_{\text{layer}}^{\text{prefill}} \approx \frac{2(P / n_{\text{layers}}) L_{\text{in}} + 4 d_{\text{model}} L_{\text{in}}^2}{T \cdot F_{\text{gpu}}}, \qquad t_{\text{layer}}^{\text{xfer}} = \frac{(s_{\text{kv}} / n_{\text{layers}}) L_{\text{in}}}{T \cdot B_{\text{nic}}}$$

要求 $t_{\text{layer}}^{\text{xfer}} \le t_{\text{layer}}^{\text{prefill}}$，两边消去 $T$ 与 $L_{\text{in}}$，即得**逐层无停顿隐藏 KV 传输的精确单卡带宽阈值 $B_{\text{nic}}^*$**：

$$B_{\text{nic}} \ge B_{\text{nic}}^* = \frac{s_{\text{kv}} \cdot F_{\text{gpu}}}{2 P + 4 n_{\text{layers}} d_{\text{model}} L_{\text{in}}}$$

且关键路径上实际暴露的额外通信延迟为：

$$T_{\text{exposed}} = \max\!\left(0,\; (n_{\text{layers}} - 1)\!\left(t_{\text{layer}}^{\text{xfer}} - t_{\text{layer}}^{\text{prefill}}\right)\right) + t_{\text{layer}}^{\text{xfer}}$$

当满足 $B_{\text{nic}} \ge B_{\text{nic}}^*$ 时，前 $n_{\text{layers}} - 1$ 层的跨机 KV 搬运被 **100% 隐藏**，TTFT 仅多付出最后一层极微小的传输时间 $t_{\text{layer}}^{\text{xfer}}$（通常 $< 0.5\text{ ms}$）！

### 3.4 最终交叉判决：PD 分离 vs 同置 Chunked Prefill

综合上述两项代价，PD 分离在端到端每卡 Goodput 上严格击败同置 Chunked Prefill 的充分条件可写为：

$$T_{\text{exposed}}\!\left(L_{\text{in}}, B_{\text{nic}}\right) + \Delta T_{\text{strand}}(N_P, N_D) \;<\; \frac{K - 1}{2} \cdot \frac{L_{\text{in}} s_{\text{kv}}}{T \cdot B_{\text{HBM}}} + \Delta T_{\text{couple}}\!\left(S_{\text{TTFT}}, S_{\text{TPOT}}\right)$$

其中 $\Delta T_{\text{strand}}$ 为离散池化配比失衡带来的资源搁浅损耗（由 Dynamo SLA Planner 动态缓解），$\Delta T_{\text{couple}}$ 为同置强制共享 `(TP, PP)` 拓扑与干扰带来的有效容量折损。

### 3.5 TTFT-TPOT Goodput SLA 可行域图谱与决策矩阵

下面这张 **Goodput SLA 可行域（Feasibility Region）图** 直观展示了 DistServe（OSDI '24）的核心实证结论：同置系统（含 Chunked Prefill）在追求极低 TTFT 与极低 TPOT 的左下角严格区间内存在不可逾越的帕累托边界坍塌，而 PD 分离显著向外扩张了可行服务区域：

```text
TPOT 约束 (ms/token, 越向下越严苛)
  ▲
  │   [宽松区间] 双方均可轻松达标
  │   (Colocated Chunked Prefill 性价比极高，省去 RDMA 与配比复杂度)
  │  ┌──────────────────────────────────────────────────────────
  │  │  Colocated (vLLM / Sarathi-Serve) 可行边界
  │  │  (受限于并行耦合 + C_max 缩水导致的 KV 重读膨胀)
  │  ▼
100ms├────────────────────┐
  │                       │╲
  │   【PD 分离专属优势区】│  ╲  DistServe / Dynamo 扩张后的可行域
  │   (双严苛 SLO 区间：  │    ╲ (P/D 解耦独立并行 + 零干扰 + NIXL 流水)
  │    7.4× 更高吞吐 /    │      ╲
  │    12.6× 更紧 SLO)    │        ╲
 20ms├────────────────────┴─────────┴───────────────────────────►
     0                  200ms        1000ms            TTFT 约束 (ms)
```

| 业务与硬件场景特征 | 推荐架构路线 | 核心工程依据 |
| :--- | :--- | :--- |
| **中小集群（1–8 卡单机）**、无高速跨节点 RDMA / 低速 10GbE 网络 | **同置 Chunked Prefill**（Sarathi-Serve / vLLM V1） | 跨机搬运带宽 $B_{\text{nic}} < B_{\text{nic}}^*$，拆池通信反噬 TTFT；同置零传输且无配比搁浅 |
| **极短输出型任务**（$L_{\text{out}} \ll L_{\text{in}}$，如分类、单词抽取） | **同置 Chunked Prefill** | 搬运海量 KV 仅换取极少 Decode 步，无法摊销传输与控制平面开销 |
| **大集群（多节点 H100 / GB200 NVL72）+ 严格双 SLO（低 TTFT + 低 TPOT）** | **物理 PD 分离**（DistServe / NVIDIA Dynamo） | 彻底消除干扰，独立优化 P/D 并行度；$B_{\text{nic}} \gg B_{\text{nic}}^*$ 时逐层流水零暴露延迟 |
| **长思维链 CoT 推理 / 多轮共享前缀 Agent 集群** | **NVIDIA Dynamo（KV-Aware Router + NIXL + Planner）** | 输出长（$L_{\text{out}}$ 大）完美摊销迁移成本；Radix 路由保前缀复用；Planner 动态平滑昼夜漂移 |
| **极度追求数据中心 TCO 成本与机柜功耗上限** | **Splitwise 异构池化**（H100 P-Pool + A100 D-Pool + Mixed） | 避免用昂贵 H100 算力跑访存受限 Decode，在同成本同功耗下吞吐提升达 $2.35\times$ |

<div class="callout" markdown="1">
**一线架构师的“三问选型法”**：在决定是否从单引擎 Chunked Prefill 迁移到 PD 分离之前，先核查三个定量问题——（1）你的跨节点网卡带宽是否大于 $B_{\text{nic}}^*$（对于现代 GQA 70B 模型通常只需 $\sim 1\text{ GB/s/卡}$）？（2）你的 TPOT SLO 是否紧到把 Chunk Size 压穿 $I_{\text{ridge}}$？（3）你的平均 $L_{\text{out}}$ 是否足够长以摊销控制面与迁移成本？只有同时满足至少两项，PD 分离才能稳定跑赢调优良好的 vLLM V1。
</div>

---

## <span class="step-badge">Step 4</span> 深度定量推导与思考题（含完整解析）

{% details 思考题 1：Chunked Prefill 的 Token Budget 上限与 KV 历史重读代价（衔接 MiniEngine M3） %}
**题目**：在 `CS349D-MiniEngine` Milestone 3 指定的硬件配置——NVIDIA L4 GPU（显存带宽 $B_{\text{HBM}} = 300\text{ GB/s}$，有效 BF16 算力约 $F_{\text{gpu}} = 120\text{ TFLOPS}$）运行 `Qwen/Qwen3-8B`（$P = 8\text{B},\; n_{\text{layers}} = 36,\; n_{\text{kv\_heads}} = 8,\; d_{\text{head}} = 128$，BF16 存储）。现有长度为 $L_{\text{in}} = 8192$ 的 Prompt 到达：
1. 计算单 token KV Cache 体积 $s_{\text{kv}}$ 及完整 Prompt 对应的 KV 总大小；
2. 若当前已有 $B_d = 16$ 条 Decode 请求在途（纯 Decode 步耗时约 $t_{\text{decode}} = 22\text{ ms}$），而业务要求 $S_{\text{TPOT}} \le 50\text{ ms}$，估算单步允许塞入的最大 Prefill Chunk 尺寸 $C_{\max}$；
3. 分别计算设定 `--prefill-chunk-size` 为 $C = 512$（$K = 16$ 块）与 $C = 2048$（$K = 4$ 块）时，额外产生的 KV 历史重读总量与纯访存耗时增量，并说明为什么不能将 $C$ 设得极小（如 `64`）或极大（如 `8192`）。

**参考解答**：
1. **单 token KV 与总体积**：

   $$s_{\text{kv}} = 2 \times 36 \times 8 \times 128 \times 2\text{ Bytes} = 147{,}456\text{ Bytes} = 144\text{ KiB/token}$$

   长度为 $8192$ 时完整 KV 体积为：

   $$V_{\text{KV}}(8192) = 8192 \times 144\text{ KiB} = 1.125\text{ GiB} \approx 1.208\text{ GB}$$

2. **TPOT 约束下的最大分块尺寸 $C_{\max}$**：
   剩余可用于 Prefill Chunk 线性计算的时间预算为 $\Delta t = 50 - 22 = 28\text{ ms}$。代入公式：

   $$C_{\max} \approx \left\lfloor \frac{\Delta t \cdot F_{\text{gpu}}}{2 P} \right\rfloor = \left\lfloor \frac{0.028\text{ s} \times 1.2 \times 10^{14}\text{ FLOP/s}}{2 \times 8 \times 10^9\text{ FLOPs/tok}} \right\rfloor = \left\lfloor \frac{3.36 \times 10^{12}}{1.6 \times 10^{10}} \right\rfloor = \mathbf{210\text{ tokens}}$$

   可见在 L4 上若硬性要求 $S_{\text{TPOT}} \le 50\text{ ms}$，只能容忍 $C \approx 200$ 左右的小分块，已落入 L4 的 Roofline 拐点（$120\text{ TFLOPS} / 300\text{ GB/s} = 400\text{ FLOPs/Byte}$）以下！
3. **KV 历史重读增量对比与工程边界**：
   代入 $V_{\text{KV}}^{\text{extra}} = \frac{K - 1}{2} V_{\text{KV}}(L_{\text{in}})$：
   - 当 $C = 512$（$K = 16$）时：$V_{\text{KV}}^{\text{extra}} = 7.5 \times 1.208\text{ GB} = \mathbf{9.06\text{ GB}}$，纯 HBM 额外耗时 $\frac{9.06}{300} \approx \mathbf{30.2\text{ ms}}$；
   - 当 $C = 2048$（$K = 4$）时：$V_{\text{KV}}^{\text{extra}} = 1.5 \times 1.208\text{ GB} = \mathbf{1.81\text{ GB}}$，纯 HBM 额外耗时 $\frac{1.81}{300} \approx \mathbf{6.0\text{ ms}}$。
   - **极小 vs 极大边界**：若 $C = 64$（$K = 128$），历史 KV 重读高达 $63.5 \times 1.208 \approx 76.7\text{ GB}$（纯读取超 $255\text{ ms}$）且伴随 $128\times$ 的内核启动开销；若 $C = 8192$（不分块），L4 仅 $24\text{ GB}$ 显存在预留静态 KV 池后极易因 $O(L_{\text{in}})$ 激活缓冲区暴涨而触发 CUDA OOM，同时引发严重生成停顿。
{% enddetails %}

{% details 思考题 2：逐层流水线 KV 传输带宽阈值 $B_{\text{nic}}^*$ 与网络降级反噬推导 %}
**题目**：部署 **Llama-3 70B**（$P = 70\text{B},\; n_{\text{layers}} = 80,\; n_{\text{kv\_heads}} = 8,\; d_{\text{head}} = 128,\; d_{\text{model}} = 8192$，BF16 下 $s_{\text{kv}} = 320\text{ KiB/tok} = 327{,}680\text{ B/tok}$）。Prefill 实例采用 $T = 4$ 张 H100 张量并行（单卡有效算力 $F_{\text{gpu}} = 500\text{ TFLOPS}$），处理 $L_{\text{in}} = 16{,}384$ 的长 Prompt 并将 KV 迁往独立的 4 卡 Decode 实例：
1. 若采用**非流水线阻塞传输**（80 层算完统一发送），分别计算单卡 $50\text{ GB/s}$ InfiniBand（4 卡聚合 $200\text{ GB/s}$）与 $450\text{ GB/s}$ NVLink 下的迁移耗时；
2. 若启用 **Splitwise / NIXL 逐层异步流水线**，求前 79 层被计算 100% 隐藏所需的**最小单卡有效带宽阈值 $B_{\text{nic}}^*$**，以及 $50\text{ GB/s}$ IB 下实际暴露的关键路径延迟；
3. 若集群退化为整机 4 卡共享一条 $10\text{ GbE}$ 以太网（有效总带宽 $1.0\text{ GB/s}$，单卡 $0.25\text{ GB/s}$），逐层流水线后仍会暴露多少通信延迟？

**参考解答**：
1. **非流水线阻塞传输耗时**：
   总 KV 体积为 $V_{\text{KV}} = 16{,}384 \times 327{,}680\text{ B} \approx \mathbf{5.37\text{ GB}}$（$5.0\text{ GiB}$）。4 卡切分后每卡负责发送 $1.342\text{ GB}$：
   - $50\text{ GB/s}$ IB：$T_{\text{xfer}}^{\text{IB}} = \frac{1.342\text{ GB}}{50\text{ GB/s}} \approx \mathbf{26.8\text{ ms}}$；
   - $450\text{ GB/s}$ NVLink：$T_{\text{xfer}}^{\text{NVL}} = \frac{1.342\text{ GB}}{450\text{ GB/s}} \approx \mathbf{3.0\text{ ms}}$。
2. **逐层流水线带宽下界与 IB 暴露延迟**：
   计算注意力二次项 $4 n_{\text{layers}} d_{\text{model}} L_{\text{in}} = 4 \times 80 \times 8192 \times 16384 \approx 4.295 \times 10^{10}$，线性项 $2P = 1.4 \times 10^{11}$，代入阈值公式：

   $$B_{\text{nic}}^* = \frac{s_{\text{kv}} \cdot F_{\text{gpu}}}{2 P + 4 n_{\text{layers}} d_{\text{model}} L_{\text{in}}} = \frac{3.2768 \times 10^5 \times 5 \times 10^{14}}{1.4 \times 10^{11} + 4.295 \times 10^{10}} = \frac{1.6384 \times 10^{20}}{1.8295 \times 10^{11}} \approx \mathbf{0.90\text{ GB/s}}$$

   由于 $50\text{ GB/s} \gg 0.90\text{ GB/s}$，前 79 层传输耗时被完全掩盖，仅暴露第 80 层的单层传输时间：

   $$T_{\text{exposed}}^{\text{IB}} = \frac{26.8\text{ ms}}{80} \approx \mathbf{0.34\text{ ms}}$$

3. **低速 10 GbE 退化场景**：
   单卡带宽 $0.25\text{ GB/s} < 0.90\text{ GB/s}$，通信彻底成为瓶颈。总 Prefill 计算时间约 $T_{\text{prefill}} = \frac{1.8295 \times 10^{11} \times 16384}{4 \times 5 \times 10^{14}} \approx 1.50\text{ s}$（单层 $18.75\text{ ms}$），而单卡总传输耗时高达 $T_{\text{xfer}} = \frac{1.342}{0.25} \approx 5.37\text{ s}$（单层 $67.1\text{ ms}$）。代入暴露公式：

   $$T_{\text{exposed}}^{\text{10GbE}} = 79 \times (67.1 - 18.75) + 67.1 \approx \mathbf{3.89\text{ s}}$$

   总 TTFT 从同置的约 $1.50\text{ s}$ 暴跌至 $1.50 + 3.89 = 5.39\text{ s}$（劣化 **$3.6\times$**），定量证明了低速互联下必须坚持同置 Chunked Prefill。
{% enddetails %}

{% details 思考题 3：DistServe 流守恒配比与 NVIDIA Dynamo 动态 Re-role 工程陷阱 %}
**题目**：某集群共有 $32$ 个 GPU 节点（使用同构并行粒度，即单 P 实例与单 D 实例各占 $1$ 个节点），部署 NVIDIA Dynamo 服务 Llama-3 70B。白天负载为企业 RAG（$L_{\text{in}} = 8192,\; L_{\text{out}} = 128$），此时单 P 节点 SLO 达标吞吐率 $\mu_P = 12\text{ req/s}$，单 D 节点达标吞吐率 $\mu_D = 40\text{ req/s}$；晚间负载切换为长链 CoT 推理（$L_{\text{in}} = 1024,\; L_{\text{out}} = 4096$），此时 $\mu_P' = 60\text{ req/s}$，$\mu_D' = 4\text{ req/s}$。
1. 根据 DistServe 稳态流守恒约束 $N_P \mu_P \ge \lambda,\; N_D \mu_D \ge \lambda$ 与 $N_P + N_D = 32$，分别求解白天与晚间的整数最优节点配比 $(N_P, N_D)$ 及集群最大 Goodput（req/s）；若白天配置不经调整直接硬扛晚间流量，Goodput 会暴跌多少？
2. 结合 NVIDIA Dynamo 架构，说明将部分 P 节点在线 Re-role 为 D 节点时，**NIXL** 为何优于 NCCL，以及控制面必须规避哪三大工程陷阱？

**参考解答**：
1. **稳态最优配比与资源搁浅定量损失**：
   - **白天 RAG 负载**：令 $N_P \cdot 12 \approx (32 - N_P) \cdot 40 \implies 52 N_P \approx 1280 \implies N_P \approx 24.6$。
     测试整数邻域：$N_P = 24, N_D = 8 \implies \min(24 \times 12, 8 \times 40) = \min(288, 320) = \mathbf{288\text{ req/s}}$；$N_P = 25, N_D = 7 \implies \min(300, 280) = 280\text{ req/s}$。故白天最优配比为 **24P : 8D**，最大 Goodput 为 **288 req/s**。
   - **晚间 CoT 负载**：令 $N_P \cdot 60 \approx (32 - N_P) \cdot 4 \implies 64 N_P \approx 128 \implies N_P = 2$。
     配比 **2P : 30D** 时，最大 Goodput 为 $\min(2 \times 60, 30 \times 4) = \mathbf{120\text{ req/s}}$。
   - **静态配比硬扛损失**：若保持白天 **24P : 8D** 不变，晚间 D 池仅能承载 $8 \times 4 = \mathbf{32\text{ req/s}}$（P 池能力高达 $1440\text{ req/s}$ 却被迫大量空转），有效吞吐相比 Dynamo 动态重平衡（$120\text{ req/s}$）暴跌 **73.3%**（损失接近 $3.75\times$）！
2. **NIXL 优势与动态 Re-role 三大工程陷阱**：
   - **NIXL 优势**：采用无状态点对点内存注册与单边 RDMA / CUDA IPC，扩缩容或单节点变更不触发 NCCL 全局 Communicator 重建与阻塞；支持非对称 TP/PP 分片下的 Scatter-Gather 散聚拷贝以及 HBM/DRAM/NVMe 统一数据面。
   - **三大工程陷阱**：
     1. *权重重切分冷启动*：若 P/D 并行度不同（如 TP=2 切至 TP=8），Re-role 需重新加载或跨卡 Reshard 数百 GB 权重，需靠热备权重切片或高速本地拉取缩短切换空窗；
     2. *在途请求排空与缓存雪崩*：待切换节点须先进入 Drain 状态并通知 KV-Aware Router 停止分发且吊销 KVBM 索引，同时防止热前缀一次性失效引发剩余 P 池重算雪崩；
     3. *控制环路震荡（Thrashing）*：Planner 需配合滑动窗口预测与滞回阈值（Hysteresis），避免瞬时毛刺触发频繁 Re-role 震荡。
{% enddetails %}
