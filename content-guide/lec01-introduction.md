本精学指南服务于 **Stanford CS349D（Spring 2026）Lecture 01：AI 推理基础设施导论**，将必读论文 **S. Keshav《How to Read a Paper》** 与两篇选读论文 **《Efficient LLM Serving Survey》**、**《Clockwork》（OSDI '20）** 压缩为可直接指导科研阅读与 `CS349D-MiniEngine` 工程实践的底层心智模型与第一性原理工具箱。

## 一、全局定位与学习地图（Context & Learning Map）

在 10 周共 19 讲、48 篇前沿论文的高强度研讨课中，Lecture 01 承担着“建立坐标系”的核心职能——它同时回答了三个决定后续所有讲次理解深度的底层问题：

1. **输入吞吐方法论（Keshav 3-Pass）**：如何在有限学时内消化 29 篇必读 + 19 篇选读论文，并将核心系统论文转化为可落地的代码改造（`CS349D-MiniEngine` 占总评 50%）？
2. **全栈优化坐标系（ACM Survey Taxonomy）**：当看到一篇新推理论文时，它究竟是在改写模型参数量 $P$、KV 缓存体积 $C_{\text{KV}}$、GPU 片上 SRAM 读写量，还是跨节点调度拓扑？
3. **历史范式断代（Clockwork vs LLM Serving）**：为什么 2020 年代初的经典系统 **Clockwork** 能够靠“自底向上消除非确定性”锁死微秒级 SLO，而自回归大语言模型又如何从根本上摧毁了这一静态假设？

### CS349D-MiniEngine 实战闭环与全课程映射

课程配套实战项目 `CS349D-miniengine` 围绕 `Qwen/Qwen3-4B-Instruct-2507` 构建了一个纯净、无黑盒封装的 OpenAI 兼容推理服务引擎，后续所有论文的思想最终都将汇聚到以下模块与评测双轨上：

```text
Client (curl / bench_serving.py) ──▶ FastAPI Server (miniengine/server.py)
                                           │
                                           ▼
                                  Scheduler Thread (miniengine/scheduler.py)  ◀── 调度核心靶点
                                           │
                                           ▼
                   Engine (miniengine/engine.py) ──▶ Qwen3 (model.py) + Sampler (sampler.py)
                                           │
                          [M2/M3 扩展池] ──┴──▶ kv_memory_pool.py + radix_cache.py
```

- **性能压测轨道（`benchmark/bench_serving.py`）**：从 `WildChat` 采样真实对话长度（默认 `--input-len 1024 --output-len 512 --randomness 0.5`，扫描并发度 `1, 2, 4, 8, 16, 32`），同步测量 **TTFT p50/p99**、**TPOT p50/p99**、**Completion Latency** 与 **Generation Throughput (tok/s)**。
- **精度保真轨道（`benchmark/bench_accuracy.py`）**：在 **MMLU**（200 题）与 **GSM8K**（100 题）上回归校验系统优化是否引入数值退化。

---

## 二、Keshav 三遍法与 AI 推理系统瓶颈的硬核映射

研究者阅读系统论文的常见失效模式是从头到尾线性逐字精读，在尚未建立“瓶颈定位”前就被局部实现淹没。针对 CS349D 的 48 篇系统论文，必须用**分级三遍阅读法（Tiered Three-Pass Reading）**配合**硬件瓶颈审视清单**进行工程化调度。

### 1. 将 Five Cs 直接锚定到 AI 推理硬件瓶颈

| Keshav Five Cs | 原始核心问题 | AI 推理基础设施专项审视映射 |
| :--- | :--- | :--- |
| **1. Category（类别）** | 测量论文 / 系统分析 / 研究原型？ | 该工作属于**算子内核层（Kernel）**、**单实例引擎层（Engine）**、**分布式集群层（Cluster）**，还是**模型算法协同层（Model-System Co-design）**？ |
| **2. Context（上下文）** | 建立在哪些前序工作与假设之上？ | 它假设基线处于什么技术代际？例如是否已基于 Continuous Batching（Orca）、PagedAttention（vLLM）、RadixAttention（SGLang）或 FlashAttention？ |
| **3. Correctness（正确性）** | 前提假设是否合理自洽？ | **硬件拓扑**：加速比依赖 NVLink（900 GB/s）还是 PCIe/IB？<br>**负载分布**：是定长合成数据还是 WildChat/Agent 重尾轨迹？<br>**精度保真**：是否存在隐藏的困惑度/GSM8K 掉点？ |
| **4. Contributions（贡献）** | 实质性的系统创新在哪里？ | 收益是源于打破某项物理墙（如降低 HBM 访存字节、消除 PD 互相阻塞、隐藏通信），还是来自更快的工程内核/未对齐的基线配置？ |
| **5. Clarity（清晰度）** | 表述、图表与实验是否清晰严谨？ | 是否同时披露 **p99 TTFT / p99 TPOT** 与 **Goodput**？是否存在严格逐项消融（Step-by-step Ablation）证明每个子模块的独立收益？ |

### 2. 分级阅读时间复杂度模型（为何必须执行 Pass 1/2/3 分流）

设一学期需处理 $N_{\text{req}} = 29$ 篇必读论文与 $N_{\text{opt}} = 19$ 篇选读论文，其中作为课堂领读与 MiniEngine 核心底座需深入做 **Pass 3 虚拟重实现**的论文为 $N_{\text{deep}} = 6$ 篇。取三遍平均耗时 $t_1 \approx 0.15\text{ h}$（9 分钟）、$t_2 \approx 1.0\text{ h}$、$t_3 \approx 4.5\text{ h}$：

$$T_{\text{uniform}} = (N_{\text{req}} + N_{\text{opt}}) \cdot (t_1 + t_2 + t_3) = 48 \times 5.65\text{ h} = 271.2\text{ h}$$

$$T_{\text{tiered}} = N_{\text{opt}} \cdot t_1 + (N_{\text{req}} - N_{\text{deep}}) \cdot (t_1 + t_2) + N_{\text{deep}} \cdot (t_1 + t_2 + t_3)$$

$$T_{\text{tiered}} = 19 \times 0.15 + 23 \times 1.15 + 6 \times 5.65 = 2.85 + 26.45 + 33.90 = 63.2\text{ h}$$

在 10 周学期内，分级三遍法将周均阅读时间从不可行的 **27.1 小时/周** 降至可持续的 **6.3 小时/周**（节省 **76.7%** 时间），同时确保 100% 论文谱系覆盖与核心工程论文的重实现深度。

<div class="callout" markdown="1">
<strong>工程洞察 1 · 硬件非对称性与“过时基线陷阱”（Keshav Correctness 实战）</strong>：在 AI 基础设施领域，硬件瓶颈每 18–24 个月剧烈迁移一次。例如在 Ampere A100 或 Hopper H100 上属于 Tensor Core 算力受限或软硬件均衡的算子，迁移到 Blackwell B200（`sm_100`）时，由于 Tensor Core 算力翻倍而片上共享内存（SMEM）带宽与超越函数单元（SFU `exp2`）几乎未随代际同比缩放，系统瓶颈会瞬间转移至 SFU 与 SMEM（这正是第 10 讲 FlashAttention-4 的核心动机）。执行 Pass 1/Pass 2 时，务必检查论文测试所用 GPU 型号与基线软件版本，切忌将特定旧硬件上的微优化假设当成永恒系统定律。
</div>

---

## 三、架构对照图解：Determinism-First（Clockwork）vs 动态统计复用（现代 LLM 服务）

理解 Lecture 01 两篇选读论文的最高效方式，是将 **Clockwork（OSDI '20）** 的“确定性优先（Determinism-First）”架构与**现代 LLM 推理引擎**的“动态统计复用（Dynamic Statistical Multiplexing）”架构并排拆解：

```text
========================================================================================
范式 A：Clockwork（OSDI '20）—— Determinism-First（前 LLM 静态 DNN 推理）
========================================================================================
  [Requests w/ Deadline D]
             │
             ▼
  ┌──────────────────────────────────────────────────────────────────────────────────┐
  │ Centralized Controller（全知全局控制器）                                         │
  │  • 维护每张 GPU 的精确队列到期时间戳 t_avail(g) 与显存热模型表                   │
  │  • 离线标定微秒级执行画像：T_exec(Model, BatchSize) [方差 < 1–2%]                │
  │  • 准入判定：t_finish = max(t_now, t_avail(g)) + T_load + T_exec(m,b) <= D ?     │
  │      ├── NO  ──▶ Proactive Early Rejection（入队前直接丢弃，防污染已承诺 SLO）   │
  │      └── YES ──▶ 下发带时间窗约束的原子命令（LoadWeights / Infer）               │
  └──────────────────────────────────────────────────────────────────────────────────┘
             │ (Strict Serial Command Queue)
             ▼
  ┌──────────────────────────────────────────────────────────────────────────────────┐
  │ Isolated Worker GPU（无抢占、静态隔离执行器）                                    │
  │  [Static Pinned Host Pool] ═══(Zero malloc / Zero GC)═══▶ [Static GPU VRAM Pool] │
  │  • 单卡同一时刻仅执行 1 个独占 Kernel 图（严禁并发 Stream 竞争 L2 Cache/SM）     │
  │  • 无跨请求持久激活状态；请求结束即释放输出，无动态膨胀 Cache                    │
  └──────────────────────────────────────────────────────────────────────────────────┘


========================================================================================
范式 B：现代 LLM 推理系统（2022–2026）—— Dynamic Statistical Multiplexing（自回归生成）
========================================================================================
  [Requests: L_in 已知, L_out 直到采样出 EOS 前完全未知!]
             │
             ▼
  ┌──────────────────────────────────────────────────────────────────────────────────┐
  │ Iteration-Level Continuous Scheduler（迭代级连续调度器 + PD 协调 / 前缀路由）    │
  │  • 每一步（Step）动态接纳新请求，回收完成请求；不再等整批最长请求结束            │
  │  • 冲突消解：Chunked Prefill（混批搭便车）或 PD Disaggregation（物理池隔离）      │
  │  • 过载保护（承袭 Clockwork）：基于预测完成时间的早期拒绝 / Decode 抢占重算      │
  └──────────────────────────────────────────────────────────────────────────────────┘
             │ (Dynamic Irregular Batches: Prefill GEMM + Decode GEMV)
             ▼
  ┌──────────────────────────────────────────────────────────────────────────────────┐
  │ GPU Execution + Virtualized Memory Engine（分页显存池 + 融合算子内核）           │
  │  [Weights (静态)] + [Paged KV Cache Pool (随 L_out 动态增长, RadixTree 前缀共享)] │
  │  • Prefill：Compute-Bound（GEMM + O(S^2) FlashAttention）──▶ 主导 TTFT          │
  │  • Decode ：Memory-BW-Bound（GEMV + 读取 Weights + 全量 KV）──▶ 主导 TPOT        │
  └──────────────────────────────────────────────────────────────────────────────────┘
```

### 两代范式的系统特性逐维对比

| 对比维度 | Clockwork（OSDI '20，静态 DNN 时代） | 现代 LLM 推理引擎（2022–2026，自回归时代） |
| :--- | :--- | :--- |
| **计算图与执行步数** | 单次前向传播（1-shot），计算量由 `(Model, BatchSize)` 静态唯一确定。 | 双阶段异构（1 次 Prefill + $L_{\text{out}}$ 次串行 Decode），总步数依赖运行期采样结果，事前未知。 |
| **状态与显存模型** | 请求间**完全无状态**；启动时全静态预分配权重槽与激活缓冲区，运行时零动态分配。 | **强有状态**：每个并发请求持续持有并线性追加 KV Cache，显存需求跨请求波动 $100\times$ 以上，迫使引入 **PagedAttention** 分页虚拟内存。 |
| **核心尾延迟干扰源** | 并发 Kernel 竞争 L2/SM、动态显存分配与主机端 GC 停顿、驱动上下文切换。 | **队列头阻塞（HoL Blocking）**、**长 Prefill 抢占阻塞正在 Decode 的请求（Generation Stalls）**、以及 KV 显存满载触发的抢占重算（Retraction）。 |
| **SLO 保障核心手段** | 自底向上消除硬件/OS 方差 $\rightarrow$ 集中式确定性准入控制与早期拒收。 | 迭代级连续批处理（Orca）、PD 物理分离（DistServe/Dynamo）、分块预填充（Sarathi）、预测式早期拒收（Mooncake）与硬件级 TPC 原子化隔离（LithOS）。 |

---

## 四、第一性原理定量推导：Prefill vs Decode Roofline 与 Tail Latency Goodput

贯穿 CS349D 全部 19 讲论文的核心性能定律，均可从 GPU **Roofline 算术强度模型**与 **SLO 有效吞吐方程**严格推导出闭式解。

### 1. GPU 硬件屋脊点（Hardware Ridge Point）

任何内核在 GPU 上的理论峰值吞吐受限于**算力峰值 $\Pi_{\text{peak}}$（FLOP/s）**与 **HBM 显存带宽 $\beta_{\text{HBM}}$（Byte/s）**：

$$T_{\text{kernel}} \ge \max\!\left(\frac{\text{FLOPs}}{\Pi_{\text{peak}}},\; \frac{\text{Bytes}_{\text{HBM}}}{\beta_{\text{HBM}}}\right)$$

两者相等时的临界算术强度（Arithmetic Intensity, $I = \text{FLOPs}/\text{Bytes}_{\text{HBM}}$）称为硬件**屋脊点（Ridge Point）**：

$$I^* = \frac{\Pi_{\text{peak}}}{\beta_{\text{HBM}}}$$

以现代数据中心主流参考 GPU **NVIDIA H100 SXM5（80 GB HBM3）** 为例（BF16 稠密 Tensor Core 算力 $\Pi_{\text{peak}} = 989\text{ TFLOPS}$，HBM3 带宽 $\beta_{\text{HBM}} = 3.35\text{ TB/s}$）：

$$I^*_{\text{H100, BF16}} = \frac{989 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ Byte/s}} \approx 295.2\text{ FLOPs/Byte}$$

- 若算子满足 $I > 295.2$，则处于**计算受限区（Compute-Bound）**，此时提升性能必须依靠更高算力或减少 FLOPs；
- 若算子满足 $I < 295.2$，则处于**访存带宽受限区（Memory-Bandwidth-Bound）**，此时 Tensor Core 处于大量空转等待数据状态，提升性能只能依靠**减少 HBM 读写字节数**或**提高有效批大小以复用已读取权重**。

### 2. 从矩阵维度严格推导 Prefill（$O(S^2)$）与 Decode（GEMV）算术强度

考虑一个参数量为 $P$ 的标准稠密 Transformer（含 $n_{\text{layers}}$ 层、隐藏维度 $d_{\text{model}}$、注意力头数 $n_{\text{heads}}$、KV 头数 $n_{\text{kv\_heads}}$、单头维度 $d_{\text{head}}$，且 $d_{\text{model}} = n_{\text{heads}} d_{\text{head}}$），采用 BF16 精度（每个元素 $b_{\text{dtype}} = 2\text{ Bytes}$）。

#### （A）线性投影层（Linear Projections: Q/K/V/O & FFN）通用算术强度

对于批内共包含 $T$ 个并发处理 Token 的前向步，输入激活矩阵为 $X \in \mathbb{R}^{T \times d_{\text{in}}}$，某线性层权重矩阵为 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$，执行矩阵乘法 $Y = X W \in \mathbb{R}^{T \times d_{\text{out}}}$：

- **浮点运算量**：输出矩阵共 $T \cdot d_{\text{out}}$ 个元素，每个元素需做长度为 $d_{\text{in}}$ 的乘加（MAC = 2 FLOPs），因此单层 FLOPs $= 2 T \cdot d_{\text{in}} d_{\text{out}}$。对全模型所有参数量总和为 $P$ 的线性权重求和，线性层总计算量为：
  $$\text{FLOPs}_{\text{linear}}(T) = 2 P T$$
- **HBM 权重读写字节数**：权重矩阵 $W$ 无论 $T$ 多大，每步前向只需从 HBM 读入片上一次（共计 $b_{\text{dtype}} P = 2P\text{ Bytes}$）。中间激活（$X, Y$）总量约正比于 $T d_{\text{model}}$，当 $T$ 不在极度病态范围时远小于权重体积 $2P$。

#### （B）Prefill 阶段（单请求处理长度 $S = L_{\text{in}}$ 的提示词，即 $T = S$）

1. **线性层算术强度（GEMM）**：
   $$I_{\text{prefill, linear}}(S) \approx \frac{2 P S}{2 P + \text{Bytes}_{\text{act}}} \approx S$$
   当输入序列 $S \ge 512$ 时，$I_{\text{prefill, linear}} \approx 512 > I^*_{\text{H100}} \approx 295$，**即使在批大小 $B = 1$ 时也已稳居 Compute-Bound**！
2. **Self-Attention 二次复杂度 $O(S^2)$ 算力与 FlashAttention 的 HBM 革命**：
   在每一层中，对每个头执行注意力得分矩阵 $Q K^\top$（尺寸 $[S, d_{\text{head}}] \times [d_{\text{head}}, S]$，FLOPs $= 2 d_{\text{head}} S^2$）以及加权聚合 $A V$（尺寸 $[S, S] \times [S, d_{\text{head}}]$，FLOPs $= 2 d_{\text{head}} S^2$）。全模型 $n_{\text{layers}}$ 层、$n_{\text{heads}}$ 个头的稠密等价运算量为：
   $$\text{FLOPs}_{\text{attn, prefill}}(S) = 4 \, n_{\text{layers}} \, d_{\text{model}} \, S^2 \quad \text{（若计入因果下三角掩码跳过上三角，有效 FLOPs 减半为 } 2 \, n_{\text{layers}} \, d_{\text{model}} \, S^2\text{）}$$
   - **随长度的演化**：总 Prefill 计算量 $\text{FLOPs}_{\text{prefill}}(S) = 2PS + 2 n_{\text{layers}} d_{\text{model}} S^2$（因果掩码下）。当 $S$ 较小时线性项 $2PS$ 主导；当 $S$ 进入数万至数十万上下文时，二次项 $O(S^2)$ 急剧反超线性层成为 TTFT 的绝对主宰（这正是 L11 DeepSeek-V3.2 DSA 引入 $O(L \cdot k)$ 稀疏注意力的根源）。
   - **为什么早期实现会访存爆炸？** 朴素注意力将 $S \times S$ 的注意力矩阵写回 HBM 再读出，导致额外 $O(n_{\text{layers}} n_{\text{heads}} S^2)$ 字节读写；**FlashAttention（L10）** 通过分块驻留片上 SRAM，将注意力 HBM 访存压低至仅读写 $Q, K, V, O$ 的 $O(S)$ 级别，确保长序列 Prefill 始终锁定在纯正的 **Compute-Bound** 区域（MFU 可达 60%–76%）。

#### （C）Decode 阶段（批大小 $B$，平均上下文长度 $S$，每步每个请求仅生成 1 个 Token）

Decode 每步向模型喂入 $T = B$ 个新 Token，此时出现两项致命的变化：

1. **线性层退化为小批 GEMV / 瘦长 GEMM**：线性层总计算量仅 $2PB$ FLOPs，但**每生成一个 Token 都必须把 $2P$ 字节的全模型权重从 HBM 重新扫描一遍**。
2. **每 Token KV Cache 体积与全量扫描读取**：
   在带分组查询注意力（GQA）的现代 LLM 中，每个 Token 在每层需缓存 $K$ 与 $V$ 两个张量，单个 Token 的 KV Cache 总字节数为：
   $$C_{\text{KV}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{dtype}}$$
   以 **Llama-3 70B**（$n_{\text{layers}} = 80,\, n_{\text{kv\_heads}} = 8,\, d_{\text{head}} = 128,\, b_{\text{dtype}} = 2\text{ B}$）为例：
   $$C_{\text{KV}} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} = 320\text{ KB/token}$$
   每一步 Decode 计算新 Token 与全部历史 $S$ 个 Token 的注意力时，必须从 HBM 读取批内全部 $B$ 个请求各自长达 $S$ 的历史 KV Cache（不可跨请求共享的部分），总读取字节数为 $B \cdot S \cdot C_{\text{KV}}$；而这一步注意力的 FLOPs 仅为 $4 n_{\text{layers}} d_{\text{model}} B S$（注意其与 $B \cdot S \cdot C_{\text{KV}}$ 之比在 GQA 8:1 下仅约 $\frac{4 \times 64}{2 \times 8 \times 2} = 8\text{ FLOPs/Byte}$ 或随 GQA 分组比缩放，远低于 $I^* \approx 295$！）。

综合线性层与 KV 扫描，**Decode 单步全局算术强度**为：

$$I_{\text{decode}}(B, S) = \frac{2 P B + 4 n_{\text{layers}} d_{\text{model}} B S}{2 P + B \cdot S \cdot C_{\text{KV}}} \approx \frac{2 P B}{2 P + B \cdot S \cdot C_{\text{KV}}}$$

由此立刻揭示横亘在全部 LLM 推理引擎面前的**两堵物理高墙**：

- **第一堵墙：小批权重带宽墙（$B \cdot S \cdot C_{\text{KV}} \ll 2P$）**
  此时 $I_{\text{decode}} \approx B$。在单请求交互（$B=1$）下，$I_{\text{decode}} \approx 1\text{ FLOP/Byte} \ll 295.2$，Tensor Core 利用率（MFU）暴跌至 $\frac{1}{295.2} \approx 0.34\%$！超过 $99.6\%$ 的算力周期都在空等 HBM 搬运权重，单步延迟被死锁在：
  $$T_{\text{step}}^{\min} \ge \frac{2P}{\beta_{\text{HBM}}}$$
- **第二堵墙：长上下文 KV 带宽与容量墙（$B \cdot S \cdot C_{\text{KV}} \gtrsim 2P$）**
  当 $S$ 很大时，即便假设显存无限并令批大小 $B \to \infty$，算术强度的渐近天花板依然被死锁为：
  $$\lim_{B \to \infty} I_{\text{decode}}(B, S) = \frac{2 P}{S \cdot C_{\text{KV}}}$$
  同时单机/单集群 HBM 总容量硬约束 $2P + B \cdot S \cdot C_{\text{KV}} \le M_{\text{HBM}}$ 会提前将 $B_{\max}$ 压低至个位数，使 Decode 在长上下文场景中**永远无法靠单纯加大 Batch 进入 Compute-Bound**。

### 3. Tail Latency Goodput vs Raw Throughput 的相变规律

在服务层面，单个请求 $r$（输入 $L_{\text{in}}$ tokens，输出 $L_{\text{out}}$ tokens）的延迟拆解为：

$$T_{\text{TTFT}}(r) = T_{\text{queue}}(r) + T_{\text{prefill}}(r)$$

$$T_{\text{TPOT}}(r) = \frac{T_{\text{E2E}}(r) - T_{\text{TTFT}}(r)}{L_{\text{out}} - 1}, \qquad T_{\text{E2E}}(r) = T_{\text{TTFT}}(r) + (L_{\text{out}} - 1) \cdot T_{\text{TPOT}}(r)$$

给定服务等级目标 $(\text{SLO}_{\text{TTFT}}, \text{SLO}_{\text{TPOT}})$，系统在窗口 $\Delta t$ 内真正创造商业价值的指标不是**原始吞吐（Raw Throughput）**，而是**有效吞吐（Goodput）**与 **SLA 达成率**：

$$\text{Raw Throughput} = \frac{\sum_{r \in \mathcal{R}_{\Delta t}} L_{\text{out}}(r)}{\Delta t} \quad (\text{tokens/s})$$

$$\text{Goodput} = \frac{1}{\Delta t}\sum_{r \in \mathcal{R}_{\Delta t}} \mathbb{I}\!\left[T_{\text{TTFT}}(r) \le \text{SLO}_{\text{TTFT}} \;\wedge\; T_{\text{TPOT}}(r) \le \text{SLO}_{\text{TPOT}}\right] \quad (\text{req/s})$$

**为什么优化 Raw Throughput 会摧毁 Goodput？**
在 Memory-Bandwidth-Bound 区间，每步 Decode 耗时随批大小 $B$ 呈线性增长：
$$T_{\text{step}}(B) \approx \frac{2P + B \cdot S \cdot C_{\text{KV}}}{\beta_{\text{HBM}}}$$
因此原始输出吞吐 $\text{Throughput}(B) = \frac{B}{T_{\text{step}}(B)} = \frac{\beta_{\text{HBM}}}{\frac{2P}{B} + S \cdot C_{\text{KV}}}$ 是关于 $B$ **单调递增**的；然而 $T_{\text{TPOT}}(B) \approx T_{\text{step}}(B)$ 也是关于 $B$ 严格递增的！一旦 $B$ 跨越临界阈值：

$$B > B_{\text{SLO}} = \left\lfloor \frac{\text{SLO}_{\text{TPOT}} \cdot \beta_{\text{HBM}} - 2P}{S \cdot C_{\text{KV}}} \right\rfloor$$

几乎批内**所有并发请求**的 $T_{\text{TPOT}}$ 都会瞬间击穿 $\text{SLO}_{\text{TPOT}}$，导致 **Raw Throughput 看似达到峰值，Goodput 却在临界点发生断崖式归零相变**！此外，由排队论可知，当请求到达率 $\lambda$ 逼近系统最大服务率 $\mu$（利用率 $\rho = \lambda/\mu \to 1$）时，平均排队等待延迟 $T_{\text{queue}} \propto \frac{1}{1-\rho}$ 呈双曲线爆炸，瞬间击穿 $\text{SLO}_{\text{TTFT}}$。

<div class="callout" markdown="1">
<strong>工程洞察 2 · Raw Throughput 幻觉与 Clockwork 的现代回响</strong>：很多初学者在跑 `bench_serving.py` 时只看最后一行的 `generation throughput (tok/s)`，通过无限制放宽并发度或关闭抢占让系统满负荷运转来“刷高”吞吐——这在实际生产中毫无意义。无论是 Clockwork 的“集中式时间表 + 早期拒收”，还是现代 LLM 引擎（DistServe / Mooncake / Dynamo）追求的“在 90%–99% SLA Attainment 约束下的最大 Goodput per GPU”，本质上都是在**控制排队与并发干扰以换取确定性达标的吞吐上限**。
</div>

---

## 五、ACM 综述多层级分类学与 CS349D 全课程坐标映射

结合 *Efficient LLM Serving Survey*（ACM Computing Surveys, 2025），下表将整个 LLM 推理优化技术栈映射到 Roofline 变量、CS349D 讲次以及 MiniEngine 里程碑：

| 综述分类层级 | 改写的 Roofline 核心项 | 代表优化技术原语 | CS349D 对应讲次与 MiniEngine 里程碑 |
| :--- | :--- | :--- | :--- |
| **Model-Level（模型与算法层）** | 缩减参数 $P$、削减 $C_{\text{KV}}$ 或将 $O(S^2)$ 降为 $O(S\cdot k)$ | 权重量化（FP8/INT4）、$2:4$ 剪枝、上下文蒸馏（Cartridges）、GQA/MLA、DSA 稀疏注意力、Mamba/SSM 混合架构、MoE 稀疏激活、投机解码（Draft+Verify） | **L07**（Speculative Decoding）、**L11**（Hybrid LLMs & DeepSeek-V3.2）、**L12**（MoE）、**L16**（Cartridges）<br>*MiniEngine M4 Track 2* |
| **Kernel-Level（算子与硬件层）** | 消除中间激活 HBM 读写，逼近 $\Pi_{\text{peak}}$ 与 $\beta_{\text{HBM}}$ 硬件极限 | IO-Aware Tiling & Online Softmax（FlashAttention 1–4）、Ragged/Paged 统一内核（FlashInfer）、单常驻融合 MoE 内核（FlashMoE）、CUDA Graph / `torch.compile` | **L10**（Efficient Attention）、**L12**（FlashMoE）<br>*MiniEngine M2（PagedAttention & CUDA Graphs）* |
| **Engine-Level（单机引擎层）** | 消除显存碎片扩大 $B_{\max}$、跳过重复 Prefill、混批消除气泡 | Continuous Batching（Orca）、PagedAttention（vLLM）、RadixAttention（SGLang）、Chunked Prefill（Sarathi）、分层 KV 缓存（Strata/CacheGen） | **L03**（Serving Engines）、**L05**（Batching）、**L08**（SGLang 特邀）、**L09**（Context Management）<br>*MiniEngine M1, M2, M3, M4 Track 1* |
| **Cluster-Level（集群与多租户层）** | 聚合多卡 $\beta_{\text{HBM}}$、物理隔离 P/D 干扰、跨节点亲和调度 | TP/PP/SP/EP（FlexFlow/Alpa/Arctic/Helix）、PD 分离（DistServe/Splitwise/Dynamo/Mooncake）、前缀感知路由（Preble）、Agent 程序调度（Autellix/Parrot）、GPU OS 多租户（LithOS/Prism） | **L02**（Parallelism）、**L06**（Disaggregation）、**L14–L15**（Routing & Agents）、**L17–L18**（RL & Multi-tenancy）<br>*MiniEngine M1（TP/DP）, M4 Track 3* |

---

## 六、研讨课实战演练与深度推导（Worked Seminar Exercises）

{% details 研讨题 1：Roofline 交叉点与长上下文解码容量天花板（Llama-3 70B on 4×H100） %}

**问题设定**：在 **4 张 NVIDIA H100 SXM5（80 GB HBM3/卡）** 上以张量并行 $\text{TP}=4$ 部署 BF16 精度的 Llama-3 70B（总参数 $P = 70 \times 10^9$，总权重体积 $2P = 140\text{ GB}$，每卡驻留权重 $35\text{ GB}$；单 Token KV Cache 占用 $C_{\text{KV}} = 320\text{ KB/token}$）。假设每卡预留 $10\text{ GB}$ 给激活值、CUDA Graph 与框架缓冲，则 4 卡可用于存储 KV Cache 的总显存预算为 $M_{\text{KV}} = 4 \times (80 - 35 - 10) = 140\text{ GB}$。已知单卡 H100 BF16 屋脊点 $I^* = 295.2\text{ FLOPs/Byte}$，4 卡总算力 $4 \times 989 = 3{,}956\text{ TFLOPS}$，总 HBM3 带宽 $4 \times 3.35 = 13.4\text{ TB/s}$（暂忽略 TP 通信延迟以求理论硬件上限）。

1. 分别计算平均上下文长度 $S = 1\text{K}$（$1{,}024$ tokens）与 $S = 32\text{K}$（$32{,}768$ tokens）时的**显存容量最大批大小** $B_{\max}$。
2. 利用完整 Decode 算术强度公式，计算两种场景在 $B = B_{\max}$ 时的算术强度 $I_{\text{decode}}(B_{\max}, S)$ 与理论 MFU 上限。
3. 若 TPOT SLO 要求 $T_{\text{TPOT}} \le 25\text{ ms}$，且在 $S = 1\text{K}$ 下运行，此时受 SLO 约束的最大批大小 $B_{\text{SLO}}$ 是多少？对比 $B_{\max}$ 与 $B_{\text{SLO}}$，说明生产系统受限于容量还是延迟？

**完整解析与推导**：

1. **计算显存容量上限 $B_{\max}$**：
   - 当 $S = 1{,}024\text{ tokens}$ 时，单请求 KV Cache 体积为：
     $$V_{\text{KV}}(1\text{K}) = 1{,}024 \times 320\text{ KB} = 327{,}680\text{ KB} = 320\text{ MB} = 0.3125\text{ GB}$$
     （注意以二进制 $1\text{ GB} = 1024^3\text{ B}$ 计算，$140\text{ GB} / 0.3125\text{ GB} = 448$；若按十进制 GB 则约为 $427$，此处取精确二进制换算 $B_{\max}(1\text{K}) = 448$。）
   - 当 $S = 32{,}768\text{ tokens}$ 时，单请求 KV Cache 体积为 $32 \times 0.3125\text{ GB} = 10\text{ GB}$，因此：
     $$B_{\max}(32\text{K}) = \left\lfloor \frac{140\text{ GB}}{10\text{ GB}} \right\rfloor = 14$$

2. **计算对应算术强度与理论 MFU 上限**：
   在 $B = B_{\max}$ 时，KV Cache 恰好占满 $140\text{ GB}$，与模型权重体积 $2P = 140\text{ GB}$ 相等，即分母 $2P + B_{\max} S C_{\text{KV}} = 280\text{ GB}$。
   （注：Llama-3 70B 共有 $n_{\text{layers}}=80,\, d_{\text{model}}=8{,}192$，每层注意力 FLOPs 项 $4 n_{\text{layers}} d_{\text{model}} B S \approx 2.62 \times 10^6 B S$。）
   - 当 $S = 1{,}024,\, B_{\max} = 448$：
     - 线性层 FLOPs $= 2 \times 70 \times 10^9 \times 448 = 6.272 \times 10^{13}\text{ FLOPs}$；
     - 注意力 FLOPs $= 2.62 \times 10^6 \times 448 \times 1{,}024 \approx 1.20 \times 10^{12}\text{ FLOPs}$（不足线性层的 $2\%$）；
     - 算术强度：
       $$I_{\text{decode}}(448, 1\text{K}) = \frac{6.392 \times 10^{13}}{280 \times 1024^3\text{ B}} \approx 212.6\text{ FLOPs/Byte} < 295.2$$
     - 理论 MFU 上限：$\frac{212.6}{295.2} \approx 72.0\%$（已较接近计算受限区）。
   - 当 $S = 32{,}768,\, B_{\max} = 14$：
     - 线性层 FLOPs $= 2 \times 70 \times 10^9 \times 14 = 1.96 \times 10^{12}\text{ FLOPs}$；
     - 注意力 FLOPs $= 2.62 \times 10^6 \times 14 \times 32{,}768 \approx 1.20 \times 10^{12}\text{ FLOPs}$（在 $32\text{K}$ 上下文下，注意力 FLOPs 已不可忽略，占线性层的 $61\%$！）；
     - 算术强度：
       $$I_{\text{decode}}(14, 32\text{K}) = \frac{(1.96 + 1.20) \times 10^{12}}{280 \times 1024^3\text{ B}} \approx 10.5\text{ FLOPs/Byte} \ll 295.2$$
     - 理论 MFU 上限：$\frac{10.5}{295.2} \approx 3.56\%$！即使不计显存上限，令 $B \to \infty$ 的渐近算术强度极限也仅为 $\frac{2P + 4 n_{\text{layers}} d_{\text{model}} S}{S \cdot C_{\text{KV}}} \approx 21\text{ FLOPs/Byte}$（仍不足屋脊点的 $7.2\%$）。

3. **SLO 约束下的最大批大小 $B_{\text{SLO}}$（$S = 1\text{K}$）**：
   因为 $I_{\text{decode}} < I^*$，单步时间由 4 卡聚合 HBM 带宽 $\beta_{\text{total}} = 13.4\text{ TB/s}$ 决定：
   $$T_{\text{step}}(B) \approx \frac{140\text{ GB} + B \times 0.3125\text{ GB}}{13.4\text{ TB/s}} \le 0.025\text{ s}$$
   在 $0.025\text{ s}$ 内 4 卡 HBM 最多可搬运的总字节数为 $13.4\text{ TB/s} \times 0.025\text{ s} = 335\text{ GB}$（二进制约 $312\text{ GiB}$）。扣除权重 $140\text{ GiB}$ 后，留给 KV 读取的预算为 $172\text{ GiB}$，对应：
   $$B_{\text{SLO}} = \left\lfloor \frac{172\text{ GiB}}{0.3125\text{ GiB}} \right\rfloor = 550$$
   此时 $B_{\max}(448) < B_{\text{SLO}}(550)$，说明在 $S=1\text{K}$、4×H100 且不计 TP 通信下，**系统先撞上显存容量墙（PagedAttention / KV 压缩优先）**；而若将 $\text{SLO}_{\text{TPOT}}$ 收紧至 $15\text{ ms}$（带宽预算仅 $187\text{ GiB}$，扣权重剩 $47\text{ GiB} \Rightarrow B_{\text{SLO}} = 150$），系统则转为**先撞上 HBM 带宽墙（需依靠 FP8 权重量化、投机解码或更大 TP/PD 分离突破）**。

{% enddetails %}

{% details 研讨题 2：Clockwork 确定性准入控制为何在 `--randomness 0.5` 自回归负载下失效？ %}

**问题设定**：在 `CS349D-miniengine` 的默认压测指令 `python -m benchmark.bench_serving --input-len 1024 --output-len 512 --randomness 0.5` 中，每个请求的输入长度 $L_{\text{in}} \sim \text{Uniform}[512, 1024]$，输出长度 $L_{\text{out}} \sim \text{Uniform}[256, 512]$。

1. 假设采用传统**请求级静态批处理（Request-Level Batching）**，批大小 $B = 16$，整批必须等待批内最长请求输出完 `EOS` 后才能一并退出并接纳下一批。推导批内无效计算与显存滞留气泡比例（Bubble Ratio），并解释为何这会导致 p99 TTFT 恶化。
2. 解释为何 Clockwork 的“集中式控制器 + 离线静态计时 $T_{\text{exec}}(m, b)$”范式无法直接部署到该负载上，并指出 Clockwork 的哪一项核心思想仍然被现代 LLM 系统（如 Mooncake）保留了下来。

**完整解析与推导**：

1. **静态批处理的顺序统计量气泡推导**：
   设批内 $B$ 个独立请求的输出长度 $L_1, \dots, L_B \stackrel{\text{i.i.d.}}{\sim} \text{Uniform}[a, b]$，其中 $a = 256,\, b = 512$。整批结束前需要推进的解码总步数为最大值顺序统计量 $L_{\max} = \max_{1 \le i \le B} L_i$。
   对于连续均匀分布 $U[a, b]$，其最大值的期望为：
   $$\mathbb{E}[L_{\max}] = a + (b - a)\frac{B}{B + 1}$$
   代入 $a = 256,\, b = 512,\, B = 16$：
   $$\mathbb{E}[L_{\max}] = 256 + 256 \times \frac{16}{17} \approx 256 + 240.9 = 496.9\text{ 步}$$
   而批内每个请求实际需要的有效解码步数均值仅为：
   $$\mathbb{E}[L_i] = \frac{256 + 512}{2} = 384\text{ 步}$$
   因此，静态批处理中用于空等已完成请求的**平均算力与批槽位浪费比例（Bubble Ratio）**为：
   $$\eta_{\text{waste}} = 1 - \frac{\mathbb{E}[L_i]}{\mathbb{E}[L_{\max}]} = 1 - \frac{384}{496.9} \approx 22.7\%$$
   不仅如此，在长达近 500 步的解码期间，早已输出 `EOS` 的请求继续锁死 KV 显存槽位，而新到达的请求全部被挡在批外等待整批结束，造成严重的**队头阻塞（Head-of-Line Blocking）**，直接推高 **p99 TTFT**。
2. **Clockwork 失效根源与思想传承**：
   - **为何失效**：Clockwork 的集中式控制器之所以能精确判定 $t_{\text{finish}} = \max(t_{\text{now}}, t_{\text{avail}}) + T_{\text{load}} + T_{\text{exec}}(m, b) \le D_r$，前提是单次推理的计算量在启动前完全确定。而在 LLM 中，输出长度 $L_i$ 是依赖每一步采样概率动态决定的随机变量，直到采样出 `EOS` 前不可知，导致 $T_{\text{exec}}(m, b)$ 方差巨大（不再是微秒级窄边界），静态显存槽位也无法兼顾动态增长的 KV Cache。因此必须演化出 **Orca 迭代级连续批处理（L05）** 与 **PagedAttention（L03）**。
   - **保留的思想基因**：Clockwork 的**基于预测的早期准入拒绝（Proactive Early Rejection）**被 **Mooncake（L09）** 直接继承——当调度器结合当前队列深度与前缀缓存命中情况预测新请求注定违约 TTFT SLO 时，在接入前即早期拒收，保护在跑请求的尾延迟与系统有效 Goodput。

{% enddetails %}

{% details 研讨题 3：Keshav Pass 2/3 审稿实战——解剖一篇声称“吞吐提升 4.2×”的推理系统论文 %}

**问题设定**：假设你在 CS349D 研讨课中担任主讲，拿到一篇投向顶会的系统论文 *FastServeX*。论文摘要与核心实验声称：
> “我们提出了一种全新的自适应静态批处理与轻量级 KV 剪枝框架 *FastServeX*。在 1 张 A100（40 GB）上运行 Llama-2 7B，面对固定输入 512 tokens、固定输出 128 tokens 的合成数据集，*FastServeX* 相比原生 HuggingFace `transformers` 基线取得了 **$4.2\times$ 的生成吞吐提升**，同时在 WikiText-2 困惑度上仅上升 0.3。”

请运用 **Keshav Five Cs** 与 **AI 推理系统 5 项硬核审视准则**，指出该论文在 *Context*、*Correctness* 与 *Clarity/Ablation* 上至少 **4 个致命漏洞**，并说明如何在 Pass 3 中设计公平的反驳实验。

**完整解析与审稿意见**：

1. **基线选择与代际不对齐（违反 Context & Baseline Fairness）**：
   将系统论文的对比基线设为未经推理引擎优化的原生 HuggingFace `transformers.generate()`（无 Continuous Batching、无 PagedAttention、无 FlashInfer/CUDA Graphs），等同于“和零优化玩具基线对比”。在当前学术标准下，必须对比同等开启全部标准优化的 **vLLM / SGLang / TensorRT-LLM**；否则所谓 $4.2\times$ 提升可能完全来自于最基础的批处理与 FlashAttention，而非作者宣称的新调度器。
2. **工作负载退化与掩盖系统真实痛点（违反 Correctness — Workload Representativeness）**：
   采用**全定长（512 in / 128 out）合成负载**刻意抹平了真实生产流量（如 WildChat / ShareGPT）的变长重尾特性。定长负载使“自适应静态批处理”批内所有请求同步结束，完全掩盖了静态批处理在变长负载下 $20\%\text{–}40\%$ 的计算气泡与严重 HoL 阻塞；同时 $512+128$ 的短上下文也无法检验 KV 剪枝与显存管理在长上下文下的压力。
3. **只报 Raw Throughput、隐匿尾延迟与 Goodput（违反 Correctness — Tail Latency & SLO）**：
   仅汇报离线总吞吐（tokens/s）而不汇报 **p99 TTFT**、**p99 TPOT** 以及不同请求到达率下的 **SLO Goodput**。在内存带宽受限的 Decode 阶段，任何引擎只要强行攒大 Batch Size 都能推高原始吞吐，但这通常会击穿交互式服务的延迟 SLO。
4. **数值质量评估严重失真与消融缺失（违反 Clarity & Ablation Validity）**：
   - **评价指标失效**：仅用 WikiText-2 困惑度（Perplexity）掩盖 KV 剪枝对实际能力的破坏——多项研究表明，KV 驱逐/剪枝往往在困惑度几乎不变的情况下，导致长上下文精准检索（Needle-in-a-Haystack）与多步数学/代码推理（**GSM8K / MMLU / LiveCodeBench**）准确率断崖下跌。
   - **耦合消融缺失**：论文同时引入“自适应批处理”与“KV 剪枝”两个独立机制却未做逐项消融实验，无法分辨 $4.2\times$ 收益究竟来自扩大了 Batch 还是剪枝减少了访存。

**Pass 3 公平复现方案**：在 `CS349D-MiniEngine` 或 SGLang/vLLM 上锁定同一 A100/H100 硬件，以开启 Continuous Batching + PagedAttention 的引擎作为基线；切换为 `--randomness 0.5`（乃至真实 WildChat Trace）与长上下文（8K–32K）负载；绘制 **Throughput vs p99 TTFT / p99 TPOT 帕累托曲线**与 **Goodput 随并发度变化曲线**；并运行 `bench_accuracy.py`（GSM8K/MMLU + 长文本检索）做严格逐项消融。

{% enddetails %}

<div class="takeaway" markdown="1">
<strong>本章核心带走（Key Takeaway）</strong>：AI 推理基础设施的一切复杂性，源于自回归生成同时打破了传统 DNN 服务（Clockwork）的两项基石——**步数静态确定性**与**请求无状态性**。学习本课程的正确姿势，是用 **Keshav 三遍法**穿透论文包装直击物理约束，用 **Roofline 算术强度与 Goodput 方程**统摄模型、算子、引擎与集群四层技术演进。在下一章 **Lecture 02：分布式推理并行** 中，我们将把单卡 Roofline 扩展至多卡互联拓扑，剖析 TP、PP、SP 与动态切换并行（Arctic）的延迟-吞吐帕累托前沿。
</div>
