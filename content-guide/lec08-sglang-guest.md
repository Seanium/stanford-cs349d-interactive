本讲对应 Stanford CS349D（Spring 2026）**Lecture 08 特邀工业界报告**（2026 年 4 月 22 日），主讲人为 SGLang 核心作者、**RadixArk** 创始人 **Ying Sheng**。全讲复盘 `sgl-project/sglang` 从学术原型（NeurIPS 2024，`arXiv:2312.07104`）演进为大规模生产级推理基础设施与企业集群编排栈（RadixArk）的关键工程跨越，承接课程前半程的单机并行、分页显存、连续批处理、PD 分离与投机解码（[L02](../lec02-parallelism/)、[L03](../lec03-serving-engines/)、[L05](../lec05-batching/)、[L06](../lec06-disaggregation/)、[L07](../lec07-speculative-decoding/)），并直连后半程的上下文分层存储、高效注意力内核、大规模 MoE、分布式路由、RL Rollout 底座与多租户隔离（[L09](../lec09-context-management/)–[L18](../lec18-multitenancy/)）及 **CS349D-MiniEngine** 全部四大里程碑（[M1](../milestone1-batching/)–[M4](../milestone4-advanced/)）。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">Part 1–2 · 零开销重叠调度器</div>
    <p>量化 1 ms Python 控制面同步气泡，拆解 1-Step Ahead 前瞻调度、<code>Future</code> GPU 原位解析与 <code>&lt;EOS&gt;</code> 回滚语义。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">Part 3 · sgl-router 倾斜保护</div>
    <p>以 Rust 软状态近似基数树 + 双阈值边界 $\theta$，精确推导前缀亲和与热点排队延迟的 TTFT 拐点。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">Part 4 · FlashInfer / TBO / XGrammar</div>
    <p>完整展开 Cascade Attention、DeepSeek MLA 矩阵吸收、DP+EP 双微批重叠（TBO）及 XGrammar PDA 位掩码缓存。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">Part 5–6 · RadixArk 与系统实战</div>
    <p>借交互实验探索 HiCache 与前缀优先 PD 分离，横向对比三大主流引擎哲学，并完成 4 道生产架构定量推导。</p>
  </div>
</div>

---

## <span class="step-badge">Part 1</span> 从学术原型到生产基础设施：四次瓶颈迁移

### 1.1 为什么学术原型会在高并发生产集群上失效？

在 [Lecture 03](../lec03-serving-engines/) 讨论的原始 SGLang 论文中，系统核心聚焦于“前端结构化语言模型程序（LMP）DSL + 后端单机 RadixAttention + Compressed FSM 跳跃解码”的软硬件协同。但在大规模在线推理集群中，随着硬件迭代与模型结构演进，系统的主瓶颈发生了四次根本迁移：

1. **硬件算力跃迁暴露控制面气泡**：随着 H100/H200/B200 普及、FP8/FP4 量化落地以及 CUDA Graph 全面启用，单步 Decode 的 GPU 纯执行时间被压低至 **$2\text{–}5\text{ ms}$**（极端低延迟或投机解码场景甚至低至 $1.5\text{ ms}$）。此时，原本不起眼的 Python 调度循环、基数树检索、张量元数据组装与采样同步阻塞（合计约 $1\text{ ms}$），会直接吞掉端到端时延的 **15%–40%**。
2. **多副本集群中的前缀局部性与负载倾斜矛盾**：单机 RadixTree 可最大化单实例的 KV Cache 命中率；但扩展到数十乃至数百个 Worker 实例后，传统轮询（Round-Robin）会反复重算同一前缀导致全局有效缓存萎缩为 $1/N$，而纯粹的贪婪前缀哈希路由又会在热点系统提示词或热门 Agent 流量下引发严重的**热点节点倾斜**（Hot-Node Skew）。
3. **前沿模型架构范式转移**：以 **DeepSeek-V3 / DeepSeek-R1**（671B 总参数、37B 激活参数、$L = 61$ 层、MLA 多头潜在注意力 + 256 个路由专家与 1 个共享专家）为代表的新一代架构，使传统纯张量并行（TP=8 / TP=16）遭遇 MLA 共享潜向量 KV 冗余复制与 AllReduce 带宽墙的双重制约，迫使运行时重构为 **DP Attention + 大规模专家并行（EP）+ 跨节点计算通信重叠**。
4. **超大词表与异步调度下的结构化约束重构**：真实 Agent 工具调用要求严格递归 JSON Schema 输出。早期正则 FSM 无法原生表达上下文无关文法（CFG），面对 $|V| = 128\text{K}\text{–}152\text{K}$ 超大词表时冷编译与逐 Token 掩码延迟高昂；而 Compressed FSM 的 Jump-Forward 静态跳转会打乱连续批处理步进一致性，与 CUDA Graph 及异步重叠调度产生结构性冲突。

### 1.2 学术原型 vs. 生产级基础设施演进对照

围绕上述四类瓶颈，`sgl-project/sglang` 开源社区与 **RadixArk** 自底向上重写了整套运行时栈：

| 演进维度 | 学术原型期（SGLang v0.1 / NeurIPS 2024） | 生产级基础设施期（`sgl-project/sglang` & RadixArk） | 解决的核心生产瓶颈 |
| :--- | :--- | :--- | :--- |
| **调度器执行模型** | 同步 Python 调度：CPU 组批 $\to$ GPU 前向 $\to$ D2H 同步等待 $\to$ 下一轮 | **零开销 CPU 重叠调度**（1-Step Ahead Overlap）：`Future` 占位符 + GPU 端原位解析 | 消除高 TPS 下 15%–40% 的 CPU 控制面空转气泡 |
| **集群路由与扩展** | 单机 / 简单轮询，缺乏全局 KV 前缀感知 | **`sgl-router`**（Rust 实现）：全局近似基数树 + 负载失衡边界 $\theta$ 倾斜保护 | 兼顾多副本前缀缓存高命中率与热点流量负载均衡 |
| **注意力与预填充** | 基础 Triton PagedAttention 内核，常规全量 Prefill | **FlashInfer 统一后端**（BSR / Cascade Attention）+ **Chunked Prefill** + **MLA 矩阵吸收** | 降低间接入访存开销，封顶激活峰值并消除 Decode 卡顿 |
| **MoE 与分布式并行** | 静态 TP / 常规流水线并行 | **DP Attention + 大规模 EP** + **DeepEP Two-Batch Overlap**（TBO） | 消除 MLA KV 冗余复制，用双微批流水掩盖跨节点 All-to-All |
| **结构化约束解码** | 正则 FSM + Compressed FSM 跳跃解码 | **XGrammar**：下推自动机（PDA）支持 CFG + 上下文无关掩码缓存（$<40\,\mu\text{s}$/步） | 原生支持递归 JSON Schema，兼容 CUDA Graph 与异步调度 |
| **存储层级与集群形态** | 单机 HBM RadixTree | **HiCache**（HBM $\to$ DRAM $\to$ NVMe）+ **前缀优先 PD 分离** + 企业多集群编排 | 突破单卡 HBM 容量上限，解耦 TTFT 与 TPOT 资源需求 |

### 1.3 与 CS349D-MiniEngine 四大官方里程碑的工程映射

对照课程官网（`course_index.html`）的 **Mini Serving Engine** 渐进式实验路径，本讲讨论的生产技术正是四个教学里程碑在工业集群上的直接延伸：

| MiniEngine 里程碑 | 教学实现核心机制 | SGLang / RadixArk 生产级演进对应 |
| :--- | :--- | :--- |
| [Milestone 1](../milestone1-batching/) | DP/TP 基础与 Iteration-Level Continuous Batching | Zero-Overhead 1-Step Ahead 重叠调度器（消除同步循环气泡） |
| [Milestone 2](../milestone2-paged-kv/) | 静态 Paged KV 池（`SCRATCH_PAGE = 0`）+ CUDA Graph | `Future` 句柄 + GPU 原位解析（将静态地址不变性延伸至步间数据流） |
| [Milestone 3](../milestone3-chunked-radix/) | `chunked_prefill_size`、单机 `radix_cache.py` 与 Retraction | FlashInfer Cascade Attention + Rust `sgl-router` 跨副本近似基数树 |
| [Milestone 4](../milestone4-advanced/) | 分层上下文缓存、投机解码或 PD 分离三选一 | RadixArk HiCache（HBM/DRAM/NVMe）+ 前缀优先 PD 分离 + RL Rollout 协同 |

---

## <span class="step-badge">Part 2</span> 零开销 CPU 重叠调度器：1-Step Ahead 与 `Future` 解析

### 2.1 同步调度气泡的精确时间账本与收益推导

在朴素的同步推理主循环（Synchronous Scheduler Loop）中，每一轮 Decode 迭代必须严格串行经历四个阶段：

1. **CPU 调度与显存池管理**（$0.4\text{–}1.2\text{ ms}$）：扫描等待队列、执行 `RadixCache` 最长前缀匹配与锁页、在 `KVMemoryPool` 中为活跃请求分配物理 KV 页、组装 `req_to_token_pool` 与 `out_cache_loc` 索引张量。
2. **元数据 H2D 拷贝与内核发射**（$0.2\text{–}0.5\text{ ms}$）：将批处理元数据从 Host 拷贝至 Device，配置 FlashInfer / CUDA Graph 输入并提交 Kernel。
3. **GPU 前向与采样执行**（$2.0\text{–}5.0\text{ ms}$）：在 GPU 流上执行全部 Transformer 层计算与 Sampling Kernel。
4. **同步阻塞与结果回收**（$0.3\text{–}0.8\text{ ms}$）：CPU 调用显式或隐式 `cudaStreamSynchronize`（如 `.cpu()` / `.tolist()` 读取 `next_token_ids`），判定 `<EOS>` / `stop_str` 终止条件、更新请求状态、触发 Detokenizer 并经 ZMQ 推送流式响应。

由于第 4 步存在硬同步屏障，GPU 在第 1、2 步与第 4 步的大部分时间内完全空转（CPU Bubble）。

<div class="formula-card">

<div class="box-label">公式推导 1 · 同步气泡占比、1-Step Ahead 净吞吐增益与末步过调度上界</div>

设单步 GPU 纯计算时间为 $T_{\text{gpu}}$，CPU 控制面单步总开销为 $T_{\text{cpu}}$，GPU 端原位解析微内核耗时为 $T_{\text{resolve}}$（实测仅 $10\text{–}20\,\mu\text{s}$，相对 $T_{\text{gpu}}$ 可忽略），并发批大小为 $B$。

**1. 传统同步调度周期与 GPU 利用率**

$$T_{\text{sync}} = T_{\text{gpu}} + T_{\text{cpu}}, \qquad U_{\text{sync}} = \frac{T_{\text{gpu}}}{T_{\text{gpu}} + T_{\text{cpu}}}, \qquad r_{\text{bubble}} = 1 - U_{\text{sync}} = \frac{T_{\text{cpu}}}{T_{\text{gpu}} + T_{\text{cpu}}}$$

**2. 1-Step Ahead 重叠调度周期与理论吞吐增益**

将第 $t+1$ 步的 CPU 调度与第 $t$ 步的 GPU 执行并行重叠后，稳态单步周期由二者较大值决定：

$$T_{\text{overlap}} = \max\!\big(T_{\text{gpu}} + T_{\text{resolve}},\; T_{\text{cpu}}\big) \approx \max(T_{\text{gpu}},\, T_{\text{cpu}})$$

由此导出单步周期缩短带来的原始吞吐增益 $G_{\text{raw}}$：

$$G_{\text{raw}} = \frac{B / T_{\text{overlap}}}{B / T_{\text{sync}}} - 1 = \frac{T_{\text{gpu}} + T_{\text{cpu}}}{\max(T_{\text{gpu}},\, T_{\text{cpu}})} - 1 = \min\!\left(\frac{T_{\text{cpu}}}{T_{\text{gpu}}},\; \frac{T_{\text{gpu}}}{T_{\text{cpu}}}\right)$$

代入 H100/B200 典型数值（FP8 8B–70B，启用 CUDA Graph + FlashInfer）：
- 当 $T_{\text{gpu}} = 2.5\text{ ms},\; T_{\text{cpu}} = 1.0\text{ ms}$：$T_{\text{sync}} = 3.5\text{ ms}$，$U_{\text{sync}} = \frac{2.5}{3.5} = \mathbf{71.4\%}$（空转气泡 **$28.6\%$**）；重叠后 $T_{\text{overlap}} = 2.5\text{ ms}$，净吞吐提升 $\frac{1.0}{2.5} = \mathbf{+40.0\%}$。
- 当硬件升级至 B200 或启用投机解码使 $T_{\text{gpu}} = 1.5\text{ ms},\; T_{\text{cpu}} = 1.0\text{ ms}$：同步气泡飙升至 $\frac{1.0}{2.5} = \mathbf{40.0\%}$，重叠后净吞吐提升高达 $\frac{1.0}{1.5} = \mathbf{+66.7\%}$。

**3. 末步 1-Token 过调度代价与净有效吞吐系数**

由于 CPU 提前 1 步乐观调度，每条平均输出长度为 $\bar{L}_{\text{out}}$ 个 Token 的请求在命中 `<EOS>` 后，总会多消耗 $1$ 个无效 Decode 槽位（直到下一步延迟检查才回收）。该过调度在总生成槽位中的占比上界为：

$$W_{\text{eos}} = \frac{1}{\bar{L}_{\text{out}} + 1}$$

扣除该无效槽位后，1-Step Ahead 相对同步调度的**净有效吞吐倍率**为：

$$\eta_{\text{net}} = \frac{T_{\text{sync}}}{T_{\text{overlap}}} \cdot \frac{\bar{L}_{\text{out}}}{\bar{L}_{\text{out}} + 1}$$

当 $\bar{L}_{\text{out}} = 200$ 时，$W_{\text{eos}} = \frac{1}{201} \approx \mathbf{0.50\%}$；即便在短回复 $\bar{L}_{\text{out}} = 50$ 时，$W_{\text{eos}} \approx 1.96\%$，远小于消除同步气泡带来的 $40\%\text{–}66\%$ 收益。只要满足 $\frac{T_{\text{cpu}}}{T_{\text{gpu}}} > \frac{1}{\bar{L}_{\text{out}}}$（几乎对所有真实在线负载恒成立），1-Step Ahead 必然获得严格正收益。

</div>

### 2.2 同步模式 vs. 1-Step Ahead Overlap 执行时间线

```text
[A] 传统同步调度器（每步存在显式 cudaStreamSynchronize 屏障，GPU 出现 25%–40% 气泡）
========================================================================================
CPU Thread : [Sched t] -> [Launch t] ......阻塞等待 D2H...... [Post t][Sched t+1] -> [Launch t+1]
GPU Stream :             [=== GPU Step t (2.5ms) ===]          (IDLE 1.0ms)       [=== GPU Step t+1 ===]
                                                     ^-- CPU Bubble --^

[B] SGLang Zero-Overhead 1-Step Ahead Overlap（CPU t+1 与 GPU t 严格并行）
========================================================================================
CPU Thread : [Sched t][Launch t] -> [Sched t+1 (Future IDs)][Launch t+1] -> [Post t (Async)][Sched t+2]
GPU Stream :            [======= GPU Step t =======] [Resolve][====== GPU Step t+1 ======] [Resolve]...
Copy Stream:                                        [Async D2H t]                         [Async D2H t+1]
                                                    ^-- 零等待！GPU Compute Stream 100% 背靠背执行 --^
```

### 2.3 四大核心工程原语拆解

要让 `[Sched t+1]` 在 GPU 第 $t$ 步尚未产出真实 `next_token_ids` 时就完成组批并发射 CUDA Graph，SGLang 用四项底层机制闭环了全部数据与控制依赖：

1. **输入依赖解耦：`Future` 占位符与 GPU 原位解析**
   - CPU 构造第 $t+1$ 步 `ForwardBatch` 时，对仍在飞的活跃请求不调用 `.cpu()` 阻塞读取，而是在 `input_ids` 对应位置写入指向 **`Future` 缓冲区槽位**的静态偏移映射 `future_indices`。
   - GPU Stream 按 FIFO 顺序执行完第 $t$ 步后，紧贴第 $t+1$ 步 Embedding / CUDA Graph 启动前（或作为 Graph 首节点）执行极轻量 CUDA Kernel `resolve_last_batch_result`（仅 $10\text{–}20\,\mu\text{s}$）：直接从第 $t$ 步采样结果仍驻留的 HBM 张量中按 `future_indices` 读出真实 Token ID，原地覆盖写入第 $t+1$ 步的 `input_ids` 静态缓冲区——**全程零 PCIe 往返、零 Python 唤醒**。
2. **静态 KV 池指针与前瞻预分配**
   - `[Sched t+1]` 乐观假设第 $t$ 步中所有 Decode 请求均未结束，提前在 `KVMemoryPool` 中为每个请求预分配下一个物理槽位 `out_cache_loc` 并写入 `page_table` 张量。
   - 为维持 CUDA Graph 捕获地址恒定，`KVMemoryPool` 基底地址与 `req_to_token_pool` 指针严格不变，批内空余填充槽位统一指向哑页 `SCRATCH_PAGE = 0`。
3. **独立 Copy Stream 异步 D2H 与延迟状态提交**
   - 第 $t$ 步采样结果由低优先级独立 Copy Stream 触发非阻塞 `D2H` 拷贝并打点 `cudaEventRecord`。
   - CPU 发射完第 $t+1$ 步 Kernel 后，再轮询第 $t$ 步对应的 Event。由于此时第 $t$ 步在 GPU 上通常早已完成，事件同步延迟趋近于 $0\,\mu\text{s}$，随后异步执行 `<EOS>` / `stop_str` 判定、Detokenization 与 ZMQ 流式推送。
4. **终止回滚与约束状态一致性（Rollback Semantics）**
   - 若异步检查发现请求 $R$ 在第 $t$ 步实际采样出 `<EOS>` 或触及 `max_new_tokens`，尽管第 $t+1$ 步已为 $R$ 多执行 1 步并预占 1 个 KV 槽位，调度器立即执行确定性清理：
     - **输出隔离**：丢弃 $R$ 第 $t+1$ 步的幻觉输出 Token，不向客户端发送；
     - **缓存一致性**：仅将截至第 $t$ 步（不含第 $t+1$ 步）的有效 Token 序列插入 `RadixCache` 持久化；
     - **显存回收**：在第 $t+2$ 步调度前将 $R$ 全部在飞页的引用计数 `dec_lock_ref` 归零，并将多分配的 1 个 KV 槽位安全归还 `KVMemoryPool`。
   - 当与 Chunked Prefill、`RadixCache` 驱逐或 XGrammar 掩码协同工作时，调度器严格追踪两步之间的引用计数增量，并将分词（Tokenizer）剥离至独立前端子进程、将 XGrammar 掩码计算移至后台线程池，确保 $T_{\text{cpu}}$ 始终被压制在 $T_{\text{gpu}}$ 以下。

<div class="takeaway">

**系统抽象对照（从空间静态化到时间静态化）**：在 CS349D-MiniEngine [Milestone 2](../milestone2-paged-kv/) 中，`SCRATCH_PAGE = 0` 通过固定张量显存地址解决了 CUDA Graph 的**空间静态性**约束；而生产版 SGLang 的 Zero-Overhead 调度器将这一哲学推向**时间维度**——把步间数据依赖（Token ID、采样状态、KV 写入槽位）完全闭环在 GPU HBM 内部流上，将 Python 进程降格为纯粹的超前命令供料器。

</div>

---

## <span class="step-badge">Part 3</span> `sgl-router` 倾斜保护数学：前缀亲和 vs. 负载边界 $\theta$

当推理集群横向扩展至 $N$ 个独立 SGLang Worker 实例时，前端网关面临单机时代不存在的核心博弈：**应当把新请求发往持有最长共享 KV 前缀的 Worker（节省 Prefill 算力），还是发往当前队列最短的 Worker（压低排队等待延迟）？**

### 3.1 传统分布式路由策略在前缀缓存时代的双重失灵

设集群包含 $N = 16$ 个启用 RadixAttention 的 Worker 实例：

- **负载均衡优先策略**（Round-Robin / Random / Least-Connections）：将共享同一套 32K 系统提示词或仓库上下文的请求均匀打散到 16 台机器。每台机器都不得不从头执行一次 $O(L^2)$ Prefill，全集群有效前缀缓存容量退化为单机的 $1/N$，算力大量消耗在重复计算上。
- **纯前缀亲和策略**（Consistent Hashing / Greedy Longest-Prefix）：永远将请求发往匹配前缀最长的 Worker。在真实企业流量中（例如 80% 流量来自同一热门 Coding Agent 或共享同一知识库前缀），请求会集中涌向持有该前缀的少数节点，导致热点节点排队延迟与 TPOT 飙升至数秒，而其余 $N-1$ 个节点 GPU 长期闲置，形成严重的**热点节点倾斜**（Hot-Node Skew）。

### 3.2 Rust 软状态近似基数树与双阈值倾斜保护协议

SGLang 生产集群采用高性能 **Rust** 编写的 **`sgl-router`**，在网关内存中维护一棵跨所有 $N$ 个 Worker 的**近似全局基数树**（Approximate Global Radix Tree），节点标注哪些 Worker 副本大概率缓存了该前缀路径，并将前缀检索延迟压低至微秒级。

<div class="intuition-box">

<div class="box-label">分布式系统原则 · 为什么网关必须采用“软状态近似树”而非精确同步？</div>

若 64 个 Worker 每次在本地 HBM 执行单页 LRU 驱逐或树边分裂时都通过 gRPC 向中央路由器强同步，路由器的状态同步流量与锁竞争开销会随节点数与 TPS 剧烈膨胀，反而把网关变成全集群性能瓶颈。`sgl-router` 遵循分布式系统的**软状态**（Soft-State）设计：路由器仅依据自身发出的历史路由记录在网关侧按近似 LRU / 容量模型演进树结构（辅以极低频心跳校准）。即便网关偶尔高估某节点的缓存命中，最坏后果也仅仅是该请求退化为在目标节点内多算一段后缀，**绝不会引发正确性错误或分布式死锁**。

</div>

设第 $i \in \{1, \dots, N\}$ 个 Worker 当前实时负载（活跃与排队请求数，或待处理 Token 数）为 $L_i$，定义集群极值：

$$L_{\max} = \max_{1 \le j \le N} L_j, \qquad L_{\min} = \min_{1 \le j \le N} L_j$$

`sgl-router` 引入双参数**负载失衡边界**（Skew Threshold）$\theta = (\theta_{\text{rel}},\, \theta_{\text{abs}})$（生产典型值如 `balance_rel_threshold = 1.5`–`2.0`，`balance_abs_threshold = 32`），仅当相对失衡比与绝对积压差同时超限时才触发倾斜保护：

$$\text{IsSkewed}(\mathbf{L}, \theta) \;\Longleftrightarrow\; \left(\frac{L_{\max}}{\max(L_{\min}, 1)} > \theta_{\text{rel}}\right) \;\land\; \big(L_{\max} - L_{\min} > \theta_{\text{abs}}\big)$$

路由决策函数 $\pi(r)$ 随之切换为两种工作区：

$$\pi(r) = \begin{cases} \arg\max_{i \in \{1,\dots,N\}} \Big(h_i(r),\; -L_i\Big), & \text{若 }\neg\,\text{IsSkewed}(\mathbf{L}, \theta) \quad \text{（均衡态：最长匹配前缀优先，平局取最低负载）} \\ \arg\min_{i \in \{1,\dots,N\}} L_i, & \text{若 }\text{IsSkewed}(\mathbf{L}, \theta) \quad \text{（倾斜态：强制切往最空闲节点并登记新前缀副本）} \end{cases}$$

当触发倾斜态时，路由器看似放弃了一次缓存命中，实则在最空闲节点 $i^*$ 上触发了一次**按需热点前缀自动复制**（Automatic Prefix Replication）——一旦 $i^*$ 完成冷 Prefill，后续热点流量便可由多个持有该前缀的副本并行吸收，系统迅速回归均衡态。

### 3.3 倾斜保护拐点的精确 TTFT 代价推导

为什么必须存在临界队列深度，且为什么前缀交叉注意力项在比较中可以精确消去？下面从 Transformer 因果注意力 FLOPs 第一性原理给出严格推导。

<div class="formula-card">

<div class="box-label">公式推导 2 · 热点排队 vs. 冷节点重算的精确 TTFT 拐点与 $\theta_{\text{abs}}$ 标定</div>

设新到达请求 $r$ 的输入由共享前缀（长度 $S_p = S_{\text{prefix}}$）与私有后缀（长度 $S_s = S_{\text{suffix}}$）组成，总长 $S = S_p + S_s$。模型线性参数量为 $P$，层数为 $L$，隐藏维度 $d = H_q d_h$，单卡有效算力为 $F_{\text{eff}}$。

**步骤 1：展开两种路径的精确 Prefill FLOPs**

对于因果自注意力，长度为 $X$ 的序列内部存在 $\frac{X(X+1)}{2} \approx \frac{1}{2} X^2$ 对合法 $(q, k)$ 交互，每对交互在 $QK^T$ 与 $AV$ 各消耗 $2 d$ FLOPs（合计 $4 d$ FLOPs/对），全 $L$ 层注意力共消耗 $2 L d X^2$ FLOPs。

- **路径 A · 路由至过载热点节点 $k$**（完整命中长度为 $S_p$ 的 KV 前缀，排队等待时间为 $W_k$）：
  仅需对 $S_s$ 个后缀 Token 执行线性投影，并令这 $S_s$ 个 Query 同时关注 $S_p$ 个历史缓存 KV 与自身内部的 $\frac{1}{2} S_s^2$ 因果对：

  $$\text{FLOPs}_{\text{hot}} = 2 P S_s + 4 L d \left(S_p S_s + \frac{1}{2} S_s^2\right) = 2 P S_s + 4 L d S_p S_s + 2 L d S_s^2$$

  故热点节点期望首字时间为：

  $$\text{TTFT}_{\text{hot}}(k) = W_k + \frac{\text{FLOPs}_{\text{hot}}}{F_{\text{eff}}}$$

- **路径 B · 路由至空闲冷节点 $m$**（匹配长度 $h_m = 0$，排队等待时间为 $W_m$）：
  必须对整段 $S_p + S_s$ 从头执行线性投影与因果自注意力：

  $$\text{FLOPs}_{\text{cold}} = 2 P (S_p + S_s) + 2 L d (S_p + S_s)^2 = 2 P S_p + 2 P S_s + 2 L d S_p^2 + 4 L d S_p S_s + 2 L d S_s^2$$

  故冷节点期望首字时间为：

  $$\text{TTFT}_{\text{cold}}(m) = W_m + \frac{\text{FLOPs}_{\text{cold}}}{F_{\text{eff}}}$$

**步骤 2：作差消去后缀项与交叉注意力项**

计算 $\text{FLOPs}_{\text{cold}} - \text{FLOPs}_{\text{hot}}$，可见线性后缀项 $2 P S_s$、后缀自注意力项 $2 L d S_s^2$ **以及前缀-后缀交叉注意力项 $4 L d S_p S_s$ 全部精确抵消**：

$$\Delta \text{FLOPs} = \text{FLOPs}_{\text{cold}} - \text{FLOPs}_{\text{hot}} = 2 P S_p + 2 L H_q d_h S_p^2$$

因此，冷节点的额外计算时间严格等于单独预填充共享前缀的耗时 $T_{\text{prefill}}(S_p)$：

$$T_{\text{prefill}}(S_p) = \frac{2 P S_p + 2 L H_q d_h S_p^2}{F_{\text{eff}}}$$

**步骤 3：导出打散拐点与 $\theta_{\text{abs}}$ 标定公式**

放弃缓存命中转而路由至冷节点 $m$ 能严格降低 TTFT，当且仅当 $\text{TTFT}_{\text{hot}}(k) > \text{TTFT}_{\text{cold}}(m)$，即：

$$W_k - W_m > T_{\text{prefill}}(S_p) = \frac{2 P S_p + 2 L H_q d_h S_p^2}{F_{\text{eff}}}$$

若节点每积压 1 个请求带来的平均排队推进延迟为 $\Delta W$（$W_i \approx L_i \Delta W$），则绝对负载差阈值 $\theta_{\text{abs}}$ 的物理最优标定点为：

$$\theta_{\text{abs}}^* \approx \left\lceil \frac{T_{\text{prefill}}(S_p)}{\Delta W} \right\rceil$$

- **为何必须双阈值 $(\theta_{\text{rel}}, \theta_{\text{abs}})$ 协同**：若仅设相对阈值（如 $\theta_{\text{rel}} = 2.0$），低并发下 $L_0 = 3, L_1 = 1$ 即满足 $3/1 > 2.0$，路由器会误把本可零排队命中的请求打散到冷节点，撕裂缓存并推高 TTFT；叠加 $\theta_{\text{abs}}$ 后，仅当排队差足以覆盖 $T_{\text{prefill}}(S_p)$ 时才执行副本扩展。

</div>

与 [Lecture 14](../lec14-routing-balancing/) 的 **Preble**（通过精细化 E2 负载代价函数做集群前缀协同调度）相比，`sgl-router` 刻意用极简的 Rust 近似基数树 + 双阈值状态机换取了微秒级网关开销与零后端锁协调，是典型的低延迟生产权衡。

---

## <span class="step-badge">Part 4</span> 生产算子与前沿架构栈：FlashInfer、DeepSeek TBO 与 XGrammar

### 4.1 FlashInfer 统一注意力后端、Cascade Attention 与 Chunked Prefill

早期推理引擎各自维护多套手工 CUDA/Triton 内核，面对 Paged KV、变长 Ragged Prefill、GQA/MQA、FP8 KV 量化以及 Ampere/Hopper/Blackwell 跨代际架构时维护成本极高。生产版 SGLang 全面采用 **FlashInfer**（[Lecture 10](../lec10-efficient-attention/) 核心论文，`arXiv:2501.01005`）作为统一高性能注意力引擎：

- **Block-Sparse（BSR）统一抽象与负载均衡调度**：将变长 Ragged Prefill 与离散 Paged KV 统一表达为块稀疏矩阵，在主机/设备侧预规划均衡的 Tile 任务表，消除长短序列混批在 GPU SM 之间的尾延迟倾斜，并通过 JIT 编译为不同头维度与量化格式生成特化内核。
- **Cascade Attention（级联共享前缀注意力）**：在多请求共享长系统提示词（如并行采样 $n$ 条分支、GRPO $G$ 条轨迹或批量评估）的 Decode 批中，朴素 PagedAttention 会让批内 $B$ 个 Query 各自重复从 HBM 读取相同的共享前缀 KV 页（每层读取量 $B \cdot S_p \cdot c_{\text{layer}}$）。Cascade Attention 将 KV 树拆分为**共享前缀层**与**私有后缀层**：
  1. 在共享前缀层，将 $B$ 个 Query 聚合成矩阵块，仅从 HBM 加载 **1 份**共享前缀 KV Tile 至 SRAM 执行 GEMM 风格计算，使共享前缀上的 HBM 带宽消耗降低至 $1/B$、算术强度提升最高 $B\times$，产出局部输出与在线 Softmax 统计量 $(o_i^{(p)}, m_i^{(p)}, \ell_i^{(p)})$；
  2. 在私有后缀层，各请求独立读取各自私有后缀 KV，产出 $(o_i^{(s)}, m_i^{(s)}, \ell_i^{(s)})$；
  3. 通过精确的**在线 Softmax 状态归约**无损合并两级结果：

  $$m_i = \max\!\big(m_i^{(p)},\, m_i^{(s)}\big), \qquad o_i = \frac{e^{m_i^{(p)} - m_i}\,\ell_i^{(p)}\,o_i^{(p)} + e^{m_i^{(s)} - m_i}\,\ell_i^{(s)}\,o_i^{(s)}}{e^{m_i^{(p)} - m_i}\,\ell_i^{(p)} + e^{m_i^{(s)} - m_i}\,\ell_i^{(s)}}$$

- **Chunked Prefill 混批集成**：配合 Sarathi-Serve 风格的 `chunked_prefill_size`（[Lecture 06](../lec06-disaggregation/) 与 [Milestone 3](../milestone3-chunked-radix/)），将超长 Prompt 切分为固定 Token 预算的分块，允许正在 Decode 的请求以极低边际成本“搭便车（Piggyback）”混批执行，既封顶中间激活峰值防止 OOM，又消除了长 Prefill 引发的数百毫秒 Decode 卡顿（Generation Stall）。

点击下方交互图谱中的四个标签，重点对比 **FlashInfer**（SGLang/vLLM 生产统一推理后端）与 **FlashAttention-4**（Blackwell 非对称硬件微架构特化）、**DeepSeek-V3.2 DSA**（长上下文稀疏索引）及 **Marconi**（混合 SSM/Attention 状态缓存）各自解决的系统层次差异：

<div class="interactive-widget" data-widget="cs349d-attn-matrix"></div>

### 4.2 DeepSeek-V3/R1 架构适配：MLA 矩阵吸收、DP Attention + EP 与 TBO

2025 年初发布的 **DeepSeek-V3**（671B 总参数、37B 激活参数、$L = 61$ 层、$H_q = 128$ 头、256 个路由专家每次激活 Top-$k = 8$ + 1 个共享专家）与 **DeepSeek-R1**，凭借 **MLA**（Multi-head Latent Attention）与超高稀疏度 MoE 重塑了推理引擎架构。SGLang 确立了开源界标杆级的 DeepSeek 生产部署栈，依托三大支柱：

#### 支柱 1：MLA 低秩 KV 压缩与 Decode 权重吸收（Weight Absorption）

<div class="formula-card">

<div class="box-label">公式推导 3 · MLA 显存缩减量级与线性代数权重吸收证明</div>

**1. 单 Token KV 显存体积对比**

常规 GQA 每层必须缓存 $H_{\text{kv}}$ 个 Key 头与 Value 头（共 $2 H_{\text{kv}} d_h$ 元素）；而 DeepSeek-V3 MLA 将每层历史键值联合压缩为单个低秩潜向量 $c_t^{KV} \in \mathbb{R}^{d_c}$（$d_c = 512$）加上一个共享的解耦 RoPE Key $k_t^R \in \mathbb{R}^{d_r}$（$d_r = 64$），每层单 Token 仅存 $d_c + d_r = 576$ 个数值。在 $L = 61$ 层下：

- **MLA（FP8，$1\text{ B}$）**：$61 \times 576 \times 1\text{ B} = 35{,}136\text{ B} \approx \mathbf{34.3\text{ KB/token}}$（叠加微块缩放因子约 $35\text{ KB/token}$）；
- **MLA（BF16，$2\text{ B}$）**：$61 \times 576 \times 2\text{ B} = 70{,}272\text{ B} \approx \mathbf{68.6\text{ KB/token}}$；
- **同深度 GQA**（$H_{\text{kv}} = 8, d_h = 128$, BF16）：$61 \times 2 \times 8 \times 128 \times 2\text{ B} = 249{,}856\text{ B} = \mathbf{244.0\text{ KB/token}}$（MLA BF16 缩减 **$3.56\times$**，MLA FP8 缩减 **$7.11\times$**）；
- **同深度标准 MHA**（$H_q = 128, d_h = 128$, BF16）：$61 \times 2 \times 128 \times 128 \times 2\text{ B} = 3{,}997{,}696\text{ B} = \mathbf{3{,}904\text{ KB/token}}$（MLA 缩减高达 **$56.9\times$–$113.8\times$**，降幅超过 $98\%$）。

**2. 为什么 Decode 必须做“矩阵吸收”而非先解压 $K, V$？**

在未吸收的朴素实现中，每个头 $h \in \{1, \dots, H_q\}$ 需先从 HBM 读出历史潜向量 $c_j^{KV} \in \mathbb{R}^{d_c}$ 并乘以上投影矩阵 $W_{UK}^{(h)} \in \mathbb{R}^{d_h \times d_c}$ 与 $W_{UV}^{(h)} \in \mathbb{R}^{d_h \times d_c}$，展开出全量 $k_j^{C,(h)}, v_j^{(h)} \in \mathbb{R}^{d_h}$——这会让 Decode 访存与中间缓存重新膨胀回 $H_q d_h$ 量级。

利用矩阵乘法结合律，SGLang 在权重加载期完成**等价线性吸收**：
- **Key 投影吸收进 Query 侧**：第 $h$ 个头的非 RoPE 注意力打分为：

  $$\big(q_t^{C,(h)}\big)^T k_j^{C,(h)} = \big(W_{UQ}^{(h)} c_t^Q\big)^T \big(W_{UK}^{(h)} c_j^{KV}\big) = \Big(\underbrace{\big(W_{UK}^{(h)}\big)^T W_{UQ}^{(h)}}_{\text{离线融合权重 } W_{Q\text{-abs}}^{(h)} \in \mathbb{R}^{d_c \times d_q}} c_t^Q\Big)^T c_j^{KV} = \big(\tilde{q}_t^{(h)}\big)^T c_j^{KV}$$

  其中仅需对单个新生成的 Decode Token 计算吸收后查询 $\tilde{q}_t^{(h)} \in \mathbb{R}^{d_c}$，即可直接在 $512$ 维潜在空间与缓存的 $c_j^{KV}$ 做点积，**彻底省去对历史序列 $j=1\dots t$ 展开 $K$**！

- **Value 投影吸收进输出投影 $W_O$**：第 $h$ 个头对历史 Value 加权求和后再乘输出分块 $W_O^{(h)} \in \mathbb{R}^{d \times d_h}$：

  $$o_t^{(h)} = W_O^{(h)} \sum_{j=1}^t a_{tj}^{(h)}\,\big(W_{UV}^{(h)} c_j^{KV}\big) = \Big(\underbrace{W_O^{(h)} W_{UV}^{(h)}}_{\text{离线融合权重 } W_{O\text{-abs}}^{(h)} \in \mathbb{R}^{d \times d_c}}\Big) \left(\sum_{j=1}^t a_{tj}^{(h)}\, c_j^{KV}\right)$$

  从而 `FlashMLA` / `FlashInfer MLA` 内核只需在片上对共享的 $c_j^{KV}$ 做一次加载（所有 $H_q = 128$ 个 Query 头共享同一份潜向量，等效于 $128:1$ 的极致 MQA！），累加得到 $d_c = 512$ 维潜输出后再经 $W_{O\text{-abs}}^{(h)}$ 投射回隐藏维度 $d$。

</div>

#### 支柱 2：为何用 DP Attention + 大规模 EP 取代纯 TP？

若在 64 张 GPU 上强行部署 TP=64（甚至单机 TP=8），由于 MLA 每层每个 Token 只有**一份共享潜向量** $c_t^{KV} \in \mathbb{R}^{512}$（无法像 GQA 那样按独立 KV 头数切分），每张 TP 卡都必须**100% 完整复制同一份 KV Cache**，导致集群有效并发容量直接暴跌 $T$ 倍；与此同时，256 选 8 的高稀疏 MoE 层在单卡小 Batch 下极度受限于专家权重读取带宽。

SGLang 将 Attention 与 MoE 解耦为 **DP Attention + 大规模 EP**：
- **Attention 阶段采用数据并行（DP）**：每张 GPU 独立处理互不重叠的请求子批次，**零 KV 冗余复制**，将全集群 HBM 容量与全局并发批推至极限；
- **MoE FFN 阶段切换为跨节点专家并行（EP）**：经高速 All-to-All 将所有 DP 副本的活跃 Token 按路由结果汇聚到持有对应专家权重的 GPU 上执行 Grouped GEMM，再 All-to-All 返回原 DP 副本。每卡既仅存 $1/E_{\text{EP}}$ 的专家权重，又汇聚了全集群 DP 批次的 Token 以推高专家算术强度与 MFU。

#### 支柱 3：DeepEP 与双微批重叠（Two-Batch Overlap, TBO）

大规模 DP+EP 架构消除了 KV 复制，却使跨节点 MoE `dispatch` 与 `combine` All-to-All 成为新的关键路径延迟。SGLang 深度集成开源 **DeepEP**（面向 Hopper NVLink 与 InfiniBand RDMA 的低延迟/高吞吐异步 All-to-All 内核），并在引擎层首创 **Two-Batch Overlap（TBO）** 双微批流水：将每张卡上的 DP 批次 $B$ 对半拆分为 **Micro-Batch A** 与 **Micro-Batch B**（各 $B_{\text{micro}} = B/2$），在计算流（Compute Stream）与通信流（Comm Stream）上交错半拍推进：

```text
时间推进 --->
====================================================================================================
Compute Stream : [Attn A] -> [Attn B] --------> [MoE GEMM A] -> [MoE GEMM B] --------> [O_proj / Next]
Comm Stream    :             [DeepEP Dispatch A] [DeepEP Dispatch B] [DeepEP Combine A] [DeepEP Combine B]
                             ^--- A 的跨节点传输完全隐藏在 B 的 Attention 与 A/B 交替 GEMM 之下 ---^
```

设每卡 DP 批大小为 $B$，MoE 路由激活 Top-$k$ 个专家，跨节点远端专家占比为 $f_{\text{remote}} = 1 - \frac{G_{\text{node}}}{E_{\text{EP}}}$（如 8 卡/节点、EP=64 时 $f_{\text{remote}} = 7/8$），隐藏维度为 $d$，`dispatch` 与 `combine` 激活字节宽分别为 $b_{\text{disp}}, b_{\text{comb}}$，单卡有效出口网络带宽为 $B_{\text{net}}$，协议固定启动延迟为 $\alpha_{\text{net}}$。则单微批的跨节点传输字节量与通信耗时为：

$$V_{\text{TBO}}(B/2) = \frac{B}{2} \cdot k \cdot f_{\text{remote}} \cdot d \cdot (b_{\text{disp}} + b_{\text{comb}}), \qquad T_{\text{comm}}(B/2) = \alpha_{\text{net}} + \frac{V_{\text{TBO}}(B/2)}{B_{\text{net}}}$$

稳态下，单层总延迟由非重叠的 $T_{\text{comp}}(B) + T_{\text{comm}}(B)$ 压缩为：

$$T_{\text{layer}}^{\text{TBO}} \approx 2\,\max\!\Big(T_{\text{comp}}(B/2),\; T_{\text{comm}}(B/2)\Big)$$

当且仅当 $T_{\text{comm}}(B/2) \le T_{\text{comp}}(B/2)$ 时，跨节点 EP 通信延迟实现 **100% 掩盖（Zero Communication Exposure）**。

切换下方交互对比面板的四个模式，将 SGLang 的 **DP Attention + EP + TBO** 与 [Lecture 12](../lec12-moe-serving/) 中另外三种前沿 MoE 范式（传统同置 TP+EP、MegaScale-Infer 异构池解耦、Helix 时分重切分、FlashMoE 常驻融合内核）在 Attention 布局、FFN 布局与通信原语上逐项对照：

<div class="interactive-widget" data-widget="cs349d-moe-disagg"></div>

### 4.3 约束解码演进：从 Compressed FSM 到 XGrammar 下推自动机

在 Agent 工具调用与严格 JSON Schema 输出场景中，每步采样前都必须对长度为词表大小 $|V|$ 的 Logits 向量施加布尔位掩码（Bitmask），将非法 Token 的 Logits 屏蔽为 $-\infty$。生产版 SGLang 推动结构化解码完成了三代演进：

| 演进代际 | 自动机模型 | 核心优势 | 高并发生产局限 |
| :--- | :--- | :--- | :--- |
| **第 1 代：Naive Regex FSM**（早期 Outlines） | 确定性有限状态机 | 逻辑简单，支持扁平正则 | 无法表达任意递归嵌套的 CFG（如嵌套 JSON/AST）；$|V| = 128\text{K}\text{–}152\text{K}$ 下冷编译耗时数秒，运行期每步构建掩码需数百 $\mu\text{s}$ 至数 ms |
| **第 2 代：Compressed FSM**（SGLang 论文原版） | 压缩状态链 + Jump-Forward | 折叠连续确定性语法字符（如 `{"name": "`），单请求跳步加速显著 | 高并发连续批中各请求触发不同长度的 Jump-Forward Prefill，破坏批内步进一致性，难以与 CUDA Graph 及 Zero-Overhead 1-Step Overlap 协同 |
| **第 3 代：XGrammar**（`arXiv:2411.15100`） | **下推自动机（PDA）+ 上下文无关掩码缓存** | 完整支持 CFG 与递归 JSON Schema；单步掩码延迟 **$< 40\,\mu\text{s}$**，与异步调度及 CUDA Graph 原生兼容 | 需在离线/首次编译期预构建自适应差分掩码缓存 |

**XGrammar 达成 $< 40\,\mu\text{s}$ 极速掩码的三项核心机制**：

1. **下推自动机（PDA）原生覆盖 CFG**：引入显式语法栈（Stack）追踪递归规则与嵌套层级，突破正则 FSM 的语言表达边界。
2. **上下文无关 / 上下文相关 Token 的编译期精确二分**：
   在编译阶段，XGrammar 静态扫描每个 PDA 局部状态 $s$ 对应的全部 $|V|$ 个词表 Token：
   - **上下文无关 Token**（Context-Independent，占词表 **$>99\%$**）：无论语法栈更深层保存何种历史上下文，从局部状态 $s$ 出发该 Token 是否合法完全确定。XGrammar 离线预计算其位掩码，并采用**自适应紧凑差分编码**驻留内存。
   - **上下文相关 Token**（Context-Dependent，占词表 **$<1\%$**）：仅限于可能触发引号闭合、括号匹配或栈弹出（Pop）的极少数边界 Token。运行期每步仅对这 $<1\%$ 的 Token 结合当前真实语法栈执行微秒级动态校验并修补 Bitmask。
3. **后台异步重叠与 32-bit 紧凑位掩码融合**：
   单条请求的完整词表 Bitmask 按 `int32` 位打包，体积严格为：

   $$M_{\text{mask}}(|V|) = \left\lceil \frac{|V|}{32} \right\rceil \times 4\text{ B}$$

   对 Qwen 系列 $|V| = 151{,}936$，单份掩码仅 $\lceil 151{,}936 / 32 \rceil \times 4 = 18{,}992\text{ B} \approx \mathbf{18.55\text{ KiB}}$（约 $18.99\text{ KB}$）；对 DeepSeek-V3 $|V| = 129{,}280$，仅 $\mathbf{16{,}160\text{ B} \approx 15.78\text{ KiB}}$。掩码生成在后台 CPU 线程池中与 GPU 前向异步重叠，批量 H2D 拷贝至显存后由单个融合向量化内核 `apply_bitmask` 一次性屏蔽 Logits，丝毫不干扰 CUDA Graph 静态形状与 Zero-Overhead 重叠流水线。

---

## <span class="step-badge">Part 5</span> RadixArk 企业级多集群架构与主流引擎哲学对比

随着 `sgl-project/sglang` 成为头部模型实验室、云厂商与 `veRL` 等大规模 RL 框架的核心底座，Ying Sheng 创立 **RadixArk**，将单引擎的极限性能延伸为面向企业多集群的统一推理基础设施，重点布局三大方向。

### 5.1 分层上下文缓存（HiCache）：突破单卡 HBM 容量墙

单机 HBM 容量有限（单卡 80–192 GB），面对多轮长对话与海量 Agent 记忆时，冷前缀极易被 LRU 淘汰。**HiCache** 将 HBM 中的 RadixTree 无缝顺延至 **CPU 主存（DRAM）**、**本地 NVMe SSD** 乃至**分布式 KV 内存池**（呼应 [Lecture 09](../lec09-context-management/) 的 Mooncake 与 Strata，以及 [Milestone 4](../milestone4-advanced/) Track 1），配合异步 H2D 预取（Prefetching）与零拷贝通道，使历史前缀以毫秒级恢复而无需昂贵重算。

拖动下方交互实验的两个滑块，定量验证 HiCache 的物理盈亏边界：
1. 保持 **1× (BF16 原生)**，将命中上下文长度从 `4 K` 拉升至 `128 K`：观察 H100 从头重算耗时因 $O(L^2)$ 注意力项急剧膨胀，而 **CPU DRAM（PCIe 5.0）** 与 **RDMA** 拉取时间仅线性增长——在长上下文区间，分层缓存恢复速度比直接重算快一个数量级以上；
2. 固定上下文长度为 `64 K`，将 **量化压缩倍率** 从 `1×` 调至 `4×`：观察 **NVMe SSD** 与跨节点 RDMA 如何因传输体积缩减重新进入毫秒级可用区间。

<div class="interactive-widget" data-widget="cs349d-hicache-tier"></div>

### 5.2 前缀优先的 PD 分离编排（Prefix-First Disaggregated Serving）

传统 PD 分离（[Lecture 06](../lec06-disaggregation/) DistServe / NVIDIA Dynamo）主要着眼于解耦 Prefill 计算墙与 Decode 带宽墙；RadixArk 进一步将 **RadixAttention 前缀局部性作为一等公民深度嵌入 PD 分离调度器**：

- **Prefill 池**：由 `sgl-router` 缓存感知路由驱动，专注最大化前缀缓存命中率与 Chunked Prefill 的高 MFU；
- **零拷贝 KV 传输层**：命中或新计算完成的 KV 页通过高速互联（RDMA / NIXL / Mooncake Transfer Engine）直接推送至目标 Decode 实例；
- **Decode 池**：专注高并发吞吐与稳定低 TPOT，叠加 DP Attention + EP + TBO 与 Zero-Overhead 重叠调度器。

调节下方交互测算工具的参数，观察 PD 分离集群的配比与传输边界跃迁：
1. 固定互联带宽为 `200 GB/s`，分别模拟**长输入短输出 RAG/总结负载**（`L_in = 16384, L_out = 256`）与**短输入长推理 Reasoning 负载**（`L_in = 2048, L_out = 2048`）：观察 8 节点最优 `P:D` 算力配比如何发生剧烈反转；
2. 固定 `L_in = 16384`，将互联带宽从 `450 GB/s`（机内 NVLink）降至 `50 GB/s`（跨节点 IB）：观察当单请求 KV 传输延迟突破 `40 ms` 警戒线时，为何必须启用**逐层流水线 KV 传输**才能掩盖迁移开销。

<div class="interactive-widget" data-widget="cs349d-pd-goodput"></div>

### 5.3 原生 RL 后训练 Rollout 与多租户弹性协同

- **RL 后训练 Rollout 原生底座**：针对 DeepSeek-R1 范式的推理强化学习（GRPO / RLVR），同一 Prompt 往往需要并发采样 $G$ 条长思维链轨迹。SGLang 的 RadixTree 天然让 $G$ 条轨迹**零冗余共享同一份 Prompt KV 页**，并通过极速权重热更新接口与 `veRL`（[Lecture 17](../lec17-rl-serving/) HybridFlow）等训练引擎无缝闭环。
- **多租户共置与显存弹性**：将 `sgl-router` 倾斜保护与 `kvcached`（[Lecture 18](../lec18-multitenancy/) Prism）GPU 虚拟内存气球技术结合，在多模型共置场景下实现按需 KV 池弹性伸缩与毫秒级流量切换。

### 5.4 三大主流推理引擎设计哲学横向对比

经历 2024–2026 年的快速演化，现代三大工业级推理引擎在基础原语上趋于收敛，但在系统抽象与工程重心上呈现出鲜明分野：

| 对比维度 | **vLLM V1** | **SGLang / RadixArk** | **TensorRT-LLM** |
| :--- | :--- | :--- | :--- |
| **核心设计哲学** | **极简通用操作系统隐喻**：重构零开销多进程架构，以统一循环与简洁块抽象最大化模型生态兼容性 | **全栈协同设计**（Program $\leftrightarrow$ Router $\leftrightarrow$ Runtime）：以 RadixTree 贯穿单机显存、异步调度、集群路由与分层缓存 | **极限硬件编译与内核榨取**：以 C++/TensorRT 图编译、定制 FP8/FP4 插件与 NVIDIA 底层原语压榨极限 FLOPS |
| **CPU 调度与重叠** | V1 重构轻量化调度循环并支持异步输入准备，大幅削减旧版 Python 开销 | **1-Step Ahead Zero-Overhead Overlap**：`Future` 占位符 + GPU 原位解析，对连续批与 CUDA Graph 零气泡隐藏 | C++ 原生 In-Flight Batching 调度器，几乎无 Python GIL 开销，自带底层异步流水线 |
| **前缀缓存机制** | 块哈希表驱动的 Automatic Prefix Caching（APC），按固定块大小哈希匹配 | **全局 RadixTree**：统一显式 `fork` 与隐式前缀复用，支持缓存感知调度与分层 **HiCache** | KV Cache Reuse（块哈希复用），多副本复用依赖上层网关协同 |
| **集群路由与扩展** | 配合外部网关（NVIDIA Dynamo / LMCache Router）进行集群分发 | 原生高性能 Rust **`sgl-router`**（近似基数树 + $\theta$ 倾斜保护）+ 前缀优先 PD 分离栈 | 深度绑定 **NVIDIA Dynamo**（NIXL + KV-Aware Router + SLA Planner） |
| **结构化约束解码** | 插件化集成 `xgrammar` / `outlines` / `llguidance` 后端 | 原生深度联合研发 **XGrammar**（PDA + 上下文无关掩码缓存）并兼容 Compressed FSM | Guided Decoding（集成 XGrammar / 有限状态位掩码插件） |
| **DeepSeek-V3/R1 栈** | 支持 MLA、DP+EP 与 FlashMLA/FlashInfer | 极早确立 **FlashMLA + DP Attention + DeepEP Two-Batch Overlap（TBO）** 开源标杆 | 极致优化的 Blackwell/Hopper FP8/FP4 TensorRT-LLM MoE + NVSHMEM 内核 |

<div class="intuition-box">

<div class="box-label">全讲核心系统定律 · “系统缝隙定律”（Law of System Seams）</div>

当底层算法与 GPU 内核把单次矩阵乘和注意力压榨至接近硬件屋顶线后，推理集群的真实吞吐与尾延迟瓶颈就会系统性迁移至**周边系统缝隙**：Python 调度器的 1 ms 同步气泡、多副本路由时的热点前缀倾斜、DP+EP 跨节点通信暴露的空白窗口，以及超大词表结构化输出的位掩码构建延迟。唯有以**全栈协同**（Frontend/Router $\leftrightarrow$ Async Scheduler $\leftrightarrow$ GPU Kernel/Comm）的视角逐一封闭这些缝隙，才能将纸面 TFLOPS 转化为生产级 Goodput。

</div>

---

## <span class="step-badge">Part 6</span> 生产架构定量演练与自测（含完整推导）

{% details 思考题 1：B200 FP8 服务下 Zero-Overhead 重叠调度的净吞吐增益与回滚代价核算 %}
**题目**：某生产集群在单节点 8×B200（FP8 精度）上通过 SGLang 运行 70B 模型并启用 CUDA Graph。在并发 Batch Size $B = 64$ 时，GPU 单步前向+采样纯执行时间为 $T_{\text{gpu}} = 2.4\text{ ms}$。Python 控制面单步总开销（队列扫描 + RadixTree 检索 + 页分配 + 元数据组装 + 采样事件与 Detokenizer）为 $T_{\text{cpu}} = 1.1\text{ ms}$。

1. 分别计算**同步调度**与 **Zero-Overhead 1-Step Ahead Overlap** 下的单步耗时、GPU 利用率与节点总生成吞吐（tok/s），以及原始吞吐提升百分比。
2. 假设所有请求的平均输出长度为 $\bar{L}_{\text{out}} = 200$ 个 Token。由于 1-Step Ahead 会在每个请求命中 `<EOS>` 时多预分配并多执行 1 个无效 Decode 槽位，计算该过调度带来的平均算力/显存时间浪费比例上界与扣除浪费后的净有效吞吐倍率；并说明当 $T_{\text{cpu}}$ 意外飙升至 $2.8\text{ ms}$（如某步触发冷前缀分词或大规模树驱逐）时会发生什么？

**参考解析**：

1. **吞吐与 GPU 利用率对比**：
   - **同步调度**：单步周期 $T_{\text{sync}} = T_{\text{gpu}} + T_{\text{cpu}} = 2.4 + 1.1 = 3.5\text{ ms}$。
     - GPU 利用率：$U_{\text{sync}} = \frac{2.4}{3.5} = \mathbf{68.57\%}$（控制面气泡 $31.43\%$）；
     - 节点总吞吐：$\frac{64}{0.0035} \approx \mathbf{18{,}286\text{ tok/s}}$。
   - **Zero-Overhead Overlap**：CPU 第 $t+1$ 步与 GPU 第 $t$ 步完全重叠，GPU 端 `resolve_last_batch_result` 仅约 $0.02\text{ ms}$（可忽略），单步周期 $T_{\text{overlap}} = \max(2.4,\, 1.1) = 2.4\text{ ms}$。
     - GPU 利用率：$\mathbf{100\%}$（控制面气泡归零）；
     - 节点总吞吐：$\frac{64}{0.0024} \approx \mathbf{26{,}667\text{ tok/s}}$；
     - **原始吞吐提升**：$\frac{26{,}667}{18{,}286} - 1 = \frac{3.5}{2.4} - 1 = \mathbf{+45.83\%}$。

2. **末步过调度浪费与 CPU 尖峰退化分析**：
   - **末步 1-Token 浪费上界**：平均每条请求产出 $200$ 个有效 Token 后终止，仅在最后额外占用 $1$ 个前瞻槽位，浪费占比上界为：
     $$W_{\text{eos}} = \frac{1}{200 + 1} \approx \mathbf{0.50\%}$$
   - **净有效吞吐倍率**：
     $$\eta_{\text{net}} = \frac{3.5}{2.4} \times \frac{200}{201} \approx 1.4511 \implies \mathbf{+45.11\%}$$
     可见 $0.50\%$ 的末步过调度代价相比 $45.83\%$ 的气泡消除收益几乎可忽略。
   - **CPU 尖峰退化**（$T_{\text{cpu}} = 2.8\text{ ms} > T_{\text{gpu}} = 2.4\text{ ms}$）：单步周期退化为 $T_{\text{overlap}} = \max(2.4, 2.8) = 2.8\text{ ms}$，GPU 在完成第 $t$ 步后被迫空等 $2.8 - 2.4 = 0.4\text{ ms}$ 才能收到第 $t+1$ 步发射（GPU 利用率跌至 $2.4/2.8 = 85.7\%$）。这正是生产版 SGLang 必须把**分词器移出调度进程放入独立前端子进程**、并把 **XGrammar 掩码压至 $<40\,\mu\text{s}$ 且放入后台线程池**的根本原因。
{% enddetails %}

{% details 思考题 2：`sgl-router` 倾斜保护拐点推导与热点前缀扩缩容策略 %}
**题目**：某在线编程助手集群部署了 $N = 8$ 个相同的 SGLang Worker 副本，每个副本处理新前缀 Token 的有效 Prefill 速率为 $R_{\text{prefill}} = 40{,}000\text{ tok/s}$，平均单步 Decode TPOT $= 20\text{ ms/tok}$。设全集群 75% 的突发流量共享同一个长度为 $S_{\text{prefix}} = 16{,}000$ Token 的仓库上下文前缀（后缀仅 $S_{\text{suffix}} = 200$ Token）。

1. 计算在某个 Worker 上**冷重算**这段 $16{,}000$ Token 前缀的耗时 $T_{\text{prefill}}(S_{\text{prefix}})$，以及仅计算后缀的耗时 $T_{\text{prefill}}(S_{\text{suffix}})$。
2. 假设当前仅 Worker #0 缓存了该 16K 前缀，其等待队列中已积压 $Q_0$ 个请求（设每个排队请求使后续请求平均多等 $\Delta W = 35\text{ ms}$），而 Worker #1–#7 完全空闲（$L_1 = \dots = L_7 = 0$）。当 $Q_0$ 超过多少时，将新请求发往空闲 Worker #1（放弃缓存命中并复制前缀）反而能获得更低的 TTFT？
3. 解释为什么 `sgl-router` 需要同时设置相对阈值 $\theta_{\text{rel}}$ 与绝对阈值 $\theta_{\text{abs}}$（而不只设单个 $\theta_{\text{rel}}$）？

**参考解析**：

1. **Prefill 耗时计算**：
   - 冷重算 16K 共享前缀耗时：$T_{\text{prefill}}(S_{\text{prefix}}) = \frac{16{,}000}{40{,}000} = 0.40\text{ s} = \mathbf{400\text{ ms}}$。
   - 仅计算 200 Token 后缀耗时：$T_{\text{prefill}}(S_{\text{suffix}}) = \frac{200}{40{,}000} = 0.005\text{ s} = \mathbf{5\text{ ms}}$。

2. **TTFT 拐点队列深度 $Q_0^*$ 推导**：
   - 路由至热点节点 Worker #0（命中前缀）：$\text{TTFT}_0 = Q_0 \cdot \Delta W + T_{\text{prefill}}(S_{\text{suffix}}) = 35 Q_0 + 5\text{ (ms)}$。
   - 路由至空闲节点 Worker #1（冷重算前缀）：$\text{TTFT}_1 = 0 + T_{\text{prefill}}(S_{\text{prefix}} + S_{\text{suffix}}) = 400 + 5 = \mathbf{405\text{ ms}}$。
   - 令 $\text{TTFT}_0 > \text{TTFT}_1$：

     $$35 Q_0 + 5 > 405 \;\implies\; Q_0 > \frac{400}{35} \approx \mathbf{11.43\text{ 个请求}}$$

   - 当 Worker #0 队列深度达到 **$12$ 个请求**（$\text{TTFT}_0 = 425\text{ ms} > 405\text{ ms}$）时，死守前缀亲和已得不偿失。`sgl-router` 触发倾斜保护，将第 13 个请求切往空闲的 Worker #1；该请求付出 $405\text{ ms}$ 完成一次冷 Prefill 后，从第 14 个请求起集群就拥有了 **2 份热点前缀副本**，总吸收能力直接翻倍。

3. **双阈值 $(\theta_{\text{rel}}, \theta_{\text{abs}})$ 协同必要性**：
   - 若仅有相对阈值 $\theta_{\text{rel}} = 2.0$：在低并发阶段，当 Worker #0 有 $L_0 = 3$ 个请求、Worker #1 有 $L_1 = 1$ 个请求时，$L_0 / L_1 = 3.0 > 2.0$ 会误判为“严重倾斜”，导致网关将本可低排队命中缓存的请求盲目打散到空闲节点，撕裂前缀缓存并使 TTFT 从 $110\text{ ms}$ 反升至 $405\text{ ms}$。
   - 叠加绝对差值门槛 $\theta_{\text{abs}}$（按上述拐点标定为 $\theta_{\text{abs}} \approx 12$），仅当“相对倍数超限 **且** 绝对排队差足以抵消 Prefill 重算代价”时才触发打散，彻底规避低并发误触发。
{% enddetails %}

{% details 思考题 3：DeepSeek-V3 DP+EP + TBO 通信隐藏边界与 XGrammar 位掩码开销核算 %}
**题目**：考虑在 H100/H200 集群上用 SGLang 部署 DeepSeek-V3（$L = 61$ 层，MLA 压缩维度 $d_c = 512$，解耦 RoPE 维度 $d_r = 64$，词表大小 $|V| = 129{,}280$，每层 MoE 激活 Top-$k = 8$ 个路由专家，隐藏维度 $d = 7168$）。

1. 计算在 FP8（$1\text{ B}$）与 BF16（$2\text{ B}$）两种 KV 存储精度下，单 Token 全 61 层的 MLA KV Cache 总字节数；与同层数常规 GQA（$H_{\text{kv}} = 8, d_h = 128$，BF16）相比，显存体积缩减了多少倍？
2. 在 DP Attention + EP=64 + **Two-Batch Overlap**（TBO）模式下，设单卡 DP 批共有 $B = 256$ 个 Decode Token（切分为 Micro-Batch A/B 各 $B_{\text{micro}} = 128$ Token）。单层 MoE `dispatch` 发送 FP8 激活（$7168\text{ B}$），`combine` 回收 BF16 激活（$14{,}336\text{ B}$），其中 $f_{\text{remote}} = 7/8$ 的目标专家位于跨节点远端 GPU，单卡有效出口网络带宽 $B_{\text{net}} = 50\text{ GB/s}$。估算单微批跨节点通信耗时；若单微批计算流总耗时为 $T_{\text{comp}} = 0.22\text{ ms}$，TBO 能否完全隐藏通信开销？给出两项工程优化手段。
3. 启用 **XGrammar** 做复杂递归 JSON Schema 约束，计算单请求 Bitmask 体积（KiB）以及 $B = 256$ 批处理的每步总 Bitmask 在 PCIe 5.0（$50\text{ GB/s}$）上的 H2D 拷贝耗时。

**参考解析**：

1. **MLA vs. 常规 GQA 的单 Token KV 显存对比**：
   - **DeepSeek-V3 MLA**（每层存储 $512 + 64 = 576$ 个数值）：
     - FP8（$1\text{ B}$）：$61 \times 576 \times 1\text{ B} = 35{,}136\text{ B} \approx \mathbf{34.31\text{ KiB/token}}$（含微块缩放因子约 $35\text{ KB}$）；
     - BF16（$2\text{ B}$）：$61 \times 576 \times 2\text{ B} = 70{,}272\text{ B} \approx \mathbf{68.63\text{ KiB/token}}$。
   - **同深度常规 GQA**（$H_{\text{kv}} = 8, d_h = 128$, BF16）：每层存 $2 \times 8 \times 128 = 2048$ 个 BF16 元素，全模型：
     $$61 \times 2048 \times 2\text{ B} = 249{,}856\text{ B} = \mathbf{244.00\text{ KiB/token}}$$
   - **缩减倍数**：同为 BF16 缩减 $\frac{244.00}{68.63} = \mathbf{3.56\times}$；启用 FP8 MLA 缩减高达 **$\mathbf{7.11\times}$**，这是 DP Attention 在不切分 KV 的前提下仍能承载 $B = 256$ 超大并发批的物理基石。

2. **DeepEP TBO 单层通信耗时与重叠判定**：
   - 单微批 $B_{\text{micro}} = 128$，每 Token 发往 $8 \times \frac{7}{8} = 7$ 个远端专家：
     - `dispatch`（FP8，$1\text{ B}$）：$128 \times 7 \times 7168 \times 1\text{ B} = 6{,}422{,}528\text{ B} \approx 6.13\text{ MiB}$（$6.42\text{ MB}$）；
     - `combine`（BF16，$2\text{ B}$）：$128 \times 7 \times 7168 \times 2\text{ B} = 12{,}845{,}056\text{ B} \approx 12.25\text{ MiB}$（$12.85\text{ MB}$）；
     - 单微批跨节点总传输量：$19{,}267{,}584\text{ B} \approx \mathbf{18.38\text{ MiB}}$（$19.27\text{ MB}$）。
   - 在 $B_{\text{net}} = 50\text{ GB/s}$ 带宽下（忽略协议启动微延迟）：
     $$T_{\text{comm}}(B/2) \approx \frac{19.27\text{ MB}}{50\text{ GB/s}} \approx \mathbf{0.385\text{ ms}} \quad (\text{按 } 18.38\text{ MiB}/50\text{ GiB/s} \approx 0.368\text{ ms})$$
   - **重叠判定**：由于 $T_{\text{comm}}(\approx 0.37\text{–}0.39\text{ ms}) > T_{\text{comp}}(0.22\text{ ms})$，当前网络带宽下仍会暴露约 **$0.15\text{–}0.17\text{ ms}$/层**的通信尾巴。两项核心工程解法：
     1. **压缩传输量或提高节点内局部性**：启用 FP8 `combine`（将回传量减半，总传输降至 $12.85\text{ MB} \to 0.257\text{ ms}$）或配合节点内拓扑感知路由提高 NVLink 局部专家命中率；
     2. **升级互联或增大批大小**：采用 400G/800G InfiniBand 提升 $B_{\text{net}}$，或结合更高并发批拉满计算流填充度（使专家计算进入 Compute-Bound）。

3. **XGrammar 位掩码内存与传输开销**：
   - 按 32-bit `int32` 对齐打包 $|V| = 129{,}280$ 个词表比特：
     $$\text{Words} = \left\lceil \frac{129{,}280}{32} \right\rceil = 4{,}040\text{ int32} \;\implies\; 4{,}040 \times 4\text{ B} = \mathbf{16{,}160\text{ B} \approx 15.78\text{ KiB/req}}$$
   - 批大小 $B = 256$ 时，整批 Bitmask 总传输量仅 $256 \times 16{,}160\text{ B} \approx \mathbf{4.14\text{ MB}}$（$3.95\text{ MiB}$）；经 PCIe 5.0（$50\text{ GB/s}$）异步拷贝仅耗时 **$0.083\text{ ms}$**（约 $0.079\text{ ms}$），叠加后台 CPU $<40\,\mu\text{s}$ 掩码生成与 Zero-Overhead 调度，端到端延迟开销近乎为零。
{% enddetails %}

{% details 思考题 4：MLA 矩阵吸收 vs. 朴素展开的 Decode HBM 访存带宽对比与 Cascade Attention 加速界 %}
**题目**：考察 DeepSeek-V3 单层 MLA（$H_q = 128$ 头，每头 $d_h = 128$，压缩维度 $d_c = 512$，解耦 RoPE 维度 $d_r = 64$，BF16 存储 $b = 2\text{ B}$）在单条上下文长度 $S = 32{,}768$ 的 Decode 步上的 HBM 读取量：

1. 若采用**朴素展开**（先将历史 $c_j^{KV}$ 解压写回并读取全头 $K, V \in \mathbb{R}^{S \times H_q \times d_h}$），单层 Attention 仅读取历史 KV 就需要搬运多少 MB 的 HBM 数据？若采用 **MLA 矩阵吸收**（直接读取压缩缓存 $c_j^{KV} \in \mathbb{R}^{S \times 512}$ 与 $k_j^R \in \mathbb{R}^{S \times 64}$），单层 KV 读取量降至多少 MB？在 H100（$B_{\text{HBM}} = 3.35\text{ TB/s}$）上单层 KV 读取耗时分别压缩了多少？
2. 若在常规 GQA 模型（每层单 Token KV 体积 $c_{\text{layer}} = 4\text{ KiB}$）上，有一个批大小 $B = 32$ 的请求组共享长度 $S_p = 16{,}384$ 的系统提示词、各自拥有 $S_s = 1{,}024$ 的私有后缀。计算 **FlashInfer Cascade Attention** 相对朴素 PagedAttention 在单层 KV 读取总量上的缩减倍数。

**参考解析**：

1. **MLA 矩阵吸收的 HBM 访存压缩**：
   - **朴素展开读取量**：每层每个 Token 展开后含 $K, V$ 共 $2 \times 128 \times 128 = 32{,}768$ 个 BF16 元素（$65{,}536\text{ B} = 64\text{ KiB/token}$），长度为 $S = 32{,}768$ 时：
     $$V_{\text{unabs}} = 32{,}768 \times 64\text{ KiB} = 2{,}097{,}152\text{ KiB} = \mathbf{2{,}048\text{ MiB} = 2.0\text{ GiB/layer}}$$
     在 $3.35\text{ TB/s}$ 带宽下单层读取耗时高达 $\frac{2.147\text{ GB}}{3350\text{ GB/s}} \approx \mathbf{0.641\text{ ms/layer}}$（61 层合计接近 $39\text{ ms}$！）。
   - **矩阵吸收读取量**：每层每个 Token 仅读取 $512 + 64 = 576$ 个 BF16 元素（$1{,}152\text{ B}$）：
     $$V_{\text{abs}} = 32{,}768 \times 1{,}152\text{ B} = 37{,}748{,}736\text{ B} = \mathbf{36.0\text{ MiB/layer}}$$
     单层读取耗时暴降至 $\frac{37.75\text{ MB}}{3350\text{ GB/s}} \approx \mathbf{0.0113\text{ ms/layer}}$（61 层仅 $0.69\text{ ms}$），**HBM 访存量与耗时双双骤降 $\frac{2048}{36} = \mathbf{56.9\times}$**。

2. **Cascade Attention 单层 HBM 读取缩减倍数**：
   - **朴素 PagedAttention**：$B = 32$ 条请求各自重复读取前缀与后缀：
     $$V_{\text{naive}} = B \cdot (S_p + S_s) \cdot c_{\text{layer}} = 32 \times (16{,}384 + 1{,}024) \times 4\text{ KiB} = 32 \times 17{,}408 \times 4\text{ KiB} = \mathbf{2{,}176\text{ MiB}}$$
   - **FlashInfer Cascade Attention**：共享前缀 $S_p$ 仅读取 **1 份**至 SRAM 供 32 个 Query 复用，私有后缀 $S_s$ 读取 $B = 32$ 份：
     $$V_{\text{cascade}} = (1 \cdot S_p + B \cdot S_s) \cdot c_{\text{layer}} = (16{,}384 + 32 \times 1{,}024) \times 4\text{ KiB} = 49{,}152 \times 4\text{ KiB} = \mathbf{192\text{ MiB}}$$
   - **单层 HBM 读取缩减倍数**：
     $$\frac{V_{\text{naive}}}{V_{\text{cascade}}} = \frac{B(S_p + S_s)}{S_p + B S_s} = \frac{2{,}176}{192} = \mathbf{11.33\times}$$
     当私有后缀远短于共享前缀（$B S_s \ll S_p$）时，这一倍率趋近于理论上限 $B = 32\times$。
{% enddetails %}
