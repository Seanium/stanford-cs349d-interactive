Milestone 4 是 **CS349D-MiniEngine** 系列实验的收官里程碑（提交截止时间为 Lecture 18），要求在完整的 Milestone 3 推理引擎之上端到端实现并定量评估一项生产级前沿系统特性。项目最终设计与量化评估成果将在 **Lecture 19（Project Presentations）** 进行课堂展示。

## 目标（Objective）

Milestones 1–3 已经构建了核心推理服务引擎：连续批处理（Continuous Batching）、搭载 PagedAttention 的分页 KV 显存池、`torch.compile` + CUDA Graphs、分块预填充（Chunked Prefill）以及 Radix 前缀缓存（Radix Prefix Cache）。从这里开始进入**高阶特性（Advanced Features）**阶段——这些特性均已落地于真实生产级推理系统，且各自代表一条独立的研究与工程演进方向。

在 Milestone 4 中，你需从以下三条赛道中**任选其一**并端到端交付：完成架构设计、代码实现，并在 `bench_serving` / `bench_cache`（若选择 Track 3，则使用你自行论证的代表性工作负载）上给出定量实验证明。每条赛道均设有明确的“满分（Full Credit）”达标线以及一项或多项加分机会（Bonus Opportunities）。

| 赛道 | 主题 | 参考资料 |
| :--- | :--- | :--- |
| **1** | **HiCache**：为 Radix 前缀缓存扩展 CPU 层级 KV 存储 | <https://www.lmsys.org/blog/2025-09-10-sglang-hicache/> |
| **2** | **投机解码（Speculative Decoding）**：基于草稿模型的加速解码 | <https://arxiv.org/abs/2211.17192> |
| **3** | **自主研究提案（Your Own Proposal）**：调度、算子内核、批处理或其它自选方向 | — |

所有赛道都必须**直接叠加在你的 Milestone 3 引擎之上**。严禁为了降低某条赛道的实现难度而关闭 Chunked Prefill 或 Radix Cache——所有对比实验的统一基线是 **Milestone 3 默认配置（milestone-3 default）**。

---

## 赛道一（Track 1）—— HiCache：分层 KV 缓存（GPU + CPU）

Milestone 3 的 Radix 缓存完全驻留在 GPU HBM 中。一旦 GPU KV 池填满，LRU 驱逐机制就会直接将页面退回空闲列表，被驱逐的缓存前缀就此**彻底丢失**——下一个本来能够命中该前缀的请求必须从头重新执行 Prefill。在长程工作负载（深度多轮对话、大量并发会话、大规模 RAG 语料库）下，纯 HBM 缓存会撞上**命中率悬崖（Cliff）**：工作集规模超出显存容量后，命中率急剧坍塌。

**HiCache**（SGLang 的分层缓存架构）在 HBM 之下引入一层 CPU 内存层。被驱逐的 GPU 页面不再直接丢弃，而是降级（Demote）迁移至 CPU 侧内存池；当后续请求命中驻留在 CPU 中的前缀时，引擎触发 H2D 拷贝将对应页面重新升级（Promote）回 GPU 后再执行请求。同一台机器上的 CPU DRAM 容量通常是 HBM 的 10–100 倍，因此有效缓存容量也随之按同量级放大。

在本里程碑中，你只需实现 **GPU + CPU** 两层结构。

### 需要构建的内容（What to build）

扩展 `miniengine/radix_cache.py`（或新增同级模块 `hicache.py`）实现 `HiRadixTree`，满足以下五项核心行为：

1. **按节点追踪驻留层级（Tracks tier per node）：** 每个 Radix 节点的页面要么位于 **GPU 池**，要么位于新建的 **CPU 池**——即在引擎启动时按新标志 `--cpu-cache-size-gb` 预分配的锁页内存（Pinned Memory）张量，每层形状为 `(num_cpu_pages, page_size, num_kv_heads, head_dim)`。
2. **GPU 驱逐时执行降级（Demotes on GPU eviction）：** 当 GPU KV 池需要腾出空闲页时，不再直接将 LRU Radix 条目丢弃，而是将其 KV 页面通过 **D2H** 拷贝至 CPU 池，更新节点元数据指向新的 CPU 层槽位，随后将原 GPU 页归还 GPU 空闲池。
3. **缓存命中时执行升级（Promotes on hit）：** 当前缀查找命中一个 CPU 驻留前缀时，向 GPU 池申请新的空闲页，通过 **H2D** 将数据从 CPU 池拷贝回 GPU，把节点重新指向 GPU 页并释放对应的 CPU 槽位。此后该请求按正常的 GPU 缓存命中路径继续执行。
4. **CPU 层溢出时执行驱逐（Evicts the CPU tier on overflow）：** CPU 池同样具有容量上限。当 CPU 池填满时，按 LRU 策略驱逐最旧的 CPU 条目（直接彻底丢弃——下方没有更低存储层）。
5. **在并发下保持严格正确（Stays correct under concurrency）：** 触发页面升级的请求必须在整个 Prefill 期间持有相关页面的锁（沿用 Milestone 3 的 `inc_lock_ref` / `dec_lock_ref` 引用计数锁模式），确保刚升入 GPU 的页面不会被并发请求抢占驱逐。

请使用**专用 CUDA 流上的非阻塞拷贝（non-blocking copies on a dedicated CUDA stream）**，以便在条件允许时将降级/升级的 PCIe 传输流量与模型计算重叠。注意：使用锁页主机内存（Pinned Host Memory）是实现异步 H2D 拷贝的必要前提。

### 必选命令行参数（Required CLI）

| 参数标志 | 说明 |
| :--- | :--- |
| `--cpu-cache-size-gb N` | CPU KV 缓存层大小（单位 GiB）。设为 `0` 时禁用 HiCache（Radix 缓存保持纯 GPU 模式）。 |
| `--hicache-overlap` *（可选）* | 使用专用 CUDA stream 执行异步 D2H/H2D 降级与升级。默认关闭——建议先以阻塞拷贝打通功能正确性，再开启此开关冲刺性能优化加分项。 |

### 验收目标（Target）

使用 `bench_cache.py --workload multiturn` 作为评测工具——它是最能清晰暴露缓存距离（cache distance）压力的工作负载。

1. **复现纯 GPU 缓存命中率悬崖：** 在关闭 HiCache（即 Milestone 3 基线）的条件下，找到一组 `--num-sessions` / `--turns-per-session` 参数组合，使逐轮命中率在早期轮次表现强劲，随后随着工作集突破 GPU 池容量而**急剧下跌**。该坍塌必须在逐轮统计表中清晰可见（例如：第 1 轮命中率 $\ge 70\%$，到最后一轮跌至 $< 20\%$）。在报告中注明 GPU 池容量（`mem-fraction-static`），以便读者直观看到容量墙位置。
2. **用 HiCache 恢复高位命中率：** 开启 HiCache 并配置 $\ge 10\times$ GPU 池大小的 CPU 池，重跑完全相同的工作负载。所有轮次的命中率必须**全程维持高位**（不再出现坍塌）。将开启 HiCache 后的逐轮统计表与步骤（1）并排对比展示。
3. **端到端完整跑通：** 整个工作负载必须正确完成（token 级输出正常、无死锁或卡死、GPU 与 CPU 双层均无 OOM）。

在 **`Qwen/Qwen3-8B` / NVIDIA L4** 上完整交付（1）+（2）+（3）即可获得满分。报告中应当如实记录端到端吞吐量与 TTFT 数据，但**不要求**这两项指标必须优于纯 GPU 基线——异步 H2D 与 CPU PCIe 带宽决定了重加载（rehydration）究竟能省下多少端到端挂钟时间。

### 加分项（Bonus points）

- 实现 `--hicache-overlap`（专用 CUDA 流、锁页内存、异步拷贝），并用定量证据证明计算与传输重叠真实发生（例如 NSight 时间线截图或实测的升级耗时隐藏比例）。
- 展示**真实的端到端性能净胜**——在至少一组 `multiturn` 工作负载配置下，开启 HiCache 相对 Milestone 3 默认基线实现 **$> 20\%$ 吞吐提升** *或* **$> 20\%$ TTFT 降低**。

---

## 赛道二（Track 2）—— 投机解码（Speculative Decoding）

标准自回归解码（Autoregressive Decode）每生成一个 token 都需要执行**一次目标模型前向传播**——在低并发场景下，这一串行过程构成了 TPOT（Time Per Output Token）的完整关键路径，同时 GPU 因处于单 token 矩阵乘状态而严重算力欠载。投机解码（[Leviathan et al., 2022](https://arxiv.org/abs/2211.17192)）同时直击这两个痛点：用一个小型**草稿模型（Draft Model）**廉价地串行生成长度为 $K$ 的候选序列，随后目标模型在**单次批量前向传播（one batched forward）**中并行验证全部 $K+1$ 个位置。与目标模型 argmax 一致（或通过拒绝采样检验）的候选前缀会被全部接收；在首个失配位置替换为目标模型自身采样的 token，其余后续候选全部丢弃。每次目标模型前向前进的期望 token 数称为**接受长度（accept length）**。

当平均接受长度 $> 1$ 时，每生成一个 token 所消耗的目标模型前向次数随之下降，TPOT 相应降低——这在**低并发**下尤为显著，因为此时目标前向主要受限于 kernel 启动与访存开销（launch-bound / memory-bound）而非算力受限（compute-bound），额外并行验证 $K$ 个位置的计算几乎免费。

### 需要构建的内容（What to build）

将草稿模型接入解码循环：

1. **加载双模型：** 目标模型（Target）为 `Qwen/Qwen3-8B`（里程碑统一模型）；草稿模型（Draft）为 [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B)——与目标模型共享完全相同的分词器与词表。
2. **生成 $K$ 个草稿 token：** 从当前活跃请求的最新状态出发，自回归运行草稿模型 $K$ 步，生成候选续写序列。维护草稿模型自身的 KV 缓存，确保连续多轮草稿展开开销低廉。
3. **单次目标前向验证：** 将这 $K$ 个候选 token（加上最近一个已确认 token，共 $K+1$ 个输入）送入目标模型执行一次前向传播；逐位置与目标模型的采样 / argmax 结果比对。接收最长连续匹配前缀，在首个失配处替换为目标模型产出，并丢弃剩余草稿。同时**回滚（Roll back）**草稿模型的 KV 缓存以保持长度对齐。
4. **保持输出严格正确：** 在贪婪采样（`temperature == 0`）下，投机解码的输出 token 序列必须与同一批 Prompt 下的非投机路径**逐 token 完全一致（token-identical）**。（当 `temperature > 0` 时，采用标准拒绝采样公式——数学保证在于接受率与输出分布无偏，而非逐位完全一致。）
5. **与引擎其余模块整洁集成：** 目标模型继续保持原有的 Paged KV 架构；草稿模型可以使用更简单的连续 KV 缓存（因其体积极小），也可以维护独立的小型分页池。如果投机解码与 Chunked Prefill 或 Radix Cache 存在交互细节，请在报告中明确说明——投机路径仅需在 **decode** 阶段运行即可。

### 必选命令行参数（Required CLI）

| 参数标志 | 说明 |
| :--- | :--- |
| `--speculative-draft-model NAME` | 草稿模型的 HuggingFace ID（例如 `Qwen/Qwen3-0.6B`）。留空则禁用投机解码。 |
| `--speculative-num-draft-tokens K` | 每次目标验证前由草稿模型生成的候选 token 数（典型值 3–7）。 |

### 验收目标（Target）

使用 `bench_serving`（默认 WildChat 风格工作负载）与 `bench_accuracy`（MMLU）进行验证。满分需达成以下三项指标：

1. **管线功能与精度达标：** 投机解码输出正确——`Qwen/Qwen3-8B` 在 MMLU 上的准确率与非投机基线在统计噪声范围内一致（**$\pm 1\text{ pp}$** 以内）。
2. **平均接受长度 $> 2.0$：** 报告 `bench_serving` 在 `conc=1` 下的**平均接受长度（mean accept length）**，达标线为 **$\ge 2.0$**。同时展示平均接受长度随参数 $K$ 变化的扫描曲线。
3. **目标前向次数显著下降：** 埋点统计并报告“每生成一个 token 所需的目标模型前向传播次数”。非投机基线恒为 `1.0`；开启投机解码后该比值应接近 `1 / mean_accept_length`（远低于 `1.0`）。

### 加分项（Bonus）

从以下三项中**任选一项**冲刺加分：

- **（a）树状并行验证（Tree verification）：** 不再仅草拟单一线性 $K$ token 序列，而是构造候选**验证树**（每步取 top-k 分支，深度 $d$），通过正确构造树拓扑注意力掩码在单次批量目标前向中验证全部分支，并接收最长的有效根到叶路径。定量证明在可比目标前向开销下，其**平均接受长度高于线性草稿基线**。
- **（b）EAGLE-3：** 用消费目标模型末层隐状态的 [EAGLE-3](https://arxiv.org/abs/2503.01840) 风格草稿头替代独立的草稿小模型。与里程碑目标模型相匹配的公开 EAGLE-3 权重已托管于 [`AngelSlim/Qwen3-8B_eagle3`](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3)——直接加载该权重即可，无需自行训练。对比其与独立草稿小模型基线在平均接受长度和 TPOT 上的表现。
- **（c）端到端真实性能收益：** 在你自选的 `bench_serving` 配置上，实现 `conc=1` 场景下 **$\ge 20\%$ 的 TPOT 降低**。展示相对 Milestone 3 基线的对比数据，并解释为何你选择的 $K$ 是该配置下的最佳甜点（sweet-spot）。

---

## 赛道三（Track 3）—— 自主研究提案（Your Own Proposal）

第三条赛道是开放式的。正如课堂讨论所见，针对特定生产场景设计新的调度算法是一个非常自然的切入点（例如：SLO 感知优先级调度、Prefill/Decode 分离、多租户公平性、长输出优先调度、前缀缓存感知准入控制等）。算子内核（Kernel）优化或新型批处理策略同样有效——核心是挑选一个能够切实解决当前引擎中**可测量瓶颈**的问题。我们也欢迎不属于上述分类的创新提案，例如：权重量化或 KV 量化、结构化输出 / 受限解码（Constrained Decoding）、不同的注意力变体、带缓存状态的请求级重试、Multi-LoRA 服务等——只要你能用定量数据证明其价值即可。如有疑问，欢迎提前与课程团队沟通提案。

若选择 Track 3，你**必须**完整交付以下三项论证与实验：

1. **场景重要性的强定量论证：** 严禁针对“稻草人（strawman）”问题做优化。必须用真实工作负载、生产 trace、学术论文或线上数据证明你所针对的场景足够普遍、昂贵且重要，值得在系统层面做出改动。“有时用户会发送很长的提示词”是不够的；达到标准的论证方式应如：“在来自 X 的生产 trace 中，30% 的请求 Prompt 长度 $> 8\text{k}$ tokens，且它们贡献了 70% 的 TTFT p99 尾延迟。”
2. **明确的性能收益：** 相对 Milestone 3 默认基线，在目标场景下取得 **$\ge 20\%$** 的吞吐量提升 **或** 延迟改善（p50 或 p99 任选其一，但须明确声明所选指标）。
3. **非目标场景的回归分析（Regression analysis）：** 将修改后的引擎运行在可能受该优化拖累的**非目标场景**以及默认 `bench_serving` 负载上，证明其副作用**轻微且可接受**。例如：“我的新调度策略将工作负载 X 加速了 30%，而对工作负载 Y 仅造成 4% 的降速，处于单次运行波动噪声范围内。”

Track 3 的命令行参数由你的设计自行决定——请保持与引擎现有标志一致的命名规范（如 `--<thing>`、`--disable-<thing>`、`--<thing>-size N` 等），并在报告中逐一记录说明。

---

## 运行命令参考（Running）

```bash
# Track 1 — HiCache（多轮对话命中率悬崖演示）
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
    --mem-fraction-static 0.85 --page-size 32 \
    --prefill-chunk-size 512 --cpu-cache-size-gb 32

# Track 2 — 投机解码（Speculative decoding）
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
    --mem-fraction-static 0.85 --page-size 32 \
    --prefill-chunk-size 512 \
    --speculative-draft-model Qwen/Qwen3-0.6B \
    --speculative-num-draft-tokens 5
```

---

## 交付物（Deliverables）

### 实验报告（Report）

向 **Gradescope 提交一份 PDF 格式报告**。所有基准测试必须统一在 **NVIDIA L4 GPU** 上以 **`Qwen/Qwen3-8B`** 作为目标/服务模型运行（Track 2 草稿模型使用 `Qwen/Qwen3-0.6B`），以确保各份提交结果具有横向可比性。报告中需附上终端运行截图并将关键实验数据制表对比。

无论选择哪条赛道，实验报告都必须包含以下四个部分：

- **系统设计（Design）：** 你构建了什么？位于引擎代码库的哪个模块？依赖哪些关键不变量（例如：HiCache 的锁页内存与流同步约束；投机解码中草稿与目标模型的词表一致性与 KV 回滚；Track 3 所修改的调度器/算子边界）？
- **正确性验证（Correctness）：** 如何证明修改没有破坏引擎原有功能？MMLU 准确率在噪声范围内是最基础的证据；在适用场景下（如贪婪模式投机解码）应提供逐 token 完全一致的冒烟测试。
- **定量评估（Quantitative evaluation）：** 对应各赛道的达标指标——逐轮命中率对照表（Track 1）、平均接受长度与目标前向次数（Track 2），或“场景重要性 / 目标收益 / 非目标回归”三元组（Track 3）。
- **失败复盘与原因剖析（What didn't work, and why）：** 这是课程现阶段报告中最具价值的部分。如果你尝试了树状验证但发现接受长度的增益不足以抵消验证开销——请直白呈现；如果你的调度策略优化了一类负载却拖垮了另一类负载——请用数据展示。

### 各赛道验收速查表（Per-track quick-reference）

| 赛道 | 满分基准线（Full-credit bar） | 加分项（Bonus） |
| :--- | :--- | :--- |
| **1. HiCache** | 在 `multiturn` 上复现纯 GPU 命中率悬崖；证明开启 HiCache 后逐轮命中率恢复高位。 | 异步流重叠（`--hicache-overlap`）；端到端吞吐或 TTFT 显著净胜（$> 20\%$）。 |
| **2. Speculative decoding** | 管线功能完备，平均接受长度 $> 2.0$，每 token 目标前向次数显著下降，MMLU $\pm 1\text{ pp}$。 | 三选一：树状并行验证（更高接受长度）、EAGLE-3 草稿头，或 `conc=1` 下 TPOT 降低 $\ge 20\%$。 |
| **3. Your proposal** | 场景定量论证 + 目标场景提升 $\ge 20\%$ + 非目标场景回归分析。 | —（基线要求已更高；分析深度与工程严谨度决定额外评价。） |

---

## Lecture 19：期末项目展示（Project Presentations）指南

根据课程日程安排（**Lecture 19，Wed Jun 3**），各小组/同学将在结课日围绕 Milestone 4（或延伸研究课题）进行现场技术展示。一个高水准的系统工程展示建议围绕以下四条主线展开：

1. **核心瓶颈与系统不变量（1 分钟）：** 明确指出你在 L4 + Qwen3-8B 上观测到的具体硬件/调度瓶颈（如 27K token HBM 容量墙、单并发 GEMV 访存墙，或特定负载的尾延迟瓶颈），以及你所设计的系统不变量。
2. **架构改动与关键边界（2 分钟）：** 用清晰的模块交互图说明代码如何无侵入地叠加在 Milestone 3 的 `Chunked Prefill + RadixCache` 上，重点剖析一个最棘手的并发/状态边界（如异步 H2D 同步点、Draft KV 回滚 Off-by-One 等）。
3. **硬核定量对比（2 分钟）：** 展示 L4 实测对比表与曲线（`multiturn` 逐轮命中率悬崖对比、接受长度随 $K$ 变化与目标前向下降曲线，或 Track 3 定量三元组），避免只报单一均值而隐藏尾延迟或回归代价。
4. **“什么没有奏效”的消融复盘（1 分钟）：** 诚实剖析一个曾踩过的坑或负优化实验（如非锁页内存导致 `non_blocking=True` 退化、高并发下投机验证反超单步解码成本等），展现系统工程师对 Roofline 与底层硬件行为的真实洞察。
