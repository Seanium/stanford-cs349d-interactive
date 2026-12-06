Milestone 4（含 **Lecture 19 期末项目展示**）是 **CS349D-MiniEngine** 从教学骨架迈向生产级推理引擎的终局一跃。在 Milestones 1–3 完成连续批处理、静态分页 KV 池、`torch.compile` + CUDA Graphs、分块预填充与 Radix 前缀缓存之后，本讲将深入三条工业界前沿演进路线——**分层 KV 缓存（HiCache）**、**投机解码（Speculative Decoding）**与**自主系统提案（Track 3）**——并逐一拆解其硬件边界、数学推导、状态机不变量与端到端排错清单。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">Track 1 · HiCache 分层缓存</div>
    <p>突破 L4 上 27K tokens 的 HBM 容量墙：以锁页 CPU DRAM 承接 GPU 驱逐页，借助独立 CUDA Stream 异步重叠 H2D/D2H 传输，消除多轮命中率悬崖。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">Track 2 · 投机解码</div>
    <p>用 <code>Qwen3-0.6B</code> 串行草拟 $K$ 步，再由 <code>Qwen3-8B</code> 单次前向并行验证 $K+1$ 位；攻克 Draft KV 回滚 Off-by-One 与跨页回收，冲刺 Tree / EAGLE-3 加分。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">Track 3 · 自主系统提案</div>
    <p>以“场景定量动机 + 目标负载 ≥20% 收益 + 非目标回归审计”三元组为硬门禁，深入调度策略、自定义算子或量化压缩等开放前沿方向。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">Lecture 19 · 期末项目展示</div>
    <p>凝练瓶颈定位、系统不变量、消融曲线与“负优化复盘”，在结课课堂完成高密度的系统工程技术答辩。</p>
  </div>
</div>

---

## <span class="step-badge">1</span> 全栈定位与 Milestone 3 基线铁律

在动手设计 M4 任何赛道之前，必须锚定当前系统栈的真实硬件与代码基线。**官方明确规定：所有赛道必须叠加在完整的 Milestone 3 默认引擎（`Chunked Prefill + RadixCache` 开启）之上**，严禁通过 `--disable-radix-cache` 或 `--prefill-chunk-size 0` 简化状态管理。原因很简单：生产引擎中的长上下文缓存、分块调度与高阶加速特性必须协同共存，一旦关闭 M3 基础设施，所测吞吐与显存余量便失去工程可比性。

在统一实验平台 **NVIDIA L4 (24 GB VRAM)** 与 **`Qwen/Qwen3-8B`**（$L=36$ 层，$H_q=32$，$H_{kv}=8$，$d_h=128$，BF16）下，系统资源预算高度紧凑：

$$\text{Bytes}_{\text{tok}} = 2 \times 36 \times 8 \times 128 \times 2\text{ B} = 147{,}456\text{ B} = 144\text{ KiB/token}$$

当 `--mem-fraction-static 0.85 --page-size 32` 时，单页体积为 $32 \times 144\text{ KiB} = 4.5\text{ MiB}$。扣除约 $16.4\text{ GiB}$ 模型权重后，GPU KV 池仅余约 $4.0\text{ GiB}$，即约 $847$ 页（扣除 `SCRATCH_PAGE = 0` 后仅 **$846$ 个可用页 $\approx 27{,}072$ tokens**）。这组硬物理常数同时催生了 M4 的两大核心矛盾：
1. **容量墙（Capacity Wall）：** 多轮对话并发稍高，活跃上下文工作集立刻突破 $27\text{K}$ tokens，触发纯 HBM Radix 缓存的循环驱逐（Track 1 靶点）。
2. **带宽墙（Memory-Bandwidth Wall）：** 低并发 Decode 每次只推进 1 个 token，读取 $16.4\text{ GiB}$ 权重仅做 $\approx 16.4\text{ GFLOPs}$ 计算，算术强度 $I \approx 1\text{ FLOP/Byte}$，远低于 L4 的屋顶线拐点 $B_{\text{ridge}} = \frac{121\text{ TFLOPS}}{300\text{ GB/s}} \approx 403$（Track 2 靶点）。

---

## <span class="step-badge">2</span> Track 1 深度拆解：HiCache 分层 KV 缓存（GPU + CPU）

### 硬件带宽边界：为什么 H2D 重载比从头 Prefill 快？

HiCache 是否值得做，本质上是一道 **PCIe 传输时间 vs GPU 重计算时间** 的硬件账。假设待恢复的命中前缀长度为 $L$ 个 token，则其在 BF16 下的 KV 体积为：

$$V_{\text{KV}}(L) = L \times 144\text{ KiB} \approx 1.406 \times 10^{-4} \cdot L\text{ GiB}$$

若通过 PCIe x16 通道从主机内存 H2D 拷贝回显存（PCIe Gen4 x16 实测有效带宽约 $24\text{–}26\text{ GB/s}$，PCIe Gen5 x16 约 $50\text{ GB/s}$），传输延迟为：

$$T_{\text{H2D}}(L) = \frac{V_{\text{KV}}(L)}{B_{\text{PCIe}}}$$

而在 L4 上对这 $L$ 个 token 从头执行一次 Prefill（忽略较小开销的 RMSNorm/RoPE），线性层与自注意力总计算量为：

$$\text{FLOPs}_{\text{prefill}}(L) \approx 2 N_{\text{param}} L + 4 \cdot L_{\text{layers}} \cdot H_q \cdot d_h \cdot L^2 = 1.638 \times 10^{10} L + 5.898 \times 10^{5} L^2$$

注意两者的量纲差异：$T_{\text{H2D}}(L)$ 随 $L$ **线性**增长，而自注意力重算开销含 **$O(L^2)$ 二次项**，且受限于 L4 约 $121\text{ TFLOPS}$ 理论峰值（实际内核有效算力通常在 $60\text{–}90\text{ TFLOPS}$）。当 $L = 8{,}192$ tokens 时，KV 体积为 $1.125\text{ GiB}$，PCIe Gen4 x16（$25\text{ GB/s}$）仅需约 **$45\text{ ms}$**（Gen5 下约 $22.5\text{ ms}$）；而从头重算需约 $173.8\text{ TFLOPs}$，在 $75\text{ TFLOPS}$ 有效算力下耗时约 **$2.32\text{ s}$**——差出整整 **50×**。使用下方交互器调节上下文长度与压缩倍率，可以直观对比不同存储层级的延迟边界。

<div class="interactive-widget" data-widget="cs349d-hicache-tier"></div>

### `HiRadixTree` 状态机与内存池架构

扩展 `miniengine/radix_cache.py` 时，推荐引入清晰的层级枚举与状态字段（例如在 `RadixNode` 上增加 `tier: Literal["GPU", "CPU"]` 与 `cpu_pages: list[int]`），将整个两层树的状态流转严格约束如下：

```text
                       [新请求 match_prefix(tokens)]
                                    │
            ┌───────────────────────┴───────────────────────┐
            ▼ (命中 GPU 节点)                                ▼ (命中 CPU 节点)
   直接返回 gpu_pages                                1.向 GPU Pool 申请空页 (可能触发 GPU LRU 驱逐)
   inc_lock_ref(last_node)                          2.inc_lock_ref 锁定路径，防刚升入即被抢占
                                                    3.H2D 异步拷贝 cpu_pages ──▶ new_gpu_pages
                                                    4.记录 cudaEvent; 重指向 node.tier = "GPU"
                                                    5.释放旧 cpu_pages 回 CPU 空闲链表
            │                                               │
            └───────────────────────┬───────────────────────┘
                                    ▼
             GPU Pool 空间不足触发 radix_cache.evict(deficit)
                                    │
       选中 GPU 上无子节点且 ref_count == 0 的最老 LRU 叶子节点
                                    │
         ┌──────────────────────────┴──────────────────────────┐
         ▼ (CPU Pool 空页充足)                                   ▼ (CPU Pool 已满)
  1.向 CPU Pool 申请 cpu_pages                           先在 CPU 层按 LRU 逐出最老叶子
  2.D2H 异步拷贝 gpu_pages ──▶ cpu_pages                 (彻底丢弃，归还 cpu_pages)
  3.更新 node.tier = "CPU", node.pages = []              再执行左路 D2H 降级
  4.D2H 完成后释放 gpu_pages 回 GPU Pool
```

### 为什么必须使用 `pin_memory=True` 与独立 `copy_stream`？

在实现 `--cpu-cache-size-gb N` 与 `--hicache-overlap` 时，以下两个底层 CUDA 行为决定成败：

1. **非锁页内存（Pageable Host Memory）会静默退化为同步拷贝：** 操作系统随时可能将普通 `malloc` 分配的主机页换出到磁盘或迁移物理页帧，GPU DMA 引擎无法直接对非锁页内存寻址。如果 CPU 池张量没有设置 `pin_memory=True`（或调用 `.pin_memory()`），调用 `tensor.to("cuda", non_blocking=True)` 时，CUDA 驱动会在背后先分配临时锁页中转区（Bounce Buffer），执行一次额外的 **CPU 内存拷贝** 并**阻塞当前线程直至 DMA 完成**——不仅 `--hicache-overlap` 完全失效，有效带宽还会暴跌一半。预分配形状严格为 `(num_cpu_pages, page_size, num_kv_heads, head_dim)`、且 `pin_memory=True` 的 CPU 池是实现零中转异步 DMA 的硬前提。
2. **双流同步与生命周期安全（`copy_stream` + `cudaEvent`）：**
   - **H2D 升级同步（防计算读取未就绪页）：** 发起 H2D 拷贝必须在 `copy_stream` 上等待当前分配页的上一轮写释放事件（若有），拷贝结束后在 `copy_stream` 上 `event.record(copy_stream)`；随后计算流（`torch.cuda.current_stream()`）在启动 `paged_batched_prefill` 前调用 `compute_stream.wait_event(event)`，**仅阻断 GPU 内核发射依赖，无需 CPU 侧调用 `synchronize()` 卡死调度器线程**。
   - **D2H 降级同步（防覆写正在外传的 GPU 页）：** 这是一个极易被忽略的数据竞争！当某请求刚完成计算释放页面或即将被驱逐时，D2H 拷贝必须在 `copy_stream` 上等待计算流完成对该页的写入（`copy_stream.wait_event(compute_done_event)`）；更关键的是，**在 D2H 拷贝尚未完成之前，严禁将对应的 GPU 物理页归还给 `KVMemoryPool._free`**！一旦提前归还，下一批请求的 `index_copy_` 或 `append_paged_kv_cache` 就会在 DMA 读出期间直接覆写该页，造成 CPU 池中存入“半新半旧”的损坏 KV。正确做法是维护一个待释放队列 `pending_d2h_frees: list[tuple[torch.cuda.Event, list[int]]]`，每次 `step()` 开头轮询 `event.query()`，确认 DMA 完成后再调用 `pool.free(...)`。

### `bench_cache --workload multiturn` GPU 悬崖精算

要按要求复现“第 1 轮 $\ge 70\%$ 骤降至末轮 $< 20\%$”的清晰悬崖，只需让并发会话的总累积工作集 $W(t)$ 在中途跨越 L4 的 $27{,}072$ tokens 上限：
- 在 `bench_cache.py` 中，每个会话初始系统提示约 $100$ tokens，每轮用户提问 + 模型输出（如 `--max-tokens 128`）新增约 $\Delta L \approx 160$ tokens。
- 若设置 `--num-sessions 32 --concurrency 32 --turns-per-session 8 --max-tokens 128`：第 1 轮全机工作集仅 $32 \times 260 \approx 8.3\text{K} \ll 27\text{K}$，全部稳居 HBM，第 1 轮（即第 2 轮对话请求）前缀命中率 $\ge 75\%$；到第 6–8 轮时，工作集膨胀至 $32 \times (100 + 7 \times 160) \approx 39\text{K} > 27\text{K}$，每一轮最先到达的会话刚恢复前缀就会把尾部其它活跃会话的缓存页挤出 HBM，引发典型的 **LRU Thrashing**，末轮命中率直跌至 $20\%$ 以下。
- 开启 `--cpu-cache-size-gb 32` 后（在 `page_size=32` 下约可容纳 $7{,}100+$ 页 $\approx 227\text{K}$ tokens，接近 GPU 池 $8.4\times$；若需严格满足 $\ge 10\times$ GPU 池可设为 `--cpu-cache-size-gb 42` 或调整 `--mem-fraction-static 0.80`），全轮次工作集完全落入 CPU 层，末轮命中率立即恢复至高位。

<div class="callout" markdown="1">
<strong>Track 1 工程防坑核心守则</strong>

- **避免大张量碎拷贝：** 在 `KVMemoryPool` 与 CPU 池之间按单页循环逐层拷贝（36 层 × $N$ 页 = 极多小 `cudaMemcpyAsync` 调用）会导致严重的驱动发射延迟。将每页 $L$ 层打包为连续页槽或合并邻接物理页批量拷贝（`non_blocking=True`），可将 H2D/D2H 有效吞吐从数 GB/s 拉升至接近 PCIe 理论上限。
- **锁引用与 CPU 槽位一致性：** 一旦节点被降级到 CPU，`node.pages` 必须清空、仅保留 `cpu_pages`；升级回 GPU 时，先成功分配 GPU 页并加锁，再释放 CPU 页，严禁出现同一份 KV 同时占着两边池子却未计入容量统计的“幽灵页”。
</div>

---

## <span class="step-badge">3</span> Track 2 深度拆解：投机解码（Speculative Decoding）

### 算术强度与 Roofline 加速模型

在单请求解码（`conc=1`）时，每生成 1 个 token，目标模型 `Qwen3-8B` 必须把 $16.4\text{ GiB}$ 权重从 HBM 搬入片上缓存一次，L4 ($300\text{ GB/s}$) 理论极限单步约需 $55\text{ ms}$，但实际运算核心在每个矩阵乘里几乎全程处于等待显存的空闲状态。当一次验证前向传入 $K+1$ 个候选 token（如 $K=5 \implies 6$ 个 token）时，**权重的读取字节数几乎完全不变，仅需多算 6 组向量乘**——在 $B \cdot (K+1) \ll B_{\text{ridge}} \approx 403$ 区间内，验证耗时 $T_{\text{verify}}(1, K+1) \approx T_{\text{target}}(1, 1)$！

设草稿模型单 token 平均接受概率为 $\alpha \in (0, 1)$，草稿步数为 $K$，单步草稿与单步目标验证耗时比为 $c = T_{\text{draft}} / T_{\text{target}}$。利用截断几何分布期望公式（每次即使 0 个草稿被接受，目标模型仍会给出 1 个纠正 token，因此产出范围为 $1 \dots K+1$）：

$$\mathbb{E}[\tau] = \sum_{i=0}^{K-1} \alpha^i (1-\alpha)(i+1) + \alpha^K (K+1) = \frac{1 - \alpha^{K+1}}{1 - \alpha}$$

由此直接导出两项核心验收指标的理论解析式：

$$\text{TargetForwards/Token} = \frac{1}{\mathbb{E}[\tau]} = \frac{1 - \alpha}{1 - \alpha^{K+1}}, \qquad \text{Speedup}(K) = \frac{\mathbb{E}[\tau]}{K \cdot c + 1} = \frac{1 - \alpha^{K+1}}{(1 - \alpha)(K \cdot c + 1)}$$

使用下方交互实验台调节 $\alpha$、$K$ 与 $c$，观察为什么当 $K$ 过大时，$\alpha^{K+1}$ 边际增量趋零而草稿串行代价 $K \cdot c$ 线性增长，从而形成明确的最优甜点 $K^*$。

<div class="interactive-widget" data-widget="cs349d-spec-lab"></div>

### 无损验证数学：贪婪一致与拒绝采样

Track 2 要求区分两种采样模式的正确性保证：

1. **贪婪模式（`temperature == 0`）：** 目标模型在位置 $j \in \{0, \dots, K-1\}$ 输出分布 $p_j$，确定性选择 $x_j^* = \arg\max p_j$。由于验证是并行因果前向，第 $j$ 位输出的 $p_j$ 与非投机解码到同一前缀时算出的概率分布（在 BF16 数值误差内）一致；只要严格从左到右比对 $\tilde{x}_{j+1} == \arg\max p_j$，并在首次失配位置采用 $\arg\max p_j$，**输出流在逻辑上必然与非投机路径逐 token 完全一致**（这也是最强的冒烟单元测试）。
2. **随机采样（`temperature > 0`）：** 设草稿模型在生成第 $j$ 个候选 token $\tilde{x}$ 时记录其归一化概率分布 $q_j$，目标模型验证给出 $p_j$。以概率 $\min\bigl(1, p_j(\tilde{x})/q_j(\tilde{x})\bigr)$ 接受 $\tilde{x}$；若在首次被拒绝的位置，从归一化残差分布中重采样修正 token：

$$p'_j(x) = \frac{\max\bigl(0,\; p_j(x) - q_j(x)\bigr)}{\sum_y \max\bigl(0,\; p_j(y) - q_j(y)\bigr)}$$

可以严格验证任意词表元素 $x$ 的边缘生成概率之和：

$$P(\text{output} = x) = q_j(x)\min\left(1, \frac{p_j(x)}{q_j(x)}\right) + \left(1 - \sum_y \min(q_j(y), p_j(y))\right) p'_j(x) = p_j(x)$$

这在数学上严格保证了随机采样下的输出分布与纯目标模型完全无偏等价。

### Draft KV 回滚 Off-by-One 不变量与 Target Paged KV 分配

在 MiniEngine 的 `engine.py`（`_PagedState(page_table, cache_seq_len)`）中实现投机解码时，**90% 的隐蔽乱码与内存泄漏 Bug 都发生在验证后的长度同步与页表裁切阶段**。下面逐拍追踪一轮完整验证（设验证前已确认历史长度为 $S$，最后一个已确认 token 位于序列索引 $S-1$，尚未写入新轮次 KV；或者刚完成首 token 采样时，首 token 已生成但尚未执行下一步 KV 写入——MiniEngine 中通常做法是：每条处于运行态的请求维持 `cache_seq_len` 等于**已写入 KV 池中的历史 token 总数**，而 `r.output_ids[-1]` 是刚刚采样出、尚未进入 KV 池的最新 token）。

以 MiniEngine 的实际惯例（`cache_seq_len = S`，最新已确认 token $x_{\text{last}}$ 尚未写入 KV 池）为例，设草稿步数 $K = 4$：

```text
验证前状态:
  已写入 Target KV 长度 = S (槽位 0 .. S-1)
  待消费的已确认末位 token = x_last (对应绝对位置 S)

Phase 1 · Draft 展开 (K = 4 步):
  对 x_last 在位置 S 执行草稿前向 -> 写入 Draft KV[S], 采样草稿 d_1
  对 d_1    在位置 S+1 执行草稿前向 -> 写入 Draft KV[S+1], 采样草稿 d_2
  对 d_2    在位置 S+2 执行草稿前向 -> 写入 Draft KV[S+2], 采样草稿 d_3
  对 d_3    在位置 S+3 执行草稿前向 -> 写入 Draft KV[S+3], 采样草稿 d_4
  => 此时 Draft KV 有效长度 = S + 4 (槽位 0 .. S+3)，待送入目标验证序列为 [x_last, d_1, d_2, d_3, d_4] (共 K+1 = 5 个 token!)

Phase 2 · Target 单次批量验证 (K + 1 = 5 个查询位置):
  1. Target 分配物理页至容纳 S + K + 1 = S + 5 个槽位:
     need_pages = pool.pages_needed(S + 5)
     若 need_pages > len(state.page_table): 申请差额物理页
  2. 传入 tokens = [x_last, d_1, d_2, d_3, d_4], positions = [S, S+1, S+2, S+3, S+4]
     Target 写入 KV 槽位 S .. S+4，输出 logits[0..4] 对应 p_1..p_5

Phase 3 · 接受判断与双端回滚:
  情形 A (部分接受 a = 2 < K): d_1, d_2 接受; d_3 被拒绝并从 p_3 替换为纠正 token c_3
    - 本轮共推进 a + 1 = 3 个新 token: d_1, d_2, c_3
    - Target KV 有效槽位应保留 0 .. S+2，即新 cache_seq_len = S + 3 (注意: x_last 占 S, d_1 占 S+1, d_2 占 S+2)
    - Target 页回收: keep_pages = pool.pages_needed(S + 3); 若 len(page_table) > keep_pages，立刻将尾部多余物理页 pool.free()!
    - Draft 回滚: Draft KV 截断至 S + 3 (保留 x_last, d_1, d_2 的 KV)，下轮草稿从 c_3 (位置 S+3) 起步！

  情形 B (全部接受 a = K = 4): d_1..d_4 全对，额外从 p_5 采样 bonus token b_5
    - 本轮共推进 K + 1 = 5 个新 token: d_1, d_2, d_3, d_4, b_5
    - Target KV 有效槽位保留全部 0 .. S+4，新 cache_seq_len = S + 5，无需释放物理页
    - ★ 致命陷阱 (Draft 少 1 位!): Draft 在 Phase 1 只算到了 d_3 (槽位 S+3)，d_4 (槽位 S+4) 根本还没写进 Draft KV!
    - 正确处理: 下一轮 Draft 展开前，必须将 [d_4, b_5] (或先补跑 d_4 再以 b_5 起步) 送入草稿模型更新 Draft KV[S+4]，使 Draft 与 Target 严格重新对齐在 S + 5！
```

上述情形 B 中的“Draft 落后 1 个位置”是最经典的 Off-by-One 隐患：若直接拿 `b_5` 在位置 `S+4` 或 `S+5` 送入草稿模型而跳过了 `d_4` 的 KV 计算，RoPE 位置或注意力上下文就会缺掉 `d_4`，导致后续所有草稿概率坍塌、接受率暴跌。

### 两大高分加分方向对比

| 加分路线 | 核心机制 | 关键工程挑战 | 预期表现特征 |
| :--- | :--- | :--- | :--- |
| **（a）SpecInfer 树状验证** | 每步草拟保留 Top-k 分支构建前缀树（如 8–16 节点），拉平后构造**自定义树因果掩码**单次送入 Target 验证 | FlashInfer/FlashAttention 默认仅支持线性因果掩码，树验证常需专用自定义 Mask Attention 内核或分块树掩码组装；需注意 L4 上树节点过多导致 Verify 从内存受限转为算力受限 | 平均接受长度显著高于同深度线性草稿；需精细权衡树宽与验证时间 |
| **（b）EAGLE-3（`AngelSlim/Qwen3-8B_eagle3`）** | 抛弃独立 0.6B 模型，在目标模型外挂轻量级草稿头，直接融合目标模型深浅层隐藏状态（Hidden States）预测下一 token | 需改造 `CausalLM.forward` 返回/缓存目标模型中间层与末层隐状态；每次 Verify 后需把**被接受位置对应的真实目标隐状态**精确截取并喂回 EAGLE-3 头，回滚逻辑更紧凑 | 草稿步耗时远低于独立 0.6B（$c$ 更小），且对齐目标分布更紧密，通常获得最高的净端到端 TPOT 降幅 |

---

## <span class="step-badge">4</span> Track 3 自主提案与 Lecture 19 项目展示指导

### Track 3 高胜算方向与“量化三元组”模板

Track 3 的关键在于避开“只改一个启发式阈值”的浅层改动，真正针对 Milestone 3 引擎中的结构性瓶颈提出改进。以下三类方向最容易满足 **“场景实证 + $\ge 20\%$ 收益 + 回归可控”** 的三元组标准：

1. **SLO 感知 / 前缀亲和优先级调度（Scheduler 层）：**
   - *动机：* 混合到达工作负载（短交互对话 + 长 RAG 分析）下，FCFS 调度会导致长请求队头阻塞（Head-of-Line Blocking），拖垮短请求的 TTFT p99；或者无序调度导致相同前缀的请求被拆散驱逐。
   - *实现：* 在 `scheduler.py` 中引入老化防饥饿的多级队列（SJF / Slack-aware）或按 Radix 命中率重排 `waiting` 队列的 Cache-Aware 调度器。
   - *回归审计：* 验证极长请求或无共享请求在默认 WildChat 下的尾延迟惩罚（如通过动态 Aging 权重保证零饥饿）。
2. **FP8 / INT8 KV Cache 在线量化（Memory & Bandwidth 层）：**
   - *动机：* 在 L4 上 `Qwen3-8B` KV 池仅能存 27K tokens，且长上下文 Decode 阶段逐步转为 KV 带宽受限。
   - *实现：* 将 `KVMemoryPool` 存储格式改为 `int8` / `float8_e4m3fn` + per-head/per-page 缩放因子（`scale`），容量直接翻倍至 ~54K tokens，同时削减一半 Decode KV 读取带宽。
   - *回归审计：* 必须严测 MMLU / GSM8K 精度损失（如控制在 $\pm 1\text{ pp}$ 以内），以及量化/反量化带来的短序列算子开销。
3. **受限结构化解码（FSM / Grammar-Guided Constrained Decoding）：**
   - *动机：* Agent 与工具调用场景中大量请求要求严格 JSON Schema 输出。
   - *实现：* 基于有限状态机（FSM）与预编译词表掩码表，在 `sampler.py` 前用向量化 Bitmask 屏蔽非法 token logits，并实现 Jump-Forward（确定性语法固定字符直接跳过前向）。
   - *回归审计：* 检查掩码构建 CPU 开销是否阻塞 CUDA 异步流水线，以及非结构化自由生成请求的零退化。

### Lecture 19（Project Presentations）展示工程架构

在 **Lecture 19（Wed Jun 3）** 的最终展示中，评委与同学更看重**系统因果链的闭环**，而非单纯罗列漂亮数字。建议按如下节奏组织 5–6 页幻灯片：
- **Slide 1（Motivation & Bottleneck）：** 用单张 Roofline 或显存容量剖析图锁定问题（例如：L4 27K token 墙 / `conc=1` 1 FLOP/B）。
- **Slide 2（Architecture & Invariants）：** 标出在 `miniengine/` 中修改的精确文件边界，并用 2–3 条加粗不变量概括并发安全与状态一致性（如 `inc_lock_ref`、D2H 延迟释放、Draft 回滚位置对齐）。
- **Slide 3（Primary Quantitative Win）：** 呈现核心对照表或折线图（Track 1 逐轮悬崖对比、Track 2 扫描 $K$ 的接受长度与前向比、Track 3 目标 $\ge 20\%$ 收益）。
- **Slide 4（Correctness & Non-Target Regression）：** 亮出 MMLU $\pm 1\text{ pp}$ / Greedy 逐 token 一致性结果，以及“跨场景没有搞坏其它指标”的回归审计表。
- **Slide 5（What Didn't Work & Profiler Evidence）：** 展示一张 NSight Systems 截图或一次失败调参数据，解释底层根因。

---

## <span class="step-badge">5</span> 跨 M1–M4 端到端调试与性能审计清单

当模型输出在复杂并发下偶尔崩坏，或优化后吞吐不升反降时，按以下四项铁律逐层排查，能在 15 分钟内定位 95% 的问题：

<div class="callout" markdown="1">
<strong>MiniEngine M1–M4 终极调试与剖析检查清单（Debugging & Profiling Checklist）</strong>

1. **数值等价与 MMLU 精度防线：** 开启任何优化后，先用单请求 `temperature=0` 跑通 20 条样本与基线比对输出文本；若出现首尾不一致，立即在 `engine.py` 打印 `logits` 张量并与基线逐位置比对最大绝对误差（BF16 下应 $\le 10^{-2}$）。随后运行 `python -m benchmark.bench_accuracy --dataset mmlu --num-samples 200` 守住 $\pm 1\text{ pp}$ 门禁。
2. **物理页守恒与引用计数泄漏审计（Invariant Check）：** 在 `scheduler.py` 每个空闲间隙或 `reset()` 时加入如下断言，立刻捕获任何“僵尸页”或“双重释放”：
   $$\text{pool.num\_free} + \text{gpu\_pages\_in\_radix\_tree} + \sum_{r \in \text{running}} |\text{state}(r).\text{page\_table}| + |\text{pending\_d2h\_pages}| \equiv \text{pool.num\_pages} - 1$$
   同时验证处于空闲状态时树中所有节点 `node.ref_count == 0`。
3. **NSight Systems 异步流重叠验证（针对 HiCache `--hicache-overlap`）：** 运行 `nsys profile -o hicache_trace --trace=cuda,nvtx ...`，在 Nsight GUI 中观察两条时间线：若在主机侧或流之间看到高频 `cudaStreamSynchronize`、或者 `CUDA memcpy HtoD` 标记为 `Pageable` 且与 `Compute` 串行排成一字长蛇阵，说明缺失 `pin_memory=True` 或误触隐式同步（如 `.item()` / 跨流缺事件）。真正的重叠应表现为 H2D/D2H DMA 引擎通道与 SM 计算通道在时间轴上**上下并行对齐**。
4. **投机解码边界高压压测：** 故意设置极小页大小 `--page-size 16` 与接近 $K$ 倍数的输入长度（如 $S = 14, K = 5$，强制单次 Verify 跨越页边界 $16$），连续触发全部接受（$a=K$）、全拒绝（$a=0$）与中途拒绝（$0 < a < K$），重点检查 `page_table` 长度是否严格等于 `pool.pages_needed(cache_seq_len)`。
</div>

---

## <span class="step-badge">6</span> 深度推导与实战自测思考题

{% details 思考题 1（Track 1 HiCache）：计算 L4 上 8K 上下文从 CPU Pinned Memory H2D 重载与从头 Prefill 重算的延迟对比，并解释为何非锁页内存会摧毁 `--hicache-overlap`？ %}

**解析：**
1. **定量对比（以 `Qwen/Qwen3-8B` + NVIDIA L4 为例，$L = 8{,}192$ tokens）：**
   - **KV 数据体积：** 前文推导单 token 全层 BF16 KV 占 $144\text{ KiB}$，则 $8{,}192$ tokens 共需搬运：
     $$V_{\text{KV}} = 8{,}192 \times 144\text{ KiB} = 1{,}179{,}648\text{ KiB} = 1.125\text{ GiB} \approx 1.208\text{ GB}$$
   - **PCIe H2D 重载时间：** 在 PCIe Gen4 x16 实测单向有效带宽约 $25\text{ GB/s}$ 下，传输时间为 $1.208 / 25 \approx \mathbf{48.3\text{ ms}}$（在 PCIe Gen5 x16 约 $50\text{ GB/s}$ 服务器上仅约 **$24.2\text{ ms}$**）。
   - **从头 Prefill 重算时间：** `Qwen3-8B` 线性投影与逐层 MLP 计算量约 $2 \times 8.19 \times 10^9 \times 8{,}192 \approx 134.2\text{ TFLOPs}$，加上 36 层因果注意力 $2 \times 36 \times 32 \times 128 \times 8{,}192^2 \approx 19.8\text{ TFLOPs}$（考虑因果下三角减半），总计约 $154\text{ TFLOPs}$。即便 L4 跑到高负载 $80\text{ TFLOPS}$ 有效算力，重算仍需 $154 / 80 \approx \mathbf{1.93\text{ s}}$。H2D 重载相比重算快 **~40×**（Gen5 下快 **~80×**），且越长上下文由于重算存在 $O(L^2)$ 项，优势越悬殊。
2. **为何非锁页内存摧毁异步重叠：**
   GPU DMA 控制器直接通过物理地址访问主机 RAM。普通 `torch.empty(...)` 分配的可分页（Pageable）内存可能被 OS 随时换页或改变物理页框映射，因此 CUDA 驱动禁止直接从其发起异步 DMA。当检测到目标/源地址非锁页时，`cudaMemcpyAsync` 会在内部**同步阻塞 CPU 调用线程**：先由 CPU 将数据拷入驱动预留的 Pinned Staging Buffer，再启动 DMA，直到整块数据拷完才返回控制权——这不仅剥夺了 CPU 发射后续计算 kernel 的重叠机会，还额外引入一次 CPU 内存带宽拷贝瓶颈。

{% enddetails %}

{% details 思考题 2（Track 2 投机解码）：精确追踪一轮 $K=4$ 投机验证（`page_size=16`，初始 `cache_seq_len=14`）在 $a=2$（部分接受）与 $a=4$（全部接受）两种边界下，Target `PagedState` 的物理页变化与 Draft KV 回滚位置 %}

**解析：**
验证前状态：`cache_seq_len = 14`，`page_table` 含 $\lceil 14/16 \rceil = 1$ 个物理页（记为 `[p0]`，已使用槽位 `0..13`）。最新已确认 token $x_{\text{last}}$ 位于位置 `14`（尚未写入 KV）。

1. **Draft 展开与 Target 验证前分配：**
   - Draft 模型依次消费 $x_{\text{last}}, d_1, d_2, d_3$（分别在位置 `14, 15, 16, 17`），写入 Draft KV 槽位 `14..17`，产出 4 个候选 `d_1..d_4`。
   - Target 需一次验证 `[x_last, d_1, d_2, d_3, d_4]` 共 $K+1 = 5$ 个 token（对应位置 `14..18`）。
   - 验证前总长度将暂时达到 $14 + 5 = 19$，需页数 $\lceil 19/16 \rceil = 2$。因此 Target 向 `KVMemoryPool` 申请 1 个新页 `p1`，`page_table` 变为 `[p0, p1]`，将 5 个 KV 分别写入 `p0[14..15]` 和 `p1[0..2]`。
2. **情形 A（部分接受 $a=2$，$d_3$ 被拒并替换为 $c_3$）：**
   - 本轮共确认 $a+1 = 3$ 个新 token（$d_1, d_2, c_3$），其中 $x_{\text{last}}$ 占位置 `14`、$d_1$ 占 `15`、$d_2$ 占 `16`（共 `17` 个历史 KV 已有效），而 $c_3$ 作为新 `x_last` 待下一轮写入位置 `17`。
   - Target 真实 `cache_seq_len` 应回滚为 $14 + 3 = \mathbf{17}$。所需物理页数为 $\lceil 17/16 \rceil = 2$，因此 `p1` 仍需保留（槽位 `0` 存着 $d_2$）。*(注：若在 $a=0$ 时，真实长度仅回退到 $14 + 1 = 15$，所需页数 $\lceil 15/16 \rceil = 1 < 2$，此时**必须将 `p1` 退回 `KVMemoryPool.free([p1])`**，否则触发永久页泄漏！)*
   - Draft KV 长度必须截断回 `17`（保留 `0..16`），下轮从位置 `17` 喂入 $c_3$。
3. **情形 B（全部接受 $a=4$，额外采样 Bonus token $b_5$）：**
   - 本轮推进 $4 + 1 = 5$ 个新 token（$d_1..d_4, b_5$），Target 刚刚写入的槽位 `14..18`（含 $x_{\text{last}}$ 与 $d_1..d_4$）全部有效！Target `cache_seq_len` 更新为 $14 + 5 = \mathbf{19}$，保留 `[p0, p1]`。
   - **关键回滚/补齐操作：** 此时 Draft KV 只算到了位置 `17`（仅包含到 $d_3$），**缺失了位置 `18` 的 $d_4$**！因此在下一轮 Draft 展开循环开始前，必须先以位置 `18` 为输入补算一次 $d_4$ 的 Draft KV（更新至长度 `19`），然后再从位置 `19` 喂入 $b_5$ 开始新一轮 4 步草稿。

{% enddetails %}

{% details 思考题 3（系统边界耦合分析）：为什么在 `conc=16` 下开启 $K=5$ 投机解码常常反而降低吞吐？如果 Track 1 在高并发 H2D 升级时忘记先调用 `inc_lock_ref` 再分配 GPU 页，会发生什么灾难？ %}

**解析：**
1. **`conc=16` 投机解码吞吐反转机理：**
   - 当批大小 $B = 16$、草稿步数 $K = 5$ 时，每次 Target 验证前向的总 query token 数暴涨至 $16 \times 6 = 96$，线性层 GEMM 与 KV 读写迅速脱离单纯的 launch-bound 区域，向计算/带宽混合瓶颈过渡，导致 $T_{\text{verify}}(16, 6)$ 明显高于单步普通解码 $T_{\text{target}}(16, 1)$；
   - 与此同时，草稿模型串行跑 $K=5$ 步在 $B=16$ 下的计算与草稿 KV 维护耗时同步上升，且被拒绝的候选 token 白白消耗了 GPU 计算周期与显存带宽；再加上 0.6B 草稿模型权重及其 KV 挤占了本就紧缺的 L4 HBM KV 池空间（削减最大并发度），高并发下投机解码往往得不偿失。因此生产引擎通常**动态阈值关闭投机解码**（仅在 $B \le 4$ 或算力空闲时开启）。
2. **HiCache 升级顺序错位引发的页覆写死循环（Livelock / Corruption）：**
   - 假设请求 $R_1$ 命中了驻留在 CPU 的前缀节点 $N$（含 100 页），若代码**先向 `KVMemoryPool` 申请 100 个 GPU 页，后对 $N$ 调用 `inc_lock_ref`**（或者在 H2D 升级过程中未锁定 $N$ 的祖先/自身）：
     1. 申请第 50 页时 GPU 空闲页耗尽，触发 `radix_cache.evict()`；
     2. 极端情况下，若并发请求 $R_2$ 正好释放了节点 $N$ 或其父路径，由于 $R_1$ 尚未加锁，LRU 可能把刚刚分配并升了一半的页面重新选中降级回 CPU，甚至造成“一边申请一边把同一棵子树刚放回的页踢走”的**活锁/抖动**；
     3. 更严重的是，若两个并发请求同时命中 CPU 节点 $N$ 而缺乏升级状态标记（如 `is_promoting` 或调度器锁保护），双方会重复分配两份 GPU 页并发起两次冗余 H2D 拷贝，最终在 `insert_and_return` 或指针覆盖时踩踏在途请求正在读取的物理页号。因此标准顺序必须是：**持有调度器状态锁完成节点升级占位 + `inc_lock_ref` 锁定路径 $\to$ 申请足够 GPU 页（驱逐其它无关冷节点） $\to$ 提交异步 H2D 并绑定事件**。

{% enddetails %}
