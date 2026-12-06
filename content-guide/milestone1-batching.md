Milestone 1（对应 **Lecture 04 PA 实验课**）是整个 **CS349D-MiniEngine** 演化谱系的起点。它的工程任务看似克制——只修改 `scheduler.py`、`engine.py` 和 `model.py` 三个文件，不引入内存池，也不写自定义 CUDA 算子——但它一次性确立了 LLM 推理引擎的两条核心边界：**① 异步 HTTP I/O 与同步 GPU 调度的线程解耦模型**，以及 **② 把 Decode 阶段从访存受限的 GEMV 推向 GEMM 的迭代级连续批处理（Orca）**。

本精学指南将带你打通端到端请求生命周期、逐项推导 `Qwen/Qwen3-4B-Instruct-2507` 在 NVIDIA L4 上的屋顶线（Roofline）算术强度账本、深挖 M1 实现中 **4 个极易静默破坏输出或拖垮性能的隐蔽 Bug**，并提供完整的参考实现与排错自测题。

---

## 1. 学习地图与系统定位：为什么从连续批处理出发？

在深入代码之前，先明确 M1 在全系统优化链条中的位置：

| 演进阶段 | 调度模型 | KV Cache 管理 | Prefill 形态 | Decode 瓶颈 | 目标收益（相对前代） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline** | 单请求串行跑到底 | 每请求独立连续张量 | 单条阻塞 | **单请求 GEMV**（GPU 算力利用率 < 1%） | — |
| **M1（本节）** | **迭代级连续批处理（Orca）** | 动态 `F.pad` + `torch.cat` | 准入期逐条 Prefill | **动态 Padding 与 `torch.cat` 拷贝碎片** | `conc=16` **5–7×** |
| **M2** | 迭代级 + 池容量准入 | 静态预分配 `KVMemoryPool` | Packed Varlen 无填充 | Python / Kernel Launch 开销（需 CUDA Graph） | **≥ 2×**（+ compile/graph） |
| **M3** | 分块预算 + 前缀缓存调度 | 页对齐 `RadixCache` + LRU | Chunked Prefill 封顶激活 | 单机 HBM 容量墙 | 共享前缀 **≥ 2×** |

M1 解决的是最痛的**第一级瓶颈**：在 Baseline 模式下，每次前向传播只服务 1 条序列的 1 个 token，GPU 每步搬运整整 ~8 GB 模型权重却只做 ~8.35 GFLOPs 计算。M1 通过右填充批处理把矩阵-向量乘（GEMV）变成矩阵-矩阵乘（GEMM），同时用迭代级调度消除“长短请求互相拖累”的空洞等待。

---

## 2. 端到端请求生命周期全图解（End-to-End Request Lifecycle）

理解 MiniEngine 的并发模型是避免线程竞争与异步死锁的前提。系统存在**两套执行上下文**：FastAPI/Uvicorn 的 **Asyncio 事件循环线程**，以及 Scheduler 的**后台守护线程（Daemon Thread）**。两者之间仅通过两处线程安全原语通信：`scheduler._lock`（保护 `waiting` 队列）与每条 `Request` 自带的 `token_queue: queue.Queue`。

```text
[Client] POST /v1/chat/completions (stream=true)
   │
   ▼  (Asyncio Event Loop — server.py)
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. tokenize_messages() → input_ids                                      │
│ 2. Request(request_id, input_ids, token_queue=queue.Queue())            │
│ 3. scheduler.add_request(req) ──▶ [with _lock: waiting.append(req)]     │
│ 4. StreamingResponse(_stream_response(req))                             │
│    └─ await loop.run_in_executor(None, req.token_queue.get)  ◀── 挂起协程│
└──────────────────────────────────────────────────────────────▲──────────┘
                                                               │
                    TokenOutput(token_id, text, finished)      │ (Thread-Safe Queue)
                                                               │
┌──────────────────────────────────────────────────────────────┴──────────┐
│  Scheduler Daemon Thread — scheduler.py (_loop → _step_batched)         │
│                                                                         │
│  Phase 1 (准入 + 逐条 Prefill):                                         │
│    with _lock:                                                          │
│      while waiting and len(running) + len(to_prefill) < max_running:    │
│        to_prefill.append(waiting.popleft())                             │
│    for req in to_prefill:                                               │
│      tid = engine.prefill(req)  ──▶ CausalLM(1, L_in) → 写入 req.kv_cache│
│      req.output_ids.append(tid)                                         │
│      req.token_queue.put(TokenOutput(...))  ──▶ 唤醒服务端 SSE 协程推送首字│
│      if not finished: running.append(req)                               │
│                                                                         │
│  Phase 2 (全量 Batched Decode — 含 Phase 1 新入队请求):                 │
│    if running:                                                          │
│      tids = engine.batched_decode(running)                              │
│        ├─ 堆叠末 token → input_ids (B, 1), position_ids=[[cl_i]] (B, 1)  │
│        ├─ 右填充 KV → padded_kv_caches (B, H_kv, max_len, D)            │
│        ├─ 构造掩码 → attention_mask (B, 1, 1, max_len+1), 屏蔽[cl:max]   │
│        ├─ 一次前向 → CausalLM(...) → new_kv_caches (B, H_kv, max_len+1, D)│
│        └─ 剔除填充 → cat([:cl], [-1:]) 更新每请求 kv_cache + sample_token │
│      for req, tid in zip(running, tids):                                │
│        req.output_ids.append(tid); req.token_queue.put(...)             │
│        if finished: req.kv_cache=None; put(finished=True); 从 running 移除│
└─────────────────────────────────────────────────────────────────────────┘
```

<div class="callout" markdown="1">
<strong>工程洞察：为什么 `server.py` 必须用 `loop.run_in_executor(None, req.token_queue.get)`？</strong><br />
`req.token_queue` 是标准库的同步阻塞队列 `queue.Queue`，而 `scheduler._loop()` 运行在 OS 级后台线程中。如果直接在 `async def _stream_response` 里调用 `req.token_queue.get()`，整个 Uvicorn Asyncio 事件循环线程会被卡死，既无法接收新并发请求，也无法向其他 SSE 连接冲刷字节流。通过 `run_in_executor` 把阻塞等待卸载到线程池，再由 Scheduler 每产生 1 个 token 就立即 `put()`，即可把端到端流式转发延迟压到亚毫秒级。
</div>

---

## 3. Roofline 算术强度推导：`Qwen/Qwen3-4B-Instruct-2507` 跨并发度分析

为什么在 `concurrency=16` 时吞吐能暴涨 **5–7×**，却没有达到理想线性的 **16×**？下面依据 `miniengine/model.py` 中 `ModelConfig` 的真实结构参数，逐层算出精确的 FLOPs 与 HBM 访存字节数。

### 3.1 模型参数与单 Token KV 体积精确核算

从 `model.py` 读取 `Qwen/Qwen3-4B-Instruct-2507` 架构常数：
- 层数 $L = 36$，隐藏维 $d = 2560$，SwiGLU 中间维 $d_{\text{ff}} = 9728$
- Q 头数 $H_q = 32$，KV 头数 $H_{kv} = 8$（GQA 4:1），单头维度 $d_h = 128$
- 词表大小 $V = 151{,}936$，绑定词嵌入与输出头（`tie_word_embeddings = True`），精度 BF16（$2\text{ B/参数}$）

单层线性参数量与全模型总权重读取量（每步 Decode 需读取一次全部线性权重及 `lm_head`）：

$$N_{\text{layer}} = \underbrace{d(H_q d_h)}_{\text{q\_proj}} + \underbrace{2 d(H_{kv} d_h)}_{\text{k/v\_proj}} + \underbrace{(H_q d_h)d}_{\text{o\_proj}} + \underbrace{3 d \cdot d_{\text{ff}}}_{\text{gate/up/down}} = 100{,}925{,}440$$

$$N_{\text{total}} \approx 36 \times N_{\text{layer}} + d \cdot V = 3{,}633{,}315{,}840 + 388{,}956{,}160 = 4.022 \times 10^9 \text{ params} \implies W_{\text{bytes}} \approx 8.045\text{ GB}$$

单 token 全 36 层 KV Cache 占用为：

$$\text{Bytes}_{\text{kv/tok}} = 2_{\text{(K,V)}} \times L \times H_{kv} \times d_h \times 2_{\text{(BF16)}} = 2 \times 36 \times 8 \times 128 \times 2 = 147{,}456\text{ B} = 144\text{ KiB}$$

### 3.2 `conc = 1 .. 16` 算术强度与 L4 Roofline 对照表

设每条请求平均上下文长度为 $S_{\text{kv}} = 512$（对应官方验证命令 `--input-len 512 --output-len 256` 初始窗口）。每步 Decode 批大小 $B$ 产生的计算量与访存量分别为：
- **总 FLOPs**：$\text{FLOPs}(B) = 2 B N_{\text{total}} + 2 B \cdot L \cdot (2 H_q S_{\text{kv}} d_h)$（线性层 GEMM + 36 层注意力 $QK^T$ 与 $PV$）
- **总 HBM 读写**：$\text{Bytes}(B) = W_{\text{bytes}} + B \cdot S_{\text{kv}} \cdot \text{Bytes}_{\text{kv/tok}}$（忽略微小的中间激活）
- **硬件屋顶线（NVIDIA L4）**：BF16 Tensor Core 峰值 $121\text{ TFLOPS}$，显存带宽 $300\text{ GB/s}$，屋顶线拐点（Ridge Point）为：

$$I_{\text{ridge}} = \frac{121 \times 10^{12}\text{ FLOP/s}}{300 \times 10^9\text{ B/s}} \approx 403.3\text{ FLOP/Byte}$$

| 并发批大小 $B$ | 总计算量 (GFLOPs) | 权重搬运 (GB) | 有效 KV 搬运 (GB) | 总访存 (GB) | 算术强度 $\text{AI}$ (FLOP/B) | L4 理论访存步时 (ms) | 理论理想吞吐 (tok/s) | 相对 $B=1$ 理论上限 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 8.35 | 8.045 | 0.075 | 8.120 | **1.03** | 27.07 | 36.9 | 1.00× |
| **2** | 16.69 | 8.045 | 0.151 | 8.196 | **2.04** | 27.32 | 73.2 | 1.98× |
| **4** | 33.39 | 8.045 | 0.302 | 8.347 | **4.00** | 27.82 | 143.8 | 3.90× |
| **8** | 66.77 | 8.045 | 0.604 | 8.649 | **7.72** | 28.83 | 277.5 | 7.52× |
| **16** | 133.54 | 8.045 | 1.208 | 9.253 | **14.43** | 30.84 | 518.8 | **14.05×** |

**为什么实测加速比是 5–7× 而不是 14×？**
1. **变长右填充放大真实 KV 流量**：在 `randomness=0.5` 下，批内序列长度从 $256$ 到 $768$ 不等，全部对齐到 `max_cache_len` 使得实际读写的填充 KV 量显著高于理想值 $B \cdot \bar{S}_{kv}$。
2. **每步 72 次 `F.pad` / `torch.cat` 拷贝税**：36 层 $\times$ 2 份（K 与 V）在进模型前做右填充堆叠、出模型后做切片重拼，叠加大量小张量显存分配与拷贝核发射延迟。
3. **非批处理 Prefill 与 CPU 同步开销**：Phase 1 仍逐条执行 Prefill，且 Phase 2 末尾对 16 条请求串行调用 16 次 `sample_token`（每次内部 `.item()` 触发 GPU→CPU 同步）。

---

## 4. 深度审计：Milestone 1 的 4 大隐蔽工程陷阱（Bug Audit）

M1 的大多数错误不会立刻抛出 Python 异常，而是表现为**输出乱码、MMLU 准确率断崖下跌、或者吞吐不升反降**。以下是逐一对应代码行级的 4 个高危 Bug 审计：

### 陷阱 1：注意力掩码形状 `(B, 1, 1, max_len + 1)` 与“中间空洞”定位

在 `engine.py` 执行 `batched_decode` 时，历史 KV 与新 token 的拼接时序决定了掩码中 `-inf` 必须落在**中间区间**，而不是末尾：

```text
请求 i 的真实历史长度 cl_i = 100，批内最大长度 max_cache_len = 200：

进入 model() 前，F.pad 补零至 200：
索引:  [ 0 ............ 99 | 100 ............ 199 ]
内容:  [  真实历史 KV (100) |    零填充 Padding (100)  ]

Attention.forward 内部执行 k = cat([kv_cache[0], k_new], dim=2)：
索引:  [ 0 ............ 99 | 100 ............ 199 |   200   ]
内容:  [  真实历史 KV (100) |    零填充 Padding (100)  | 新 token ]
Mask:  [       0.0         |        -inf          |   0.0   ]
                            ▲                      ▲
                   cl_i = 100              max_cache_len = 200
```

- **致命错误 A（掩码区间写反）**：若误写成 `attention_mask[i, 0, 0, cl + 1 :] = float("-inf")`，则会把索引 `max_cache_len` 处的**当前新 token 自己给屏蔽掉**，并放行第 100 号零向量！
- **致命错误 B（dtype / 布尔掩码语义混淆）**：PyTorch `F.scaled_dot_product_attention(..., attn_mask=mask)` 对布尔张量（`bool`）规定 `True` 表示“允许关注（attend）”，而对浮点张量规定**加性偏置**（`0.0` 允许关注，`-inf` 屏蔽）。若新建 `torch.zeros(..., dtype=self.dtype)` 却混入非 `self.dtype`（如默认 `fp32`），会引发类型不匹配或隐式升精度；掩码形状 `(B, 1, 1, max_cache_len + 1)` 依靠广播机制自动对齐 `(B, H_q, q_len=1, kv_len=max_cache_len+1)`，绝不能漏掉头维与 query 维的 `1`。

### 陷阱 2：RoPE 的 `position_ids` 错用 `max_cache_len` 而非各请求真实 `cl`

当批内三条请求长度为 `[100, 200, 150]` 时：
- 新生成的第 1 个待解码 token 对第 0 条请求而言处于绝对位置 `100`，对第 1 条请求处于 `200`，对第 2 条请求处于 `150`。
- 如果偷懒把 `position_ids` 统一传成 `max_cache_len = 200`，短序列的新 token 就会被施加错位 100 步的旋转角 $\theta \cdot 200$，与它历史缓存中处于位置 $0\dots 99$ 的 K 向量产生错误的相对位置差（$200 - 99 = 101$ 而非 $1$），直接导致复读或胡言乱语。
- 至于历史缓存中 `[0, cl_i)` 的 K 向量，它们早在各自生成时就已施加过正确的 RoPE，不需要也不能重算；而 `[cl_i, max_cache_len)` 的零填充槽位已被 `attention_mask` 设为 `-inf`，Softmax 权重严格为 $0$，其位置编码值完全无关紧要。

### 陷阱 3：前向返回后 `kv[:, :, :cl, :]` + `kv[:, :, -1:, :]` 精确切片

`CausalLM.forward` 返回的 `new_kv_caches[layer]` 形状为 `(B, H_kv, max_cache_len + 1, head_dim)`。如果提取请求 `i` 的更新缓存时图省事写了 `k_full[:, :, :cl + 1, :]`：
- 当 `cl < max_cache_len` 时，索引 `cl` 处存的是**上一步塞进去的零填充**，而真正刚刚算出的新 token K/V 远在末尾 `-1`（索引 `max_cache_len`）！
- 这会导致新 token 的 K/V 被直接丢弃，并把一个全零向量永久写进该请求的真实历史缓存中。正确做法是**跳过中间空洞**：

```python
k_new = torch.cat([k_full[:, :, :cl, :], k_full[:, :, -1:, :]], dim=2)
v_new = torch.cat([v_full[:, :, :cl, :], v_full[:, :, -1:, :]], dim=2)
```

### 陷阱 4：动态 `torch.cat` 带来的显存碎片与 M2 演进动机

即使前三步写得完全正确，M1 自身仍存在三个无法靠局部修补解决的结构性天花板，这也是 **Milestone 2（PagedAttention）** 必须登场的直接动机：
1. **二次方级的拷贝放大**：假设输出长度为 $T_{\text{out}}$，每步 `torch.cat` 都重新分配并复制一份包含全部历史的新张量，总搬运数据量随序列长度呈 $O((L_{\text{in}} + T_{\text{out}})^2)$ 增长。
2. **CUDA Caching Allocator 碎片化**：同一迭代中同时存在几十个尺寸每步 $+1$ 的变长 `k`/`v` 张量，旧块释放后因尺寸不再匹配后续更大请求，容易在显存中留下大量无法合并的“锯齿空洞”，高并发长文本下提前触发 `torch.cuda.OutOfMemoryError`。
3. **动态指针彻底封死 CUDA Graph**：由于每步 `req.kv_cache` 都是全新 `torch.cat` 出来的对象、GPU 虚拟地址每步改变，无法录制固定内存地址的 CUDA Graph，导致 GPU 在低并发时被 Python/CUDA Launch 延迟牢牢卡住。

<div class="callout" markdown="1">
<strong>黄金调试法则：单请求对比检验等价性</strong><br />
实现完 `batched_decode` 和 `_step_batched` 后，务必先用 <code>temperature=0</code>（贪婪解码）跑同一组不同长度（如 17 tokens 和 135 tokens）的并发请求，对照 <code>--mode baseline</code> 逐 token 比对输出文本。只要掩码区间、<code>position_ids</code> 和 KV 切片三者有任何一处错位，短序列的输出必然立刻偏离基线；三者全对时，在相同 BF16 路径下 <code>bench_accuracy.py</code>（MMLU / GSM8K）准确率应与基线高度一致。
</div>

---

## 5. 实战调试与代码实现练习（含参考实现）

以下三道练习覆盖 M1 核心编码与排错全流程，建议先自行推导后再展开参考答案。

{% details 练习 1：写出 M1 `Scheduler._step_batched()` 完整实现，并分析“同步加入 Decode”的边界情况 %}

**题目**：在连续批处理模式下，请给出 `Scheduler._step_batched()` 的参考实现，并回答：如果某条请求在 Phase 1 `engine.prefill(req)` 阶段直接生成了停止符（EOS）或设定的 `max_new_tokens == 1`，调度器应当如何处理？

**参考实现（`miniengine/scheduler.py`）**：

```python
    def _step_batched(self) -> list[Request]:
        """
        Iteration-level batched step:
          Phase 1 — admit waiting requests and prefill them (per-request).
          Phase 2 — batched decode: one token for every running request.
        Newly prefilled requests join the decode batch in the same step.
        """
        finished: list[Request] = []

        # Phase 1: 在锁保护下一次性按 max_running 配额准入等待请求
        with self._lock:
            to_prefill: list[Request] = []
            while (
                self.waiting and len(self.running) + len(to_prefill) < self.max_running
            ):
                to_prefill.append(self.waiting.popleft())

        # 逐条执行 Prefill（持锁外运行，避免阻塞 HTTP 线程 add_request）
        for req in to_prefill:
            req.status = RequestStatus.RUNNING
            token_id = self.engine.prefill(req)
            req.output_ids.append(token_id)
            self._stream_token(req, token_id)
            if self._check_finished(req, token_id):
                self._finish_request(req, finished)
            else:
                self.running.append(req)

        # Phase 2: 对全部 running 请求（含 Phase 1 刚入列的请求）执行单步批处理 Decode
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

**边界分析**：
1. **首 token 即结束**：在 Phase 1 执行 `prefill(req)` 后必须**立即**调用 `_check_finished(req, token_id)`。如果直接放进 `self.running`，Phase 2 会多生成一个超出 `max_new_tokens` 或越过 EOS 的冗余 token，导致服务端多推送一个字且浪费计算。
2. **持锁粒度最小化**：`self._lock` 仅包住从 `self.waiting` 取请求的微秒级队列操作，绝对不能把耗时的 GPU `prefill()` 包进锁内，否则 FastAPI 线程调用 `add_request()` 会被卡死数百毫秒。

{% enddetails %}

{% details 练习 2：写出 `Engine.batched_decode()` 完整实现，并核对张量维度变换 %}

**题目**：请补全 `miniengine/engine.py` 中的 `batched_decode(self, requests: list[Request]) -> list[int]`，并标注每一步张量的精确维度 `(B, ...)`。

**参考实现（`miniengine/engine.py`）**：

```python
    @torch.inference_mode()
    def batched_decode(self, requests: list[Request]) -> list[int]:
        if not requests:
            return []

        batch_size = len(requests)
        num_layers = len(requests[0].kv_cache)

        # 1. 取每条请求最新生成的 token → (B, 1)
        input_ids = torch.tensor(
            [[req.output_ids[-1]] for req in requests],
            dtype=torch.long,
            device=self.device,
        )

        # 2. 各请求真实历史缓存长度与独立 RoPE 坐标 → position_ids: (B, 1)
        cache_lens = [req.kv_cache[0][0].shape[2] for req in requests]
        max_cache_len = max(cache_lens)
        position_ids = torch.tensor(
            [[cl] for cl in cache_lens],
            dtype=torch.long,
            device=self.device,
        )

        # 3. 逐层右填充 KV Cache 并堆叠 → 每层 K, V: (B, H_kv, max_cache_len, head_dim)
        padded_kv_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer_idx in range(num_layers):
            k_list, v_list = [], []
            for req in requests:
                k, v = req.kv_cache[layer_idx]  # (1, H_kv, cl, head_dim)
                pad_len = max_cache_len - k.shape[2]
                if pad_len > 0:
                    # F.pad 按最后两维倒序填：(left, right, top, bottom) = (0, 0, 0, pad_len)
                    k = F.pad(k, (0, 0, 0, pad_len))
                    v = F.pad(v, (0, 0, 0, pad_len))
                k_list.append(k)
                v_list.append(v)
            padded_kv_caches.append(
                (torch.cat(k_list, dim=0), torch.cat(v_list, dim=0))
            )

        # 4. 构造缝隙注意力掩码 → (B, 1, 1, max_cache_len + 1)
        attention_mask = torch.zeros(
            batch_size, 1, 1, max_cache_len + 1,
            device=self.device,
            dtype=self.dtype,
        )
        for i, cl in enumerate(cache_lens):
            attention_mask[i, 0, 0, cl:max_cache_len] = float("-inf")

        # 5. 单次批前向 → logits: (B, 1, vocab), new_kv_caches[l][0]: (B, H_kv, max_cache_len + 1, D)
        logits, new_kv_caches = self.model(
            input_ids,
            position_ids,
            kv_caches=padded_kv_caches,
            attention_mask=attention_mask,
        )

        # 6. 剔除中间填充区间并逐请求采样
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

**维度核对要点**：`F.pad(k, (0, 0, 0, pad_len))` 的参数元组从张量**最后一维**往前数：`(0, 0)` 表示 `head_dim`（dim=3）左右各补 0；`(0, pad_len)` 表示 `seq_len`（dim=2）左侧补 0、右侧补 `pad_len`。若误写成 `(0, pad_len)`，会把零填充加到 `head_dim` 维度直接崩溃。

{% enddetails %}

{% details 练习 3：排错实战——两条请求同时运行，`conc=1` 正常但 `conc=2` 短请求第 2 步起输出乱码，如何 3 步定位根因？ %}

**场景**：你在 M1 完成后跑 `bench_serving`，发现 `conc=1` 完全正常，但 `conc=2` 下每当批内一条请求长为 120、另一条长为 300 时，长为 120 的短请求生成的首个 token 正确，从第 2 个解码 token 开始输出毫无意义的乱码。

**三步定位法**：
1. **首 token 正常说明 Prefill 无误，问题必在 `batched_decode`**：首 token 由单请求 `prefill()` 产出，不经过 `batched_decode`；第 2 个 token 起由 `batched_decode` 产生并写回更新后的 `kv_cache`。
2. **用 `temperature=0` 打印三组不变量**：在 `batched_decode` 内对短请求 `i` 检查：
   - **检查 `position_ids[i]`**：是否等于 `120`（若错写成 `max_cache_len=300` 则会立刻出错）。
   - **检查 `attention_mask[i, 0, 0, :]`**：索引 `0..119` 是否全为 `0.0`，`120..299` 是否全为 `-inf`，`300` 是否为 `0.0`。若在 `model.py` 中忘记把 `attention_mask` 传入 `TransformerBlock` 或 `Attention`，会导致短序列在第一步就关注到 `120..299` 的零向量（零向量经过 LayerNorm/Softmax 仍有非零注意力权重 $e^0=1$！），污染第 1 个解码隐状态从而连带污染后续 KV。
   - **检查更新后 `req.kv_cache[0][0].shape[2]` 与末尾切片**：确认第二步前长度恰好变为 `121`，且 `k_new[:, :, -1:, :]` 确实取自 `k_full[:, :, -1:, :]` 而非 `k_full[:, :, :121, :]`。
3. **验证基准**：开启相同 seed 与 `temperature=0`，对比 `baseline` 与 `batched` 模式下短请求前 5 步 `logits` 的 $\max |\Delta|$，正常情况下 BF16 浮点累加顺序差异应 $\le 2 \times 10^{-2}$，若出现 $> 0.5$ 的偏差即证明上述三处之一存在逻辑错误。

{% enddetails %}
