Milestone 1（对应 Stanford CS349D **Lecture 04 PA 实战课**）是 `CS349D-MiniEngine` 四大里程碑的架构基座。在保持按需动态显存分配（不引入内存池、分页或自定义 CUDA 内核）的克制约束下，本任务仅改造 `model.py`、`engine.py` 与 `scheduler.py` 三个文件，即完成现代 LLM 推理引擎最关键的两次范式跃迁：用**右填充批处理前向**把 Decode 阶段从访存受限的 GEMV 推进到 GEMM，再以**迭代级连续批处理**消除静态批处理的槽位空洞与队头阻塞。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 代码库与双线程并发模型</div>
    <p>打通 <code>miniengine/</code> 六大核心模块、<code>Qwen3</code> 裸写 PyTorch 架构，以及 FastAPI Asyncio 与 Scheduler 后台线程的无阻塞队列解耦。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">2. Qwen3-4B Roofline 与带宽税</div>
    <p>逐项推导 L4 硬件拐点（$403.3\text{ FLOP/B}$）、<code>conc=1..16</code> 算术强度账本，并用源码级拷贝流量解释为何实测加速比为 $5\text{–}7\times$ 而非 $14\times$。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">3. Part A & B 核心改造机制</div>
    <p>精确拆解 <code>batched_decode</code> 缝隙掩码、逐请求 RoPE 坐标、前向后 KV 切片，以及 <code>_step_batched()</code> 两阶段迭代闭环与气泡消除推导。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 高危静默 Bug 与回归门禁</div>
    <p>系统审计 4 类不报错却破坏精度的实现陷阱，提供 <code>bench_serving.py</code> / <code>bench_accuracy.py</code> 验收标准、完整参考代码与排错自测。</p>
  </div>
</div>

---

## 一、系统定位、代码库全景与实验环境

### 1.1 Milestone 1 在 MiniEngine 演进谱系中的位置

在动手写代码前，先从调度粒度、KV 显存管理、Prefill 形态与主要瓶颈四个维度定位 Milestone 1 在整个课程项目中的承上启下作用（批处理调度理论细节参见 [Lecture 05：批处理演进](../lec05-batching/)）：

| 演进阶段 | 调度模型 | KV Cache 存储模型 | Prefill 执行形态 | 核心瓶颈 | 目标收益（相对前代） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline** | 单请求串行跑到底 | 每请求独立连续张量（CUDA Allocator） | 单条独占阻塞 | 单序列 GEMV（算力利用率 $< 1\%$） | — |
| **M1（本节）** | **迭代级连续批处理**（`--mode batched`） | 动态右填充 `F.pad` + `torch.cat` | 准入期逐条串行 | 填充流量、逐层拷贝碎片、GQA 显存物化 | `conc=16` 达 **5–7×** |
| **[M2](../milestone2-paged-kv/)** | 迭代级 + 显存池容量准入（`--mode paged`） | 静态预分配 `KVMemoryPool`（固定虚地址） | 无填充 Packed Varlen | Python / CUDA Launch 延迟（需 Compile + Graph） | **≥ 2×**（叠加编译与图） |
| **[M3](../milestone3-chunked-radix/)** | 分块预算 + 前缀缓存 + OOM Retraction | 页对齐 `RadixCache` + LRU 驱逐 | Chunked Prefill 封顶激活 | 单机 HBM 容量墙 | 共享前缀 **≥ 2×** |
| **[M4](../milestone4-advanced/)** | 高阶三选一（HiCache / 投机解码 / 开放） | GPU+CPU 分层池或树验证页表复用 | 异步升降级 / 批量 Verify | 跨介质 PCIe 带宽或草稿接受率 $\alpha$ | 视赛道而定 |

### 1.2 MiniEngine 六大模块架构与入口管线

MiniEngine（版本 `0.1.0`，见 `miniengine/__init__.py`）借鉴 `mini-sglang` 的极简分层设计，对外暴露兼容 OpenAI 的 HTTP 接口，同时将**调度器**（Scheduler）隔离为贯穿四个里程碑的核心优化靶点：

```text
┌──────────┐     ┌─────────────┐     ┌───────────┐
│  Client  │────▶│ HTTP Server │────▶│ Scheduler │
│(curl/py) │◀────│  (FastAPI)  │◀────│  (Thread) │
└──────────┘     └─────────────┘     └─────┬─────┘
                                           │
                                     ┌─────▼─────┐
                                     │   Engine  │
                                     │(CausalLM) │
                                     └───────────┘
```

| 模块 | 文件路径 | 核心职责与关键符号 |
| :--- | :--- | :--- |
| **入口 CLI** | `miniengine/__main__.py` | `parse_args()` 解析参数；按顺序初始化 `Engine` → `Scheduler` → 绑定 `server` 全局句柄 → `sched.start()` → 启动 `uvicorn.run()`（`finally` 保证 `sched.stop()`） |
| **core** | `miniengine/core.py` | 跨层共享数据结构：`RequestStatus`、`SamplingParams`、`Request`、`TokenOutput` |
| **model** | `miniengine/model.py` | 纯 PyTorch 裸写 Qwen3（GQA + QK-Norm + RoPE + SwiGLU）；通过 `load_weights()` 直读 HuggingFace `safetensors` |
| **engine** | `miniengine/engine.py` | 封装 `CausalLM`、分词器、停止符集合；提供 `prefill()`、`decode_step()`、M1 `batched_decode()` 及 M2 分页/图路径 |
| **sampler** | `miniengine/sampler.py` | GPU 端逐请求采样：`apply_repetition_penalty()` 与 `sample_token()`（Greedy / Temperature / Top-k / Top-p） |
| **scheduler** | `miniengine/scheduler.py` | 后台守护线程调度循环 `_loop()` 与 `_step_baseline()` / `_step_batched()` / `_step_paged()` |
| **server** | `miniengine/server.py` | 极薄 FastAPI 协议层：`/v1/chat/completions`（SSE 流式与非流式）、`/v1/models`、`/health`、`/cache_stats` |

### 1.3 运行环境、GCP GPU VM 规格与快速启动

`pyproject.toml` 要求 `Python >= 3.10`，核心依赖为 `torch>=2.1.0`、`transformers>=4.45.0`、`safetensors>=0.4.0`、`huggingface_hub>=0.20.0`、`fastapi>=0.110.0`、`uvicorn[standard]>=0.27.0`、`pydantic>=2.0.0`、`aiohttp>=3.9.0`（可选 `bench` 依赖含 `numpy`、`tqdm`）。在 GCP 上部署官方评测虚拟机（`setup-vm/README.md`）时，需满足以下硬件与配额要求：

| 配置项 | 官方推荐值 | 工程原因 |
| :--- | :--- | :--- |
| **区域 / 可用区** | `us-central1` / 任意 Zone | 支持目标 GPU 型号即可 |
| **GPU 型号与数量** | 1× NVIDIA T4 或 **NVIDIA L4** | 后续里程碑统一以 L4（24 GB VRAM，支持原生 BF16）为基准 |
| **主机内存（Machine Type）** | `highmem`（**> 20 GB RAM**） | 满足模型下载、分词器与基准数据集内存开销 |
| **供货模式与磁盘** | **Spot** 抢占式 + **100 GB** 启动盘 | Spot 费率更低且可用性更高；100 GB 用于缓存多份 safetensors 分片 |
| **系统镜像与配额** | Deep Learning VM Image；`GPUs (all regions): 0/0 → 1` | 预装 CUDA 驱动；新项目需申请配额提升（通常数分钟自动通过） |

可编辑安装与快速冒烟验证命令：

```bash
# 1. 可编辑安装（修改源码即时生效）
pip install -e .

# 2. 启动 MiniEngine（M1 验收模式；L4/A100 用 bfloat16，T4 可用 float16）
python -m miniengine \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --dtype bfloat16 \
  --mode batched \
  --max-running 16

# 3. 使用 curl 验证 OpenAI 兼容 SSE 流式响应
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-4B-Instruct-2507",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 64,
    "stream": true
  }'
```

`miniengine/__main__.py` 的核心 CLI 参数一览：

| CLI 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--model` | 必填 | HuggingFace 模型 ID 或本地权重路径 |
| `--host` / `--port` | `0.0.0.0` / `8000` | FastAPI HTTP 监听地址与端口 |
| `--dtype` | `float16` | 可选 `float16` / `bfloat16` / `float32`（M1 验证显式传 `bfloat16`） |
| `--device` | `cuda` | 模型放置设备 |
| `--max-running` | `16` | 调度器允许同时处于 `RUNNING` 状态的最大请求数 |
| `--mode` | `paged` | 调度模式：`baseline`（单请求）、`batched`（M1 连续批处理）、`paged`（M2 分页） |

> 其余 `--page-size`、`--attention-backend`、`--mem-fraction-static`、`--kv-pool-gb`、`--activation-reserve-gb`、`--max-position`、`--torch-compile` 与 `--cuda-graph*` 参数均为 [Milestone 2](../milestone2-paged-kv/) 分页与加速路径所用，在 `baseline` / `batched` 模式下不激活。

---

## 二、双线程并发架构与 Qwen3 纯 PyTorch 模型底座

### 2.1 核心数据结构与请求状态机（`core.py`）

单条请求沿 `Client → Server → Scheduler → Engine → Scheduler → Server → Client` 闭环流转，其生命周期由 `RequestStatus` 严格约束：

- **`WAITING`**：刚经 `server.py` 分词构造并压入 `scheduler.waiting` 双端队列，尚未分配任何 GPU 计算或 KV 显存。
- **`RUNNING`**：被调度器准入，持有逐层 `kv_cache` 并每轮追加生成 `output_ids`，同时把新产出的 `TokenOutput(token_id, token_text, finished=False)` 推入线程安全队列 `token_queue`。
- **`FINISHED`**：命中停止条件（`req.is_finished` 即 `len(output_ids) >= sampling_params.max_new_tokens`，或 `engine.is_stop_token(token_id)` 命中 `eos_token_id` / `pad_token_id` / `<|im_end|>` / `<|endoftext|>` / `<|end|>`），调度器立即置 `req.kv_cache = None` 释放显存并投入哨兵 `TokenOutput(token_id=-1, token_text="", finished=True)`。

`SamplingParams` 的默认采样配置为 `max_new_tokens=256`、`temperature=0.6`、`top_p=0.95`、`top_k=20`、`repetition_penalty=1.0`；当 `temperature == 0` 时，`sampler.py` 走确定性 `argmax` 贪婪路径，这也是 M1 精度等价验证的基石。`Request` 上还预留了 `cache_hit_tokens: int = 0` 字段供 M3 前缀缓存写入 `usage` 统计。

### 2.2 双执行上下文解耦与端到端时序图

MiniEngine 进程内同时存在**两套执行上下文**：负责高并发网络 I/O 的 FastAPI/Uvicorn **Asyncio 事件循环线程**，以及独占同步 GPU 前向执行的 Scheduler **后台守护线程**（Daemon Thread）。两者的共享边界被刻意收窄到两处同步原语：`scheduler._lock`（仅保护 `waiting` 队列的入队/出队）和每条请求独享的 `req.token_queue: queue.Queue`。

```text
[Client] POST /v1/chat/completions (stream=true)
   │
   ▼  (Asyncio Event Loop — miniengine/server.py)
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. engine.tokenize_messages(messages)  ──▶ 套用 Chat Template (禁用思考) │
│ 2. 构造 Request(request_id, input_ids, token_queue=queue.Queue())       │
│ 3. scheduler.add_request(req) ──▶ [with _lock: waiting.append(req)]     │
│ 4. StreamingResponse(_stream_response(req))                             │
│    └─ await loop.run_in_executor(None, req.token_queue.get) ◀── 卸载阻塞│
└──────────────────────────────────────────────────────────────▲──────────┘
                                                               │
                 TokenOutput(token_id, token_text, finished)   │ (Thread-Safe Queue)
                                                               │
┌──────────────────────────────────────────────────────────────┴──────────┐
│  Scheduler Daemon Thread — miniengine/scheduler.py (_loop → step)       │
│  空闲无任务时 time.sleep(0.005) 避免空转占用 CPU                         │
│                                                                         │
│  Phase 1 (准入 + 逐条 Prefill):                                         │
│    with _lock:                                                          │
│      while waiting and len(running) + len(to_prefill) < max_running:    │
│        to_prefill.append(waiting.popleft())                             │
│    for req in to_prefill:                                               │
│      tid = engine.prefill(req)  ──▶ CausalLM(1, L_in) → 写入 kv_cache   │
│      req.output_ids.append(tid); _stream_token(req, tid)                │
│      if _check_finished(req, tid): _finish_request(...)                 │
│      else: running.append(req)                                          │
│                                                                         │
│  Phase 2 (全量 Batched Decode — 含 Phase 1 刚完成 Prefill 的请求):      │
│    if running:                                                          │
│      tids = engine.batched_decode(running)                              │
│        ├─ 堆叠末 token → input_ids (B, 1), position_ids=[[cl_i]] (B, 1) │
│        ├─ 右填充 KV → padded_kv_caches (B, H_kv, max_len, D)            │
│        ├─ 缝隙掩码 → attention_mask (B, 1, 1, max_len+1), 屏蔽[cl:max]  │
│        ├─ 单次前向 → CausalLM(...) → new_kv (B, H_kv, max_len+1, D)     │
│        └─ 剔除填充 → cat([:cl], [-1:]) 更新每请求 kv_cache + sample     │
│      for req, tid in zip(running, tids):                                │
│        req.output_ids.append(tid); _stream_token(req, tid)              │
│        if _check_finished(req, tid): _finish_request(...)               │
└─────────────────────────────────────────────────────────────────────────┘
```

<div class="intuition-box">

<div class="box-label">系统并发原则 · 为何必须同时做到 executor 卸载与最小化持锁？</div>

1. **防事件循环饿死**：`req.token_queue` 是标准库同步阻塞队列 `queue.Queue`。若在 `async def _stream_response` 中直接调用 `req.token_queue.get()`，整个 Uvicorn 事件循环会被 OS 级阻塞，既无法接纳新的 HTTP 连接，也无法向其他并发 SSE 客户端冲刷数据包。借助 `await loop.run_in_executor(None, req.token_queue.get)` 将阻塞调用转移到默认线程池，Scheduler 一旦 `put()` 即可亚毫秒级唤醒协程推送首字与增量字节。
2. **持锁范围绝不可包含 GPU 前向**：在 `_step_batched()` 中，`with self._lock:` 仅包裹从 `self.waiting` 弹出引用的微秒级队列操作。如果错误地把 `engine.prefill(req)` 放进锁内，FastAPI 接收新请求调用 `scheduler.add_request()` 时会被阻塞数百毫秒，直接拉爆接入延迟并人为制造批大小饥饿。

</div>

### 2.3 纯 PyTorch Qwen3 模型实现关键细节（`model.py`）

`miniengine/model.py` 不继承任何 `transformers` 模型类，仅用 `AutoConfig` 读取 `config.json`，随后以原生 `nn.Module` 与 `nn.Linear` 精确对齐 HuggingFace 权重层级。阅读和修改该文件时，以下六处工程细节直接关系到显存占用与数值正确性：

1. **显式 `head_dim = 128` 陷阱**：Qwen3-4B 的 `hidden_size = 2560`、`num_attention_heads = 32`，按旧架构公式 `2560 // 32 = 80`，但 Qwen3 在 `config.json` 中**显式声明 `head_dim = 128`**，因此 `q_proj` 维度为 `2560 → 4096`、`k/v_proj` 为 `2560 → 1024`、`o_proj` 为 `4096 → 2560`。估算参数量、FLOPs 或 KV 体积时绝不能用 `hidden_size` 替代 `num_heads * head_dim`。
2. **Meta Device 零 CPU 拷贝加载**：`Engine.__init__` 在 `with torch.device("meta"):` 下构建 `CausalLM`，`load_weights()` 用 `safetensors.torch.load_file(path, device=device)` 直接把分片读入 GPU 并以 `model.load_state_dict(state_dict, strict=False, assign=True)` 原地替换元张量，彻底规避“先在 CPU 分配 FP32 全量拷贝再搬往 GPU”导致的内存翻倍。由于 `RotaryEmbedding.inv_freq` 注册为 `persistent=False`（不在 checkpoint 中），加载完成后须显式在目标设备上重新物化。
3. **FP32 方差归一化（`RMSNorm`）**：在 `forward()` 中先把输入转为 `float32` 计算均方根倒数 `torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)`，再转回 `input_dtype` 乘以可学习缩放参数 `self.weight`，避免 BF16 下平方和下溢或精度坍塌。
4. **逐头 QK-Norm 与安全精度 RoPE**：Qwen3 在 `q_proj`/`k_proj` 投影并重排为 `(batch, heads, seq_len, head_dim)` 后，先逐头施加 `q_norm`/`k_norm`（维度 `head_dim=128`），再调用 `apply_rotary_emb(q, cos, sin)`。注意 `RotaryEmbedding` 的缓存表默认按 FP32 计算，`apply_rotary_emb` 内部显式执行 `.to(x.dtype)`，防止 FP32 `cos`/`sin` 将 BF16 的 `q`/`k` 静默提升为 FP32 而拖垮 SDPA 性能。
5. **按需增长 RoPE 表与同步点**：在 `baseline`/`batched` 模式下，`RotaryEmbedding.forward()` 调用 `int(position_ids.max().item()) + 1` 动态翻倍扩容 `cos`/`sin` 表，避免为 256K 最大上下文一次性预分配；但在 M2 CUDA Graph 模式下，`.item()` 会引发非法 GPU→CPU 同步，因此 M2 改用初始化期 `preallocate()` + 无同步 `forward_indexed()`。
6. **绑定输出头（Tied LM Head）**：Qwen3-4B 设置 `tie_word_embeddings = True`，`CausalLM.forward()` 直接通过 `F.linear(hidden, self.model.embed_tokens.weight)` 复用词嵌入矩阵，省去 $151{,}936 \times 2560 \times 2\text{ B} \approx 778\text{ MB}$ 重复显存。

---

## 三、硬件第一性原理：Qwen3-4B Roofline 推导与 M1 真实带宽税

### 3.1 精确核算 `Qwen/Qwen3-4B-Instruct-2507` 参数量与 KV 体积

直接从 `miniengine/model.py` 的 `ModelConfig` 提取全部架构常数：

- 层数 $L = 36$，隐藏维 $d = 2560$，SwiGLU 中间维 $d_{\text{ff}} = 9728$
- Query 头数 $H_q = 32$，KV 头数 $H_{\text{kv}} = 8$（GQA 分组比 $g = H_q / H_{\text{kv}} = 4$），单头维度 $d_h = 128$
- 词表大小 $V = 151{,}936$，`tie_word_embeddings = True`，推理精度 BF16（每元素 $b_w = b_{\text{elem}} = 2\text{ Bytes}$）

<div class="formula-card">

<div class="box-label">核心推导 1 · Qwen3-4B 单步权重读取量、单 Token KV 体积与 L4 Roofline 拐点</div>

1. **单层线性权重参数量与全模型权重读取量**：
   每层包含 4 个注意力投影矩阵（`q_proj`、`k_proj`、`v_proj`、`o_proj`）与 3 个 SwiGLU 线性矩阵（`gate_proj`、`up_proj`、`down_proj`）：

   $$
   \begin{aligned}
   N_{\text{layer}} &= \underbrace{d(H_q d_h)}_{\text{q\_proj}} + \underbrace{2 d(H_{\text{kv}} d_h)}_{\text{k/v\_proj}} + \underbrace{(H_q d_h)d}_{\text{o\_proj}} + \underbrace{3 d \cdot d_{\text{ff}}}_{\text{gate/up/down}} \\
   &= 2560 \times 4096 + 2 \times 2560 \times 1024 + 4096 \times 2560 + 3 \times 2560 \times 9728 \\
   &= 10{,}485{,}760 + 5{,}242{,}880 + 10{,}485{,}760 + 74{,}711{,}040 = 100{,}925{,}440
   \end{aligned}
   $$

   36 层线性权重叠加 `lm_head`（每步 Decode 对全词表执行矩阵乘，必须读完完整 $V \times d$ 矩阵；输入词嵌入仅查表读取 $B$ 行可忽略，36 层 RMSNorm 共 $196{,}096$ 参数亦可忽略）：

   $$
   N_{\text{total}} = 36 \times N_{\text{layer}} + V \cdot d = 3{,}633{,}315{,}840 + 388{,}956{,}160 = 4{,}022{,}272{,}000 \approx 4.022 \times 10^9\text{ params}
   $$

   在 BF16 下，每次 Decode 前向必须从显存搬运的权重总字节数（按工程十进制 $1\text{ GB} = 10^9\text{ B}$，与 `engine.py` 保持一致）为：

   $$
   W_{\text{bytes}} = 2 \times 4{,}022{,}272{,}000 = 8{,}044{,}544{,}000\text{ B} \approx 8.045\text{ GB} \quad (7.492\text{ GiB})
   $$

2. **单 Token 全 36 层 KV Cache 体积**：

   $$
   s_{\text{kv}} = 2_{\text{(K,V)}} \times L \times H_{\text{kv}} \times d_h \times b_{\text{elem}} = 2 \times 36 \times 8 \times 128 \times 2 = 147{,}456\text{ B} = 144\text{ KiB}
   $$

3. **单步 Decode 联合计算量与理想访存量**：
   设批大小为 $B$，批内请求平均历史缓存长度为 $\bar{S}_{\text{kv}}$（对应验证基准 `--input-len 512 --output-len 256` 初始窗口 $\bar{S}_{\text{kv}} = 512$）。线性层乘加消耗 $2 B N_{\text{total}}$ FLOPs；注意力在每层计算 $q K^T$（$2 H_q \bar{S}_{\text{kv}} d_h$）与 $P V$（$2 H_q \bar{S}_{\text{kv}} d_h$），36 层合计 $4 B L H_q \bar{S}_{\text{kv}} d_h$ FLOPs：

   $$
   \text{FLOPs}(B, \bar{S}_{\text{kv}}) = 2 B N_{\text{total}} + 4 B L H_q \bar{S}_{\text{kv}} d_h \xlongequal{\bar{S}_{\text{kv}}=512} B \cdot (8.045 + 0.302) = 8.347\, B\text{ GFLOPs}
   $$

   理想无冗余拷贝条件下，单步显存读取量为权重一次读取加上 $B$ 条请求各自的历史 KV 读取：

   $$
   \text{Bytes}_{\text{ideal}}(B, \bar{S}_{\text{kv}}) = W_{\text{bytes}} + B \cdot \bar{S}_{\text{kv}} \cdot s_{\text{kv}} \xlongequal{\bar{S}_{\text{kv}}=512} 8.045 + 0.0755\, B\text{ GB}
   $$

4. **NVIDIA L4 硬件屋顶线拐点（Ridge Point）**：
   NVIDIA L4 的 BF16 Tensor Core 峰值算力为 $F_{\text{peak}} = 121\text{ TFLOPS}$，GDDR6 显存带宽为 $B_{\text{mem}} = 300\text{ GB/s}$，拐点算术强度为：

   $$
   I_{\text{ridge}}^{\text{L4}} = \frac{F_{\text{peak}}}{B_{\text{mem}}} = \frac{121 \times 10^{12}\text{ FLOP/s}}{300 \times 10^9\text{ B/s}} \approx \mathbf{403.3}\text{ FLOP/Byte}
   $$

   只要联合算术强度 $\text{AI}(B) = \text{FLOPs}(B) / \text{Bytes}(B) \ll 403.3$，单步执行耗时完全由显存搬运决定：$T_{\text{step}}(B) \approx \text{Bytes}(B) / B_{\text{mem}}$。

</div>

### 3.2 `conc = 1 .. 16` 理想 Roofline 账本

将 $B \in \{1, 2, 4, 8, 16\}$ 与 $\bar{S}_{\text{kv}} = 512$ 代入上述公式，即可得到 L4 上 Qwen3-4B 的理想带宽受限上限：

| 批大小 $B$ | 单步计算量 (GFLOPs) | 权重搬运 (GB) | 理想 KV 搬运 (GB) | 理想总访存 (GB) | 算术强度 $\text{AI}$ (FLOP/B) | 理想访存步时 (ms) | 理想吞吐 (tok/s) | 相对 $B=1$ 上限 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 8.35 | 8.045 | 0.075 | 8.120 | **1.03** | 27.07 | 36.9 | 1.00× |
| **2** | 16.69 | 8.045 | 0.151 | 8.196 | **2.04** | 27.32 | 73.2 | 1.98× |
| **4** | 33.39 | 8.045 | 0.302 | 8.347 | **4.00** | 27.82 | 143.8 | 3.90× |
| **8** | 66.77 | 8.045 | 0.604 | 8.649 | **7.72** | 28.83 | 277.5 | 7.52× |
| **16** | 133.54 | 8.045 | 1.208 | 9.253 | **14.43** | 30.84 | 518.8 | **14.05×** |

从表中可以直观看见批处理的物理本质：在 $B=1$ 时，GPU 每步搬运 $8.045\text{ GB}$ 权重却只做了 $1.03\text{ FLOP/B}$ 的 GEMV，算力利用率仅为 $1.03 / 403.3 \approx 0.26\%$；而将批大小扩展到 $B=16$ 后，权重读取量保持常数 $8.045\text{ GB}$ 不变，线性层由 `(1, d) @ (d, d_out)` 转为 `(16, d) @ (d, d_out)` 的厚矩阵乘（GEMM），理想步时仅微增 $13.9\%$（$27.07 \to 30.84\text{ ms}$），吞吐却理论上可放大至 $14.05\times$。

### 3.3 为什么 M1 实测加速比是 **5–7×** 而不是理想上限 **14.05×**？

官方验收指标明确指出：`conc = 16` 时 M1 的生成吞吐应比 Baseline 提升 **5–7×**。从 `14.05×` 到 `5–7×` 的落差并非偶然噪声，而是可以由 `engine.py` 和 `model.py` 的真实代码路径精确推导出来的四重系统税：

<div class="formula-card">

<div class="box-label">核心推导 2 · M1 四重隐藏带宽税与二次方拷贝复杂度</div>

1. **变长右填充放大系数 $\rho_{\text{pad}}(B, \alpha)$**：
   在 `bench_serving.py` 中，参数 `--randomness` $\alpha \in [0, 1]$ 控制每条请求的采样区间为 $[\alpha L_{\text{target}}, L_{\text{target}}]$ 上的均匀分布。设批内 $B$ 条请求长度 $L_1, \dots, L_B \stackrel{\text{i.i.d.}}{\sim} \text{Uniform}(\alpha L_{\text{target}}, L_{\text{target}})$，则单请求期望长度为 $\mathbb{E}[L_i] = \frac{1+\alpha}{2} L_{\text{target}}$，而由均匀分布最大次序统计量公式，批内最大长度的期望为：

   $$
   \mathbb{E}\!\left[\max_{1 \le i \le B} L_i\right] = \alpha L_{\text{target}} + \frac{B}{B + 1}(1 - \alpha) L_{\text{target}}
   $$

   两者之比即为右填充引入的张量体积膨胀倍率：

   $$
   \rho_{\text{pad}}(B, \alpha) = \frac{\mathbb{E}[\max_i L_i]}{\mathbb{E}[L_i]} = \frac{\alpha + \frac{B}{B+1}(1 - \alpha)}{\frac{1 + \alpha}{2}} = \begin{cases} \mathbf{1.294\times}, & \alpha = 0.5,\; B = 16 \\ \mathbf{1.882\times}, & \alpha = 0.0,\; B = 16 \end{cases}
   $$

2. **单步 Eager 路径的源码级 KV 显存流量放大（$10\text{–}15\times$ 理想读量）**：
   对照 `engine.py` 的 `batched_decode()` 与 `model.py` 的 `Attention.forward()`，每步 Decode 在全部 36 层上实际执行了 **5 轮全量 KV 张量读写**：
   - **进入前右填充与堆叠**：对每条需要填充的请求调用 `F.pad(k/v)`（读 $L_i$、写 $L_{\max}$），再调用 `torch.cat(k_list, dim=0)`（读 $L_{\max}$、写 $L_{\max}$）。
   - **注意力内拼接新 Token**：`torch.cat([kv_cache[0], k], dim=2)`（读 $L_{\max}$、写 $L_{\max}+1$）。
   - **GQA 头的显存物化拷贝**（`model.py` 第 384–389 行）：
     `k = k[:, :, None, :, :].expand(-1, -1, 4, -1, -1).reshape(bsz, 32, -1, 128)`。由于 `expand` 在第 2 维设置步长 `0`，合并第 1 维（$H_{\text{kv}}=8$）与第 2 维（$g=4$）时内存不连续，`.reshape()` 强制在 HBM 中**物化一份体积扩大 $g = 4\times$ 的完整 K/V 副本**（读 $L_{\max}$、写 $4 L_{\max}$）！
   - **SDPA 读取展开后的 K/V**：`F.scaled_dot_product_attention` 从 HBM 读取展开后的 $4 B (L_{\max}+1)$。
   - **返回后逐请求剔除填充**：`torch.cat([k_full[:, :, :cl, :], k_full[:, :, -1:, :]], dim=2)`（读 $\bar{L}$、写 $\bar{L}$）。

   将上述 HBM 读写求和，单步实际 KV 流量可达 $(3\bar{L} + 11\text{–}13\, L_{\max}) B s_{\text{kv}}$。在 $B=16, \bar{L}=512, L_{\max}\approx 662$ 时，即使考虑 L2 Cache 吸收部分中间读写，额外搬运的 KV 流量仍高达 **$10\text{–}15\text{ GB}$**，直接反超模型权重本身（$8.045\text{ GB}$），把单步耗时从理论 $30.8\text{ ms}$ 拉升至 $60\text{–}90\text{ ms}$ 量级。

3. **全生命周期二次方拷贝复杂度**：
   对一条提示词长 $L_{\text{in}}$、输出长 $T_{\text{out}}$ 的请求，每步 `torch.cat` 都要重新分配并复制完整历史缓存，仅单次拼接的累计拷贝量就呈二次方增长：

   $$
   V_{\text{copy}} = \sum_{t=0}^{T_{\text{out}}-1} (L_{\text{in}} + t)\, s_{\text{kv}} = \left(T_{\text{out}} L_{\text{in}} + \frac{T_{\text{out}}(T_{\text{out}}-1)}{2}\right) s_{\text{kv}} = \Theta\!\left(T_{\text{out}} L_{\text{in}} + T_{\text{out}}^2\right)
   $$

   当 $L_{\text{in}}=512, T_{\text{out}}=256$ 时，最终 KV 仅占 $768 \times 144\text{ KiB} \approx 108\text{ MiB}$，而单轮拼接累计已搬运 $163{,}712 \times 144\text{ KiB} \approx 22.5\text{ GiB}$！

4. **串行 Prefill 与 CPU/GPU 同步税**：
   Phase 1 对新准入请求逐条执行 `prefill()`；Phase 2 末尾对 $B=16$ 条请求在 Python 循环内执行 $16 \times 36 = 576$ 次小张量切片拼接，并串行调用 16 次 `sample_token()`（每次内部 `.item()` 强制 GPU→CPU 流同步）。这四项叠加正是实测落在 **5–7×**、也是 [Milestone 2](../milestone2-paged-kv/) 引入零拷贝 Paged KV 与 FlashInfer 的直接量化依据。

</div>

---

## 四、Part A 深度剖析：右填充批处理前向（`model.py` & `engine.py`）

Part A 的工程目标是实现 `Engine.batched_decode(requests)`，并在不破坏单请求 `prefill()` 与 `decode_step()` 行为的前提下，将自定义注意力掩码透传至 `Attention.forward()`。

### 4.1 为什么会出现“中间空洞”？张量维度全流程追踪

以官方任务书的经典样例为例：假设当前解码批次包含 3 条请求，其历史 KV 缓存长度分别为 `cache_lens = [100, 200, 150]`，因此 `max_cache_len = 200`。每条请求在模型中只推进 1 个最新生成的 token，故输入形状为 `input_ids: (3, 1)`。

当历史 KV 被**右填充**（Right-Padding）对齐到 `200` 并送入 `Attention.forward()` 后，模型会把当前新算出的 1 个 token 的 $K_{\text{new}}, V_{\text{new}}$ 沿序列维（`dim=2`）**追加到末尾**，总序列长度变为 `max_cache_len + 1 = 201`。这导致较短请求的无效填充区恰好夹在“真实历史”与“最新 Token”之间：

```text
以请求 0 (cl_0 = 100, max_cache_len = 200) 为例：

[1] batched_decode 进模型前，对 K/V 沿 dim=2 右填充 pad_len = 100：
    索引:   [ 0 ............ 99 | 100 ............ 199 ]
    内容:   [  真实历史 KV (100) |    零填充 Padding (100)  ]

[2] Attention.forward 内部执行 k = torch.cat([kv_cache[0], k], dim=2)：
    索引:   [ 0 ............ 99 | 100 ............ 199 |   200   ]
    内容:   [  真实历史 KV (100) |    零填充 Padding (100)  | 新 token ]
    Mask:   [       0.0         |        -inf          |   0.0   ]
                                ▲                      ▲
                       cl_0 = 100              max_cache_len = 200

[3] 前向结束后提取请求 0 的新缓存（必须跳过 [100, 200) 空洞）：
    k_new = torch.cat([k_full[:, :, :100, :], k_full[:, :, -1:, :]], dim=2)
    结果:   [ 0 ............ 99 | 100 (新 token) ]   ──▶ 长度精确变为 101！
```

下表汇总 `batched_decode(requests)` 全部 6 个阶段的张量维度与语义契约：

| 阶段 | 核心张量 | 精确形状 | 语义与约束 |
| :--- | :--- | :--- | :--- |
| **1. 输入堆叠** | `input_ids` | `(B, 1)` (`int64`) | 取每条请求上一步最新生成的 `req.output_ids[-1]` |
| **2. 独立 RoPE 坐标** | `position_ids` | `(B, 1)` (`int64`) | 第 $i$ 行为 `[[cl_i]]`（自身真实缓存长度，**绝非** `max_cache_len`） |
| **3. 逐层右填充堆叠** | `padded_kv_caches[l]` | K, V 各 `(B, H_kv, L_max, D)` | `F.pad(k, (0, 0, 0, L_max - cl_i))` 后 `torch.cat(..., dim=0)` |
| **4. 缝隙掩码构造** | `attention_mask` | `(B, 1, 1, L_max + 1)` (`self.dtype`) | 全 `0.0` 初始化，仅对每条请求的 `[cl_i : L_max]` 区间写 `float("-inf")` |
| **5. 批量前向传播** | `logits` / `new_kv_caches[l]` | `(B, 1, V)` / `(B, H_kv, L_max + 1, D)` | 1 次 GPU 前向完成全批次 QKV、SDPA、MLP 与 LM Head |
| **6. 切片还原与采样** | `req.kv_cache[l]` / `token_ids` | `(1, H_kv, cl_i + 1, D)` / `list[int]` | `cat([:cl_i], [-1:])` 剔除填充；按 `logits[i:i+1, -1, :]` 逐条采样 |

### 4.2 `model.py` 掩码透传链路与 SDPA 调度分支

为了让上述浮点加性掩码生效，必须将可选参数 `attention_mask: torch.Tensor | None = None` 沿四层调用链完整透传：

$$\text{CausalLM.forward} \longrightarrow \text{TransformerModel.forward} \longrightarrow \text{TransformerBlock.forward} \longrightarrow \text{Attention.forward}$$

在 `Attention.forward()` 末尾执行缩放点积注意力时，分支逻辑严格区分两种场景：

```python
if attention_mask is not None:
    # Batched Decode 路径：显式传入 (B, 1, 1, max_cache_len + 1) 浮点加性偏置
    # 自动广播至 (B, num_heads, q_len=1, kv_len=max_cache_len + 1)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
else:
    # 单请求 Prefill (kv_cache is None, seq_len > 1) 自动启用高效下三角因果核；
    # 单请求 Decode  (kv_cache is not None, seq_len == 1) 无需掩码，is_causal=False
    is_causal = kv_cache is None and seq_len > 1
    out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
```

注意 PyTorch 的 `F.scaled_dot_product_attention` **禁止同时传入 `attn_mask` 与 `is_causal=True`**（会直接抛出 `RuntimeError`），因此上述 `if / else` 互斥分流是硬性要求。此外，当 `attention_mask` 存在时，在 `Attention.forward` 内先做 `k = torch.cat([kv_cache[0], k], dim=2)` 并保存 `new_kv = (k, v)`（未做 GQA 展开的紧凑 `H_kv` 形态），然后再为 SDPA 展开为 `num_heads`，切忌把展开后的 `H_q` 误存进 `new_kv`。

### 4.3 为什么 M1 刻意保留“非批处理 Prefill”？

官方设计明确规定：**M1 中 Prefill 保持逐条执行，仅对 Decode 做批处理**。从第一性原理与工程复杂度两方面看，原因非常清晰：

1. **Prefill 本身已是 Compute-Bound**：对于长度 $L_{\text{in}} = 512$ 的单条 Prompt，其单次 Prefill 前向的输入矩阵已是 `(512, d)`，线性层算术强度 $I_{\text{linear}} \approx 512 > I_{\text{ridge}}^{\text{L4}} = 403.3$，单请求即可把 L4 Tensor Core 打满；强行对变长 Prompt 做右填充批处理不仅需要构造复杂的 2D 因果+填充混合掩码 `(B, 1, L_max, L_max)`，还会把短 Prompt 填充区上的 $O(L_{\max}^2)$ 无效计算浪费在已饱和的算力上。
2. **Decode 才是吞吐瓶颈与长期收益所在**：每条请求只执行 1 次 Prefill，却要执行数百步 Decode；把 Decode 从 $B=1$ 提到 $B=16$ 才是把 GPU 从 $<1\%$ 利用率拉起的决定性杠杆。真正零填充的多请求批处理 Prefill（Packed Varlen）留待 [Milestone 2](../milestone2-paged-kv/) 用 `cu_seqlens` 与 FlashInfer / FlashAttention 一次性解决。

不过，把耗时的逐条 Prefill（Phase 1）与低延迟批处理 Decode（Phase 2）耦合在同一张卡的同一个调度步内，也埋下了 **Prefill-Decode 干扰（P-D Interference）**：当长 Prompt 在 Phase 1 独占 GPU 数百毫秒时，Phase 2 中所有正在 Decode 的并发请求都会出现 TPOT 尖峰。下面通过交互工具定量感受不同输入/输出长度配比下 Prefill 算力需求与 Decode 带宽需求的失衡关系（完整分离架构参见 [Lecture 06：Prefill-Decode 分离](../lec06-disaggregation/)）：

<div class="interactive-widget" data-widget="cs349d-pd-goodput"></div>

> **动手实验提示**：将平均 Prompt 长度 $L_{\text{in}}$ 从 `512` 逐步拉升到 `16384`（同时保持 $L_{\text{out}} = 512$），观察 Prefill 算力占比与推荐 `P:D` 节点配比的相变——当 $L_{\text{in}}$ 越长，M1 单卡同步执行 Phase 1 Prefill 对正在运行的 Decode 批次造成的停顿（Stall）越剧烈，这也正是后续引入 **Chunked Prefill**（[M3](../milestone3-chunked-radix/)）和 **PD 分离**（[L06](../lec06-disaggregation/)）的物理根源。

---

## 五、Part B 深度剖析：迭代级连续批处理与向 M2 的演进边界

### 5.1 静态批处理的槽位气泡浪费率闭式推导

假设我们在 Part A 之后停留在**静态请求级批处理（Static / Request-Level Batching）**：一次性从 `waiting` 取出 $B = 8$ 条请求，一起解码直到全部 8 条都输出停止符，才释放整批并接纳下一批。只要某 1 条请求提前结束，它占用的槽位就会持续空转，且等待队列中的新请求必须干等最慢的那条长请求全部跑完。

<div class="formula-card">

<div class="box-label">核心推导 3 · 静态批处理槽位气泡率（均匀分布与重尾分布）</div>

设静态批次内 $B$ 条请求的输出长度为 $L_1, L_2, \dots, L_B$，令 $M = \max_{1 \le i \le B} L_i$。整批运行 $M$ 轮，消耗总槽位-步数（slot-iterations）为 $B \cdot M$，实际产出有效 Token 数为 $\sum_{i=1}^B L_i$，故槽位气泡浪费率为：

$$
W_{\text{static}} = 1 - \frac{\sum_{i=1}^B L_i}{B \cdot \max_{1 \le i \le B} L_i}
$$

1. **均匀随机负载**（对应 `bench_serving.py` 的 `--randomness` $\alpha$，即 $L_i \sim \text{Uniform}[\alpha L_{\text{target}}, L_{\text{target}}]$）：
   由前文推导的放大比 $\rho_{\text{pad}}(B, \alpha) = \mathbb{E}[M] / \mathbb{E}[L_i]$，期望气泡率近似为：

   $$
   \mathbb{E}[W_{\text{static}}] \approx 1 - \frac{1}{\rho_{\text{pad}}(B, \alpha)} = \begin{cases} 1 - \frac{1}{1.294} \approx \mathbf{22.7\%}, & \alpha = 0.5,\; B = 16 \\ 1 - \frac{1}{1.882} \approx \mathbf{46.9\%}, & \alpha = 0.0,\; B = 16 \end{cases}
   $$

   当 $\alpha = 0$ 且 $B \to \infty$ 时，静态批处理固定浪费近 **$50\%$** 的有效吞吐槽位！

2. **重尾长短混合负载**（真实线上对话典型场景）：
   假设批内 $B = 16$ 条请求中，有 15 条简短问答（$L_{\text{short}} = 64$）与 1 条长代码生成（$L_{\text{long}} = 1024$）：

   $$
   W_{\text{static}} = 1 - \frac{15 \times 64 + 1024}{16 \times 1024} = 1 - \frac{1984}{16384} = \mathbf{87.9\%}
   $$

   近九成槽位处于死等状态，同时短请求的等待队列延迟被最慢请求彻底“绑架”。

</div>

### 5.2 两阶段迭代调度闭环（`Scheduler._step_batched`）

Part B 将批处理粒度从**请求级（Request-Level）**下沉至**迭代级（Iteration-Level，即 Orca Continuous Batching）**。每一次 `step()` 执行严格的“两阶段微循环”：

```text
静态批处理（Static Batching，槽位空洞与队头阻塞）:
  Slot 1: [P][D][D][EOS] ── 空闲等待 ───────────────────────│[P5][D]...
  Slot 2: [P][D][D][D][D][D][D][D][D][EOS]                  │[P6][D]...
  Slot 3: [P][D][D][D][EOS] ── 空闲等待 ────────────────────│[P7][D]...
                                                             ▲ 必须等整批排空

迭代级连续批处理（M1 _step_batched，槽位即时回收与无缝并批）:
  Step k:   Phase1(P1,P2,P3) → Phase2(Decode R1,R2,R3)
  Step k+1: Phase2(Decode R1,R2,R3) → R1 输出 EOS 立即移除
  Step k+2: Phase1(准入并 P4) → Phase2(Decode R2,R3,R4 同一步并批！)
  Step k+3: Phase2(Decode R2,R3,R4) → R3 输出 EOS 立即移除 → Step k+4 立刻准入 R5
```

这个两阶段循环带来三条明确的系统契约：
- **同一步即并批**：Phase 1 刚完成 `prefill()` 且未立刻结束的请求会直接 `append` 到 `self.running`，在**当前 `step()` 的 Phase 2** 就与其他存量请求一起参加 `batched_decode()`，不会白白空过一轮。
- **完成即回收**：Phase 2 结束后，任何达到 `max_new_tokens` 或命中停止符的请求会被立即剔除出 `self.running`，同时把 `req.kv_cache = None` 解除引用归还显存；其并发配额在**下一次 `step()` 的 Phase 1** 立即可供等待队列中的新请求占用。
- **三大线上指标全面改善**：① **TTFT 下降**（新请求无需等整批排空）；② **GPU 空闲时间消除**（只要 `waiting` 非空，批大小持续贴近 `max_running`）；③ **尾延迟收敛**（短请求随到随走，不被长请求绑架）。

### 5.3 M1 的四大结构性天花板与向 M2 的演进

即便把 Part A 与 Part B 写到完美，Milestone 1 的“按需动态张量 + 填充掩码”架构依然撞上了四面无法靠微调修补的硬墙，这正是 [Milestone 2（Paged KV + FlashInfer + CUDA Graph）](../milestone2-paged-kv/) 的直接出发点：

| M1 结构性天花板 | 底层物理成因 | M2 对应根治方案（`kv_memory_pool.py` & `engine.py`） |
| :--- | :--- | :--- |
| **1. 高频拷贝与 CUDA 分配器碎片** | 每步 `F.pad` + `torch.cat` 产生海量长度 $+1$ 的变长块，旧块无法被更大请求复用，留出锯齿空洞提前触发 OOM | 启动期一次性预分配静态 `KVMemoryPool`，页主序 `(num_pages, page_size, H_kv, D)` 永不扩容重分配 |
| **2. 无全局显存水位准入控制** | 调度器只看静态条数 `max_running`，无法感知长序列并发何时撑爆 24 GB VRAM | `_step_paged()` 准入前检查 `pool.num_free >= pool.pages_needed(len(req.input_ids))` |
| **3. GQA 物化与填充带宽浪费** | `F.scaled_dot_product_attention` 不懂分页与变长，被迫右填充并把 `H_kv` 物化为 $4\times$ `H_q` | 接入 `FlashInfer` / `flash_attn_varlen_func` 融合内核，通过页表零拷贝直读离散物理页，原生支持 GQA |
| **4. 彻底封死 CUDA Graph 录制** | 每步 `torch.cat` 都会生成新虚拟地址，无法满足 CUDA Graph 静态地址前置条件，小批受制于 Python Launch 墙 | 固定 `KVMemoryPool` 虚地址 + 保留 `SCRATCH_PAGE = 0` 吸收分桶填充写入，完整捕获 Decode CUDA Graph |

点击下方交互对比图谱，了解现代注意力内核（特别是 M2 默认接入的 **FlashInfer** 与 **FlashAttention**）如何通过 Block-Sparse / Ragged 表达彻底消灭 M1 的填充与拷贝税（内核细节参见 [Lecture 10：高效注意力内核](../lec10-efficient-attention/)）：

<div class="interactive-widget" data-widget="cs349d-attn-matrix"></div>

> **动手实验提示**：重点切换查看 **FlashInfer** 与 **FlashAttention-4** 卡片，对照它们如何用页表（`kv_indptr` / `kv_indices`）和紧凑非填充张量替代 M1 中的 `F.pad` + 4D 浮点掩码。

---

## 六、工程排错审计（4 大高危静默 Bug）与基准验收规范

Milestone 1 的绝大多数实现缺陷**不会抛出 Python 异常**，而是静默表现为并发时短请求输出乱码、MMLU 准确率断崖下跌或吞吐不升反降。以下四项高危审计逐一对应源码精确行级边界：

### 6.1 Bug 审计 1：缝隙掩码区间写反、类型错配或漏广播维

- **症状**：`conc = 1` 输出正常，一旦 `conc >= 2` 且批内序列长度不同，较短序列从第 1 个批解码 Token 起语义漂移或乱码。
- **错误写法 A（区间错位）**：误写成 `attention_mask[i, 0, 0, cl:] = float("-inf")` 或 `cl + 1 :`。前者把索引 `max_cache_len` 处的**当前新 Token 自己给屏蔽掉**，导致注意力完全看不见最新一步的 Self-Attention；后者则漏掉了索引 `cl` 处的全零向量（注意 $\exp(0) = 1 \neq 0$，零向量若不屏蔽会分走真实的 Softmax 概率质量并稀释有效上下文！）。
- **错误写法 B（语义与精度混淆）**：PyTorch `F.scaled_dot_product_attention` 对 `bool` 掩码约定 `True` 为允许关注、`False` 为屏蔽，而对浮点掩码约定**加性偏置**（`0.0` 允许，`-inf` 屏蔽）；若用 `torch.zeros(..., dtype=torch.float32)` 构造掩码传给 BF16 的 `q/k/v`，将导致类型报错或回退慢速数学路径。
- **正确写法**：shape 严格为 `(batch_size, 1, 1, max_cache_len + 1)`、`dtype=self.dtype`，仅对半开区间 `[cl:max_cache_len]` 赋 `float("-inf")`。

### 6.2 Bug 审计 2：RoPE 错用 `max_cache_len` 替代逐请求真实 `cl`

- **症状**：短序列在批解码后迅速复读或吐出无意义符号，且长度差 `max_cache_len - cl` 越大崩坏越快。
- **机理**：RoPE 通过给位置 $m$ 的 Query 与位置 $n$ 的 Key 施加旋转角 $m\theta$ 和 $n\theta$，使点积仅依赖相对距离 $(m - n)$。历史缓存 `[0, cl)` 中的 Key 早在生成时就已经旋转到了正确的绝对位置 $0, 1, \dots, \text{cl}-1$；若批解码时把新 Token 的 `position_ids` 统一填成 `max_cache_len`，则它与紧邻前驱位置 $\text{cl}-1$ 的相对距离会突然跳变为 $\Delta p = \text{max\_cache\_len} - \text{cl} + 1$（例如跳空 101 步），直接破坏位置注意力分布。
- **正确写法**：`position_ids = torch.tensor([[cl] for cl in cache_lens], dtype=torch.long, device=self.device)`。至于 `[cl, max_cache_len)` 的零填充槽位，由于已在 `attention_mask` 中被置为 `-inf`，其 Softmax 权重严格为 $0$，RoPE 值完全不影响结果。

### 6.3 Bug 审计 3：前向后 KV 提取误写 `[:, :, :cl + 1, :]`

- **症状**：短请求第 1 个批解码 Token 看似正常（因为本次 logits 还没受污染），但从**第 2 个批解码 Token 起**彻底乱码！
- **机理**：`CausalLM.forward` 返回的 `new_kv_caches[layer]` 长度为 `max_cache_len + 1`。当 `cl < max_cache_len` 时，索引 `cl` 位置存的是**进模型前塞进去的零填充**，刚刚计算出的新 Token K/V 远在末尾索引 `-1`（即 `max_cache_len`）。如果切片写成 `k_full[:, :, :cl + 1, :]`，相当于丢弃了新 Token 的真实 K/V，并把一个全零向量永久写入了该请求的真实历史缓存中。
- **正确写法**：跳过中间填充空洞，把真实前缀与末尾新 Token 拼接：
  `k_new = torch.cat([k_full[:, :, :cl, :], k_full[:, :, -1:, :]], dim=2)`。

### 6.4 Bug 审计 4：`F.pad` 维度倒序与调度边界漏检

- **`F.pad` 倒序参数陷阱**：`k` 的形状为 `(1, H_kv, cl, head_dim)`。PyTorch 的 `F.pad(tensor, pad)` 规定 `pad` 元组从**最后一维往前**成对指定 `(left, right)`。因此对 `dim=2`（`seq_len`）做右侧填充必须写 `F.pad(k, (0, 0, 0, pad_len))`——前两个 `0, 0` 跳过 `dim=3`（`head_dim`），后两个 `0, pad_len` 在 `dim=2` 右侧补零。若误写为 `(0, pad_len)`，会把零补到 `head_dim` 上导致维度崩溃。
- **首 Token 即结束边界**：若某请求设置 `max_new_tokens == 1` 或在 `prefill()` 首字就采样出 EOS，Phase 1 必须立即调用 `_check_finished()` 并 `_finish_request()`；若忘记检查就直接加入 `self.running`，Phase 2 会多解码一个越界 Token 并多推送一帧 SSE。
- **显存泄漏**：在 `_finish_request()` 中必须显式置 `req.kv_cache = None`；否则即使请求从 `self.running` 移除，只要外部引用（如返回值列表 `finished`）暂未销毁，整份 36 层 KV 张量就会滞留 GPU 显存。

<div class="takeaway">

**黄金等价性调试法则（Zero-Tolerance Verification）**：完成改造后，务必以 `temperature = 0`（贪婪解码）同时发送两条长度悬殊的并发请求（例如 17 tokens 与 135 tokens），将 `--mode batched` 的输出与 `--mode baseline` 逐 Token 比对。掩码区间、`position_ids` 与 KV 切片三处只要有任何一处错位，短序列的输出都会在第 1–2 步立刻偏离基线；三者全对时，BF16 累加顺序差异下前 5 步 `logits` 的最大绝对误差应 $\le 2 \times 10^{-2}$，且 `bench_accuracy.py` 分数与基线完全持平。

</div>

### 6.5 基准评测套件与官方验收清单

MiniEngine 提供两套独立的异步 HTTP 评测脚本，均直接向运行中的服务发压：

#### 1. 服务吞吐与延迟基准（`benchmark/bench_serving.py`）

从 [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) 流式数据集采样真实用户 Prompt，按 `--randomness` 截断/填充至目标长度，以 `stream=true`、`temperature=0` 发送请求。支持**闭环并发扫描**（固定 worker 池）与**开环泊松到达**（指数间隔 $\text{Exp}(1/r)$ 发压，真实暴露排队与过载）。

```bash
# M1 官方标准验收命令（先分别以 --mode baseline 与 --mode batched 启动服务端）
python -m miniengine --model Qwen/Qwen3-4B-Instruct-2507 --dtype bfloat16 --mode batched
python -m benchmark.bench_serving --input-len 512 --output-len 256 --concurrencies 1,4,8,16

# 进阶用法：默认 1024/512 扫描 1→32，或开环泊松速率压测
python -m benchmark.bench_serving
python -m benchmark.bench_serving --request-rates 1,2,4,8 --num-requests 200
```

| 关键参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--base-url` / `--model` | `http://localhost:8000` / 自动检测 | 服务端地址与用于精确控长的分词器模型名 |
| `--input-len` / `--output-len` | `1024` / `512` | 目标 Prompt 长度与输出长度（tokens） |
| `--randomness` | `0.5` | `1.0` = 全定长；`0.0` = `[1, target]` 均匀采样；`0.5` = `[target/2, target]` 均匀采样 |
| `--concurrencies` | `1,2,4,8,16,32` | 闭环并发档位（使用 `--request-rate(s)` 时自动忽略） |
| `--num-requests` | 闭环 `max(conc*2, 8)`；开环 `200` | 每档发送总请求数 |
| `--request-rate` / `--request-rates` | `None` | 开环泊松到达速率（req/s），两者互斥；另支持 `--seed`（默认 `42`） |

每档输出核心指标：`TTFT p50/p99`（首字延迟）、`Completion p50/p99`（端到端完成延迟）、`TPOT p50/p99`（按 `(end - first_token) / (out_tokens - 1)` 计算）与 `Generation throughput (tok/s)`。**验收对比标准**：

| 验收指标 | 相对 Baseline 的预期表现 |
| :--- | :--- |
| **Generation throughput (tok/s)** | 随并发度显著扩展，`conc = 16` 时达到 Baseline 的 **5–7×** |
| **TTFT p50** | 与 Baseline 持平或略优（连续批处理缩短排队等待） |
| **Completion latency p50** | 在较高并发档位（`conc = 8, 16`）下大幅下降 |

#### 2. 精度回归门禁（`benchmark/bench_accuracy.py`）

以 `temperature = 0`、默认 `--concurrency 8` 非流式评测 **MMLU**（多选题，默认 200 题、`max_tokens=32`）或 **GSM8K**（数学应用题，默认 100 题、`max_tokens=512`），确认批处理改造零精度退化：

```bash
python -m benchmark.bench_accuracy --dataset mmlu --num-samples 200
python -m benchmark.bench_accuracy --dataset gsm8k --num-samples 100
python -m benchmark.bench_accuracy --dataset mmlu --subjects abstract_algebra,anatomy
```

#### 3. 待修改文件总清单

| 文件路径 | 核心改动范围 |
| :--- | :--- |
| `miniengine/model.py` | 沿 `CausalLM → TransformerModel → TransformerBlock → Attention` 透传 `attention_mask`，在 SDPA 中互斥切换 `attn_mask` 与 `is_causal` |
| `miniengine/engine.py` | 新增 `batched_decode(self, requests: list[Request]) -> list[int]`（右填充 KV、缝隙掩码、独立 `position_ids`、前向后跳空洞提取与采样） |
| `miniengine/scheduler.py` | 重写 `step()`（实现 `_step_batched()`）为 Phase 1 准入逐条 Prefill + Phase 2 全量批处理 Decode 的迭代级连续批处理循环 |

---

## 七、动手自测与完整参考实现

建议先脱离源码独立推导，再展开核对以下四道实战练习与完整参考实现。

{% details 练习 1：实现 `Scheduler._step_batched()` 完整代码，并分析首 Token 结束与持锁边界 %}

**题目**：写出连续批处理调度步 `_step_batched(self) -> list[Request]` 的完整参考实现，并说明：① 若请求在 Phase 1 `prefill()` 阶段即生成停止符或 `max_new_tokens == 1`，应如何处理？② `self._lock` 的精确临界区边界应划在哪里？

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

        # Phase 1: 最小化持锁，仅在锁内按 max_running 配额弹出等待请求
        with self._lock:
            to_prefill: list[Request] = []
            while (
                self.waiting and len(self.running) + len(to_prefill) < self.max_running
            ):
                to_prefill.append(self.waiting.popleft())

        # 在锁外逐条执行 Prefill，避免阻塞 HTTP 线程调用 add_request()
        for req in to_prefill:
            req.status = RequestStatus.RUNNING
            token_id = self.engine.prefill(req)
            req.output_ids.append(token_id)
            self._stream_token(req, token_id)
            if self._check_finished(req, token_id):
                self._finish_request(req, finished)
            else:
                self.running.append(req)

        # Phase 2: 对全部 running 请求（含 Phase 1 新入列请求）执行单次批解码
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

**边界解析**：
1. **首 Token 即结束**：Phase 1 `prefill(req)` 返回首字后，必须立刻 `append`、`_stream_token` 并检查 `_check_finished(req, token_id)`。命中停止条件时直接调用 `_finish_request()`（置 `kv_cache = None` 并推入 `finished=True` 哨兵），绝不加入 `self.running`，避免 Phase 2 多算并多推 1 个越界 Token。
2. **持锁粒度最小化**：`with self._lock:` 只包裹 `self.waiting.popleft()`，不涵盖 `prefill()` 与 `batched_decode()`，确保 FastAPI Asyncio 线程在 GPU 繁忙期间仍能无阻塞接收新并发请求。

{% enddetails %}

{% details 练习 2：实现 `Engine.batched_decode()` 与 `Attention.forward` 掩码分支，并核对每步张量维度 %}

**题目**：补全 `miniengine/engine.py` 中的 `batched_decode()` 与 `miniengine/model.py` 中 `Attention.forward()` 的掩码处理代码，明确标注每个关键张量的维度。

**参考实现（`miniengine/engine.py`）**：

```python
    @torch.inference_mode()
    def batched_decode(self, requests: list[Request]) -> list[int]:
        if not requests:
            return []

        batch_size = len(requests)
        num_layers = len(requests[0].kv_cache)

        # 1. 堆叠每条请求最新生成的 token → (B, 1)
        input_ids = torch.tensor(
            [[req.output_ids[-1]] for req in requests],
            dtype=torch.long,
            device=self.device,
        )

        # 2. 各请求真实缓存长度与独立 RoPE 坐标 → position_ids: (B, 1)
        cache_lens = [req.kv_cache[0][0].shape[2] for req in requests]
        max_cache_len = max(cache_lens)
        position_ids = torch.tensor(
            [[cl] for cl in cache_lens],
            dtype=torch.long,
            device=self.device,
        )

        # 3. 逐层右填充 KV 并沿 batch 维堆叠 → 每层 K, V: (B, H_kv, max_cache_len, head_dim)
        padded_kv_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer_idx in range(num_layers):
            k_list, v_list = [], []
            for req in requests:
                k, v = req.kv_cache[layer_idx]  # (1, H_kv, cl, head_dim)
                pad_len = max_cache_len - k.shape[2]
                if pad_len > 0:
                    # F.pad 从最后一维往前填：(head_dim 左/右, seq_len 左/右)
                    k = F.pad(k, (0, 0, 0, pad_len))
                    v = F.pad(v, (0, 0, 0, pad_len))
                k_list.append(k)
                v_list.append(v)
            padded_kv_caches.append(
                (torch.cat(k_list, dim=0), torch.cat(v_list, dim=0))
            )

        # 4. 构造缝隙浮点加性掩码 → (B, 1, 1, max_cache_len + 1)
        attention_mask = torch.zeros(
            batch_size,
            1,
            1,
            max_cache_len + 1,
            device=self.device,
            dtype=self.dtype,
        )
        for i, cl in enumerate(cache_lens):
            attention_mask[i, 0, 0, cl:max_cache_len] = float("-inf")

        # 5. 单次批量前向 → logits: (B, 1, V), new_kv_caches[l]: (B, H_kv, max_cache_len + 1, D)
        logits, new_kv_caches = self.model(
            input_ids,
            position_ids,
            kv_caches=padded_kv_caches,
            attention_mask=attention_mask,
        )

        # 6. 跳过中间填充区提取每条请求真实 KV，并采样下一个 token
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

**配套改动（`miniengine/model.py` 中 `Attention.forward` 核心片段）**：

```python
        # 拼接历史 KV，先保存紧凑的 H_kv 缓存（切勿保存 GQA 展开后的副本）
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_kv = (k, v)

        # GQA: 展开 KV 头数以匹配 Query 头数
        if self.num_kv_groups > 1:
            k = k[:, :, None, :, :].expand(-1, -1, self.num_kv_groups, -1, -1)
            k = k.reshape(bsz, self.num_heads, -1, self.head_dim)
            v = v[:, :, None, :, :].expand(-1, -1, self.num_kv_groups, -1, -1)
            v = v.reshape(bsz, self.num_heads, -1, self.head_dim)

        # 互斥分流：提供 attention_mask 时传 attn_mask，否则回退 is_causal
        if attention_mask is not None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        else:
            is_causal = kv_cache is None and seq_len > 1
            out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(out), new_kv
```

{% enddetails %}

{% details 练习 3：定量计算题——对批次 `cache_lens = [100, 200, 150]` 核算真实 KV 与填充张量体积 %}

**题目**：在 Qwen3-4B（BF16，$s_{\text{kv}} = 144\text{ KiB/token}$）上，某步 Decode 批次的三条请求缓存长度为 `cache_lens = [100, 200, 150]`。请计算：
1. 三条请求真实有效 KV 总字节数与右填充后 `padded_kv_caches` 的总字节数及填充冗余率；
2. 经过 `Attention.forward` 中的 GQA `expand().reshape()` 后，该步 36 层共需在 HBM 中物化多大的展开后 K/V 张量？

**推导与答案**：
1. **有效 KV vs 右填充 KV**：
   - 有效总 Token 数：$100 + 200 + 150 = 450\text{ tokens}$，有效总显存为：
     $$450 \times 144\text{ KiB} = 64{,}800\text{ KiB} = 63.28\text{ MiB}$$
   - 对齐至 `max_cache_len = 200` 后，填充槽位总数为 $3 \times 200 = 600\text{ tokens}$（其中 150 个为零填充），`padded_kv_caches` 总显存为：
     $$600 \times 144\text{ KiB} = 86{,}400\text{ KiB} = 84.38\text{ MiB}$$
   - 填充冗余率为 $150 / 600 = \mathbf{25.0\%}$（相对有效 KV 放大 $600 / 450 = \mathbf{1.333\times}$）。
2. **GQA 展开物化体积**：
   追加新 Token 后总序列长度为 $201$，全批次未展开 K/V 为 $3 \times 201 \times 144\text{ KiB} = 86{,}832\text{ KiB} \approx 84.80\text{ MiB}$。经 GQA $g = H_q / H_{\text{kv}} = 4$ 展开并 `.reshape()` 物化后，36 层累计分配并写入的展开 K/V 显存高达：
   $$4 \times 84.80\text{ MiB} = \mathbf{339.19\text{ MiB}}$$
   仅为这 3 条很短的请求，GQA 展开加上填充就使单步 KV 写入量膨胀至真实有效 KV（$63.28\text{ MiB}$）的 **$5.36\times$**。

{% enddetails %}

{% details 练习 4：排错实战——`conc=1` 正常但 `conc=2` 短请求从第 2 步起输出乱码，如何 3 步定位？ %}

**场景**：跑 `bench_serving` 时发现 `conc = 1` 输出完全正常；当 `conc = 2` 且批内两条请求缓存长度分别为 `120` 和 `300` 时，长度为 `120` 的短请求生成的**第 1 个 Token 正确**，但从**第 2 个解码 Token 起**输出彻底乱码。

**三步精准定位法**：
1. **缩小故障面**：第 1 个 Token 由单请求 `engine.prefill()` 产出且结果正确，证明分词、模型权重加载、单序列 RoPE 与 Prefill 均无误；缺陷必定位于 `batched_decode()` 或 `model.py` 的 `attention_mask` 透传路径中。
2. **以 `temperature = 0` 检查三项不变量**：在 `batched_decode()` 中针对短请求 `i` 打印并断言：
   - **不变量 1（RoPE 位置）**：`position_ids[i].item() == 120`（若错写成 `300`，第 1 个批解码 Token 就会立刻出错）。
   - **不变量 2（掩码透传与区间）**：确认 `attention_mask[i, 0, 0, :120]` 全为 `0.0`、`[120:300]` 全为 `-inf`、`[300]` 为 `0.0`；同时在 `Attention.forward` 内打印 `attention_mask is not None`，排查是否在 `TransformerModel` 或 `TransformerBlock` 转发参数时漏传了 `attention_mask`（漏传会让 `120..299` 的零向量获得非零 Softmax 权重 $e^0 = 1$）。
   - **不变量 3（前向后切片回写）**：检查更新后 `req.kv_cache[0][0].shape[2] == 121`，且末位 `req.kv_cache[0][0][:, :, -1, :]` 严格等于 `new_kv_caches[0][0][i:i+1, :, -1, :]` 而非全零向量（若第 1 个批解码 Token 正确而第 2 个起崩坏，**最高概率根因**就是切片误写成了 `[:, :, :cl + 1, :]`，把索引 `120` 的零填充写进了历史缓存！）。
3. **量化对照回归**：固定相同输入与 `temperature = 0`，将 `--mode batched` 下短请求前 5 步 `logits` 与 `--mode baseline` 逐元素作差，正常 BF16 路径下 $\max |\Delta| \le 2 \times 10^{-2}$；若某一步突跃至 $> 0.5$，该步即为缺陷触发点。

{% enddetails %}
