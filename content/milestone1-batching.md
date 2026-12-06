本节对应 Stanford CS349D **Lecture 04（PA 课程实验第 1 讲）**与 **MiniEngine Milestone 1** 官方实战指南，完整覆盖 GCP GPU 虚拟机（T4 / L4）环境搭建、MiniEngine 基础代码库（`core.py`、`sampler.py`、`scheduler.py`、`server.py`、`__main__.py`、`engine.py`、`model.py`）全模块架构与核心源码、基准评测工具（`bench_serving.py`、`bench_accuracy.py`）规格，以及 **Milestone 1：右填充批处理前向（Batched Forward Pass）与迭代级连续批处理（Iteration-Level Continuous Batching）** 的完整任务说明与验收标准。

---

## 1. GCP GPU 虚拟机（T4 / L4）环境部署（`setup-vm/README.md`）

在进入代码修改与性能基准测试之前，需要在 Google Cloud Platform（GCP）上申请教育算力抵扣券并配置带 GPU 的虚拟机实例。

### 第一步：申请 GCP 教育优惠券（Claim your GCP Education Credits）

前往优惠券申请页面，填写你的姓名与学校邮箱：

- **优惠券申请链接**：`https://gcp.secure.force.com/GCPEDU?cid=uux3Hqhg5gw72jUo2afeGBrKmtVmmk9Pko70Zpjren3HkwerIBnW%2FVP4av8adauz/`

![优惠券申请表单：填写姓名与学校邮箱以领取 GCP 教育抵扣券](/assets/images/01-coupon-request.png)

### 第二步：兑换教育额度（Apply the Credits）

前往 GCP 教育额度兑换页面，输入收到的优惠券代码：

- **额度兑换页面**：`https://console.cloud.google.com/education`

![GCP 教育额度兑换界面：输入收到的 Coupon Code 完成绑定](/assets/images/02-credit-application.png)

### 第三步：创建带 GPU 的虚拟机实例（Create a VM with GPU）

按如下推荐配置创建 Compute Engine 虚拟机实例：

- **区域（Region）**：`us-central1`（其他支持目标 GPU 的区域亦可）
- **可用区（Zone）**：任意（any）
- **GPU 型号（GPU type）**：NVIDIA T4 或 **NVIDIA L4**（后续里程碑统一以 L4 24 GB 作为评测基准）
- **GPU 数量（Number of GPUs）**：`1`
- **机器类型（Machine type）**：推荐 `highmem` 实例（主机内存 **> 20 GB**），以满足模型权重加载时的内存开销需求
- **供货模式（Provisioning model）**：建议选择 **Spot（抢占式）** 以获得更高的 GPU 可用性与更低费率
- **磁盘（Disk）**：推荐 **100 GB** 存储空间（用于存放模型权重分片、数据集与虚拟环境）
- **镜像（Image）**：推荐使用 **Deep Learning VM Image** 以简化 CUDA 与驱动配置

> **配额提示（Note）**：新项目可能需要先申请提升 GPU 配额（`GPUs (all regions)`：`0/0 → 1`）。该配额申请通常会自动审批，耗时仅需数分钟。

![VM 配置界面：选择 NVIDIA T4 / L4 GPU、1 块 GPU 及 Spot 实例配置](/assets/images/03-vm-configuration.png)

![VM 存储与系统镜像配置：选择 Deep Learning 镜像与 100 GB 启动盘](/assets/images/04-vm-image.png)

---

## 2. MiniEngine 代码库总览与快速上手（`README.md` & `pyproject.toml`）

**MiniEngine** 是一个面向教学的极简 LLM 服务引擎，灵感来源于 [mini-sglang](https://github.com/sgl-project/mini-sglang)。引擎对外提供兼容 OpenAI 的 HTTP API，其架构设计使**调度器（Scheduler）**成为贯穿系列实验的核心优化目标。

### 2.1 系统架构与模块分工

```text
┌──────────┐     ┌─────────────┐     ┌───────────┐
│  Client  │────▶│ HTTP Server │────▶│ Scheduler │
│(curl/py) │◀────│  (FastAPI)  │◀────│  (Thread) │
└──────────┘     └─────────────┘     └─────┬─────┘
                                           │
                                     ┌─────▼─────┐
                                     │   Engine  │
                                     │(HF Model) │
                                     └───────────┘
```

| 模块 | 文件路径 | 核心职责 |
| :--- | :--- | :--- |
| **core** | `miniengine/core.py` | 核心数据结构：`Request`、`SamplingParams`、`TokenOutput`、`RequestStatus` |
| **model** | `miniengine/model.py` | 纯 PyTorch 裸写的 Qwen3 模型（GQA + QK-Norm + RoPE + SwiGLU），直接加载 HuggingFace safetensors 权重 |
| **engine** | `miniengine/engine.py` | 封装 `model.CausalLM`——负责分词、Prefill、单请求与批处理 Decode |
| **sampler** | `miniengine/sampler.py` | GPU 端采样：Top-k / Top-p（Nucleus）/ Temperature / Repetition Penalty |
| **scheduler** | `miniengine/scheduler.py` | 请求调度主循环（**核心优化靶点**） |
| **server** | `miniengine/server.py` | 兼容 OpenAI API 的 FastAPI 服务器，支持 SSE 流式输出 |

### 2.2 依赖规格（`pyproject.toml`）与快速启动

`pyproject.toml` 定义了最低 Python 版本（`>=3.10`）、核心运行时依赖与可选基准测试依赖：

```toml
[build-system]
requires = ["setuptools>=68.0", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "miniengine"
version = "0.1.0"
description = "A minimal LLM serving engine for educational purposes"
requires-python = ">=3.10"
dependencies = [
    "torch>=2.1.0",
    "transformers>=4.45.0",
    "safetensors>=0.4.0",
    "huggingface_hub>=0.20.0",
    "fastapi>=0.110.0",
    "uvicorn[standard]>=0.27.0",
    "pydantic>=2.0.0",
    "aiohttp>=3.9.0",
]

[project.optional-dependencies]
bench = [
    "numpy",
    "tqdm",
]

[project.scripts]
miniengine = "miniengine.__main__:main"
```

安装与快速冒烟测试命令：

```bash
# 以可编辑模式安装（修改源码即时生效）
pip install -e .

# 启动服务（首次运行会自动从 HuggingFace 下载模型权重）
python -m miniengine --model Qwen/Qwen3-4B-Instruct-2507

# 使用 curl 发送流式对话请求进行测试
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-4B-Instruct-2507",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 64,
    "stream": true
  }'
```

---

## 3. Starter Codebase 核心模块源码精解

为确保后续里程碑改造时做到“零盲区”，本节完整解析并保留 MiniEngine 核心模块的源码结构与关键实现。

### 3.1 包入口与 CLI 启动器（`__init__.py` & `__main__.py`）

`miniengine/__init__.py` 声明版本号 `__version__ = "0.1.0"`。`miniengine/__main__.py` 负责解析命令行参数、实例化 `Engine` 与 `Scheduler`、绑定 `server` 模块全局对象，并在后台启动调度器线程后拉起 `uvicorn`：

```python
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="miniengine",
        description="Minimal LLM serving engine",
    )
    p.add_argument("--model", type=str, required=True, help="HuggingFace model id or local path")
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16", "float32"],
    )
    p.add_argument("--device", type=str, default="cuda", help="Device to load model on")
    p.add_argument(
        "--max-running",
        type=int,
        default=16,
        help="Max concurrent requests in the scheduler",
    )
    p.add_argument(
        "--mode",
        type=str,
        default="paged",
        choices=["baseline", "batched", "paged"],
        help="Scheduling mode: baseline (one request at a time), "
        "batched (iteration-level batching, milestone 1), "
        "or paged (paged KV + flash_attn varlen, milestone 2)",
    )
    # 后续还包括 M2 分页内存池与 CUDA Graph 参数：
    # --page-size (default 256), --attention-backend (default "flashinfer"),
    # --flashinfer-workspace-mb (default 128), --mem-fraction-static,
    # --kv-pool-gb, --activation-reserve-gb (default 4.0), --max-position (default 16384),
    # --torch-compile, --cuda-graph, --cuda-graph-batch-sizes ("1,2,4,8,16,32"),
    # --cuda-graph-max-pages (default 32)
    return p.parse_args()
```

### 3.2 核心数据结构（`miniengine/core.py`）

所有请求在系统中的流转路径为：`Client request → Server → Scheduler → Engine → Scheduler → Server → Client response`。`core.py` 完整源码如下：

```python
import queue
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any


class RequestStatus(Enum):
    """Lifecycle states for a generation request."""

    WAITING = auto()   # Queued, not yet scheduled
    RUNNING = auto()   # Actively being prefilled or decoded
    FINISHED = auto()  # Generation complete


@dataclass
class SamplingParams:
    """Parameters that control how the next token is sampled."""

    max_new_tokens: int = 256
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    repetition_penalty: float = 1.0
    # If temperature == 0 → greedy decoding (argmax)


@dataclass
class Request:
    """
    A single generation request flowing through the engine.

    The scheduler moves requests through WAITING → RUNNING → FINISHED.
    During RUNNING, the engine fills output_ids one token at a time and
    pushes TokenOutput objects into token_queue for streaming.
    """

    request_id: str
    input_ids: list[int] = field(default_factory=list)
    output_ids: list[int] = field(default_factory=list)
    sampling_params: SamplingParams = field(default_factory=SamplingParams)
    status: RequestStatus = RequestStatus.WAITING
    arrival_time: float = field(default_factory=time.time)

    # Per-request KV cache (set by Engine during prefill, updated on each decode)
    kv_cache: Any = None

    # Streaming output channel — scheduler pushes, server consumes
    token_queue: queue.Queue = field(default_factory=queue.Queue)

    # Milestone 3 perf counters (set by scheduler; read by server)
    cache_hit_tokens: int = 0

    @property
    def num_input_tokens(self) -> int:
        return len(self.input_ids)

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_ids)

    @property
    def is_finished(self) -> bool:
        return self.num_output_tokens >= self.sampling_params.max_new_tokens


@dataclass
class TokenOutput:
    """One streamed token pushed from the scheduler to the server."""

    token_id: int
    token_text: str
    finished: bool
```

### 3.3 GPU 端 Token 采样器（`miniengine/sampler.py`）

`sampler.py` 接收形状为 `(1, vocab_size)` 的末位置 logits 张量，依次执行重复惩罚（Repetition Penalty）、贪婪解码（`temperature == 0`）、温度缩放、Top-k 截断、Top-p（Nucleus）核过滤以及多项式采样（`torch.multinomial`），最终通过 `.item()` 返回单个 Python `int`：

```python
import torch
from miniengine.core import SamplingParams


def apply_repetition_penalty(
    logits: torch.Tensor,
    output_ids: list[int],
    penalty: float,
) -> torch.Tensor:
    """Penalize tokens that already appeared in the output."""
    if penalty == 1.0 or not output_ids:
        return logits
    token_ids = torch.tensor(output_ids, device=logits.device)
    scores = torch.gather(logits, -1, token_ids.unsqueeze(0))
    # Reduce probability of already-seen tokens
    scores = torch.where(scores > 0, scores / penalty, scores * penalty)
    logits.scatter_(-1, token_ids.unsqueeze(0), scores)
    return logits


def sample_token(
    logits: torch.Tensor,
    params: SamplingParams,
    output_ids: list[int] | None = None,
) -> int:
    logits = logits.clone()

    if output_ids:
        logits = apply_repetition_penalty(logits, output_ids, params.repetition_penalty)

    if params.temperature == 0:
        return logits.argmax(dim=-1).item()

    logits = logits / params.temperature

    if params.top_k > 0:
        k = min(params.top_k, logits.size(-1))
        threshold = torch.topk(logits, k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    if 0 < params.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        mask = cumulative_probs - torch.softmax(sorted_logits, dim=-1) >= params.top_p
        sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
        logits = sorted_logits.scatter(-1, sorted_indices, sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).item()
```

### 3.4 调度器骨架与 M1 调度循环（`miniengine/scheduler.py`）

`Scheduler` 运行在独立的后台守护线程（`_loop`）中，空闲时以 `5 ms`（`time.sleep(0.005)`）休眠避免忙等；通过 `threading.Lock` 保护与 HTTP 服务线程共享的 `waiting` 双端队列。

- **`_step_baseline()`**：最朴素的基线实现——每次仅从 `waiting` 队首弹出 **1 条**请求，执行 `prefill(req)`，然后在内部 `while` 循环中逐 token 调用 `decode_step(req)` 直至结束，再返回。
- **`_step_batched()`**：Milestone 1 的目标实现——分为 Phase 1（准入并逐条 Prefill）与 Phase 2（对全部 `running` 请求执行单次 `batched_decode`），实现迭代级连续批处理。

```python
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

    def _step_batched(self) -> list[Request]:
        """
        Iteration-level batched step:
          Phase 1 — admit waiting requests and prefill them (per-request).
          Phase 2 — batched decode: one token for every running request.
        Newly prefilled requests join the decode batch in the same step.
        """
        finished: list[Request] = []

        # Phase 1: admit + prefill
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

        # Phase 2: batched decode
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

当请求结束时，`_finish_request()` 将状态置为 `RequestStatus.FINISHED`，清空 `req.kv_cache = None` 释放 GPU 显存（在 `paged` 模式下则调用 `self.engine.free_paged_state(req)`），并向 `req.token_queue` 放入结束哨兵 `TokenOutput(token_id=-1, token_text="", finished=True)`。

### 3.5 HTTP 服务层（`miniengine/server.py`）

`server.py` 刻意保持极薄，仅负责 HTTP 协议与内部 `Request` 对象的双向转换，暴露四个端点：

- `GET /health`：存活性检查，返回 `{"status": "ok"}`。
- `GET /v1/models`：返回当前加载的 `model_id`。
- `GET /cache_stats`：返回 Radix 前缀缓存实时统计（未启用时返回 `{"enabled": False}`）。
- `POST /v1/chat/completions`：
  1. 调用 `engine.tokenize_messages()` 套用 Chat Template 并编码为 `input_ids`。
  2. 构造 `SamplingParams` 与 `Request`，调用 `scheduler.add_request(req)` 入队。
  3. 若 `stream=True`，通过 `StreamingResponse(_stream_response(...), media_type="text/event-stream")` 以 SSE 逐 token 推送；内部借助 `await loop.run_in_executor(None, req.token_queue.get)` 在线程池中安全等待阻塞队列 `queue.Queue`，避免卡死 FastAPI 异步事件循环。在终帧附上 `usage`（含 `prompt_tokens`、`completion_tokens`、`total_tokens`、`cache_hit_tokens`）及 `data: [DONE]`。
  4. 若 `stream=False`，收集全部输出后返回标准 `chat.completion` JSON 响应。

### 3.6 纯 PyTorch Qwen3 模型实现（`miniengine/model.py`）

`model.py` 不依赖 `transformers` 的任何模型类（仅在 `ModelConfig.from_pretrained` 中读取 `AutoConfig`），直接使用 `nn.Module` 与 `nn.Linear` 构造与 HuggingFace safetensors 权重键名完全一致的 Qwen3 架构：

- **默认配置（以 Qwen3-4B 为参考）**：`vocab_size=151936`、`hidden_size=2560`、`intermediate_size=9728`、`num_hidden_layers=36`、`num_attention_heads=32`、`num_key_value_heads=8`（4:1 GQA）、`head_dim=128`（显式指定，不等于 `hidden_size // num_heads = 80`）、`rms_norm_eps=1e-6`、`rope_theta=5_000_000.0`、`tie_word_embeddings=True`。
- **零 CPU 拷贝加载（Meta Device + `assign=True`）**：`Engine.__init__` 在 `with torch.device("meta"):` 上下文中构建 `CausalLM`，随后 `load_weights()` 通过 `safetensors.torch.load_file(..., device=device)` 直接把分片权重加载到 GPU 并使用 `model.load_state_dict(..., assign=True)` 原地替换元张量；最后为非持久化 buffer `RotaryEmbedding.inv_freq` 重新物化 GPU 张量。
- **`RMSNorm`**：在 `float32` 下计算 `x.pow(2).mean(-1, keepdim=True)` 与 `torch.rsqrt`，再转回 `input_dtype` 乘以 `self.weight`，避免 BF16 下精度坍塌。
- **逐头 QK-Norm 与 RoPE**：`Attention.forward` 在线性投影并 reshape 为 `(batch, heads, seq_len, head_dim)` 后，先对 `q` 和 `k` 施加 `self.q_norm(q)` 与 `self.k_norm(k)`，再调用 `apply_rotary_emb(q, cos, sin)`（内部将 `cos`/`sin` 转回 `x.dtype` 防止 FP32 隐式提升）。
- **GQA 展开与可选 `attention_mask`**：在非分页路径下，若传入 `kv_cache`，先沿 `dim=2` 拼接历史与当前 K/V，然后通过 `expand` + `reshape` 将 KV 头数从 `num_kv_heads` 扩展至 `num_heads`。若提供了 `attention_mask`，调用 `F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)`；否则根据 `is_causal = kv_cache is None and seq_len > 1` 回退至原生因果核。
- **SwiGLU MLP**：`self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))`。

```python
class Attention(nn.Module):
    # ... 省略 __init__ 与 paged 分支 ...
        # Append to KV cache
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_kv = (k, v)

        # GQA: expand KV heads to match Q heads
        if self.num_kv_groups > 1:
            k = k[:, :, None, :, :].expand(-1, -1, self.num_kv_groups, -1, -1)
            k = k.reshape(bsz, self.num_heads, -1, self.head_dim)
            v = v[:, :, None, :, :].expand(-1, -1, self.num_kv_groups, -1, -1)
            v = v.reshape(bsz, self.num_heads, -1, self.head_dim)

        # Batched decode passes an explicit float mask; otherwise fall
        # back to the is_causal kernel path.
        if attention_mask is not None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        else:
            is_causal = kv_cache is None and seq_len > 1
            out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

        # Merge heads → project back
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(out), new_kv
```

### 3.7 执行引擎与 Batched Decode（`miniengine/engine.py`）

`Engine` 封装了分词（`tokenize_messages` 会尝试对 Qwen3 传入 `enable_thinking=False`）、停止符集合构建（`eos_token_id`、`pad_token_id`、`<|im_end|>`、`<|endoftext|>`、`<|end|>`）、单请求 `prefill` / `decode_step` 以及 Milestone 1 核心方法 `batched_decode`：

```python
    @torch.inference_mode()
    def batched_decode(self, requests: list[Request]) -> list[int]:
        if not requests:
            return []

        batch_size = len(requests)
        num_layers = len(requests[0].kv_cache)

        # Stack last generated token from each request → (batch, 1)
        input_ids = torch.tensor(
            [[req.output_ids[-1]] for req in requests],
            dtype=torch.long,
            device=self.device,
        )

        # Each request's current KV length and the per-request RoPE position
        cache_lens = [req.kv_cache[0][0].shape[2] for req in requests]
        max_cache_len = max(cache_lens)
        position_ids = torch.tensor(
            [[cl] for cl in cache_lens],
            dtype=torch.long,
            device=self.device,
        )

        # Pad and stack KV caches per layer to (batch, kv_heads, max_cache_len, head_dim)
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

        # Mask shape (batch, 1, 1, max_cache_len + 1): the attention forward
        # appends the new token to the cache, so kv_len = max_cache_len + 1.
        # Mask only the padding window [cl, max_cache_len) per request.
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

        logits, new_kv_caches = self.model(
            input_ids,
            position_ids,
            kv_caches=padded_kv_caches,
            attention_mask=attention_mask,
        )

        # Extract each request's real KV (actual prefix + new token at -1).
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

---

## 4. 基准测试套件规格（`bench_serving.py` & `bench_accuracy.py`）

两套基准脚本均以异步 HTTP 客户端形式向**已启动的 MiniEngine 服务**发送请求，用于量化吞吐/延迟收益并校验精度零退化。

### 4.1 服务吞吐与延迟基准（`benchmark/bench_serving.py`）

从 [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) 流式数据集采样真实用户 Prompt，并按指定分布截断或填充至目标输入长度，发送 `stream: true`、`temperature: 0` 请求。支持**闭环并发扫描**（固定异步 worker 池）与**开环泊松到达**（按指数分布间隔 $\text{Exp}(1/r)$ 发压，真实暴露排队延迟与过载行为）。

```bash
# 默认配置：1024 输入 / 512 输出，randomness 0.5，扫描并发 1→32
python -m benchmark.bench_serving

# 自定义输入输出长度与长度随机度
python -m benchmark.bench_serving --input-len 512 --output-len 256 --randomness 0.5

# 指定并发档位与每档总请求数
python -m benchmark.bench_serving --concurrencies 1,4,16 --num-requests 50

# 开环泊松到达模式：8 req/s 或速率扫描
python -m benchmark.bench_serving --request-rate 8 --num-requests 200
python -m benchmark.bench_serving --request-rates 1,2,4,8 --num-requests 200
```

**关键参数说明：**

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--base-url` | `http://localhost:8000` | 服务端地址 |
| `--model` | 自动从 `/v1/models` 检测 | 用于加载分词器构造精确长度请求 |
| `--input-len` | `1024` | 目标输入长度（tokens） |
| `--output-len` | `512` | 目标输出长度（tokens） |
| `--randomness` | `0.5` | 长度随机度：`1.0` = 全固定为目标长度；`0.0` = 在 `[1, target]` 均匀采样；`0.5` = 在 `[target/2, target]` 均匀采样 |
| `--concurrencies` | `1,2,4,8,16,32` | 闭环并发扫描档位（设置 `--request-rate(s)` 时忽略） |
| `--num-requests` | 闭环默认 `max(conc*2, 8)`；开环默认 `200` | 每档发送的总请求数 |
| `--request-rate` / `--request-rates` | `None` | 开环泊松到达速率（req/s），两者互斥 |
| `--seed` | `42` | 随机种子 |

**每档输出指标：** `TTFT_p50` / `TTFT_p99`（首 token 延迟，ms）、`Compl_p50` / `Compl_p99`（端到端完成延迟，ms）、`TPOT_p50` / `TPOT_p99`（每输出 token 耗时，按 `(end - first_token) / (out_tokens - 1)` 计算，ms）、`GenTok/s`（生成吞吐 `total_out / total_time`）以及成功请求数 `OK`。

### 4.2 精度回归门禁（`benchmark/bench_accuracy.py`）

以 `temperature=0` 非流式请求评测 **MMLU**（多选题，默认 200 题、`max_tokens=32`）或 **GSM8K**（数学应用题，默认 100 题、`max_tokens=512`），验证批处理改造没有破坏数值与位置编码正确性：

```bash
# MMLU — 200 题，输出极短，评测快
python -m benchmark.bench_accuracy --dataset mmlu --num-samples 200

# GSM8K — 100 道数学应用题
python -m benchmark.bench_accuracy --dataset gsm8k --num-samples 100

# 按学科过滤 MMLU
python -m benchmark.bench_accuracy --dataset mmlu --subjects abstract_algebra,anatomy
```

关键参数：`--dataset`（`mmlu` / `gsm8k`）、`--num-samples`、`--max-tokens`、`--concurrency`（默认 `8`）、`--base-url`、`--subjects`。

---

## 5. Milestone 1 任务说明书（`milestones/milestone1.md`）

### 5.1 目标（Objective）

将朴素调度器从**一次只处理单个请求**改造为**在单次 GPU 前向传播中批处理多个请求**，随后进一步升级为**迭代级（连续）批处理（Iteration-Level / Continuous Batching）**，使新到达的请求无需等待整批请求全部排空即可加入当前运行批次。

在 Milestone 1 中，所有显存分配仍然按需动态进行（on-the-fly）——暂不引入内存池或分页机制。KV Cache 仍是由 PyTorch 默认 CUDA 分配器管理的逐请求连续张量。

### 5.2 背景（Background）

基线调度器（Baseline）采用最朴素的策略：挑选一个请求，完成其 Prefill，再将其 Decode 至结束，然后才处理下一个请求。在这种模式下，GPU 大部分时间处于空闲状态，因为每次前向传播本质上只是单序列的**矩阵-向量乘法（Matrix-Vector Product）**。

现代 GPU 是为大规模**矩阵-矩阵乘法（Matrix-Matrix Multiplication）**设计的。将多个请求合并到单次前向传播中，会把细长的矩阵-向量算子转化为厚实的矩阵-矩阵算子，从而大幅提升硬件利用率。

### 5.3 Part A：带填充的批处理前向传播（Batched Forward Pass）

#### 需要修改的内容

1. **Scheduler（`miniengine/scheduler.py`）**：不再把单个请求一直跑到结束，而是从等待队列 `waiting` 中准入最多 `max_running` 条请求，对每条请求分别执行 Prefill（仍逐条进行），随后在单次批处理前向传播中**同时对所有正在运行的请求执行 Decode**。
2. **Engine（`miniengine/engine.py`）**：新增 `batched_decode(requests)` 方法，完成以下步骤：
   - 堆叠每条请求上一步生成的最后一个 token → 形状 `(batch, 1)`
   - 将各请求的 KV Cache 填充对齐到当前批内的最大缓存长度 `max_cache_len`
   - 构造注意力掩码（Attention Mask）以屏蔽填充位置
   - 执行一次批处理模型前向传播
   - 提取每条请求真实的 KV Cache（真实历史部分 + 新生成的 token）并完成采样
3. **Model（`miniengine/model.py`）**：将可选参数 `attention_mask` 沿着 `Attention → TransformerBlock → TransformerModel → CausalLM` 链路透传。当提供 `attention_mask` 时，将其传给 `F.scaled_dot_product_attention(attn_mask=...)`；当为 `None` 时，回退到原有的 `is_causal` 逻辑。

#### 核心技术细节

- **填充与掩码构造（Padding）**：假设一个批次内各请求的缓存长度为 `[100, 200, 150]`，需在序列维（dim=2）上将所有 KV Cache 填充到 `200`。模型内部拼接新 token 的 K/V 后，总 KV 长度为 `201`。注意力掩码形状为 `(batch, 1, 1, 201)`——需要掩盖每条请求**真实缓存末尾到索引 `200` 之间**的填充区间。
- **RoPE 位置编码正确性（RoPE correctness）**：每条请求的 `position_ids` 必须是它**自身的真实缓存长度**（而非填充后的统一长度 `max_cache_len`）。旧缓存中的 K 向量在当初计算时就已经编码了正确的 RoPE；填充位置会被注意力掩码屏蔽，因此其 RoPE 值无关紧要。
- **前向后的 KV 提取（KV extraction after forward）**：模型前向返回的 KV 张量形状为 `(batch, kv_heads, max_cache_len + 1, head_dim)`，中间夹着无效的填充片段。对于真实历史长度为 `L` 的第 `i` 条请求，必须截取 `[:, :, :L, :]`（旧历史）和 `[:, :, -1:, :]`（新 token）并拼接在一起，切勿把中间的零填充保留到下一步。
- **Prefill 保持非批处理（Prefill stays unbatched）**：不同请求的 Prompt 长度差异很大，做批处理 Prefill 需要处理变长填充与复杂的因果掩码。解码阶段才是吞吐增益的主要来源——Prefill 只是每条请求一次性的开销。

#### 预期性能提升

在并发度 `concurrency = 16` 时，批处理 Decode 应比基线实现快 **5–7×**，因为各线性层（QKV 投影、MLP）现在处理的是 `(16, ...)` 的批量张量，而不是 16 次独立的 `(1, ...)` 调用。

### 5.4 Part B：连续批处理 / 迭代级批处理（Continuous Batching）

#### 需要修改的内容

重写调度器的 `step()`（对应代码中的 `_step_batched()`），使其按以下两阶段运行：

1. **Phase 1**：对所有新准入的请求逐条执行 Prefill（one by one）
2. **Phase 2**：对**所有**正在运行的请求（包括刚刚在 Phase 1 完成 Prefill 的新请求）执行单次批处理 Decode（`batched_decode`）
3. 凡是完成生成的请求立即从 `running` 中移除；其占用的并发槽位在**下一次 `step()`** 立即可供新请求使用。

这意味着批次组成在**每一次迭代**都会动态变化——刚刚结束 Prefill 的请求在同一 `step()` 内就能直接加入 Decode 批次，而已完成请求的槽位也会在下一 `step()` 立刻释放给等待队列。任何请求都不再需要等待整批排空才能被准入。

#### 为什么这很重要

在静态批处理（Static Batching）下，如果一个包含 8 条请求的批次中有 1 条提前结束，它的槽位就会一直闲置，直到其余 7 条全部生成完毕。而在迭代级批处理下，等待队列中的新请求在紧接着的下一个 `step()` 就能填补空位，从而显著改善三大指标：

- **首字延迟（TTFT, Time-to-first-token）**：新请求无需干等旧批排空，启动更快。
- **GPU 空闲时间（GPU idle time）**：只要还有等待工作，批次就能持续保持满载。
- **尾延迟（Tail latency）**：短请求不会被同批里的长生成请求“绑架”拖累。

### 5.5 验证方法与验收指标（Validation & Files to Modify）

使用服务基准脚本量化对比改动前后的提升：

```bash
# 启动服务器（在 L4/A100 等支持 BF16 的 GPU 上推荐 bfloat16；T4 上可用 float16）
python -m miniengine --model Qwen/Qwen3-4B-Instruct-2507 --dtype bfloat16 --mode batched

# 运行服务吞吐与延迟基准测试
python -m benchmark.bench_serving --input-len 512 --output-len 256 --concurrencies 1,4,8,16
```

**需与 Baseline 对比的核心指标：**

| 指标 | 预期变化与观测位置 |
| :--- | :--- |
| **Generation throughput (tok/s)** | 应随并发度显著扩展（在 `conc=16` 时达到 baseline 的 **5–7×**） |
| **TTFT p50** | 应与 baseline 持平或略优（连续批处理下排队时间减少） |
| **Completion latency p50** | 在较高并发下应大幅下降 |

**需修改的文件清单：**

| 文件 | 修改内容 |
| :--- | :--- |
| `miniengine/model.py` | 为 `Attention`、`TransformerBlock`、`TransformerModel`、`CausalLM` 的 `forward` 添加 `attention_mask` 参数 |
| `miniengine/engine.py` | 新增 `batched_decode()` 方法 |
| `miniengine/scheduler.py` | 重写 `step()`（实现 `_step_batched()`）以支持批处理与迭代级连续批处理 |
