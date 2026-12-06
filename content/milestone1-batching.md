本节对应 Stanford CS349D（Spring 2026，*AI Inference Infrastructure*）的 **Lecture 04**（Wed Apr 8：Programming Assignment Meeting 1）与 **MiniEngine Milestone 1**（截止日期：Mon Apr 20，与 [Lecture 07：投机解码](../lec07-speculative-decoding/) 同步）。在理论层面，本里程碑将 [Lecture 05：批处理与迭代级调度](../lec05-batching/) 中的 Roofline 算术强度分析与 Orca 迭代级调度思想直接落地为可运行的推理引擎代码；在工程层面，完整覆盖 **Milestone 1** 任务说明书（`milestones/milestone1.md`）、GCP GPU 虚拟机（NVIDIA T4 / L4）部署指南（`setup-vm/README.md`）、`CS349D-MiniEngine` 全模块源码（`__init__.py`、`__main__.py`、`core.py`、`sampler.py`、`scheduler.py`、`server.py`、`model.py`、`engine.py`、`kv_memory_pool.py`）以及吞吐/精度基准测试套件（`bench_serving.py`、`bench_accuracy.py`）。

---

## 1. Milestone 1 任务说明书与系统性能建模（`milestones/milestone1.md`）

### 1.1 任务目标（Objective）与内存假设边界

Milestone 1 的核心目标是将基线（Baseline）的朴素调度器分两阶段升级：

1. **批处理前向传播**（Batched Forward Pass）：从**一次仅处理单个请求**改造为**在单次 GPU 前向传播中同时批处理多个请求**；
2. **迭代级（连续）批处理**（Iteration-Level / Continuous Batching）：进一步消除静态批处理的整批等待约束，使新到达的请求无需等待当前运行批次全部排空即可在单步粒度动态加入运行批次。

**内存管理边界**：在 Milestone 1 中，所有显存分配均保持**按需动态分配**（on-the-fly）——暂不引入预分配内存池或分页（Paging）机制。KV Cache 仍是由 PyTorch 默认 CUDA 缓存分配器管理的**逐请求连续张量**（contiguous per-request tensors）。显存池化与分页注意力属于 [Milestone 2：分页 KV Cache 与 CUDA Graph](../milestone2-paged-kv/) 的范畴。

### 1.2 背景（Background）与硬件 Roofline 定量建模

基线调度器采取最朴素的串行策略：从等待队列中挑选 1 条请求，完成其 Prefill，再将其 Decode 至生成结束，最后才取下一条请求。在此模式下，GPU 绝大部分时间处于算力闲置状态，因为解码阶段的每次前向传播本质上只是单序列的**矩阵–向量乘法**（GEMV，Matrix-Vector Product）。现代 GPU 的 Tensor Core 专为大规模**矩阵–矩阵乘法**（GEMM，Matrix-Matrix Multiplication）设计；将多条请求合并到单次前向传播中，会把细长的矩阵–向量算子转化为厚实的矩阵–矩阵算子，从而显著抬升硬件算力利用率。

结合课程推荐基准模型 **Qwen3-4B**（$N_{\text{layers}} = 36$、$d_{\text{model}} = 2560$、$d_{\text{ffn}} = 9728$、$H_q = 32$、$H_{\text{kv}} = 8$、$d_h = 128$、BF16 参数量约 $4\text{B}$，权重显存 $2P \approx 8.0\text{ GB}$）与课程 GCP 实验卡（NVIDIA T4 / L4），可以对 Milestone 1 的加速上限做精确的一阶 Roofline 推导：

1. **硬件屋顶线拐点**（Ridge Point）：

$$I_{\text{ridge}} = \frac{F_{\text{peak}}}{B_{\text{mem}}}$$

- **NVIDIA L4**（$24\text{ GB}$ GDDR6，带宽 $B_{\text{mem}} = 300\text{ GB/s}$，BF16 Tensor Core 峰值 $F_{\text{peak}} \approx 121\text{ TFLOPS}$）：$I_{\text{ridge}}^{\text{L4}} \approx 403\text{ FLOPs/Byte}$。
- **NVIDIA T4**（$16\text{ GB}$ GDDR6，带宽 $B_{\text{mem}} = 300\text{ GB/s}$，FP16 Tensor Core 峰值 $F_{\text{peak}} \approx 65\text{ TFLOPS}$）：$I_{\text{ridge}}^{\text{T4}} \approx 217\text{ FLOPs/Byte}$。

2. **单步解码的权重共享与 KV Cache 访存开销**：在批大小为 $B$、采用右填充对齐到批内最大历史长度 $L_{\max} = \max_{1 \le i \le B} L_i$ 的情况下，单 Token 全 36 层的 KV Cache 体积（BF16 / FP16，$b_{\text{kv}} = 2\text{ B}$）为：

$$\text{Bytes}_{\text{kv/tok}} = 2 \cdot N_{\text{layers}} \cdot H_{\text{kv}} \cdot d_h \cdot b_{\text{kv}} = 2 \times 36 \times 8 \times 128 \times 2\text{ B} = 147{,}456\text{ B} = 144\text{ KiB/token}$$

一次批处理 Decode 前向的线性层算术强度 $I_{\text{linear}}(B) \approx B\text{ FLOPs/Byte}$。在 $B = 16 \ll I_{\text{ridge}}$ 时，系统仍完全处于**显存带宽受限区**，单步理论延迟由显存搬运总量决定：

$$T_{\text{step}}(B, L_{\max}) \approx \frac{\overbrace{2P}^{\text{模型权重（跨请求共享）}} + \overbrace{B \cdot L_{\max} \cdot \text{Bytes}_{\text{kv/tok}}}^{\text{填充后全批 KV 读取}} + \overbrace{\Delta_{\text{pad/cat}}(B, L_{\max})}^{\text{M1 填充/拼接额外拷贝}}}{B_{\text{mem}}}$$

以 `bench_serving.py` 验证配置（`--input-len 512 --output-len 256`，单请求最大上下文 $L_{\max} \approx 768$）为例：
- 当 $B = 1$ 时，单步访存约 $8.0\text{ GB} + 0.11\text{ GB} = 8.11\text{ GB}$，每步仅产出 1 个 Token；
- 当 $B = 16$ 时，权重仍只读取一次（$8.0\text{ GB}$），全批 KV 读取约 $16 \times 768 \times 144\text{ KiB} \approx 1.77\text{ GB}$，但 Milestone 1 在每步需要执行逐层 `F.pad`、`torch.cat` 堆叠、模型内再次 `torch.cat` 追加新 Token、前向后再切片 `torch.cat` 提取真实 KV，以及 16 次独立的逐请求采样（含 `.item()` GPU–CPU 同步）。叠加 Python 调度与张量分配开销后，最终在 `concurrency = 16` 处录得的端到端吞吐加速比落在 **5–7×** 区间，与模型预期吻合。

### 1.3 Part A：带填充的批处理前向传播（Batched Forward Pass）

#### 需要修改的三处核心模块

1. **Scheduler**（`miniengine/scheduler.py`）：不再把单条请求从头跑到尾，而是从等待队列 `waiting` 中准入最多 `max_running` 条请求，对每条请求分别执行 Prefill（仍逐条执行），随后在单次批处理前向传播中**同时对所有正在运行的请求执行 Decode**。
2. **Engine**（`miniengine/engine.py`）：新增 `batched_decode(requests)` 方法，依次完成：
   - 堆叠每条请求上一步生成的最后一个 Token，得到形状 `(batch, 1)` 的 `input_ids`；
   - 将各请求的 KV Cache 填充对齐至当前批内的最大缓存长度 `max_cache_len`；
   - 构造注意力掩码（Attention Mask）以屏蔽填充位置；
   - 执行一次批处理模型前向传播；
   - 提取每条请求真实的 KV Cache（真实历史前缀 + 新生成的 Token）并采样下一个 Token。
3. **Model**（`miniengine/model.py`）：将可选参数 `attention_mask` 沿着 `Attention → TransformerBlock → TransformerModel → CausalLM` 调用链透传。当提供了 `attention_mask` 时，传入 `F.scaled_dot_product_attention(attn_mask=...)`；当为 `None` 时，回退至原有的 `is_causal` 逻辑。

#### 四项关键技术细节

**1. 填充几何与注意力掩码构造（Padding）**

假设当前批次包含 3 条请求，各自历史缓存长度为 $L = [100, 200, 150]$，则 $L_{\max} = 200$。在序列维（`dim=2`）右侧将所有 KV Cache 零填充至 `200`。进入 `Attention.forward` 后，模型把本步新计算的 1 个 Token 的 K/V 追加到末尾，总 KV 长度变为 $L_{\max} + 1 = 201$。因此注意力掩码张量的形状必须是 `(batch, 1, 1, 201)`（广播至全部 `num_heads` 个查询头与 `q_len = 1`），精确掩盖每条请求从自身真实长度 $L_i$ 到 $L_{\max}$ 之间的填充空洞：

$$M_{i, 0, 0, j} = \begin{cases} 0, & 0 \le j < L_i \quad \text{（真实历史 KV）} \\ -\infty, & L_i \le j < L_{\max} \quad \text{（右填充空洞，必须屏蔽）} \\ 0, & j = L_{\max} \quad \text{（本步新拼接 Token，必须可见）} \end{cases}$$

其张量内存排布与掩码对应关系如下：

```text
索引位置 j:      0 ........... 99 | 100 ......... 149 | 150 ......... 199 |  200 (new)
                 ──────────────────┼───────────────────┼───────────────────┼────────────
Req 0 (L=100):  [  真实历史 KV (0)  ][   零填充 (-inf)   ][   零填充 (-inf)   ][ 新 KV (0) ]
Req 1 (L=200):  [            真实历史 KV (0)                                ][ 新 KV (0) ]
Req 2 (L=150):  [        真实历史 KV (0)                ][   零填充 (-inf)   ][ 新 KV (0) ]
                                                                             ▲
                                              拼接新 Token 后处于索引 -1（即 200），掩码为 0
```

**2. RoPE 位置编码正确性（RoPE Correctness）**

每条请求的 `position_ids` 必须是其**自身的真实缓存长度** $L_i$（上例中为 `[[100], [200], [150]]`），**绝不能**填成统一填充后的 `max_cache_len`（`200`）。原因在于：
- 历史缓存中位置 $p \in [0, L_i)$ 的键向量 $k_p$ 在此前生成时已经施加了正确的旋转矩阵 $R_{\Theta, p}$；
- 当本步查询向量使用真实位置 $L_i$ 施加旋转矩阵 $R_{\Theta, L_i}$ 时，二者内积满足 RoPE 相对位置不变性：

$$\left(R_{\Theta, L_i} \mathbf{q}_{L_i}\right)^\top \left(R_{\Theta, p} \mathbf{k}_p\right) = \mathbf{q}_{L_i}^\top R_{\Theta, p - L_i} \mathbf{k}_p$$

- 填充区间 $j \in [L_i, L_{\max})$ 的注意力分数在 Softmax 前被加上 $-\infty$，归一化权重严格为 $0$，因此填充槽位里的数值与位置编码完全不参与加权求和。

**3. 前向传播后的 KV 提取（KV Extraction After Forward）**

模型前向返回的 `new_kv_caches` 每层张量形状为 `(batch, kv_heads, max_cache_len + 1, head_dim)`，中间夹杂了零填充片段。对于真实历史长度为 $L_i$ 的第 $i$ 条请求，必须沿序列维截取两段并重新拼接：
- 真实历史部分：`k_full[:, :, :L_i, :]`（长度为 $L_i$）
- 本步新增 Token：`k_full[:, :, -1:, :]`（长度为 $1$）

拼接后的张量长度为 $L_i + 1$，彻底剥离中间空洞并写回 `req.kv_cache`。若忘记剥离，空洞会被永久保留进下一步的 `cache_len` 中，导致后续所有步的 RoPE 位置与注意力计算全部错位。

**4. Prefill 保持非批处理（Prefill Stays Unbatched）**

不同请求的 Prompt 长度差异极大，若在无分页内存池的前提下做批处理 Prefill，需要构造复杂的二维变长因果+填充掩码，并在短 Prompt 上浪费大量矩阵乘法算力。另一方面，单条 Prompt 自身已具备 $S \gg 1$ 个 Token，单次 Prefill 本身就是高算术强度的 GEMM 且属于每条请求的一次性开销；而真正决定服务吞吐上限的是反复执行数百步的 Decode 阶段。因此 Milestone 1 保持 Prefill 逐条执行，将批处理精力聚焦在 Decode 阶段（变长无填充的 Packed Batched Prefill 将在 [Milestone 2](../milestone2-paged-kv/) 中随 FlashAttention Varlen / FlashInfer 引入）。

#### 预期性能提升（Expected Improvement）

在并发度 `concurrency = 16` 时，批处理 Decode 应当比基线快 **5–7×**，因为模型中所有线性层（QKV 投影、O 投影、SwiGLU MLP）现在每次处理的是 `(16, ...)` 批量矩阵，而非 16 次独立的 `(1, ...)` 向量调用。

### 1.4 Part B：迭代级连续批处理（Continuous Batching / Iteration-Level Batching）

#### 调度器 `step()` 两阶段改造

将调度器的单步迭代函数 `step()`（在代码库中对应 `_step_batched()`）重构为两阶段循环：

1. **Phase 1（准入与 Prefill）**：在 `len(self.running) + len(to_prefill) < self.max_running` 约束下，从 `waiting` 队首准入新请求并逐条执行 `prefill()`。若首 Token 尚未触发终止条件，将其追加进 `self.running`；
2. **Phase 2（全量 Batched Decode）**：对**所有**正在运行的请求（包含刚刚在 Phase 1 完成 Prefill 的新请求）执行单次 `batched_decode()` 前向传播；
3. **即时退役与槽位释放**：凡是在本步达到 `max_new_tokens` 或生成停止符（Stop Token）的请求，立即从 `self.running` 移除并释放其 KV Cache；空出的并发槽位在**紧接着的下一次 `step()`** 立即可被等待队列中的新请求填补。

这意味着运行批次的成员构成在**每一次迭代**都会动态演化——新请求刚结束 Prefill 就能在同一 `step()` 内无缝合流进 Decode 批次，已完成请求的槽位也在下一 `step()` 瞬间释放，没有任何请求需要等待整批排空。

#### 为什么迭代级批处理至关重要

对比**静态批处理**（Static Batching）与**迭代级连续批处理**（Continuous Batching）在变长生成负载下的时间线：

```text
【静态批处理 Static Batching：整批被最长请求锁死】
Slot 0 (Req A, out=4):  [P][D][D][D][─────── 空置气泡 Bubble ───────]  │ 直到全批结束才接新请求
Slot 1 (Req B, out=10): [P][D][D][D][D][D][D][D][D][D]                │
Slot 2 (Req C, out=6):  [P][D][D][D][D][D][─── 空置气泡 Bubble ───]    │
Slot 3 (Req D, out=3):  [P][D][D][───────── 空置气泡 Bubble ─────────] │

【迭代级连续批处理 Continuous Batching：槽位在下一 step() 立即重填】
Slot 0: [P_A][D][D][D] │ [P_E][D][D][D][D][D] │ [P_H][D]...
Slot 1: [P_B][D][D][D][D][D][D][D][D][D]      │ [P_I][D]...
Slot 2: [P_C][D][D][D][D][D] │ [P_G][D][D][D][D]...
Slot 3: [P_D][D][D]    │ [P_F][D][D][D][D][D][D][D]...
```

若以 $O_i$ 表示批次内第 $i$ 条请求的输出长度，静态批处理的理论槽位浪费比例（Bubble Ratio）为：

$$\text{Bubble}_{\text{static}} = 1 - \frac{\frac{1}{B}\sum_{i=1}^{B} O_i}{\max_{1 \le i \le B} O_i}$$

在 `bench_serving.py` 默认配置 `--randomness 0.5`（输出长度在 $[O/2, O]$ 均匀分布）、$B = 16$ 时，样本均值为 $0.75 O$，最大值期望为 $\left(0.5 + 0.5 \cdot \frac{B}{B+1}\right) O \approx 0.971 O$，静态批处理将白白浪费约 **$22.7\%$** 的有效槽位；若 `--randomness 0.0`（$[1, O]$ 均匀分布），空置率更是攀升至 **$47\%$** 左右。迭代级批处理直接带来三大核心收益：

- **降低首字延迟（TTFT，Time-to-First-Token）**：新到达请求无需等待旧批最长请求结束，排队时间大幅缩短；
- **消除 GPU 空闲时间（GPU Idle Time）**：只要等待队列仍有请求，运行批次始终贴近 `max_running` 满载；
- **压低尾延迟（Tail Latency）**：短生成请求完成后立即返回流式终帧并释放槽位，不再被同批长生成请求“绑架”。

> **细微行为与后续演进注记**：在 Milestone 1 的 `_step_batched()` 中，新准入请求在 Phase 1 完成 Prefill 产出第 1 个 Token 后，会直接进入同一轮 `step()` 的 Phase 2，因此它在单次 `step()` 内会连续产出第 1 和第 2 个 Token。此外，当突发多个长 Prompt 同时到达时，Phase 1 逐条串行 Prefill 仍会拉长存量 Decode 请求的该步间隔（即 **Prefill–Decode 干扰**），这一结构性瓶颈将在 [Lecture 06：PD 分离与混批](../lec06-disaggregation/) 和 [Milestone 3：分块 Prefill 与 Radix 前缀缓存](../milestone3-chunked-radix/) 中通过 Chunked Prefill 解决。

### 1.5 验证命令、验收指标与修改文件清单（Validation & Files to Modify）

使用配套的服务基准测试脚本验证加速效果（同时应搭配 `bench_accuracy.py` 做精度回归）：

```bash
# Start the server
python -m miniengine --model Qwen/Qwen3-4B-Instruct-2507 --dtype bfloat16

# Run benchmark
python -m benchmark.bench_serving --input-len 512 --output-len 256 --concurrencies 1,4,8,16
```

> **模式标志提醒**：在课程完整参考代码中，`--mode` 默认值为 `paged`（Milestone 2）；进行 Milestone 1 基线与连续批处理对比实验时，需分别显式传入 `--mode baseline` 与 `--mode batched`。若实验机为 NVIDIA T4（Turing 架构，无原生 BF16 Tensor Core），应改用 `--dtype float16`。

**与 Baseline 对比的核心验收指标**：

| 指标（Metric） | 观测重点与验收标准（Where to look） |
| :--- | :--- |
| **Generation throughput (tok/s)** | 应随并发度显著扩展，在 `conc=16` 时达到基线的 **5–7×** |
| **TTFT p50** | 应与基线持平或略优（连续批处理显著减少队头等待） |
| **Completion latency p50** | 在较高并发下应大幅下降 |

**Milestone 1 需修改的文件清单**：

| 文件（File） | 修改内容（Changes） |
| :--- | :--- |
| `miniengine/model.py` | 为 `Attention`、`TransformerBlock`、`TransformerModel`、`CausalLM` 的 `forward` 方法添加 `attention_mask` 参数 |
| `miniengine/engine.py` | 新增 `batched_decode()` 方法 |
| `miniengine/scheduler.py` | 重写 `step()`（即实现 `_step_batched()`）以支持批处理与迭代级连续批处理 |

---

## 2. GCP GPU 虚拟机环境配置指南（`setup-vm/README.md`）

开始基准评测与代码改造前，需按官方 `setup-vm/README.md` 流程在 Google Cloud Platform（GCP）上申请课程教育算力额度并创建 GPU 虚拟机实例。

### Step 1：申请 GCP 教育算力额度（Claim your GCP Education Credits）

访问教育优惠券申请页面，填写姓名与学校邮箱以获取抵扣码：

- **优惠券申请链接**：https://gcp.secure.force.com/GCPEDU?cid=uux3Hqhg5gw72jUo2afeGBrKmtVmmk9Pko70Zpjren3HkwerIBnW%2FVP4av8adauz/

![优惠券申请表单：填写姓名与学校邮箱以领取 GCP 教育抵扣券](/assets/images/01-coupon-request.png)

### Step 2：兑换教育额度（Apply the Credits）

前往 GCP 教育额度兑换页面，填入邮件收到的优惠券代码完成账单绑定：

- **额度兑换页面**：https://console.cloud.google.com/education

![GCP 教育额度兑换界面：输入收到的 Coupon Code 完成绑定](/assets/images/02-credit-application.png)

### Step 3：创建 GPU 虚拟机实例（Create a VM with GPU）

在 Compute Engine 中按以下规格创建虚拟机实例：

- **区域**（Region）：`us-central1`（其他支持目标 GPU 的区域同样可行）
- **可用区**（Zone）：任意（any）
- **GPU 型号**（GPU type）：NVIDIA T4 或 **NVIDIA L4**
- **GPU 数量**（Number of GPUs）：`1`
- **机器类型**（Machine type）：推荐选择 `highmem` 实例（宿主机内存 **> 20 GB**），避免模型权重加载与分词/数据集缓存引发主机 OOM
- **供货模式**（Provision）：选择 **Spot**（抢占式实例）以获得更好的 GPU 库存可用性与更低成本
- **磁盘**（Disk）：推荐 **100 GB** 存储空间（存放 HuggingFace 模型权重分片、WildChat/MMLU 数据集与 Python 环境）
- **系统镜像**（Image）：推荐 **Deep Learning VM Image**（预装 NVIDIA 驱动、CUDA 工具链与常用科学计算库，大幅简化环境初始化）

> **GPU 配额提示（Note）**：新建 GCP 项目默认 GPU 配额可能为 `0`，需要先在 IAM & Admin → Quotas 中申请提升 `GPUs (all regions)` 配额（`0/0 → 1`）。该申请通常由系统自动审批，仅需数分钟即可生效。

![VM 配置界面：选择 NVIDIA T4 / L4 GPU、1 块 GPU 与 Spot 供货模式](/assets/images/03-vm-configuration.png)

![VM 存储与系统镜像配置：选择 Deep Learning 镜像与 100 GB 启动盘](/assets/images/04-vm-image.png)

| GPU 型号 | 架构与算力代际 | 显存容量与带宽 | 数据精度支持 | 课程里程碑适配建议 |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA T4** | Turing（SM 7.5） | $16\text{ GB}$ GDDR6 / $300\text{ GB/s}$ | FP16 Tensor Core（无原生 BF16） | 可完成 Milestone 1（须传 `--dtype float16`）；M2 的 FlashAttention-2 需要 SM 8.0+ |
| **NVIDIA L4** | Ada Lovelace（SM 8.9） | $24\text{ GB}$ GDDR6 / $300\text{ GB/s}$ | 原生 BF16 / FP16 / FP8 | **全里程碑官方基准卡**，完整支持 `--dtype bfloat16`、FlashAttention-2 与 FlashInfer |

---

## 3. MiniEngine 架构总览、依赖与快速启动（`README.md` & `pyproject.toml`）

**MiniEngine** 是一个面向教学的极简 LLM 推理服务引擎，设计灵感源自 [mini-sglang](https://github.com/sgl-project/mini-sglang)。引擎对外暴露兼容 OpenAI 规范的 HTTP API，并刻意将**调度器**（Scheduler）解耦为贯穿四个里程碑的核心优化靶点。

### 3.1 系统架构与模块分工

```text
┌──────────┐     ┌─────────────┐     ┌───────────┐
│  Client   │────▶│  HTTP Server │────▶│ Scheduler  │
│ (curl/py) │◀────│  (FastAPI)   │◀────│  (Thread)  │
└──────────┘     └─────────────┘     └─────┬─────┘
                                           │
                                     ┌─────▼─────┐
                                     │   Engine   │
                                     │ (HF Model) │
                                     └───────────┘
```

| 模块 | 文件路径 | 职责说明 |
| :--- | :--- | :--- |
| **core** | `miniengine/core.py` | 核心数据结构：`Request`、`SamplingParams`、`TokenOutput`、`RequestStatus` |
| **model** | `miniengine/model.py` | 纯 PyTorch 裸写的 Qwen3 模型（GQA + QK-Norm + RoPE + SwiGLU），直接加载 HuggingFace safetensors 权重 |
| **engine** | `miniengine/engine.py` | 封装 `model.CausalLM`——负责分词、Prefill、单请求 Decode 与批处理 Decode（以及后续 M2 的分页推理与 CUDA Graph） |
| **sampler** | `miniengine/sampler.py` | Top-k / Top-p / Temperature / Repetition Penalty 采样 |
| **scheduler** | `miniengine/scheduler.py` | 请求调度主循环（**核心优化靶点**） |
| **server** | `miniengine/server.py` | 兼容 OpenAI API 的 FastAPI 服务器，支持 SSE 流式推送 |

### 3.2 项目依赖规格（`pyproject.toml`）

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

[tool.setuptools.packages.find]
where = ["."]
```

### 3.3 快速启动（Quick Start）

```bash
# Install
pip install -e .

# Launch (downloads model on first run)
python -m miniengine --model Qwen/Qwen3-4B-Instruct-2507

# Test with curl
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

## 4. 全模块源码精解（一）：入口、数据结构、采样器、调度器与服务层

为使后续四个里程碑的迭代改造做到完全透明，本节与第 5、6 节完整保留并逐行解析 MiniEngine 的全部核心源码。

### 4.1 包入口与 CLI 启动装配（`__init__.py` & `__main__.py`）

`miniengine/__init__.py` 仅定义包描述与版本号：

```python
"""MiniEngine - A minimal LLM serving engine for educational purposes."""

__version__ = "0.1.0"
```

`miniengine/__main__.py` 是命令行入口，统一承接 Milestone 1（`baseline` / `batched`）与 Milestone 2（`paged` / `torch_compile` / `cuda_graph`）的全部启动参数，并在启动 `uvicorn` HTTP 服务前完成 `Engine`、`Scheduler` 与 `server` 模块全局引用的装配及调度器后台线程的拉起：

```python
"""
CLI entry point — launch the MiniEngine server.

Usage:
    # Milestone 1 baseline
    python -m miniengine --model Qwen/Qwen3-8B --mode batched

    # Milestone 2: paged + torch.compile
    python -m miniengine --model Qwen/Qwen3-8B \
        --mode paged --mem-fraction-static 0.85 \
        --page-size 32 --torch-compile

    # Plus extra-credit CUDA graphs
    python -m miniengine --model Qwen/Qwen3-8B \
        --mode paged --mem-fraction-static 0.85 \
        --page-size 32 --torch-compile \
        --cuda-graph --cuda-graph-batch-sizes 1,2,4,8,16,32
"""

from __future__ import annotations

import argparse
import logging

import torch
import uvicorn

from miniengine.engine import Engine, ATTENTION_BACKENDS
from miniengine.scheduler import Scheduler
from miniengine import server as srv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="miniengine",
        description="Minimal LLM serving engine",
    )
    p.add_argument(
        "--model", type=str, required=True, help="HuggingFace model id or local path"
    )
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

    # ── Milestone-2 paged-mode flags ───────────────────────────────────
    p.add_argument(
        "--page-size",
        type=int,
        default=256,
        help="paged: tokens per KV page.  flashinfer (default backend) "
        "works with any page size, including small ones (16, 32).  "
        "flash_attn 2.x typically requires page_size %% 256 == 0.",
    )
    p.add_argument(
        "--attention-backend",
        type=str,
        default="flashinfer",
        choices=list(ATTENTION_BACKENDS),
        help="paged: attention kernel backend.  flashinfer (default) "
        "supports any page size and has a tensor-core decode kernel; "
        "flash_attn varlen is battle-tested but requires "
        "page_size %% 256 == 0 in standard builds.",
    )
    p.add_argument(
        "--flashinfer-workspace-mb",
        type=int,
        default=128,
        help="paged: scratch buffer size for flashinfer wrappers (MB)",
    )
    p.add_argument(
        "--mem-fraction-static",
        type=float,
        default=None,
        help="paged: fraction of total GPU memory pre-allocated for static "
        "tensors (model weights + KV pool).  Pool capacity is derived from "
        "this; e.g. 0.85 leaves ~15%% for activations.",
    )
    p.add_argument(
        "--kv-pool-gb",
        type=float,
        default=None,
        help="paged: explicit KV-pool size in GB (overrides --mem-fraction-static)",
    )
    p.add_argument(
        "--activation-reserve-gb",
        type=float,
        default=4.0,
        help="paged: fallback VRAM held back from the pool for forward "
        "activations when neither --mem-fraction-static nor --kv-pool-gb "
        "is set",
    )
    p.add_argument(
        "--max-position",
        type=int,
        default=16384,
        help="paged: max RoPE position; cos/sin tables are sized at engine init",
    )

    # ── Milestone-2 accelerator flags (additive) ───────────────────────
    p.add_argument(
        "--torch-compile",
        action="store_true",
        help="Enable torch.compile on per-layer MLP and RMSNorm sub-modules",
    )
    p.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Capture decode CUDA graphs at fixed batch sizes (requires --mode paged)",
    )
    p.add_argument(
        "--cuda-graph-batch-sizes",
        default="1,2,4,8,16,32",
        help="paged: comma-separated bucket batch sizes to capture",
    )
    p.add_argument(
        "--cuda-graph-max-pages",
        type=int,
        default=32,
        help="paged: max KV pages per sequence the captured graph supports",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("miniengine")

    dtype = getattr(torch, args.dtype)
    logger.info(
        "Initializing engine  model=%s  dtype=%s  mode=%s",
        args.model,
        args.dtype,
        args.mode,
    )

    bs_list = (
        [int(x) for x in args.cuda_graph_batch_sizes.split(",") if x.strip()]
        if args.cuda_graph
        else None
    )

    engine = Engine(
        model_path=args.model,
        dtype=dtype,
        device=args.device,
        mode=args.mode,
        torch_compile=args.torch_compile,
        cuda_graph=args.cuda_graph,
        page_size=args.page_size,
        mem_fraction_static=args.mem_fraction_static,
        kv_pool_gb=args.kv_pool_gb,
        activation_reserve_gb=args.activation_reserve_gb,
        max_position=args.max_position,
        cuda_graph_batch_sizes=bs_list,
        cuda_graph_max_pages=args.cuda_graph_max_pages,
        attention_backend=args.attention_backend,
        flashinfer_workspace_mb=args.flashinfer_workspace_mb,
    )
    sched = Scheduler(engine=engine, max_running=args.max_running, mode=args.mode)

    # Wire up the server module globals
    srv.engine = engine
    srv.scheduler = sched
    srv.model_id = args.model

    # Start scheduler background thread
    sched.start()

    logger.info("Starting server on %s:%d", args.host, args.port)
    try:
        uvicorn.run(srv.app, host=args.host, port=args.port, log_level="info")
    finally:
        sched.stop()


if __name__ == "__main__":
    main()
```

### 4.2 核心数据结构（`miniengine/core.py`）

全系统数据流严格遵循：`Client request → Server → Scheduler → Engine → Scheduler → Server → Client response`。`core.py` 定义了跨层共享的不可变/可变状态模型，其设计刻意保持对底层 KV 存储模式（连续张量 vs. 分页表）无感知——在分页模式下，页表状态留在 `Engine._paged_state` 内部，确保 `Request` 接口跨里程碑稳定。

```python
"""
Core data structures for the serving engine.

These structures flow through the entire system:
  Client request → Server → Scheduler → Engine → Scheduler → Server → Client response

Key types:
  - SamplingParams: controls token generation (temperature, top_k, top_p, etc.)
  - Request: tracks the full lifecycle of a single generation request
  - TokenOutput: a single streamed token delivered to the client
"""

import queue
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any


class RequestStatus(Enum):
    """Lifecycle states for a generation request."""

    WAITING = auto()  # Queued, not yet scheduled
    RUNNING = auto()  # Actively being prefilled or decoded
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

    # ── Milestone 3 perf counters (set by scheduler; read by server) ───
    # Number of prompt tokens served from the radix prefix cache.  Stays
    # 0 when the cache is disabled or the lookup missed.  Surfaced in
    # the response's ``usage`` block so clients can record per-request
    # cache effectiveness.
    cache_hit_tokens: int = 0

    # ── Derived properties ─────────────────────────────────────────────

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

### 4.3 GPU 端 Token 采样器（`miniengine/sampler.py`）

`sampler.py` 接收形状为 `(1, vocab_size)` 的 GPU logits 张量，串联执行五道变换并返回单个 Python `int`：

1. **重复惩罚**（Repetition Penalty，当 `penalty != 1.0`）：对已在 `output_ids` 中出现过的 Token 得分 $s_v$ 执行分段压缩——正得分除以 $p$，负得分乘以 $p$（$s'_v = s_v / p$ 若 $s_v > 0$，否则 $s'_v = s_v \cdot p$），保证正负值均向概率下降方向移动；
2. **贪婪解码**（`temperature == 0`）：直接 `argmax` 返回确定性最高分 Token（基准测试 `bench_serving.py` 与 `bench_accuracy.py` 均使用 `temperature=0`）；
3. **温度缩放**：$z_v \leftarrow z_v / T$；
4. **Top-$k$ 过滤**：保留前 $k$ 大 logit，其余置 $-\infty$；
5. **Top-$p$（Nucleus）核过滤**：降序排序后，使用「扣除当前项的累计概率」`cumulative_probs - probs >= top_p` 构造掩码，确保即便排名第一的 Token 概率本身已超过 `top_p`，也至少保留 1 个有效候选，杜绝全 $-\infty$ 引发的 `NaN`。

```python
"""
Token sampling utilities.

Supports greedy, temperature scaling, top-k, top-p (nucleus), and
repetition penalty.  All functions operate on a (batch=1, vocab) logits
tensor on GPU and return a single Python int token id.
"""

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
    """
    Sample one token from logits using the given SamplingParams.

    Args:
        logits: shape (1, vocab_size), raw model output on the last position
        params: sampling configuration
        output_ids: previously generated tokens (for repetition penalty)

    Returns:
        A single token id (int).
    """
    logits = logits.clone()

    # Repetition penalty
    if output_ids:
        logits = apply_repetition_penalty(logits, output_ids, params.repetition_penalty)

    # Greedy
    if params.temperature == 0:
        return logits.argmax(dim=-1).item()

    # Temperature scaling
    logits = logits / params.temperature

    # Top-k filtering
    if params.top_k > 0:
        k = min(params.top_k, logits.size(-1))
        threshold = torch.topk(logits, k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    # Top-p (nucleus) filtering
    if 0 < params.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        # Mask tokens with cumulative prob above top_p (keep at least one)
        mask = cumulative_probs - torch.softmax(sorted_logits, dim=-1) >= params.top_p
        sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
        logits = sorted_logits.scatter(-1, sorted_indices, sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).item()
```

> **同步开销观察**：`sample_token` 末尾的 `.item()` 会触发一次 GPU→CPU 隐式设备同步。在 Milestone 1 中，`batched_decode` 在 Python `for` 循环中逐条请求调用 `sample_token`，每步产生 $B$ 次小规模核函数与同步点。在 `conc=16` 下相对 36 层大权重读取耗时仍属次要，但这也是生产级引擎（如 vLLM、SGLang）引入批量向量化采样与异步 Overlap 调度的直接动因。

### 4.4 请求调度器与两阶段连续批处理（`miniengine/scheduler.py`）

`Scheduler` 运行在独立的后台守护线程（`daemon=True`）中，通过 `threading.Lock` 与 FastAPI 协程线程安全共享 `self.waiting` 双端队列。关键并发设计在于**细粒度加锁**：`self._lock` 只保护 `waiting` 的 `append` / `popleft` 微秒级临界区，绝不包裹耗时的 `prefill()` 与 `batched_decode()`，从而保证 HTTP 接收请求与 SSE 推送完全不被 GPU 前向阻塞。空闲时以 `5 ms`（`time.sleep(0.005)`）休眠避免 CPU 忙等。

```python
"""
Request scheduler — the core orchestrator of the serving engine.

The scheduler sits between the HTTP server and the model engine:

    Server  ──add_request()──▶  Scheduler  ──prefill/decode──▶  Engine
      ▲                            │
      └─── token_queue (stream) ◄──┘

It runs in a background thread, repeatedly calling step() which:
  1. Admits waiting requests and prefills them  (WAITING → RUNNING)
  2. Runs one decode step on every running request
  3. Retires finished requests                    (RUNNING → FINISHED)

"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque

from miniengine.core import Request, RequestStatus, TokenOutput
from miniengine.engine import Engine

logger = logging.getLogger(__name__)


class Scheduler:
    """
    FCFS scheduler with two modes:

      baseline : process one request to completion before the next.
      batched  : iteration-level batching — admit + prefill many requests,
                 then advance all running requests by one token in a
                 single batched forward pass.  New requests can join the
                 batch the same step they finish prefill.

    Public API (thread-safe):
        add_request(req)   — enqueue a new request
        start()            — launch the background scheduling loop
        stop()             — gracefully shut down
    """

    def __init__(self, engine: Engine, max_running: int = 16, mode: str = "paged"):
        self.engine = engine
        self.max_running = max_running
        self.mode = mode

        # Queues
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []

        # Thread control
        self._lock = threading.Lock()
        self._running_flag = False
        self._thread: threading.Thread | None = None

        # Stats
        self.total_finished: int = 0
        self.total_generated_tokens: int = 0

    # ── Public API (thread-safe) ────────────────────────────────────────

    def add_request(self, request: Request) -> None:
        """Enqueue a request for scheduling."""
        with self._lock:
            self.waiting.append(request)
            logger.info(
                "Enqueued request %s  (prompt_len=%d, waiting=%d)",
                request.request_id,
                request.num_input_tokens,
                len(self.waiting),
            )

    def start(self) -> None:
        """Start the scheduler loop in a background daemon thread."""
        self._running_flag = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info("Scheduler started")

    def stop(self) -> None:
        """Signal the scheduler to stop and wait for the thread to join."""
        self._running_flag = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        logger.info("Scheduler stopped")

    # ── Main loop ───────────────────────────────────────────────────────

    def _loop(self) -> None:
        while self._running_flag:
            has_work = bool(self.waiting) or bool(self.running)
            if not has_work:
                time.sleep(0.005)  # idle sleep to avoid busy-waiting
                continue
            try:
                self.step()
            except Exception:
                logger.exception("Scheduler step failed")

    # ── Scheduling step ─────────────────────────────────────────────────

    def step(self) -> list[Request]:
        """
        One scheduling iteration.  Behaviour depends on self.mode.

        Returns list of requests that finished in this step.
        """
        if self.mode == "baseline":
            return self._step_baseline()
        if self.mode == "paged":
            return self._step_paged()
        return self._step_batched()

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

        # ── Phase 1: admit + prefill ────────────────────────────────────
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

        # ── Phase 2: batched decode ─────────────────────────────────────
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

    def _step_paged(self) -> list[Request]:
        """
        Paged-mode step — same shape as ``_step_batched`` but:

          - admission is gated by KV-pool page availability,
          - prefill is varlen-batched (one packed forward for all admissions),
          - decode is paged + flash_attn (with optional CUDA graph),
          - finishing a request frees its KV pages via
            ``engine.free_paged_state``.
        """
        finished: list[Request] = []
        pool = self.engine.pool
        assert pool is not None, "scheduler in paged mode but engine has no KV pool"

        # ── Phase 1: admit + batched paged prefill ──────────────────────
        with self._lock:
            to_prefill: list[Request] = []
            while (
                self.waiting
                and len(self.running) + len(to_prefill) < self.max_running
            ):
                req = self.waiting[0]
                if pool.num_free < pool.pages_needed(len(req.input_ids)):
                    break  # can't fit; wait for pages to free
                to_prefill.append(self.waiting.popleft())

        if to_prefill:
            for req in to_prefill:
                req.status = RequestStatus.RUNNING
            for req, token_id in zip(
                to_prefill, self.engine.paged_batched_prefill(to_prefill)
            ):
                req.output_ids.append(token_id)
                self._stream_token(req, token_id)
                if self._check_finished(req, token_id):
                    self._finish_request(req, finished)
                else:
                    self.running.append(req)

        # ── Phase 2: paged batched decode ───────────────────────────────
        if self.running:
            token_ids = self.engine.paged_batched_decode(self.running)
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

    # ── Helpers ─────────────────────────────────────────────────────────

    def _check_finished(self, req: Request, token_id: int) -> bool:
        """Decide whether a request should stop generating."""
        if req.is_finished:
            return True
        if self.engine.is_stop_token(token_id):
            return True
        return False

    def _stream_token(self, req: Request, token_id: int) -> None:
        """Push a generated token into the request's streaming queue."""
        text = self.engine.decode_token(token_id)
        req.token_queue.put(
            TokenOutput(token_id=token_id, token_text=text, finished=False)
        )

    def _finish_request(self, req: Request, finished_list: list[Request]) -> None:
        """Mark a request as finished and free its resources."""
        req.status = RequestStatus.FINISHED
        req.kv_cache = None  # release GPU memory (baseline / batched modes)
        if self.mode == "paged":
            self.engine.free_paged_state(req)
        req.token_queue.put(TokenOutput(token_id=-1, token_text="", finished=True))
        finished_list.append(req)

        self.total_finished += 1
        self.total_generated_tokens += req.num_output_tokens
        logger.info(
            "Finished request %s  (output_len=%d, running=%d, waiting=%d)",
            req.request_id,
            req.num_output_tokens,
            len(self.running),
            len(self.waiting),
        )
```

### 4.5 OpenAI 兼容 HTTP 服务层（`miniengine/server.py`）

`server.py` 刻意保持极薄，仅完成 HTTP JSON/SSE 协议与内部 `Request` 对象的双向转换，暴露四个端点：

| HTTP 端点 | 作用 |
| :--- | :--- |
| `GET /health` | 存活性探针，返回 `{"status": "ok"}` |
| `GET /v1/models` | 返回当前加载的 `model_id`（`bench_serving.py` 启动时自动探测此接口） |
| `GET /cache_stats` | 返回 Milestone 3 Radix 前缀缓存实时命中与淘汰指标；未启用时返回 `{"enabled": False}` |
| `POST /v1/chat/completions` | 套用 Chat Template 分词、封装 `Request` 入队，并按 `stream` 标志返回 SSE 流或完整 JSON |

由于 `Request.token_queue` 是标准库阻塞队列 `queue.Queue`（由同步后台线程写入），而 FastAPI 运行在单线程 `asyncio` 事件循环中，`_stream_response` 与 `_collect_full_response` 必须通过 `await loop.run_in_executor(None, req.token_queue.get)` 将阻塞读取卸载到默认线程池，防止卡死整个异步服务器：

```python
async def _stream_response(req: Request, model: str) -> AsyncGenerator[str, None]:
    """Yield SSE chunks as tokens arrive from the scheduler.

    The final chunk includes ``usage`` with prefix-cache hit information
    so clients can record cache effectiveness per request.
    """
    loop = asyncio.get_event_loop()
    while True:
        output: TokenOutput = await loop.run_in_executor(None, req.token_queue.get)
        if output.finished:
            chunk = _make_stream_chunk(
                req.request_id,
                model,
                content="",
                finish_reason="stop",
                usage=_usage_from_request(req),
            )
            yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"
            return
        chunk = _make_stream_chunk(req.request_id, model, content=output.token_text)
        yield f"data: {json.dumps(chunk)}\n\n"


async def _collect_full_response(req: Request) -> tuple[str, dict]:
    """Block until the request finishes; return (text, usage dict)."""
    loop = asyncio.get_event_loop()
    parts: list[str] = []
    while True:
        output: TokenOutput = await loop.run_in_executor(None, req.token_queue.get)
        if output.finished:
            return "".join(parts), _usage_from_request(req)
        parts.append(output.token_text)


def _usage_from_request(req: Request) -> dict:
    """Build the OpenAI-style ``usage`` block straight off the request.

    ``cache_hit_tokens`` is our extension — number of prompt tokens
    served from the radix prefix cache (page-aligned).
    """
    p = req.num_input_tokens
    c = req.num_output_tokens
    return {
        "prompt_tokens": p,
        "completion_tokens": c,
        "total_tokens": p + c,
        "cache_hit_tokens": req.cache_hit_tokens,
    }
```

---

## 5. 全模块源码精解（二）：纯 PyTorch Qwen3 模型（`miniengine/model.py`）

`miniengine/model.py` 完全不依赖 HuggingFace `transformers` 的任何模型前向代码，仅用 `nn.Module` 与 `nn.Linear` 裸写 Qwen3 架构（权重层级命名与 HuggingFace Checkpoint 严格对齐，以便直接 `load_state_dict` 加载 safetensors）。以 **Qwen3-4B** 为参考，整体网络拓扑如下：

```text
Embedding(151936, 2560)
36 × TransformerBlock:
    RMSNorm → Attention(GQA 32:8 + QK-Norm + RoPE) → Residual
    → RMSNorm → SwiGLU MLP(2560 → 9728 → 2560) → Residual
RMSNorm
LM Head (tied with Embedding)
```

### 5.1 模型配置与分页上下文数据类

需要特别注意 Qwen3-4B 的两个架构细节：一是 `head_dim = 128` 显式配置，**不等于** `hidden_size // num_attention_heads`（$2560 / 32 = 80$），因此 `q_proj` 输出维度为 $32 \times 128 = 4096$、`o_proj` 输入维度亦为 $4096$；二是 `rope_theta = 5_000_000.0` 支持最高 256K 上下文窗口。

```python
@dataclass
class FlashInferContext:
    """Per-forward bundle threaded through the model for the flashinfer
    paged backend.  Shared across all transformer layers in a forward —
    metadata is identical for each layer, only the K/V tensors differ.

    The wrapper itself (``BatchPrefillWithPagedKVCacheWrapper`` or
    ``BatchDecodeWithPagedKVCacheWrapper``) has already had ``plan()``
    called by the engine; layers just call ``run()`` with their layer's
    K/V pool tensors.
    """

    wrapper: Any  # flashinfer Batch{Prefill,Decode}WithPagedKVCacheWrapper
    # append_paged_kv_cache args — same for every layer in this forward
    batch_indices: torch.Tensor   # (T,) int32  — request idx per token
    positions: torch.Tensor       # (T,) int32  — slot offset within request
    kv_indptr: torch.Tensor       # (B+1,) int32 — page-table prefix sums
    kv_indices: torch.Tensor      # (total_pages,) int32 — flat page list
    kv_last_page_len: torch.Tensor  # (B,) int32 — fill of last page


@dataclass
class ModelConfig:
    """Model architecture config, loaded from HuggingFace config.json."""

    vocab_size: int = 151936
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128  # explicit, NOT hidden_size // num_heads
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5_000_000.0
    max_position_embeddings: int = 262144
    tie_word_embeddings: bool = True

    @classmethod
    def from_pretrained(cls, model_path: str) -> ModelConfig:
        from transformers import AutoConfig

        hf = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        return cls(
            vocab_size=hf.vocab_size,
            hidden_size=hf.hidden_size,
            intermediate_size=hf.intermediate_size,
            num_hidden_layers=hf.num_hidden_layers,
            num_attention_heads=hf.num_attention_heads,
            num_key_value_heads=hf.num_key_value_heads,
            head_dim=getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads),
            rms_norm_eps=hf.rms_norm_eps,
            rope_theta=getattr(hf, "rope_theta", 10000.0),
            max_position_embeddings=getattr(hf, "max_position_embeddings", 4096),
            tie_word_embeddings=getattr(hf, "tie_word_embeddings", False),
        )
```

### 5.2 `RMSNorm` 与 `RotaryEmbedding`（RoPE）

`RMSNorm` 强制在 FP32 下计算均方根方差再转回输入精度，避免 BF16 仅有 7 位尾数导致的平方累加精度坍塌：

$$\text{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon}} \odot \mathbf{w}$$

`RotaryEmbedding` 同时提供两套前向接口：
- **懒加载动态扩容 `forward()`**（Milestone 1 `baseline` / `batched` 使用）：先调用 `position_ids.max().item()` 检查最大位置，按需倍增缓存 `cos`/`sin` 表，避免初始化时为 256K 长度预先浪费显存；
- **零分配纯 GPU 索引 `preallocate()` + `forward_indexed()`**（Milestone 2 `paged` 使用）：彻底消除 `.item()` 同步，满足 `torch.compile` 与 CUDA Graph 捕获对无主机同步的硬约束。

此外，`apply_rotary_emb` 显式执行 `.to(x.dtype)`，防止 FP32 的 `cos`/`sin` 表把 BF16 的 `q`/`k` 隐式类型提升为 FP32。

```python
class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Variance in fp32 — bf16 mean-of-squares loses too much precision.
        input_dtype = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(input_dtype)


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE).

    Precomputes and caches cos/sin tables, indexed by position_ids at
    forward time.  The cache grows on-demand so we never allocate for the
    full 256K context upfront.
    """

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None
        self._cached_len: int = 0

    @torch.no_grad()
    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            position_ids: (batch, seq_len) integer positions.

        Returns:
            cos, sin each of shape (batch, 1, seq_len, head_dim) —
            broadcastable over the head dimension.
        """
        max_pos = int(position_ids.max().item()) + 1

        if self._cos is None or max_pos > self._cached_len:
            length = max(max_pos, self._cached_len * 2, 256)
            t = torch.arange(
                length, device=self.inv_freq.device, dtype=self.inv_freq.dtype
            )
            freqs = torch.outer(t, self.inv_freq)  # (length, head_dim/2)
            emb = torch.cat([freqs, freqs], dim=-1)  # (length, head_dim)
            self._cos = emb.cos()
            self._sin = emb.sin()
            self._cached_len = length

        # Index into cache: (batch, seq_len, head_dim) → add head dim
        cos = self._cos[position_ids].unsqueeze(2)  # (batch, seq_len, 1, head_dim)
        sin = self._sin[position_ids].unsqueeze(2)
        return cos, sin

    @torch.no_grad()
    def preallocate(self, max_pos: int, device, dtype) -> None:
        """Pre-grow cos/sin tables to cover positions up to ``max_pos``.

        Called once by paged mode at engine init so the steady-state
        forward path stays allocation-free and synchronisation-free
        (no ``.item()`` on `position_ids`).  That makes the path safe
        for ``torch.compile`` and CUDA-graph capture.
        """
        if (
            self._cos is not None
            and self._cached_len >= max_pos
            and self._cos.device == torch.device(device)
        ):
            return
        length = max(max_pos, self._cached_len * 2, 256)
        t = torch.arange(length, device=device, dtype=dtype)
        freqs = torch.outer(t, self.inv_freq.to(device=device, dtype=dtype))
        emb = torch.cat([freqs, freqs], dim=-1)
        self._cos = emb.cos()
        self._sin = emb.sin()
        self._cached_len = length

    @torch.no_grad()
    def forward_indexed(
        self, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-GPU gather variant of forward(); requires ``preallocate``.

        Shape returned matches the lazy ``forward`` path *minus* the
        head-broadcast dim — the paged attention call inserts that
        explicitly so the trace stays graph-capture friendly.
        """
        return self._cos[position_ids], self._sin[position_ids]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the second half of the last dimension."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """
    Apply RoPE to x.

    x:   (batch, num_heads, seq_len, head_dim)
    cos: (batch, seq_len, 1, head_dim)  — broadcast over heads
    sin: same shape as cos
    """
    # Cast cos/sin to x.dtype — fp32 cos/sin would silently promote q/k.
    cos = cos.transpose(1, 2).to(x.dtype)
    sin = sin.transpose(1, 2).to(x.dtype)
    return x * cos + _rotate_half(x) * sin
```

### 5.3 `Attention` 模块：QK-Norm、GQA 与 Milestone 1 的 `attention_mask` 改造

`Attention.forward` 是 Milestone 1 在模型层面的核心改动位置：

- **Qwen3 逐头 QK-Norm**：投影并转置为 `(batch, heads, seq_len, head_dim)` 后，先分别对 `q` 与 `k` 施加 `self.q_norm`、`self.k_norm`，再施加 RoPE；
- **非分页路径（Milestone 1）**：当传入 `kv_cache` 时，沿序列维 `dim=2` 追加当前步的新 `k`、`v` 并记为 `new_kv`（注意此时仍是未展开 GQA 的 `num_kv_heads` 形状，不额外占显存）；随后通过 `expand` + `reshape` 将 KV 头展开至 `num_heads`；最后判断 `if attention_mask is not None:`——在批处理 Decode 时使用显式浮点掩码 `attn_mask=attention_mask`，在单请求 Prefill 或无掩码单请求 Decode 时回退至 `is_causal = kv_cache is None and seq_len > 1`；
- **分页路径（Milestone 2 前瞻挂钩）**：当传入 `kv_pool` 时，走 `flashinfer`（`append_paged_kv_cache` + `wrapper.run`）或 `flash_attn_varlen_func`（`index_copy_` + `block_table`），与 Milestone 1 的 `kv_cache` 路径完全正交。

```python
class Attention(nn.Module):
    """
    Multi-head attention with Grouped Query Attention (GQA), QK-Norm,
    and Rotary Position Embeddings.

    Q projects to  num_attention_heads  × head_dim
    K projects to  num_key_value_heads  × head_dim
    V projects to  num_key_value_heads  × head_dim
    O projects back to hidden_size
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=False
        )

        # Qwen3: RMSNorm on Q and K after projection (per-head)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        # ── paged-mode kwargs (all optional, additive) ─────────────────
        kv_pool: tuple[torch.Tensor, torch.Tensor] | None = None,
        # flash_attn paged-varlen path
        slot_mapping: torch.Tensor | None = None,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        max_seqlen_q: int | None = None,
        max_seqlen_k: int | None = None,
        block_table: torch.Tensor | None = None,
        # flashinfer paged path (single bundled context, see engine.py)
        fi_ctx: "FlashInferContext | None" = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, _ = hidden.shape

        # Project Q, K, V and reshape to (batch, heads, seq_len, head_dim)
        q = (
            self.q_proj(hidden)
            .view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(hidden)
            .view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(hidden)
            .view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        # QK-Norm
        q = self.q_norm(q)
        k = self.k_norm(k)

        # RoPE
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        # ── Paged paths (flash_attn or flashinfer) ─────────────────────
        if kv_pool is not None:
            # q/k/v are (1, num_heads, T, head_dim) with bsz == 1; both
            # backends want (T, num_heads, head_dim).
            T = seq_len
            q_v = q[0].transpose(0, 1).contiguous()
            k_v = k[0].transpose(0, 1).contiguous()
            v_v = v[0].transpose(0, 1).contiguous()
            k_pool, v_pool = kv_pool

            if fi_ctx is not None:
                # flashinfer path: append_paged_kv_cache scatters K/V into
                # the pool by (batch_indices, positions); the wrapper's
                # ``run`` then reads back via the planned page table.
                from flashinfer import append_paged_kv_cache

                append_paged_kv_cache(
                    k_v,
                    v_v,
                    batch_indices=fi_ctx.batch_indices,
                    positions=fi_ctx.positions,
                    paged_kv_cache=(k_pool, v_pool),
                    kv_indices=fi_ctx.kv_indices,
                    kv_indptr=fi_ctx.kv_indptr,
                    kv_last_page_len=fi_ctx.kv_last_page_len,
                    kv_layout="NHD",
                )
                out = fi_ctx.wrapper.run(q_v, (k_pool, v_pool))
            else:
                # flash_attn varlen path
                from flash_attn import flash_attn_varlen_func

                # Scatter freshly computed K/V into pool slots; the kernel
                # reads them back via block_table.
                k_pool.view(-1, self.num_kv_heads, self.head_dim).index_copy_(
                    0, slot_mapping, k_v
                )
                v_pool.view(-1, self.num_kv_heads, self.head_dim).index_copy_(
                    0, slot_mapping, v_v
                )

                out = flash_attn_varlen_func(
                    q_v,
                    k_pool,
                    v_pool,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k=cu_seqlens_k,
                    max_seqlen_q=max_seqlen_q,
                    max_seqlen_k=max_seqlen_k,
                    causal=True,
                    block_table=block_table,
                )  # (T, num_heads, head_dim)
            return self.o_proj(out.reshape(1, T, -1)), None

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

### 5.4 `MLP`、`TransformerBlock`、`TransformerModel` 与 `CausalLM`

`attention_mask` 自顶向下穿过 `CausalLM → TransformerModel → TransformerBlock → Attention`。在 `CausalLM` 中，若 `tie_word_embeddings=True`（如 Qwen3-4B），直接复用 `embed_tokens.weight` 计算 `F.linear(hidden, weight)` 节省约 $151{,}936 \times 2560 \times 2\text{ B} \approx 778\text{ MB}$ 显存；可选的 `logits_indices` 供分页批处理 Prefill 在进 LM Head 前先按各序列末位置 gather 隐状态，避免物化 `(1, total_tokens, 151936)` 巨型临时张量。

```python
class MLP(nn.Module):
    """SwiGLU feed-forward: down(silu(gate(x)) * up(x))."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Pre-norm transformer layer: LN → Attn → residual → LN → MLP → residual."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        **paged_kwargs,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        residual = hidden
        hidden = self.input_layernorm(hidden)
        hidden, new_kv = self.self_attn(
            hidden, cos, sin, kv_cache, attention_mask, **paged_kwargs
        )
        hidden = residual + hidden

        residual = hidden
        hidden = self.post_attention_layernorm(hidden)
        hidden = self.mlp(hidden)
        hidden = residual + hidden

        return hidden, new_kv


class TransformerModel(nn.Module):
    """The core transformer: embedding → N layers → final norm."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config.head_dim, theta=config.rope_theta)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        attention_mask: torch.Tensor | None = None,
        # ── paged-mode kwargs (all optional, additive) ─────────────────
        kv_pool_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        # flash_attn paged-varlen metadata
        slot_mapping: torch.Tensor | None = None,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        max_seqlen_q: int | None = None,
        max_seqlen_k: int | None = None,
        block_table: torch.Tensor | None = None,
        # flashinfer paged metadata (single bundled context)
        fi_ctx: FlashInferContext | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor] | None]]:
        hidden = self.embed_tokens(input_ids)
        # Paged mode uses ``forward_indexed`` (no ``.item()`` sync); the
        # other modes use the lazy-grow ``forward``.  ``preallocate``
        # must already have been called by the engine for paged mode.
        if kv_pool_caches is not None:
            cos, sin = self.rotary_emb.forward_indexed(position_ids)
            cos = cos.unsqueeze(2)  # add the head broadcast dim
            sin = sin.unsqueeze(2)
        else:
            cos, sin = self.rotary_emb(position_ids)

        new_kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        for i, layer in enumerate(self.layers):
            kv = kv_caches[i] if kv_caches is not None else None
            pool = kv_pool_caches[i] if kv_pool_caches is not None else None
            hidden, new_kv = layer(
                hidden,
                cos,
                sin,
                kv,
                attention_mask,
                kv_pool=pool,
                slot_mapping=slot_mapping,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                block_table=block_table,
                fi_ctx=fi_ctx,
            )
            new_kv_caches.append(new_kv)

        hidden = self.norm(hidden)
        return hidden, new_kv_caches


class CausalLM(nn.Module):
    """
    Complete causal language model: transformer + LM head.

    The LM head may be tied with the embedding (Qwen3-4B) or separate.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model = TransformerModel(config)
        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        attention_mask: torch.Tensor | None = None,
        logits_indices: torch.Tensor | None = None,
        **paged_kwargs,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor] | None]]:
        hidden, new_kv_caches = self.model(
            input_ids, position_ids, kv_caches, attention_mask, **paged_kwargs
        )
        if logits_indices is not None:
            # hidden: (1, T, hidden) — gather along the seq dim before lm_head.
            hidden = hidden[0].index_select(0, logits_indices).unsqueeze(0)
        if self.config.tie_word_embeddings:
            logits = F.linear(hidden, self.model.embed_tokens.weight)
        else:
            logits = self.lm_head(hidden)
        return logits, new_kv_caches
```

### 5.5 零 CPU 拷贝权重加载（`load_weights`）

为适配 GCP 虚拟机有限的主机内存，`Engine.__init__` 先在 `with torch.device("meta"):` 下创建仅占元数据的空骨架，随后由 `load_weights()` 把 safetensors 分片直接载入 GPU 显存并以 `assign=True` 原地替换元张量，完全跳过 FP32 CPU 副本。最后必须显式重建非持久化 buffer `RotaryEmbedding.inv_freq`（因为 Checkpoint 不包含该键，替换后它仍留在 `meta` 设备上）。

```python
def load_weights(
    model: CausalLM,
    model_path: str,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> None:
    """
    Load weights from HuggingFace safetensors into the model.

    Handles both single-file and sharded checkpoints.  Weight names in the
    checkpoint match our module hierarchy exactly (by design), so we can
    use load_state_dict() directly.
    """
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    logger.info("Downloading / locating model files for %s …", model_path)
    local_path = Path(
        snapshot_download(
            model_path,
            allow_patterns=["*.safetensors", "*.json"],
        )
    )

    # Gather all safetensor shard files
    st_files = sorted(local_path.glob("model*.safetensors"))
    if not st_files:
        # Fallback: some repos use a single "model.safetensors"
        st_files = sorted(local_path.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No safetensors files in {local_path}")

    logger.info("Loading %d safetensors shard(s) …", len(st_files))

    # Load shards straight to the target device — avoids a full CPU copy.
    state_dict: dict[str, torch.Tensor] = {}
    for f in st_files:
        for key, tensor in load_file(str(f), device=device).items():
            state_dict[key] = tensor.to(dtype=dtype)

    # Drop checkpoint keys the model doesn't expect.
    model_keys = set(model.state_dict().keys())
    extra = set(state_dict.keys()) - model_keys
    for key in extra:
        del state_dict[key]
    if extra:
        logger.info("Skipped %d unexpected checkpoint keys", len(extra))

    if "lm_head.weight" in model_keys and "lm_head.weight" not in state_dict:
        logger.info("Tying lm_head.weight to embed_tokens.weight")
        state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]

    # assign=True: replace meta tensors in-place rather than copy_ into them.
    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    del state_dict
    if missing:
        logger.warning("Missing keys after load: %s", missing)
    if unexpected:
        logger.warning("Unexpected keys after load: %s", unexpected)

    # RoPE inv_freq is a non-persistent buffer (not in checkpoint), so it's
    # still on the meta device after assign=True — materialize it now.
    for module in model.modules():
        if isinstance(module, RotaryEmbedding):
            module.inv_freq = 1.0 / (
                module.theta
                ** (
                    torch.arange(
                        0, module.head_dim, 2, device=device, dtype=torch.float32
                    )
                    / module.head_dim
                )
            )
    logger.info(
        "Weights loaded — %d parameters on %s (%s)",
        sum(p.numel() for p in model.parameters()),
        device,
        dtype,
    )
```

---

## 6. 全模块源码精解（三）：执行引擎与显存管理演进（`engine.py` & `kv_memory_pool.py`）

### 6.1 `Engine` 初始化、停止符构建与分词接口

`Engine` 充当调度器下层的黑盒执行引擎，统一封装了模型加载、分词（针对 Qwen3 自动尝试传入 `enable_thinking=False` 关闭默认长思维链输出）、多源停止符集合构建（`eos_token_id`、`pad_token_id`、`<|im_end|>`、`<|endoftext|>`、`<|end|>`）、单请求 `prefill()` / `decode_step()`、Milestone 1 核心 `batched_decode()`，以及 Milestone 2 分页路径的 `KVMemoryPool` 初始化、`torch.compile` 逐层编译与 `CudaGraphRunner` 捕获。

```python
    def tokenize_messages(self, messages: list[dict[str, str]]) -> list[int]:
        """Apply the model's chat template and tokenize into ids."""
        kwargs: dict[str, Any] = dict(
            tokenize=False,
            add_generation_prompt=True,
        )
        # Qwen3 models support enable_thinking; silently ignore if unsupported
        try:
            text = self.tokenizer.apply_chat_template(
                messages, enable_thinking=False, **kwargs
            )
        except TypeError:
            text = self.tokenizer.apply_chat_template(messages, **kwargs)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode_token(self, token_id: int) -> str:
        """Decode a single token id back to a string."""
        return self.tokenizer.decode([token_id], skip_special_tokens=True)

    def is_stop_token(self, token_id: int) -> bool:
        return token_id in self.stop_token_ids
```

### 6.2 `prefill`、`decode_step` 与 Milestone 1 核心 `batched_decode`

以下为 `miniengine/engine.py` 中基线路径与 Milestone 1 批处理解码路径的完整源码：

```python
    @torch.inference_mode()
    def prefill(self, request: Request) -> int:
        """
        Run the prefill phase for one request.

        Processes the full prompt in a single forward pass, stores the
        resulting KV cache on the request, and samples the first output
        token.

        Returns:
            The first generated token id.
        """
        input_ids = torch.tensor(
            [request.input_ids], dtype=torch.long, device=self.device
        )
        seq_len = input_ids.shape[1]
        position_ids = torch.arange(seq_len, device=self.device).unsqueeze(0)

        logits, kv_caches = self.model(input_ids, position_ids, kv_caches=None)
        request.kv_cache = kv_caches

        # Sample from the last position
        return sample_token(
            logits[:, -1, :], request.sampling_params, request.output_ids
        )

    @torch.inference_mode()
    def decode_step(self, request: Request) -> int:
        """
        Run one decode step for a request that has already been prefilled.

        Feeds the last generated token through the model together with the
        cached KV values, updates the cache, and samples the next token.

        Returns:
            The next generated token id.
        """
        input_ids = torch.tensor(
            [[request.output_ids[-1]]], dtype=torch.long, device=self.device
        )
        # Position = current KV cache length (= num tokens already processed)
        cache_len = request.kv_cache[0][0].shape[2]  # layer 0, key tensor, seq dim
        position_ids = torch.tensor([[cache_len]], device=self.device)

        logits, kv_caches = self.model(
            input_ids, position_ids, kv_caches=request.kv_cache
        )
        request.kv_cache = kv_caches

        return sample_token(
            logits[:, -1, :], request.sampling_params, request.output_ids
        )

    # ── Batched decode ──────────────────────────────────────────────────

    @torch.inference_mode()
    def batched_decode(self, requests: list[Request]) -> list[int]:
        """
        Decode one token for each request in a single forward pass.

        Pads per-request KV caches to the longest in the batch, builds a
        float attention mask that ignores padding, runs the model once,
        then extracts each request's actual KV (real prefix + new token)
        and samples its next token.
        """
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

下表追踪 `batched_decode` 每一步的精确张量形状与关键实现细节：

| 执行步骤 | 张量名称 | 张量形状 | 关键实现约束 |
| :--- | :--- | :--- | :--- |
| 1. 末 Token 堆叠 | `input_ids` | `(B, 1)` | 取每条请求 `req.output_ids[-1]`（Prefill 已写入第 1 个 Token） |
| 2. 位置编码索引 | `position_ids` | `(B, 1)` | 取各请求自身历史长度 `cl`（绝非 `max_cache_len`） |
| 3. 逐层右填充 | `padded_kv_caches[l]` | `(B, H_kv, L_max, d_h)` | `F.pad(k, (0, 0, 0, pad_len))` 按最后一维倒序两两成对：`head_dim` 补 `(0, 0)`，`seq_len` 补 `(0, pad_len)` |
| 4. 注意力掩码 | `attention_mask` | `(B, 1, 1, L_max + 1)` | dtype 须与模型 `self.dtype` 一致；仅区间 `[cl, L_max)` 置 `-inf`，末位 `L_max` 保持 `0` |
| 5. 模型前向输出 | `logits` / `new_kv_caches[l]` | `(B, 1, V)` / `(B, H_kv, L_max + 1, d_h)` | 内部拼接新 K/V 后长度为 `L_max + 1` |
| 6. 剥离空洞写回 | `req.kv_cache[l]` | `(1, H_kv, cl + 1, d_h)` | 拼接 `[:, :, :cl, :]` 与 `[:, :, -1:, :]`，禁止残留中间零填充 |

### 6.3 M1 动态显存局限与分页池预演（`miniengine/kv_memory_pool.py`）

尽管 Milestone 1 通过连续批处理将 `conc=16` 吞吐提升了 5–7×，但其基于按需分配与右填充的实现仍存在四重结构性瓶颈：

1. **三倍瞬时 KV 显存峰值与冗余搬运**：每步 Decode 都要经历「旧逐请求张量 → `F.pad` + `torch.cat` 堆叠批张量 → 模型内 `torch.cat` 追加新 Token → 切片 `torch.cat` 还原逐请求张量」三次全量拷贝，导致每步产生高达 $3\times$ 的瞬时 KV 显存占用与大量无谓 HBM 读写；
2. **CUDA Caching Allocator 外部碎片**：不同长度请求的变长张量每步都在重新申请与释放，高并发长序列下极易因显存碎片触发 OOM 或 allocator 垃圾回收停顿；
3. **显式掩码迫使 SDPA 降级且计算填充区**：传入自定义浮点 `attn_mask` 会阻止 PyTorch SDPA 走最快的 FlashAttention 路径，同时填充空洞的零值依然参与显存读取与点积计算；
4. **高层数双层 Python 循环发射开销**：$N_{\text{layers}} \times B$ 次独立的 `F.pad`/`torch.cat` 在 $N_{\text{layers}} = 36, B = 16$ 时每步产生上千次微小 CUDA Kernel 启动，拉高 CPU 调度占比。

为此，`miniengine/kv_memory_pool.py` 实现了预分配的分页 KV 显存池 `KVMemoryPool`，并在 `engine.py` 中配合 `_PagedState`、`paged_batched_prefill`、`paged_batched_decode` 与 `CudaGraphRunner` 构成完整的 Milestone 2 架构。其核心设计有三点：
- **页主序张量布局** `(num_pages, page_size, num_kv_heads, head_dim)`：直接匹配 `flash_attn_varlen_func` 与 `flashinfer`（`kv_layout="NHD"`）内核边界，无需任何转置；同时 `view(-1, num_kv_heads, head_dim)` 将前两维展平为全局槽位空间，可通过 `slot_mapping = page_idx * page_size + offset` 直接原地写入；
- **保留零号草稿页**（`SCRATCH_PAGE = 0`）：永不分配给真实请求，专门吸收 CUDA Graph 欠满批次填充槽位的丢弃 K/V 写入，避免写越界或覆盖有效请求的 KV；
- **预算推导容量**（`from_budget`）：根据 `--mem-fraction-static` 或 `--kv-pool-gb` 折算出的字节预算，按单页字节数 $2 \cdot N_{\text{layers}} \cdot H_{\text{kv}} \cdot \text{page\_size} \cdot d_h \cdot b_{\text{kv}}$ 整除得出池容量，且强制不低于 16 页。

`miniengine/kv_memory_pool.py` 完整源码如下（分页模式调度、FlashInfer/FlashAttention 双后端对接与 CUDA Graph 捕获详见 [Milestone 2：分页 KV Cache 与 CUDA Graph](../milestone2-paged-kv/)）：

```python
"""Pre-allocated paged KV cache memory pool — Milestone 2, Part A.

The pool owns a fixed amount of GPU memory, divided into equal-size
**pages**.  Each page holds the KV state for `page_size` tokens for one
layer.  Requests acquire pages as their KV grows and return them when
they finish; the cache itself never reallocates.

Storage layout
--------------
Per layer we keep two tensors

    K, V  :  (num_pages, page_size, num_kv_heads, head_dim)

i.e. page-major.  This shape was chosen because:

* `flash_attn_varlen_func` (and `flash_attn_with_kvcache`) accepts a
  *block table* whose entries are page indices into a tensor with this
  exact layout (`(num_pages, page_size, num_kv_heads, head_dim)`),
  so no reshape/transpose at the kernel boundary.
* `view(-1, num_kv_heads, head_dim)` flattens the first two dims into a
  global slot space, so a per-token `slot_mapping` (`page_idx * page_size
  + offset`) writes directly into the right cell with `index_copy_`.

Page 0 is reserved as a graph-padding scratch sink.  Under-full
CUDA-graph batches address this page at distinct offsets so their
throwaway K/V writes never clobber a real request's KV.
"""

from __future__ import annotations

import logging
import math

import torch

logger = logging.getLogger(__name__)


class KVMemoryPool:
    """Pre-allocated paged KV cache pool.

    Args:
        num_pages:    Total pages in the pool (capacity).  Page 0 is
                      reserved as a CUDA-graph scratch sink, so the
                      number of pages actually handed out is
                      ``num_pages - 1``.
        page_size:    Tokens per page.  Tunable knob — exposed as
                      ``--page-size`` on the CLI.
        num_layers:   Number of transformer layers.
        num_kv_heads: KV heads per layer (GQA).
        head_dim:     Per-head dimension.
        dtype:        KV dtype (typically bfloat16).
        device:       e.g. ``"cuda"``.
    """

    SCRATCH_PAGE = 0  # never handed out — graph padding writes here

    def __init__(
        self,
        num_pages: int,
        page_size: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: str,
    ) -> None:
        if num_pages < 2:
            raise ValueError(
                f"KV pool needs at least 2 pages (1 scratch + 1 usable), got {num_pages}"
            )

        self.num_pages = num_pages
        self.page_size = page_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device

        shape = (num_pages, page_size, num_kv_heads, head_dim)
        self.k_caches = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
        ]
        self.v_caches = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
        ]

        # Free list: every page except the reserved scratch page.
        self._free: list[int] = list(range(1, num_pages))

        elem = torch.tensor([], dtype=dtype).element_size()
        bytes_total = (
            2 * num_layers * num_pages * page_size * num_kv_heads * head_dim * elem
        )
        logger.info(
            "KVMemoryPool: %d pages × %d tokens (%.2f GB total, %d usable pages)",
            num_pages,
            page_size,
            bytes_total / 1e9,
            len(self._free),
        )

    # ── Allocation API ─────────────────────────────────────────────────

    def allocate(self, num_pages: int) -> list[int]:
        """Reserve ``num_pages`` pages and return their indices.

        Raises ``RuntimeError`` if the pool cannot satisfy the request.
        """
        if num_pages < 0:
            raise ValueError(f"num_pages must be non-negative, got {num_pages}")
        if num_pages == 0:
            return []
        if len(self._free) < num_pages:
            raise RuntimeError(
                f"KV pool exhausted: requested {num_pages}, "
                f"have {len(self._free)} free pages"
            )
        out = self._free[:num_pages]
        self._free = self._free[num_pages:]
        return out

    def free(self, page_indices: list[int]) -> None:
        """Return the listed pages to the free pool."""
        if not page_indices:
            return
        self._free.extend(page_indices)

    def pages_needed(self, seq_len: int) -> int:
        """How many pages are required to store ``seq_len`` tokens."""
        if seq_len <= 0:
            return 0
        return math.ceil(seq_len / self.page_size)

    # ── Introspection ──────────────────────────────────────────────────

    @property
    def num_free(self) -> int:
        """Pages currently available for allocation (excludes scratch)."""
        return len(self._free)

    @property
    def kv_caches(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Per-layer ``(K, V)`` cache tensors.

        The attention path holds references to these and indexes into
        them via per-request page tables.  The shape is stable for the
        whole lifetime of the pool: no reallocation, no resizing, no
        swapping the tensors out after construction.
        """
        return list(zip(self.k_caches, self.v_caches))

    # ── Construction helpers ───────────────────────────────────────────

    @classmethod
    def from_budget(
        cls,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        bytes_budget: int,
    ) -> "KVMemoryPool":
        """Convenience: derive ``num_pages`` from a memory budget.

        Picks the largest ``num_pages`` whose total K+V allocation fits
        in ``bytes_budget``.  A floor of 16 pages is enforced so the
        pool is always usable; if the budget is below that the caller
        should bump it (or surface an OOM later).
        """
        elem = torch.tensor([], dtype=dtype).element_size()
        bytes_per_page = (
            2 * num_layers * num_kv_heads * page_size * head_dim * elem
        )
        num_pages = max(16, bytes_budget // bytes_per_page)
        return cls(
            num_pages=int(num_pages),
            page_size=page_size,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
        )
```

---

## 7. 基准评测套件与工程排错清单（`benchmark/`）

仓库配套提供两套异步 HTTP 基准测试脚本，均面向**已经启动运行的 MiniEngine 服务**发压：一套用于量化服务吞吐与延迟（`bench_serving.py`），一套用于精度零退化回归（`bench_accuracy.py`）。

### 7.1 服务吞吐与延迟基准（`benchmark/bench_serving.py`）

`bench_serving.py` 从 [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) 流式数据集中抽取真实用户 Prompt（过滤掉字符数不在 $(20, 50000)$ 之间的样本），经分词后按目标长度截断或重复追加 `" The quick brown fox jumps over the lazy dog."` 填充对齐，并以 `stream: true`、`temperature: 0` 发送请求。脚本支持两种发压模型：

- **闭环并发扫描**（Closed-Loop，默认 `--concurrencies`）：固定大小异步 worker 池消费请求队列，适合测绘系统饱和吞吐随并发度的扩展曲线；
- **开环泊松到达**（Open-Loop，`--request-rate` / `--request-rates`）：相邻请求间隔服从指数分布 $\Delta t \sim \text{Exp}(1 / r)$（平均到达率 $r\text{ req/s}$），在途并发不受客户端封顶，真实暴露排队延迟与系统过载拐点。

```bash
# Default: 1024 in / 512 out, randomness 0.5, sweep concurrency 1→32
python -m benchmark.bench_serving

# Custom lengths and randomness
python -m benchmark.bench_serving --input-len 512 --output-len 256 --randomness 0.5

# Specific concurrency levels
python -m benchmark.bench_serving --concurrencies 1,4,16 --num-requests 50

# Open-loop: 8 req/s Poisson arrivals, single rate or sweep
python -m benchmark.bench_serving --request-rate 8 --num-requests 200
python -m benchmark.bench_serving --request-rates 1,2,4,8 --num-requests 200
```

**关键参数说明**：

| 参数（Flag） | 默认值（Default） | 说明（Description） |
| :--- | :--- | :--- |
| `--base-url` | `http://localhost:8000` | 目标 MiniEngine 服务地址 |
| `--model` | 自动调用 `/v1/models` 探测 | 用于加载对应分词器构造精确 Token 长度 |
| `--input-len` | `1024` | 目标输入长度（tokens） |
| `--output-len` | `512` | 目标输出长度（tokens） |
| `--randomness` | `0.5` | 长度随机度：`1.0` = 全部使用精确目标长度；`0.0` = 在 `[1, target]` 均匀采样；`0.5` = 在 `[target/2, target]` 均匀采样 |
| `--concurrencies` | `1,2,4,8,16,32` | 闭环并发扫描档位（指定 `--request-rate(s)` 时忽略） |
| `--num-requests` | 闭环默认 `max(conc*2, 8)`；开环默认 `200` | 每档发送的总请求数 |
| `--request-rate` / `--request-rates` | `None` | 开环泊松到达速率（req/s），二者互斥 |
| `--seed` | `42` | 随机数种子（固定 Prompt 与长度采样序列便于横向对比） |

**核心汇总指标定义**：

$$\text{TTFT}_i = t_{\text{first}, i} - t_{\text{start}, i}, \qquad \text{Completion}_i = t_{\text{end}, i} - t_{\text{start}, i}$$

$$\text{TPOT}_i = \frac{t_{\text{end}, i} - t_{\text{first}, i}}{N_{\text{out}, i} - 1} \quad (N_{\text{out}, i} > 1), \qquad \text{GenTok/s} = \frac{\sum_{i} N_{\text{out}, i}}{\max_i t_{\text{end}, i} - \min_i t_{\text{start}, i}}$$

脚本按每档输出 `TTFT_p50` / `TTFT_p99`（ms）、`Compl_p50` / `Compl_p99`（ms）、`TPOT_p50` / `TPOT_p99`（ms）、`GenTok/s` 以及成功请求数 `OK`。

### 7.2 精度回归门禁（`benchmark/bench_accuracy.py`）

任何批处理与注意力掩码改动都必须通过精度回归测试，确认没有引入位置编码错位或跨请求缓存串扰。`bench_accuracy.py` 以 `temperature=0`、`stream=False`、默认并发 `8` 评测 **MMLU**（多选题，默认 `max_tokens=32`，正则提取独立选项字母 `A`–`D`）或 **GSM8K**（数学应用题，默认 `max_tokens=512`，优先解析 `#### <number>`）：

```bash
# MMLU — 200 questions, fast (short outputs)
python -m benchmark.bench_accuracy --dataset mmlu --num-samples 200

# GSM8K — 100 math word problems
python -m benchmark.bench_accuracy --dataset gsm8k --num-samples 100

# Filter MMLU by subject
python -m benchmark.bench_accuracy --dataset mmlu --subjects abstract_algebra,anatomy
```

关键参数：`--dataset`（`mmlu` / `gsm8k`）、`--num-samples`（默认 `200`）、`--max-tokens`（默认 MMLU `32` / GSM8K `512`）、`--concurrency`（默认 `8`）、`--base-url`、`--subjects`。

### 7.3 Milestone 1 常见工程缺陷排错清单

实现 Part A 与 Part B 时，以下 6 类错误最为隐蔽，建议在跑通冒烟测试后逐项核查：

| 常见故障现象 | 根因定位 | 正确写法与校验手段 |
| :--- | :--- | :--- |
| 批处理输出全 `NaN` 或乱码 | 掩码切片写成 `cl:` 而非 `cl:max_cache_len`，把索引 `max_cache_len` 处的新 Token 也遮成了 `-inf`（当 `cl == 0` 时整行全 `-inf`） | 严格限定 `attention_mask[i, 0, 0, cl:max_cache_len] = float("-inf")`，确认末位 `max_cache_len` 恒为 `0` |
| 单请求正常、长短混批时短请求语义崩坏 | `position_ids` 错填成统一值 `max_cache_len` 而非各请求真实长度 `cl` | `position_ids = torch.tensor([[cl] for cl in cache_lens], ...)`；用不同 Prompt 长度并发对比单请求贪婪输出是否逐 Token 完全一致 |
| 生成前几个 Token 正常、越往后越胡言乱语 | 前向后直接保存了带中间零填充的 `new_kv_caches`，导致下一步 `cache_len` 虚增且零向量混入历史 | 必须执行 `torch.cat([k_full[:, :, :cl, :], k_full[:, :, -1:, :]], dim=2)`，断言写回后长度为 `cl + 1` |
| `F.pad` 报错维度不匹配或显存暴涨 | 误将 `F.pad` 参数按正序维度填写，把 `pad_len` 填到了 `head_dim` 上 | PyTorch `F.pad` 从最后一维倒序配对：对 `(1, kv_heads, seq_len, head_dim)` 传 `(0, 0, 0, pad_len)` |
| SDPA 抛出 dtype 不匹配异常或性能骤降 | `attention_mask` 未指定 `dtype=self.dtype` 而默认创建为 FP32 | 与模型保持一致精度 `dtype=self.dtype`（BF16 / FP16） |
| 长时间压测显存持续爬升直至 OOM | 请求结束时未将 `req.kv_cache = None`，已完成的 `Request` 若被引用链持有则 KV 张量无法回收 | 在 `_finish_request()` 中第一时间清空 `req.kv_cache = None` |

---

## 本章衔接导读

- **向上追溯理论**：[Lecture 05：批处理与迭代级调度](../lec05-batching/) 完整推导了 Clipper 的 AIMD 自适应批处理与 Orca 的选择性批处理（Selective Batching）架构；[Lecture 03：现代推理服务引擎](../lec03-serving-engines/) 剖析了 PagedAttention 与 RadixAttention 的系统动机。
- **向下进入演进**：完成 Milestone 1 后，即可在 [Milestone 2：分页 KV Cache 与 CUDA Graph](../milestone2-paged-kv/) 中用 `KVMemoryPool`、FlashInfer/FlashAttention Varlen 与 CUDA Graph 彻底消除本节遗留的右填充拷贝、显存碎片与 CPU 发射瓶颈。
