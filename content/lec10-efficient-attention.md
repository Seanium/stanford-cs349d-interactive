在 Stanford CS349D（Spring 2026，*AI Inference Infrastructure*）的课程排期中，第 10 讲（Week 6，Wed Apr 29：**Efficient Attention**）承接模块 II 前序的 [Lecture 07：投机解码](../lec07-speculative-decoding/)、[Lecture 08：SGLang 生产架构](../lec08-sglang-guest/) 与 [Lecture 09：长上下文缓存管理](../lec09-context-management/)，直击整个 LLM 推理技术栈最底层的算子执行引擎：如果自注意力（Self-Attention）内核仍把 $O(N^2)$ 中间矩阵物化到片外高带宽显存（HBM），或者在变长分页批处理下引发严重的 SM 空转与静态图冲突，那么上层的连续批处理、PD 分离与分层上下文缓存都将受制于底层内核墙。

本讲精读四篇贯穿 GPU 注意力微架构四代演进与生产级服务引擎的核心论文：奠定 IO 感知（IO-Awareness）精确注意力范式的必读论文 **FlashAttention**（Dao et al., NeurIPS 2022，[`arXiv:2205.14135`](https://arxiv.org/abs/2205.14135)）与统一异构 KV 服务引擎的必读论文 **FlashInfer**（Ye et al., MLSys 2025 Best Paper，[`arXiv:2501.01005`](https://arxiv.org/abs/2501.01005)）；延伸至驾驭 Hopper `sm_90` 异步硬件特性的选读论文 **FlashAttention-3**（Shah et al., NeurIPS 2024，[`arXiv:2407.08608`](https://arxiv.org/abs/2407.08608)）与破解 Blackwell `sm_100` 非对称硬件缩放的选读论文 **FlashAttention-4**（Zadouri et al., March 2026，[`arXiv:2603.05451`](https://arxiv.org/abs/2603.05451)），并完整映射至课程实战仓库 `CS349D-miniengine` 的 [Milestone 2（Paged KV Pool、FlashInfer 与 CUDA Graph）](../milestone2-paged-kv/) 源码实现。

---

## 1. GPU 存储层级、注意力访存墙与四代内核演进谱系

### 1.1 标准注意力的 HBM 带宽墙与非 IO 感知近似方法的失效

给定输入查询（Query）、键（Key）与值（Value）矩阵 $Q, K, V \in \mathbb{R}^{N \times d}$（其中 $N$ 为序列长度，$d$ 为单注意力头维度），标准缩放点积注意力按以下三步计算输出 $O \in \mathbb{R}^{N \times d}$：

$$S = \frac{1}{\sqrt{d}}\, Q K^\top \in \mathbb{R}^{N \times N}, \qquad P = \text{softmax}(S) \in \mathbb{R}^{N \times N}, \qquad O = P V \in \mathbb{R}^{N \times d}$$

在 PyTorch 等传统深度学习框架的**未融合**（Unfused）执行路径中，这三步（连同因果掩码 Mask 与 Dropout）分别作为独立的 CUDA Kernel 启动，且所有中间结果均必须写回并再次读出自片外 HBM：

1. 第一步计算矩阵乘 $S = QK^\top / \sqrt{d}$，将包含 $N^2$ 个元素的分数矩阵 $S$ 写入 HBM；
2. 第二步从 HBM 读回 $S$，依次执行因果掩码、逐行 $\text{softmax}$ 与 Dropout，将大小为 $N^2$ 的概率矩阵 $P$ 再次写回 HBM；
3. 第三步从 HBM 读回 $P$ 与 $V$，执行矩阵乘 $O = PV$ 并将最终结果 $O \in \mathbb{R}^{N \times d}$ 写入 HBM。

这一执行路径的总计算量为 $4 N^2 d + O(N^2)$ FLOPs，但 HBM 读写次数高达 $\Theta(Nd + N^2)$——当序列长度 $N \gg d$（例如 $N = 4096, d = 128$）时，对 $N \times N$ 中间矩阵的反复物化（Materialization）彻底支配了显存容量与带宽流量。现代 GPU 的存储层级在容量与带宽之间存在超过一个数量级的物理鸿沟：

| GPU 型号与微架构 | HBM 容量与带宽 | 片上 SRAM / SMEM / TMEM 规格 | BF16/FP16 稠密峰值算力 | 计算-访存脊点 $I_{\text{ridge}}$ |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA A100 SXM**（Ampere, `sm_80`） | 40–80 GB，1.5–2.0 TB/s | 每 SM 192 KB SRAM（~19 TB/s 有效片上带宽） | 312 TFLOPS | ~156 FLOPs/Byte |
| **NVIDIA H100 SXM5**（Hopper, `sm_90`） | 80 GB HBM3，3.35 TB/s | 每 SM 228 KB SMEM + TMA 异步引擎 | 989 TFLOPS（FP8 ~1979 TFLOPS） | ~295 FLOPs/Byte |
| **NVIDIA B200**（Blackwell, `sm_100`） | 192 GB HBM3e，8.0 TB/s | 每 SM 228 KB SMEM + **256 KB 专用 TMEM** | ~2,250 TFLOPS（FP8 ~4,500 TFLOPS） | ~281 FLOPs/Byte |
| **NVIDIA L4**（Ada, `sm_89`，CS349D 实验卡） | 24 GB GDDR6，0.30 TB/s | 每 SM 100 KB SMEM | 121 TFLOPS | ~403 FLOPs/Byte |

从屋顶线（Roofline）模型审视：尽管 $QK^\top$ 与 $PV$ 属于高算术强度的矩阵乘（GEMM），但穿插其间的逐元素缩放、因果掩码、逐行 $\text{softmax}$ 与 Dropout 都是**极低算术强度的访存受限操作**（Memory-Bound，每字节仅对应数次浮点运算，远低于 $156$–$403\text{ FLOPs/Byte}$ 的硬件脊点）。因此，未融合注意力将绝大部分墙钟时间耗费在向 HBM 反复读写 $S$ 与 $P$ 上，Tensor Core 长期处于饥饿状态。

Dao 等人同时指出了一类反直觉的现象：大量早期近似注意力方法（如 Linformer、Performer、Reformer、稀疏核近似等）虽然将理论 FLOPs 从 $O(N^2 d)$ 压降至 $O(N d^2)$ 或 $O(N \log N)$，却因**缺乏 IO 感知**（IO-Awareness）——引入大量不可融合的投影内核、随机收集/散列访存与额外中间张量写回——在真实 GPU 上往往**无法兑现与 FLOPs 缩减相称的墙钟加速**，甚至在中等序列长度下反而慢于稠密基线。

### 1.2 四代硬件微架构演进与生产服务引擎的二维坐标

随着 GPU 架构从 Ampere 演进至 Hopper 与 Blackwell，以及 LLM 工作负载从规整离线训练扩展到高并发在线推理服务，高效注意力内核的瓶颈发生了三次根本性迁移：

| 论文与课程定位 | 目标场景与微架构 | 暴露出的核心系统矛盾 | 关键算法与内核突破 | 代表性实测指标 |
| :--- | :--- | :--- | :--- | :--- |
| **FlashAttention**（必读，`arXiv:2205.14135`） | 训练与长序列精确注意力；Ampere (`sm_80`) | $O(N^2)$ 中间矩阵读写被锁死在 HBM 带宽墙，显存占用二次方爆炸 | SRAM 分块融合 + Online Softmax 单遍递推 + 反向重算 + Block-Sparse 扩展 | BERT-large +15%（超 MLPerf 1.1）；GPT-2 3×；Path-X 16K（61.4%）与 Path-256 64K（63.1%）首次破局 |
| **FlashInfer**（必读，`arXiv:2501.01005`） | 生产级在线 LLM 服务；Ampere / Hopper / Blackwell | 异构 KV 布局（Paged / Ragged / 前缀树）、变长负载 SM 失衡与 CUDA Graph 静态约束冲突 | 统一 BSR 块稀疏抽象 + Cascade 多级前缀分解 + `plan()`/`run()` 持久化负载均衡调度 + 按需 JIT 模板 | ITL 降 29–69%（vs 编译器后端）；长上下文延迟降 28–30%；并行生成提速 13–17% |
| **FlashAttention-3**（选读，`arXiv:2407.08608`） | 长上下文训练/Prefill；Hopper H100 (`sm_90`) | 同步执行与 Softmax 停顿使 FA2 在 H100 上 Tensor Core 利用率仅约 35% | Producer TMA + Consumer WGMMA 异步 Warp 专业化 + 双 Warpgroup Ping-Pong + FP8 块量化与 Hadamard 非相干处理 | H100 FP16 达 740 TFLOPS（75% 峰值，1.5–2.0× FA2）；FP8 近 1.2 PFLOPS；FP8 误差降 2.6× |
| **FlashAttention-4**（选读，`arXiv:2603.05451`） | 下一代集群训练/推理；Blackwell B200 (`sm_100`) | **非对称硬件缩放**：BF16 TC 翻倍而 SFU `exp2` 与 SMEM 停滞，SFU 反超 TC 成为片上瓶颈 | 全异步 `tcgen05`（UMMA）+ FMA 多项式仿真 `exp2` + 条件 Softmax 重缩放 + TMEM + 协同 2-CTA + Python CuTe-DSL | B200 BF16 达 1,613 TFLOPS（71% 峰值，1.3× cuDNN 9.13，2.7× Triton）；编译提速 20–30× |

---

## 2. 必读论文一：FlashAttention 与 FA2 / Split-KV 演进

**必读论文**：Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré，*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*，NeurIPS 2022，[`arXiv:2205.14135`](https://arxiv.org/abs/2205.14135)。

### 2.1 三项紧耦合设计：SRAM 分块、Online Softmax 与反向重算

FlashAttention 在保持**精确数学输出**（零近似误差）的前提下，把注意力从访存受限推向计算受限，依赖三项缺一不可的机制：

#### (1) 片上 SRAM 分块融合（SRAM Tiling）

设单个 SM 上可用于注意力内核的片上 SRAM 容量为 $M$（以元素个数计，例如 FP16/BF16 下 100 KB 对应 $M \approx 5 \times 10^4$ 个元素）。FlashAttention 将 $Q, O \in \mathbb{R}^{N \times d}$ 沿序列维度切分为 $T_r = \lceil N / B_r \rceil$ 个行块（每块 $B_r \times d$），将 $K, V \in \mathbb{R}^{N \times d}$ 沿序列维度切分为 $T_c = \lceil N / B_c \rceil$ 个列块（每块 $B_c \times d$）。分块尺寸由 SRAM 容量上限确定：

$$B_c = \left\lceil \frac{M}{4 d} \right\rceil, \qquad B_r = \min\!\left(\left\lceil \frac{M}{4 d} \right\rceil,\; d\right)$$

分母系数 $4d$ 的物理含义清晰直接：融合内核在同一时刻需要在片上 SRAM 中驻留当前四个特征分块 $K_j \in \mathbb{R}^{B_c \times d}$、$V_j \in \mathbb{R}^{B_c \times d}$、$Q_i \in \mathbb{R}^{B_r \times d}$ 与输出累加块 $O_i \in \mathbb{R}^{B_r \times d}$，外加局部分数/概率块 $S_{ij}, \tilde{P}_{ij} \in \mathbb{R}^{B_r \times B_c}$。由于约束条件满足 $B_r \le d$，局部矩阵块占用 $B_r B_c \le d B_c \approx M / 4$，因此全部工作集严格控制在 $\Theta(M)$ 之内，整个融合内核**全程不向 HBM 写入任何中间分数或概率矩阵**（$S_{ij}, P_{ij}$）。

#### (2) Online Softmax 循环不变式与数学归纳法证明

标准数值稳定的 $\text{softmax}(x)$ 需要两遍扫描整行：第一遍求全局行最大值 $m(x) = \max_k x_k$，第二遍求归一化分母 $\ell(x) = \sum_k e^{x_k - m(x)}$ 并输出 $e^{x - m(x)} / \ell(x)$。在 SRAM 分块加载模式下，完整一行分数 $x = [x^{(1)}, x^{(2)}, \dots, x^{(T_c)}] \in \mathbb{R}^N$ 被拆分为 $T_c$ 段依次进入片上内存，尚未载入的后续分块不可见。

FlashAttention 引入基于 Milakov & Gimelshein（2018）递推思想的 **Online Softmax**，对每一行仅额外维护两个极小的 $O(N)$ 标量统计量——当前全局最大值 $m_i \in \mathbb{R}^{B_r}$ 与当前指数和分母 $\ell_i \in \mathbb{R}^{B_r}$。下面用数学归纳法严格证明该单遍递推与全局两遍精确注意力的数学恒等性。

**定理（Online Softmax 分块单遍精确不变式）**：对某一行 Query，令完整分数向量按列块 $B_c$ 切分为 $x = [x^{(1)}, \dots, x^{(T_c)}]$，对应值矩阵分块为 $V_1, \dots, V_{T_c} \in \mathbb{R}^{B_c \times d}$。设全局精确注意力的最大值为 $m^* = \max_{1 \le t \le T_c} \max_k x_k^{(t)}$，全局分母为 $\ell^* = \sum_{t=1}^{T_c} \sum_k e^{x_k^{(t)} - m^*}$，全局精确输出为 $O^* = \frac{1}{\ell^*} \sum_{t=1}^{T_c} \sum_k e^{x_k^{(t)} - m^*} V_t[k, :]$。若按列块 $j = 1, \dots, T_c$ 依次执行递推，则每步结束时的状态 $(m^{(j)}, \ell^{(j)}, O^{(j)})$ 严格满足以下三条循环不变式：

1. $m^{(j)} = \max_{1 \le t \le j} \max_k x_k^{(t)}$；
2. $\ell^{(j)} = \sum_{t=1}^{j} \sum_k e^{x_k^{(t)} - m^{(j)}}$；
3. $O^{(j)} = \frac{1}{\ell^{(j)}} \sum_{t=1}^{j} \sum_k e^{x_k^{(t)} - m^{(j)}} V_t[k, :]$。

**证明**：

- **基例（$j = 1$）**：载入首块后，令 $m^{(1)} = \max_k x_k^{(1)}$，$\tilde{P}^{(1)} = e^{x^{(1)} - m^{(1)}}$，$\ell^{(1)} = \sum_k \tilde{P}_k^{(1)}$，$O^{(1)} = \frac{1}{\ell^{(1)}} \tilde{P}^{(1)} V_1$。三条不变式显然成立。
- **归纳步（$j - 1 \to j$）**：假设不变式对 $j - 1$ 成立。载入第 $j$ 块并计算局部统计量 $m_{\text{loc}}^{(j)} = \max_k x_k^{(j)}$、$\tilde{P}^{(j)} = e^{x^{(j)} - m_{\text{loc}}^{(j)}}$、$\tilde{\ell}^{(j)} = \sum_k \tilde{P}_k^{(j)}$。定义新的前缀最大值：

$$m^{(j)} = \max\!\left(m^{(j-1)},\; m_{\text{loc}}^{(j)}\right)$$

显然 $m^{(j)}$ 满足不变式 1。由于 $m^{(j-1)} - m^{(j)} \le 0$ 且 $m_{\text{loc}}^{(j)} - m^{(j)} \le 0$，两个重缩放因子 $\alpha = e^{m^{(j-1)} - m^{(j)}} \in (0, 1]$ 与 $\beta = e^{m_{\text{loc}}^{(j)} - m^{(j)}} \in (0, 1]$ **绝对不会发生浮点上溢**。对指数和分母展开：

$$\begin{aligned}
\ell^{(j)} &= \sum_{t=1}^{j-1} \sum_k e^{x_k^{(t)} - m^{(j)}} + \sum_k e^{x_k^{(j)} - m^{(j)}} \\
&= e^{m^{(j-1)} - m^{(j)}} \underbrace{\sum_{t=1}^{j-1} \sum_k e^{x_k^{(t)} - m^{(j-1)}}}_{\ell^{(j-1)}} + e^{m_{\text{loc}}^{(j)} - m^{(j)}} \underbrace{\sum_k e^{x_k^{(j)} - m_{\text{loc}}^{(j)}}}_{\tilde{\ell}^{(j)}} \\
&= e^{m^{(j-1)} - m^{(j)}} \ell^{(j-1)} + e^{m_{\text{loc}}^{(j)} - m^{(j)}} \tilde{\ell}^{(j)}
\end{aligned}$$

同理，展开前 $j$ 块的未归一化输出分子 $\ell^{(j)} O^{(j)}$：

$$\begin{aligned}
\ell^{(j)} O^{(j)} &= \sum_{t=1}^{j-1} \sum_k e^{x_k^{(t)} - m^{(j)}} V_t[k, :] + \sum_k e^{x_k^{(j)} - m^{(j)}} V_j[k, :] \\
&= e^{m^{(j-1)} - m^{(j)}} \left(\ell^{(j-1)} O^{(j-1)}\right) + e^{m_{\text{loc}}^{(j)} - m^{(j)}} \left(\tilde{P}^{(j)} V_j\right)
\end{aligned}$$

两边同除以 $\ell^{(j)}$ 即得完整递推公式：

$$O^{(j)} = \frac{1}{\ell^{(j)}} \left( e^{m^{(j-1)} - m^{(j)}} \ell^{(j-1)} O^{(j-1)} + e^{m_{\text{loc}}^{(j)} - m^{(j)}} \tilde{P}^{(j)} V_j \right)$$

当迭代推进至 $j = T_c$ 时，必有 $m^{(T_c)} = m^*$、$\ell^{(T_c)} = \ell^*$，从而 **$O^{(T_c)} \equiv O^*$ 在实数域上严格成立**。

更进一步，这一代数结构本质上是**可结合的归约算子（Associative Reduction Monoid）**：把上述归纳步中的单块统计替换为任意两个互不相交子区间 $A, B$ 独立计算出的三元组 $(m^{(A)}, \ell^{(A)}, O^{(A)})$ 与 $(m^{(B)}, \ell^{(B)}, O^{(B)})$，可直接导出跨线程块并行合并公式——这正是后文 **FlashDecoding（Split-KV）** 与 **FlashInfer Cascade Attention** 的共同数学基石：

$$m = \max\!\left(m^{(A)},\, m^{(B)}\right), \qquad \ell = e^{m^{(A)} - m}\ell^{(A)} + e^{m^{(B)} - m}\ell^{(B)}, \qquad O = \frac{e^{m^{(A)} - m}\ell^{(A)} O^{(A)} + e^{m^{(B)} - m}\ell^{(B)} O^{(B)}}{\ell}$$

#### (3) Algorithm 1：FlashAttention 前向传播完整算法与 PyTorch 参考实现

<div class="algorithm" markdown="1">
**Algorithm 1：FlashAttention Forward Pass（Dao et al., NeurIPS 2022）**

**输入**：驻留于 HBM 的矩阵 $Q, K, V \in \mathbb{R}^{N \times d}$，片上 SRAM 容量 $M$。

1. 设置分块尺寸 $B_c = \lceil \frac{M}{4d} \rceil$，$B_r = \min(\lceil \frac{M}{4d} \rceil, d)$。
2. 在 HBM 中初始化输出与统计量：$O = (0)_{N \times d} \in \mathbb{R}^{N \times d}$，$\ell = (0)_N \in \mathbb{R}^N$，$m = (-\infty)_N \in \mathbb{R}^N$。
3. 将 $Q$ 划分为 $T_r = \lceil N / B_r \rceil$ 个块 $Q_1, \dots, Q_{T_r}$（每块 $B_r \times d$）；将 $K, V$ 划分为 $T_c = \lceil N / B_c \rceil$ 个块 $K_1, \dots, K_{T_c}$ 与 $V_1, \dots, V_{T_c}$（每块 $B_c \times d$）；对应划分 $O, \ell, m$。
4. **外层循环** `for` $j = 1, \dots, T_c$ `do`：
   - 从 HBM 将 $K_j, V_j \in \mathbb{R}^{B_c \times d}$ 加载到片上 SRAM。
   - **内层循环** `for` $i = 1, \dots, T_r$ `do`：
     - 从 HBM 将 $Q_i, O_i \in \mathbb{R}^{B_r \times d}$ 及 $\ell_i, m_i \in \mathbb{R}^{B_r}$ 加载到片上 SRAM。
     - 在片上计算分块分数 $S_{ij} = \frac{1}{\sqrt{d}}\, Q_i K_j^\top \in \mathbb{R}^{B_r \times B_c}$（可选叠加因果掩码）。
     - 在片上计算局部统计量：$m_{ij} = \text{rowmax}(S_{ij}) \in \mathbb{R}^{B_r}$，$\tilde{P}_{ij} = \exp(S_{ij} - m_{ij}) \in \mathbb{R}^{B_r \times B_c}$，$\tilde{\ell}_{ij} = \text{rowsum}(\tilde{P}_{ij}) \in \mathbb{R}^{B_r}$。
     - 在片上更新全局统计量：
       $$m_i^{\text{new}} = \max(m_i, m_{ij}), \qquad \ell_i^{\text{new}} = e^{m_i - m_i^{\text{new}}}\ell_i + e^{m_{ij} - m_i^{\text{new}}}\tilde{\ell}_{ij}$$
     - 在片上更新输出累加块并写回 HBM：
       $$O_i \leftarrow \operatorname{diag}(\ell_i^{\text{new}})^{-1}\!\left(\operatorname{diag}(\ell_i) e^{m_i - m_i^{\text{new}}} O_i + e^{m_{ij} - m_i^{\text{new}}} \tilde{P}_{ij} V_j\right)$$
     - 将 $\ell_i \leftarrow \ell_i^{\text{new}}$，$m_i \leftarrow m_i^{\text{new}}$ 写回 HBM。
5. 返回输出 $O$（训练时同时保留对数和指数向量 $L = m + \log \ell \in \mathbb{R}^N$ 供反向重算使用）。
</div>

下面给出与 Algorithm 1 逐行对齐的纯 PyTorch 分块模拟代码，可直观验证 Online Softmax 与标准 `F.scaled_dot_product_attention` 在数值上的严格一致：

```python
import math
import torch

def flash_attention_v1_reference(
    Q: torch.Tensor,  # (N, d)
    K: torch.Tensor,  # (N, d)
    V: torch.Tensor,  # (N, d)
    Br: int = 64,
    Bc: int = 64,
    causal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Algorithm 1 (FlashAttention v1) 精确单遍分块参考实现（FP32 累加）。"""
    N, d = Q.shape
    scale = 1.0 / math.sqrt(d)

    # HBM 状态初始化：仅 O(N*d) 输出与 O(N) 统计量，永不物化 (N, N) 矩阵
    O = torch.zeros((N, d), dtype=torch.float32, device=Q.device)
    l = torch.zeros((N, 1), dtype=torch.float32, device=Q.device)
    m = torch.full((N, 1), float("-inf"), dtype=torch.float32, device=Q.device)

    for j_start in range(0, N, Bc):
        j_end = min(j_start + Bc, N)
        # 模拟 HBM -> SRAM 加载 K_j, V_j
        Kj = K[j_start:j_end].float()  # (bc, d)
        Vj = V[j_start:j_end].float()  # (bc, d)

        for i_start in range(0, N, Br):
            i_end = min(i_start + Br, N)
            if causal and j_start >= i_end:
                # 整块严格位于因果上三角之外，直接跳过（节省 50% 计算与 IO）
                continue

            # 模拟 HBM -> SRAM 加载 Q_i, O_i, m_i, l_i
            Qi = Q[i_start:i_end].float()  # (br, d)
            Oi = O[i_start:i_end]
            mi = m[i_start:i_end]
            li = l[i_start:i_end]

            # 1. 片上计算分块分数 S_ij
            Sij = (Qi @ Kj.T) * scale  # (br, bc)
            if causal and j_end > i_start:
                row_idx = torch.arange(i_start, i_end, device=Q.device)[:, None]
                col_idx = torch.arange(j_start, j_end, device=Q.device)[None, :]
                Sij = Sij.masked_fill(col_idx > row_idx, float("-inf"))

            # 2. 局部最大值与指数和（防全 -inf 行产生 NaN）
            m_ij = Sij.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(mi, m_ij)
            # 当某行当前块全为 -inf 时，alpha/beta 需避免 -inf - (-inf) = NaN
            alpha = torch.where(mi == float("-inf"), torch.zeros_like(mi), torch.exp(mi - m_new))
            P_tilde = torch.where(
                m_new == float("-inf"),
                torch.zeros_like(Sij),
                torch.exp(Sij - m_new),
            )
            l_new = alpha * li + P_tilde.sum(dim=-1, keepdim=True)

            # 3. 精确重缩放并写回 HBM
            safe_l_new = torch.where(l_new > 0, l_new, torch.ones_like(l_new))
            O[i_start:i_end] = (alpha * li * Oi + P_tilde @ Vj) / safe_l_new
            l[i_start:i_end] = l_new
            m[i_start:i_end] = m_new

    L = m + torch.log(l.clamp_min(1e-38))  # Log-Sum-Exp 供反向传播重算
    return O.to(Q.dtype), L.squeeze(-1)
```

#### (4) 反向传播重算（Backward Activation Recomputation）

在训练场景下，如果为反向传播求导而缓存前向生成的 $S$ 和 $P$，显存占用会重新退化为 $O(N^2)$。FlashAttention 选择在 HBM 中仅保存前向输出 $O \in \mathbb{R}^{N \times d}$、**Log-Sum-Exp 标量统计向量** $L = m + \log \ell \in \mathbb{R}^N$（总空间仅 $O(N)$），以及用于确定性重放 Dropout 掩码的伪随机数种子（PRNG State）。

进入反向传播收到上游梯度 $dO \in \mathbb{R}^{N \times d}$ 后，内核按相同的 SRAM 分块加载 $(Q_i, K_j, V_j, O_i, dO_i, L_i)$，在片上 SRAM 内**直接重算** $S_{ij} = \frac{1}{\sqrt{d}} Q_i K_j^\top$ 与归一化概率：

$$P_{ij} = \exp\!\left(S_{ij} - L_i\right)$$

由于 $L_i = m_i + \log \ell_i$ 已经编码了整行的全局归一化常数，反向重算 $P_{ij}$ **不再需要任何行最大值或指数和归约**。随后在片上依次计算全部局部梯度并累加更新 $dQ_i, dK_j, dV_j$：

$$dV_j \mathrel{+}= P_{ij}^\top dO_i, \qquad dP_{ij} = dO_i V_j^\top$$

$$D_i = \text{rowsum}(dO_i \odot O_i) \in \mathbb{R}^{B_r}, \qquad dS_{ij} = P_{ij} \odot \left(dP_{ij} - D_i\right)$$

$$dQ_i \mathrel{+}= \frac{1}{\sqrt{d}}\, dS_{ij} K_j, \qquad dK_j \mathrel{+}= \frac{1}{\sqrt{d}}\, dS_{ij}^\top Q_i$$

这里利用了一个精巧的代数化简：对于 Softmax 反向求导公式 $dS_i = P_i \odot (dP_i - \langle P_i, dP_i \rangle)$，展开内积可得：

$$\langle P_i, dP_i \rangle = \sum_k P_{ik} \left(\sum_r dO_{ir} V_{kr}\right) = \sum_r dO_{ir} \underbrace{\left(\sum_k P_{ik} V_{kr}\right)}_{O_{ir}} = \text{rowsum}(dO_i \odot O_i) = D_i$$

这意味着 $D_i$ 仅依赖 $dO_i$ 与 $O_i$，完全独立于 $K, V$，可在反向主循环启动前一次性预计算完毕。从系统权衡视角看，尽管反向重算增加了额外的 $QK^\top$ Tensor Core FLOPs，但由于彻底消除了 $N \times N$ 矩阵在 HBM 与 SRAM 之间的往返搬运，整体**反向墙钟耗时反而显著缩短**，同时激活显存从 $O(N^2)$ 锐减至 $O(N)$。

### 2.2 定理 1 与定理 2：HBM IO 复杂度上界与红蓝鹅卵石下界

**定理 1（FlashAttention HBM IO 复杂度）**：设序列长度为 $N$、头维度为 $d$、片上 SRAM 容量为 $M$（以元素个数计，且 $M \ge 4d$）。标准未融合注意力需要 $\Theta(Nd + N^2)$ 次 HBM 读写；而 FlashAttention（Algorithm 1）仅需：

$$\text{IO}_{\text{FA}} = \Theta\!\left(\frac{N^2 d^2}{M}\right)$$

**证明**：
- 在外层循环 $j = 1, \dots, T_c$（$T_c = \lceil N / B_c \rceil$）中，每个分块 $K_j, V_j$ 从 HBM 加载到 SRAM 严格 **1 次**，读取全部 $K, V$ 的总 HBM 访存量为 $2 N d = \Theta(Nd)$。
- 在每次外层循环 $j$ 内部，内层循环遍历全部 $T_r = \lceil N / B_r \rceil$ 个行块 $Q_i, O_i$，完成对完整 $Q$ 的 1 次读取与完整 $O$ 的 1 次读回/写回（以及极小的 $m, \ell$），因此每轮外层迭代的 HBM 访存量为 $\Theta(Nd)$。
- 汇总全部 $T_c$ 轮外层迭代，总 HBM 访存量为：

$$\text{IO}_{\text{FA}} = \Theta\!\left(Nd + T_c \cdot Nd\right) = \Theta\!\left(\frac{N}{B_c} \cdot Nd\right)$$

将分块大小 $B_c = \Theta\!\left(\frac{M}{d}\right)$ 代入上式，立即得到 $\text{IO}_{\text{FA}} = \Theta\!\left(\frac{N^2 d^2}{M}\right)$。

以典型参数 $d = 64$、$M = 100\text{ KB}$（约 $5 \times 10^4$ 个 FP16 元素）代入比较：$\frac{d^2}{M} = \frac{4096}{50000} \approx 0.082 \ll 1$，FlashAttention 的 HBM 访问量比标准注意力的 $\Theta(N^2)$ 减少了一个数量级以上。

**定理 2（信息论 IO 最优性下界）**：Dao 等人基于 **红蓝鹅卵石游戏**（Red-Blue Pebble Game，Hong & Kung 1981）对两级存储层级建模，证明对于任意在容量为 $M$ 的快速片上内存中计算精确注意力的算法，无法在所有 SRAM 容量 $M$ 下突破 $\Omega(N^2 d^2 / M)$——具体而言，当 $M \in [\Omega(d^2), O(Nd)]$ 时，任何精确注意力算法都必然产生至少 $\Omega\!\left(\frac{N^2 d^2}{M}\right)$ 次 HBM 访问。因此，**FlashAttention 在渐近意义上达到了 HBM IO 复杂度的理论下界**。

### 2.3 Block-Sparse FlashAttention 与 NeurIPS 2022 实测基准

基于 SRAM 分块骨架，论文自然扩展出 **Block-Sparse FlashAttention**：给定块级稀疏掩码矩阵 $\tilde{M} \in \{0, 1\}^{T_r \times T_c}$（其中非零块占比为 $s \in (0, 1]$），内核只需在循环中直接跳过 $\tilde{M}_{ij} = 0$ 的零块，即可将 HBM IO 复杂度按稀疏度线性缩减：

$$\text{IO}_{\text{BlockSparse-FA}} = \Theta\!\left(s \cdot \frac{N^2 d^2}{M}\right)$$

这使 Block-Sparse FlashAttention 成为当时唯一在长序列上端到端墙钟速度全面超越所有稠密与近似基线的稀疏注意力实现。

**NeurIPS 2022 论文完整实测成绩**：
- **BERT-large（序列长度 512）**：相比 MLPerf 1.1 训练速度世界纪录取得 **15%** 的端到端墙钟加速；
- **GPT-2（序列长度 1K）**：相比 HuggingFace / Megatron-LM 基线实现 **3×** 端到端训练加速；借助更长上下文窗口，GPT-2 困惑度（Perplexity）改善 **0.7**；
- **Long-Range Arena（LRA，序列长度 1K–4K）**：取得 **2.4×** 加速；长文档分类任务准确率提升 **6.4 个百分点**；
- **超长上下文能力破局**：首次使标准 Transformer 架构在 **Path-X（16K 序列，61.4% 准确率）** 与 **Path-256（64K 序列，63.1% 准确率）** 挑战中突破随机猜测门槛。

### 2.4 从 FA1 到 FA2 与 FlashDecoding（Split-KV）的工程跃迁

FA1 虽然在渐近 IO 上达到最优，但其底层调度存在三项显著的常数因子与并行度缺陷，直接催生了后续 **FlashAttention-2**（Dao, ICLR 2024）与 **FlashDecoding**：

1. **反转内外循环消除 $O_i$ 往返 HBM 写流量**：FA1 采用“外层遍历 $K_j, V_j$，内层遍历 $Q_i$”，导致每次切换 $j$ 都必须把中间 $O_i, m_i, \ell_i$ 写回 HBM 并在下一轮重新读入。例如在 $N = 8192, d = 128, B_c = 64$（$T_c = 128$）下，单头 $O$ 矩阵大小 2 MB，FA1 仅 $O$ 矩阵往返就产生 $128 \times 2 \times 2\text{ MB} = 512\text{ MB/head}$ 的额外流量。**FA2 彻底反转循环顺序（外层遍历 $Q_i$，内层遍历 $K_j, V_j$）**：每个线程块锁定一个 $Q_i$，将未归一化累加器 $\tilde{O}_i$ **全程常驻于片上寄存器文件**，内层循环只执行乘法重缩放而不做除法，待全部 $K_j, V_j$ 扫描完毕后于末尾一次性除以 $\ell_i$ 并写回 HBM 仅 1 次，使 $O$ 矩阵流量锐减 $2 T_c\times$（如 256×）。
2. **改进线程块内 Warp 切分（Split-Q 替代 Split-K）**：FA1 在一个 CTA 内部沿 $K, V$ 维度划分 4 个 Warp，导致每个 Warp 计算完部分 $P_{ij} V_j$ 后必须通过共享内存执行昂贵的跨 Warp 同步归约；FA2 改为在 CTA 内部沿 $Q$ 维度划分 Warp（每个 Warp 拥有独立的 $Q$ 行子集并共享相同的 $K_j, V_j$），彻底消除跨 Warp 共享内存归约通信，配合序列维并行使 A100 算力利用率从 25–40% 跃升至 50–73%。
3. **Decode 阶段的 Split-KV（FlashDecoding）**：在自回归推理的 Decode 阶段，每条请求仅有 $N_q = 1$ 个新 Query token。若仅按 `(batch_size, num_heads)` 启动线程块，当并发量 $B$ 较小时（如 $B = 1$ 或 $4$），活跃 CTA 数量远少于 GPU 的 SM 总数（例如 H100 有 132 个 SM），造成严重算力空置。**Split-KV** 沿 KV 序列长度将长上下文切分为 $P_{\text{split}}$ 段并行交给多个 CTA 分别计算局部 $(m^{(s)}, \ell^{(s)}, O^{(s)})$，最后启动轻量归约核利用 Online Softmax 结合律合并最终输出，把单请求长上下文解码带宽利用率推近 HBM 物理极限。

---

## 3. 必读论文二：FlashInfer — 面向 LLM 推理服务的统一可定制引擎

**必读论文**：Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang 等，*FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*，MLSys 2025 Best Paper，[`arXiv:2501.01005`](https://arxiv.org/abs/2501.01005)。

### 3.1 生产级 LLM 在线服务面临的三重结构性挑战

FlashAttention 系列围绕规整的稠密张量（训练或静态批 Prefill）演进；然而一旦进入 SGLang、vLLM V1、MLC-Engine 与本课程的 **CS349D-MiniEngine** 等生产级在线推理系统，注意力层面临三类与训练截然不同的工程矛盾：

1. **KV Cache 存储布局的高度异构性**：
   - **Ragged / Packed Varlen Prefill**：为了消除变长提示词之间的零填充（Padding）计算浪费，整个批次的 Query/Key/Value 被扁平拼接为连续一维序列，由累积偏移数组 `qo_indptr` 界定请求边界；
   - **Paged KV Cache（[Lecture 03](../lec03-serving-engines/) / [Milestone 2](../milestone2-paged-kv/)）**：为消除物理显存碎片，KV Cache 被切分为固定页大小 $P$（Page Size，如 16、32 或 256 tokens）的离散物理页框，通过间接页表 `kv_indices` 映射到不连续显存；
   - **多级共享前缀树（Radix Tree / SGLang）与多分支并行采样（SpecInfer / Parallel Generation）**：大量请求共享系统提示词、RAG 文档片段或投机验证树祖先节点；若每个请求独立读取同一份物理前缀页，将造成数倍至数十倍 HBM 读带宽浪费；
   - **混合迭代批处理（Chunked Prefill + Decode）**：同一次前向传播中同时混杂 $q > 1$ 的分块预填充请求与 $q = 1$ 的解码请求。若为上述每一种布局、掩码与阶段组合手写独立 CUDA 内核，代码体积与维护成本将发生组合爆炸。
2. **极端变长负载导致的 SM 负载失衡（Wave Quantization & Straggler）**：
   同一在线批次内可能并存 64 tokens 的短问答与 64K tokens 的长文档分析。如果按“每个请求分配固定数量 CTA”的朴素策略调度，短请求对应的 SM 会迅速完工并进入空转等待，少数承担超长 KV 的 SM 成为长尾拖累（Straggler），造成严重的计算浪涌（Wave Quantization）与 P99 尾延迟劣化。
3. **动态批调度与 CUDA Graph 静态图约束的根本冲突**：
   在 Decode 阶段，单步核函数执行耗时极短，Python 解释器调度与 CUDA Kernel Launch 开销占比极高，引擎必须借助 **CUDA Graph** 将全部层的执行固化为单次图重放。然而 CUDA Graph 硬性要求每次重放的 **Grid 维度、Kernel 函数指针与输入缓冲区显存地址完全不变**，这与连续批处理（Continuous Batching）每步动态变化的序列长度、页表数量与 Split-KV 切分方案存在直接冲突。

### 3.2 核心抽象一：统一 Block-Sparse Row（BSR）表达与可组合格式

FlashInfer 最具洞见的系统抽象在于：**Paged KV Cache、Ragged Tensor、因果掩码、滑动窗口、投机解码树掩码乃至多级 Radix Tree 前缀共享，在数学上全部可以统一建模为块稀疏行（Block-Sparse Row, BSR）格式的稀疏注意力矩阵**。

具体映射关系如下：
- 将整个混合批次的 Query 沿行维扁平拼接，以累积前缀和 `qo_indptr`（长度 $B + 1$）切分每个请求的 Query 区间；
- 将 KV 维按物理页大小 $P$ 视作 BSR 矩阵的列块宽度，则 Paged KV 的页表前缀和 `kv_indptr`（长度 $B + 1$）与扁平物理页号数组 `kv_indices`（长度 $\sum_r \text{pages}_r$）**天然就是标准 CSR / BSR 格式的行指针（Row Pointer）与列索引（Column Index）**，辅以 `kv_last_page_len`（长度 $B$）精确界定尾页有效 token 数量；
- **页池物理内存布局权衡（`NHD` vs `HND`）**：FlashInfer 同时原生支持两种 4D 页池布局：
  - `NHD`：`(num_pages, page_size, num_kv_heads, head_dim)`。同一 token 的全部 KV 头在显存中相邻，与现代模型前向线性投影输出形状天然对齐，`append_paged_kv_cache` 写入极度高效（CS349D-MiniEngine 的 `KVMemoryPool` 默认即采用此布局）；
  - `HND`：`(num_pages, num_kv_heads, page_size, head_dim)`。同一 KV 头内连续 `page_size` 个 token 在物理显存上连续排列，便于单头 Tensor Core 执行连续向量化宽加载（如 128-bit `LDG.E.128`）。
- **可组合格式（Composable Formats）与 Cascade Attention**：面对多级共享前缀树（例如：公共系统提示词 $\to$ 租户 RAG 文档 $\to$ 用户私有对话历史），若直接用单一 BSR 描述，所有请求仍会重复读取公共前缀页。FlashInfer 将树状注意力矩阵按共享层级**垂直分解为多个独立的 BSR 子矩阵**（Level 1 共享根节点、Level 2 中间分支、Level $k$ 私有后缀），各层独立执行最适合自身算术强度的内核（共享层打包 Query 走高算术强度矩阵乘，私有层走分页向量/小矩阵扫描），最后通过 Online Softmax 结合律的 **LSE Merge 内核**无损合并。

### 3.3 Cascade Attention 定量带宽与 Roofline 收益模型

设当前解码批次并发量为 $B$，全部请求共享一段长度为 $L_p$ 的公共前缀 KV，各自拥有长度为 $L_s$ 的私有后缀 KV；模型具备 $H_q$ 个查询头、$H_{kv}$ 个 KV 头（GQA 分组比 $G = H_q / H_{kv}$）、头维度 $d$、数据类型字节宽度 $b$（BF16 取 $b = 2$）。

1. **基线方案（独立 Paged Decode）**：
   - 每个请求独立扫描全部 $L_p + L_s$ 个 KV token，单层 HBM 总读取字节数为：
     $$\text{Bytes}_{\text{base}} = 2 B (L_p + L_s) H_{kv} d b$$
   - 每个被读取的 KV 头仅被 $G$ 个查询头复用（计算 $2 G d$ 次乘加，即 $4 G d$ FLOPs，对应读取 $2 d b$ 字节的 K+V），算术强度被死死锁定在极低水平：
     $$\text{AI}_{\text{base}} = \frac{4 G d}{2 d b} = \frac{2 G}{b}$$
     以 Qwen3-4B（$G = 32 / 8 = 4, b = 2$）为例，$\text{AI}_{\text{base}} = 4\text{ FLOPs/Byte}$，远低于 L4（$403$）或 H100（$295$）的脊点，彻底困死在 HBM 带宽墙内。

2. **FlashInfer Cascade 两级分解 + 精确 LSE 归约**：
   - **Level 1（共享前缀打包扫描）**：将 $B$ 个请求的同组 Query 打包为矩阵 $Q_{\text{shared}} \in \mathbb{R}^{(B \cdot G) \times d}$，对共享前缀 $(K_p, V_p)$ **仅从 HBM 读取 1 次**，产出局部输出与统计量 $(O^{(1)}, m^{(1)}, \ell^{(1)})$。该阶段的算术强度被直接放大 $B$ 倍：
     $$\text{AI}_{\text{Level 1}} = \frac{2 B G}{b}$$
     在 $B = 64, G = 4, b = 2$ 时，$\text{AI}_{\text{Level 1}} = 256\text{ FLOPs/Byte}$，将原本极度访存受限的共享前缀扫描成功推进计算受限区！
   - **Level 2（私有后缀独立扫描）**：各请求独立读取各自的私有后缀 $(K_{s,r}, V_{s,r})$，产出 $(O^{(2)}, m^{(2)}, \ell^{(2)})$。
   - **LSE 结合律精确归约**：利用对数和指数结合律零误差合并两级结果：
     $$m = \max\!\left(m^{(1)},\, m^{(2)}\right), \qquad O = \frac{e^{m^{(1)} - m}\ell^{(1)} O^{(1)} + e^{m^{(2)} - m}\ell^{(2)} O^{(2)}}{e^{m^{(1)} - m}\ell^{(1)} + e^{m^{(2)} - m}\ell^{(2)}}$$
   - **总 HBM 读流量缩减倍率**：
     $$\text{Reduction} = \frac{B(L_p + L_s)}{L_p + B L_s}$$
     代入典型长前缀在线服务负载 $B = 64, L_p = 8192, L_s = 512$：
     $$\text{Reduction} = \frac{64 \times (8192 + 512)}{8192 + 64 \times 512} = \frac{557{,}056}{40{,}960} = \mathbf{13.6\times}$$
     共享前缀的 HBM 读取次数从 64 次骤降至 1 次，全批次总 KV 读取流量下降逾一个数量级。

### 3.4 核心抽象二：`plan()` / `run()` 两阶段解耦与持久化负载均衡调度

为了同时解决“变长负载 SM 失衡”与“动态调度破坏 CUDA Graph”两大顽疾，FlashInfer 首创了将**主机端调度规划（`plan()`）与设备端内核执行（`run()`）彻底解耦**的两阶段编程模型：

```text
生产级混合批次输入 (Ragged Queries + Radix Tree 共享前缀 + Paged KV Pool)
  ├─ Req 0: [ 系统提示词 P0 (共享) ] ──▶ [ 私有后缀 S0 ] (长 64K)
  ├─ Req 1: [ 系统提示词 P0 (共享) ] ──▶ [ 私有后缀 S1 ] (长 128)
  └─ Req 2: [ 系统提示词 P0 (共享) ] ──▶ [ 私有后缀 S2 ] (长 256)
                │
                ▼  前向传播开始前，CPU 侧仅执行一次 wrapper.plan(...)（跨全部 L 层摊销）
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 1. BSR 抽象与 Composable Formats 分解：                                 │
  │    - Level 1 (共享前缀 BSR): 打包 B*G 个 Query，仅读 1 次物理前缀页 P0   │
  │    - Level 2 (私有后缀 BSR): 各自经由 kv_indptr/kv_indices 索引私有页    │
  │ 2. Load-Balanced Split-KV 负载均衡装箱：                                │
  │    - 将超长序列 Req 0 沿 KV 维切分为细粒度 Tile 工作单元（Work Units）   │
  │    - 将全部请求工作单元均衡装箱到固定数量的持久化 CTA（Persistent CTAs）  │
  │    - 把调度表、Tile 偏移与 Split-KV 归约索引写入预分配的静态 GPU 缓冲区  │
  └─────────────────────────────────────────────────────────────────────────┘
                │
                ▼  模型全部 L 层依次执行（Eager 模式或已录制的 CUDA Graph Replay 内）
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Layer 0 .. L-1:                                                         │
  │   append_paged_kv_cache(..., kv_layout="NHD")                           │
  │   ──▶ wrapper.run(q_v, (k_pool, v_pool))                                │
  │       ├─ 固定 Grid/Block 维度启动持久化 CTA，从固定地址读取最新调度队列  │
  │       ├─ 各 CTA 循环消费分配到的 Tile，零 Straggler 拖尾                │
  │       └─ 可选轻量 LSE Merge 内核合并跨 CTA Split-KV 或 Cascade 多级输出  │
  └─────────────────────────────────────────────────────────────────────────┘
```

这一设计的两大关键工程收益在于：
- **跨层摊销规划开销**：对于包含 $L = 36$ 层（Qwen3-4B/8B）或 $L = 80$ 层（Llama-3-70B）的 Transformer 模型，所有层共享完全一致的批次拓扑与页表结构；`plan()` 在整个模型前向传播前仅需运行 **1 次**，单次仅耗时数十微秒，均摊到每一层近乎零开销。
- **100% 兼容 CUDA Graph**：当以 `use_cuda_graph=True` 构造 Wrapper 时，所有调度元数据（工作队列偏移、切分后的 `kv_indptr`/`kv_indices`、`qo_tile_indices`、`merge_indptr` 等）均被绑定至构造期预分配的**固定地址静态 GPU 缓冲区**。每次 Decode 迭代中，`wrapper.plan(...)` 在图外执行并将新调度表原地覆写进静态缓冲区；随后图内的 `wrapper.run(...)` 始终以**恒定不变的 Grid 维度、固定核函数指针与固定缓冲区地址**执行重放，彻底消除了动态变长负载与 CUDA Graph 之间的矛盾。

### 3.5 核心抽象三：可定制模板与按需 JIT 编译

现代 LLM 的注意力变体呈正交维度爆炸趋势：GQA 分组比 $G = H_q / H_{kv}$、RoPE 在线融合、ALiBi 线性偏置、Gemma-2 Logit Soft-Capping（$c \cdot \tanh(S / c)$）、Sliding Window 局部滑动窗口、FP8/INT4 KV Cache 在线反量化、DeepSeek MLA（$d_{qk} \ne d_v$）、以及 SpecInfer 任意树形掩码等。如果采用传统静态预编译（Ahead-of-Time, AOT）遍历所有笛卡尔积组合，`.so` 二进制包会膨胀至数 GB 且编译耗时数小时；反之若用运行时 `if/else` 分支判断，又会破坏寄存器分配与指令流水线。

FlashInfer 通过**可组合 CUDA 模板（Composable Attention Templates）+ 按需 JIT 编译**破解这一两难：
- 内核主干暴露标准化的函数子（Functor）注入钩子（例如 `LogitsTransform`、`MaskFunctor`、`Variant` 参数类），开发者仅需编写十余行自定义逻辑即可在不触碰底层 Tensor Core/TMA 分块循环的前提下定制全新注意力变体；
- 运行时根据当前加载模型的确切超参数（`head_dim_qk`, `head_dim_vo`, `dtype`, `mask_mode`, `variant`）按需触发 **Just-In-Time（JIT）编译**并落盘缓存二进制，既实现零分支开销的极致专用性能，又将分发体积压缩至最小。

**MLSys 2025 实测成绩与生态落地**：
- **LLM 服务核心基准**：相比基于编译器的注意力后端，将 Token 间延迟（ITL）降低 **29–69%**；
- **长上下文推理**：相比基线取得 **28–30%** 的端到端延迟缩减；
- **并行生成 / 多分支采样**：借助 Cascade 共享前缀与树形 BSR 取得 **13–17%** 端到端吞吐与延迟加速；
- **生产生态事实标准**：现已作为核心注意力后端深度集成至 **SGLang、vLLM V1 与 MLC-Engine**，并成为 **CS349D-MiniEngine** 的默认注意力引擎。

---

## 4. 选读论文一：FlashAttention-3 — 驾驭 Hopper `sm_90` 异步微架构与 FP8

**选读论文**：Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani，*FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*，NeurIPS 2024，[`arXiv:2407.08608`](https://arxiv.org/abs/2407.08608)。

### 4.1 性能诊断：为何 FA2 在 H100 上仅跑出 35% 峰值算力？

尽管 FlashAttention-2 在 Ampere（A100）上能够达到 70% 左右的理论峰值利用率，将其直接移植至 NVIDIA Hopper（H100 SXM5，`sm_90`，FP16 峰值 ~989 TFLOPS）时，实测算力却徘徊在 ~350 TFLOPS——**硬件利用率骤降至仅 35%**。根因在于 FA2 的**同步编程模型与 Hopper 全新异步微架构特性的严重失配**：

1. **同步加载与计算无法掩盖长延迟**：FA2 沿用 Ampere 时代的同步 Warp 级编程模式（`cp.async` 加载 $\to$ 栅栏等待 $\to$ 同步 `mma` 矩阵乘 $\to$ Softmax），且所有 Warp 承担完全相同的混合职责，数据搬运与算术计算难以实现跨分块深度重叠。
2. **Softmax 期间的 Tensor Core 算力空泡（Bubble）**：注意力内循环交替执行高吞吐的矩阵乘（$QK^\top, PV$）与低吞吐的非矩阵乘操作（依赖特殊功能单元 SFU `MUFU.EX2` 的指数运算、行最大值归约与缩放）。在同步模型下，当线程块执行 Softmax 时，整颗 SM 上庞大的 Tensor Core 阵列彻底空转等待。
3. **Hopper 专有异步原语闲置**：Hopper 引入了硬件级异步张量拷贝单元 **TMA**（Tensor Memory Accelerator，单线程即可发射多维张量异步搬运并自动处理越界填充与 Swizzle 地址变换）以及以 128 线程（4 个 Warp 组成一个 **Warpgroup**）协同执行的异步矩阵乘指令 **WGMMA**（Warpgroup MMA，可直接以共享内存 SMEM 作为操作数而无需先经寄存器中转）。FA2 未能释放 TMA 与 WGMMA 的异步并行潜力。

### 4.2 三大核心优化技术

#### (1) Producer-Consumer Warp 专业化与动态寄存器重分配

FlashAttention-3 打破“所有线程执行相同代码路径”的传统 SPMD 范式，在单个线程块（CTA）内部实施 **Warp 专业化**（Warp Specialization）：

- **Producer Warpgroup（生产者，通常仅需 1 个 Warp 或 1 个 Warpgroup）**：专门负责坐标计算与发射异步 **TMA** 加载指令，将后续 $K_j, V_j$ 分块持续预取至共享内存（SMEM）的**多级环形缓冲区**（Circular Buffer / Multi-Stage Pipeline），并通过硬件异步事务屏障（`mbarrier`）向消费者发出数据就绪信号。
- **Consumer Warpgroups（消费者，通常为 2 个 Warpgroup，共 256 线程）**：专门等待 `mbarrier` 就绪，随后直接从 SMEM 异步发射 `WGMMA` 指令执行 $Q_i K_j^\top$ 与 $\tilde{P}_{ij} V_j$，并完成 Online Softmax 累加。
- **动态寄存器让渡（`setmaxnreg`）**：Hopper 允许在核函数运行期通过 PTX 指令 `setmaxnreg.dec` / `setmaxnreg.inc` 动态调整不同 Warpgroup 的寄存器上限。由于 Producer 仅发射 TMA 描述符几乎不耗寄存器，FA3 将其寄存器配额压缩至最低（如每线程 24–40 个寄存器），把释放出的海量寄存器文件全额让渡给 Consumer（提升至每线程 232–240 个寄存器），从而在不发生寄存器溢出（Register Spilling）的前提下支撑更大的分块尺寸与更深的异步流水线。

#### (2) Inter-Warpgroup Ping-Pong 交错与 Intra-Warpgroup WGMMA-Softmax 流水线

为彻底消除 Softmax 期间的 Tensor Core 空泡，FA3 构造了**两级细粒度重叠调度**：

1. **跨 Warpgroup 乒乓交错（Inter-Warpgroup Ping-Pong）**：在同一 CTA 内部署两个独立的 Consumer Warpgroup（`WG0` 与 `WG1`），分别处理相邻的两个 Query 块 $Q_{i_0}$ 与 $Q_{i_1}$。借助 Hopper 轻量级命名屏障（Named Barriers，`bar.sync` / `bar.arrive`），强迫两者以半周期错相交替独占硬件资源：
   - 当 `WG0` 霸占 **Tensor Core** 连续发射 $Q_{i_0} K_j^\top$ 与 $P_{i_0} V_j$ 的 `WGMMA` 时，`WG1` 正处于 **SFU / 标量执行单元** 上计算前一分块的在线 `exp2`、行最大值与重缩放；
   - 下一相位角色瞬间互换：`WG1` 接管 Tensor Core 突击计算，`WG0` 退居 SFU 执行 Softmax。
2. **Warpgroup 内部重叠（Intra-Warpgroup 2-Stage Pipeline）**：在单个 Consumer 内部进一步错开 $QK^\top$（记作 `GEMM0`）、Softmax 与 $PV$（记作 `GEMM1`）的依赖链——在等待当前分块 $j$ 的 `GEMM0`（计算 $S_j$）的同时，并行推进上一分块 $j-1$ 的 `GEMM1`（累加 $P_{j-1} V_{j-1}$）或下一段 Softmax，以略微增加寄存器缓冲为代价进一步填满 Tensor Core 发射缝隙。

```text
[FA3 · Hopper sm_90：Producer TMA + 双 Consumer Warpgroup Ping-Pong 流水线]

Producer WG  (低寄存器) : [ TMA Load K0,V0 ] ─▶ [ TMA Load K1,V1 ] ─▶ [ TMA Load K2,V2 ] ─▶ [ TMA Load K3,V3 ]
                                │ mbarrier            │ mbarrier            │ mbarrier
Consumer WG0 (高寄存器) :       └─▶ [ WGMMA Q0K0 / P0V0 ] [ SFU Softmax ] [ WGMMA Q0K2 / P0V2 ] [ SFU Softmax ]
Consumer WG1 (高寄存器) :                [ SFU Softmax ] [ WGMMA Q1K1 / P1V1 ] [ SFU Softmax ] [ WGMMA Q1K3 / P1V3 ]
                                                          ▲ 命名屏障错相交错：TC 持续满载，彻底掩盖 50% SFU 延迟
```

#### (3) FP8（E4M3）块量化与非相干处理（Hadamard 变换）

Hopper 的 **FP8（E4M3）** Tensor Core 理论峰值高达 ~1,979 TFLOPS（FP16 的 2 倍），但将注意力直接降精度至 FP8 会面临严峻的数值崩溃风险：E4M3 仅有 **1 位符号、4 位指数与 3 位尾数**，最大可表示正数仅为 $448$，动态范围极窄；而真实 LLM 的 $Q, K, V$ 激活普遍存在剧烈的通道级离群值（Channel Outliers），若执行简单的全局张量量化（Per-Tensor Quantization），单个极大离群值就会把全局缩放因子拉大数倍，导致绝大多数正常元素的有效精度彻底归零（量化下溢）。

FA3 联合采用两项机制攻克 FP8 精度壁垒：

1. **分块量化（Block Quantization）**：天然契合 FlashAttention 的片上分块边界，为每一个 $(B_r \times d)$ 或 $(B_c \times d)$ 局部子块计算独立的局部缩放因子（Scale），将量化误差严格局域化在单块之内，同时避免了跨块全局归约开销。
2. **非相干处理（Incoherent Processing / Fast Walsh-Hadamard Transform）**：在量化为 FP8 之前，先对 $Q, K$ 右乘同一个随机正交矩阵 $H \in \mathbb{R}^{d \times d}$（工程上采用 $O(d \log d)$ 的随机对角符号翻转矩阵 $D \in \{\pm 1\}^{d \times d}$ 乘以规范 Walsh-Hadamard 矩阵 $H_{\text{WHT}}$，严格满足 $H H^\top = I$）：

$$Q' = Q H, \qquad K' = K H \implies Q' K'^\top = Q \left(H H^\top\right) K^\top = Q K^\top$$

正交不变性保证了旋转后的注意力点积在数学上**零失真**；而在数值分布上，Hadamard 变换将集中在少数特征维度上的尖锐离群能量均匀打散至全部 $d$ 个坐标轴（大幅降低张量的相干度 $\mu = \max_{i,j} |X_{ij}| / (\|X\|_F / \sqrt{Nd})$），使块内元素近似服从各向同性高斯分布，从而极大压低 FP8 量化截断误差。在硬件执行细节上，FA3 还妥善处理了 Hopper FP8 `wgmma` 要求 $V$ 矩阵采用特定转置内存布局（`V` 在 TMA 加载或片上经 `LDSM`/转置对齐）的微架构约束。

### 4.3 H100 SXM5 实测性能

在 NVIDIA H100 SXM5（FP16 峰值 ~989 TFLOPS，FP8 峰值 ~1,979 TFLOPS）上，FlashAttention-3 实现了全面跃升：
- **FP16 前向**：相比 FlashAttention-2 实现 **1.5–2.0×** 实测加速，峰值算力高达 **740 TFLOPS（达到硬件理论峰值的 75% 利用率）**；
- **FP8 前向**：实测算力逼近 **1.2 PFLOPS（1,200 TFLOPS）**；
- **数值保真度**：结合分块量化与 Hadamard 非相干处理，FP8 FlashAttention-3 的均方根数值误差相比标准 FP8 基线注意力**降低了 2.6×**。

---

## 5. 选读论文二：FlashAttention-4 — 破解 Blackwell 非对称硬件缩放

**选读论文**：Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar，*FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling*，March 2026，[`arXiv:2603.05451`](https://arxiv.org/abs/2603.05451)。

### 5.1 Blackwell（`sm_100`）核心危机：非对称硬件缩放与 $\rho_{\text{SFU/TC}}$ 定量推导

当 GPU 集群从 Hopper（H100）跨代升级至 **NVIDIA Blackwell（B200 / GB200，`sm_100`）** 时，微架构演进首次呈现出剧烈的**非对称硬件缩放**（Asymmetric Hardware Scaling）：
- **BF16/FP16 Tensor Core 算力翻倍**：单 SM 的 Tensor Core 吞吐从 Hopper 的 `4,096 FLOPs/cycle` 翻倍跃升至 Blackwell 的 `8,192 FLOPs/cycle`（B200 整卡 BF16 稠密峰值达到约 **2.25 PFLOPS**）；
- **非矩阵单元增长停滞**：然而，负责执行 Softmax 指数指令的特殊功能单元 **SFU**（`MUFU.EX2`，每 SM 仍停留在约 `16 ops/cycle`）、共享内存（SMEM）带宽以及通用标量 ALU 吞吐并未随 Tensor Core 翻倍，甚至基本保持不变。

这一微架构比例突变直接击穿了 FlashAttention-3 的核心前提。考察前向传播单个注意力分块 $(B_r, B_c, d)$ 的内循环周期开销：
- **Tensor Core 工作量**：两次矩阵乘 $S_{ij} = Q_i K_j^\top$（$2 B_r B_c d$ FLOPs）与 $\tilde{O}_i \mathrel{+}= \tilde{P}_{ij} V_j$（$2 B_r B_c d$ FLOPs），合计 **$4 B_r B_c d$ FLOPs**；
- **SFU 工作量**：对分块 $S_{ij}$ 中全部 $B_r B_c$ 个元素计算硬件指数指令 `MUFU.EX2`（利用 $e^x = 2^{x \log_2 e}$），至少需要 **$B_r B_c$ 次 SFU 操作**（尚未计入行 `max` 规约、缩放与累加器重缩放）。

设单 SM 的 BF16 Tensor Core 吞吐为 $T_{\text{TC}}$（FLOPs/cycle/SM），SFU `exp2` 吞吐为 $T_{\text{SFU}}$（ops/cycle/SM），则理想执行周期分别为：

$$t_{\text{TC}} = \frac{4 B_r B_c d}{T_{\text{TC}}}, \qquad t_{\text{SFU}} = \frac{B_r B_c}{T_{\text{SFU}}}$$

定义 **SFU-to-TC 周期瓶颈比** $\rho_{\text{SFU/TC}}$（注意分块尺寸 $B_r B_c$ 在分子分母中精确消去，该无量纲比值完全由硬件微架构比例与注意力头维度 $d$ 决定）：

$$\rho_{\text{SFU/TC}} = \frac{t_{\text{SFU}}}{t_{\text{TC}}} = \frac{T_{\text{TC}}}{4 d \cdot T_{\text{SFU}}}$$

代入 H100（$T_{\text{TC}} = 4096, T_{\text{SFU}} = 16$）与 B200（$T_{\text{TC}} = 8192, T_{\text{SFU}} = 16$）的硬件参数进行对照：

| GPU 微架构与头维度 | $T_{\text{TC}}$（FLOPs/cycle/SM） | $T_{\text{SFU}}$（ops/cycle/SM） | 周期瓶颈比 $\rho_{\text{SFU/TC}}$ | 纯硬件 SFU 下片上主导瓶颈判定 |
| :--- | :--- | :--- | :--- | :--- |
| **Hopper H100**（$d = 128$） | $4096$ | $16$ | **$0.50$** | **Tensor Core 主导**：SFU 仅占 TC 窗口的 50%，FA3 双 WG Ping-Pong 可彻底隐藏 |
| **Blackwell B200**（$d = 128$） | $8192$ | $16$ | **$1.00$** | **临界饱和**：纯 `exp2` 已 100% 填满 TC 窗口，无余量留给归约、缩放与发射气泡 |
| **Blackwell B200**（$d = 64$） | $8192$ | $16$ | **$2.00$** | **SFU 严重反超**：硬件 SFU 耗时为 TC 的 2 倍，TC 理论利用率被硬腰斩至 $\le 50\%$ |

结论极为震撼：**在 Blackwell 上，制约注意力吞吐的第一瓶颈已不再是片外 HBM 带宽，也不再是 TMA 加载延迟，而是片上 SFU `exp2` 指数计算与 SMEM 带宽争用！**

### 5.2 四大算法-微架构协同创新

为化解 Blackwell 的非对称硬件缩放危机，FlashAttention-4 从指令流水线、数值算法、片上存储体系与编译工程四个维度进行了彻底重构：

#### (1) 全异步 `tcgen05`（UMMA）流水线与超大 Tile 尺寸

Blackwell 引入第五代 Tensor Core 指令 **`tcgen05.mma`**（又称 **UMMA**，Unified MMA）。与 Hopper 强制由整个 128 线程 Warpgroup 协同发射且易产生同步停顿的 `wgmma` 不同，`tcgen05` 仅需**单线程**（Single-Thread Issue）即可异步发射矩阵乘指令，并由硬件专用张量引擎状态机全权驱动执行与屏障同步。FA4 据此重构了更深的全异步多级流水线，配合片上专用存储容量提升显著放大分块尺寸（Tile Size），有效摊销指令发射与控制流开销。

#### (2) 软件仿真 FMA 多项式 `exp2` 与条件 Softmax 重缩放

既然硬件 SFU 流水线已被彻底打满，而同一 SM 内的通用 **FP32 FMA（融合乘加，CUDA Core）** 单元在注意力计算期间存在大量空闲算力周期，FA4 引入了两项精妙的算术负载均衡与减负算法：

1. **软件仿真多项式 `exp2`（FMA Offloading）**：
   利用换底恒等式 $e^{x / \sqrt{d}} = 2^{x \cdot (\log_2 e / \sqrt{d})}$，令缩放后的指数输入为 $y = x \cdot \frac{\log_2 e}{\sqrt{d}}$，将其拆解为整数部分 $n = \lfloor y \rfloor$ 与小数部分 $f = y - n \in [0, 1)$：
   - 对光滑区间 $[0, 1)$ 上的 $2^f$，在空闲的 **FP32 FMA 单元**上采用 3 阶（或 4 阶）极小极大（Minimax）多项式进行霍纳法则（Horner's Method）逼近：
     $$2^f \approx p(f) = c_0 + f\bigl(c_1 + f(c_2 + c_3 f)\bigr)$$
     仅需 3 条低延迟 `FFMA` 指令即可达到满足注意力 Softmax 精度要求的极小误差；
   - 对整数幂 $2^n$，直接利用 IEEE-754 单精度浮点数格式，将整数 $n$ 左移 23 位并加上指数偏置（或直接与 $p(f)$ 的指数域叠加），通过纯整数/位操作零乘法重构出 $2^y = 2^n \cdot 2^f$。
   通过将一定比例 $\beta$ 的 `exp2` 元素分流至 FP32 FMA 路径、剩余 $(1 - \beta)$ 保留在硬件 SFU 路径，双路硬件单元并发执行，彻底打通了 `MUFU.EX2` 拥塞瓶颈。

2. **条件 Softmax 重缩放（Conditional Rescaling）**：
   在标准 Online Softmax 中，每载入一个新的 $(K_j, V_j)$ 分块，无论新分块的局部最大值 $m_{ij}$ 是否显著超过历史最大值 $m_i^{\text{old}}$，都会无条件更新 $m_i^{\text{new}}$ 并对整个 $B_r \times d$ 累加器 $O_i$ 执行昂贵的逐元素乘法重缩放 $O_i \leftarrow e^{m_i^{\text{old}} - m_i^{\text{new}}} O_i$，消耗大量 FMA 周期与 TMEM/寄存器带宽。
   FA4 观察到在真实注意力分数分布中，连续分块之间的行最大值大多仅出现微小波动或不再增大：设置一个小常数容忍阈值 $\tau > 0$（例如数个单位的对数阈值），**仅当 $m_{ij} - m_i^{\text{old}} > \tau$ 时才更新基准最大值并触发对累加器 $O_i$ 的重缩放**；否则保持基准 $m_i^{\text{old}}$ 不变，直接以 $\exp(S_{ij} - m_i^{\text{old}})$ 累加（由于此时 $S_{ij} - m_i^{\text{old}} \le \tau$ 严格有界，指数绝对不会上溢！）。这一优化在保证严格数值精度边界的前提下，大幅削减了非矩阵乘的重缩放指令数量与 TMEM 读写流量。

#### (3) Blackwell 256 KB TMEM 累加器常驻与协同 2-CTA MMA 模式

Blackwell 为每个 SM 新增了独立的 **256 KB 片上专用张量存储器 TMEM**（Tensor Memory），专供 `tcgen05` 直接读写矩阵乘累加器：
- **TMEM 累加器常驻**：FA4 将中间分数块 $S_{ij}$ 与输出累加块 $O_i$ 直接常驻于 TMEM 中，既彻底解放了高度紧缺的通用寄存器文件（Register File），又大幅缓解了原本必须经由 SMEM 中转导致的共享内存带宽争用。
- **协同 2-CTA MMA（2-CTA Cooperative Mode）**：Blackwell 允许同一个 Thread Block Cluster 内相邻的两个 CTA 协同执行单条 `tcgen05` 指令，物理共享加载自各自 SMEM 的操作数分块——即每个 CTA 仅需搬运并缓存一半的 $K/V$（或 $Q$）分块即可完成全尺寸矩阵乘。在**注意力反向传播**中，传统单 CTA 实现存在多个线程块并发向同一全局地址累加 $dQ$ 引发的剧烈 HBM `atomicAdd` 竞争；利用 2-CTA 协同模式与 Cluster 内跨 CTA 归约，FA4 同时削减了一半 SMEM 搬运流量并显著压低了反向全局显存原子加冲突。

```text
[FA4 · Blackwell sm_100：UMMA + TMEM + FMA 仿真 exp2 + 2-CTA 协同流水线]

TMA Producer             : [ Async TMA -> SMEM (更大 Tile，2-CTA 分摊一半流量) ]
Single-Thread UMMA       : [ tcgen05 QK^T -> TMEM ] ──▶ [ tcgen05 PV -> TMEM (异步单线程发射，TC 全满载) ]
Softmax / Rescale 双路   : ├─ 硬件 SFU (MUFU.EX2)   : 处理 (1-β) 比例的 exp2
                           ├─ FP32 FMA 多项式仿真   : 处理 β 比例的 exp2 (3 阶 Horner FFMA + IEEE-754 指数位加)
                           └─ 条件重缩放            : 仅当 m_ij - m_old > τ 时才触发 TMEM 中 O_i 的重缩放
Backward (2-CTA Cluster) : [ CTA_0 + CTA_1 协同 tcgen05 ] ──▶ SMEM 带宽压力减半 & 显著缓解 dQ atomicAdd 竞争
```

#### (4) 基于纯 Python CuTe-DSL 的底层内核工程化

FlashAttention-1/2/3 重度依赖复杂的 C++ / CUTLASS 模板元编程，每次修改流水线排布或增加头维度组合，编译整套内核往往耗时数十分钟且报错信息晦涩难调。FlashAttention-4 彻底摒弃了笨重的 C++ 模板实例化路径，**完全使用嵌入 Python 的 CuTe-DSL（Domain-Specific Language）编写**：在保持对 `tcgen05`、TMEM、TMA、布局代数（CuTe Layout Algebra）与底层寄存器排布的完全表达能力与指令级控制力的同时，将内核编译时间缩短了 **20–30×**，极大加速了面向 Blackwell 硬件的算法-微架构协同迭代。

### 5.3 B200 实测性能

在 **NVIDIA B200（`sm_100`，BF16）** GPU 上，FlashAttention-4 取得如下突破性成绩：
- **峰值实测算力**：BF16 注意力算力最高达到 **1,613 TFLOPS（达到 B200 理论峰值的 71% 利用率）**；
- **横向库对比**：相比高度调优的官方闭源库 **cuDNN 9.13 提速高达 1.3×**，相比编译器生成的 **Triton 注意力内核提速高达 2.7×**；
- **编译工程效率**：Python CuTe-DSL 相比传统 C++ 模板工程实现 **20–30×** 编译加速。

---

## 6. CS349D-MiniEngine Milestone 2 生产级源码直连剖析

在课程官方代码库 `upstream-miniengine` 中，[Milestone 2（Paged KV Cache + Compile/Graph Acceleration）](../milestone2-paged-kv/) 直接把 FlashInfer 与 `flash_attn` 落地到了真实的 Qwen3 推理引擎中。下面逐模块剖析关键源码与工程不变量。

### 6.1 `KVMemoryPool` 物理页布局与 `SCRATCH_PAGE = 0` 不变量

打开 `miniengine/kv_memory_pool.py`，静态页池在启动时依据 `--mem-fraction-static`（默认 `0.85`）一次性预分配全部 Transformer 层的 K/V 物理页张量，**彻底消除运行期 `torch.cat` 动态显存分配与碎片**：

```python
# miniengine/kv_memory_pool.py (核心布局与保留页定义)
class KVMemoryPool:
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
        ...
        shape = (num_pages, page_size, num_kv_heads, head_dim)
        self.k_caches = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
        ]
        self.v_caches = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
        ]
        # Free list: every page except the reserved scratch page.
        self._free: list[int] = list(range(1, num_pages))
```

这里的设计包含两项高度精妙的内核协同考量：
1. **页优先 `NHD` 形状 `(num_pages, page_size, num_kv_heads, head_dim)`**：同时兼容 `flashinfer`（`kv_layout="NHD"`）与 `flash_attn_varlen_func` 的 `block_table` 形状契约，在算子边界实现**零 reshape、零 transpose**；同时通过 `view(-1, num_kv_heads, head_dim)` 即可把前两维展平为全局连续槽位空间，供 `slot_mapping` 直接执行 `index_copy_`。
2. **保留物理页 `SCRATCH_PAGE = 0`**：永远不分配给任何真实用户请求，专门作为 CUDA Graph 批量桶不足时的**填充吸收页**（Padding Sink），确保冗余槽位执行 K/V 散列写入时绝不会踩坏真实请求的 KV 状态。

### 6.2 双注意力后端对比：`flashinfer` vs `flash_attn`

在 `miniengine/__main__.py` 与 `miniengine/model.py` 中，引擎默认采用 `--attention-backend flashinfer`（同时支持回退对比 `flash_attn`）：

| 对比维度 | `flashinfer`（默认后端） | `flash_attn`（`flash_attn_varlen_func`） |
| :--- | :--- | :--- |
| **Page Size 约束** | **支持任意页大小**（含 `16, 32, 64, 256` 等小页，尾部碎片极低） | 标准 `flash-attn 2.x` 构建通常硬性要求 **`page_size % 256 == 0`** |
| **KV 写入方式** | 专用融合核 `flashinfer.append_paged_kv_cache(..., kv_layout="NHD")` | PyTorch `index_copy_(0, slot_mapping, k_v)` 两次独立调用 |
| **Decode 内核特性** | 专用 Tensor Core 分页解码核 + Split-KV 持久化负载均衡 | 复用变长 Prefill 内核（`max_seqlen_q=1`） |
| **CUDA Graph 契约** | 每批大小桶构造 `use_cuda_graph=True` Wrapper；图外 `plan()` 写静态缓冲，图内 `run()` 重放 | `max_seqlen_k` 固定为 `max_position`；每步原地拷贝 `cu`/`block_table`/`slot_mapping` |

打开 `miniengine/model.py`，跨全部 36 层共享的上下文对象 `FlashInferContext` 与 `Attention.forward` 的分页调度路径极为凝练：

```python
# miniengine/model.py (Lines 34-52)
@dataclass
class FlashInferContext:
    wrapper: Any  # flashinfer Batch{Prefill,Decode}WithPagedKVCacheWrapper
    # append_paged_kv_cache args — same for every layer in this forward
    batch_indices: torch.Tensor     # (T,) int32  — request idx per token
    positions: torch.Tensor         # (T,) int32  — slot offset within request
    kv_indptr: torch.Tensor         # (B+1,) int32 — page-table prefix sums
    kv_indices: torch.Tensor        # (total_pages,) int32 — flat page list
    kv_last_page_len: torch.Tensor  # (B,) int32 — fill of last page
```

```python
# miniengine/model.py (Lines 323-375, Attention.forward 分页核心路径)
        if kv_pool is not None:
            T = seq_len
            q_v = q[0].transpose(0, 1).contiguous()
            k_v = k[0].transpose(0, 1).contiguous()
            v_v = v[0].transpose(0, 1).contiguous()
            k_pool, v_pool = kv_pool

            if fi_ctx is not None:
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
                from flash_attn import flash_attn_varlen_func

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
```

### 6.3 共享 Workspace 初始化与 Eager `plan()` 构建流程

在 `miniengine/engine.py` 中，引擎初始化时仅预分配一块共享工作区（默认 `--flashinfer-workspace-mb 128`，即 128 MB `uint8` 显存），供 Prefill Wrapper 与 Decode Wrapper 共同复用：

```python
# miniengine/engine.py (Lines 179-198)
            if attention_backend == "flashinfer":
                import flashinfer

                self._fi_workspace = torch.empty(
                    flashinfer_workspace_mb * 1024 * 1024,
                    dtype=torch.uint8,
                    device=device,
                )
                self._fi_prefill_wrapper = (
                    flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                        self._fi_workspace, kv_layout="NHD"
                    )
                )
                self._fi_decode_wrapper = (
                    flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                        self._fi_workspace, kv_layout="NHD"
                    )
                )
```

在 Eager 模式的 Packed Varlen Prefill（`_fi_kwargs_prefill`）与 Decode（`_fi_kwargs_decode`）中，每次前向传播前构造 BSR 索引并在 36 层循环外部**仅调用 1 次 `plan()`**：

```python
# miniengine/engine.py (Lines 586-647, Packed Prefill 的 BSR 元数据构造与 plan)
    def _fi_kwargs_prefill(
        self, states: list[_PagedState], seq_lens: list[int]
    ) -> dict:
        assert self._fi_prefill_wrapper is not None
        ps = self.page_size

        batch_indices = torch.tensor(
            [b for b, n in enumerate(seq_lens) for _ in range(n)],
            dtype=torch.int32,
            device=self.device,
        )
        positions = torch.tensor(
            [p for n in seq_lens for p in range(n)],
            dtype=torch.int32,
            device=self.device,
        )

        page_counts = [len(s.page_table) for s in states]
        kv_indptr = _to_int32_cumsum(page_counts, self.device)
        kv_indices = torch.tensor(
            [p for s in states for p in s.page_table],
            dtype=torch.int32,
            device=self.device,
        )
        kv_last_page_len = torch.tensor(
            [((n - 1) % ps) + 1 if n > 0 else 0 for n in seq_lens],
            dtype=torch.int32,
            device=self.device,
        )
        qo_indptr = _to_int32_cumsum(seq_lens, self.device)

        self._fi_prefill_wrapper.plan(
            qo_indptr=qo_indptr,
            paged_kv_indptr=kv_indptr,
            paged_kv_indices=kv_indices,
            paged_kv_last_page_len=kv_last_page_len,
            num_qo_heads=self._num_qo_heads,
            num_kv_heads=self._num_kv_heads,
            head_dim_qk=self._head_dim,
            page_size=ps,
            causal=True,
            q_data_type=self.dtype,
        )

        return dict(
            fi_ctx=FlashInferContext(
                wrapper=self._fi_prefill_wrapper,
                batch_indices=batch_indices,
                positions=positions,
                kv_indptr=kv_indptr,
                kv_indices=kv_indices,
                kv_last_page_len=kv_last_page_len,
            )
        )
```

注意在 `_fi_kwargs_decode` 中，新生成的解码 token 会在当前前向内被写入物理页并立即参与注意力计算，因此 `new_lens = [s.cache_seq_len + 1 for s in states]`，对应的尾页有效长度计算为 `((n - 1) % ps) + 1`，而 `positions` 为 `[s.cache_seq_len for s in states]`（即 0-indexed 的新写入偏移槽位）。

### 6.4 CUDA Graph 捕获与重放：图外 `plan()` 与防数据竞争的 Scratch 偏移

在 `engine.py` 的 `CudaGraphRunner` 中，当启用 `--cuda-graph`（默认批大小桶 `1, 2, 4, 8, 16, 32`）时，引擎为每个桶 `bs` 预分配地址恒定的 `int32` 元数据缓冲，并构造开启 `use_cuda_graph=True` 的专用 Decode Wrapper：

```python
# miniengine/engine.py (Lines 237-257, 静态缓冲与图专用 Wrapper 绑定)
                for bs in cuda_graph_batch_sizes:
                    bufs = dict(
                        batch_indices=torch.arange(
                            bs, dtype=torch.int32, device=device
                        ),
                        positions=_i32(bs),
                        kv_indptr=_i32(bs + 1),
                        kv_indices=_i32(bs * cuda_graph_max_pages),
                        kv_last_page_len=_i32(bs),
                    )
                    self._fi_graph_buffers[bs] = bufs
                    self._fi_graph_wrappers[bs] = (
                        flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                            self._fi_workspace,
                            kv_layout="NHD",
                            use_cuda_graph=True,
                            paged_kv_indptr_buffer=bufs["kv_indptr"],
                            paged_kv_indices_buffer=bufs["kv_indices"],
                            paged_kv_last_page_len_buffer=bufs["kv_last_page_len"],
                        )
                    )
```

捕获期（`_capture_flashinfer`）与运行期重放（`_run_flashinfer`）完整呈现了 FlashInfer 与 CUDA Graph 协作的核心不变量：

```python
# miniengine/engine.py (Lines 923-994 & 1062-1129 节选核心逻辑)
    def _capture_flashinfer(self, bs: int) -> None:
        d, e = self.device, self.engine
        bufs = e._fi_graph_buffers[bs]
        wrapper = e._fi_graph_wrappers[bs]
        page_size, max_pages = self.page_size, self.max_pages

        ids = torch.zeros(1, bs, dtype=torch.long, device=d)
        pos = torch.zeros(1, bs, dtype=torch.long, device=d)

        # 最坏情况捕获调度：每个槽位持有 max_pages 个 scratch 页；
        # 重放期即便总页数更小，use_cuda_graph=True 保证内核启动形状恒定不变
        bufs["kv_indptr"].copy_(
            torch.arange(0, (bs + 1) * max_pages, max_pages, dtype=torch.int32, device=d)
        )
        bufs["kv_indices"].fill_(self.scratch)
        bufs["kv_last_page_len"].fill_(page_size)
        # 关键防竞争不变量：各填充槽位必须映射到 scratch 页内的互异偏移位置！
        bufs["positions"].copy_(torch.arange(bs, dtype=torch.int32, device=d))

        # plan() 必须在图外执行
        wrapper.plan(
            indptr=bufs["kv_indptr"],
            indices=bufs["kv_indices"],
            last_page_len=bufs["kv_last_page_len"],
            num_qo_heads=e._num_qo_heads,
            num_kv_heads=e._num_kv_heads,
            head_dim=e._head_dim,
            page_size=page_size,
            q_data_type=e.dtype,
        )

        fi_ctx = FlashInferContext(
            wrapper=wrapper,
            batch_indices=bufs["batch_indices"],
            positions=bufs["positions"],
            kv_indptr=bufs["kv_indptr"],
            kv_indices=bufs["kv_indices"],
            kv_last_page_len=bufs["kv_last_page_len"],
        )
        kwargs = dict(kv_pool_caches=e._kv_pool_caches, fi_ctx=fi_ctx)

        for _ in range(3):  # Warmup 消除延迟初始化与 torch.compile 首次编译开销
            with torch.inference_mode():
                _ = e.model(ids, pos, **kwargs)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._mempool):
            with torch.inference_mode():
                logits, _ = e.model(ids, pos, **kwargs)
        self.graphs[bs] = dict(
            graph=graph, input_ids=ids, position_ids=pos,
            bufs=bufs, wrapper=wrapper, logits=logits,
        )

    def _run_flashinfer(
        self, requests: list[Request], states: list[_PagedState], B: int, bs: int
    ) -> torch.Tensor:
        g = self.graphs[bs]
        d, e, bufs, wrapper, page_size = self.device, self.engine, g["bufs"], g["wrapper"], self.page_size

        page_counts = [e.pool.pages_needed(s.cache_seq_len + 1) for s in states]
        last_lens = [((s.cache_seq_len) % page_size) + 1 for s in states]
        n_pad = bs - B
        cum = [0]
        for pc in page_counts:
            cum.append(cum[-1] + pc)
        for _ in range(n_pad):
            cum.append(cum[-1] + 1)
        n_total = cum[-1]

        indices: list[int] = []
        for s, pc in zip(states, page_counts):
            indices.extend(s.page_table[:pc])
        indices.extend([self.scratch] * n_pad)

        positions = [s.cache_seq_len for s in states]
        positions.extend(range(n_pad))  # 互异 scratch 槽位，避免写写数据竞争
        last_full = last_lens + [1] * n_pad

        # 1. 原地覆写稳定地址缓冲区（禁止重新分配张量）
        bufs["kv_indptr"].copy_(torch.tensor(cum, dtype=torch.int32, device=d))
        bufs["kv_indices"][:n_total].copy_(torch.tensor(indices, dtype=torch.int32, device=d))
        bufs["kv_last_page_len"].copy_(torch.tensor(last_full, dtype=torch.int32, device=d))
        bufs["positions"].copy_(torch.tensor(positions, dtype=torch.int32, device=d))

        # 2. 图外刷新 FlashInfer 内部持久化调度元数据
        wrapper.plan(
            indptr=bufs["kv_indptr"],
            indices=bufs["kv_indices"][:n_total],
            last_page_len=bufs["kv_last_page_len"],
            num_qo_heads=e._num_qo_heads,
            num_kv_heads=e._num_kv_heads,
            head_dim=e._head_dim,
            page_size=page_size,
            q_data_type=e.dtype,
        )

        # 3. 拷贝本步输入 token 与位置，单次重放完整 36 层计算图
        g["input_ids"][0, :B].copy_(_to_long([r.output_ids[-1] for r in requests], d))
        g["position_ids"][0, :B].copy_(_to_long([s.cache_seq_len for s in states], d))
        if bs > B:
            g["input_ids"][0, B:].zero_()
            g["position_ids"][0, B:].zero_()

        g["graph"].replay()
        return g["logits"][0, :B]
```

**Milestone 2 官方基准启动命令与 NVIDIA L4（`Qwen/Qwen3-8B`）验收指标**：

```bash
# 1. Milestone 1 基线（动态 torch.cat 批处理）
python -m miniengine --model Qwen/Qwen3-8B --mode batched

# 2. Milestone 2：预分配 Paged KV 池 + FlashInfer + 局部 torch.compile（目标：较 batched >= 2x，compile 再提 >= 10%）
python -m miniengine --model Qwen/Qwen3-8B \
    --mode paged --mem-fraction-static 0.85 \
    --page-size 32 --torch-compile

# 3. Extra Credit：叠加静态 CUDA Graph 解码图（目标：较 paged + torch.compile 再提 >= 20%）
python -m miniengine --model Qwen/Qwen3-8B \
    --mode paged --mem-fraction-static 0.85 \
    --page-size 32 --torch-compile \
    --cuda-graph --cuda-graph-batch-sizes 1,2,4,8,16,32
```

注意在 `engine.py` 中，`--torch-compile` 刻意**仅编译每层的 `mlp`、`input_layernorm`、`post_attention_layernorm`、`q_norm` 与 `k_norm`**（`dynamic=True`），而不对整模型或包含外部自定义 CUDA 扩展的 `Attention` 外层强行全图编译——既稳定消除小算子发射开销（实测提升 $\ge 10\%$），又完全避免了动态形状与自定义 FlashInfer 算子引发的 Graph Break 与重编译震荡。

---

## 7. CS349D 研讨班批判性讨论、跨章节联动与定量推演

### 7.1 课堂批判性讨论与跨章节系统联动

1. **硬件瓶颈迁徙对未来算法设计的启示**：回顾四代内核可以发现一条清晰的硬件规律——每当矩阵乘算力（Tensor Core）的缩放速度超越片外 HBM 带宽或片上 SFU/SMEM 时，过去看似“微不足道”的非矩阵乘操作就会瞬间演化为新的系统主瓶颈。在 Ampere 上，人们消除了 $O(N^2)$ HBM 物化；在 Hopper 上，人们通过异步专业化消除了同步空泡；在 Blackwell 上，Softmax 里的 `exp2` 本身反超 Tensor Core 成为主导耗时。这一规律直接解释了为什么下一代模型架构（见 [Lecture 11：混合 LLM 与 DeepSeek-V3.2](../lec11-hybrid-llms/)）正在同时从架构层面重构注意力：通过低秩压缩（MLA）、细粒度稀疏索引（DSA）或引入线性状态空间层（Mamba/SSM）直接减少注意力算子的内存与指数运算总量。
2. **Page Size 与内存布局的工程权衡**：Milestone 2 报告专门要求对比两组 `--page-size`（如 16 与 128）。页尺寸越小，每条序列尾部的内部碎片（平均浪费 $(P - 1)/2$ tokens 的 KV 显存）越少，且 [Lecture 03](../lec03-serving-engines/) 与 [Milestone 3](../milestone3-chunked-radix/) 的 Radix 前缀缓存命中粒度越细；但页尺寸过小会拉长 `kv_indices` 页表数组、增加间接寻址指令开销并降低单页连续访存合并度。`flashinfer` 打破 `flash_attn 2.x` 的 256-token 页对齐限制，正是在碎片率与高带宽 Tensor Core 访存之间提供了完整可调空间。
3. **与模块 I / II / III 其余组件的端到端联动**：
   - 与 [Lecture 06：PD 分离](../lec06-disaggregation/) 协同：Prefill 池偏向长序列高算术强度（受益于 FA3/FA4 的 Hopper/Blackwell 异步流水线与 FP8 Tensor Core），Decode 池偏向变长小 Query 与高前缀复用（受益于 FlashInfer 的 Split-KV、Cascade Attention 与 CUDA Graph）；
   - 与 [Lecture 07：投机解码](../lec07-speculative-decoding/) 协同：SpecInfer 与 EAGLE-3 的树状并行验证直接依赖 FlashInfer 的自定义树形 BSR 掩码与变长分页验证原语；
   - 与 [Lecture 09：长上下文缓存管理](../lec09-context-management/) 协同：Mooncake 与 Strata 把冷 KV 卸载到主机内存/SSD，而 FlashInfer 的页表元数据抽象使分页块可在多层存储间透明换入换出。

### 7.2 定量推演与系统分析题

{% details 推演 1：Online Softmax 逐步数值校验与 FA1 vs FA2 的 HBM 写流量定量对比 %}
**题目**：设某行 Query 对应的缩放注意力分数分两块到达（每块 $B_c = 2$）：第一块 $x^{(1)} = [1.0, 3.0]$，对应标量值向量 $V_1 = [2.0, 4.0]^\top$；第二块 $x^{(2)} = [4.0, 2.0]$，对应 $V_2 = [10.0, 6.0]^\top$（保留 4 位小数，取 $e^{-1} \approx 0.3679, e^{-2} \approx 0.1353, e^{-3} \approx 0.0498$）。
1. 按 Online Softmax 递推公式逐步计算 $(m^{(1)}, \ell^{(1)}, O^{(1)})$ 与 $(m^{(2)}, \ell^{(2)}, O^{(2)})$，并验证其与全局一次性 Softmax 结果严格一致；
2. 若序列长度 $N = 8192$、头维度 $d = 128$、片上分块取 $B_r = 64, B_c = 64$（共 $T_c = 128$ 个 KV 块），计算 FA1 外层循环 $K, V$ 对中间输出矩阵 $O$（BF16，2 字节/元素）产生的 HBM 额外读写总量，并与 FA2 对比。

**解答**：
1. **分块 1**：$m^{(1)} = \max(1.0, 3.0) = 3.0$，$\tilde{P}^{(1)} = [e^{-2}, e^0] = [0.1353, 1.0000]$，$\ell^{(1)} = 1.1353$，未归一化分子 $\ell^{(1)} O^{(1)} = 0.1353 \times 2.0 + 1.0000 \times 4.0 = 4.2706$，故：
   $$O^{(1)} = \frac{4.2706}{1.1353} \approx \mathbf{3.7617}$$
   **分块 2**：局部统计量 $m_{\text{loc}}^{(2)} = \max(4.0, 2.0) = 4.0$，$\tilde{P}^{(2)} = [e^0, e^{-2}] = [1.0000, 0.1353]$，$\tilde{\ell}^{(2)} = 1.1353$，局部加权和 $\tilde{P}^{(2)} V_2 = 1.0000 \times 10.0 + 0.1353 \times 6.0 = 10.8118$。
   更新全局最大值：$m^{(2)} = \max(3.0, 4.0) = 4.0$。重缩放系数 $\alpha = e^{3.0 - 4.0} = 0.3679$，$\beta = e^{4.0 - 4.0} = 1.0000$：
   $$\ell^{(2)} = 0.3679 \times 1.1353 + 1.0000 \times 1.1353 = 0.4177 + 1.1353 = \mathbf{1.5530}$$
   $$O^{(2)} = \frac{0.3679 \times 4.2706 + 1.0000 \times 10.8118}{1.5530} = \frac{1.5712 + 10.8118}{1.5530} = \frac{12.3830}{1.5530} \approx \mathbf{7.9736}$$
   **全局验算**：以全局最大值 $m^* = 4.0$ 一次性计算 $[e^{-3}, e^{-1}, e^0, e^{-2}] = [0.0498, 0.3679, 1.0000, 0.1353]$，总分母为 $1.5530$，总加权和为 $0.0498 \times 2 + 0.3679 \times 4 + 1.0000 \times 10 + 0.1353 \times 6 = 12.3830$，输出严格等于 $7.9736$。
2. 单个注意力头的输出矩阵 $O$ 体积为 $8192 \times 128 \times 2\text{ B} = \mathbf{2\text{ MB}}$：
   - **FA1（外层循环 $T_c = 128$ 块 $K, V$）**：每轮外层步都需要读回并写回完整 $O$（以及统计量），仅 $O$ 矩阵产生的 HBM 流量即达 $128 \times 2 \times 2\text{ MB} = \mathbf{512\text{ MB/head}}$（32 头合计 16 GB 额外流量）；
   - **FA2（外层循环 $Q$，内层循环 $K, V$）**：未归一化累加器 $\tilde{O}_i$ 全程常驻片上寄存器，仅在所有 $K, V$ 块扫完后写回 HBM 1 次，流量骤降至 **2 MB/head**（减少 **256×**）。
{% enddetails %}

{% details 推演 2：Blackwell FA4 的 SFU 瓶颈比计算与 FMA 多项式卸载比例下界 %}
**题目**：在 NVIDIA B200（`sm_100`）GPU 上，单 SM 的 BF16 Tensor Core 吞吐为 $T_{\text{TC}} = 8192\text{ FLOPs/cycle}$，硬件 SFU 吞吐为 $T_{\text{SFU}} = 16\text{ ops/cycle}$。
1. 当头维度分别取 $d = 128$ 与 $d = 64$ 时，若所有 `exp2` 均仅由硬件 SFU 执行，求对应的周期瓶颈比 $\rho_{\text{SFU/TC}}$ 及此时 Tensor Core 理论利用率的硬上限；
2. 当 $d = 64$ 时，若采用 FA4 的软件仿真技术将比例为 $\beta$ 的 `exp2` 运算卸载到空闲的 FP32 FMA 单元并行执行，至少需要卸载多少比例 $\beta$，才能让剩余硬件 SFU 耗时不再拖慢 Tensor Core？

**解答**：
1. 代入周期瓶颈比公式 $\rho_{\text{SFU/TC}} = \frac{T_{\text{TC}}}{4 d \cdot T_{\text{SFU}}}$：
   - **$d = 128$**：$\rho_{\text{SFU/TC}} = \frac{8192}{4 \times 128 \times 16} = \mathbf{1.00}$。纯 `exp2` 已 100% 占满 Tensor Core 时间窗，计入行最大值归约、重缩放与流水线同步后，TC 利用率必然显著低于 100%。
   - **$d = 64$**：$\rho_{\text{SFU/TC}} = \frac{8192}{4 \times 64 \times 16} = \mathbf{2.00}$。硬件 SFU 耗时是 Tensor Core 的 2 倍，内核总执行周期至少为 $t_{\text{SFU}} = 2 t_{\text{TC}}$，Tensor Core 理论利用率被硬腰斩至 **50%**。
2. 卸载比例 $\beta$ 后，硬件 SFU 仅需处理 $(1 - \beta)$ 比例的元素，耗时缩减为 $(1 - \beta) t_{\text{SFU}}$。令其不超过 Tensor Core 窗口 $t_{\text{TC}}$：
   $$(1 - \beta) \cdot \rho_{\text{SFU/TC}}(d = 64) \le 1 \implies (1 - \beta) \cdot 2 \le 1 \implies \beta \ge \mathbf{50\%}$$
   因此在 $d = 64$ 配置下，必须将至少 **50% 以上** 的 `exp2` 分流至 FMA 多项式路径（并配合条件重缩放节省 FMA 预算），才能重新打满 Blackwell 翻倍后的 Tensor Core 算力。
{% enddetails %}

{% details 推演 3：FlashInfer Cascade Attention 带宽收益与 MiniEngine CUDA Graph 防竞争不变量 %}
**题目**：考察运行在 CS349D-MiniEngine 上的 Qwen3-4B 模型（$L = 36$ 层，$H_q = 32, H_{kv} = 8, d = 128$，BF16 每元素 $b = 2$ 字节），当前并发批次大小为 $B = 32$，全部请求共享一段长度 $L_p = 4096$ tokens 的工具调用系统提示词，并各自拥有 $L_s = 256$ tokens 的私有对话历史。
1. 对比独立 Paged Decode 与 FlashInfer Cascade Attention，计算单步 Decode 全模型（36 层合计）的 KV Cache HBM 总读取量（GB），以及共享前缀计算阶段的算术强度跃升；
2. 结合 `miniengine/engine.py` 的 `_capture_flashinfer` 与 `_run_flashinfer` 实现，说明为何 Padding 槽位必须用 `positions.extend(range(n_pad))` 写入 `self.scratch` 页，而不能全部填 `0`。

**解答**：
1. 单层单 token 的 K+V 字节数为 $2 \times H_{kv} \times d \times b = 2 \times 8 \times 128 \times 2 = 4096\text{ B} = 4\text{ KB}$；全模型 36 层合计 $36 \times 4\text{ KB} = 144\text{ KB/token}$。
   - **独立 Paged Decode 基线**：总读取 token 引用数为 $B(L_p + L_s) = 32 \times (4096 + 256) = 139{,}264$ tokens，36 层总 HBM 读流量 $= 139{,}264 \times 144\text{ KB} \approx \mathbf{19.12\text{ GB}}$。由于 GQA 组比 $G = 32 / 8 = 4$，算术强度锁定在 $\text{AI}_{\text{base}} = \frac{2G}{b} = \mathbf{4\text{ FLOPs/Byte}}$。
   - **FlashInfer Cascade Attention**：共享前缀仅读 1 次，总读取 token 数为 $L_p + B L_s = 4096 + 32 \times 256 = 12{,}288$ tokens，36 层总 HBM 读流量 $= 12{,}288 \times 144\text{ KB} \approx \mathbf{1.69\text{ GB}}$，HBM 读流量直降 **$11.33\times$**！Level 1 打包 $B = 32$ 个请求共享前缀 KV，算术强度同步放大 $32\times$ 跃升至 $\mathbf{128\text{ FLOPs/Byte}}$。
2. 在固定批大小桶 `bs` 的 CUDA Graph 重放中，当真实请求数 $B < bs$ 时，余下的 $n_{\text{pad}} = bs - B$ 个填充槽位仍会被 `append_paged_kv_cache` 并行执行 K/V 散列写入。这些填充槽位的 `kv_indices` 全部指向同一个保留物理页 `SCRATCH_PAGE = 0`；如果将它们的 `positions` 全部填 `0`，多个 GPU 线程块就会并发向该页的第 0 号槽位写入，触发未定义的写写数据竞争（Write-Write Data Race）。通过 `positions.extend(range(n_pad))` 分配互异槽位（且 `bs <= page_size`），可确保写入严格无冲突且绝不污染任何真实请求页。
{% enddetails %}

{% details 推演 4：FA3 FP8（E4M3）离群值量化崩溃与 Hadamard 正交扩散的定量分析 %}
**题目**：设注意力某行向量 $x \in \mathbb{R}^{128}$ 中有 1 个通道出现尖锐离群值 $x_1 = 16.0$，其余 127 个通道为正常小信号 $|x_k| = 0.05$（$k = 2, \dots, 128$）。已知 FP8 E4M3 规格化数最大值为 $448$、最小正规格化数为 $2^{-6} = 0.015625$（仅 3 位尾数）。
1. 若直接对该行做无旋转量化（缩放因子 $s = \max_k |x_k| / 448$），计算正常通道量化前映射到的 E4M3 数值，判断是否发生严重精度退化或下溢；
2. 若在量化前右乘规范 Walsh-Hadamard 正交矩阵 $H \in \mathbb{R}^{128 \times 128}$（每个元素为 $\pm \frac{1}{\sqrt{128}}$），估算变换后向量 $x' = x H$ 的最大幅值与峰值-均值比变化，说明为何这能把 FP8 注意力误差压低 2.6×。

**解答**：
1. 直接量化时，缩放因子被单一离群点拉升至 $s = 16.0 / 448 \approx 0.03571$，即所有元素先乘以 $448 / 16 = 28$ 再舍入至 E4M3 网格：
   - 离群点 $16.0 \to 448.0$；
   - 正常小信号 $0.05 \to 0.05 \times 28 = 1.40$，而当其余真实信号落在 $10^{-3}$ 量级（如 $0.0005$）时，映射值为 $0.014 < 0.015625$，直接跌入次规格化区甚至**截断归零**；同时 $1.40$ 在仅 3 位尾数的 E4M3 网格上相邻量化步长高达 $0.125$（相对误差近 $9\%$）。
2. 右乘正交矩阵 $H$ 后，由于 $H$ 的每一列元素均为 $\pm \frac{1}{\sqrt{128}} \approx \pm 0.0884$，原本集中在第 1 维的能量 $16.0$ 被均匀分摊至全部 128 个维度，每维贡献幅度仅约 $\frac{16.0}{\sqrt{128}} \approx \mathbf{1.414}$；而其余 127 个正常通道随机符号叠加的均方根贡献为 $\sqrt{127 / 128} \times 0.05 \approx 0.05$。变换后的最大幅值从 $16.0$ 骤降至约 **$1.46$**（降幅逾 **10.9×**），动态范围被压平了一个数量级以上，使整块所有元素均能落入 E4M3 高密度尾数区，同时 $H H^\top = I$ 严格保证注意力点积 $Q'K'^\top = QK^\top$ 数学等价，从而在 H100 上将 FP8 数值误差压低 2.6×。
{% enddetails %}

---

<div class="takeaway" markdown="1">
**本讲核心要点总结**

1. **IO 感知基石（FlashAttention / FA2）**：标准注意力的根本瓶颈不是 FLOPs，而是对 $O(N^2)$ 中间矩阵 $S, P$ 的片外 HBM 往返读写。FlashAttention 通过 SRAM 分块、数学严格恒等的 Online Softmax 单遍不变式与反向 Log-Sum-Exp 重算，将 HBM 访问量压降至信息论最优下界 $\Theta(N^2 d^2 / M)$；FA2 通过反转外层循环为 $Q$ 并将累加器常驻寄存器进一步消除 $O$ 的反复写回，Split-KV（FlashDecoding）则补齐了低并发长上下文 Decode 的 SM 并行度。
2. **异构在线服务引擎（FlashInfer）**：通过将 Paged KV、Ragged Prefill、因果/树掩码与 Radix 前缀树统一抽象为 **BSR 块稀疏矩阵**与可组合格式，FlashInfer 借助 Cascade 多级前缀分解将共享前缀 HBM 读带宽最高压低一个数量级以上；通过 **`plan()` / `run()` 两阶段解耦**与持久化 CTA 负载均衡装箱，同时化解变长 Straggler 失衡与 CUDA Graph 静态约束冲突；配合按需 JIT 模板支持多变体零分支定制。
3. **跨代微架构演进（Hopper FA3 $\to$ Blackwell FA4）**：Hopper 上通过 Producer TMA + Consumer WGMMA Warp 专业化、双 Warpgroup Ping-Pong 隐藏 50% SFU 延迟与 FP8 Hadamard 降噪，将 H100 利用率从 35% 推升至 75%（740 TFLOPS FP16 / 1.2 PFLOPS FP8）；进入 Blackwell 后，Tensor Core 翻倍与 SFU 停滞引发**非对称硬件缩放**（$d=64$ 时 $\rho_{\text{SFU/TC}} = 2.00$），FA4 以全异步 `tcgen05`、FMA 多项式仿真 `exp2`、条件重缩放、256 KB TMEM、2-CTA 协同模式及纯 Python CuTe-DSL 破局，在 B200 上跑出 1,613 TFLOPS（71% 峰值，1.3× cuDNN 9.13，2.7× Triton）。
4. **CS349D-MiniEngine Milestone 2 工程闭环**：预分配 `NHD` 布局 `KVMemoryPool` 搭配 `SCRATCH_PAGE = 0` 保留页，使 `flashinfer` 摆脱 `page_size % 256 == 0` 束缚并在单步前向外部一次 `plan()` 摊销全模型 36 层开销；在 CUDA Graph 模式下，严格守住“图外 `plan()` 写静态地址缓冲 + 填充槽位互异 `positions` 防写竞争 + 图内零同步重放”三条工程不变量，叠加局部 `torch.compile` 在 NVIDIA L4 上达成完整的阶梯式加速目标。
</div>
