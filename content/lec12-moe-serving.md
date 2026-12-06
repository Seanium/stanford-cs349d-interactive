在 Stanford CS349D（Spring 2026，*AI Inference Infrastructure*）课程体系中，第 12 讲（Wed May 6：**Mixture of Experts**，位于 Week 7，紧邻 Lecture 13 的第二次编程作业研讨会）承接 [Lecture 02：分布式推理并行](../lec02-parallelism/)、[Lecture 06：Prefill-Decode 分离](../lec06-disaggregation/) 与 [Lecture 11：混合 LLM 与线性状态推理](../lec11-hybrid-llms/)，聚焦稀疏混合专家模型（Mixture-of-Experts, MoE）在线推理系统的根本架构转折。当大语言模型从稠密架构（Dense Transformer）大规模演进至超稀疏 MoE 架构（如 Mixtral、DeepSeek-V3/R1、Qwen3-MoE）后，训练与预填充（Prefill）阶段以近乎恒定的单 Token 浮点计算量换取了模型总参数容量的数量级跃升；然而在自回归解码（Decode）阶段，条件稀疏路由引发的**批大小萎缩**（Shrinking Batch）将原本计算密集的前馈网络（FFN）拖入严酷的显存带宽受限（Memory-Bandwidth-Bound）区间，并使同一 Transformer 层内的 Attention 与 MoE FFN 在显存容量、理想批大小、并行拓扑与硬件选型上爆发全面冲突。

本讲围绕 `schedule.js` 指定的四篇跨越九年的核心文献展开完整精研与工程综合：从 2017 年确立现代 MoE 条件计算范式与负载均衡损失的选读奠基论文 **Sparsely-Gated MoE**（Shazeer et al., ICLR 2017，[`arXiv:1701.06538`](https://arxiv.org/abs/1701.06538)），到 2025 年针对大规模在线服务提出层内空间解耦与异构部署的必读论文 **MegaScale-Infer**（ByteDance Seed / PKU，[`arXiv:2504.02263`](https://arxiv.org/abs/2504.02263)）与针对百万 Token 超长上下文交互解码提出同池时分重切分的必读论文 **Helix Parallelism**（NVIDIA，[`arXiv:2507.07120`](https://arxiv.org/abs/2507.07120)），再到以 GPU 常驻单一持久内核融通路由、计算与一侧设备主动通信的选读前沿论文 **FlashMoE**（Aimuyo et al.，[`arXiv:2506.04667`](https://arxiv.org/abs/2506.04667)），并最终落实到课程实战引擎 `CS349D-MiniEngine` 的源码级演进分析与四道定量系统演练。

---

## 1. 硬件第一性原理：MoE Decode 算术强度坍塌与层内结构性失配

在拆解具体系统之前，必须先从 GPU 屋顶线（Roofline）模型建立严格的定量基线，解释为何沿袭自稠密模型与训练期的同置式并行（Colocated `TP+EP`，如 GShard、DeepSpeed-MoE）在现代超稀疏 MoE 在线 Decode 下会出现系统性算力崩塌。

### 1.1 屋顶线拐点与算术强度从 Dense $B$ 到 MoE $\frac{B \cdot k}{E}$ 的坍塌

设单张 GPU 的矩阵张量核心峰值算力为 $F_{\text{peak}}$（FLOP/s），片外显存（HBM / GDDR）有效带宽为 $M_{\text{bw}}$（Byte/s），则该硬件在对应精度下的**屋顶线脊点**（Roofline Ridge Point）定义为：

$$I^*_{\text{hw}} = \frac{F_{\text{peak}}}{M_{\text{bw}}} \quad (\text{FLOPs/Byte})$$

对照现代数据中心与 CS349D 实验平台的三类典型加速器规格：

| 加速器型号 | 精度与峰值张量算力 $F_{\text{peak}}$ | 显存规格与带宽 $M_{\text{bw}}$ | 硬件脊点 $I^*_{\text{hw}}$ | 单权重字节 $b_w$ | Dense 临界批大小 $B^*_{\text{dense}}$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA H100 SXM**（80 GB） | BF16 $989\text{ TFLOPS}$ / FP8 $1979\text{ TFLOPS}$ | HBM3 $3.35\text{ TB/s}$ | $295$ / $590\text{ FLOPs/B}$ | $2$ / $1\text{ B}$ | $\approx 295\text{ tokens}$ |
| **NVIDIA B200 SXM**（180 GB） | BF16 $2250\text{ TFLOPS}$ / FP8 $4500\text{ TFLOPS}$ | HBM3e $8.0\text{ TB/s}$ | $281$ / $563\text{ FLOPs/B}$ | $2$ / $1\text{ B}$ | $\approx 281\text{ tokens}$ |
| **NVIDIA L4**（24 GB，课程卡） | BF16 $121\text{ TFLOPS}$ / FP8 $242\text{ TFLOPS}$ | GDDR6 $0.30\text{ TB/s}$ | $403$ / $807\text{ FLOPs/B}$ | $2$ / $1\text{ B}$ | $\approx 403\text{ tokens}$ |

值得注意的是，当权重精度从 BF16（$b_w = 2$）切换至 FP8（$b_w = 1$）时，Tensor Core 峰值算力 $F_{\text{peak}}$ 翻倍而 HBM 带宽不变，脊点 $I^*_{\text{hw}}$ 翻倍；但由于单个权重的字节数同时减半，进入计算受限区所需的**临界 Token 批大小** $B^*_{\text{dense}} = \frac{b_w}{2} I^*_{\text{hw}}$ 保持恒定。

考虑单个前馈投影矩阵 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$（每参数占 $b_w$ 字节，激活每元素占 $b_a$ 字节）：

1. **稠密 FFN（Dense FFN）**：当一个 Decode 迭代步同时处理 $B$ 个 Token 时，GEMM 浮点计算量为 $2 B \, d_{\text{in}} d_{\text{out}}$ FLOPs，HBM 访存量为权重读取 $b_w d_{\text{in}} d_{\text{out}}$ 加激活读写 $b_a B (d_{\text{in}} + d_{\text{out}})$。在典型 Decode 区间 $B \ll \min(d_{\text{in}}, d_{\text{out}})$ 下，读取模型权重占据绝对主导，算术强度为：

$$\text{AI}_{\text{dense}}(B) = \frac{2 B \, d_{\text{in}} d_{\text{out}}}{b_w d_{\text{in}} d_{\text{out}} + b_a B (d_{\text{in}} + d_{\text{out}})} \approx \frac{2 B}{b_w}$$

   在标准 BF16/FP16（$b_w = 2$）下，$\text{AI}_{\text{dense}}(B) \approx B$。令 $\text{AI}_{\text{dense}}(B) \ge I^*_{\text{hw}}$，可得稠密层进入计算受限区的临界批大小：

$$B^*_{\text{dense}} = \frac{b_w}{2} I^*_{\text{hw}} = \frac{b_w F_{\text{peak}}}{2 M_{\text{bw}}}$$

2. **稀疏 MoE FFN**：设每层包含 $E$ 个路由专家，每个 Token 经门控网络仅激活其中 Top-$k$ 个专家。设全局 Decode 批次包含 $B$ 个 Token，在理想均匀路由下，全层共产生 $B \cdot k$ 次专家调用，每个专家期望分得的局部 Token 数为：

$$B_{\text{exp}} = \frac{B \cdot k}{E}$$

   决定 GPU 硬件行为的关键物理约束在于：**只要第 $e$ 个专家在当前迭代步中被至少 $1$ 个 Token 命中（$B_e \ge 1$），GPU 就必须将该专家的完整参数矩阵从 HBM 读入片上寄存器与 Tensor Core**。在独立均匀路由假设下，任意给定专家至少被命中一次的概率为：

$$\mathbb{P}(B_e \ge 1) = 1 - \left(1 - \frac{k}{E}\right)^{B} \approx 1 - \exp\!\left(-\frac{B \cdot k}{E}\right)$$

   以 DeepSeek-V3/R1 架构（$E = 256, k = 8$，稀疏激活比 $k/E = 1/32$）为例：
   - 即使全局批大小仅为 $B = 64$，每个专家被命中的概率已高达 $1 - (31/32)^{64} \approx 86.9\%$，即 GPU 每步仍不得不从 HBM 搬运约 $222$ 个专家的完整权重（超过全层总权重的 $86\%$），但每个被加载的专家平均仅仅处理 $B_{\text{exp}} = 2$ 个 Token；
   - 当 $B = 128$ 时，被激活专家比例跃升至 $98.3\%$，几乎全量 $E$ 个专家的权重都被读取了一遍，而有效计算量却仅有同等总参数稠密模型的 $k/E = 1/32$。

   因此在大多数专家均被激活的稳态在线推理区间（$B \gtrsim E/k$），MoE FFN 的算术强度沿稀疏比 $k/E$ 发生线性坍塌：

$$\text{AI}_{\text{MoE}}(B) \approx \frac{2 B_{\text{exp}}}{b_w} = \frac{2 B}{b_w} \cdot \frac{k}{E} = \frac{k}{E} \cdot \text{AI}_{\text{dense}}(B)$$

   同样在 BF16/FP16（$b_w = 2$）下，稠密 FFN 的算术强度约为 $B$，而 MoE FFN 暴跌至 $\frac{B \cdot k}{E}$。欲使 MoE FFN 重返计算受限区（$\text{AI}_{\text{MoE}}(B) \ge I^*_{\text{hw}}$），所需的**全局最小批大小 $B_{\min}$** 相比稠密模型放大了 $E/k$ 倍：

$$B_{\min} = \frac{E}{k} \, B^*_{\text{dense}} = \frac{E}{k} \cdot \frac{b_w F_{\text{peak}}}{2 M_{\text{bw}}}$$

   代入代表性生产 MoE 模型在 H100 SXM（$B^*_{\text{dense}} \approx 295$）上的临界批大小：
   - **Mixtral-8×7B**（$E = 8, k = 2 \implies E/k = 4$）：$B_{\min} = 4 \times 295 = 1{,}180\text{ tokens}$；
   - **Qwen3-MoE / 细粒度中等稀疏**（例如 $E = 128, k = 8 \implies E/k = 16$）：$B_{\min} = 16 \times 295 = 4{,}720\text{ tokens}$；
   - **DeepSeek-V3 / R1**（$E = 256, k = 8 \implies E/k = 32$）：$B_{\min} = 32 \times 295 = \mathbf{9{,}440\text{ tokens}}$。

   在单实例常规 Decode 批大小 $B = 64 \sim 256$ 时，DeepSeek-V3 级别模型的单专家 Token 数 $B_{\text{exp}}$ 仅为 $2 \sim 8$，H100 Tensor Core 利用率跌至 **$0.7\% \sim 2.7\%$**，超过 $97\%$ 的算力陷入访存停顿。

### 1.2 同置部署下 Attention 与 MoE FFN 的四维结构性对立

[Lecture 06](../lec06-disaggregation/) 讨论的 PD 分离解决了 Prefill 与 Decode 两个请求阶段之间的相互抢占；但即便在独立的 Decode 实例池内部，**同一层 Transformer 中的 Attention 子模块与 MoE FFN 子模块**依然处于完全对立的硬件资源诉求两极：

| 对比维度 | Attention 子模块（Decode 阶段） | MoE FFN 子模块（Decode 阶段） | 同置部署（Colocated）的系统性后果 |
| :--- | :--- | :--- | :--- |
| **状态性与显存占比** | **强有状态**（Stateful），维护随 $B \cdot S$ 线性膨胀的历史 KV Cache | **完全无状态**（Stateless），仅保存静态巨型专家权重矩阵 | 海量专家权重占据单卡大部分 HBM，严重压缩 KV Cache 可用空间，直接锁死最大并发批大小 $B$ |
| **算术强度随 $B$ 演化** | **近似恒定**：每条请求读取各自独立 KV（无法跨请求共享），增大 $B$ 不提升注意力算术强度 | **严格正比于 $B$**：$\text{AI}_{\text{MoE}} \propto \frac{B \cdot k}{E}$，批大小必须跨越 $B_{\min}$ 才能发挥算力 | 批小则 FFN 深陷 Memory-Bound；强行扩批则 KV 容量爆显存且单步读 KV 延迟击穿 TPOT SLO |
| **最优并行切分拓扑** | 低张量并行（$\text{TP} \le H_{\text{kv}}$，避免 KV 复制）+ 数据并行（DP）或沿序列维切分的 KV 并行（KVP） | 汇聚跨副本大全局批次 + 高宽度专家并行（EP）或混合 $\text{TP} \times \text{EP}$ | 强制共享一套并行度：为 FFN 扩宽 $\text{TP} > H_{\text{kv}}$ 引爆 KV 复制灾难；为 Attention 缩窄并行则专家权重装不下或读太慢 |
| **硬件性价比诉求** | 高显存容量与显存带宽性价比（$\text{GB/\$}$、$\text{TB/s/\$}$），如 H20 | 高矩阵张量算力性价比（$\text{TFLOPS/\$}$），如 L40S / B200 | 必须全集群同构采购既大显存又高算力的顶级昂贵芯片，且双方各自浪费对方擅长的硅片面积 |

围绕这一组不可调和的层内矛盾，以及底层 GPU 微架构上的通信同步损耗，Lecture 12 的四篇文献构成了从算法起源到集群空间解耦、同池时分重切分、再到单核微架构融合的完整演进谱系。

---

## 2. 选读奠基：Sparsely-Gated MoE 与条件计算起源（Shazeer et al., 2017）

**选读文献**：Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le（Google Brain），*Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*，ICLR 2017，[`arXiv:1701.06538`](https://arxiv.org/abs/1701.06538)。

### 2.1 条件计算动机与 137B 超大容量突破

神经网络吸收世界知识与语言模式的能力从根本上受限于其参数总量；但在传统稠密模型中，将参数规模扩大 $100\times$ 意味着训练与推理的浮点计算量按同等倍数暴涨，在算力与能耗上难以为继。**条件计算**（Conditional Computation）的核心设想是：针对每一个输入样本，动态仅激活网络中极小比例的子网络分支，从而在不按比例增加计算开销的前提下实现模型容量的数量级扩张。

在 Shazeer et al.（2017）之前，条件计算长期停留在理论探讨层面，主要受制于三大工程与优化障碍：（1）离散分支选择操作不可微，阻碍端到端反向传播；（2）现代 GPU 擅长大批量规则张量计算，面对样本级细粒度条件分支时算力利用率惨淡；（3）门控网络极易在训练初期陷入局部赢家通吃塌缩。该论文首次在现代 GPU 集群上规模化兑现了条件计算的承诺：作者在堆叠 LSTM 层之间以卷积方式插入包含高达数千个前馈专家子网络的 **Sparsely-Gated MoE 层**，训练出最高达 **137B 参数** 的大规模语言模型与机器翻译系统，在仅付出极小计算效率损失的条件下实现了超过 **$1000\times$ 的模型容量跃升**，并在 1 Billion Word 语言建模基准与大规模神经机器翻译任务上以显著更低的计算成本超越了当时的 SOTA 稠密模型。

### 2.2 稀疏门控网络与 Noisy Top-$k$ Gating 数学形式

设单个 MoE 层由 $E$ 个结构同构但权重独立的专家子网络 $E_1, E_2, \dots, E_E$（在论文中为两层带非线性激活的前馈网络）和一个可训练门控网络（Gating Network）$G$ 组成。对于给定输入表示 $x \in \mathbb{R}^{d}$，该 MoE 层的输出为各专家输出的稀疏加权和：

$$y = \sum_{i=1}^{E} G(x)_i \, E_i(x)$$

每当门控分量 $G(x)_i = 0$ 时，执行引擎完全跳过专家 $E_i(x)$ 的前向与反向计算，实现真正的计算稀疏性。

若仅使用确定性 Top-$k$ 门控，训练初期极易锁死在少数专家上且缺乏对未选中专家的探索能力。论文提出 **Noisy Top-$k$ Gating**：在执行 Top-$k$ 截断与 Softmax 归一化之前，向线性门控 logits 注入方差可学习的标准正态探索噪声：

$$H(x)_i = (x \cdot W_g)_i + \text{StandardNormal}() \cdot \text{Softplus}\!\big((x \cdot W_{\text{noise}})_i\big)$$

$$G(x) = \text{Softmax}\!\big(\text{KeepTopK}(H(x), k)\big)$$

其中 $W_g, W_{\text{noise}} \in \mathbb{R}^{d \times E}$ 为可训练投影矩阵，$\text{Softplus}(z) = \ln(1 + e^z)$ 确保噪声标准差严格为正，而截断算子 $\text{KeepTopK}(v, k)$ 保留向量 $v$ 中数值最大的 $k$ 个分量原值，并将其余 $E - k$ 个分量置为 $-\infty$：

$$\text{KeepTopK}(v, k)_i = \begin{cases} v_i, & \text{若 } v_i \text{ 属于 } v \text{ 中最大的 } k \text{ 个元素} \\ -\infty, & \text{否则} \end{cases}$$

经过 $\text{Softmax}$ 后，所有被置为 $-\infty$ 的非 Top-$k$ 分量精确归零；同时保留下来的 $k$ 个非零门控权重通过标准自动微分把梯度传回 $W_g$ 与 $W_{\text{noise}}$。论文在实验中通常取 $k = 2$ 或 $k = 4$（若取 $k = 1$，则单一选中专家的 Softmax 权重恒为 $1$，门控梯度将完全消失，因此需要 $k \ge 2$ 来保持门控权重间的相对比较梯度）。

### 2.3 专家塌缩问题与双辅助负载均衡损失推导

在没有额外正则约束的情况下，门控网络会表现出强烈的自强化正反馈（Rich-Get-Richer）：随机初始化后略占优势的少数专家率先获得较高门控权重，因而接收更多训练样本、获得更充分的梯度更新、预测误差下降更快，进而吸引门控网络分配更高权重。最终绝大多数样本都会涌入极少数热门专家，其余专家长期处于零样本失活状态，既浪费了参数容量，又在分布式部署中造成严重的单卡热区拥堵。

为根治专家塌缩，Shazeer et al. 设计了两个互补的可微辅助损失项叠加至主任务损失：

1. **Importance Loss（重要性总权重均衡损失）**：
   对于包含一批输入样本的集合 $X$，定义第 $i$ 个专家在该批次内的累计重要性为全批样本对其门控权重之和：

$$\text{Importance}_i(X) = \sum_{x \in X} G(x)_i$$

   利用向量变异系数（Coefficient of Variation，$\text{CV}(v) = \frac{\text{Std}(v)}{\text{Mean}(v)}$）的平方衡量各专家总重要性的离散程度，构造尺度不变的均衡惩罚项：

$$L_{\text{importance}}(X) = w_{\text{importance}} \cdot \text{CV}\!\big(\text{Importance}(X)\big)^2$$

2. **Load Loss（样本负载数量平滑均衡损失）**：
   作者敏锐指出，**总重要性相等并不等价于各专家分得的样本数量均衡**。例如，专家 $A$ 可能分到 $100$ 个门控权重均为 $0.01$ 的样本，而专家 $B$ 仅分到 $1$ 个门控权重为 $1.0$ 的样本——两者的 $\text{Importance}$ 均为 $1.0$，令 $L_{\text{importance}} = 0$，但在硬件执行层，专家 $A$ 的矩阵乘计算量与通信量是专家 $B$ 的 $100$ 倍。

   然而，判断“样本 $x$ 是否被路由至专家 $i$”本质上是离散示性函数 $\mathbb{I}[G(x)_i > 0]$，其导数几乎处处为零，无法直接用于梯度下降。Shazeer et al. 巧妙借助 Noisy Top-$k$ 门控中引入的高斯噪声，推导出一个严格平滑可微的**条件选中概率估计器**：固定其他专家的带噪门控值，记 $k\text{th\_excluding}(H(x), k, i)$ 为向量 $H(x)$ 在排除第 $i$ 个分量后的第 $k$ 大元素。样本 $x$ 能够进入 Top-$k$ 选中专家 $i$，当且仅当带噪变量 $H(x)_i > k\text{th\_excluding}(H(x), k, i)$。将 $H(x)_i = (x W_g)_i + \epsilon \cdot \text{Softplus}((x W_{\text{noise}})_i)$（$\epsilon \sim \mathcal{N}(0, 1)$）代入并利用标准正态分布的累积分布函数 $\Phi(\cdot)$，可得可微的平滑选中概率：

$$P(x, i) = \mathbb{P}\!\left(H(x)_i > k\text{th\_excluding}(H(x), k, i)\right) = \Phi\!\left(\frac{(x \cdot W_g)_i - k\text{th\_excluding}(H(x), k, i)}{\text{Softplus}\!\big((x \cdot W_{\text{noise}})_i\big)}\right)$$

   对该批次所有样本求和得到第 $i$ 个专家的平滑期望负载 $\text{Load}_i(X) = \sum_{x \in X} P(x, i)$，再以变异系数平方施加负载惩罚：

$$L_{\text{load}}(X) = w_{\text{load}} \cdot \text{CV}\!\big(\text{Load}(X)\big)^2$$

下面给出 Noisy Top-$k$ Gating 与双辅助负载均衡损失的完整 PyTorch 参考实现：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal


class NoisyTopKRouter(nn.Module):
    """Shazeer et al. (2017) Noisy Top-k Gating + Importance / Load 辅助均衡损失。"""

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        top_k: int = 2,
        w_importance: float = 1e-2,
        w_load: float = 1e-2,
        noise_eps: float = 1e-2,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.w_importance = w_importance
        self.w_load = w_load
        self.noise_eps = noise_eps
        self.w_gate = nn.Linear(d_model, num_experts, bias=False)
        self.w_noise = nn.Linear(d_model, num_experts, bias=False)
        self.normal = Normal(0.0, 1.0)

    @staticmethod
    def _cv_squared(x: torch.Tensor) -> torch.Tensor:
        eps = 1e-10
        if x.numel() <= 1:
            return torch.tensor(0.0, device=x.device, dtype=x.dtype)
        return x.float().var(unbiased=False) / (x.float().mean() ** 2 + eps)

    def _prob_in_top_k(
        self,
        clean_logits: torch.Tensor,
        noisy_logits: torch.Tensor,
        noise_stddev: torch.Tensor,
        noisy_top_values: torch.Tensor,
    ) -> torch.Tensor:
        """计算可微选中概率 P(x, i) = Phi((clean_i - kth_excluding) / sigma_i)。"""
        bsz = clean_logits.size(0)
        m = noisy_top_values.size(1)  # m = top_k + 1
        top_values_flat = noisy_top_values.reshape(-1)

        # 若专家 i 当前在 top-k 中，排除 i 后的第 k 大值是总排名第 k+1 的值（下标 k）；
        # 若专家 i 不在 top-k 中，排除 i 后的第 k 大值仍是总排名第 k 的值（下标 k-1）。
        threshold_positions_if_in = torch.arange(bsz, device=clean_logits.device) * m + self.top_k
        threshold_if_in = top_values_flat[threshold_positions_if_in].unsqueeze(1)
        is_in = noisy_logits > threshold_if_in

        threshold_positions_if_out = threshold_positions_if_in - 1
        threshold_if_out = top_values_flat[threshold_positions_if_out].unsqueeze(1)

        prob_if_in = self.normal.cdf((clean_logits - threshold_if_in) / noise_stddev)
        prob_if_out = self.normal.cdf((clean_logits - threshold_if_out) / noise_stddev)
        return torch.where(is_in, prob_if_in, prob_if_out)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: (B, d_model)
        返回: (top_k_gates, top_k_indices, aux_loss)
        """
        clean_logits = self.w_gate(x)
        if self.training:
            noise_stddev = F.softplus(self.w_noise(x)) + self.noise_eps
            noisy_logits = clean_logits + torch.randn_like(clean_logits) * noise_stddev
        else:
            noise_stddev = None
            noisy_logits = clean_logits

        # 取 top-(k+1) 以便 O(1) 构造 kth_excluding 阈值
        top_vals, top_idx = noisy_logits.topk(min(self.top_k + 1, self.num_experts), dim=-1)
        top_k_logits = top_vals[:, : self.top_k]
        top_k_indices = top_idx[:, : self.top_k]
        top_k_gates = F.softmax(top_k_logits, dim=-1)

        # 组装稀疏门控矩阵计算辅助损失
        zeros = torch.zeros_like(noisy_logits)
        gates = zeros.scatter(1, top_k_indices, top_k_gates)

        importance = gates.sum(dim=0)
        loss_importance = self.w_importance * self._cv_squared(importance)

        if self.training and noise_stddev is not None and self.top_k < self.num_experts:
            load = self._prob_in_top_k(clean_logits, noisy_logits, noise_stddev, top_vals).sum(dim=0)
            loss_load = self.w_load * self._cv_squared(load)
        else:
            loss_load = torch.tensor(0.0, device=x.device, dtype=x.dtype)

        return top_k_gates, top_k_indices, loss_importance + loss_load
```

### 2.4 Shrinking Batch Problem 与系统级历史伏笔

在原论文第 4.1 节中，Shazeer et al. 精准预言了困扰后来整个 MoE 推理时代的硬件根本难题——**The Shrinking Batch Problem**（批大小萎缩问题）：

- GPU 矩阵计算单元依赖足够大的批大小来摊薄权重显存搬运成本；
- 当大小为 $B$ 的输入批次经由稀疏门控分发至 $E$ 个专家时，每个专家看到的局部批大小瞬间缩水至 $B_{\text{exp}} \approx \frac{B \cdot k}{E}$；
- 当专家数量 $E$ 达到数千级别（论文最大架构使用分层 MoE 扩展至 $E = 131{,}072$ 个专家）时，单专家批大小剧烈萎缩，导致 GPU 利用率崩溃。

为了在训练期缓解该问题，论文提出了三项至今仍在沿用的基础思想：（1）**混合数据并行与专家并行**（非 MoE 层执行标准 Data Parallelism，进入 MoE 层后通过跨卡通信将所有数据并行副本的激活汇聚到各专家所在卡上执行 Expert Parallelism，使专家侧看到的全局批次扩大为所有卡批大小之和）；（2）**跨时间步卷积批合并**（在堆叠 LSTM 之间将多个时间步的隐藏状态打包进同一个 MoE 批次）；（3）增大全局训练批大小。

然而八年之后，当 MoE 走出离线训练步入**在线自回归 Decode 推理**时，系统无法跨未来时间步提前打包（因为第 $t+1$ 个 Token 尚未生成），且单副本的并发批大小被历史 KV Cache 显存容量与严格 TPOT 延迟预算牢牢锁死。Shrinking Batch Problem 由此演变为现代 LLM 推理基础设施中最棘手的系统挑战，直接催生了 MegaScale-Infer 与 Helix Parallelism 两条路线。

---

## 3. 必读论文一：MegaScale-Infer（ByteDance, `arXiv:2504.02263`）

**必读文献**：Ruidong Zhu, Ziheng Jiang, Chao Jin, Peng Wu, Cesar A. Stuardo 等（ByteDance Seed / 北京大学），*MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism*，2025 年 4 月，[`arXiv:2504.02263`](https://arxiv.org/abs/2504.02263)。

### 3.1 设计哲学：将物理分离推进至单层内部

[Lecture 06](../lec06-disaggregation/) 介绍的 DistServe 与 NVIDIA Dynamo 完成了**请求阶段级解耦**（Prefill-Decode Disaggregation），根除了长 Prefill 对在线 Decode 的生成停顿干扰。然而在 Decode 节点池内部，传统系统（如 vLLM、TensorRT-LLM 的同置部署）仍将每层 Transformer 的 Attention 与 MoE FFN 绑死在同一组 GPU 上，导致三个无法解决的困局：

1. **批大小耦合**：单张卡既要装巨型专家权重又要装 KV Cache，剩余 KV 空间有限，迫使并发批大小 $B$ 远小于 $B_{\min}$，FFN 长期处于极低算术强度的显存受限态；
2. **并行拓扑耦合**：Attention 需要极低 TP + 高 DP 以免复制 KV Cache，而海量专家 FFN 需要高 EP + 大批次汇聚；
3. **硬件选型耦合**：无法针对两类截然不同的物理瓶颈分别采购最具成本效益的专用 GPU 型号。

**MegaScale-Infer** 提出 **Disaggregated Expert Parallelism**（分离式专家并行），首次在超大规模生产推理系统中将物理资源解耦粒度下沉至**单个 Transformer 层内部（Intra-Layer Attention/FFN Disaggregation）**，并围绕该范式构建了四项环环相扣的系统机制。

### 3.2 四大核心架构机制深度拆解

#### 机制一：Attention 池与 FFN/Expert 池物理分离与独立并行扩展

MegaScale-Infer 将 Decode 集群划分为两个物理隔离、拓扑独立且可弹性伸缩的节点池：

- **Attention 节点池（$M$ 个实例 / 节点组）**：仅存放参数量极小的 $Q/K/V/O$ 投影矩阵、LayerNorm/RMSNorm 权重以及随请求动态增长的 KV Cache，彻底卸下占模型总参数 $90\%$ 以上的 MoE 专家权重。释放出的巨额 HBM 容量全部让渡给 KV Cache，使单张 Attention 卡能够同时承载数倍于同置方案的活跃请求数。Attention 池采用 **Data Parallelism（DP）** 配合极小 TP（$\text{TP}_A \le H_{\text{kv}}$，消除 KV 复制）独立水平扩展。
- **FFN / Expert 节点池（$N$ 个实例 / 节点组）**：仅存放 MoE 专家参数，**无需为任何请求的 KV Cache 预留哪怕 $1\text{ Byte}$ 显存**。FFN 池采用高宽度的 **Expert Parallelism（EP）+ Tensor Parallelism / Data Parallelism** 切分全部专家，并在每一层**跨网络汇聚来自全部 $M$ 个 Attention 实例的激活 Token**。

由此，FFN 池内每个专家实际看到的局部有效批大小被全集群聚合放大：

$$B_{\text{global}} = \sum_{j=1}^{M} B_j, \qquad B_{\text{exp}} = \frac{k}{E} \sum_{j=1}^{M} B_j \ge B^*_{\text{dense}}$$

这一机制一举打破了单机显存天花板：单个 Attention 节点无需撑大自身 KV 压力，全集群汇聚后的大全局批次便足以将 FFN 池推过 $B_{\min}$ 脊点，重新进入高利用率的 Tensor Core 计算受限区。

#### 机制二：Ping-Pong Pipeline Parallelism（乒乓微批流水线）

将 Attention 与 FFN 拆入物理分离的机器池，立刻暴露出一个严峻的同步气泡问题：每一层 Transformer 都必须经历 `Attention -> Dispatch -> Expert FFN -> Combine` 四个串行环节。若把每个 Attention 节点的活跃批次 $B_j$ 当作整体串行推进，Attention 池算完后只能停机苦等网络往返与 FFN 计算，两端 GPU 的闲置气泡将高达 $50\%$ 以上。

MegaScale-Infer 为此引入 **Ping-Pong Pipeline Parallelism**（乒乓微批流水线）：
- 将每个 Attention 节点上的活跃 Decode 批次 $B_j$ 沿 Batch 维度均匀切分为 $m$ 个微批（Micro-batches，论文典型配置为 $m = 2$，即 $\mu_0$ 与 $\mu_1$，各含 $B_j / 2$ 个 Token）；
- 两个微批在 Attention 池与 FFN 池之间像乒乓球一样交替穿梭，全双工网络同时承载前向 Dispatch 与反向 Combine：

```text
[Attention 池: M 个节点 (DP 扩展, 高 HBM/\$)]   [全双工 M2N RDMA/NVLink]   [FFN/Expert 池: N 个节点 (高 EP, 高 TFLOPS/\$)]
 仅存 Q/K/V/O + KV Cache (高并发请求承载)       零拷贝/无全局同步屏障      仅存专家权重, 汇聚全部 M 节点 Token 跨越 B_min

时间槽
  t0  |==== Attn_L(μ0) ====|
  t1  |==== Attn_L(μ1) ====|--- M2N Dispatch_L(μ0) --->|
  t2  |   (等待/衔接微批)   |--- M2N Dispatch_L(μ1) --->|==== Expert_L(μ0) ====|
  t3  |=== Attn_L+1(μ0) ===|<-- M2N Combine_L(μ0) -----|==== Expert_L(μ1) ====|
  t4  |=== Attn_L+1(μ1) ===|--- M2N Dispatch_L+1(μ0)-->|<-- M2N Combine_L(μ1) -|
  t5  |=== Attn_L+2(μ0) ===|--- M2N Dispatch_L+1(μ1)-->|=== Expert_L+1(μ0) ====|
```

在稳态流水下，Attention 池、FFN 池与全双工跨池网络三者高度并行重叠：当 Attention 池计算第 $L$ 层微批 $\mu_1$ 时，网络正在传输 $\mu_0$ 的 Dispatch；当 FFN 池计算第 $L$ 层 $\mu_0$ 时，网络并行发送 $\mu_1$ 的 Dispatch；一旦 $\mu_0$ 的专家输出 Combine 回传，Attention 池立即无缝启动第 $L+1$ 层 $\mu_0$ 的注意力计算，同时 FFN 池继续消化第 $L$ 层的 $\mu_1$。

#### 机制三：异构 GPU 混部与吞吐-成本联合规划

由于 Attention 与 FFN 的物理资源画像彻底分道扬镳，MegaScale-Infer 打破了同构集群的采购桎梏，支持对两类节点池配置**异构 GPU 硬件**：
- **Attention 池**：属于典型的**显存容量与显存带宽敏感型**负载，算力需求极低，最适合配备高 $\text{GB/\$}$ 与高 $\text{TB/s/\$}$ 的显存优化型 GPU（如论文评估中采用的 **NVIDIA H20**，拥有 $96\text{ GB}$ HBM3 与 $4.0\text{ TB/s}$ 带宽，单位显存与带宽采购成本远低于旗舰算力卡）；
- **FFN / Expert 池**：在汇聚全集群大批次后转化为**高算术强度矩阵计算密集型**负载，最看重高的 $\text{TFLOPS/\$}$，适合部署高算力密度型 GPU（如论文评估中采用的 **NVIDIA L40S** 或高性价比 FP8 算力节点）。

MegaScale-Infer 内置离线性能画像与集群配比规划器，联合搜索 Attention 池规模 $M$、FFN 池规模 $N$、两侧各自并行拓扑及微批数 $m$，使两池单微批耗时精准对齐：

$$T_{\text{attn}}\!\left(\frac{B}{m};\, M\right) \approx T_{\text{ffn}}\!\left(\frac{B}{m};\, N\right)$$

从而防止任一侧因算力或带宽配置过剩而形成长期气泡。

#### 机制四：定制高性能 M2N 通信库

Attention 池（$M$ 个节点）与 FFN 池（$N$ 个节点）之间的逐层激活分发与回传呈现出鲜明的**非对称、多对多（Many-to-Many / Module-to-Module, M2N）、动态稀疏路由**通信特征。论文剖析指出，若直接复用面向训练期对称全互联拓扑设计的标准 NCCL 集合通信原语（`ncclAllToAll` 或分组 `ncclSend/Recv`），在毫秒级在线推理中会触发三类致命系统开销：

1. **动态通信组初始化开销**：当集群因弹性扩缩容或故障摘除导致 $M$ 或 $N$ 节点成员变动时，NCCL 要求全体参与卡同步握手重建通信域（Communicator Initialization），阻塞在线服务；
2. **冗余的 GPU-to-CPU 控制面拷贝**：传统方案需频繁把每步动态生成的路由计数（Token Counts）与发送偏移量从 GPU 显存同步拷贝至 Host CPU，再由 CPU 编排通信任务，强行插断 GPU 异步执行流；
3. **跨池隐式全局 GPU 同步屏障**：NCCL 集合通信与默认流管理容易引入跨卡、跨池的全局同步屏障，导致任意微批的推进被最慢的单条链路锁死。

为此，MegaScale-Infer 专门构建了轻量级 **M2N 通信库**：直接基于底层 GPUDirect RDMA 与 NVLink 硬件通道实现**异步无拷贝点对点收发**，在 GPU 端直接完成稀疏路由打包与网卡门铃调度，彻底消除不必要的 GPU-to-CPU 数据拷贝、免除昂贵的通信组重建开销，并去除了跨池全局同步屏障。

### 3.3 定量性能建模：Ping-Pong 通信隐藏边界与 $m$ 的双边约束

设全局汇总批次包含 $B$ 个 Token，划分为 $m$ 个微批（每微批 $b = B/m$ 个 Token）。单微批在 Attention 池耗时为 $T_{\text{attn}}(b)$，在 FFN 池耗时为 $T_{\text{ffn}}(b)$，单向 M2N 传输耗时（含固定软件/网络延迟 $\alpha_{\text{net}}$ 与激活传输量 $V(b)$ 除以有效全双工单向带宽 $\text{BW}_{\text{net}}$）为：

$$T_{\text{comm}}(b) = \alpha_{\text{net}} + \frac{V(b)}{\text{BW}_{\text{net}}}$$

其中激活字节量在 Dispatch 阶段为每个激活 Token 发送 $k$ 份（或合并发往含目标专家的 FFN 节点后再机内分发，去重后节点级放大系数 $k_{\text{node}} \le k$）：$V(b) \approx b \cdot k_{\text{node}} \cdot d_{\text{model}} \cdot b_a$。在全双工网络下，稳态 Ping-Pong 流水线完成一整层 Transformer 前向所需的周期为：

$$T_{\text{layer}}(m) = \max\!\Big(m\, T_{\text{attn}}(B/m),\;\; m\, T_{\text{ffn}}(B/m),\;\; T_{\text{attn}}(B/m) + T_{\text{ffn}}(B/m) + 2\, T_{\text{comm}}(B/m)\Big)$$

对上式在两池耗时平衡（$T_{\text{attn}}(B/m) = T_{\text{ffn}}(B/m) = t$）的条件下展开分析，立即得到两条决定工程成败的**硬性双边约束**：

1. **下界约束（隐藏跨池网络通信）**：令稳态周期由计算主导而非单微批往返回路主导，需满足 $m t \ge 2t + 2 T_{\text{comm}}(B/m)$，即：

$$(m - 2) \cdot t \ge 2\, T_{\text{comm}}(B/m)$$

   - 当 $m = 2$ 时，关键路径总长为 $2t + 2 T_{\text{comm}}$（若通信被部分拆分或采用更细粒度流水则最多仅暴露 $2 T_{\text{comm}}$ 中的残余部分；精确完全掩盖全往返耗时 $2 T_{\text{comm}}$ 需要 $m \ge 3$ 且 $T_{\text{comm}} \le \frac{m-2}{2} t$，而在工程中若将单个微批进一步重叠跨层执行且网络带宽充足使 $T_{\text{comm}} \ll t$，则 $m = 2$ 即可取得接近 $90\%$ 以上的隐藏率）。

2. **上界约束（严防单微批重蹈 Memory-Bound 覆辙）**：每将全局批次 $B$ 切分为 $m$ 个微批，单次送入 FFN 池执行 Grouped GEMM 的每个专家所分得的 Token 数也同步缩水 $m$ 倍：

$$B_{\text{exp}}(m) = \frac{B \cdot k}{m \cdot E}$$

   一旦 $m$ 过大导致 $B_{\text{exp}}(m) < B^*_{\text{dense}}$，FFN 池将跌回显存带宽受限区——此时 **FFN 池每处理一个微批就必须把全部专家权重从 HBM 重读一遍，整层权重访存量暴涨 $m$ 倍**，吞吐量不升反降！因此最优微批数 $m$ 必须被严格限制在双边可行域内：

$$2 \le m \le \left\lfloor \frac{B \cdot k}{E \cdot B^*_{\text{dense}}} \right\rfloor$$

### 3.4 实验收益与研讨课批判性分析

在 ByteDance 针对大规模 MoE 模型的端到端系统基准评估中：
- **同构集群部署**：MegaScale-Infer 取得了相比业界主流引擎 **TensorRT-LLM 最高 $1.90\times$**、相比 **vLLM 最高 $7.11\times$** 的单 GPU 解码吞吐量提升；
- **异构集群部署**（例如 H20 作为 Attention 池 + L40S 作为 FFN 池）：实现了相比 TensorRT-LLM 最高 **$1.86\times$ 的单 GPU 吞吐量**，并借助精准的硬件匹配大幅压低了每百万生成 Token 的硬件购置与运维成本。

<div class="callout" markdown="1">
<strong>研讨课批判性审视：MegaScale-Infer 的三大生产适用边界</strong>

1. **逐层高频跨机流量放大**：与 [Lecture 06](../lec06-disaggregation/) 的 PD 分离（每条请求生命周期内仅单向传输一次 KV Cache）截然不同，MegaScale-Infer 在**每一层 Transformer 都要执行一次完整的双向激活跨池往返**。以 61 层的 DeepSeek-V3 为例，每生成一个输出 Token 需要跨池往返 $122$ 次。当单机 NIC 带宽不足或跨机架网络出现微突发拥塞（Incast）时，M2N 尾延迟会在 61 层上逐层累加，直接击穿严苛的实时 TPOT SLO。
2. **上下文长度动态漂移引发的 $M:N$ 配比失衡**：Attention 耗时随上下文历史长度 $S$ 线性上升（$T_{\text{attn}} \propto S$），而 MoE FFN 耗时与历史长度 $S$ 完全无关。当线上流量从短对话（$S = 2\text{K}$）突然切换为超长代码仓库分析（$S = 128\text{K}$）时，静态划定的物理池配比 $M:N$ 会发生剧烈倾斜，导致 FFN 池大面积空转等待 Attention 池。
3. **高微批偏斜下的热点专家 Straggler**：在批大小切分至 $m$ 份后，单微批的统计平滑效应减弱；若某个微批中大量 Token 凑巧路由至同一热点专家节点，该节点会拖慢整条 Ping-Pong 流水线的同步节拍。
</div>

---

## 4. 必读论文二：Helix Parallelism（NVIDIA, `arXiv:2507.07120`）

**必读文献**：Nidhi Bhatia, Ankit More, Ritika Borkar, Tiyasa Mitra, Ramon Matas 等（NVIDIA），*Helix Parallelism: Rethinking Sharding Strategies for Interactive Multi-Million-Token LLM Decoding*，2025 年 7 月，[`arXiv:2507.07120`](https://arxiv.org/abs/2507.07120)。

### 4.1 百万 Token 超长上下文实时解码与 KV 复制灾难

当推理场景进入**十万至数百万 Token 级交互式超长上下文解码**（如整代码库编程 Agent、多文档深度研报、DeepSeek-R1 超长思维链实时输出），同时业务强制要求几十毫秒级的严格 **Token-to-Token Latency（TTL）** SLO 时，MegaScale-Infer 依赖跨机逐层网络往返与静态池配比的架构将难以为继。此时，单机架高带宽互联域（如 **NVIDIA Blackwell GB200 / GB300 NVL72**，机架内 72 张 GPU 通过全互联 NVLink Switch / MNNVL 组成统一高速显存域）内部的 Decode 执行面临两堵同时袭来的 HBM 带宽墙：

1. **巨型 FFN / MoE 权重读取墙**：要在严格 TTL 预算内读完数百 GB 的 MoE 专家权重（或超大稠密 FFN 权重），必须将权重切分到大量 GPU 上并行读取，要求高宽度的张量并行（$\text{TP}$）或混合张量专家并行（$\text{TP} \times \text{EP}$）；
2. **百万级历史 KV Cache 读取墙**：每生成 $1$ 个新 Token，Attention 层都必须遍历读取全部 $S = 10^5 \sim 10^6+$ 长度的历史 KV Cache，DRAM 访存量随 $B \cdot S$ 线性膨胀。

然而，为了压缩 KV Cache 体积，现代前沿大模型普遍采用了 **GQA**（Grouped-Query Attention，$H_{\text{kv}} \ll H_q$，如 Llama-3 70B 与 Qwen3 均为 $H_{\text{kv}} = 8$）、**MQA**（$H_{\text{kv}} = 1$），乃至 DeepSeek-V3/R1 采用的 **MLA**（Multi-Head Latent Attention，将每个 Token 的全部 KV 头联合压缩为单一共享低秩潜向量 $c_t^{\text{KV}} \in \mathbb{R}^{512}$ 与单一解耦 RoPE 键向量 $k_t^R \in \mathbb{R}^{64}$，在吸收权重矩阵后**等效键值头数严格为 $H_{\text{kv}} = 1$**）。

这就引爆了传统沿注意力头切分的张量并行（TP）在超大规模 NVLink 域下的**KV 复制灾难**（KV Duplication Catastrophe）：
- 一旦为了加速 FFN 权重读取而设置 $\text{TP} > H_{\text{kv}}$，属于同一个 KV 头的多个 Query 头会被拆散到多张不同 GPU 上；
- 每张持有对应 Query 头的 GPU 都不得不在本地 HBM 中**冗余存储并全量读取同一份完整长度为 $S$ 的历史 KV Cache**；
- 由此产生的集群级 KV 显存冗余复制倍数为：

$$\text{Dup}_{\text{TP}} = \max\!\left(1,\; \frac{\text{TP}}{H_{\text{kv}}}\right)$$

以 **DeepSeek-R1**（MLA 等效 $H_{\text{kv}} = 1$）在 32 张 Blackwell GPU 上运行传统 $\text{TP} = 32$ 为例：
- 同一份长达 $1\text{M}$ Token 的历史 KV Cache 会在集群内被**无意义地复制 32 份**，直接把系统可容纳的最大并发批大小 $B_{\max}$ 硬生生砍掉 **$32\times$**；
- 更致命的是：**只要 $\text{TP} > H_{\text{kv}}$，无论再增加多少张 GPU，每张卡每步依然要独自读完完整长度为 $S$ 的 KV 历史，Attention 阶段的 HBM 读取延迟彻底停止随 GPU 数量扩展**！

### 4.2 Helix 同池时分重切分（Temporal Re-Sharding）与精确 LSE 规约

面对“Attention 需要零复制的高 KV 并行度、FFN 需要高宽度 $\text{TP} \times \text{EP}$”的尖锐冲突，**Helix Parallelism** 走出了一条与 MegaScale-Infer 空间拆池完全正交的道路——**同池层内时分重切分**（Time-Multiplexed In-Place Re-Sharding）：

所有 $N$ 张处于同一高带宽 NVLink 域内的 GPU **不再按空间拆分角色**，而是在**每一层 Transformer 内部沿时间轴动态切换自身的并行切分语义**，满足总 GPU 数守恒恒等式：

$$N = \text{TP}_A \times \text{KV-P}_A = \text{TP}_F \times \text{EP}_F$$

单层 Transformer 的 Helix 执行流严密划分为三个阶段：

```text
同一组 N 张高速互联 GPU（例：Blackwell NVL72 域内 N = 32 卡，DeepSeek-R1 MLA 等效 H_kv = 1）
====================================================================================================
阶段 1：Attention 子层 —— 切分拓扑 TP_A = 1, KV-P_A = 32（历史序列 S 按块切分至 32 卡，零 KV 复制！）
  GPU 0: 存 KV[0 .. S/32)        --> 算本地 (O_0, LSE_0)
  GPU 1: 存 KV[S/32 .. 2S/32)    --> 算本地 (O_1, LSE_1)
   ...
  GPU 31: 存 KV[31S/32 .. S)     --> 算本地 (O_31, LSE_31)
             │
             ▼  [阶段 2：极轻量在线 Log-Sum-Exp (LSE) 规约 + 布局重分布]
                通信量仅 O(B · H_q · d_h) —— 与百万级序列长度 S 完全无关 (O(1) in S)！
             │
阶段 3：MoE FFN 子层 —— 原地瞬时复用完全相同的 32 张 GPU，切换为 TP_F × EP_F = 32（例：TP_F=4, EP_F=8 或 EP_F=32）
  GPU 0..31: 全员满载参与 MoE 专家权重并行读取与 Grouped GEMM，无一卡闲置！
====================================================================================================
```

#### 1. Attention 阶段：$\text{TP}_A \times \text{KV-P}_A$ 零复制布局
- 约束头并行度满足 $\text{TP}_A \le H_{\text{kv}}$（例如 MLA 模型取 $\text{TP}_A = 1$，GQA $H_{\text{kv}} = 8$ 取 $\text{TP}_A \in \{1, 2, 4, 8\}$）；
- 将剩余全部 GPU 维度 $\text{KV-P}_A = N / \text{TP}_A$ 投入 **KV Parallelism（KVP）**，即沿上下文序列长度维度 $S$ 将每个请求的历史 KV Cache 均匀切分到 $\text{KV-P}_A$ 张 GPU 上，每张卡仅持有总长度 $S / \text{KV-P}_A$ 的历史分片（通常以分页块或轮询块方式映射以保持新写入 Token 的持续均衡）；
- 结果：全集群 KV Cache 显存总占用严格回归 **$1\times$ 理论物理下限**（零复制），且每张卡单步读取历史 KV 的 HBM 耗时随全部 $N$ 张 GPU 呈近线性 $N\times$ 缩减。

#### 2. 数学等价性证明：在线 Log-Sum-Exp（LSE）规约合并
在序列维度将完整历史集合 $\mathcal{S} = \{1, \dots, S\}$ 划分为 $\text{KV-P}_A$ 个互不相交的分片 $\mathcal{S} = \bigsqcup_{r=1}^{\text{KV-P}_A} \mathcal{S}_r$。给定当前步的查询向量 $q \in \mathbb{R}^{d_h}$，每个 KVP Rank $r$ 仅需访问本地显存分片 $\mathcal{S}_r$，独立计算出局部对数配分函数（Log-Sum-Exp 标量）$\text{LSE}_r$ 与局部归一化注意力输出 $O_r \in \mathbb{R}^{d_h}$：

$$m_r = \max_{j \in \mathcal{S}_r} \frac{q^\top k_j}{\sqrt{d_h}}, \qquad \text{LSE}_r = m_r + \log \sum_{j \in \mathcal{S}_r} \exp\!\left(\frac{q^\top k_j}{\sqrt{d_h}} - m_r\right)$$

$$O_r = \sum_{j \in \mathcal{S}_r} \frac{\exp\!\left(q^\top k_j / \sqrt{d_h}\right)}{\exp(\text{LSE}_r)} v_j$$

随后，在 $\text{KV-P}_A$ 通信组内收集极小的局部摘要对 $\{(O_r, \text{LSE}_r)\}_{r=1}^{\text{KV-P}_A}$，利用指数求和的精确结合律一步重构全局注意力输出：

$$M_{\text{global}} = \max_{1 \le r \le \text{KV-P}_A} \text{LSE}_r, \qquad \text{LSE}_{\text{global}} = M_{\text{global}} + \log \sum_{r=1}^{\text{KV-P}_A} \exp\!\big(\text{LSE}_r - M_{\text{global}}\big)$$

$$O_{\text{global}} = \sum_{r=1}^{\text{KV-P}_A} \exp\!\big(\text{LSE}_r - \text{LSE}_{\text{global}}\big) \, O_r$$

**精确等价性验证**：将 $O_r$ 的定义代入 $O_{\text{global}}$，可见局部归一化因子 $\exp(\text{LSE}_r)$ 精确相消：

$$O_{\text{global}} = \sum_{r=1}^{\text{KV-P}_A} \frac{\exp(\text{LSE}_r)}{\exp(\text{LSE}_{\text{global}})} \cdot \frac{\sum_{j \in \mathcal{S}_r} \exp(q^\top k_j / \sqrt{d_h}) v_j}{\exp(\text{LSE}_r)} = \frac{\sum_{j \in \mathcal{S}} \exp(q^\top k_j / \sqrt{d_h}) v_j}{\sum_{j \in \mathcal{S}} \exp(q^\top k_j / \sqrt{d_h})}$$

该规约在数学上与未切分全局 Softmax 注意力**完全恒等**（仅受限于浮点加法结合律舍入误差）。更为关键的是其**通信量不变量**：每条请求每个 Query 头只需传递一个 $d_h$ 维向量 $O_r$ 与一个 FP32 标量 $\text{LSE}_r$，总通信量仅为 $O(B \cdot H_q \cdot d_h)$，**与数十万乃至百万级的序列长度 $S$ 完全无关（$O(1)$ in $S$）**！

#### 3. FFN / MoE 阶段：原地复用为 $\text{TP}_F \times \text{EP}_F$
LSE 规约与 `O_proj` / 激活重分布完成后，**完全相同的 $N$ 张 GPU 原地切换角色**：
- 对于稠密模型（Dense LLM），全池 $N$ 卡直接以高宽度 $\text{TP}_F = N$ 并行读取巨型 FFN 权重矩阵；
- 对于稀疏 MoE 模型（如 DeepSeek-R1），全池 $N$ 卡切换为最契合当前批大小与专家数量的 **$\text{TP}_F \times \text{EP}_F = N$** 二维网格（例如在低并发极限 TTL 下提高 $\text{TP}_F$ 加速单专家读取，在中高并发下提高 $\text{EP}_F$ 降低单卡专家权重占比与 `AllReduce` 开销）。

全程无需空间拆池，没有任何一张 GPU 在 Attention 或 FFN 阶段陷入空闲，也彻底免疫了 MegaScale-Infer 面对上下文长度 $S$ 波动时的静态池配比失衡问题。

下面给出 Helix KVP 在线 LSE 规约的 PyTorch 参考实现（数值稳定版，支持任意 $\text{KV-P}_A$ 切分度）：

```python
import torch
import torch.distributed as dist


def helix_kvp_lse_reduce(
    local_out: torch.Tensor,   # shape: (B, H_q_local, d_h), bf16/fp16
    local_lse: torch.Tensor,   # shape: (B, H_q_local), float32
    kvp_group: dist.ProcessGroup,
) -> torch.Tensor:
    """
    在 KV-Parallelism 进程组内执行数学等价的在线 Log-Sum-Exp 合并。
    通信复杂度仅 O(B * H_q_local * d_h)，严格 O(1) 无关上下文长度 S。
    """
    kvp_size = dist.get_world_size(kvp_group)
    if kvp_size == 1:
        return local_out

    # 1. 收集组内各 Rank 的局部输出与局部 LSE（实际生产内核可融合进 NVLink All-to-All）
    out_list = [torch.empty_like(local_out) for _ in range(kvp_size)]
    lse_list = [torch.empty_like(local_lse) for _ in range(kvp_size)]
    dist.all_gather(out_list, local_out.contiguous(), group=kvp_group)
    dist.all_gather(lse_list, local_lse.contiguous(), group=kvp_group)

    # 堆叠维度 0 为 kvp_size: stacked_lse (KVP, B, H), stacked_out (KVP, B, H, d_h)
    stacked_lse = torch.stack(lse_list, dim=0)
    stacked_out = torch.stack(out_list, dim=0).float()

    # 2. 数值稳定的全局 LSE 与归一化权重: w_r = exp(LSE_r - LSE_global)
    max_lse = stacked_lse.max(dim=0, keepdim=True).values
    exp_shifted = torch.exp(stacked_lse - max_lse)
    denom = exp_shifted.sum(dim=0, keepdim=True).clamp_min(1e-20)
    weights = (exp_shifted / denom).unsqueeze(-1)  # (KVP, B, H, 1)

    # 3. 精确加权聚合输出并还原原始精度
    global_out = (weights * stacked_out).sum(dim=0)
    return global_out.to(local_out.dtype)
```

### 4.3 Helix HOP-B（Batchwise Overlap）：消除暴露的状态切换通信

虽然 LSE 规约与 $\text{TP}_A \times \text{KV-P}_A \leftrightarrow \text{TP}_F \times \text{EP}_F$ 布局转换的通信数据量不随 $S$ 增长，但在追求数十毫秒级实时 TTL 的百万上下文场景中，如果在每一层关键路径上串行等待 `All-to-All` / `All-Gather` 通信完成再启动下一子层，暴露在关键路径上的通信开销依然会在 60–80 层网络上累积为可观的延迟税。

为此，论文提出了 **Helix HOP-B**（Batchwise Overlap，批间细粒度流水重叠）：

<div class="algorithm" markdown="1">
<strong>Algorithm：Helix HOP-B 层内批间计算–通信重叠执行流</strong>

1. **批维度切片**：将当前活跃 Decode 批次 $B$ 沿 Batch 维划分为两个（或多个）计算量均衡的子微批 $\mathcal{B}_0, \mathcal{B}_1$（按各请求的历史上下文长度 $S_i$ 做贪心负载均衡划分，避免长短不均引发气泡）。
2. **双流异步调度**：利用 GPU 独立的 Compute Stream（负责 Attention / FFN 计算）与 Communication Stream（驱动 NVLink / MNNVL 异步 DMA 引擎执行 LSE 规约与 All-to-All 布局转换）：
   - **Step A**：Compute Stream 执行 $\mathcal{B}_0$ 的 KVP 局部 Attention；
   - **Step B**：$\mathcal{B}_0$ 局部 Attention 完毕瞬间，Communication Stream 立即发射 $\mathcal{B}_0$ 的 LSE 规约与向 $\text{TP}_F \times \text{EP}_F$ 的 All-to-All 重分布；与此同时，Compute Stream 零停顿转入 $\mathcal{B}_1$ 的 KVP 局部 Attention；
   - **Step C**：当 $\mathcal{B}_0$ 的通信结束且 $\mathcal{B}_1$ 的局部 Attention 完毕时，Communication Stream 发射 $\mathcal{B}_1$ 的布局切换通信，而 Compute Stream 并行执行 $\mathcal{B}_0$ 的 MoE FFN 计算；
   - **Step D**：随后 $\mathcal{B}_0$ 的 FFN 输出回传通信与 $\mathcal{B}_1$ 的 MoE FFN 计算继续并行重叠。
</div>

设单层每个微批的计算时间为 $T_{\text{comp}} = T_{\text{attn}}^{(b)} + T_{\text{ffn}}^{(b)}$，通信时间为 $T_{\text{comm}}^{(b)}$。未启用重叠时，单层串行耗时为 $2 T_{\text{comp}} + 2 T_{\text{comm}}^{(b)}$；启用 HOP-B 后，中间交错段全部重叠，关键路径暴露的通信开销被压缩至近乎首尾边界的极小残余，在稳态多层连续执行下几乎完全沉没于计算阴影之中。

### 4.4 Blackwell 实测收益与技术定位辨析

在 **NVIDIA Blackwell（GB200/GB300 NVL72）** 硬件平台与 TensorRT-LLM 栈上，针对 **DeepSeek-R1** 多百万 Token 超长上下文交互式解码的评估表明：
- 在**固定并发批大小**下，Helix Parallelism 相比传统静态 TP/EP 策略将 **TTL 延迟降低最高 $1.5\times$**（部分超长序列配置达 $1.5\times\text{–}1.8\times$）；
- 在**相同的实时 TTL 延迟预算**（SLO）下，由于彻底消除了 $\text{TP} / H_{\text{kv}}$ 倍的 KV 复制浪费并令 $N$ 卡线性分摊 KV 读取带宽，Helix 能够支撑**高达 32 倍的并发批大小**，大幅外推了超长上下文在线推理的吞吐–延迟帕累托前沿。

> **与 Lecture 2 弹性序列并行的精准区分**：[Lecture 02](../lec02-parallelism/) 介绍的 **Arctic Shift Parallelism** 解决的是**跨时间窗口的流量波峰波谷切换**（低并发低延迟模式用 TP、高并发或长输入吞吐模式切换为 Arctic Ulysses 序列并行），**LoongServe** 解决的是**跨请求的变长弹性序列并行度伸缩**；而 **Helix Parallelism** 则是**在每一次前向迭代的每一层内部、针对同一批活跃请求和同一组 GPU 的确定性层内子模块时分重切分**，精准破解“Attention 需 KVP 零复制、MoE FFN 需 $\text{TP}_F \times \text{EP}_F$ 宽读取”的内禀硬件矛盾。

---

## 5. 选读前沿：FlashMoE——单常驻核融合（`arXiv:2506.04667`）

**选读文献**：Osayamen Jonathan Aimuyo, Byungsoo Oh, Rachee Singh，*FlashMoE: Fast Distributed MoE in a Single Kernel*，2025 年 6 月，[`arXiv:2506.04667`](https://arxiv.org/abs/2506.04667)；开源代码：[`github.com/osayamenja/FlashMoE`](https://github.com/osayamenja/FlashMoE)。

### 5.1 传统分布式 MoE 软件栈的微架构三重税

无论是 MegaScale-Infer 的集群级空间解耦，还是 Helix 的同池时分重切分，一旦进入分布式 MoE 专家执行层本身，主流基于 PyTorch + NCCL + 独立 Grouped GEMM 的软件栈仍存在三重深层微架构与控制面损耗：

1. **CPU 管理调度与高频 Kernel Launch 开销**：每一层 MoE 前向往往需要 Host CPU 依次发射十余个离散 CUDA 内核——门控 Linear、Top-$k$ Softmax、直方图统计（Histogram）、Token 排列重排（Permute / Scatter）、Host 同步读取各卡发送字节数、发起 NCCL `All-to-All` Dispatch、接收端二次重排、Grouped Expert GEMM（Up/Gate + 激活 + Down）、结果反重排（Unpermute）以及第二次 NCCL `All-to-All` Combine。这不仅累积了可观的 CPU 发射延迟与流气泡，还迫使中间激活张量在每两个内核之间反复写回并重读 HBM。
2. **块同步集合通信屏障**（Bulk-Synchronous Collectives）：标准 NCCL `All-to-All` 是 Host 发起的块同步集合原语。目标 GPU 必须等到通信组内**最慢发送方传完最后一个 Token 包并解除全局屏障后**，才能启动哪怕第一个专家的第一个矩阵乘瓦片，彻底窒息了细粒度任务局部性（Task Locality）与计算–通信重叠。
3. **稀疏激活层的网络载荷膨胀**（Payload Bloat）：传统固定容量因子（Capacity Factor $C_f \ge 1$）下的静态对称 `All-to-All` 必须为每对（源卡，目标专家）预分配定长通信槽位。记实际命中该槽位的 Token 数为 $n_{s,e}$，预分配容量为 $C_{\text{slot}} = C_f \cdot \frac{B_{\text{local}} \cdot k}{E}$，则网络载荷膨胀倍数为：

$$\text{Bloat Ratio} = \frac{\sum_{s,e} C_{\text{slot}}}{\sum_{s,e} n_{s,e}} = \frac{E \cdot C_{\text{slot}}}{B_{\text{local}} \cdot k} \ge C_f$$

   在稀疏度高或动态路由偏斜显著的 Decode / 微批场景下，大量全零填充（Zero-Padding）字节白白吞噬了宝贵的 NVLink / InfiniBand 带宽。

### 5.2 核心架构：基于 Actor 模型的单一 GPU 持久内核

FlashMoE 通过彻底的 **GPU 内核–网络硬件协同设计**（Kernel-Hardware Co-design），将整层分布式 MoE 的门控路由、跨卡 Dispatch、专家 Grouped GEMM 与跨卡 Combine 全部压入**唯一一个完全 GPU 常驻的持久内核**（Single Persistent GPU Megakernel），Host CPU 每层只需执行**一次** Kernel Launch。

#### 1. GPU 常驻 Actor 并发模型与角色特化

为了在不借助 CPU 干预的前提下在 GPU 内部动态调度不规则的分布式稀疏计算，FlashMoE 在持久内核中构建了轻量级 **Actor 并发运行时**，将 GPU 上的 Thread Block（CTA）与 Warp 特化为三类职责分明的常驻角色：

```text
+---------------------------------------------------------------------------------------------------+
|                      FlashMoE Single Persistent GPU Megakernel (单层仅 1 次 Launch)                |
|                                                                                                   |
|  [本地 Gate/Top-k] ──▶ 紧凑打包有效 Token Tile (零 Padding!) ──▶ [NVSHMEM 一侧 Put 直写远端显存]     |
|                                                                          │                        |
|                                                                          ▼ (对称显存到达标志)      |
|  ┌──────────────────────┐        ┌──────────────────────────┐       ┌──────────────────────────┐  |
|  │   Subscribers (订阅) │──通知──▶│   Schedulers (片上调度)  │──派发──▶│   Processors (计算执行)  │  |
|  │ 异步轮询对称显存标志  │        │ 维护无锁就绪 Tile 任务队列│       │ CUTLASS/cuBLASDx Grouped │  |
|  │ 零全局屏障感知到达Tile│        │ 乱序调度以吸收路由偏斜   │       │ GEMM + 立即一侧 Combine  │  |
|  └──────────────────────┘        └──────────────────────────┘       └──────────────────────────┘  |
+---------------------------------------------------------------------------------------------------+
```

- **Subscribers（订阅者）**：持续异步监听来自远端 GPU 写入本地 NVSHMEM 对称显存缓冲区（Symmetric Heap）的细粒度信号标志；每当某一专家的单个计算瓦片（Tile）所需的 Token 数据完整抵达，立即生成任务描述符（Task Descriptor）压入片上任务队列，无需等待任何全局屏障；
- **Schedulers（片上调度器）**：管理内核内部的无锁任务工作队列，采用动态乱序（Out-of-Order）策略将已就绪的计算瓦片即时分派给任意空闲的 Processor，从而在微秒级时间尺度上吸收专家路由偏斜与网络到达抖动，最大化流式多处理器（SM）占用率；
- **Processors（计算与搬运执行者）**：从调度器领取就绪瓦片，调用深度融合的 CUTLASS / cuBLASDx 矩阵乘原语执行专家 FFN 计算，并在单个输出瓦片计算完成瞬间直接触发一侧 Combine 写回源 GPU。

#### 2. 设备发起的一侧 NVSHMEM (R)DMA 与零载荷膨胀

FlashMoE 完全弃用 Host 发起的块同步 NCCL `All-to-All`，改为由 GPU 线程直接在核内调用 **NVSHMEM / GPUDirect (R)DMA 一侧远程内存访问原语**（Device-Initiated One-Sided Put/Get）：
- **零 CPU 介入与零全局屏障**：通信指令由 GPU 线程直接投递至 NVLink / RDMA 硬件通道，彻底移除 Host-Device 同步往返；
- **零填充紧凑载荷**（Zero Payload Bloat）：发送端按瓦片粒度仅将真实路由命中的 Token 紧密打包并直推至远端目标槽位，不传输任何无效的 Zero-Padding 字节，显著提升稀疏激活下的有效网络吞吐。

#### 3. 瓦片级细粒度流水线（Tile-Level Pipelining）

传统方法在“全批次（Batch-Level）”或“全层（Layer-Level）”粒度同步，而 FlashMoE 将整层通信与计算拆解为固定尺寸的**计算瓦片（Tiles）**：
- 当 GPU 仍在发送第 $t+1$ 个输入瓦片的 Dispatch 数据时，Processor 已经在并行计算先期抵达的第 $t$ 个瓦片的专家 GEMM；
- 当第 $t$ 个瓦片完成专家 Down 投影的瞬间，通信单元无需等待其余瓦片，立即发起一侧 Combine Put 将部分结果写回源卡并执行加权累加；
- Dispatch、Expert GEMM、Combine 三个阶段在**瓦片粒度上实现高度细粒度的全并发流水重叠**。

### 5.3 实测表现与微架构工程权衡

在 **8 卡 NVIDIA H100 GPU 节点**上、面向最多 **128 个专家与 16K Token 序列**的 MoE 基准评测中，FlashMoE 展现了内核–网络深度协同的惊人收益：
- 相比当时 SOTA 分布式 MoE 基线实现，FlashMoE 取得了最高 **$9\times$ 的 GPU 利用率提升**、**$6\times$ 更低的端到端延迟**、**$5.7\times$ 更高的吞吐量**以及 **$4\times$ 更高的计算–通信重叠效率**；
- 尤为发人深省的实验事实是：**FlashMoE 评测中采用的是 FP32 精度，而对比基线系统采用的是算力翻倍的 FP16 精度**——这雄辩地证明，在稀疏分布式 MoE 中，软件栈的 CPU 发射税、块同步 `All-to-All` 屏障以及填充载荷浪费往往才是真正的头号性能杀手，其吞噬的时间甚至远超浮点精度本身带来的算力差异。

<div class="callout" markdown="1">
<strong>工程局限与跨节点扩展边界</strong>

1. **片上硬件资源竞争与高开发门槛**：将 Subscriber 轮询、Scheduler 队列维护、DMA 通信发射与重型 Tensor Core Grouped GEMM 融进同一个持久内核，会显著拉高寄存器压力并迫使开发者精细切分 SM 静态/动态配额（例如为通信与调度保留多少个 CTA 才既不饿死 Tensor Core 又不拖慢网络收发），对不同 GPU 架构（Hopper vs. Blackwell）的移植调优成本极高。
2. **从机内 NVLink 外推至多机百卡 RDMA 的挑战**：单机 8 卡 NVLink 全互联域提供亚微秒级的载荷一致读写，极度契合 NVSHMEM 一侧访存模型；若直接推广至跨越 8–32 个物理节点（64–256 卡 EP）的大规模 InfiniBand / RoCE 集群，成千上万个 GPU 线程并发访问网卡队列对（QP）会面临网卡门铃（Doorbell）争用、跨机网络乱序到达与拥塞控制退化等挑战，通常需要结合分层机内 NVSHMEM + 机间代理聚合（如 DeepEP / M2N 思路）混合实现。
</div>

---

## 6. 四大 MoE 范式全景对照与系统组合架构

将传统同置基线与 Lecture 12 的四篇代表文献放入同一坐标系，可以清晰看出大规模 MoE 推理优化在**算法门控、集群空间拓扑、同池时分并行、单核微架构**四个正交层级上的演进全貌：

| 对比维度 | Original MoE (`1701.06538`) | MegaScale-Infer (`2504.02263`) | Helix Parallelism (`2507.07120`) | FlashMoE (`2506.04667`) |
| :--- | :--- | :--- | :--- | :--- |
| **优化层级** | 算法与门控层（ICLR 2017） | 集群空间解耦与异构调度层 | 同池层内时分并行层 | GPU 单常驻内核微架构层 |
| **直击核心瓶颈** | 专家赢家通吃塌缩与 Shrinking Batch 批萎缩 | Attention/FFN 耦合导致 Decode FFN 严重 Memory-Bound | 超长上下文（$100\text{K}\text{–}1\text{M}+$）下 $\text{TP} > H_{\text{kv}}$ 的 KV 复制灾难与双带宽墙 | CPU Launch 延迟、块同步 `All-to-All` 屏障与 Capacity Factor 填充膨胀 |
| **核心技术机制** | Noisy Top-$k$ 门控、Importance & Load $\text{CV}^2$ 双辅助损失、DP+EP | Attention ($M$) 与 Expert ($N$) 物理拆池、Ping-Pong 微批流水、异构 GPU 混部 | 同池 $N = \text{TP}_A \times \text{KV-P}_A = \text{TP}_F \times \text{EP}_F$ 时分切换、精确 LSE 规约 + HOP-B | 单持久核 Actor 运行时（Subscriber/Scheduler/Processor）+ 瓦片级流水 |
| **关键通信原语** | 训练期 DP/EP 混合集合通信 | 定制轻量级无拷贝 **M2N** RDMA/NVLink 点对点库 | NVLink/MNNVL 域内 $O(1)$ in $S$ 的 LSE 规约与批间重叠 All-to-All | **设备发起一侧 NVSHMEM / (R)DMA Put/Get**（零 CPU 同步与零填充） |
| **集群 KV 复制倍数** | N/A（堆叠 LSTM 时代） | **$1\times$**（Attention 池按 DP/小 TP 独立扩展） | **$1\times$**（KVP 沿序列切分彻底根除 KV 冗余） | 取决于外层系统选定的 Attention 布局 |
| **硬件适配偏好** | 同构训练 GPU 集群 | **异构集群**（如 H20 跑 Attention + L40S 跑 FFN） | **超大高带宽全互联域**（如 Blackwell GB200/GB300 NVL72） | **高带宽对称内存域**（如单机 8×H100 NVLink 域） |
| **代表实测收益** | 模型容量扩 $>1000\times$（达 137B） | 同构单卡吞吐 **$1.90\times$**（vs. TRT-LLM）；异构 **$1.86\times$** | 固定批 TTL 降 **$1.5\times$**；同 SLO 批容量扩 **$32\times$**（DeepSeek-R1） | 利用率 **$9\times$**、延迟降 **$6\times$**、吞吐 **$5.7\times$**（FP32 vs. FP16） |

### 生产集群中的跨层正交组合

四项技术在真实超大规模 AI 推理基础设施中并非互斥替代，而是可以按业务流量画像与硬件层级进行**分层正交组合**：

1. **外层阶段解耦（[Lecture 06](../lec06-disaggregation/)）**：首先使用 DistServe / NVIDIA Dynamo 的 PD 分离将集群切分为 Prefill 池与 Decode 池，通过 NIXL 单边异步传输隔离长 Prompt 预填充对在线解码的干扰；
2. **中层 Decode 池按上下文长度分流**：
   - 面向**中短上下文、超高并发、极致每美元成本优化**的常规流量池（如常规对话与高 QPS API），采用 **MegaScale-Infer 异构空间解耦**（显存性价比卡跑 Attention + 算力性价比卡跑 FFN），用 Ping-Pong 流水与 M2N 通信汇聚全局大批次跨越 $B_{\min}$；
   - 面向**十万至百万 Token 超长上下文、严苛实时 TTL** 的旗舰推理流量池（如 DeepSeek-R1 长思维链与整仓编程 Agent），采用 **Helix Parallelism** 部署于 Blackwell NVL72 等超大 NVLink 域内，借助层内 KVP $\leftrightarrow$ $\text{TP}_F \times \text{EP}_F$ 时分重切分与 HOP-B 重叠同时击穿双带宽墙；
3. **底层算子引擎（微架构层）**：将 **FlashMoE 风格的 GPU 常驻单核融合与设备发起一侧 NVSHMEM 通信**作为底层高性能算子库，无缝嵌入 Helix 的机内 $\text{TP}_F \times \text{EP}_F$ 阶段或 MegaScale-Infer FFN 池的机内专家通信路径，彻底消灭 CPU Launch 与块同步屏障。

---

## 7. 源码级演进映射：从 `CS349D-MiniEngine` 走向多卡稀疏 MoE 引擎

Stanford CS349D 的课程编程作业围绕 `CS349D-MiniEngine`（默认运行单卡稠密模型 Qwen3-4B，`ModelConfig` 为 36 层、`hidden_size=2560`、`intermediate_size=9728`、`num_attention_heads=32`、`num_key_value_heads=8`、`head_dim=128`）展开（详见 [Milestone 1](../milestone1-batching/)、[Milestone 2](../milestone2-paged-kv/)、[Milestone 3](../milestone3-chunked-radix/) 与 [Milestone 4](../milestone4-advanced/)）。对照 `upstream/miniengine/miniengine/` 中的真实源码，可以清晰定位将单卡稠密引擎升级为支持 Lecture 12 三大范式的 MoE 引擎所需改造的四处精确切入点。

### 7.1 `miniengine/model.py`：从稠密 `MLP` 到稀疏 MoE 与 KVP 跨卡页表

观察 `miniengine/model.py` 中 `FlashInferContext`、`MLP` 与 `TransformerBlock` 的现有实现：

```python
@dataclass
class FlashInferContext:
    wrapper: Any  # flashinfer Batch{Prefill,Decode}WithPagedKVCacheWrapper
    # append_paged_kv_cache args — same for every layer in this forward
    batch_indices: torch.Tensor   # (T,) int32  — request idx per token
    positions: torch.Tensor       # (T,) int32  — slot offset within request
    kv_indptr: torch.Tensor       # (B+1,) int32 — page-table prefix sums
    kv_indices: torch.Tensor      # (total_pages,) int32 — flat page list
    kv_last_page_len: torch.Tensor  # (B,) int32 — fill of last page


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
```

对照 Lecture 12 的架构要求，此处暴露出三个直接改造点：
1. **KV 复制瓶颈与 KVP 改造**：Qwen3-4B 的 `num_key_value_heads = 8`。一旦多卡扩展至 $\text{TP} = 16$ 或 $32$，现有 `Attention` 模块直接按头切分会触发 **Helix 所指出的 $\text{TP} / 8$ 倍 KV 复制膨胀**。若要引入 Helix KVP，需要为每个 Rank 维护局部物理页表分片 `local_kv_indptr / local_kv_indices / local_kv_last_page_len`，并调用 FlashInfer 返回 `(out, lse)` 二元组的接口（`return_lse=True`），随后在 `self_attn` 尾部执行第 4.2 节的 `helix_kvp_lse_reduce` 完成跨 Rank 精确合并；
2. **层内空间解耦断点**：在 `TransformerBlock.forward` 中，第 454 行 `hidden = residual + hidden` 与第 458 行 `hidden = self.mlp(hidden)` 之间正是 **MegaScale-Infer 物理拆池的天然边界**——Attention 池执行至 `post_attention_layernorm`（或门控 Router）后通过 M2N Dispatch 发送激活，收到 FFN 池的 Combine 回传后再执行第 459 行的残差相加并进入下一层；
3. **稀疏专家算子替换**：将稠密 `MLP` 替换为 `SparseMoEBlock`（Router + Grouped SwiGLU GEMM），并在底层以单一融合内核（FlashMoE 思路）替代零碎 Python 算子调用。

### 7.2 `miniengine/scheduler.py` 与 `miniengine/engine.py`：微批配对与算子图捕获

观察 `miniengine/scheduler.py` 中 `_step_paged` 的 Phase 2 解码路径以及 `miniengine/engine.py` 的编译与图捕获路径：

```python
# miniengine/scheduler.py — Phase 2: paged batched decode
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
```

```python
# miniengine/engine.py — torch.compile 与 CUDA Graph 捕获配置
if torch_compile:
    logger.info("torch.compile per-layer MLP + RMSNorms (dynamic=True)")
    for layer in self.model.model.layers:
        layer.mlp = torch.compile(layer.mlp, dynamic=True)
        ...

if cuda_graph:
    if cuda_graph_batch_sizes is None:
        cuda_graph_batch_sizes = [1, 2, 4, 8, 16, 32]
```

由此引出两条直接的运行时调度演进：
1. **调度器微批负载均衡配对（Micro-batch Pairing）**：现有 `_step_paged` 每步将全部 `self.running` 打包为单一扁平批次送入 `paged_batched_decode`。为了同时支撑 **MegaScale-Infer 的 Ping-Pong 流水线**与 **Helix 的 HOP-B 批间重叠**，调度器必须在每步执行前将 `self.running` 按各请求当前已缓存序列长度 `cache_seq_len` 做最长任务优先（LPT）双路均衡切分，使两个微批 $\mu_0, \mu_1$ 的注意力总访存量 $\sum_{i \in \mu_0} S_i \approx \sum_{j \in \mu_1} S_j$ 尽量相等，防止一个微批拖慢整条双 Stream 重叠流水线；
2. **消除动态路由与 CUDA Graph 的冲突**：在 `engine.py` 中，稠密 `layer.mlp` 的张量形状完全由固定分桶批大小 `bs` 决定，因此可无缝被 `CudaGraphRunner` 捕获。但在 MoE 层中，每个专家实际收到的 Token 数量随每步动态门控结果剧烈波动，导致传统按专家循环发起的 PyTorch GEMM 无法直接兼容静态 CUDA Graph——而 **FlashMoE 的单常驻持久内核**天然在 GPU 内部以固定网格启动并由片上 Scheduler 动态派发就绪瓦片，既消灭了十余次 Host Launch 开销，又天然保持固定内核启动拓扑，与 CUDA Graph 捕获完美契合。

---

## 8. 定量工程演练与研讨课思考题

### 思考题 1：DeepSeek-V3 级别 MoE 在 H100 上的算术强度坍塌与 MegaScale-Infer 微批约束

**题目**：考虑一个类似 **DeepSeek-V3/R1** 的超稀疏 MoE 模型（$E = 256$ 个路由专家，每 Token 激活 $k = 8$ 个，隐藏维度 $d_{\text{model}} = 7168$，FP8 精度存储权重 $b_w = 1\text{ Byte}$，激活采用 BF16 传输 $b_a = 2\text{ Bytes}$），部署于 **NVIDIA H100 SXM** 集群（FP8 峰值算力 $F_{\text{peak}} = 1979\text{ TFLOPS}$，HBM3 带宽 $M_{\text{bw}} = 3.35\text{ TB/s}$）：
1. 计算 H100 在 FP8 下的硬件脊点 $I^*_{\text{hw}}$、稠密 FFN 临界批大小 $B^*_{\text{dense}}$，以及该 MoE 模型的全局最小计算受限批大小 $B_{\min}$；
2. 若单个同置部署副本受 KV Cache 显存限制，最大 Decode 并发批大小仅为 $B_{\text{local}} = 128$，计算单专家平均接收 Token 数 $B_{\text{exp}}$、实际被命中的专家期望比例以及 Tensor Core 算力利用率上限；
3. 若改用 **MegaScale-Infer** 物理分离架构，每张 Attention 节点卸下专家权重后可容纳 $B_j = 512$ 个并发 Decode 请求，至少需要多少个 Attention 节点（$M$）汇聚流量才能让 FFN 池跨过 $B_{\min}$？若集群配置 $M = 40$ 个 Attention 节点并启用 $m$ 微批 Ping-Pong 流水线，求保证 FFN 池不跌回显存受限区的最大允许微批数 $m_{\max}$。

**解析与推导**：

1. **脊点与全局临界批大小**：

$$I^*_{\text{hw}} = \frac{1979 \times 10^{12}}{3.35 \times 10^{12}} \approx \mathbf{590.7\text{ FLOPs/Byte}}$$

   在 FP8（$b_w = 1$）下，稠密 FFN 算术强度为 $\text{AI}_{\text{dense}}(B) = \frac{2B}{1} = 2B$，因此临界批大小为：

$$B^*_{\text{dense}} = \frac{1}{2} I^*_{\text{hw}} \approx \mathbf{295.4\text{ tokens}}$$

   稀疏比倒数为 $E/k = 256/8 = 32$，故 MoE 全局最小计算受限批大小为：

$$B_{\min} = \frac{E}{k} \, B^*_{\text{dense}} = 32 \times 295.4 \approx \mathbf{9{,}452\text{ tokens}}$$

2. **同置部署（$B_{\text{local}} = 128$）的利用率坍塌**：
   - 单专家平均接收 Token 数：$B_{\text{exp}} = \frac{128 \times 8}{256} = \mathbf{4\text{ tokens}}$；
   - 单个专家至少被命中 $1$ 次的期望概率：

$$\mathbb{P}(B_e \ge 1) = 1 - \left(1 - \frac{8}{256}\right)^{128} = 1 - \left(\frac{31}{32}\right)^{128} \approx \mathbf{98.28\%}$$

   即平均每步有 $251.6$ 个专家必须从 HBM 读取完整权重，几乎等同于全量加载；
   - 此时 MoE FFN 算术强度 $\text{AI}_{\text{MoE}} \approx 2 \times 4 = 8\text{ FLOPs/Byte}$，Tensor Core 算力利用率上限仅为：

$$\eta_{\text{TC}} = \frac{8}{590.7} \approx \mathbf{1.35\%}$$

3. **MegaScale-Infer 最小节点数与微批数上界**：
   - 单个 Attention 节点提供 $B_j = 512$ 个 Token，跨越 $B_{\min} = 9{,}452$ 所需的最少 Attention 节点数为：

$$M_{\min} = \left\lceil \frac{9{,}452}{512} \right\rceil = \mathbf{19\text{ 个 Attention 节点}}$$

   - 当配置 $M = 40$ 个 Attention 节点时，全局汇聚批大小为 $B_{\text{global}} = 40 \times 512 = 20{,}480$ tokens。若切分为 $m$ 个微批，单微批单专家接收 Token 数为 $B_{\text{exp}}(m) = \frac{20{,}480 \times 8}{256 \, m} = \frac{640}{m}$。要求 $B_{\text{exp}}(m) \ge 295.4$，解得：

$$m_{\max} = \left\lfloor \frac{640}{295.4} \right\rfloor = \mathbf{2}$$

   可见即使在 $40$ 个 Attention 节点的超大规模集群下，采用 $m = 2$ 的双微批乒乓流水线恰好贴合计算受限边界；若盲目设为 $m = 4$，单微批专家 Token 数将跌至 $160 < 295.4$，导致每层专家权重被迫重复读取 $4$ 遍，吞吐反而大幅倒退。

---

### 思考题 2：MegaScale-Infer 逐层 M2N 跨池网络带宽下界测算

**题目**：承接思考题 1 的 MegaScale-Infer 集群（$M = 40$ 个 Attention 节点，$B_j = 512$，双微批 $m = 2$，每微批单 Attention 节点含 $b_j = 256$ 个 Token，激活维度 $d_{\text{model}} = 7168$，BF16 传输 $b_a = 2\text{ B}$）。假设每个 Attention 节点单微批的 Attention 计算耗时为 $T_{\text{attn}} = 1.2\text{ ms}$，且 FFN 池通过合理配比实现了 $T_{\text{ffn}} = T_{\text{attn}} = 1.2\text{ ms}$。假设 FFN 池跨机部署后，每个 Token 激活的 $k = 8$ 个专家平均落入 $k_{\text{node}} = 4$ 个不同远端 FFN 节点（通过机内广播去重，发往同一远端节点的多个目标专家只跨机发一次激活）。求：
1. 单个 Attention 节点在每一层单个微批中需要通过 M2N 网络发送（Dispatch）与接收（Combine）的单向数据量各是多少？
2. 若要求单向网络传输耗时不超过计算时间的 $50\%$（即 $T_{\text{comm}} \le 0.6\text{ ms}$，扣除软件/网络固定延迟 $\alpha_{\text{net}} = 50\ \mu\text{s}$），每个 Attention 节点至少需要多大的单向有效 RDMA 网卡带宽？若降级至 $100\text{ Gbps}$ 网卡会发生什么？

**解析与推导**：

1. **单微批单向跨机数据量**：
   每个 Token 的激活向量字节数为 $7168 \times 2\text{ B} = 14{,}336\text{ B} = 14\text{ KiB}$。每个微批含 $b_j = 256$ 个 Token，去重后平均向 $k_{\text{node}} = 4$ 个远端 FFN 节点发送，因此单微批 Dispatch 单向流量（与 Combine 回传单向流量对称相等）为：

$$V(b_j) = 256 \times 4 \times 14{,}336\text{ B} = 14{,}680{,}064\text{ B} \approx \mathbf{14.68\text{ MB}}\;(14.0\text{ MiB})$$

2. **最小单向有效 RDMA 带宽要求与 $100\text{ Gbps}$ 退化分析**：
   可用纯数据序列化传输时间窗口为 $t_{\text{wire}} = 0.6\text{ ms} - 0.05\text{ ms} = 0.55\text{ ms}$。所需单向有效网络带宽为：

$$\text{BW}_{\text{net}}^* = \frac{14.68\text{ MB}}{0.55 \times 10^{-3}\text{ s}} \approx \mathbf{26.69\text{ GB/s}} \approx \mathbf{213.5\text{ Gbps}}$$

   这说明该集群的每个 Attention 节点至少需要配备单口 **400 Gbps InfiniBand / RoCE（有效吞吐 $\sim 45\text{ GB/s}$）** 或双口 200 Gbps 网卡才能流畅支撑 Ping-Pong 隐藏。如果降级至 $100\text{ Gbps}$（有效带宽约 $11.5\text{ GB/s}$），单向传输耗时将暴涨至 $0.05 + \frac{14.68}{11.5} = \mathbf{1.33\text{ ms}} > T_{\text{attn}}$，双程通信耗时 $2.66\text{ ms}$ 彻底压倒计算时间，系统沦为严重的**跨池网络通信受限**（Network-Bound），此时 Ping-Pong 流水线完全无法掩盖气泡。

---

### 思考题 3：Helix Parallelism 在百万上下文 DeepSeek-R1 下的显存与带宽定量收益

**题目**：在 **32 张 NVIDIA Blackwell B200 GPU** 组成的全互联 NVLink 域（单卡可用 HBM3e 为 $180\text{ GB}$，显存带宽 $M_{\text{bw}} = 8.0\text{ TB/s}$）上部署 **DeepSeek-R1**（61 层，MLA 压缩后每 Token 每层共享潜向量 + RoPE 键总维度为 $512 + 64 = 576$，等效 $H_{\text{kv}} = 1$，FP8 存储 KV 时 $b_{\text{kv}} = 1\text{ B}$；全模型 FP8 权重总计约 $671\text{ GB}$，均匀切分至 32 卡后每卡占权重与系统预留共 $40\text{ GB}$，每卡剩余可用 KV 显存为 $140\text{ GB}$）。现运行长度为 **$S = 1{,}000{,}000$（1M Token）** 的超长上下文交互解码：
1. 计算单条 1M 上下文请求的全层 KV Cache 总字节体积；
2. 对比传统静态 $\text{TP} = 32$ 与 **Helix Parallelism**（Attention 阶段 $\text{TP}_A = 1,\; \text{KV-P}_A = 32$；MoE 阶段原地切换为 $\text{TP}_F \times \text{EP}_F = 32$）在**最大支持并发批大小** $B_{\max}$ 与**单步读取全部 61 层历史 KV 的 HBM 理论下界时间**上的精确差距；
3. 计算在并发批大小 $B = 16$、Query 头数 $H_q = 128$、每头维度 $d_h = 128$（BF16 输出 $O_r$ + FP32 $\text{LSE}_r$）下，Helix 单层 LSE 规约的跨卡通信数据总量，验证其为何在 NVLink 域内几乎可以忽略。

**解析与推导**：

1. **单条 1M 上下文请求的 KV Cache 体积**：
   每个 Token 在单层 MLA 的 FP8 缓存字节数为 $576 \times 1 = 576\text{ B}$，全 61 层为 $61 \times 576 = 35{,}136\text{ B/tok}$。故 $S = 10^6$ Token 的完整 KV Cache 体积为：

$$V_{\text{KV}}(1\text{M}) = 10^6 \times 35{,}136\text{ B} \approx \mathbf{35.14\text{ GB}}$$

2. **传统 $\text{TP} = 32$ vs. Helix KVP 的显存容量与读取延迟对比**：
   - **传统静态 $\text{TP} = 32$**：因 MLA 等效 $H_{\text{kv}} = 1$，KV 复制倍数 $\text{Dup}_{\text{TP}} = 32/1 = \mathbf{32\times}$。每张 GPU 都必须存放每条请求的完整 $35.14\text{ GB}$ KV Cache：
     - 最大并发批大小：$B_{\max}^{\text{TP}} = \left\lfloor \frac{140\text{ GB}}{35.14\text{ GB}} \right\rfloor = \mathbf{3\text{ 条请求}}$；
     - 即使在固定 $B = 3$ 时，每张 GPU 每步必须独自读完 $3 \times 35.14 = 105.42\text{ GB}$ 的 KV 数据，仅 KV 读取耗时即达 $\frac{105.42\text{ GB}}{8.0\text{ TB/s}} = \mathbf{13.18\text{ ms}}$（单条请求 $B=1$ 亦高达 $\mathbf{4.39\text{ ms}}$，且完全不随 GPU 数量缩减）。
   - **Helix Parallelism（$\text{KV-P}_A = 32$）**：全集群 $32$ 张 GPU 共享总计 $32 \times 140 = 4{,}480\text{ GB}$ 无冗余 KV 显存池，单条请求在每张卡上仅占 $35.14 / 32 \approx 1.098\text{ GB}$：
     - 最大并发批大小：$B_{\max}^{\text{Helix}} = \left\lfloor \frac{4{,}480\text{ GB}}{35.14\text{ GB}} \right\rfloor = \mathbf{127\text{ 条请求}}$（相比传统 TP 显存容量放大 **32 倍**级别，受整除取整实得 $42.3\times$）；
     - 在同等 $B = 3$ 并发下，每张卡仅需读取 $3 \times 1.098 = 3.29\text{ GB}$ KV 数据，全部 61 层 KV HBM 读取耗时暴跌至 $\frac{3.29\text{ GB}}{8.0\text{ TB/s}} = \mathbf{0.41\text{ ms}}$（**KV 访存耗时精确缩减 32 倍**）！即便扩批至 $B = 64$，每卡 KV 读取也仅 $70.3\text{ GB}$（$8.78\text{ ms}$），轻松落入实时 TTL 预算。

3. **Helix 单层 LSE 规约通信量验证（$B = 16$）**：
   每个 KVP Rank 每层需发送的局部摘要 $(O_r, \text{LSE}_r)$ 字节数为：

$$V_{\text{LSE}}^{\text{per-rank}} = B \cdot H_q \cdot (d_h \cdot 2 + 4) = 16 \times 128 \times (128 \times 2 + 4)\text{ B} = 2048 \times 260\text{ B} = \mathbf{532.5\text{ KB}}$$

   即便在 32 卡间执行完整规约，单卡出向流量仅约 $532\text{ KB}$（全 61 层合计仅 $32.5\text{ MB}$），相比高达 $16 \times 35.14 = 562\text{ GB}$ 的总历史 KV 体积微不足道（相差超过 **$17{,}000\times$**）。在单卡 $900\text{ GB/s}$ 单向 NVLink 5 带宽上，序列化传输时间仅约 **$0.6\ \mu\text{s}$**，再配合 HOP-B 双微批重叠即可彻底隐匿。

---

### 思考题 4：FlashMoE 的载荷膨胀消除与跨层架构选型决策

**题目**：某分布式推理系统在 8 卡 H100 NVLink 节点上部署一个包含 $E = 64$ 个专家（每卡 8 个专家）、Top-$k = 2$ 路由的 MoE 模型。单卡本地批次含 $B_{\text{local}} = 512$ 个 Token，隐藏维度 $d_{\text{model}} = 4096$，BF16 激活（$b_a = 2\text{ B}$）。
1. 传统基于 NCCL 静态 `All-to-All` 的实现为了避免高偏斜时丢弃 Token（Token Dropping），被迫设置容量因子 $C_f = 2.0$。计算传统方案单层 Dispatch + Combine 双向总通信字节量，以及 **FlashMoE** 通过紧凑一侧 NVSHMEM Put/Get 消除零填充后单层实际传输的净字节量与带宽节省比例；
2. 如果在单卡仅处理极小批量（如 $B_{\text{local}} = 4$，交互式低延迟 Decode）且每层有 12 个独立 PyTorch/NCCL 内核（平均每次 CPU Kernel Launch + 流同步固定税为 $8\ \mu\text{s}$），估算 64 层模型中仅由内核发射造成的纯控制面延迟税，并说明为何 FlashMoE 即便使用 FP32 仍能在端到端延迟上数倍击败 FP16 基线。

**解析与推导**：

1. **载荷膨胀与紧凑传输带宽节省**：
   - 每个 Token 激活字节数为 $4096 \times 2 = 8\text{ KiB}$；
   - **传统静态 `All-to-All`（$C_f = 2.0$）**：单卡总有效路由项为 $B_{\text{local}} \cdot k = 512 \times 2 = 1024$，但静态预分配容量槽位总数为 $C_f \cdot B_{\text{local}} \cdot k = 2.0 \times 1024 = 2048$（其中 $\frac{7}{8}$ 跨卡传输至其他 7 张 GPU）。单卡单层 Dispatch + Combine 双向总传输字节量（含本地对齐槽或按跨卡 $7/8$ 计）：
     - 跨卡净槽位流量：$2 \times \frac{7}{8} \times 2048 \times 8\text{ KiB} = \mathbf{28.0\text{ MiB}}$（若按全缓冲区对称 `All-to-All` 计则为 $32.0\text{ MiB}$）；
   - **FlashMoE 紧凑一侧 Put/Get**：仅发送真实路由命中的非零 Token（无任何容量因子零填充），跨卡双向实际传输字节量为：
     - $2 \times \frac{7}{8} \times 1024 \times 8\text{ KiB} = \mathbf{14.0\text{ MiB}}$；
   - **带宽节省**：仅消除 Capacity Factor 零填充一项即直接削减了 **$50\%$ 的跨卡互连通信载荷**（若线上为应对极端长尾热点将 $C_f$ 提高至 $3.0 \sim 4.0$，载荷节省比例更将高达 $66.7\% \sim 75\%$）。

2. **控制面发射税与 FP32 击败 FP16 的机理**：
   - 在 64 层模型中，传统离散内核栈单步 Decode 的内核启动次数高达 $64 \times 12 = 768$ 次；按每次 $8\ \mu\text{s}$ 估算，仅纯 CPU Launch 与隐式同步税就高达：

$$T_{\text{launch}} = 768 \times 8\ \mu\text{s} = \mathbf{6.14\text{ ms}}$$

   - 叠加每层两次块同步 `All-to-All` 屏障（共 128 次跨卡全局等待最慢 Rank）与十余次中间张量往返 HBM 读写，在 $B_{\text{local}} = 4$ 这类极度受限于延迟与同步开销的小批稀疏区，实际 Tensor Core 计算时间仅占端到端延迟的极小份额（常不足 $10\%$）；
   - **FlashMoE** 将 12 个内核合并为 1 个持久内核（发射次数压降 $12\times$），彻底撤除 128 次跨卡全局屏障，并让已到达的瓦片立即在 SM 上流水执行——砍掉这超过 $80\%$ 的非计算软件栈与同步等待时间所释放的加速红利，远远压过了 FP32 相对 FP16 的 $2\times$ 算力差，从而出现了 FP32 单核融合实现反超 FP16 传统分布式基线的标志性结果。
