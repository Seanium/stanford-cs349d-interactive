在稠密 Transformer 架构下，在线推理系统的核心矛盾集中在 Prefill 与 Decode 两个请求阶段之间的算力抢占（见 [Lecture 06](../lec06-disaggregation/)）。当模型转向**稀疏混合专家**（Mixture-of-Experts, MoE，如 Mixtral、DeepSeek-V3/R1、Qwen3-MoE）后，Decode 阶段内部的硬件矛盾被陡然放大：同一层内的 Attention 子模块需要海量 HBM 容量与带宽维持历史 KV Cache，而稀疏激活的 MoE FFN 却因**批大小萎缩**（Shrinking Batch）令算术强度按稀疏比 $k/E$ 断崖式坍塌。

本精学指南对应 Stanford CS349D Spring 2026 第 12 讲（Wed May 6: *Mixture of Experts*），从硬件 Roofline 第一性原理出发，系统拆解跨越九年的四篇核心文献：奠定现代 MoE 算法与系统基石的选读论文 **[Sparsely-Gated MoE](https://arxiv.org/abs/1701.06538)**（Shazeer et al., ICLR 2017）、提出层内空间解耦的必读论文 **[MegaScale-Infer](https://arxiv.org/abs/2504.02263)**（ByteDance, 2025.04）、提出超长上下文时分重切分的必读论文 **[Helix Parallelism](https://arxiv.org/abs/2507.07120)**（NVIDIA, 2025.07），以及将通信与计算压入单一常驻内核的选读前沿 **[FlashMoE](https://arxiv.org/abs/2506.04667)**（Aimuyo et al., 2025.06），最后映射到 `CS349D-MiniEngine` 的分布式 MoE 代码演进路径。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 条件计算与 AI 坍塌</div>
    <p><strong>Shazeer et al. (2017)</strong> 确立 Noisy Top-$k$ 门控与双 $\text{CV}^2$ 辅助损失，同时揭示 Shrinking Batch 难题：FP16 Decode 下 MoE FFN 算术强度由 $B$ 坍塌至 $\frac{B \cdot k}{E}$。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">2. 空间解耦 · Ping-Pong</div>
    <p><strong>MegaScale-Infer</strong> 物理拆分 Attention 池（$M$）与 FFN 池（$N$），汇聚全集群 token 跨越 $B_{\min}$，以微批乒乓流水与定制 M2N 库实现最高 <strong>1.90×</strong> 单卡吞吐。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">3. 时分重切分 · 百万上下文</div>
    <p><strong>Helix Parallelism</strong> 在同组 $N$ 卡实现 $N = \text{TP}_A \times \text{KV-P}_A = \text{TP}_F \times \text{EP}_F$ 层内切换，消除 $\text{TP}/H_{\text{kv}}$ 倍 KV 复制，配合 HOP-B 将批容量扩至 <strong>32×</strong>。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 单核融合 · 设备主动通信</div>
    <p><strong>FlashMoE</strong> 将路由、设备发起一侧 NVSHMEM/RDMA 与 Grouped GEMM 融进单一持久内核，消灭 CPU 发射与同步 <code>All-to-All</code> 屏障，延迟降 <strong>6×</strong>。</p>
  </div>
</div>

---

## 一、条件计算起源与 MoE Decode 算术强度坍塌

### 1.1 选读奠基：Sparsely-Gated MoE（Shazeer et al., 2017）

**文献出处**：Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*, ICLR 2017, [`arXiv:1701.06538`](https://arxiv.org/abs/1701.06538)。

稠密神经网络的参数容量与单样本浮点运算量（FLOPs）呈严格线性绑定：参数扩大 $100\times$，计算与能耗同步膨胀 $100\times$。**条件计算**（Conditional Computation）的目标是针对每个输入样本仅激活极少量子网络，使参数容量与计算开销解耦。在 2017 年之前，离散路由不可微、GPU 对不规则分支计算低效以及专家负载塌缩三大障碍令该路线长期停留在理论阶段。

Shazeer et al. 首次在现代 GPU 集群上规模化兑现条件计算：在堆叠 LSTM 层之间以卷积方式插入包含高达数千个前馈专家网络的 **Sparsely-Gated MoE 层**，构建了最高 **137B 参数** 的语言模型与机器翻译模型，以轻微计算效率损失换取超过 **$1000\times$ 的参数容量提升**，并在大规模语言建模与神经机器翻译基准上以更低计算成本超越当时的 SOTA 稠密模型。

#### 稀疏门控与 Noisy Top-$k$ Gating

设某 MoE 层包含 $E$ 个结构相同但参数独立的专家子网络 $E_1, E_2, \dots, E_E$ 及一个可训练门控网络 $G$。对输入隐状态 $x \in \mathbb{R}^{d}$，该层输出为稀疏加权组合：

$$y = \sum_{i=1}^{E} G(x)_i \, E_i(x)$$

凡满足 $G(x)_i = 0$ 的专家分支完全跳过前向与反向计算。为避免训练初期门控陷入确定性塌缩并保持可微性，论文提出 **Noisy Top-$k$ Gating**——在 Top-$k$ 截断前注入方差可学习的高斯探索噪声：

$$H(x)_i = (x W_g)_i + \text{StandardNormal}() \cdot \text{Softplus}\!\big((x W_{\text{noise}})_i\big)$$

$$G(x) = \text{Softmax}\!\big(\text{KeepTopK}(H(x), k)\big)$$

其中截断算子 $\text{KeepTopK}(v, k)$ 保留向量 $v$ 中最大的 $k$ 个分量，将其余 $E - k$ 个分量置为 $-\infty$：

$$\text{KeepTopK}(v, k)_i = \begin{cases} v_i, & \text{若 } v_i \text{ 属于 } v \text{ 中最大的 } k \text{ 个元素} \\ -\infty, & \text{否则} \end{cases}$$

经 $\text{Softmax}$ 后，$-\infty$ 对应分支权重严格归零，保留的 Top-$k$ 门控权重沿链式法则对 $W_g$ 与 $W_{\text{noise}}$ 保持可微。2017 年原论文常用 $k = 2$ 或 $k = 4$；现代超稀疏 MoE 模型（如 DeepSeek-V3/R1）已扩展至 $E = 256, k = 8$。

#### 专家塌缩与双辅助负载均衡损失（含平滑负载估计推导）

门控训练存在强烈的自强化正反馈（Rich-get-richer）：少数初始化略优的专家获得更高门控权重与更强梯度更新，迅速垄断全部样本，其余专家彻底饥饿失活，既浪费参数容量又摧毁多卡并行均衡。Shazeer et al. 为此设计了两个互补的辅助损失项：

<div class="formula-card">

<div class="box-label">公式推导 · Importance Loss 与基于高斯 CDF 的可微 Load Loss</div>

设输入批次为 $X$，变异系数定义为 $\text{CV}(v) = \frac{\text{Std}(v)}{\text{Mean}(v)}$。

**1. 重要性均衡损失（Importance Loss）**：
定义专家 $i$ 在批次 $X$ 内累计获得的门控权重和为 $\text{Importance}_i(X) = \sum_{x \in X} G(x)_i$，对其分布的 $\text{CV}^2$ 施加惩罚：

$$L_{\text{importance}}(X) = w_{\text{importance}} \cdot \text{CV}\!\big(\text{Importance}(X)\big)^2$$

**2. 样本数均衡损失（Load Loss）的平滑推导**：
仅令各专家权重和相等并不足以保证计算均衡：一个专家可能分到 $100$ 个权重为 $0.01$ 的样本，而另一个专家仅分到 $1$ 个权重为 $1.0$ 的样本——两者 $\text{Importance}$ 均为 $1.0$，但前者的计算与通信量是后者的 $100$ 倍。由于离散计数指示函数 $\mathbb{I}\!\left[G(x)_i > 0\right]$ 梯度几乎处处为零，利用门控中显式注入的独立标准正态噪声 $Z_i \sim \mathcal{N}(0, 1)$ 可构造平滑可微的期望选中概率 $P(x, i)$。

令 $\mu_i = (x W_g)_i$，$\sigma_i = \text{Softplus}\!\big((x W_{\text{noise}})_i\big) > 0$，并记除专家 $i$ 外其余 $E-1$ 个专家带噪 logits 中的第 $k$ 大值为阈值 $\tau_{-i} = k\text{th\_excluding}(H(x), k, i)$。固定其余专家噪声值时，专家 $i$ 跻身 Top-$k$ 的充要条件是其带噪 logit 严格高于 $\tau_{-i}$：

$$H(x)_i > \tau_{-i} \iff \mu_i + \sigma_i Z_i > \tau_{-i} \iff Z_i > \frac{\tau_{-i} - \mu_i}{\sigma_i}$$

由标准正态分布密度函数关于零点对称的性质 $\mathbb{P}(Z > a) = 1 - \Phi(a) = \Phi(-a)$（其中 $\Phi$ 为标准正态累积分布函数），直接得到可微选中概率与负载损失：

$$P(x, i) = \mathbb{P}\!\left(Z_i > \frac{\tau_{-i} - \mu_i}{\sigma_i}\right) = \Phi\!\left(\frac{(x W_g)_i - k\text{th\_excluding}(H(x), k, i)}{\text{Softplus}\!\big((x W_{\text{noise}})_i\big)}\right)$$

$$\text{Load}_i(X) = \sum_{x \in X} P(x, i), \qquad L_{\text{load}}(X) = w_{\text{load}} \cdot \text{CV}\!\big(\text{Load}(X)\big)^2$$

因为 $\Phi'(z) = \phi(z) = \frac{1}{\sqrt{2\pi}} e^{-z^2/2} > 0$ 处处光滑可导，梯度可直接反传至 $W_g$ 与 $W_{\text{noise}}$，驱使所有专家接收接近均匀的样本计数。

</div>

#### 2017 年埋下的硬件伏笔：Shrinking Batch Problem

Shazeer et al. 在论文第 4.1 节首次指出稀疏 MoE 对 GPU 硬件的核心冲击——**批大小萎缩难题**（The Shrinking Batch Problem）：若全局批次包含 $B$ 个 token，经 Top-$k$ 路由均匀分配给 $E$ 个专家后，每个专家分得的期望局部批大小骤降至：

$$B_{\text{exp}} = \frac{B \cdot k}{E}$$

在训练期，作者依靠三项策略缓解批萎缩：（1）**混合并行**——非 MoE 层采用数据并行（DP），MoE 层采用专家并行（EP）并在节点间汇聚全部数据副本的 token；（2）**跨时间步卷积批合并**——将堆叠 LSTM 的多个时间步合并送入 MoE 层倍增有效 $B$；（3）**直接拉大全局训练批大小**。

然而八年后，当 MoE 迈入在线 LLM 自回归 Decode 服务，请求逐 token 串行生成无法跨时间步合并，全局批大小又被 KV Cache 显存上限与毫秒级延迟 SLO 死死锁住，Shrinking Batch 演变为致命的 **Decode 算术强度坍塌**。

---

### 1.2 核心推导：从 Dense $\text{AI} \approx \frac{2B}{b_w}$ 到 MoE 算术强度坍塌

<div class="formula-card">

<div class="box-label">公式推导 · Roofline 拐点、稀疏激活命中概率与临界全局批大小 $B_{\min}$</div>

设单张 GPU 的峰值矩阵计算吞吐为 $F_{\text{peak}}$（FLOP/s），HBM 显存带宽为 $M_{\text{bw}}$（Byte/s），则硬件 Roofline 模型的**拐点算术强度**（Ridge Point）为：

$$I^*_{\text{hw}} = \frac{F_{\text{peak}}}{M_{\text{bw}}} \quad (\text{FLOP/Byte})$$

以 NVIDIA H100 SXM 为例：
- **BF16 / FP16**：$F_{\text{peak}} = 989\text{ TFLOPS}$，$M_{\text{bw}} = 3.35\text{ TB/s} \implies I^*_{\text{hw}} \approx 295\text{ FLOP/Byte}$；
- **FP8**：$F_{\text{peak}} = 1{,}979\text{ TFLOPS}$，$M_{\text{bw}} = 3.35\text{ TB/s} \implies I^*_{\text{hw}} \approx 590\text{ FLOP/Byte}$。

**Step 1：稠密 FFN 的 Decode 算术强度**

考虑单个线性权重矩阵 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$，权重精度为每参数 $b_w$ 字节（FP16/BF16 取 $b_w = 2$，FP8 取 $b_w = 1$），激活精度为 $b_a$ 字节。一次 Decode 迭代同时处理 $B$ 个 token 时：
- **浮点计算量**：$\text{FLOPs}_{\text{dense}}(B) = 2 B \, d_{\text{in}} d_{\text{out}}$（乘加各计 1 FLOP）；
- **HBM 访存量**：$\text{Bytes}_{\text{dense}}(B) = b_w d_{\text{in}} d_{\text{out}} + b_a B (d_{\text{in}} + d_{\text{out}})$。

分子分母同除 $d_{\text{in}} d_{\text{out}}$：

$$\text{AI}_{\text{dense}}(B) = \frac{2 B}{b_w + b_a B \left(\frac{1}{d_{\text{out}}} + \frac{1}{d_{\text{in}}}\right)}$$

当 $B \ll \frac{b_w}{b_a} \frac{d_{\text{in}} d_{\text{out}}}{d_{\text{in}} + d_{\text{out}}}$（例如 $d_{\text{in}} = d_{\text{out}} = 4096$ 且 $b_w = b_a$ 时，右侧为 $2048$）时，权重读取占绝对主导，上式简化为：

$$\text{AI}_{\text{dense}}(B) \approx \frac{2 B}{b_w} \quad \xrightarrow{\text{FP16/BF16 } (b_w = 2)} \quad \text{AI}_{\text{dense}}(B) \approx B \quad (\text{FLOP/Byte})$$

令 $\text{AI}_{\text{dense}}(B) \ge I^*_{\text{hw}}$，解得稠密 FFN 进入计算受限区（Compute-Bound）的临界批大小：

$$B^*_{\text{dense}} = \frac{b_w}{2} I^*_{\text{hw}} = \frac{b_w F_{\text{peak}}}{2 M_{\text{bw}}}$$

注意一个关键对称性：在 H100 SXM 上，从 BF16（$b_w = 2, F_{\text{peak}} = 989\text{ TFLOPS}$）切换至 FP8（$b_w = 1, F_{\text{peak}} = 1{,}979\text{ TFLOPS}$）时，权重字节减半而算力翻倍，两者抵消，**临界批大小 $B^*_{\text{dense}}$ 保持不变，均为 $\approx 295\text{ tokens}$**。

**Step 2：稀疏 MoE FFN 的两种物理区与算术强度坍塌**

将稠密 FFN 替换为 $E$ 个路由专家、每 token 激活 Top-$k$ 个专家。关键硬件约束在于：**只要专家 $e$ 被至少 $1$ 个 token 命中（$B_e \ge 1$），GPU 就必须把该专家的完整权重矩阵从 HBM 加载一遍**。在均匀随机路由下，单个专家在批大小 $B$ 中至少被命中一次的概率为：

$$p_{\text{hit}}(B) = 1 - \left(1 - \frac{k}{E}\right)^{B} \approx 1 - \exp\!\left(-\frac{B \cdot k}{E}\right)$$

由此全层期望加载的活跃专家数为 $E_{\text{active}}(B) = E \cdot p_{\text{hit}}(B)$，而全层总计算量固定为 $2 B k \, d_{\text{in}} d_{\text{out}}$。忽略激活访存，整层 MoE FFN 的有效算术强度为：

$$\text{AI}_{\text{MoE}}(B) \approx \frac{2 B k \, d_{\text{in}} d_{\text{out}}}{b_w E \cdot p_{\text{hit}}(B) \, d_{\text{in}} d_{\text{out}}} = \frac{2 B k}{b_w E \cdot \big(1 - e^{-B k / E}\big)}$$

观察两个极限物理区间：
1. **极小批 GEMV 锁死区（$B k \ll E$）**：由泰勒展开 $1 - e^{-x} \approx x$，得 $\text{AI}_{\text{MoE}}(B) \approx \frac{2}{b_w}$（FP16 下恒为 $1\text{ FLOP/Byte}$）——每个被命中的专家几乎只处理 $1$ 个 token，批大小翻倍仅令活跃专家数翻倍，算术强度纹丝不动；
2. **全专家饱和爬坡区（$B k \gtrsim E$）**：$p_{\text{hit}}(B) \to 1$，几乎全部 $E$ 个专家都被激活，权重访存封顶于全量专家参数，每专家平均分得 $B_{\text{exp}} = \frac{B \cdot k}{E}$ 个 token，算术强度按稀疏比 $k/E$ 线性坍塌：

$$\text{AI}_{\text{MoE}}(B) \approx \frac{2 B_{\text{exp}}}{b_w} = \frac{2 B}{b_w} \cdot \frac{k}{E} = \frac{k}{E} \cdot \text{AI}_{\text{dense}}(B) \quad \xrightarrow{\text{FP16 } (b_w=2)} \quad \text{AI}_{\text{MoE}}(B) \approx \frac{B \cdot k}{E}$$

令 $\text{AI}_{\text{MoE}}(B) \ge I^*_{\text{hw}}$，解得 MoE FFN 重返计算受限区所需的**全局最小批大小 $B_{\min}$**：

$$B_{\min} = \frac{E}{k} \, B^*_{\text{dense}} = \frac{E}{k} \cdot \frac{b_w F_{\text{peak}}}{2 M_{\text{bw}}}$$

**DeepSeek-V3/R1 级别数值代入（$E = 256,\; k = 8 \implies E/k = 32$）**：
- 在 H100 SXM（BF16 或 FP8 均有 $B^*_{\text{dense}} \approx 295$）上：

$$B_{\min} = 32 \times 295 = 9{,}440\text{ tokens}$$

- 若采用传统同置单副本部署，受 KV Cache 显存限制全局批大小仅为 $B = 128$（或 $256$），则 $B_{\text{exp}} = 4$（或 $8$），Tensor Core 算力利用率低至 $4 / 295 \approx 1.36\%$（或 $2.71\%$）；
- 此外，若存在路由负载偏斜因子 $\gamma = \frac{\max_e B_e}{B_{\text{exp}}} \ge 1$，热点专家完成时间按 $\gamma$ 放大并拖慢整层同步屏障，而冷门专家算术强度更进一步跌落。

</div>

```text
有效计算吞吐 (TFLOPS, H100 SXM BF16, E=256, k=8)
  989 ┼────────────────────────────────────────●──────────────  Compute-Bound 饱和平台
      │                                      ╱ │
      │      Dense FFN (B*_dense ≈ 295)     ╱  │  MoE FFN 爬坡斜率按 k/E = 1/32 压扁
      │         ●──────────────────────────╱───│──────────────  (需 B_min = 9,440 才打满)
      │        ╱                         ╱     │
      │       ╱                        ╱       │
      │      ╱      ● 同置 B=256     ╱         │
      │     ╱      (AI=8, 2.7%利用) ╱          │
    0 └────┴────────┴─────────────┴────────────┴──────────────► 全局批大小 B (tokens, 对数示意)
          1        256           295         9,440 (B_min)
```

### 1.3 同置架构下 Attention 与 MoE FFN 的结构性对立

在同一层 Transformer 内部，Decode 阶段的 Attention 与 MoE FFN 对集群硬件的诉求完全南辕北辙：

| 对比维度 | Attention 子模块（Decode 阶段） | MoE FFN 子模块（Decode 阶段） | 传统同置部署（Colocated）后果 |
| :--- | :--- | :--- | :--- |
| **状态特征** | 强有状态（Stateful），维护随 $B \cdot S$ 增长的 KV Cache | 完全无状态（Stateless），仅驻留静态专家权重 | 巨型专家权重霸占绝大部分 HBM，严重压缩可用 KV 显存 |
| **算术强度随 $B$ 变化** | 锁死在 $\frac{2 (H_q/H_{\text{kv}})}{b_{\text{kv}}}$（各请求 KV 独立，增大 $B$ 无增益） | 严格正比于批大小 $B$（$\text{AI}_{\text{MoE}} \approx \frac{2 B k}{b_w E}$） | $B$ 小则 FFN 跌入极度 Memory-Bound；$B$ 大则 KV 爆显存且单步延迟失控 |
| **理想并行策略** | 低 TP（$\le H_{\text{kv}}$）+ DP，或序列切分 KVP 避免 KV 复制 | 大全局批次汇聚 + 高 EP（或 $\text{TP} \times \text{EP}$）切分海量专家 | 被迫共享同一批大小与并行切分，两侧同时偏离帕累托前沿 |
| **最优硬件指标** | 高显存容量/带宽性价比（$\text{GB/\$}$、$\text{TB/s/\$}$） | 高张量算力性价比（FP8/BF16 $\text{TFLOPS/\$}$） | 全集群被迫同构采购顶级大显存高算力卡，TCO 成本居高不下 |

<div class="intuition-box">

<div class="box-label">系统第一性原理 · 层内冰火两重天</div>

PD 分离（[Lecture 06](../lec06-disaggregation/)）解决了“Prefill 计算密集 vs. Decode 访存密集”的**请求阶段级**冲突；但在稀疏 MoE 的 Decode 阶段，冲突被压进了**每一层 Transformer 内部**：Attention 是有状态的 KV 带宽消费者，拒绝大 Batch、痛恨 $\text{TP} > H_{\text{kv}}$ 的 KV 复制；MoE FFN 是无状态的巨型权重矩阵，渴望跨几十张卡汇聚近万 token 跨越 $B_{\min}$。后续三篇 2025 年顶会/前沿系统论文，正是沿**空间维度**、**时间维度**与**单核微架构维度**分别破解这一矛盾。

</div>

---

## 二、交互全景对比：四代大规模 MoE 推理系统范式

面向“Attention KV 带宽/容量壁垒 vs. MoE FFN 稀疏权重算术强度坍塌”的双重约束，分布式 MoE 推理系统分化出四代典型范式：**传统同置 TP+EP**（`GShard / DeepSpeed-MoE`）、**空间解耦**（`MegaScale-Infer`）、**时分重切分**（`Helix Parallelism`）以及**单常驻核融合**（`FlashMoE`）。

<div class="intuition-box">

<div class="box-label">交互实验 · 切换对照四代 MoE 并行范式的架构相变</div>

点击下方交互面板顶部的四个模式按钮，重点观察以下三次关键范式跃迁在 **Attention 布局**、**Expert / FFN 布局**、**通信原语** 与 **最佳适用场景** 四个维度上的结构变化：

1. **从 `传统同置 TP+EP` 切至 `MegaScale-Infer`**：观察 GPU 组织如何从“同组强耦合”拆为“独立 Attention 池 + 独立 Expert 池”，通信从同步阻塞 `All-to-All` 演进为无拷贝点对点 M2N，解决高并发吞吐与异构降本问题。
2. **从 `MegaScale-Infer` 切至 `Helix Parallelism`**：观察策略从“空间拆池”反转为“同池时间轴瞬时重切分”（Attention 用 KVP 序列切分消除 KV 复制 $\leftrightarrow$ FFN 切为 TP / $\text{TP}\times\text{EP}$），并由 HOP-B 掩盖切换通信，战场转向百万 Token 超长上下文实时 Decode。
3. **切至 `FlashMoE`**：观察优化层级下沉至 GPU 算子微架构——以单 Persistent Kernel 与设备发起的 NVSHMEM/RDMA 彻底消除 Host 发射与块同步屏障，成为可与高层集群拓扑正交叠加的底层加速引擎。

</div>

<div data-widget="cs349d-moe-disagg"></div>

下表从架构层级、并行拓扑、通信原语与硬件适用域给出四代范式的完整工程对照：

| 对比维度 | GShard / DeepSpeed-MoE（同置基准） | MegaScale-Infer（空间解耦） | Helix Parallelism（时分重切分） | FlashMoE（单常驻核融合） |
| :--- | :--- | :--- | :--- | :--- |
| **文献与年份** | GShard (2020) / DeepSpeed-MoE (2022) | ByteDance (`2504.02263`, 2025.04) | NVIDIA (`2507.07120`, 2025.07) | Aimuyo et al. (`2506.04667`, 2025.06) |
| **GPU 资源组织** | Attention 与 Expert 绑定在同组 GPU | 物理拆分为独立 Attention 池（$M$）与 FFN 池（$N$） | 同一批 $N$ 卡高带宽域，层内按阶段切换切分语义 | 同组 GPU 内部，面向 MoE 层片上微架构融合 |
| **Attention 并行** | 与 FFN 共享 TP/DP（$\text{TP} > H_{\text{kv}}$ 时 KV 复制） | 独立池按 DP / 低 TP 水平扩展，无巨型专家占位 | $\text{TP}_A \times \text{KV-P}_A$ 序列切分 KV，$1\times$ 显存 | 依赖外层系统给定 Attention 并行布局 |
| **MoE FFN 并行** | 同置 TP+EP，局部批大小受本地 KV 显存压制 | 独立高 EP+DP 池，汇聚全部 $M$ 池 token 跨过 $B_{\min}$ | 原地切为 $\text{TP}_F \times \text{EP}_F$ 并行加载专家权重 | 单一 Persistent Megakernel 融合路由与 Grouped GEMM |
| **核心隐藏机制** | 静态 Capacity Factor 块同步执行 | **Ping-Pong 微批流水** + 异构 GPU 混部 | **KVP LSE 规约（$O(1)$ in $S$）** + **HOP-B 批间重叠** | **CTA/Warp 角色特化** + 瓦片级 Dispatch-Compute-Combine |
| **通信原语** | 传统 NCCL `All-to-All`（Host 同步屏障） | 定制无拷贝点对点 **M2N** RDMA/NVLink 库 | NVLink 域内轻量级 LSE 规约与 All-to-All 重分布 | **设备发起一侧 NVSHMEM / (R)DMA Put/Get**（零填充） |
| **最佳适用战场** | 中小规模 MoE、低并发开发与单机基准 | **中短上下文、超高并发**、追求极限每美元吞吐 | **十万～百万 Token 超长上下文**、严苛实时 TTL | **高速互联域极低延迟 MoE 算子层**（消灭软件栈税） |

---

## 三、必读论文一：MegaScale-Infer（ByteDance）

**文献出处**：Ruidong Zhu, Ziheng Jiang, Chao Jin, Peng Wu, Cesar A. Stuardo 等（ByteDance），*MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism*, 2025 年 4 月，[`arXiv:2504.02263`](https://arxiv.org/abs/2504.02263)。

### 3.1 设计动机：打破层内三重刚性耦合

[Lecture 06](../lec06-disaggregation/) 中的 DistServe 与 Splitwise 将解耦推进到**请求阶段级**（Prefill vs. Decode），但 Decode 池内部仍将 Attention 与 MoE FFN 同置在相同 GPU 上，遗留三重刚性耦合：
1. **批大小耦合**：单实例 Attention 受 HBM 中 KV Cache 容量与 TPOT 上限限制，本地批大小 $B_{\text{local}} \ll B_{\min}$，导致 FFN 专家矩阵乘被死锁在 Memory-Bound；
2. **并行拓扑耦合**：Attention 偏好高 DP 与低 TP（避免通信与 KV 复制），而数百专家的 FFN 偏好高 EP 与超大全局批次，同置架构无法同时满足两者；
3. **同构硬件耦合**：无法将高显存带宽性价比机型配给 Attention、将高 Tensor Core 算力机型配给 FFN。

**MegaScale-Infer** 提出 **Disaggregated Expert Parallelism**（分离式专家并行），首次将解耦粒度下沉至**单个 Transformer 层内部（Intra-Layer Attention/FFN Disaggregation）**。

### 3.2 四大核心系统机制

#### 1. Attention 池与 FFN 池物理分离及全局 Token 汇聚
- **Attention 节点池（$M$ 个节点）**：仅存储参数量极小的 $Q/K/V/O$ 投影权重与动态 KV Cache，彻底卸下数百 GB 的 MoE 专家权重包袱。释放出的 HBM 全部用于 KV Cache，使单卡并发请求数成倍扩大，并沿 **DP**（配合极小 TP）独立水平扩展。
- **FFN / Expert 节点池（$N$ 个节点）**：仅驻留 MoE 专家权重，无需为任何请求的 KV Cache 预留显存。采用高宽度 **EP + DP** 布局，**汇聚来自全部 $M$ 个 Attention 节点的激活 token**，使进入单个专家的有效批大小突破 $B^*_{\text{dense}}$：

$$B_{\text{global}} = \sum_{j=1}^{M} B_j, \qquad B_{\text{exp}} = \frac{k}{E} \sum_{j=1}^{M} B_j \ge B^*_{\text{dense}}$$

#### 2. Ping-Pong Pipeline Parallelism（乒乓微批流水线）
层内物理拆池的直接代价是：每一层 Transformer 都必须经历 `Attn -> Dispatch -> FFN -> Combine` 跨池闭环。若整批 $B$ 串行执行，两侧 GPU 将各自闲置超过 $50\%$。MegaScale-Infer 将活跃批次 $B$ 均匀切分为 $m$ 个微批（典型取 $m = 2$，即 $\mu_0, \mu_1$，各含 $B/2$ 个 token），在双池间交替穿梭：

```text
[Attention 池: M 个节点 (DP 扩展, 高 HBM/$)]   [全双工 M2N RDMA/NVLink]   [FFN/Expert 池: N 个节点 (高 EP+DP, 高 TFLOPS/$)]
 仅存 Q/K/V/O + KV Cache (单卡并发翻倍)         无 GPU-CPU 拷贝/无全局屏障  仅存 MoE 专家权重, 汇聚全部 M 池 tokens -> 跨越 B_min

时间轴 t
  t0  |==== Attn(μ0) ====|
  t1  |==== Attn(μ1) ====|--- M2N Dispatch(μ0) --->|
  t2  |  (气泡 <= 2T_c)  |--- M2N Dispatch(μ1) --->|==== FFN Experts(μ0) ====|
  t3  |==== Attn_L+1(μ0)=|<-- M2N Combine(μ0) -----|==== FFN Experts(μ1) ====|
  t4  |==== Attn_L+1(μ1)=|--- M2N Dispatch(μ0) --->|<-- M2N Combine(μ1) -----|
```

当 FFN 池执行 $\mu_0$ 的专家 GEMM 时，Attention 池处理 $\mu_1$，全双工网络链路同步并发推进 $\mu_1$ 的 Dispatch 与 $\mu_0$ 的 Combine，将跨池通信深度压入计算阴影。

#### 3. 异构硬件部署（Heterogeneous Deployment）
由于两池物理隔离，集群可直接按任务画像混配异构 GPU：为显存容量与带宽敏感的 Attention 池配备高 $\text{GB/\$}$ 与高 $\text{TB/s/\$}$ 机型，为汇聚大 Batch 后重返计算密集的 FFN 池配备高 FP8/BF16 $\text{TFLOPS/\$}$ 机型，再由离线性能画像器求解最优节点数比 $M:N$ 与每侧并行度，实现单位硬件成本吞吐最大化。

#### 4. 定制高性能 M2N 通信库
Attention 池（$M$ 节点）与 FFN 池（$N$ 节点）间的激活传输呈**非对称、多对多（M-to-N）、稀疏动态路由**特征。直接复用面向训练期对称通信组设计的传统 NCCL 集合原语（`All-to-All` / `ncclSend/Recv`）会引入三类严重延迟税：
1. **通信组初始化开销**：面对非对称路由组合或弹性扩缩容重构子通信域代价高昂；
2. **冗余的 GPU-to-CPU 拷贝**：控制面搬运路由元数据与发送偏移量频繁触发设备到主机同步拷贝；
3. **隐式跨池 GPU 全局同步屏障**：集体通信语义令整个微批被最慢链路锁死。

MegaScale-Infer 基于底层 RDMA 与 NVLink 定制实现轻量级 **M2N 点对点通信库**，彻底去除上述三类开销，将逐层微批往返尾延迟压至亚毫秒级。

### 3.3 数学建模：Ping-Pong 周期方程、通信隐藏界与微批数 $m$ 的双边约束

<div class="formula-card">

<div class="box-label">公式推导 · $m$ 微批 Ping-Pong 单层周期、隐藏条件与过细切分坍塌界</div>

设全局批次 $B$ 切分为 $m$ 个微批（每微批 $b = B / m$ 个 token），单微批在 Attention 池与 FFN 池的执行耗时分别为 $T_{\text{attn}}(b)$ 与 $T_{\text{ffn}}(b)$。单向 M2N 传输（Dispatch 或 Combine）耗时为：

$$T_{\text{comm}}(b) = \alpha_{\text{net}} + \frac{V(b)}{\text{BW}_{\text{net}}}$$

其中 $\alpha_{\text{net}}$ 为固定网络协议启动延迟，$V(b) \propto b \cdot d_{\text{model}} \cdot b_a \cdot k_{\text{eff}}$ 为跨池激活字节数（$k_{\text{eff}} \le k$ 为单 token 去重后的目标专家节点数）。在全双工网络支持 Dispatch 与 Combine 并发的稳态流水下，单层完成全部 $m$ 个微批的周期 $T_{\text{layer}}(m)$ 受三条独立下界约束：
1. **Attention 池串行吞吐下界**：Attention 池必须依次算完 $m$ 个微批，至少耗时 $m \, T_{\text{attn}}(B/m)$；
2. **FFN 池串行吞吐下界**：FFN 池必须依次算完 $m$ 个微批，至少耗时 $m \, T_{\text{ffn}}(B/m)$；
3. **单微批闭环数据依赖下界**：微批 $\mu_0$ 必须在完成本层完整闭环（$\text{Attn} \to \text{Dispatch} \to \text{FFN} \to \text{Combine}$）后才能进入下一层第 $L+1$ 层的 Attention 计算，故循环周期不能短于单微批完整往返耗时 $T_{\text{attn}}(B/m) + T_{\text{ffn}}(B/m) + 2 \, T_{\text{comm}}(B/m)$。

综合三条紧约束，得一般 $m$ 微批下的精确单层稳态周期：

$$T_{\text{layer}}(m) = \max\!\Big(m \, T_{\text{attn}}(B/m),\;\; m \, T_{\text{ffn}}(B/m),\;\; T_{\text{attn}}(B/m) + T_{\text{ffn}}(B/m) + 2 \, T_{\text{comm}}(B/m)\Big)$$

对比无流水（$m = 1$）时的 $T_{\text{layer}}(1) = T_{\text{attn}}(B) + T_{\text{ffn}}(B) + 2 T_{\text{comm}}(B)$，直接导出三条工程设计准则：

**准则 1（异构节点配比 $M:N$ 平衡条件）**：
为消除任一节点池的持续空转，调节节点配比 $M:N$ 使前两项相等：

$$T_{\text{attn}}(B/m;\, M) \approx T_{\text{ffn}}(B/m;\, N) = t$$

**准则 2（通信完全隐藏的下界条件）**：
在平衡点 $T_{\text{attn}} = T_{\text{ffn}} = t$ 下，令单微批闭环耗时不超过计算池饱和周期 $2 t + 2 T_{\text{comm}}(B/m) \le m \, t$：
- 当 $m = 2$ 时，网络本身不成为流水平颈的条件为 $T_{\text{comm}}(B/2) \le \max\!\big(T_{\text{attn}}(B/2), T_{\text{ffn}}(B/2)\big)$，关键路径暴露气泡至多为 $2 T_{\text{comm}}(B/2)$，较 $m = 1$ 已压缩近半；只要 $T_{\text{comm}}(B/2) \ll t$，利用率即逼近 $100\%$；
- 当 $m \ge 3$ 时，实现理论**零气泡完全隐藏双程通信**的精确条件为：

$$2 \, T_{\text{comm}}(B/m) \le (m - 2) \, t \quad \Longleftrightarrow \quad m \ge 2 + \frac{2 \, T_{\text{comm}}(B/m)}{t}$$

**准则 3（微批数 $m$ 的严格上界——防止重返 Memory-Bound）**：
每将批次切分为 $m$ 份，每个微批送入单个专家的期望 token 数同步缩水为 $B_{\text{exp}}(m) = \frac{B \cdot k}{m \cdot E}$。要保住 FFN 池停留在计算受限区（$B_{\text{exp}}(m) \ge B^*_{\text{dense}}$），微批数必须满足双边甜点区间：

$$2 \le m \le \left\lfloor \frac{B \cdot k}{E \cdot B^*_{\text{dense}}} \right\rfloor$$

一旦 $m$ 越过上界，$B_{\text{exp}}(m) < B^*_{\text{dense}}$，单微批 FFN 耗时卡死在完整专家权重 HBM 读取耗时 $T_{\text{weight-load}}$ 上而不再随 $m$ 缩小，单层总耗时暴增为 $m \cdot T_{\text{weight-load}}$——相当于**每层把巨型专家权重白白重读 $m$ 遍**；同时由二项分布标准差 $\sigma / \mu \propto 1 / \sqrt{B_{\text{exp}}(m)} \propto \sqrt{m}$，微批越细，单微批路由偏斜波动越剧烈。因此生产配置通常严格限定在 $m \in \{2, 3, 4\}$。

</div>

### 3.4 实测收益、结构性局限与研讨课批判分析

- **实测收益**：在论文针对大规模 MoE 模型的端到端评测中，MegaScale-Infer 相对现有 SOTA MoE 推理系统取得最高 **$1.90\times$ 的单 GPU 吞吐量提升**，并借助异构 GPU 混部进一步压低每百万 token 推理成本。
- **三大结构性局限**：
  1. **逐层跨节点网络流量放大**：不同于 PD 分离（[Lecture 06](../lec06-disaggregation/)）仅在请求切换时迁移一次 KV Cache，Attention-FFN 分离要求**每一层 Transformer 都跨节点往返传输激活张量**（以 61 层的 DeepSeek-V3 为例，每生成 1 个 token 需跨池往返 122 次），对集群 RDMA 带宽、交换机收敛比与网络尾抖动高度敏感；
  2. **上下文长度波动导致静态 $M:N$ 配比漂移**：Attention 耗时随历史长度 $S$ 线性增长，而 FFN 耗时与 $S$ 无关。当线上流量从 $S = 2\text{K}$ 短对话骤变为 $S = 128\text{K}$ 长推理链时，静态物理配比 $M:N$ 迅速失衡，必须辅以类似 NVIDIA Dynamo **SLA-Driven Planner**（见 [Lecture 06](../lec06-disaggregation/)）的在线弹性重分配或按上下文长度分流；
  3. **热专家 Straggler 与 $M \times N$ 故障域耦合**：若某微批大量 token 凑巧路由至同一热专家节点，该单点尾延迟直接拖垮整个 Ping-Pong 流水；同时多对多强依赖要求 M2N 通信面具备单 FFN 节点宕机时的路由重映射与容错隔离能力。

---

## 四、必读论文二：Helix Parallelism（NVIDIA）

**文献出处**：Nidhi Bhatia, Ankit More, Ritika Borkar, Tiyasa Mitra, Ramon Matas 等（NVIDIA），*Helix Parallelism: Rethinking Sharding Strategies for Interactive Multi-Million-Token LLM Decoding*, 2025 年 7 月，[`arXiv:2507.07120`](https://arxiv.org/abs/2507.07120)。

### 4.1 百万 Token 实时交互解码与双 HBM 带宽墙

当工作负载转向 **100K～1M+ Token 超长上下文实时交互解码**（如整仓库代码 Agent、DeepSeek-R1 超长思维链）并受制于严苛 **Token-to-Token Latency（TTL）** SLO 时，MegaScale-Infer 每层跨机往返的固定延迟很难压入极致预算，且急剧膨胀的 $S$ 会迅速击穿静态 $M:N$ 平衡。

此时交互式 Decode 正面撞上两堵严酷的 HBM 带宽墙：
1. **巨型 FFN / MoE 权重读取墙**：为将单步 TTL 压低到数十毫秒以内，必须将庞大的 FFN 或 MoE 专家权重切分到大量 GPU 上并行读取，迫切要求高宽度张量并行（$\text{TP}$）或混合张量专家并行（$\text{TP} \times \text{EP}$）；
2. **百万级历史 KV Cache 读取墙**：单请求百万 token 的 KV Cache 可达数十 GB，每步生成仅输出 1 个新 token 却必须全量扫描历史 KV，DRAM 读取量随 $B \cdot S$ 线性膨胀。

然而现代主力模型普遍采用 **GQA**（Grouped-Query Attention，$H_{\text{kv}} \ll H_q$）、**MQA**（$H_{\text{kv}} = 1$）或 **MLA**（Multi-Head Latent Attention，如 DeepSeek-R1 将每 token KV 压缩为单一共享潜向量 $c_t^{KV}$ 与解耦 RoPE 键 $k_t^R$，等效 $H_{\text{kv}} = 1$，见 [Lecture 11](../lec11-hybrid-llms/)）。一旦为了加速 FFN 权重读取而将传统头切分 $\text{TP}$ 拉升至 $\text{TP} > H_{\text{kv}}$，Attention 阶段立刻爆发灾难性的 **KV Cache 复制膨胀**。

### 4.2 数学推导：$\text{Dup}_{\text{TP}}$ 复制灾难、Helix KVP $1\times$ 效率与 LSE 精确合并

<div class="formula-card">

<div class="box-label">公式推导 · 传统 TP 的 $\text{TP}/H_{\text{kv}}$ 倍 KV 复制与 Helix KVP 精确等价证明</div>

设某层 Transformer 有 $H_q$ 个 Query 头、$H_{\text{kv}}$ 个 KV 头（每头维度 $d_h$，精度 $b_{\text{kv}}$ 字节），当前批大小 $B$、历史序列长度 $S$。该层逻辑上应存储的总 KV 字节数为：

$$M_{\text{KV,total}} = 2 \, B \, S \, H_{\text{kv}} \, d_h \, b_{\text{kv}}$$

（对于 DeepSeek-R1 的 MLA，每 token 仅存维度 $d_{\text{MLA}} = d_c + d_r$ 的共享压缩向量，逻辑总量为 $M_{\text{KV,total}} = B S d_{\text{MLA}} b_{\text{kv}}$，等效 $H_{\text{kv}} = 1$。）

**1. 传统头切分 TP 的双杀后果**

传统 TP 沿注意力头维切分，每张 GPU 负责 $H_q / \text{TP}$ 个 Query 头，并必须在本地 HBM 保存对应 KV 头的完整长度 $S$ 序列：
- 当 $\text{TP} \le H_{\text{kv}}$ 时，每卡存 $H_{\text{kv}} / \text{TP}$ 个独立 KV 头，全集群总占存为 $1 \times M_{\text{KV,total}}$；
- 当 $\text{TP} > H_{\text{kv}}$ 时，同一个 KV 头对应的 $H_q / H_{\text{kv}}$ 个 Query 头被拆散到 $\text{TP} / H_{\text{kv}}$ 张不同 GPU 上，每张卡都被迫完整保留至少 $1$ 个 KV 头（占存 $M_{\text{KV,total}} / H_{\text{kv}}$）。全集群实际 KV 存储膨胀为：

$$M_{\text{KV,cluster}}^{\text{TP}} = \text{TP} \cdot \frac{M_{\text{KV,total}}}{H_{\text{kv}}} = \frac{\text{TP}}{H_{\text{kv}}} \cdot M_{\text{KV,total}} \implies \text{Dup}_{\text{TP}} = \max\!\left(1,\; \frac{\text{TP}}{H_{\text{kv}}}\right)$$

以 DeepSeek-R1（MLA 等效 $H_{\text{kv}} = 1$）部署于 $32$ 卡 Blackwell NVLink 域执行 $\text{TP} = 32$ 为例：集群将同一份百万 token KV Cache **冗余复制 32 份**，直接把最大并发批大小砍掉 $32\times$；且每张卡每步仍独自读取完整长度 $S$ 的 KV，单卡 KV 读取耗时在 $\text{TP} > H_{\text{kv}}$ 后彻底停止随卡数扩展（$T_{\text{KV-read}} \propto 1 / \min(\text{TP}, H_{\text{kv}})$）。

**2. Helix KVP 恢复 $1\times$ 显存效率与线性带宽扩展**

Helix 在 Attention 阶段将同一组 $N$ 张 GPU 组织为二维网格 $N = \text{TP}_A \times \text{KV-P}_A$，强制满足 $\text{TP}_A \le H_{\text{kv}}$（沿头维切分，零复制），其余全部维度 $\text{KV-P}_A = N / \text{TP}_A$ 用于 **KV Parallelism（沿序列长度维 $S$ 切分历史 KV Cache）**。每张 GPU 仅存储与读取 $H_{\text{kv}} / \text{TP}_A$ 个 KV 头的 $S / \text{KV-P}_A$ 序列分片：

$$M_{\text{KV,GPU}}^{\text{Helix}} = \frac{M_{\text{KV,total}}}{\text{TP}_A \cdot \text{KV-P}_A} = \frac{M_{\text{KV,total}}}{N} \implies M_{\text{KV,cluster}}^{\text{Helix}} = 1 \times M_{\text{KV,total}}$$

全集群冗余严格降至 $1\times$ 物理下界，且单卡 KV HBM 读取耗时随全部 $N$ 张卡线性缩减 $N\times$。

**3. 分布式在线 Log-Sum-Exp（LSE）规约的严格代数等价证明**

将完整历史序列索引集 $\mathcal{S} = \{1, \dots, S\}$ 划分为 $\text{KV-P}_A$ 个互不相交的分片 $\mathcal{S} = \bigsqcup_{r=1}^{\text{KV-P}_A} \mathcal{S}_r$。对单个 Query 头向量 $q$，令注意力打分 $s_j = \frac{q^\top k_j}{\sqrt{d_h}}$。各 KVP Rank $r$ 仅访问本地分片 $\mathcal{S}_r$，计算局部对数配分标量 $\text{LSE}_r$ 与局部归一化输出 $O_r$：

$$\text{LSE}_r = \log \sum_{j \in \mathcal{S}_r} e^{s_j}, \qquad O_r = \frac{\sum_{j \in \mathcal{S}_r} e^{s_j} v_j}{\sum_{j \in \mathcal{S}_r} e^{s_j}} = e^{-\text{LSE}_r} \sum_{j \in \mathcal{S}_r} e^{s_j} v_j$$

规约阶段计算全局配分对数与加权合并输出：

$$\text{LSE}_{\text{global}} = \log \sum_{r=1}^{\text{KV-P}_A} e^{\text{LSE}_r}, \qquad O_{\text{global}} = \sum_{r=1}^{\text{KV-P}_A} e^{\text{LSE}_r - \text{LSE}_{\text{global}}} \, O_r$$

**展开验证严格等价性**：
1. 配分项还原：$e^{\text{LSE}_{\text{global}}} = \sum_{r=1}^{\text{KV-P}_A} e^{\text{LSE}_r} = \sum_{r=1}^{\text{KV-P}_A} \sum_{j \in \mathcal{S}_r} e^{s_j} = \sum_{j \in \mathcal{S}} e^{s_j}$；
2. 输出项还原：

$$O_{\text{global}} = e^{-\text{LSE}_{\text{global}}} \sum_{r=1}^{\text{KV-P}_A} e^{\text{LSE}_r} \left(e^{-\text{LSE}_r} \sum_{j \in \mathcal{S}_r} e^{s_j} v_j\right) = \frac{\sum_{r=1}^{\text{KV-P}_A} \sum_{j \in \mathcal{S}_r} e^{s_j} v_j}{\sum_{j \in \mathcal{S}} e^{s_j}} = \sum_{j \in \mathcal{S}} \text{Softmax}(s)_j \, v_j$$

这与 [Lecture 10](../lec10-efficient-attention/) 中 FlashAttention Online Softmax 的数值稳定重标定完全同源（实际实现中先减去全局最大值 $m_{\text{global}} = \max_r \text{LSE}_r$ 防溢出）。最关键的复杂度不变量在于：**每步规约仅传输 $(O_r, \text{LSE}_r)$，通信量为 $O(B \cdot H_q \cdot d_h)$，与百万级序列长度 $S$ 完全无关（$O(1)$ in $S$）**！

</div>

### 4.3 同池时分重切分（Temporal Re-Sharding）与 HOP-B 批间重叠

与 MegaScale-Infer 在空间上拆分两套独立机器池截然相反，**Helix Parallelism 让同一组 $N$ 张全互联 GPU（如 Blackwell NVL32/NVL72 NVLink 域）在每一层内部沿时间轴瞬时切换并行语义**：

$$N = \text{TP}_A \times \text{KV-P}_A = \text{TP}_F \times \text{EP}_F$$

- **阶段 A（Attention：$\text{TP}_A \times \text{KV-P}_A$）**：每卡仅读取 $1/N$ 历史 KV Cache，彻底消除复制并线性加速 KV 读取；
- **层内切换通信**：通过轻量级 LSE 规约（$O(1)$ in $S$）合并精确注意力输出，并经 NVLink 域内 All-to-All 将激活重分布为 FFN/MoE 目标布局；
- **阶段 B（FFN / MoE：$\text{TP}_F \times \text{EP}_F$，稠密模型为 $\text{TP}_F = N$）**：**原地复用完全相同的 $N$ 张 GPU** 加载专家或 FFN 权重，无跨池等待、零空闲 GPU；
- **HOP-B（Batchwise Overlap，批间流水重叠）**：在几十毫秒的实时 TTL 预算下，若在每层关键路径上串行等待 LSE 规约与布局切换通信，仍会侵蚀加速比。HOP-B 将当前活跃 Decode 批次拆分为微批 $b_0, b_1$，驱动独立的 Compute Stream 与 Communication Stream 异步并发——当 Compute Stream 执行 $b_1$ 的 Attention 或 $b_0$ 的 FFN 时，Communication Stream 后台同步完成 $b_0$ 的 LSE 规约与 All-to-All 重分布，将切换通信深度掩盖在计算阴影内：

```text
同一组 N 张全互联高带宽 GPU (例如 N = 32, Blackwell NVLink 域, 零空闲 GPU, 1x KV 显存效率)

[阶段 A: Attention (TP_A x KV-P_A)]      [层内瞬时重切分 + LSE 规约]       [阶段 B: MoE FFN (TP_F x EP_F)]
 例如 MLA 下 TP_A = 1, KV-P_A = 32        通信量 O(B * Hq * dh), 与 S 无关  例如 TP_F = 4, EP_F = 8 (4 x 8 = 32)
 每卡仅存/读 1/N 长度 KV -> 零复制!                                         原地切分全部专家权重 -> 击穿权重带宽墙

HOP-B 微批异步流水 (Compute Stream vs. Comm Stream):
Compute Stream |== Attn_KVP(b0) ==|== Attn_KVP(b1) ==|== FFN_TPxEP(b0) ==|== FFN_TPxEP(b1) ==|
Comm Stream                       |-- LSE + A2A(b0)->|-- LSE + A2A(b1) ->|-- Combine A2A(b0)->
                                   ^^^^^^^^^^^^^^^^^^^                    ^^^^^^^^^^^^^^^^^^^
                                  (通信与 b1/b0 计算完全重叠隐藏, 守住严苛端到端实时 TTL!)
```

### 4.4 实测收益、空间解耦 vs 时分重切分对比与研讨课辨析

在 NVIDIA Blackwell 平台上针对 **DeepSeek-R1** 多百万 Token 上下文实时交互式解码的评估表明：
- 在**固定批大小**下，Helix Parallelism 相比传统 TP/EP 基线将 **TTL 降低最高 $1.5\times$**；
- 在**相同实时 TTL SLO 预算**下，得益于消除 $\text{TP}/H_{\text{kv}}$ 倍 KV 复制膨胀并并行加速 KV 读取，Helix 支持高达 **$32\times$ 更大的并发批大小**，大幅外推了超长上下文解码的吞吐-延迟帕累托前沿。

<div class="compare-grid">
  <div class="compare-card">
    <h4>MegaScale-Infer（空间解耦）</h4>
    <ul>
      <li><strong>核心哲学</strong>：沿空间轴将 Attention 与 FFN 拆入物理隔离的 $M$ 池与 $N$ 池，支持<strong>异构 GPU 混部</strong>。</li>
      <li><strong>主攻瓶颈</strong>：中短上下文、海量并发下 MoE FFN 算术强度坍塌（跨 $M$ 池汇聚 token 跨越 $B_{\min}$）。</li>
      <li><strong>通信隐藏</strong>：跨池 <strong>Ping-Pong 微批流水</strong> + 定制无拷贝 <strong>M2N</strong> 点对点通信库。</li>
      <li><strong>工程边界</strong>：每层跨节点流量放大（如 61 层往返 122 次）；长上下文波动导致静态 $M:N$ 配比失衡。</li>
    </ul>
  </div>
  <div class="compare-card">
    <h4>Helix Parallelism（时分重切分）</h4>
    <ul>
      <li><strong>核心哲学</strong>：同一组 $N$ 张 GPU 不闲置，在层内子模块边界瞬时切换 $\text{TP}_A \times \text{KV-P}_A \leftrightarrow \text{TP}_F \times \text{EP}_F$。</li>
      <li><strong>主攻瓶颈</strong>：100K–1M+ 超长上下文实时 Decode 下的 <strong>$\text{TP}/H_{\text{kv}}$ 倍 KV 复制膨胀</strong> 与双重 HBM 带宽墙。</li>
      <li><strong>通信隐藏</strong>：序列分片 <strong>KVP + $O(1)$ LSE 规约</strong> + 同池 <strong>HOP-B 批间异步重叠</strong>。</li>
      <li><strong>工程边界</strong>：强依赖域内高带宽互联（如 NVLink）；极低并发（$B = 1$）下 HOP-B 无法按批拆分；不支持跨子模块异构卡。</li>
    </ul>
  </div>
</div>

<div class="intuition-box">

<div class="box-label">跨讲深度辨析 · Helix vs. Arctic Shift Parallelism vs. LoongServe</div>

- **对比 [Lecture 02](../lec02-parallelism/) 的 Arctic Shift Parallelism**：Arctic 面向**随时间变化的整体流量负载**，在低并发延迟优先模式（TP）与高并发/长输入吞吐优先模式（Ulysses 序列并行）之间按时间窗口切换；
- **对比 [Lecture 02](../lec02-parallelism/) 的 LoongServe**：LoongServe 面向**不同请求间的长度异构性**，跨请求动态弹性伸缩序列并行度（Elastic Sequence Parallelism）；
- **Helix Parallelism 的本质独特性**：是在**每一次前向传播的每一层内部、针对同一组请求和同一组 GPU** 执行的确定性子层时分重切分，专治“Attention 需 KVP、MoE FFN 需 $\text{TP}_F \times \text{EP}_F$”的内禀硬件矛盾。
- **研讨课批判思考**：在连续批处理下若混合了 $2\text{K}$ 短请求与 $1\text{M}$ 长请求，全集群统一 KVP 切分会给短请求引入不必要的跨卡规约开销；同时新生成 token 逐 step 追加写入时，paged KV 块必须按轮转（Round-Robin）或均衡分块策略均匀追加至 $\text{KV-P}_A$ 个 Rank，防止序列尾段倾斜至单一 GPU。

</div>

---

## 五、选读前沿：FlashMoE 单常驻核融合微架构

**文献出处**：Osayamen Jonathan Aimuyo, Byungsoo Oh, Rachee Singh, *FlashMoE: Fast Distributed MoE in a Single Kernel*, 2025 年 6 月，[`arXiv:2506.04667`](https://arxiv.org/abs/2506.04667)（开源实现：`github.com/osayamenja/FlashMoE`）。

### 5.1 传统分布式 MoE 软件栈的三重微架构墙

无论集群顶层采用 MegaScale-Infer 还是 Helix，底层主流 `PyTorch + NCCL + 独立 Grouped GEMM` 执行栈在 GPU 微架构层面仍承受三重严重损耗：
1. **CPU 驱动调度与高频核发射税**：单层 MoE 前向需由 Host CPU 依次发射十余个独立内核——Router 投影、Top-$k$ 选通、索引统计、Token 重排（Permute）、Host 发起 NCCL `All-to-All` Dispatch、多专家 Grouped GEMM、逆重排（Unpermute）以及第二次 NCCL `All-to-All` Combine。每次内核边界不仅暴露数微秒至数十微秒 CPU Launch Latency，还迫使中间激活张量反复读写 HBM。
2. **块同步集合通信屏障**（Bulk-Synchronous Barrier）：标准 NCCL `All-to-All` 是 Host 发起的块同步原语。接收端 GPU 必须等待通信组内**最慢节点发送的最后一个 token 包抵达并解除全局屏障**，才能启动哪怕第一个已就绪专家的 GEMM，彻底丧失细粒度任务局部性（Task Locality）。
3. **静态容量因子导致的载荷冗余**（Payload Bloat）：传统静态对称 `All-to-All` 依赖固定 Capacity Factor（$\text{CF} > 1$）预留定长缓冲区，大量无效零填充（Zero-Padding）字节白白挤占宝贵的 NVLink / RDMA 带宽。

### 5.2 核心设计：完全 GPU 常驻单一持久巨核（Single Persistent Megakernel）

FlashMoE 通过原则性的**内核-网络硬件协同设计**（Kernel-Hardware Co-design），将整个分布式 MoE 层彻底下沉为**完全驻留 GPU 的单一持久内核**：

```text
传统分布式 MoE 软件栈 (Host 串行驱动 + 块同步屏障 + 静态零填充):
[CPU Launch Router] -> [Permute] -> [NCCL All-to-All + 全局同步屏障!!] -> [Grouped GEMM] -> [NCCL All-to-All]
  (十余次核切换, 中间张量反复落盘 HBM)     (最慢尾包拖死全部最快专家, Zero-Padding 占满链路带宽)

FlashMoE (单一常驻 GPU Persistent Megakernel + 设备发起一侧 NVSHMEM RMA):
[CPU 每层仅 Launch 1 次持久核]
  ├── Producer / Comm Warps: 核内 Top-k 路由 -> 紧凑打包真实命中 Token (零填充!) -> Device-Initiated NVSHMEM Put
  │                                                                                       │ (单专家单个 GEMM Tile 一到即触发!)
  └── Compute Warps (Tensor Core): <--- 片上任务队列动态唤醒 <--- Tile-Ready Flag ────────┘
        └── 立即执行该 Tile 的 Grouped GEMM -> 算完立刻由一侧 NVSHMEM Put 写回源 GPU 完成 Combine
```

三大核心机制环环相扣：
1. **全阶段单核融合**：Host CPU 每层仅发起一次内核启动，内核内部对线程块（CTA）与 Warp 进行职责特化（Role Specialization），由片上调度器在 Shared Memory 与寄存器级维护任务队列，融合 Routing、Dispatch、Grouped GEMM 与 Combine，消除中间张量 HBM 往返读写与 CPU 发射气泡。
2. **设备发起的一侧 NVSHMEM / (R)DMA 通信**：抛弃 Host 驱动的块同步 NCCL `All-to-All`，改由 GPU 线程直接在核内调用 **Device-Initiated One-Sided Put/Get**，全程零 CPU 介入、零跨卡全局屏障；仅发送真实路由命中的有效 token，**零填充载荷压缩率**严格等于：

$$\text{有效带宽节省比例} = \frac{\text{CF} \cdot B k - B k}{\text{CF} \cdot B k} = 1 - \frac{1}{\text{CF}}$$

   当传统框架取 $\text{CF} = 1.5$ 时，FlashMoE 直接砍掉 **$33.3\%$** 的冗余网络载荷；热专家偏斜迫使传统框架取 $\text{CF} = 2.0$ 时，节省比例高达 **$50\%$**。
3. **瓦片级细粒度流水线**（Tile-Level Pipelining）：接收端无需等待全量 Dispatch 结束，只要某专家的一个计算瓦片（GEMM Tile）所需 token 抵达本地并置位 Tile-Ready 标志，片上调度器立刻唤醒 Compute Warps 执行该 Tile 的 Tensor Core 计算，算完立刻经一侧 Put 写回源 GPU，在瓦片粒度实现 Dispatch、Compute 与 Combine 的三向真正并发。

### 5.3 实测突破与跨机工程边界

- **8 卡 H100 实测突破**：在 **8×H100 节点**、高达 **128 个专家与 16K token 序列**的基准评测中，FlashMoE 相对 SOTA 分布式 MoE 基线取得最高 **$9\times$ GPU 利用率提升**、**$6\times$ 更低端到端延迟**、**$5.7\times$ 更高吞吐量**以及 **$4\times$ 更优计算-通信重叠效率**。最具说服力的对照在于：**FlashMoE 运行在 FP32 精度下，而对比基线使用 FP16 精度**——直接证明在稀疏分布式 MoE 中，软件栈的同步屏障、Host 核发射与填充通信税远比算术精度本身更具决定性。
- **工程边界与局限**：
  1. **SM 与寄存器切分复杂度高**：将通信搬运 Warp 与 Tensor Core 计算 Warp 共置进同一持久内核，会显著推高寄存器压力并引发复杂的 SM 静态/动态配比调优门槛；
  2. **跨机多节点扩展挑战**：单机 8 卡 NVLink 域内 NVSHMEM 一侧访存具备极低延迟与强内存一致性；若直接外推至跨越数十台机器（如 64–256 卡 EP）的 InfiniBand 集群，成千上万 GPU 线程并发敲击网卡队列对（QP）会触发网卡门铃（Doorbell）争用、网络乱序到达与跨机拥塞控制难题。

---

## 六、四篇文献全景对照、生产集群组合与 MiniEngine 映射

### 6.1 Lecture 12 四篇文献系统设计全景矩阵

| 对比维度 | Original MoE (`1701.06538`) | MegaScale-Infer (`2504.02263`) | Helix Parallelism (`2507.07120`) | FlashMoE (`2506.04667`) |
| :--- | :--- | :--- | :--- | :--- |
| **优化层级** | 算法与门控层（ICLR 2017） | 集群空间拓扑与异构调度层 | 同池层内时分并行层 | GPU 单持久内核微架构层 |
| **核心针对瓶颈** | 门控塌缩与 Shrinking Batch 批萎缩 | Attention/FFN 耦合导致 Decode FFN 极度 Memory-Bound | 超长上下文下 $\text{TP} > H_{\text{kv}}$ 的 KV 复制灾难与双带宽墙 | CPU Launch 税、块同步 `All-to-All` 屏障与静态填充冗余 |
| **关键技术机制** | Noisy Top-$k$ 门控、Importance & Load $\text{CV}^2$ 双损失、DP+EP | Attention ($M$) / FFN ($N$) 物理拆池、Ping-Pong 流水、异构混部 | 同池 $N = \text{TP}_A \times \text{KV-P}_A = \text{TP}_F \times \text{EP}_F$ + LSE 规约 + HOP-B | 单持久核融合 Routing / Dispatch / GEMM / Combine + 瓦片级流水 |
| **通信原语** | 训练期 DP/EP 混合集合通信 | 定制无拷贝点对点 **M2N** RDMA/NVLink 库 | NVLink 域 $O(1)$ LSE 规约 + 批间重叠重分布 | **设备发起一侧 NVSHMEM / (R)DMA Put/Get** |
| **KV 复制倍数** | N/A（堆叠 LSTM 时代） | $1\times$（Attention 池按 DP/低 TP 独立扩展） | **$1\times$**（KVP 序列切分彻底消除 KV 冗余） | 取决于外层 Attention 并行布局 |
| **代表实测收益** | 参数容量扩 $>1000\times$（达 137B） | 单卡吞吐最高 **$1.90\times$** | 固定批 TTL 降 **$1.5\times$**；同 SLO 下批容量扩 **$32\times$** | 利用率 **$9\times$**、延迟降 **$6\times$**、吞吐 **$5.7\times$**（FP32 vs FP16） |

### 6.2 生产级超大规模 MoE 集群三层正交组合

三项 2025 年系统创新并非互斥竞争，而是在生产集群中构成清晰的三层正交组合架构：

| 业务与集群特征 | 推荐生产架构组合 | 核心第一性原理依据 |
| :--- | :--- | :--- |
| **所有超大规模在线集群最外层** | **PD 物理分离**（[Lecture 06](../lec06-disaggregation/) DistServe / Dynamo） | 首先根除长 Prefill 对 Decode 的 Generation Stall 与阶段级并行耦合 |
| **高并发、中短上下文、极限追求 \$/Token** | **MegaScale-Infer 异构空间解耦** + 机内 **FlashMoE** 加速 FFN 池 | 跨 $M$ 个高显存性价比 Attention 节点汇聚 token 跨越 $B_{\min}$；异构配比降 TCO |
| **100K–1M+ 超长上下文、紧实时 TTL SLO** | **Helix Parallelism**（NVLink 域内 KVP $\leftrightarrow$ $\text{TP}_F \times \text{EP}_F$ + HOP-B）+ **FlashMoE** | 消除 $\text{TP}/H_{\text{kv}}$ 倍 KV 复制并线性加速 KV 读取；免去每层跨机 RDMA 往返 |
| **单机 8 卡高速 NVLink 域、小批量低延迟** | **同置小规模 EP** + **FlashMoE** 单常驻内核 | 绕过主机发射与块同步屏障，在单机全互联域内压榨最后微秒级尾延迟 |

### 6.3 与课程实战引擎 `CS349D-MiniEngine` 的代码演进映射

课程实战代码库 `CS349D-MiniEngine` 当前面向单卡稠密基准模型 **Qwen3-4B**（36 层、`hidden_size = 2560`、`num_attention_heads = 32`、`num_key_value_heads = 8`、`head_dim = 128`，见 [Milestone 2](../milestone2-paged-kv/) 与 [Milestone 3](../milestone3-chunked-radix/)）。若将其横向扩展为分布式稀疏 MoE 推理引擎（如部署 Qwen3-MoE 或 DeepSeek-V3/R1，可作为 [Milestone 4](../milestone4-advanced/) Track 3 开放赛道方向），本讲核心规律直接对应三处架构改造：

1. **模型定义与分页上下文（`miniengine/model.py`）**：
   - 将 `TransformerBlock` 内的稠密 SwiGLU `MLP`（`gate_proj` / `up_proj` / `down_proj`）替换为 `RouterLinear` + Top-$k$ 选通 + Grouped Expert GEMM；
   - 由于 Qwen3 配置了 `num_key_value_heads = 8`，一旦张量并行度突破 $\text{TP} > 8$，现有 `FlashInferContext`（依赖全局 `kv_indptr`、`kv_indices`、`kv_last_page_len`）将立即触发 **Helix 揭示的 $\text{TP}/8$ 倍 KV 复制膨胀**，必须引入按序列位置分片的跨 Rank 页表与在线 LSE 规约逻辑。
2. **调度引擎微批配对（`miniengine/scheduler.py` 与 `miniengine/engine.py`）**：
   - 当前 `Scheduler._step_paged` 每步构造单一扁平 Decode 批次驱动 `Engine.paged_batched_decode`。无论落地 **MegaScale-Infer Ping-Pong** 还是 **Helix HOP-B**，调度器都必须升级为**微批配对切分**（Micro-batch Pairing），在每轮调度时使 $\mu_0, \mu_1$ 的序列长度和与计算负载近似均衡，才能用双 CUDA Stream 彻底掩盖跨池或重切分通信。
3. **小批量算子发射路径（`miniengine/engine.py`）**：
   - 在 `CudaGraphRunner` 与单机多卡 EP 模式下，若逐层由 Python 侧依次调用路由、Permute、`all_to_all_single` 与分组 GEMM，小批 Decode 会迅速陷入 CPU Launch Bound；引入 **FlashMoE 风格的单一持久内核** 可从根源上消除高频内核发射与隐式全局屏障。

---

## 七、定量实战演练与工程自测

{% details 演练 1：DeepSeek-V3 级 MoE 临界批大小 $B_{\min}$ 与 MegaScale-Infer 最小节点配比 %}

**题目**：某类 DeepSeek-V3 架构 MoE 模型每层包含 $E = 256$ 个路由专家，每次激活 $k = 8$ 个专家。集群采用 NVIDIA H100 SXM（FP8 有效计算峰值按 $F_{\text{eff}} = 1{,}400\text{ TFLOPS}$、HBM3 有效带宽按 $M_{\text{eff}} = 2.8\text{ TB/s}$ 计，权重精度 $b_w = 1\text{ Byte}$）。设线上请求平均上下文长度 $S = 8{,}192$ tokens，每 token 跨全模型的 MLA KV Cache 占用为 $70\text{ KiB}$；单张 80 GB H100 在扣除权重与运行时开销后，用于 KV Cache 的可用显存为 $40\text{ GiB}$（传统同置部署）或 $68\text{ GiB}$（MegaScale-Infer 纯 Attention 节点）。

1. 计算该模型在 H100 FP8 下进入计算受限区所需的**单专家临界批大小 $B^*_{\text{dense}}$** 与**全局最小批大小 $B_{\min}$**；
2. 采用 MegaScale-Infer 时，至少需要多少张纯 Attention 节点 $M_{\min}$ 才能使 FFN 池跨过 $B_{\min}$？定量对比传统 8 卡同置副本的 Tensor Core 利用率。

**完整解答**：

1. **硬件拐点与临界批大小**：
   - 有效 Roofline 拐点：

$$I^*_{\text{eff}} = \frac{1{,}400 \times 10^{12}\text{ FLOP/s}}{2.8 \times 10^{12}\text{ Byte/s}} = 500\text{ FLOP/Byte}$$

   - FP8 权重（$b_w = 1\text{ Byte}$）下单专家临界局部批大小：

$$B^*_{\text{dense}} = \frac{b_w}{2} I^*_{\text{eff}} = \frac{1}{2} \times 500 = 250\text{ tokens}$$

   - 结合稀疏激活比 $E/k = 256 / 8 = 32$，全局最小汇聚批大小为：

$$B_{\min} = \frac{E}{k} \, B^*_{\text{dense}} = 32 \times 250 = 8{,}000\text{ tokens}$$

2. **纯 Attention 池最小规模 $M_{\min}$ 与同置对比**：
   - 单条 $S = 8{,}192$ 请求的全模型 KV Cache 显存占用：

$$M_{\text{req}} = 8{,}192 \times 70\text{ KiB} = 573{,}440\text{ KiB} = \frac{573{,}440}{1{,}048{,}576}\text{ GiB} \approx 0.5469\text{ GiB}$$

   - MegaScale-Infer 纯 Attention 单卡最大并发请求数（$68\text{ GiB}$ 可用 KV）：

$$B_{\text{attn,1GPU}} = \left\lfloor \frac{68}{0.5469} \right\rfloor = 124\text{ requests}$$

   - 汇聚至少 $8{,}000$ tokens 所需的最小纯 Attention GPU 数：

$$M_{\min} = \left\lceil \frac{8{,}000}{124} \right\rceil = 65\text{ GPUs}$$

   - **与传统 8 卡同置副本对比**：同置单卡仅剩 $40\text{ GiB}$ 可用 KV，最多容纳 $\lfloor 40 / 0.5469 \rfloor = 73$ 条请求；8 卡机内 EP 实例总批大小仅 $8 \times 73 = 584$ tokens，单专家平均仅分得 $584 \times 8 / 256 = 18.25$ tokens，远低于 $B^*_{\text{dense}} = 250$，Tensor Core 利用率仅约 $18.25 / 250 = 7.3\%$。这定量揭示了为何超稀疏 MoE 必须跨数十张 Attention 节点向 FFN 池汇聚流量。

{% enddetails %}

{% details 演练 2：百万 Token 解码账本——传统 $\text{TP} = 32$ vs. Helix（$\text{TP}_A = 8, \text{KV-P}_A = 4$） %}

**题目**：考虑一个 64 层 GQA 模型（$H_q = 64,\; H_{\text{kv}} = 8,\; d_h = 128$，BF16 精度 $b_{\text{kv}} = 2\text{ Bytes}$），部署在 $N = 32$ 张全互联 Blackwell 级 GPU 上（单卡 HBM 有效带宽 $8\text{ TB/s}$，域内规约带宽 $400\text{ GB/s}$），服务上下文长度 $S = 1{,}048{,}576$（$2^{20}$，1M tokens）、批大小 $B = 8$ 的实时 Decode 请求。

1. 对比传统头切分 $\text{TP} = 32$ 与 Helix Attention 切分（$\text{TP}_A = 8, \text{KV-P}_A = 4$）在**单卡 KV 显存占用**与**单层 KV HBM 读取耗时**上的差异；
2. 计算 Helix 单层 LSE 规约传输字节量与纯传输耗时，对比其每层节省的 HBM 读取时间。

**完整解答**：

1. **KV 显存占用与 HBM 读取耗时对比**：
   - 全模型 64 层逻辑总 KV 体积（$B = 8, S = 2^{20}$）：

     $$M_{\text{KV,all}} = 64 \times 2 \times 8 \times 2^{20} \times 8 \times 128 \times 2\text{ Bytes} = 2{,}048\text{ GiB} = 2\text{ TiB} \approx 2{,}199.02\text{ GB}$$

     其中单层逻辑总 KV 体积为 $32\text{ GiB} \approx 34.36\text{ GB}$。
   - **传统头切分 $\text{TP} = 32$**：因 $\text{TP} = 32 > H_{\text{kv}} = 8$，复制倍数 $\text{Dup}_{\text{TP}} = 32 / 8 = 4\times$。
     - 每卡被迫存 1 个完整 KV 头（$1/8$ 逻辑总量），全模型单卡 KV 占存达 $2{,}048 / 8 = 256\text{ GiB}$（直接击穿单卡显存容量上限），全集群冗余占存 $8\text{ TiB}$。
     - 单卡每层读取 KV $34.36 / 8 = 4.295\text{ GB}$，耗时 $T_{\text{HBM}}^{\text{TP}} = \frac{4.295\text{ GB}}{8{,}000\text{ GB/s}} \approx 0.537\text{ ms/层}$（64 层仅读 KV 即耗时 $34.4\text{ ms}$）。
   - **Helix KVP（$\text{TP}_A = 8, \text{KV-P}_A = 4$）**：因 $\text{TP}_A = H_{\text{kv}}$，复制倍数降至 **$1\times$**。
     - 单卡仅存 $1/32$ 逻辑总量，全模型单卡 KV 骤降至 $2{,}048 / 32 = 64\text{ GiB}$（从容驻留单卡 HBM）。
     - 单卡每层读 KV 降至 $34.36 / 32 = 1.074\text{ GB}$，耗时 $T_{\text{HBM}}^{\text{Helix}} = \frac{1.074\text{ GB}}{8{,}000\text{ GB/s}} \approx 0.134\text{ ms/层}$（提速精确 $4\times$，每层节省 $403\ \mu\text{s}$，64 层共省 $25.8\text{ ms}$）。

2. **Helix LSE 规约通信账本**：
   - 每个 $\text{KV-P}_A = 4$ 通信组负责 $H_q / \text{TP}_A = 64 / 8 = 8$ 个 Query 头。每卡需规约局部输出 $O_r$ 形状为 $(B = 8,\; 8\text{ heads},\; d_h = 128)$（BF16），外加每头每样本 1 个 FP32 $\text{LSE}_r$ 标量（4 Bytes）：

$$V_{\text{reduce}} = 8 \times 8 \times (128 \times 2 + 4)\text{ Bytes} = 16{,}640\text{ Bytes} = 16.64\text{ KB}$$

   - 在 $400\text{ GB/s}$ 互联带宽下，纯传输序列化时间仅 $\frac{16{,}640}{400 \times 10^9} \approx 0.042\ \mu\text{s}$；即便叠加上约 $5\text{–}10\ \mu\text{s}$ 的 NVLink 集合通信固定启动延迟，也比每层节省的 $403\ \mu\text{s}$ HBM 读取耗时小 1–2 个数量级，并可由 HOP-B 微批流水进一步隐藏。

{% enddetails %}

{% details 演练 3：MegaScale-Infer 微批数 $m_{\max}$ 甜点上界与 FlashMoE 零填充带宽收益 %}

**题目**：某集群采用 MegaScale-Infer 服务 $E = 64, k = 4$ 的 MoE 模型，H100 FP16 下稠密临界批大小 $B^*_{\text{dense}} = 300$，当前跨池汇聚全局批大小为 $B = 14{,}400$ tokens。

1. 计算在不使 FFN 池跌回 Memory-Bound 的前提下，Ping-Pong 流水线允许的最大微批数 $m_{\max}$，并定量分析强行取 $m = 8$ 时的硬件惩罚；
2. 若在 FFN 池机内 EP 通信中将静态 Capacity Factor $\text{CF} = 1.5$ 的传统 `All-to-All` 替换为 FlashMoE 的设备发起一侧 NVSHMEM 传输，网络有效载荷可压缩多少比例？若热专家偏斜迫使 $\text{CF}$ 增至 $2.0$ 呢？

**完整解答**：

1. **微批数上界 $m_{\max}$ 与过细切分灾难**：
   - 切分为 $m$ 个微批后，单微批进入单个专家的期望 token 数为：

$$B_{\text{exp}}(m) = \frac{B \cdot k}{m \cdot E} = \frac{14{,}400 \times 4}{m \times 64} = \frac{900}{m}$$

   - 保持 Compute-Bound 要求 $B_{\text{exp}}(m) \ge B^*_{\text{dense}} = 300$：

$$\frac{900}{m} \ge 300 \implies m_{\max} = 3$$

   - 结合隐藏通信的下界 $m \ge 2$，工程甜点严格限定于 $m \in \{2, 3\}$。
   - **强行取 $m = 8$ 的硬件惩罚**：此时 $B_{\text{exp}}(8) = 112.5 < 300$，专家 GEMM 全面跌回 Memory-Bound，单微批 FFN 耗时被卡死在完整专家权重 HBM 读取耗时 $T_{\text{weight-load}}$ 上而不再缩小；单层 8 个微批总耗时飙升为 $8 \times T_{\text{weight-load}}$（相当于**每层把整套专家权重重复从 HBM 读取 8 遍**），同时固定网络启动延迟放大 $8\times$、微批路由相对方差 $\sigma / \mu \propto \sqrt{m}$ 同步放大 $\sqrt{8/3} \approx 1.63\times$，整体吞吐崩塌。

2. **FlashMoE 零填充载荷节省**：
   - 真实路由激活数为 $B \cdot k$；静态对称 `All-to-All` 需传输 $\text{CF} \cdot B \cdot k$（其中 $(\text{CF} - 1) B k$ 全为零填充）；FlashMoE 仅传有效载荷 $B \cdot k$：

$$\text{节省比例}(\text{CF} = 1.5) = 1 - \frac{1}{1.5} = \frac{1}{3} \approx 33.3\%$$

$$\text{节省比例}(\text{CF} = 2.0) = 1 - \frac{1}{2.0} = 50.0\%$$

{% enddetails %}

{% details 演练 4：动态上下文漂移（$S: 2\text{K} \to 128\text{K}$）下的集群失衡量化与混合架构演进 %}

**题目**：某 MegaScale-Infer 集群在短上下文基准（$S_0 = 2\text{K}$）下已完成最优平衡配置：$M = 16$ 张 Attention 节点与 $N = 16$ 张 FFN 节点满足 $T_{\text{attn}}(S_0) = T_{\text{ffn}} = 1.0\text{ ms/微批}$。现业务流量突变为长思维链推理，平均上下文长度升至 $S_1 = 16\text{K}$（$8\times$ 增长），假设 Attention 耗时主要受 KV Cache HBM 读取支配而近似与 $S$ 成正比，FFN 耗时不变。

1. 在保持固定 $16 : 16$ 节点配比且总并发不变时，FFN 节点池的理论算力利用率上限将暴跌至多少？
2. 若总节点数固定为 $M + N = 32$，要重新恢复双池耗时平衡，最优配比应调整为多少？请说明生产集群应对此类昼夜漂移的两种标准系统架构。

**完整解答**：

1. **静态配比下的 FFN 池搁浅率**：
   - 上下文增长 $8\times$ 后，Attention 池单微批耗时拉长至 $T_{\text{attn}}(S_1) \approx 8.0\text{ ms}$，而 FFN 池单微批仍只需 $1.0\text{ ms}$。
   - 稳态单层周期被 Attention 池死锁在 $8.0\text{ ms/微批}$，FFN 池每 $8.0\text{ ms}$ 仅工作 $1.0\text{ ms}$，**利用率暴跌至 $1 / 8 = 12.5\%$**（$87.5\%$ 的昂贵 FFN 算力节点空转搁浅）。

2. **重平衡配比与生产应对架构**：
   - 设调整后配比为 $M' : N'$（$M' + N' = 32$）。Attention 单微批耗时反比于 $M'$，FFN 单微批耗时反比于 $N'$，平衡方程为：

     $$\frac{8.0 \times 16}{M'} = \frac{1.0 \times 16}{N'} \implies \frac{M'}{N'} = 8 \implies M' \approx 28.44,\; N' \approx 3.56$$

     取整约需 **$28\text{–}29$ 张 Attention 节点配 $3\text{–}4$ 张 FFN 节点**（同时还需校验 3–4 张 FFN 节点显存能否装下完整专家权重，若装不下则无法再缩减 $N'$）。
   - **生产应对方案**：（a）在控制面引入类似 NVIDIA Dynamo **SLA-Driven Planner** 的闭环重分配器，将闲置 FFN 节点动态 Re-role 为 Attention 节点（需预置权重与优雅排空）；（b）在路由层按上下文长度分流——短上下文高并发流量路由至 MegaScale-Infer 异构池，超长上下文（$100\text{K}+$）请求直接导流至运行 **Helix Parallelism** 的全互联 NVLink 专有池，天然免疫 $M:N$ 配比漂移。

{% enddetails %}

---

<div class="takeaway">

**本讲核心工程法则（Key Takeaways）**

1. **稀疏激活的 Roofline 惩罚定律**：MoE 将 FFN 达到计算受限区所需的全局最小批大小放大 $E/k$ 倍（$B_{\min} = \frac{E}{k} B^*_{\text{dense}}$，FP16 下 $\text{AI}_{\text{MoE}} \approx \frac{B \cdot k}{E}$）。不解决跨节点大 Batch 汇聚或高并行度切分，稀疏模型的推理成本优势将完全被 HBM 权重搬运吞噬。
2. **空间解耦与时分重切分的战场分野**：**MegaScale-Infer** 沿空间轴拆分 Attention/FFN 池并支持异构混部，主攻中短上下文海量并发的极致每美元吞吐；**Helix Parallelism** 沿时间轴在同池高带宽域内切换 $\text{TP}_A \times \text{KV-P}_A \leftrightarrow \text{TP}_F \times \text{EP}_F$，以 $O(1)$ in $S$ 的 LSE 规约消除 $\text{TP}/H_{\text{kv}}$ 倍 KV 复制，统治百万 Token 超长上下文实时解码。
3. **通信必须彻底沉入流水线或单一常驻内核**：从 MegaScale-Infer 的 M2N + Ping-Pong、Helix 的 HOP-B，到 **FlashMoE** 的单持久核设备发起一侧 NVSHMEM RMA 与瓦片级流水，现代分布式 MoE 推理的底层共识是——消灭一切暴露在关键路径上的 Host 核发射税、块同步 `All-to-All` 屏障与零填充冗余载荷。

</div>
