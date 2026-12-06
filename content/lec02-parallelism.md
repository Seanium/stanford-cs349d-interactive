在现代大语言模型（LLM）推理基础设施中，**分布式并行策略（Parallelism）**是决定单次请求延迟、集群有效吞吐（Goodput）与硬件成本上限的第一道架构防线。与深度学习训练追求“固定大 Batch 下最大化单步吞吐”不同，LLM 自回归推理包含两个物理特征截然相反的计算阶段：**Prefill（预填充）**阶段对输入序列全部 Token 并行投影，算术强度（Arithmetic Intensity）高，表现为**计算受限（Compute-Bound）**；**Decode（自回归解码）**阶段每步仅处理每个请求的 1 个新 Token，必须从 HBM 中反复搬运全量模型权重与不断膨胀的 KV Cache，表现为典型的**显存带宽受限（Memory-Bandwidth-Bound）**。与此同时，推理系统必须同时满足严格的 **TTFT（Time-to-First-Token）** 与 **TPOT（Time-per-Output-Token）** 服务等级协议（SLA）。

Lecture 02 系统梳理了分布式并行从“静态训练算子图自动搜索”向“推理多维帕累托建模与动态自适应切换”演进的五篇核心文献：两篇精读论文——**FlexFlow**（SOAP 四维搜索空间与模拟器）与 **Efficiently Scaling Transformer Inference**（Google TPU v4 多维切分与 PaLM 540B 帕累托前沿），以及三篇前沿选读论文——**Alpa**（算子内 ILP + 算子间 DP 两层编译优化）、**LoongServe**（面向变长上下文的弹性序列并行 ESP）与 **Arctic Inference / Shift Parallelism**（运行时 TP 与 Ulysses SP 零重排动态切换）。

---

## 1. FlexFlow：超越数据并行与模型并行的 SOAP 自动搜索（Required 1）

**核心文献**：Zhihao Jia, Matei Zaharia, Alex Aiken (Stanford University), *Beyond Data and Model Parallelism for Deep Neural Networks*, SysML / MLSys 2019 (`arXiv:1807.05358`).

### 1.1 研究动机与传统并行范式的局限

早期的分布式深度学习系统（如 TensorFlow、PyTorch DDP、Caffe2）通常将并行策略粗糙地二分为**数据并行（Data Parallelism, DP）**与按人工经验规则划分的**模型并行（Model Parallelism, MP）**：

- **纯数据并行的瓶颈**：每个设备保留完整模型权重副本，仅切分训练批（Batch）。当单卡显存无法容纳超大模型，或批大小（Batch Size）受延迟/收敛限制而无法扩大时，参数 AllReduce 通信占比急剧攀升，强扩展性（Strong Scaling）迅速崩溃。
- **传统模型并行的瓶颈**：仅在层与层之间或单一通道维切分算子。对于由卷积（Conv）、多分支残差/Inception、嵌入表（Embedding）、循环网络（RNN/LSTM）与全连接（FC）混合构成的异构算子图，各算子的计算访存比和参数规模悬殊——嵌入表和全连接层参数极大但计算量小，卷积层参数小但激活张量大。全图强行采用同一种切分策略，必然在部分层引入过重通信，而在另一些层造成计算单元严重闲置。
- **集群拓扑异构性**：真实 GPU 集群存在多级通信带宽差异（例如单机内 NVLink 高达数百 GB/s、同机不同槽位间 PCIe 约 $16\text{–}32\text{ GB/s}$、跨节点 InfiniBand / RoCE 带宽更低），手工启发式策略难以针对具体拓扑联合优化放置（Placement）与切分。

### 1.2 SOAP 四维并行搜索空间

FlexFlow 的核心贡献在于证明：**所有手工 DP、MP 及其混合变体，都可以被统一为单个算子图空间中的特例**。对于计算图 $G=(V,E)$ 中的每个算子 $o_i \in V$，FlexFlow 定义了四个正交的可切分维度，统称为 **SOAP 搜索空间**：

| 维度 | 英文全称 | 物理含义与切分对象 | 典型并行语义映射 |
| :--- | :--- | :--- | :--- |
| **S** | **Sample**（样本维） | 沿输入张量与输出张量的批（Batch / Sample）维度切分 | 对应传统数据并行（DP）；对无状态中间激活无需跨设备依赖 |
| **O** | **Operator**（算子维） | 将不同算子或无数据依赖的并行分支分配到互不相交的设备集合上执行 | 涵盖层间流水线并行（Pipeline Parallelism）与多分支图并行（如 Inception 分支、多头独立计算） |
| **A** | **Attribute**（属性/特征维） | 沿每个样本内部的激活张量属性切分（如图像空间 $H/W$ 维、序列长度 $S$ 维、通道/特征维） | 涵盖空间切分（Spatial Partitioning）、序列并行（Sequence Parallelism）及激活隐维切分 |
| **P** | **Parameter**（参数维） | 沿算子的可学习权重参数张量维度切分（如矩阵乘输出列或输入行、卷积核输出通道） | 对应传统张量模型并行（TP）；若沿规约维切分，算子输出需触发局部规约（AllReduce / ReduceScatter） |

在 SOAP 空间中，算子 $o_i$ 的并行配置 $c_i$ 定义了一个多维并行度向量与设备映射集合，将其输入/输出张量及参数张量划分为若干不相交的子张量切片（Sub-tensors），并把每个子张量与计算任务绑定到具体的物理设备。

当相邻算子 $(o_i \to o_j) \in E$ 选择了不同的并行配置 $c_i \neq c_j$ 时（例如 $o_i$ 沿 Sample 维切分、$o_j$ 沿 Parameter 维切分），FlexFlow 会在算子边界自动推导张量切片的几何交集，并插入最小代价的**重切分通信（Resharding）**原语（如 Point-to-Point Send/Recv、AllGather、AllReduce 或 All-to-All），从而确保整个计算图在数学语义上与单机串行执行严格等价。

### 1.3 高速离散事件执行模拟器（Execution Simulator）

由于每个算子都可以独立选取 SOAP 配置，整个计算图的合法策略数量随算子数呈指数级爆炸（可达 $10^{20}$ 以上）。若像早期强化学习设备放置（Device Placement）方法那样把每个候选策略真正编译并部署到物理集群上实测，单次评估耗时数秒至数分钟，搜索彻底不可行。

FlexFlow 设计了**基于任务依赖图的快速执行模拟器**，以换取高达**三个数量级（$1000\times$）**的策略评估加速：

1. **单次算子硬件实测（One-Time Operator Profiling）**：在搜索开始前，对计算图中的每类算子在目标单一物理设备（如单张 GPU）上针对不同切片尺寸（Slice Shape）进行一次实际 Benchmark，记录其真实内核计算时间 $t_{\text{exec}}(u)$。这样无需依赖易失真的纯 FLOPs 估算，能准确捕获 cuDNN / cuBLAS 算子实现细节与访存开销。
2. **设备级任务图展开**：给定全局策略 $\mathcal{P} = \{c_i\}_{i\in V}$，模拟器将算子级图 $G=(V,E)$ 展开为硬件设备级任务有向无环图 $G_{\mathcal{P}} = (V_{\mathcal{P}}, E_{\mathcal{P}})$。其中每个计算节点 $u \in V_{\mathcal{P}}$ 对应某设备上的一次算子切片执行，每条有向边 $(v \to u) \in E_{\mathcal{P}}$ 表示切片间的数据依赖或同一设备上的执行顺序约束；若 $v$ 与 $u$ 位于不同设备，则附上通信耗时 $t_{\text{comm}}(v \to u)$（由集群带宽–延迟拓扑模型结合链路竞争调度计算）。
3. **关键路径递推与增量模拟（Delta Simulation）**：每个任务节点 $u$ 的完成时间满足关键路径递推关系：

$$T_{\text{end}}(u) = t_{\text{exec}}(u) + \max_{(v, u) \in E_{\mathcal{P}}} \Big(T_{\text{end}}(v) + t_{\text{comm}}(v \to u)\Big)$$

全局单次迭代执行时间为所有末端任务完成时间的最大值 $T(\mathcal{P}) = \max_{u \in V_{\mathcal{P}}} T_{\text{end}}(u)$。更关键的是，搜索过程中每次仅修改单个或少数几个算子的配置，图拓扑与依赖关系绝大多数保持不变，模拟器通过**增量更新（Delta Simulation）**仅重算受影响的任务子图，单次策略评估仅需**亚毫秒级**时间。

### 1.4 引导式随机搜索（MCMC Search）

在模拟器的毫秒级反馈支撑下，FlexFlow 采用**马尔可夫链蒙特卡洛（MCMC）**搜索在庞大的 SOAP 空间中寻找近似最优策略：

1. 从基准策略（如纯 DP）出发，在每步随机选择一个算子 $o_i$（或若干相邻算子），对其并行配置 $c_i$ 进行局部随机扰动，得到候选策略 $\mathcal{P}'$。
2. 使用增量模拟器估算新执行时间 $T(\mathcal{P}')$，并依据 **Metropolis-Hastings 接受准则**决定是否跳转至 $\mathcal{P}'$：

$$P_{\text{accept}}(\mathcal{P} \to \mathcal{P}') = \min\!\left(1,\; \exp\!\Big(\beta \cdot \big(T(\mathcal{P}) - T(\mathcal{P}')\big)\Big)\right)$$

其中 $\beta > 0$ 为退火逆温超参数。当新策略更快（$T(\mathcal{P}') < T(\mathcal{P})$）时以概率 $1$ 无条件接受；当新策略略慢时以指数衰减概率接受，从而有效逃离局部极小值。

### 1.5 实证结果与 LLM 推理视角下的结构性局限

在 6 个真实 DNN 基准（AlexNet、ResNet-101、Inception-v3、RNNLM、NMT、DLRM 等）与两套异构 GPU 集群上的评测表明：FlexFlow **即使将搜索耗时全部计入端到端时间，依然比手工最优基准取得最高 $3.8\times$ 的训练吞吐加速**，并在大节点数下展现出显著更优的强扩展性（例如对 DLRM 自动发现“嵌入表按 Parameter 维并行 + MLP 按 Sample 维并行”的最优混合切分）。

然而，站在 **CS349D 现代 LLM 推理系统**的视角下，FlexFlow 存在四项根本局限：

1. **静态张量形状假设**：FlexFlow 假设整个运行期内算子张量形状固定不变，无法表达自回归推理中请求动态到达/退出（Continuous Batching）与序列长度逐 Token 递增的变长计算图。
2. **缺乏有状态 KV Cache 建模**：训练图只有前向激活与反向梯度，而 LLM 推理的核心显存瓶颈在于跨数百步复用的有状态 **KV Cache**；FlexFlow 无法对 KV 页分配、跨步复用与显存容量约束建模。
3. **单指标吞吐优化**：FlexFlow 仅最小化单步迭代墙钟时间 $T(\mathcal{P})$，无法刻画推理场景下 **TTFT（首字延迟）与 TPOT（生成步延迟）之间的帕累托权衡**。
4. **未区分 Prefill 与 Decode 异构性**：同一静态图策略无法同时适配计算密集的 Prefill 与带宽密集的 Decode，这一矛盾直接催生了后续的解析帕累托建模、弹性序列并行与运行时并行切换。

---

## 2. Efficiently Scaling Transformer Inference：多维切分与帕累托前沿（Required 2）

**核心文献**：Reiner Pope, Sholto Douglas, Aakanksha Chowdhery, Jacob Devlin, James Bradbury (Google Research), *Efficiently Scaling Transformer Inference*, MLSys 2023 (`arXiv:2211.05102`).

### 2.1 问题背景：超大规模模型推理的三重物理壁垒

当模型规模跨入 500B+ 参数量级（以 **PaLM 540B** 为代表）并要求支持 2048+ Token 上下文与交互式低延迟时，推理系统同时撞上三重硬约束：

1. **显存容量墙（Memory Capacity Wall）**：540B 参数仅 BF16 权重即占 $1.08\text{ TB}$，远超单颗加速器 HBM 容量（TPU v4 单芯片 $32\text{ GB}$ HBM，H100 单卡 $80\text{ GB}$），且长上下文并发时 KV Cache 会进一步吞噬数百 GB 显存。
2. **HBM 带宽墙（Memory Bandwidth Wall）**：自回归 Decode 阶段每生成一个 Token 都要把全部活跃权重与历史 KV Cache 从 HBM 读入片上计算单元。在小 Batch 下，每读取 1 字节权重仅执行约 $2$ 次浮点运算（算术强度 $\approx 1\text{ FLOP/Byte}$ in BF16），硬件算力利用率（MFU）往往不足 $1\%$–$5\%$。
3. **跨芯片通信墙（ICI Communication Wall）**：为了降低单步延迟而引入张量并行切分时，每层 Transformer 必须跨芯片同步激活张量。通信引入两类不可忽视的开销：与消息字节数成正比的**带宽受限时间**，以及随芯片链路跳数增长的**协议与链路延迟 $\alpha(T)$**——在极低延迟区域，$\alpha(T)$ 很快取代 HBM 读取成为新的主导瓶颈。

### 2.2 多维切分体系：Weight Stationary vs Activation Stationary 及 1D/2D/3D 切分

Pope 等人针对 **TPU v4**（具备 3D Torus 片间高速互联 ICI，单芯片 $275\text{ TFLOPS}$ BF16、$1.2\text{ TB/s}$ HBM 带宽、每链路约 $50\text{ GB/s}$ 双向 Torus 互联）建立了系统的多维张量切分分析框架。设激活矩阵为 $X \in \mathbb{R}^{B \times d_{\text{model}}}$，权重矩阵为 $W \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$，芯片阵列共有 $N$ 张芯片：

#### （1）1D Weight-Stationary 切分（权重平稳 / 传统 Megatron-LM TP）
- **切分方式**：权重按列或行切分并**永久驻留**于各芯片 HBM（$W_{[d, d_{\text{ff}}/N]}$ 与 $W_{[d_{\text{ff}}/N, d]}$）；激活张量在每层通过 **AllGather** 与 **ReduceScatter / AllReduce** 在芯片间流转同步。
- **物理适用性**：当 Batch 较小或中等（Activation 远小于 Weight）时，移动较小的激活张量比移动庞大的权重划算得多，是大多数 LLM 推理的默认基线。
- **通讯瓶颈**：通信字节量与单个芯片数 $N$ 几乎无关（每卡需广播/规约完整 $B \times d_{\text{model}}$ 激活），并且 1D AllReduce 环路跳数为 $O(N)$，在大芯片阵列上通信延迟和带宽压力同时恶化。

#### （2）1D Activation-Stationary 切分（激活平稳）
- **切分方式**：激活张量按批或序列维度切分后保持本地不动，而**权重张量**在计算前通过 **AllGather** 临时收集到每张芯片（类似训练中的 ZeRO-3 / FSDP），或沿输出维度规约权重梯度/部分和。
- **物理适用性**：当总 Token 数 $B_{\text{tok}}$ 极大（使激活体积反超单层权重体积，或存在极端长序列 Prefill）时，移动权重比移动激活通信量更小；但对于常规低延迟 Decode，反复跨片收集百亿权重代价极高。

#### （3）2D 与 3D 权重/激活联合切分（Multi-Axis Weight & Activation Sharding）
为了打破 1D 切分在芯片数 $N$ 较大时通信量不降反增、环路跳数 $O(N)$ 过长的瓶颈，Pope 等人充分利用 TPU v4 的 **2D/3D Torus 物理拓扑** $(X \times Y \times Z)$，将权重与激活同时沿多条正交物理轴切分：

- **2D 切分原理**（在 $X \times Y$ 网格上组织矩阵乘 $Y_{\text{out}} = X_{\text{in}} W$）：
  - 将输入激活切分为 $X_{B_X, d_Y}$（按 $X$ 轴分批/序列、按 $Y$ 轴分特征），权重切分为 $W_{d_Y, f_X}$（同时沿 $X$ 和 $Y$ 两个维度切分，每芯片仅存 $\frac{1}{XY}$ 的权重！）。
  - 执行阶段首先沿 $X$ 轴对权重做局部 `AllGather_X(W)` 或沿 $Y$ 轴对激活做局部 `AllGather_Y(X)`，再进行局部矩阵乘，最后沿对应轴做 `ReduceScatter` 得到输出切分 $Y_{B_X, f_Y}$。
- **核心通信收益**：
  1. **环路半径指数级缩短**：集合通信仅在长度分别为 $X$ 和 $Y$（均约为 $\sqrt{N}$）的子环上进行，同步启动延迟跳数从 $O(N)$ 骤降至 $O(\sqrt{N})$（3D 切分进一步降至 $O(N^{1/3})$）；
  2. **激活通信量随 $\sqrt{N}$ 下降**：每个芯片仅需沿局部子环搬运被另一轴分片后的激活（通信量从 $O(B \cdot d)$ 降至 $O(B \cdot d / \sqrt{N})$），使 2D 切分在 64–512 芯片的大规模 TPU 切片上大幅超越 1D TP。

#### （4）流水线并行（Pipeline Parallelism, PP）在推理中的权衡
- 沿层维度（Layer Dimension）切分模型，相邻阶段间仅传输激活张量（点对点 Send/Recv，无 AllReduce 同步开销），通信字节量极低。
- 但在单请求或极小 Batch Decode 时，同一时刻只有一个微批在流水线中流动，其余阶段芯片完全闲置（流水线气泡高达 $\frac{P-1}{P}$），**无法像 TP 那样聚合多卡 HBM 带宽来压低单请求 TPOT**；仅在高并发大 Batch（存在足够多微批 $M \gg P$ 填满流水线）追求极高吞吐与低跨节点通信时才具备优势。

### 2.3 算术强度、TPU ICI 通信与 Prefill / Decode 解析性能模型

Pope 等人建立了一套极其简洁而精准的解析屋顶线模型，将芯片硬件参数与模型超参数直接映射为延迟与 MFU：

#### 系统参数符号表
- 模型总参数量 $P$，层数 $L$，隐藏维度 $d$，Query 头数 $H_q$，KV 头数 $H_{\text{kv}}$，单头维度 $d_h$；
- 权重每元素字节数 $b_w$（BF16 为 $2\text{ B}$，INT8 为 $1\text{ B}$），激活字节数 $b_a$，KV Cache 字节数 $b_{\text{kv}}$；
- 单 Token 全层 KV Cache 体积：$c_{\text{kv}} = 2 L H_{\text{kv}} d_h b_{\text{kv}}$；
- 集群总芯片数 $N = D \cdot T$（$D$ 路数据并行副本，每副本内部采用 $T$ 路模型/张量并行）；
- 单芯片峰值算力 $F_{\text{chip}}$，HBM 带宽 $B_{\text{HBM}}$，片间互联（ICI）带宽 $B_{\text{ICI}}$，单次集合通信固定延迟 $\alpha(T)$。

#### 1. Prefill 阶段解析模型（高算术强度、计算受限）
设单副本一次 Prefill 处理的总 Token 数为 $B_{\text{tok}} = b \cdot S$。线性投影总 FLOPs 为 $2 P B_{\text{tok}}$，注意力核心计算 FLOPs 为 $4 L b S^2 d$。在典型输入长度下，模型算术强度远高于芯片屋顶线拐点 $\frac{F_{\text{chip}}}{B_{\text{HBM}}}$，处于**计算受限（Compute-Bound）**状态：
- 通过**计算–通信重叠（Overlapping）**：在 TPU Torus 环上将矩阵乘拆分为沿双环异步流水推进的微块，2D 权重–激活切分的通信几乎可被庞大的矩阵计算完全掩盖；
- 因此 Prefill 阶段优化的核心是**避免流水线气泡与算力闲置、通过大 Batch/长序列推高 MFU**（在 PaLM 540B 上达到 **76% MFU**）。

#### 2. Decode 阶段解析模型（访存与通信主导）
设每副本并发 Decode 批大小为 $b$（全集群总批大小 $B = D \cdot b$），请求当前平均上下文长度为 $S$。在 $T \le H_{\text{kv}}$（无 KV 头跨卡冗余复制）的前提下，单步 Decode 的四项时间分量为：

1. **权重 HBM 读取耗时**：

$$t_{\text{weight}}(T) = \frac{P \cdot b_w}{T \cdot B_{\text{HBM}}}$$

2. **KV Cache HBM 读取耗时**：

$$t_{\text{kv}}(b, T) = \frac{b \cdot S \cdot c_{\text{kv}}}{T \cdot B_{\text{HBM}}}$$

3. **矩阵与注意力计算耗时**：

$$t_{\text{comp}}(b, T) = \frac{2 P \cdot b + 4 L \cdot b \cdot S \cdot H_q d_h}{T \cdot F_{\text{chip}}} \approx \frac{2 P \cdot b}{T \cdot F_{\text{chip}}}$$

4. **跨芯片集合通信耗时**（以 1D TP 每层两次 AllReduce 为例；若为 2D 切分，带宽项分母获得约 $\sqrt{T}$ 因子缩减，延迟项跳数从 $O(T)$ 降至 $O(\sqrt{T})$）：

$$t_{\text{comm}}^{1\text{D}}(b, T) = 2 L \left(\alpha(T) + \frac{2(T-1)}{T} \cdot \frac{b \cdot d \cdot b_a}{B_{\text{ICI}}}\right)$$

单步总时间（TPOT）近似为计算与访存重叠取大值再加上无法完全隐藏的集合通信开销：

$$t_{\text{step}}(b, T) \approx \max\!\Big(t_{\text{comp}}(b, T),\; t_{\text{weight}}(T) + t_{\text{kv}}(b, T)\Big) + t_{\text{comm}}(b, T)$$

令 $t_{\text{comp}} = t_{\text{weight}} + t_{\text{kv}}$，解得系统从 HBM 带宽受限跨入计算受限的**屋顶线临界批大小 $b^*$**：

$$b^*(S) = \frac{P \cdot b_w}{\dfrac{2 P B_{\text{HBM}}}{F_{\text{chip}}} - S \cdot c_{\text{kv}}} \;\xrightarrow{\,S \cdot c_{\text{kv}} \to 0\,}\; b_0^* = \frac{F_{\text{chip}} \cdot b_w}{2 B_{\text{HBM}}}$$

由此可直接写出全集群生成吞吐与 **MFU**：

$$\text{Throughput}(b, T) = \frac{D \cdot b}{t_{\text{step}}(b, T)} = \frac{N \cdot b}{T \cdot t_{\text{step}}(b, T)}, \qquad \text{MFU}(b, T) = \frac{2 P \cdot \text{Throughput}(b, T)}{N \cdot F_{\text{chip}}}$$

### 2.4 Multi-Query Attention (MQA) 与底层系统协同优化

1. **MQA 的硬件级必要性**：
   - 在标准多头注意力（MHA）中，每个 Query 头都配有一对独立的 Key/Value 头（$H_{\text{kv}} = H_q$，如 PaLM 540B 中 $H_q = 48$）。当上下文拉长或 Batch 增大时，KV Cache 迅速耗尽 HBM 容量，并在 Decode 阶段令 $t_{\text{kv}}(b, T)$ 反超 $t_{\text{weight}}(T)$，导致临界批大小 $b^*$ 趋于无穷大（永久锁死在内存带宽受限区）。
   - **Multi-Query Attention (MQA)** 让所有 $H_q$ 个 Query 头共享**单个 Key/Value 头**（$H_{\text{kv}} = 1$）。这直接使 KV Cache 显存占用与每步 KV 读取量暴降 **$H_q\times$**（在 PaLM 上达 $48\times$），在不损失模型质量的前提下，配合恰当的多维并行切分（注意当 $T > H_{\text{kv}} = 1$ 时按注意力头切分无法再切分 KV 头，需改用**按 Batch 维切分 KV + Attention 前后重切分**以避免 KV 显存复制！），使系统支持高达 **$32\times$ 的上下文长度扩展**。
   - *后续演进*：现代开源模型（Llama-3、Qwen2/3、Mistral）普遍采用折中的 **GQA（Grouped-Query Attention, $1 < H_{\text{kv}} < H_q$）**，在保持极佳训练收敛性的同时将 KV 带宽开销压低 $4\times$–$8\times$。

2. **底层系统协同优化三件套**：
   - **INT8 权重量化（Weight-Only INT8 Quantization）**：由于 Decode 阶段主要受权重 HBM 读取限制，将权重存为 INT8（$b_w = 1\text{ B}$）而在片上寄存器反量化为 BF16 进行矩阵乘，直接将 $t_{\text{weight}}(T)$ 减半，同时将临界批大小 $b_0^*$ 减半，显著前移延迟–吞吐帕累托前沿。
   - **AllGather 权重 vs AllGather 激活的自适应切换**：针对不同层形状与批大小，在权重平稳（传递激活）与激活平稳（传递权重）间自动选取通信量更小的一侧。
   - **通信与计算深度重叠**：利用 XLA SPMD 编译器将大型 AllGather / ReduceScatter 拆解为沿 TPU Torus 双向链路并发进行的微块通信，使其与矩阵乘计算流水重叠，最高隐藏掉大部分带宽开销。

### 2.5 PaLM 540B 延迟–MFU 帕累托前沿实证洞察

在 TPU v4 上针对 **PaLM 540B**（上下文长度 $2048$）的系统评测确立了大幅超越 FasterTransformer 基准的新帕累托前沿：
- **极致低延迟模式**（小 Batch + 高路数 2D/3D 多维切分 + INT8 权重量化）：实现仅 **29 ms/token** 的超低生成延迟；
- **极致高吞吐模式**（大 Batch Prefill，最小化 TP、最大化 DP + 2D 权重/激活切分）：达到 **76% MFU**。

**核心硬件迁移启示**：Google TPU v4 的 2D/3D 切分高度依赖 3D Torus **全向均匀高带宽 ICI 互联**；而现代 GPU 集群呈现极度非对称的层级带宽（节点内 NVLink $450\text{ GB/s}$ 单向 vs 节点间 InfiniBand $50\text{–}100\text{ GB/s}$）。因此，在 GPU 集群上部署时通常必须将高通信频次的 TP/2D 切分严格限制在单节点 NVLink 域内（$T \le 8$），跨节点则主要依靠 PP 或 DP（以及 PD 分离）。

---

## 3. Alpa：算子内 ILP 与算子间 DP 两层自动并行（Optional 1）

**核心文献**：Lianmin Zheng, Zhuohan Li, Hao Zhang, Yonghao Zhuang, Zhifeng Chen, Yanping Huang, Yida Wang, Yuanzhong Xu, Dacheng Zhuo, Eric P. Xing, Joseph E. Gonzalez, Ion Stoica (UC Berkeley / Google), *Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed Deep Learning*, OSDI 2022 (`arXiv:2201.12023`).

### 3.1 为什么 FlexFlow 需要向分层编译演进？

尽管 FlexFlow 验证了自动并行搜索的价值，但在向百亿至千亿参数大模型与多机层级集群扩展时，其扁平化的 SOAP 搜索空间面临两大难题：
1. **搜索空间维数灾难**：大模型计算图动辄数千个算子，扁平 MCMC 很难协同发现“跨节点流水线阶段划分 + 节点内张量切分”这种需要全局结构性重组的高效 3D 并行策略；
2. **通信拓扑层级割裂**：GPU 集群的节点内 NVLink 带宽比节点间以太网/IB 高出近一个数量级，高效执行计划必须将高通信算子约束在节点内部（高带宽域），仅让低通信阶段边界跨越节点边界。

### 3.2 两层并行编译抽象（Two-Level Hierarchical Abstraction）

Alpa 的核心洞察在于将分布式并行的复杂空间正交解耦为**算子内并行（Intra-Operator Parallelism）**与**算子间并行（Inter-Operator Parallelism）**两个层级，并分别用精确的最优化算法求解：

#### 1. 算子内并行（Intra-op Pass）：面向单设备网格的 ILP 求解器
- **物理定位**：在通信带宽均匀的高速设备网格（Device Mesh，例如单台 8×A100/H100 节点，表示为 $d_1 \times d_2$ 逻辑网格）内部，统一表达 **DP、TP 以及两者任意组合**。
- **SPMD 切分表示**：沿用 XLA GSPMD 思想，每个算子拥有若干合法的张量切分规范（Sharding Spec），规定各输入/输出张量的每一维是“复制（Replicated）”还是“沿网格第 0 轴 / 第 1 轴切分”。
- **整数线性规划（ILP）公式化**：
  - 对每个算子 $v$ 的每个候选切分方案 $k$ 引入二元决策变量 $s_{v,k} \in \{0, 1\}$（满足 $\sum_k s_{v,k} = 1$）；
  - 对每条算子间边 $(u \to v)$，若 $u$ 选方案 $k$ 且 $v$ 选方案 $l$，其通信重切分代价 $R_{u,v}(k, l)$（由 AllReduce / AllGather / ReduceScatter / All-to-All 的字节量与网格带宽计算）被精确线性化；
  - **ILP 优化目标**：联合最小化单网格内全图计算总代价与算子边界通信总代价之和：

$$\min_{\{s_{v,k}\}} \sum_{v \in V_{\text{stage}}} \sum_k s_{v,k} \cdot c_{\text{compute}}(v, k) + \sum_{(u,v) \in E_{\text{stage}}} \sum_{k,l} s_{u,k} s_{v,l} \cdot R_{u,v}(k, l)$$

  由于典型子图规模经过算子融合与公共子表达式约束后较小，通用 ILP 求解器可在**数秒内求得全局最优的混合 DP+TP 切分计划**。

#### 2. 算子间并行（Inter-op Pass）：面向多机流水线的动态规划（DP）
- **物理定位**：跨多个高速子网格（Sub-meshes）组织**流水线并行（Pipeline Parallelism）**，将节点间低带宽链路用于传输极轻量的阶段边界激活张量。
- **动态规划（DP）公式化**：
  - 将拓扑排序后的算子序列划分为 $S$ 个连续的计算阶段（Stages），每个阶段分配给一个子设备网格（例如 $n_s \times m_s$ 形状，满足 $\sum_{s=1}^S n_s m_s = N$）；
  - 通过下层 Intra-op ILP 求解器作为子程序，查询阶段 $[i, j]$ 部署在形状为 $(n, m)$ 的子网格上的最优单步计算延迟 $t_{\text{intra}}(i, j; n, m)$（在显存容量约束下）；
  - 在经典的 1F1B 流水线调度（$B_{\text{mb}}$ 个微批）下，端到端流水线延迟由各阶段最慢瓶颈 $t_{\max} = \max_s t_s$ 与所有阶段延迟之和 $\sum_s t_s$ 共同决定：

$$T_{\text{pipe}} = \sum_{s=1}^{S} t_s + (B_{\text{mb}} - 1) \cdot \max_{1 \le s \le S} t_s$$

  Alpa 枚举瓶颈上界 $t_{\max}$，利用三维状态转移的**动态规划**在多项式时间内联合确定最优的阶段切分点、每阶段分配的 GPU 数量及子网格形状 $(n_s, m_s)$。

### 3.3 统一运行时与深远影响

Alpa 构建了基于 XLA HLO 编译流水线与 Ray 跨节点协调的运行时引擎：静态编译生成各阶段的分布式 SPMD 可执行模块，运行时通过异步交叉网格通讯指令（Cross-Mesh Resharding）精确编排微批流转。在 GPT-3 风格模型、GShard MoE 以及 Wide-ResNet 等异构结构上，Alpa 自动生成的计划在常规 Transformer 上**匹配甚至略超人工极限调优的 Megatron-LM**，而在缺乏人工模板的 MoE 与非对称模型上取得了显著加速。Alpa 的两层分解范式直接奠定了后续 LLM 推理集群配置编译器（如 vLLM/Dynamo Planner 静态策略搜索）的理论基础。

---

## 4. LoongServe：面向长上下文推理的弹性序列并行（Optional 2）

**核心文献**：Bingyang Wu, Shengyu Liu, Yinmin Zhong, Peng Sun, Xuanzhe Liu, Xin Jin (Peking University / Shanghai AI Lab), *LoongServe: Efficiently Serving Long-Context Large Language Models with Elastic Sequence Parallelism*, SOSP 2024 (`10.1145/3694715.3695948`).

### 4.1 变长长上下文负载下的静态并行困境

随着 LLM 上下文窗口扩展至 $128\text{K}$–$1\text{M}$ Token，真实在线流量呈现出**极端的请求长度方差**：同一秒内可能同时涌入几百 Token 的短对话请求和数十万 Token 的长文档分析请求。无论将静态集群部署为低并行度（如 TP=2）还是高并行度（如 TP=8/SP=8），都会陷入严重低效：

1. **短请求过度切分（Over-Sharding）**：短请求被强行切分到 8 张甚至 16 张 GPU 上执行，单卡矩阵过小导致 Tensor Core 利用率骤降，且跨卡通信启动延迟 $\alpha(P)$ 吞噬全部收益。
2. **长请求单实例过载与队头阻塞（HoL Blocking）**：如果部署低并行度实例以保护短请求，单个 $128\text{K}$ Token 的 Prefill 不仅耗时数秒阻塞同实例后续所有请求，而且单机 KV 显存立刻被一条长请求打满。
3. **Prefill 与 Decode 的并行度错配**：同一条长请求在 Prefill 阶段需要高序列并行度（如 $P=8$ 或 $16$）来分摊 $O(S^2)$ 注意力与线性计算以压低 TTFT；但进入 Decode 阶段后，每步只算 1 个 Token，若继续维持 $P=16$ 的序列并行或张量并行，跨节点同步开销远大于计算时间——更合理的做法是在阶段转换或并发变化时缩减其跨度，或与其他请求重组批处理。
4. **传统并行切换时的巨额 KV 迁移代价**：如果强行在 Prefill 和 Decode 之间改变实例组或并行度，按传统布局必须跨机搬运数百 MB 至数十 GB 的历史 KV Cache，迁移耗时足以抵消并行调整收益。

### 4.2 弹性序列并行（Elastic Sequence Parallelism, ESP）核心设计

LoongServe 提出了 **Elastic Sequence Parallelism (ESP)** 范式，打破“一个请求从头到尾绑定固定并行度”的僵化假设，核心包含三大机制：

1. **迭代级弹性并行度伸缩（Iteration-Level Elastic Scaling）**：
   - 集群中的所有 GPU 统一被视为一个弹性资源池；
   - **Scale-Up（弹性扩容）**：当大批量短请求并发或超长 Prefill 到达时，系统可动态聚合空闲 GPU（如将原本独立服务短请求的多个 1-GPU/2-GPU 实例临时协同为 8-GPU 序列并行组），共同分担长请求的 Prefill 切片计算，显著压低 TTFT。
   - **Scale-Down（弹性缩容）**：一旦长 Prefill 完成转入 Decode，或低并发短请求主导时，请求可以无缝缩容回更少数量的 GPU 上继续迭代，释放多余 GPU 去服务其他到达请求，彻底消除 GPU 闲置气泡。

2. **多主多从分块注意力与 KV 零迁移（Zero-Migration KV Management）**：
   - 在 ESP 中，长请求在 Prefill 阶段分布于 $P_{\text{pre}}$ 张卡上生成 KV Cache 后，这些分片后的 KV 数据**直接原地（In-Place）保留在各自生成的 GPU 显存中**，无需在进入 Decode 时物理搬迁聚拢到某几张卡上！
   - 在后续 Decode 迭代中，无论当前活跃计算由哪个并行组发起，只需向持有该请求历史 KV 分片的远程节点广播微小的当前步 Query 向量 $q_t \in \mathbb{R}^{1 \times d}$（仅有数 KB，通信量可忽略不计！），各持卡节点并行计算本地局部注意力输出与标量归一化因子（Running Max & LogSumExp），最终通过一次极轻量的全局规约（Reduction）合并出精确注意力结果。
   - 这种“**移动极小的 $Q$，而不移动庞大的历史 KV**”的思想，使并行度弹性切换彻底摆脱了 KV Cache 迁移瓶颈。

3. **统一弹性调度器（Unified Elastic Scheduler）**：
   - 动态感知当前队列中每个请求的剩余 Prefill 分块量、已占用 KV 显存、与等待延迟，协同决策“每次迭代将多少张 GPU 分配给哪些请求组”以及“何时启用 Chunked Prefill 混批”，在 TTFT 与 TPOT 双 SLA 下最大化集群有效吞吐。

在真实混合长度轨迹评测中，LoongServe 相比静态 TP/SP 与传统 PD 分离方案显著降低了长尾 TTFT，并取得了数倍的有效吞吐（Goodput）提升。

---

## 5. Arctic Inference & Shift Parallelism：动态无感切换（Optional 3）

**核心文献**：Samyam Rajbhandari, Mert Hidayetoglu, Aurick Qiao, Ye Wang, Juncheng Yang, Jeff Rasley, Yuxiong He et al. (Snowflake AI Research), *Arctic Inference with Shift Parallelism: Fast and Efficient Open Source Inference System for Enterprise AI*, 2025 (`arXiv:2507.11830`).

### 5.1 企业级推理流量的二难困境

在真实的企业级生产环境（如 Snowflake Cortex AI）中，推理集群面临高度非平稳的混合流量：
- **白天低并发/交互式单请求场景**（并发 $b=1\text{–}8$）：客户要求极致低的 TPOT 与端到端响应速度，必须启用高路数 **Tensor Parallelism (TP=8)** 以聚合所有 GPU 的 HBM 带宽加速权重读取；
- **高峰高并发或长文档 RAG/Agent 批处理场景**（$B_{\text{tok}}$ 极大）：如果依然固定使用 TP=8，每层两次 AllReduce 会在大 Token 数下产生惊人的 NVLink 通信拥塞，同时单卡重复计算或通信等待压垮吞吐；而若改用纯 DP 或纯 SP，在夜间或低谷期单请求延迟又会劣化数倍。

### 5.2 Shift Parallelism 核心原理：TP 与 Arctic Ulysses SP 零重排切换

**Shift Parallelism** 让**同一组 GPU**（保留同一份模型权重或兼容切分，且完全保留本地 KV Cache 不动）能够在每个运行时迭代（Iteration）边界，依据**瞬时 Batch 形态**自动在 **Tensor Parallelism (TP)** 与 **Arctic Ulysses Sequence Parallelism (SP)** 之间无缝切换：

#### 1. 为什么 Arctic Ulysses SP 在长序列与大 Batch 下大幅胜出 TP？
在 **Ulysses SP**（并行度为 $P$，前提 $P \le H_{\text{kv}}$）中，输入序列（或当前批的总 Token 列表）沿 Token 维度均分给 $P$ 张 GPU，每张 GPU 仅持有 $B_{\text{tok}}/P$ 个 Token：
- **$QKV$ 投影与整个 FFN 层**：每张 GPU 直接在本地对自己分到的 $B_{\text{tok}}/P$ 个 Token 执行投影与 FFN 计算，**全程零 AllReduce 通信！**（对比 TP：TP 在 $W_O$ 后和 FFN $W_{\text{down}}$ 后各做一次完整的 AllReduce）。
- **Attention 核心层的 All-to-All 转置**：由于计算自注意力需要单个注意力头看到完整历史序列，Attention 前通过 **All-to-All** 将张量从“Token 维切分、全头保留”转置为“全 Token 聚拢、注意力头维切分（每卡负责 $H_q/P$ 个 Query 头与 $H_{\text{kv}}/P$ 个 KV 头）”；计算完局部 FlashAttention 后，再执行一次反向 **All-to-All** 恢复为 Token 维切分送入 $W_O$ 与 FFN。

#### 2. 精确通信量对比推导
设批内总 Token 数为 $B_{\text{tok}}$，隐藏维度 $d = H_q d_h$，激活字节宽度 $b_a$，并行数 $P \le H_{\text{kv}}$：
- **TP 单层每卡通信量**（2 次 Ring AllReduce）：

$$V_{\text{TP}}^{\text{layer}} = 2 \times 2\,\frac{P-1}{P}\,(B_{\text{tok}} \cdot d \cdot b_a) = 4\,\frac{P-1}{P}\,B_{\text{tok}} d b_a$$

- **Arctic Ulysses SP 单层每卡通信量**（Attention 前传送 $Q$ 与 $K, V$，Attention 后传回输出 $O$；由于 GQA 下 $K,V$ 各仅占 $Q$ 体积的 $H_{\text{kv}}/H_q$）：

$$V_{\text{Ulysses}}^{\text{layer}} = \left(1 + 2\frac{H_{\text{kv}}}{H_q} + 1\right) \frac{P-1}{P} \cdot \frac{B_{\text{tok}} d b_a}{P} = \left(2 + 2\frac{H_{\text{kv}}}{H_q}\right) \frac{P-1}{P} \cdot \frac{B_{\text{tok}} d b_a}{P}$$

- **二者通信量之比**：

$$\frac{V_{\text{Ulysses}}^{\text{layer}}}{V_{\text{TP}}^{\text{layer}}} = \frac{1 + H_{\text{kv}}/H_q}{2 P}$$

  - 对标准 MHA（$H_{\text{kv}}/H_q = 1$）：Ulysses 通信量仅为 TP 的 **$\frac{1}{P}$**（8 卡省 **$8\times$**）；
  - 对现代 GQA（如 Llama-3 70B，$H_{\text{kv}}/H_q = 8/64 = 1/8$）：在 $P=8$ 时，比值低至 $\frac{9}{128} \approx 7.03\%$，通信量锐减 **$14.2\times$**！

#### 3. 决定性架构洞见：KV Cache 物理布局的 100% 兼容性（Unified KV Layout）
传统认知认为：SP 切分序列、TP 切分权重，二者之间切换必须跨卡重新洗牌搬运海量 KV Cache。但 Snowflake 团队发现了一个极其优雅的事实：
- 在 $P$ 路 TP 中，每张 GPU 负责 $H_q/P$ 个 Query 头与 $H_{\text{kv}}/P$ 个 KV 头，因此在本地 HBM 中持久化存储第 $i$ 组 $\frac{H_{\text{kv}}}{P}$ 个 KV 头的完整历史；
- 在 $P$ 路 Ulysses SP 中，虽然线性层和 FFN 按序列切分，但在执行 Attention 的瞬间通过 All-to-All 已经将激活转置为按注意力头切分——**每张 GPU 恰好也只计算并持久化保存完全相同的第 $i$ 组 $\frac{H_{\text{kv}}}{P}$ 个 KV 头**！

因此，**TP 与 Ulysses SP 生成和读取的 KV Cache 在每张 GPU 的 HBM 中具有完全一致的物理布局**！Shift Parallelism 可以在“第 $t$ 步用 Ulysses SP 极速完成长 Prefill，第 $t+1$ 步零数据搬运直接切换为 TP=8 完成低延迟 Decode”，仅需根据当下 Batch 的并发数与 Token 数动态选择路由策略。*(注：若在 FFN/线性投影侧完全配合 Ulysses SP，可通过保留完整权重或结合权重通信/ZeRO-style 策略；在单机大显存如 8×H100/B200 或适中模型规模下，全权重副本结合切换、或与权重量化结合的开销极低。)*

### 5.3 Arctic Inference 全栈协同与工业级收益

作为开源 **vLLM 插件**，Arctic Inference 将 Shift Parallelism 与多项推理系统创新整合：
- **Shift Parallelism**：低并发/小输入用 TP 最小化 TPOT；高并发/长输入自动切向 Ulysses SP 消除 AllReduce 瓶颈、压低 TTFT 并提升吞吐；
- **Speculative Decoding（投机解码）**：结合内置草稿模型进一步加速低并发 Decode 阶段，突破单步带宽墙；
- **SwiftKV**：针对 Prefill 阶段后半部分深层的语义冗余，在训练/微调中重用浅层或单程快速推导深层 KV Cache，大幅削减长上下文 Prefill 计算量；
- **极致优化的 Embedding 推理管线**：剥离不必要解码头与调度开销。

在 Snowflake Cortex AI 生产环境实测中，Arctic Inference 相比单一静态优化策略（无论是延迟优先部署还是吞吐优先部署）均实现全面超越：端到端请求完成速度提升最高达 **$3.4\times$**，Token 生成速度提升 **$1.75\times$**，Embedding 推理吞吐高达 **$1.6\text{M tokens/sec/GPU}$**。

---

## 6. 五篇核心论文横向对比与课程脉络衔接

下表从问题边界、并行粒度、通信形态与推理适用性四个维度，总结 Lecture 02 全部五篇核心论文的演进脉络：

| 论文 | 年份/出处 | 并行抽象与搜索/决策机制 | 核心通信形态 | 推理阶段适配性与核心贡献 |
| :--- | :--- | :--- | :--- | :--- |
| **FlexFlow** | MLSys 2019 | **SOAP 四维空间** + 离散事件模拟器（Delta Sim）+ MCMC 搜索 | 算子边界自动插入 Resharding | 奠基通用自动并行搜索；静态图与无 KV 建模限制了其直接用于自回归推理 |
| **Scaling Inference** (Pope et al.) | MLSys 2023 | **解析屋顶线模型** + TPU v4 1D/2D/3D 权重激活切分 + MQA + INT8 | Torus 环上多轴局部 AllGather/ReduceScatter 与计算重叠 | 首次精准刻画 LLM 推理 **TP vs DP 延迟–MFU 帕累托前沿**，证明 MQA 与多维切分对长上下文的关键价值 |
| **Alpa** | OSDI 2022 | **两层分级编译**：Intra-op ILP（单网格）+ Inter-op DP（流水线） | 网格内 SPMD 集合通信 + 跨网格阶段间 P2P | 克服扁平搜索收敛难题，确立“节点内高速域 + 节点间流水线”分层编译标准范式 |
| **LoongServe** | SOSP 2024 | **弹性序列并行（ESP）**：按请求长度与阶段在迭代级动态扩缩并行组 | 广播极小 $Q_t$ 至 KV 所在卡 + 局部注意力统计量规约（**KV 零迁移**） | 消灭变长混合负载下的长尾队头阻塞、GPU 空转与 KV 显存倾斜 |
| **Arctic Inference** | 2025 (`2507.11830`) | **Shift Parallelism**：运行时按 Batch 形态在 TP 与 Ulysses SP 间瞬时切换 | TP 双 AllReduce $\leftrightarrow$ Ulysses SP All-to-All（GQA 下省 **$14.2\times$** 通信） | 利用**统一 KV 头布局**实现零 KV 迁移切换，在实时波动的企业级流量下同时兼得低延迟与高吞吐 |

**课程脉络衔接**：Lecture 02 解决了“**多张芯片之间如何切分模型计算与同步激活**”的跨设备扩展难题。接下来的 **Lecture 03（Serving Engines：PagedAttention 与 SGLang）** 将视角收拢至单个引擎实例内部，解剖如何通过操作系统虚拟分页消除 KV Cache 显存碎片、并通过前端语言与 RadixTree 前缀缓存复用极大降低重复计算；而 **Lecture 06（Disaggregation）** 则把本讲揭示的“Prefill 与 Decode 最优并行度截然不同”这一物理矛盾推向彻底解耦——将两阶段物理部署在异构集群池中独立扩展。
