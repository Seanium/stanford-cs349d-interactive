分布式并行（Distributed Parallelism）决定了大语言模型（LLM）推理系统在多卡、多机集群上的单次请求延迟下限、有效吞吐（Goodput）上限与硬件成本边界。Stanford CS349D（Spring 2026）**Lecture 02**（Wed Apr 1：Parallelism）承接 [Lecture 01：推理导论与确定性基线](../lec01-introduction/) 的屋顶线与系统分类框架，围绕两篇必读论文——**FlexFlow**（MLSys 2019，`arXiv:1807.05358`）与 **Efficiently Scaling Transformer Inference**（MLSys 2023，`arXiv:2211.05102`），以及三篇选读论文——**Alpa**（OSDI 2022，`arXiv:2201.12023`）、**LoongServe**（SOSP 2024，`10.1145/3694715.3695948`）与 **Arctic Inference / Shift Parallelism**（Snowflake AI Research, 2025，`arXiv:2507.11830`），完整建立从“静态训练算子图自动搜索”向“推理多维帕累托建模与运行期弹性并行切换”演进的理论与工程体系，并落脚到课程实战代码库 `CS349D-MiniEngine` 的分布式切分设计规范。

---

## 1. 推理并行的物理基础：Prefill/Decode 分叉与四大并行硬件账本

与深度学习训练追求“固定大 Batch 下最大化单步总吞吐”不同，LLM 自回归推理将同一套 Transformer 权重驱动成两种物理瓶颈截然相反的计算阶段，并同时受制于严格的 **TTFT**（Time-to-First-Token，首字延迟）与 **TPOT**（Time-per-Output-Token，生成步延迟）服务等级目标（SLO）：

- **Prefill**（预填充阶段）：对输入提示词（Prompt）的全部 Token 并行执行线性投影与因果自注意力。权重从 HBM 读取一次即可被整批全部 $B_{\text{tok}} = b \cdot S$ 个 Token 复用，算术强度（Arithmetic Intensity）通常高达数百至数千 $\text{FLOP/Byte}$，远超现代加速器屋顶线拐点，属于典型的**计算受限**（Compute-Bound）负载。
- **Decode**（自回归解码阶段）：每步仅处理每条活跃请求的 $1$ 个新生成 Token（总 Token 数 $B_{\text{tok}} = b$），却必须从 HBM 逐层搬运全部模型权重与不断膨胀的历史 **KV Cache**。小并发下的算术强度逼近 $1\text{ FLOP/Byte}$（BF16 下读取 2 字节权重仅执行 2 次浮点运算），属于极端的**显存带宽受限**（Memory-Bandwidth-Bound）与**通信延迟受限**负载。

### 1.1 符号约定与算术强度定量核算

为统一全章五篇文献的推导口径，采用以下系统参数符号：

- **模型超参数**：总参数量 $P$（线性层权重占主导），Transformer 层数 $L$，隐藏维度 $d = H_q d_h$，Query 头数 $H_q$，KV 头数 $H_{\text{kv}}$，单头维度 $d_h$；权重精度字节宽 $b_w$（BF16 为 $2\text{ B}$，INT8/FP8 为 $1\text{ B}$），激活字节宽 $b_a$，KV Cache 字节宽 $b_{\text{kv}}$。
- **单 Token 全层 KV Cache 体积**：

$$c_{\text{kv}} = 2 \cdot L \cdot H_{\text{kv}} \cdot d_h \cdot b_{\text{kv}}$$

- **硬件与集群参数**：总芯片数 $N$，单芯片峰值算力 $F_{\text{chip}}$，HBM 带宽 $B_{\text{HBM}}$，片间高速互联（NVLink 或 TPU ICI）单向带宽 $B_{\text{ICI}}$，单次集合通信同步启动延迟 $\alpha(T)$。
- **单步 FLOPs 核算**：设某一步联合处理 $b$ 条平均上下文长度为 $S$ 的请求：
  - **线性投影计算量**：每个权重元素在一次前向传播中贡献 $1$ 次乘加（$2\text{ FLOPs}$），故全模型线性层总计算量为 $2 P \cdot B_{\text{tok}}$。
  - **Prefill 注意力核心计算量**：每层对长度为 $S$ 的序列计算 $QK^T$ 与 $AV$，稠密上界为 $4 L b S^2 d$（计入因果下三角掩码的精确有效计算为 $2 L b S^2 d$）。
  - **Decode 注意力核心计算量**：每条请求用 $1$ 个新 Query 向量扫描长度为 $S$ 的历史 KV，全模型总计算量为 $4 L b S H_q d_h = 4 L b S d$。

以 Llama-3 70B（BF16，$P = 70\times 10^9$，$L = 80$，$d = 8192$，$H_q = 64$，$H_{\text{kv}} = 8$，$d_h = 128$，$c_{\text{kv}} = 320\text{ KiB/tok}$）在单请求 $b=1, S=4096$ 下为例，对比 NVIDIA H100 SXM（$F_{\text{chip}} = 989\text{ TFLOPS}$，$B_{\text{HBM}} = 3.35\text{ TB/s}$，屋顶线拐点 $295\text{ FLOP/Byte}$）：

- **Prefill 算术强度**：线性计算约 $5.73 \times 10^{14}\text{ FLOPs}$，HBM 权重读取 $140\text{ GB}$，算术强度约 **$4096\text{ FLOP/Byte}$** $\gg 295\text{ FLOP/Byte}$。
- **Decode 算术强度**：线性与注意力合计计算约 $1.43 \times 10^{11}\text{ FLOPs}$，HBM 需读取 $140\text{ GB}$ 权重与 $1.34\text{ GB}$ 历史 KV Cache，算术强度仅 **$1.01\text{ FLOP/Byte}$** $\ll 295\text{ FLOP/Byte}$。

### 1.2 四大基础并行范式的单卡硬件开销账本

给定 $N$ 张互联加速器联合服务批大小为 $b$、平均长度为 $S$ 的请求（Prefill 时 $B_{\text{tok}} = b S$，Decode 时 $B_{\text{tok}} = b$），**数据并行**（DP）、**Megatron-LM 张量并行**（TP）、**Ulysses 序列并行**（SP，设 $N \le H_{\text{kv}}$）与 **流水线并行**（PP，设微批数为 $M$）的单卡硬件开销严格对比如下：

| 度量维度（单卡视角，整模型 $L$ 层 / 每步迭代） | 数据并行（DP = $N$） | 张量并行（TP = $N \le H_{\text{kv}}$） | Ulysses 序列并行（SP = $N \le H_{\text{kv}}$） | 流水线并行（PP = $N$，$M$ 微批） |
| :--- | :--- | :--- | :--- | :--- |
| **单卡权重驻留显存** | $P \cdot b_w$（完整副本） | $\dfrac{P \cdot b_w}{N}$ | $P \cdot b_w$（全权重或配合 ZeRO） | $\dfrac{P \cdot b_w}{N}$（各阶段 $L/N$ 层） |
| **单卡 KV Cache 驻留** | $\dfrac{b}{N} \cdot S \cdot c_{\text{kv}}$（各副本独立持有） | $\dfrac{b \cdot S \cdot c_{\text{kv}}}{N}$（按头切分，无冗余） | $\dfrac{b \cdot S \cdot c_{\text{kv}}}{N}$（Attention 按头切分，与 TP 同布局） | $\dfrac{b \cdot S \cdot c_{\text{kv}}}{N}$（仅存本阶段 $L/N$ 层 KV） |
| **单步 HBM 权重读取** | $P \cdot b_w$ | $\dfrac{P \cdot b_w}{N}$（聚合 $N\times$ HBM 带宽） | $P \cdot b_w$ | $\dfrac{P \cdot b_w}{N}$（仅读本阶段层权重） |
| **单步 HBM KV 读取** | $\dfrac{b \cdot S \cdot c_{\text{kv}}}{N}$ | $\dfrac{b \cdot S \cdot c_{\text{kv}}}{N}$ | $\dfrac{b \cdot S \cdot c_{\text{kv}}}{N}$ | $\dfrac{b \cdot S \cdot c_{\text{kv}}}{N}$ |
| **整模型单卡通信字节量** | **$0$**（推理期无梯度同步） | $4 L \cdot \dfrac{N-1}{N} \cdot B_{\text{tok}} d b_a$（$2L$ 次 AllReduce） | $2 L \left(1 + \dfrac{H_{\text{kv}}}{H_q}\right)\dfrac{N-1}{N}\cdot\dfrac{B_{\text{tok}} d b_a}{N}$（$2L$ 次 All-to-All） | 阶段边界 P2P：$B_{\text{tok}} d b_a$（中间阶段收发各一次） |
| **关键路径同步依赖** | **$0$ 次** | $2 L$ 次全局集合通信（$\alpha(N)$ 敏感） | $2 L$ 次全局 All-to-All（$\alpha(N)$ 敏感） | $N - 1$ 跳串行流水依赖，气泡占比 $\dfrac{N-1}{M + N - 1}$ |
| **核心优势场景** | 高并发吞吐、满足单卡显存时的零通信扩展 | 突破单卡显存墙、压低低并发 Decode TPOT | 长上下文 Prefill 与大 Batch，大幅削减互联流量 | 跨低带宽节点（InfiniBand）部署超大模型且微批充足 |

### 1.3 Megatron-LM 张量并行（TP）的列/行配对切分原理

在 Transformer 层内，经典 1D 张量并行之所以能把每层跨卡同步压缩到恰好 **$2$ 次 `AllReduce`**，依赖的是**列并行**（Column-Parallel）与**行并行**（Row-Parallel）的成对耦合：

1. **注意力子层**：输入隐藏状态 $X \in \mathbb{R}^{B_{\text{tok}} \times d}$ 在所有 $T$ 张卡上完整复制。$W_Q, W_K, W_V$ 沿输出维度按列均分（每张卡持有 $H_q/T$ 个 Query 头与 $H_{\text{kv}}/T$ 个 KV 头）；局部自注意力在每张卡独立完成（无需跨卡通信）；输出投影 $W_O$ 沿输入维度按行切分，各卡计算局部矩阵乘 $Y_i = \text{Attn}_i \, W_{O,i} \in \mathbb{R}^{B_{\text{tok}} \times d}$，最后执行 **第 1 次 `AllReduce(Sum)`** 合并出完整的注意力输出 $Y = \sum_{i=1}^{T} Y_i$。
2. **前馈网络子层（SwiGLU MLP）**：`gate_proj` 与 `up_proj` 沿中间隐维 $d_{\text{ff}}$ 按列均分，各卡独立计算局部激活 $\text{SiLU}(X W_{\text{gate},i}) \odot (X W_{\text{up},i})$；随后 `down_proj` 沿输入维度按行切分并输出局部结果，执行 **第 2 次 `AllReduce(Sum)`** 恢复完整激活进入残差连接。

需要警惕两个结构性边界：第一，在带宽最优的 Ring AllReduce 下，单次 `AllReduce` 单卡单向发送字节量为 $2\frac{T-1}{T} M$（Scatter-Reduce 与 AllGather 各占 $\frac{T-1}{T} M$），因此单层两处同步总通信量 $4\frac{T-1}{T} B_{\text{tok}} d b_a$ **不随 $T$ 增大而缩减**；第二，一旦 $T > H_{\text{kv}}$，无法再把每个 KV 头唯一映射到单张卡，被迫将相同 KV 头在多张卡上重复存储与读取（复制倍数 $T / H_{\text{kv}}$），直接侵蚀长上下文显存容量。

---

## 2. 必读论文 1：FlexFlow——SOAP 四维空间与离散事件模拟器

**文献出处**：Zhihao Jia, Matei Zaharia, Alex Aiken (Stanford University), *Beyond Data and Model Parallelism for Deep Neural Networks*, SysML / MLSys 2019 (`arXiv:1807.05358`, [论文链接](https://arxiv.org/abs/1807.05358))。

### 2.1 研究动机：传统 DP/MP 二分法的结构性失效

早期分布式深度学习框架（如 TensorFlow、PyTorch DDP、Caffe2）通常将并行化策略粗糙地二分为**数据并行**（Data Parallelism, DP）与依赖专家手工规则的**模型并行**（Model Parallelism, MP）。当面对真实工业级复杂计算图与异构集群拓扑时，这种二分法暴露出三重根本瓶颈：

1. **纯数据并行的扩展性悬崖**：每台设备保存全量模型参数副本，仅切分样本批（Batch）。一旦单卡显存无法容纳超大模型，或受延迟与优化收敛限制无法继续拉大全局 Batch Size，梯度/参数 `AllReduce` 通信占比迅速压倒计算时间，强扩展性（Strong Scaling）崩溃。
2. **手工模型并行难以适配异构算子图**：真实网络（如包含多分支 Inception 块的 CNN、带有巨型 Embedding 表与密集 MLP 的 DLRM 推荐模型、多层 RNN/LSTM 以及 Transformer）内部不同算子的计算访存比和参数体量相差几个数量级——例如嵌入表与全连接层参数极大但计算量小，而卷积层参数极小但中间激活张量巨大。全图采用单一并行维度，必然在某些层引发严重通信拥塞，在另一些层造成硬件算力闲置。
3. **硬件互联拓扑高度非对称**：真实 GPU 集群存在多级带宽与延迟层次（单机同组 NVLink 带宽高达数百 GB/s，跨槽位 PCIe 约 $16\text{–}32\text{ GB/s}$，跨节点 InfiniBand / RoCE 带宽更低且延迟更高）。依赖固定模板的手工策略无法针对特定集群拓扑联合优化算子切分与设备放置（Placement）。

### 2.2 SOAP 四维并行搜索空间

FlexFlow 的核心理论贡献在于证明：**所有传统手工数据并行、模型并行、流水线并行以及混合并行变体，均可被统一形式化为单个算子级多维空间中的特例**。对于算子计算图 $G = (V, E)$ 中的每一个算子 $o_i \in V$，FlexFlow 定义了四个正交的可并行化维度，合称 **SOAP 搜索空间**：

| 维度符号 | 英文全称 | 物理切分对象 | 典型并行语义与代表算子 |
| :--- | :--- | :--- | :--- |
| **S** | **Sample**（样本维） | 输入与输出张量的批（Batch / Sample）维度 | 对应传统数据并行（DP）；对无状态中间激活无需引入跨设备数据依赖 |
| **O** | **Operator**（算子维） | 将不同算子或无数据依赖的并行子图分配到互不相交的设备集合 | 统一表达层间流水线并行（Pipeline Parallelism）与多分支图并行（如 Inception 分支、独立注意力头子图） |
| **A** | **Attribute**（属性/特征维） | 单个样本内部激活张量的非批维度（空间高宽 $H/W$、序列长度 $S$、特征通道） | 涵盖图像空间切分（Spatial Partitioning）、序列并行（Sequence Parallelism）及隐维激活切分 |
| **P** | **Parameter**（参数维） | 算子内部可学习权重参数张量的维度（如矩阵输出列/输入行、卷积核输出通道、Embedding 词表行） | 对应张量模型并行（TP）；若沿矩阵乘规约维切分，输出端自动触发局部归约（`AllReduce` / `ReduceScatter`） |

在形式化定义上，每个算子 $o_i$ 拥有一个由其张量语义决定的**可并行维度集合** $P_i$（例如二维卷积的 $P_i$ 包含 Sample、空间 $H/W$ 以及输出通道 $C_{\text{out}}$；矩阵乘法 $Y = X W$ 的 $P_i$ 包含样本维 $B$、输入规约维 $d_{\text{in}}$ 与输出列维 $d_{\text{out}}$）。算子 $o_i$ 的**并行配置** $c_i$ 指定了在 $P_i$ 各维上的切分度向量，并把由此切分出的每一个子任务（Sub-task）映射到硬件设备图 $D = (V_D, E_D)$ 中的具体物理计算设备上。

当有向边 $(o_i \to o_j) \in E$ 两端的相邻算子选择了不同的并行配置（$c_i \neq c_j$）时——例如上游算子 $o_i$ 沿 **Parameter** 维切分、下游算子 $o_j$ 沿 **Sample** 维切分——FlexFlow 运行时自动计算输出子张量切片与下游输入子张量切片之间的**几何交集（Geometric Intersection）**，并在算子边界插入语义等价的最小代价**重切分通信**（Resharding）原语（点对点 `Send/Recv`、`AllGather`、`ReduceScatter`、`AllReduce` 或 `All-to-All`）。这一机制确保 SOAP 空间内任意合法策略在数学上均与单设备串行执行严格等价。

### 2.3 高速离散事件执行模拟器（Execution Simulator）与 Delta Simulation

由于计算图中的每个算子都可以独立选取 SOAP 配置，合法策略空间随算子数与设备数呈指数爆炸（大型计算图可达 $10^{20}$ 以上）。早期基于强化学习的设备放置方法需要把每个候选方案实际编译并下发至物理集群跑通迭代以获取反馈，单次评估耗时长达数秒至数分钟，无法支撑大规模空间搜索。

FlexFlow 构建了一套**离散事件执行模拟器（Execution Simulator）**，在保持与真实硬件测量误差极低的前提下，将策略评估速度提升**三个数量级（$1000\times$）**：

1. **硬件拓扑建模（Device Graph）**：将物理集群抽象为设备图 $D = (V_D, E_D)$，其中节点表示计算设备（GPU），边表示不同层级的物理互联通道（NVLink、PCIe、QPI、NIC/InfiniBand），每条物理链路记录实测带宽与固定传输延迟。
2. **一次性算子硬件实测（One-Time Operator Profiling）**：在启动搜索之前，模拟器对计算图中的每一类算子在目标单卡硬件上按常见切片尺寸（Slice Shape）进行一次实际计时 Profile，记录精确的内核执行时间 $t_{\text{exec}}(u)$。相比纯理论 FLOPs 估算，实测表直接捕获了 cuBLAS/cuDNN 内核选取、访存合并与算子启动开销。
3. **设备级任务依赖图展开**：给定一个候选全局策略 $\mathcal{P} = \{c_i\}_{o_i \in V}$，模拟器将算子图 $G$ 展开为设备级任务有向无环图 $G_{\mathcal{P}} = (V_{\mathcal{P}}, E_{\mathcal{P}})$。节点 $u \in V_{\mathcal{P}}$ 分为**计算任务**（某 GPU 执行某算子切片）与**通信任务**（某条互联链路传输张量交集切片）；边集 $E_{\mathcal{P}}$ 编码数据依赖与同一硬件设备/链路上的串行执行顺序约束。
4. **关键路径递推**：每个任务节点 $u$ 的最早完成时间满足有向无环图关键路径递推方程：

$$T_{\text{end}}(u) = t_{\text{exec}}(u) + \max_{(v, u) \in E_{\mathcal{P}}} \Big(T_{\text{end}}(v) + t_{\text{comm}}(v \to u)\Big)$$

全局单次迭代执行时间即为末端任务完成时间的最大值：

$$T(\mathcal{P}) = \max_{u \in V_{\mathcal{P}}} T_{\text{end}}(u)$$

5. **增量模拟（Delta Simulation）**：模拟器采用基于优先队列的事件驱动仿真。在搜索过程中，每次提案通常只改动单个算子 $o_i$ 的配置 $c_i$，整张任务图 $G_{\mathcal{P}}$ 中绝大多数子图的拓扑与起止时间戳维持不变。Delta Simulation 仅从受变更算子影响的局部节点出发，顺着任务依赖边增量传播更新时间戳，一旦下游节点的新就绪时间与旧值一致便立即剪枝终止。这一优化将单次策略评估压缩至**亚毫秒级**。

### 2.4 引导式随机搜索（MCMC Search）

依托亚毫秒级增量模拟器，FlexFlow 使用**马尔可夫链蒙特卡洛**（Markov Chain Monte Carlo, MCMC）引导式随机搜索在 SOAP 空间中寻优：

1. **多起点初始化**：从多种经典专家启发式策略（如纯 DP、纯 MP、或已有混合基线）出发启动搜索链，避免陷入劣质初始化盆地。
2. **局部扰动提案**：每步随机选取计算图中的一个算子 $o_i$（或小规模相邻算子簇），对其 SOAP 配置 $c_i$ 进行合法随机扰动（更改并行轴、切分度或设备映射），生成候选策略 $\mathcal{P}'$。
3. **Metropolis-Hastings 接受准则**：调用 Delta Simulator 估算 $T(\mathcal{P}')$，并按如下概率决定是否转移至候选策略 $\mathcal{P}'$：

$$P_{\text{accept}}(\mathcal{P} \to \mathcal{P}') = \min\!\left(1,\; \exp\!\Big(\beta \cdot \big(T(\mathcal{P}) - T(\mathcal{P}')\big)\Big)\right)$$

其中 $\beta > 0$ 为控制探索–利用权衡的逆温超参数。只要候选策略更快（$T(\mathcal{P}') < T(\mathcal{P})$），系统以概率 $1$ 无条件接受；即便候选策略略慢，系统也以指数衰减概率接受，从而有效越过局部极小值。

### 2.5 实证结果与 LLM 推理视角下的四项结构性局限

在 6 个真实 DNN 基准（AlexNet、ResNet-101、Inception-v3、RNNLM、NMT 以及大规模 DLRM 推荐模型）与两套不同互联拓扑的 GPU 集群上，FlexFlow 验证了自动并行的强大潜力：

- **端到端加速**：即便将全部搜索时间计入训练总耗时，FlexFlow 仍比手工调优基准取得最高 **$3.8\times$ 的吞吐提升**，并在大节点数上展现显著更优的强扩展性。
- **自动发现反直觉混合策略**：例如在 DLRM 上自动发现“嵌入表沿 Parameter 维并行 + 顶层 MLP 沿 Sample 维并行”的混合架构；在 Inception-v3 与 RNNLM 上自动组合 Operator 维分支并行与 Sample/Parameter 切分。
- **高保真模拟精度**：模拟器对真实执行时间的预测误差在多数基准与集群拓扑下保持极低水平，使模拟排序与真实硬件最优解高度一致。

然而，站在 **CS349D 现代 LLM 在线推理系统** 的视角审视，FlexFlow 存在四项无法靠单纯调参弥补的结构性局限：

1. **静态张量形状假设**：FlexFlow 假设整个生命周期内每个算子的张量维度恒定不变；而在线 LLM 服务采用迭代级连续批处理（Continuous Batching，见 [Lecture 05](../lec05-batching/)），每一步活跃请求数与序列长度都在动态增减，无法用单一静态图形状刻画。
2. **缺失有状态 KV Cache 建模**：训练图只有瞬时前向激活与反向梯度，而 LLM 推理的核心显存容量墙与带宽墙均源自跨数百步持久化驻留的 **KV Cache**；FlexFlow 未对 KV 显存占用约束、跨步分页复用及显存碎片进行建模。
3. **单目标吞吐最小化**：MCMC 目标函数仅最小化单步迭代墙钟时间 $T(\mathcal{P})$，无法刻画在线推理中 **TTFT 与 TPOT 双 SLO 约束下的延迟–吞吐帕累托权衡**。
4. **Prefill 与 Decode 同构假设**：同一张静态并行图无法同时最优适配计算受限的 Prefill 与显存带宽受限的 Decode——这一核心矛盾直接驱动了 Pope et al. 的多维帕累托分析、LoongServe 的弹性序列并行、Arctic Shift Parallelism 以及 [Lecture 06](../lec06-disaggregation/) 的 PD 物理分离架构。

---

## 3. 必读论文 2：Efficiently Scaling Transformer Inference——多维切分与帕累托前沿

**文献出处**：Reiner Pope, Sholto Douglas, Aakanksha Chowdhery, Jacob Devlin, James Bradbury (Google Research), *Efficiently Scaling Transformer Inference*, MLSys 2023 (`arXiv:2211.05102`, [论文链接](https://arxiv.org/abs/2211.05102))。

### 3.1 问题定义：500B+ 大模型推理的三重物理壁垒

当稠密 Transformer 参数规模突破 500B 量级（以 **PaLM 540B** 为核心评测对象：$L=118$，$d=18{,}432$，$H_q=48$，$d_h=256$，支持 $2048+$ Token 上下文），并在生产交互场景中要求低延迟生成时，系统同时撞上三重硬物理壁垒：

1. **显存容量墙**（Memory Capacity Wall）：540B 参数仅 BF16 权重就占据 $1.08\text{ TB}$，远超单芯片 HBM 容量（TPU v4 单芯片仅 $32\text{ GB}$ HBM，H100 单卡为 $80\text{ GB}$）；在长上下文与大并发下，KV Cache 进一步占据数百 GB 显存。
2. **HBM 带宽墙**（Memory Bandwidth Wall）：小 Batch Decode 阶段每步必须全量扫过权重与历史 KV Cache，导致模型算力利用率（MFU）跌至个位数百分比。
3. **片间互联通信墙**（ICI Communication Wall）：为了聚合更多芯片的 HBM 带宽以压低 TPOT 而盲目扩大张量并行度时，跨芯片激活同步的带宽开销与随环路跳数增长的同步固定延迟 $\alpha(T)$ 会迅速取代 HBM 读取成为新的主导瓶颈。

### 3.2 多维切分体系：1D 权重平稳、激活平稳与 2D/3D 联合切分

Pope 等人针对 **Google TPU v4**（具备 3D Torus 片间高速互联 ICI，单芯片 BF16 峰值算力 $275\text{ TFLOPS}$、HBM 带宽 $1.2\text{ TB/s}$、单链路约 $50\text{ GB/s}$ 双向 Torus 互联）建立了系统的多维张量切分分析框架。考虑矩阵乘 $Y = X W$，其中激活 $X \in \mathbb{R}^{B \times d}$，权重 $W \in \mathbb{R}^{d \times f}$，使用 $N$ 颗芯片：

#### （1）1D Weight-Stationary 切分（权重平稳 / 传统 Megatron-LM TP）

- **切分方式**：权重矩阵沿列或行切分为 $N$ 份并**永久驻留**于各芯片 HBM（每芯片仅存 $1/N$ 权重）；每层计算时通过 `AllGather` 与 `ReduceScatter`（或等价 `AllReduce`）在芯片间传递激活张量。
- **适用边界与瓶颈**：当批大小较小或中等（激活体积远小于权重体积）时，搬运小激活远比搬运大权重划算，因此是低延迟 Decode 的自然起点。但当芯片阵列扩展到 $N = 64\text{–}512$ 时，1D 切分暴露出两大缺陷：单卡通信字节量 $O(B d)$ 不随 $N$ 缩小，且 1D 环路最大跳数按 $O(N)$ 线性增长，同步启动延迟 $\alpha(N)$ 急剧恶化。

#### （2）1D Activation-Stationary 切分（激活平稳）

- **切分方式**：激活张量按批/序列维度切分后保持本地不动，而**权重张量**在计算前通过 `AllGather` 跨芯片收集（语义类似训练中的 ZeRO-3 / FSDP）。
- **适用边界与交叉条件**：仅当单步总 Token 数 $B_{\text{tok}}$ 极大、导致每层激活总字节数反超权重总字节数（例如超大规模批处理或极端长序列）时，移动权重才比移动激活通信量更小。在常规交互式低延迟 Decode 下，反复跨片拉取百亿级权重会产生灾难性延迟。

#### （3）2D 与 3D 权重–激活联合切分（Multi-Axis Weight & Activation Sharding）

为了打破 1D 切分在 $N$ 较大时的 $O(N)$ 环路跳数与恒定 $O(Bd)$ 通信量上限，Pope 等人充分利用 TPU v4 物理上的 **2D/3D Torus 网格拓扑**（$X \times Y$ 或 $X \times Y \times Z$），将权重与激活同时沿多条正交物理轴切分：

- **2D 联合切分执行流程**（在 $N = X \times Y$ 网格上计算 $Y_{\text{out}} = X_{\text{in}} W$）：
  1. 初始布局：输入激活切分为 $X_{[B_X, d_Y]}$（沿 $X$ 轴分批/Token、沿 $Y$ 轴分特征维），权重切分为 $W_{[d_Y, f_X]}$（沿 $Y$ 轴分输入维、沿 $X$ 轴分输出维，每芯片仅存 $\frac{1}{XY}$ 权重）；
  2. 沿 $Y$ 轴执行局部 `AllGather_Y(X)`（或沿 $X$ 轴收集权重），在本地完成局部矩阵乘并得到沿输入维分布的部分和；
  3. 沿正交轴执行局部 `ReduceScatter` 归约输出，得到同样按双轴切分的输出张量 $Y_{[B_X, f_Y]}$，无缝衔接下一层。
- **量级收益**：
  1. **同步跳数骤降**：每次集合通信仅在长度为 $X \approx \sqrt{N}$ 或 $Y \approx \sqrt{N}$ 的短子环上进行，通信跳数从 $O(N)$ 缩减至 **$O(\sqrt{N})$**（在 3D Torus 上采用 3D 切分时进一步降至 **$O(N^{1/3})$**）；
  2. **激活通信字节量随 $\sqrt{N}$ 下降**：每个芯片仅需沿局部子环传输已被另一轴切分后的局部激活（通信字节量从 $O(B d)$ 缩减至 **$O(B d / \sqrt{N})$**），使 2D/3D 切分在 64–512 芯片的大规模 TPU 切片上大幅超越 1D TP。

#### （4）流水线并行（Pipeline Parallelism, PP）在推理中的权衡

沿层维度将 $L$ 层切分至 $P_{\text{pp}}$ 个阶段，相邻阶段之间仅需点对点（P2P）传输激活张量，通信字节量极低，非常适合跨低带宽网络扩展。然而在单请求或极小 Batch 的交互式 Decode 下，同一时刻流水线中仅有一个微批活跃，其余 $P_{\text{pp}} - 1$ 个阶段彻底空转（气泡率高达 $\frac{P_{\text{pp}}-1}{P_{\text{pp}}}$），**完全无法像 TP 那样聚合多芯片 HBM 带宽来压低单请求 TPOT**。仅当并发批极大、能够切分出 $M \gg P_{\text{pp}}$ 个微批以摊薄气泡并追求纯吞吐最大化时，PP 才具备帕累托优势。

### 3.3 Prefill 与 Decode 解析性能模型与帕累托前沿推导

设集群总芯片数 $N = D \cdot T$（组织为 $D$ 路数据并行副本，每个副本内部采用 $T$ 路模型/张量并行），每副本当前并发批大小为 $b$（全集群总并发 $B = D \cdot b$），请求平均上下文长度为 $S$。

#### 1. Prefill 阶段解析模型（计算受限与通信重叠）

在单次处理 $B_{\text{tok}} = b \cdot S$ 个 Token 的 Prefill 阶段，高算术强度使执行处于计算受限区。借助 TPU 双向 Torus 环，XLA SPMD 编译器将大型 `AllGather` / `ReduceScatter` 拆解为双向异步流水微块，与庞大的矩阵乘计算深度重叠（Communication-Computation Overlapping），几乎完全掩盖通信带宽开销。因此 Prefill 优化的核心是消除气泡并维持高算力饱和度——Pope 等人在 PaLM 540B 大 Batch Prefill 上实现了高达 **76% MFU**。

#### 2. Decode 阶段四分量延迟模型

在 $T \le H_{\text{kv}}$（无 KV 头跨卡复制）条件下，单个 Decode 步的四项硬件耗时分别为：

1. **权重 HBM 读取耗时**：

$$t_{\text{weight}}(T) = \frac{P \cdot b_w}{T \cdot B_{\text{HBM}}}$$

2. **KV Cache HBM 读取耗时**：

$$t_{\text{kv}}(b, T) = \frac{b \cdot S \cdot c_{\text{kv}}}{T \cdot B_{\text{HBM}}}$$

3. **矩阵乘与注意力计算耗时**：

$$t_{\text{comp}}(b, T) = \frac{2 P \cdot b + 4 L \cdot b \cdot S \cdot H_q d_h}{T \cdot F_{\text{chip}}} \approx \frac{2 P \cdot b}{T \cdot F_{\text{chip}}}$$

4. **跨芯片集合通信耗时**（以 1D TP 每层两次 AllReduce 为基准；在 2D 切分下带宽项获得约 $\sqrt{T}$ 缩减，同步延迟项跳数从 $O(T)$ 降至 $O(\sqrt{T})$）：

$$t_{\text{comm}}^{1\text{D}}(b, T) = 2 L \left(\alpha(T) + \frac{2(T-1)}{T} \cdot \frac{b \cdot d \cdot b_a}{B_{\text{ICI}}}\right)$$

单步 Decode 总延迟（TPOT）近似为计算与 HBM 访存重叠取大值，再叠加无法完全掩盖的同步通信耗时：

$$t_{\text{step}}(b, T) \approx \max\!\Big(t_{\text{comp}}(b, T),\; t_{\text{weight}}(T) + t_{\text{kv}}(b, T)\Big) + t_{\text{comm}}(b, T)$$

#### 3. 屋顶线临界批大小 $b^*(S)$ 与分母崩塌效应

令计算耗时等于 HBM 总访存耗时（$t_{\text{comp}} = t_{\text{weight}} + t_{\text{kv}}$），消去 $T$ 后解得每副本从 HBM 带宽受限跨入计算受限的**临界批大小** $b^*(S)$：

$$b^*(S) = \frac{P \cdot b_w}{\dfrac{2 P B_{\text{HBM}}}{F_{\text{chip}}} - S \cdot c_{\text{kv}}} \;\xrightarrow{\,S \cdot c_{\text{kv}} \to 0\,}\; b_0^* = \frac{F_{\text{chip}} \cdot b_w}{2 B_{\text{HBM}}}$$

该闭式解揭示了支配现代 LLM 推理硬件架构的三条定量铁律：

1. **硬件平台算存比决定的理论门槛 $b_0^*$**：
   - **TPU v4 BF16**（$F_{\text{chip}} = 275\text{ TFLOPS}$，$B_{\text{HBM}} = 1.2\text{ TB/s}$，$b_w = 2$）：$b_0^* \approx \mathbf{229}$；启用 **INT8 权重量化**（$b_w = 1$）后 $b_0^*$ 减半至 **$\mathbf{115}$**。
   - **NVIDIA H100 SXM BF16**（$F_{\text{chip}} = 989\text{ TFLOPS}$，$B_{\text{HBM}} = 3.35\text{ TB/s}$，$b_w = 2$）：$b_0^* \approx \mathbf{295}$。这解释了为何新代 GPU 算力增速快于 HBM 带宽增速，导致小 Batch Decode 更难吃满 Tensor Core。
2. **长上下文下的分母崩塌效应**：当上下文长度 $S$ 增大至满足 $S \cdot c_{\text{kv}} \ge \frac{2 P B_{\text{HBM}}}{F_{\text{chip}}}$ 时，分母变为零或负数，有限正数解 $b^*$ 彻底消失！物理含义在于：每新增一条并发请求所带来的 KV Cache 读取耗时增幅已经超过其新增的矩阵乘计算耗时——**无论把 Batch Size 扩到多大，系统都将被永久锁死在 HBM 带宽受限区**。
3. **吞吐、MFU 与帕累托前沿决策规律**：全集群生成吞吐与 **MFU**（Model FLOPs Utilization）为：

$$\text{Throughput}(b, T) = \frac{D \cdot b}{t_{\text{step}}(b, T)} = \frac{N \cdot b}{T \cdot t_{\text{step}}(b, T)}, \qquad \text{MFU}(b, T) = \frac{2 P \cdot \text{Throughput}(b, T)}{N \cdot F_{\text{chip}}}$$

- **极致低延迟区（$b \ll b^*$）**：$t_{\text{weight}}(T) \propto 1/T$ 主导。应**增大 $T$、减少 $D$** 以线性聚合 $T \cdot B_{\text{HBM}}$ 带宽，压低单请求 TPOT，直至 $t_{\text{comm}}(b, T)$ 中的 $\alpha(T)$ 抵消收益。
- **极致高吞吐 / 高 MFU 区（$b \ge b^*$）**：$t_{\text{comp}}$ 主导，增大 $T$ 不但不再提升计算访存比，反而让每步额外支付 $t_{\text{comm}}(b, T)$ 通信税并拉低 MFU。此时应**将 $T$ 压缩至刚好容纳模型权重与 KV Cache 的最小可行值，将剩余全部芯片转化为零跨副本通信的 DP 副本（增大 $D$）**。

### 3.4 Multi-Query Attention（MQA）协同切分与底层优化三件套

1. **MQA 打破 KV 带宽墙与容量墙**：
   - 在标准多头注意力（MHA）中，$H_{\text{kv}} = H_q$（PaLM 540B 中 $H_q = 48$），单 Token 全层 BF16 KV 体积高达 $2 \times 118 \times 48 \times 256 \times 2\text{ B} \approx 5.80\text{ MB/tok}$，极易引发显存溢出与上述“分母崩塌”。
   - **Multi-Query Attention**（MQA）让全部 $H_q$ 个 Query 头共享**单个 Key/Value 头**（$H_{\text{kv}} = 1$），使 $c_{\text{kv}}$ 直接暴降 **$H_q\times$**（PaLM 540B 上降 $48\times$，至约 $0.121\text{ MB/tok}$），在不牺牲模型质量的前提下配合恰当切分，实现高达 **$32\times$ 的上下文长度扩展**。
   - **关键切分陷阱与解法（$T > H_{\text{kv}}$ 时的 KV 去冗余）**：在 MQA（$H_{\text{kv}} = 1$）下，任意 $T > 1$ 都必然满足 $T > H_{\text{kv}}$。若沿用朴素按头切分 TP，单个 KV 头将被完整复制到全部 $T$ 颗芯片上，白白浪费 $T\times$ 显存容量与带宽！Pope 等人的核心工程破局在于：**将 MQA 的 KV Cache 沿 Batch 维度（而非注意力头维度）跨芯片切分**，仅在 Attention 前后对小体积激活做轻量重切分，彻底消除 KV 复制。
   - *架构演进*：现代主流开源模型（如 Llama-3、Qwen3、Mistral）普遍采用折中的 **GQA**（Grouped-Query Attention，$1 < H_{\text{kv}} < H_q$），在兼顾训练稳定性与表达能力的同时将 KV 体积压低 $4\times\text{–}8\times$。

2. **底层系统协同优化三件套**：
   - **INT8 权重量化**（Weight-Only INT8 Quantization）：权重以 INT8 存储（$b_w = 1\text{ B}$）并在片上寄存器反量化为 BF16 参与矩阵乘，直接将权重 HBM 读取耗时 $t_{\text{weight}}(T)$ 与临界批大小 $b_0^*$ 双双减半。
   - **AllGather 权重 vs. AllGather 激活自适应选择**：针对每一层的形状与当前批大小，自动在权重平稳（传递激活）与激活平稳（传递权重）之间选择总通信字节量更小的一侧。
   - **双向环计算–通信重叠**：通过 XLA SPMD 将集合通信切分为沿 3D Torus 双向链路并发流转的微块，使其与矩阵乘流水线深度重叠。

### 3.5 PaLM 540B 实证前沿与 TPU → GPU 拓扑迁移启示

在 TPU v4 切片上针对 **PaLM 540B**（上下文长度 $2048$）的系统评测确立了全面超越 FasterTransformer 的延迟–MFU 帕累托前沿：

- **低延迟生成模式**（小 Batch + 高路数多维切分 + INT8 权重量化）：实现仅 **29 ms/token** 的生成延迟；
- **高吞吐 Prefill 模式**（大 Batch + 最小化冗余通信 + 2D 联合切分）：达到 **76% MFU**。

> **硬件拓扑迁移警告（TPU 3D Torus vs. GPU NVLink + InfiniBand）**：TPU v4 的 2D/3D 切分能够高效扩展至 64–512 芯片，高度依赖其片间 3D Torus 全向均匀低延迟 ICI 互联。反观主流 GPU 集群，单机内 NVLink（H100 SXM 单向聚合 $450\text{ GB/s}$）与跨机 InfiniBand（单卡 $50\text{–}100\text{ GB/s}$）之间存在 **$5\times\text{–}9\times$ 的带宽断崖**。因此，在 GPU 集群上落地时必须遵循层级约束：将高通信频次的 TP 与 2D 切分严格限定在单节点 NVLink 域内（通常 $T \le 8$），跨节点扩展则依赖 PP、DP 或 [Lecture 06](../lec06-disaggregation/) 的 Prefill–Decode 异构分离。

---

## 4. 选读论文 1：Alpa——算子内 ILP 与算子间 DP 两层自动并行

**文献出处**：Lianmin Zheng, Zhuohan Li, Hao Zhang, Yonghao Zhuang, Zhifeng Chen, Yanping Huang, Yida Wang, Yuanzhong Xu, Dacheng Zhuo, Eric P. Xing, Joseph E. Gonzalez, Ion Stoica (UC Berkeley / Google), *Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed Deep Learning*, USENIX OSDI 2022 (`arXiv:2201.12023`, [论文链接](https://arxiv.org/pdf/2201.12023))。

### 4.1 为何 FlexFlow 扁平搜索必须向分层编译演进？

尽管 FlexFlow 奠定了自动并行搜索的理论范式，但在向百亿至千亿参数大模型与多机层级 GPU 集群扩展时，其扁平化的 SOAP 随机搜索面临两项根本挑战：

1. **搜索空间维数灾难与局部最优陷阱**：千亿大模型计算图动辄包含数千算子，扁平 MCMC 逐算子随机扰动极难协同发现“跨节点切分流水线阶段 + 节点内混合 DP/TP 切分”这种需要全局结构性重组的高效 3D 并行计划。
2. **忽视层级集群带宽断崖**：GPU 集群的节点内 NVLink 通信与节点间以太网/IB 通信存在近一个数量级的带宽差距。最优执行计划在物理结构上天然呈现两层解耦——高频集合通信必须局限在节点内高速设备网格，跨节点仅保留极低频的阶段边界点对点激活传递。

### 4.2 两层分级并行编译架构（Two-Level Hierarchical Abstraction）

Alpa 的核心洞察在于将分布式并行的庞大空间正交分解为**算子内并行**（Intra-Operator Parallelism）与**算子间并行**（Inter-Operator Parallelism）两个层级，并为每一层设计多项式/精确数学规划求解器：

#### 1. 算子内并行层（Intra-Op Pass）：面向高速子网格的整数线性规划（ILP）

- **抽象定位**：在通信带宽相对均匀的高速逻辑二维设备网格（Device Mesh，形状 $d_1 \times d_2$，例如单台 $8\times\text{A100/H100}$ 节点或高速互联子集群）内部，利用 SPMD 切分规范（沿用 XLA GSPMD 表示）统一刻画 **DP、TP 以及两者的任意 2D 混合切分**。
- **ILP 精确建模**：
  - 对阶段子图 $G_{\text{stage}} = (V_{\text{stage}}, E_{\text{stage}})$ 中的每个算子 $v \in V_{\text{stage}}$，枚举其全部合法张量切分规范集合，为第 $k$ 种切分方案引入二元决策变量 $s_{v,k} \in \{0, 1\}$，满足单选约束 $\sum_k s_{v,k} = 1$；
  - 对每条依赖边 $(u \to v) \in E_{\text{stage}}$，引入线性化边转移变量 $e_{u,v,k,l} \in \{0, 1\}$（当且仅当 $u$ 选方案 $k$ 且 $v$ 选方案 $l$ 时取 $1$），由线性等式约束 $\sum_l e_{u,v,k,l} = s_{u,k}$ 与 $\sum_k e_{u,v,k,l} = s_{v,l}$ 严格保证；
  - 节点计算与内部归约通信代价记为 $c_{\text{compute}}(v, k)$，边界重切分通信代价记为 $R_{u,v}(k, l)$（由目标网格轴带宽与 `AllGather`/`ReduceScatter`/`AllReduce`/`All-to-All` 字节量解析算出）；
  - **ILP 目标函数**：联合最小化单网格内计算与通信总执行代价：

$$\min_{\{s_{v,k},\, e_{u,v,k,l}\}} \sum_{v \in V_{\text{stage}}} \sum_{k} s_{v,k} \cdot c_{\text{compute}}(v, k) + \sum_{(u,v) \in E_{\text{stage}}} \sum_{k, l} e_{u,v,k,l} \cdot R_{u,v}(k, l)$$

得益于公共子表达式合并与算子融合（将计算图压缩为数百个高层算子集群），通用 ILP 求解器可在**数秒内求出全局最优的混合 DP+TP 方案**，彻底避免了随机搜索的收敛波动。

#### 2. 算子间并行层（Inter-Op Pass）：面向多机流水线的动态规划（DP）

- **抽象定位**：跨多个高速子设备网格（Sub-meshes）自动划分**流水线并行**（Pipeline Parallelism）阶段，将节点间低带宽链路严格用于传递轻量级阶段边界激活张量。
- **1F1B 流水线延迟目标与 DP 递推**：
  - 将拓扑排序后的 $K$ 个算子层划分为 $S$ 个连续计算阶段（Stages），第 $s$ 个阶段涵盖算子区间 $[l_s, r_s]$ 并分配给一个形状为 $(n_s, m_s)$ 的物理子网格（满足集群总卡数守恒 $\sum_{s=1}^{S} n_s m_s = N$）；
  - 通过调用下层 Intra-op ILP 求解器作为子程序，查询阶段 $[i, j]$ 部署在子网格 $(n, m)$ 上、且满足单卡显存容量上限的最优单微批耗时 $t_{\text{intra}}(i, j; n, m)$；
  - 在包含 $B_{\text{mb}}$ 个微批的 1F1B 流水线调度下，端到端执行时间由全部阶段耗时之和与最慢瓶颈阶段共同决定：

$$T_{\text{pipe}} = \sum_{s=1}^{S} t_s + (B_{\text{mb}} - 1) \cdot \max_{1 \le s \le S} t_s$$

  - 由于目标函数同时包含求和项与最大值项，Alpa 固定瓶颈阶段上界 $t_{\max}$ 并在候选集合中枚举，对每个固定的 $t_{\max}$，定义状态 $F(s, k, d;\, t_{\max})$ 表示“使用 $d$ 张设备将前 $k$ 个算子划分为 $s$ 个阶段且每阶段耗时不超过 $t_{\max}$ 时的最小各阶段耗时总和”，写出多项式时间动态规划状态转移：

$$F(s, k, d;\, t_{\max}) = \min_{\substack{i < k,\; (n_s, m_s):\\ n_s m_s \le d,\; t_{\text{intra}}(i+1, k;\, n_s, m_s) \le t_{\max}}} \Big\{ F(s-1, i, d - n_s m_s;\, t_{\max}) + t_{\text{intra}}(i+1, k;\, n_s, m_s) \Big\}$$

  最终取所有合法 $(S, t_{\max})$ 下的 $\min \big(F(S, K, N;\, t_{\max}) + (B_{\text{mb}} - 1)\, t_{\max}\big)$，即可联合求得最优阶段边界、各阶段卡数分配以及每个子网格的逻辑形状 $(n_s, m_s)$。

### 4.3 跨网格重切分运行时与系统影响

在编译生成两层计划后，Alpa 依托 XLA HLO 编译各阶段的 SPMD 可执行模块，并构建了基于 Ray 的分布式运行时协调微批流水线。针对相邻阶段可能具有不同子网格形状（例如阶段 1 为 $1 \times 4$、阶段 2 为 $2 \times 2$）的情形，Alpa 编译期静态生成**跨网格重切分**（Cross-Mesh Resharding）通信调度计划，在运行时以点对点异步通信流无阻塞地搬运边界激活。

在 GPT-3 风格稠密 Transformer、GShard MoE 与 Wide-ResNet 上的评测表明：Alpa 自动生成的计划在标准稠密模型上**媲美甚至略超人工极限调优的 Megatron-LM**；而在缺乏手工专家模板的 MoE 与异构架构上显著胜出。虽然 Alpa 原论文同样聚焦于静态图训练，但其“**节点内高速网格精确切分 + 跨节点流水/副本划分**”的两层解耦范式，直接构成了后续推理集群配置规划器（如 AlpaServe、DistServe 与 NVIDIA Dynamo Planner）的核心方法论基石。

---

## 5. 选读论文 2：LoongServe——面向长上下文的弹性序列并行（ESP）

**文献出处**：Bingyang Wu, Shengyu Liu, Yinmin Zhong, Peng Sun, Xuanzhe Liu, Xin Jin (Peking University / Shanghai AI Lab), *LoongServe: Efficiently Serving Long-Context Large Language Models with Elastic Sequence Parallelism*, SOSP 2024 (`10.1145/3694715.3695948`, [论文链接](https://dl.acm.org/doi/10.1145/3694715.3695948))。

### 5.1 变长长上下文负载下的静态并行困境

随着 LLM 上下文窗口扩展至 $128\text{K}\text{–}1\text{M}$ Token，真实在线生产流量呈现出**极端重尾的请求长度分布**：同一时刻集群既要服务几百 Token 的短对话请求，又要处理数十万 Token 的整本代码库/长文档分析请求。在这种混合变长流量下，任何静态固定并行度配置都会陷入结构性低效：

1. **短请求过度切分**（Over-Sharding）：若为了容纳长请求而全局部署高并行度（如 TP=8 或 SP=16），短请求会被强行切碎到多张 GPU 上，单卡矩阵过小导致 Tensor Core 算力严重空转，且每层 $2L$ 次集合通信固定启动延迟 $\alpha(P)$ 吞噬全部并行收益。
2. **长请求单实例过载与队头阻塞**（Head-of-Line Blocking）：若为了保护短请求而部署低并行度实例（如 TP=1/2），单条 $128\text{K}$ Token 的 Prefill 耗时可达数秒乃至数十秒，不仅严重阻塞同实例队列中的所有后续短请求，还会瞬间打满单卡 KV 显存引发频繁抢占。
3. **同一请求在 Prefill 与 Decode 阶段的并行度错配**：长请求在 Prefill 阶段计算量呈 $O(S^2)$ 爆发，需要高序列并行度（如 $P = 8$ 或 $16$）来压低 TTFT；但转入 Decode 阶段后，每步仅计算 $1$ 个新 Token，继续独占 16 张卡会产生极重的跨卡同步开销与算力浪费。
4. **传统重构并行度时的巨额 KV 迁移代价**：若在 Prefill 结束后将请求迁往低并行度实例继续 Decode，传统架构必须跨机搬运数百 MB 至数十 GB 的历史 KV Cache，传输耗时与网络争抢往往抵消并行度调整的收益。

### 5.2 弹性序列并行（Elastic Sequence Parallelism, ESP）三大核心机制

LoongServe 提出 **Elastic Sequence Parallelism**（ESP），彻底打破“一条请求在全生命周期内绑定固定并行度”的僵化假设，由三大机制协同支撑：

#### 1. 迭代级弹性并行度伸缩（Iteration-Level Elastic Scaling）

LoongServe 将集群中的所有 GPU 统一纳入弹性资源池，并在**每次迭代边界**根据实时队列形态动态伸缩每个请求组的序列并行度：

- **弹性扩容**（Scale-Up）：当超长 Prompt 到达或突发大批量请求涌入时，系统动态聚合多个空闲或低负载 GPU 实例（例如临时将原本各自独立运行短请求的多个 1-GPU / 2-GPU 实例组合成 8-GPU 或 16-GPU 序列并行组），共同并行切分长请求的 Prefill 计算，将长尾 TTFT 压低至 SLO 之内。
- **弹性缩容**（Scale-Down）：一旦长请求的 Prefill 完成转入 Decode，或并发结构变化，该请求的活跃计算立即缩容至更少 GPU 上推进，把释放出的 GPU 算力立刻归还资源池服务新到达的短请求，彻底消除 GPU 空转气泡。

#### 2. 多主多从分块注意力与 KV 零迁移（Zero-Migration KV Management）

ESP 得以实现“毫秒级无痛弹性缩容”的关键突破，在于**把历史 KV Cache 物理原地留在生成它们的 GPU 上，绝不跨卡迁移**：

- 假设某条长请求在 Prefill 阶段使用 $P_{\text{pre}}$ 张 GPU 沿序列维并行计算并生成了 $P_{\text{pre}}$ 份历史 KV Cache 切片 $\{(K^{(r)}, V^{(r)})\}_{r=1}^{P_{\text{pre}}}$，这些切片**原地（In-Place）驻留在各自主卡的 HBM 中**。
- 进入 Decode 阶段后，即使该请求已缩容为由主控节点驱动执行非注意力层，在计算 Self-Attention 时，主控节点**无需把数十 GB 的历史 KV 拉回本地**，而是仅将体积微不足道（仅数 KB）的当前步 Query 向量 $q_t \in \mathbb{R}^{1 \times d}$ 广播给持有历史 KV 切片的 $P_{\text{pre}}$ 张远程 GPU。
- 每张持卡 GPU $r \in \{1, \dots, P_{\text{pre}}\}$ 在本地利用 FlashAttention 并行计算局部注意力输出 $o^{(r)}$ 及其在线 Softmax 归一化统计量（局部最大 logit $m^{(r)}$ 与局部指数和 $\ell^{(r)}$，等价于标量 LogSumExp）：

$$m^{(r)} = \max_{j \in \mathcal{I}_r} \frac{q_t (k_j)^T}{\sqrt{d_h}}, \qquad \ell^{(r)} = \sum_{j \in \mathcal{I}_r} \exp\!\left(\frac{q_t (k_j)^T}{\sqrt{d_h}} - m^{(r)}\right), \qquad o^{(r)} = \frac{1}{\ell^{(r)}} \sum_{j \in \mathcal{I}_r} \exp\!\left(\frac{q_t (k_j)^T}{\sqrt{d_h}} - m^{(r)}\right) v_j$$

- 最后仅需跨卡归约极小的 $(o^{(r)}, m^{(r)}, \ell^{(r)})$ 三元组，利用精确在线 Softmax 合并恒等式还原数学无损的全局注意力输出：

$$m_{\text{global}} = \max_{1 \le r \le P_{\text{pre}}} m^{(r)}, \qquad \ell_{\text{global}} = \sum_{r=1}^{P_{\text{pre}}} \ell^{(r)} \exp\!\big(m^{(r)} - m_{\text{global}}\big)$$

$$o_{\text{global}} = \frac{1}{\ell_{\text{global}}} \sum_{r=1}^{P_{\text{pre}}} \ell^{(r)} \exp\!\big(m^{(r)} - m_{\text{global}}\big) \, o^{(r)}$$

这种“**移动几 KB 的 Query 与局部统计量，而不是移动几十 GB 的历史 KV**”的设计（本质上是计算向数据靠拢，Function Shipping），使并行度弹性调整几乎零开销，同时天然避免了长请求 KV 挤爆单机显存的显存倾斜问题。

#### 3. 统一弹性调度器（Unified Elastic Scheduler）

LoongServe 的全局调度器实时感知队列中所有请求的剩余 Prefill 长度、已分布 KV 的物理卡位、各卡当前显存余量以及 TTFT/TPOT 剩余松弛度（Slack），协同决策每一步迭代的并行度划分、GPU 组队与 Chunked Prefill 混批计划。在涵盖短对话与超长文档混合分布的真实工作负载评测中，LoongServe 相比静态 TP/SP 部署与静态 Prefill–Decode 分离系统均显著压低了长尾 TTFT，并取得数倍的有效吞吐（Goodput）提升。

---

## 6. 选读论文 3：Arctic Inference 与 Shift Parallelism——运行时零重排切换

**文献出处**：Samyam Rajbhandari, Mert Hidayetoglu, Aurick Qiao, Ye Wang, Juncheng Yang, Jeff Rasley, Yuxiong He et al. (Snowflake AI Research), *Arctic Inference with Shift Parallelism: Fast and Efficient Open Source Inference System for Enterprise AI*, 2025 (`arXiv:2507.11830`, [论文链接](https://arxiv.org/abs/2507.11830))。

### 6.1 企业级非平稳流量的二难困境

在真实企业级生产推理平台（如 Snowflake Cortex AI）中，集群流量在时间轴上呈现出剧烈的峰谷波动与形态切换：

- **低并发交互期**（并发 $b = 1\text{–}8$）：业务要求极低的 TPOT 与端到端响应速度，必须启用高路数 **Tensor Parallelism**（如 TP=8）以聚合全部 GPU 的 HBM 带宽来加速模型权重读取。
- **高并发或长文档 RAG / Agent 批处理高峰期**（总 Token 数 $B_{\text{tok}}$ 极大）：若仍固定使用 TP=8，每层两次 `AllReduce` 会在大激活张量下造成严重 NVLink 带宽拥塞，拉长 TTFT 并拖垮吞吐；反之，若将集群静态部署为纯 DP 或纯 SP 以优化高峰吞吐，在低并发交互期单请求 TPOT 又会劣化数倍。

### 6.2 Shift Parallelism 核心原理：TP 与 Arctic Ulysses SP 零重排切换

**Shift Parallelism** 打破了“静态部署必须在延迟优化与吞吐优化间二选一”的妥协：它让**同一组物理 GPU** 在每个运行时迭代边界，根据当前批次的瞬时并发度与总 Token 数，在 **Tensor Parallelism**（TP）与 **Arctic Ulysses Sequence Parallelism**（SP）之间动态瞬时切换，且**完全无需迁移或重排任何历史 KV Cache**。

#### 1. 精确通信量证明：为何 Arctic Ulysses SP 在长上下文下远胜 TP？

设单步处理的总 Token 数为 $B_{\text{tok}}$，隐藏维度 $d = H_q d_h$，KV 头数 $H_{\text{kv}}$，激活字节宽度 $b_a$，并行设备数 $P \le H_{\text{kv}}$：

- **张量并行（TP = $P$）单层单卡通信量**：每层在注意力输出投影 $W_O$ 后与 FFN 下投影 $W_{\text{down}}$ 后各执行 1 次 Ring AllReduce，单卡单向发送总字节数为：

$$V_{\text{TP}}^{\text{layer}} = 2 \times 2\,\frac{P-1}{P}\,(B_{\text{tok}} \cdot d \cdot b_a) = 4\,\frac{P-1}{P}\,B_{\text{tok}} d b_a$$

- **Arctic Ulysses SP（SP = $P$）单层单卡通信量**：输入序列沿 Token 维度均分至 $P$ 张 GPU（每卡持有 $B_{\text{tok}}/P$ 个 Token）。$QKV$ 投影与整个 FFN 子层全部在本地对本卡分到的 $B_{\text{tok}}/P$ 个 Token 独立算完，**全程零 `AllReduce`**。仅在自注意力前后执行两次 `All-to-All` 完成“Token 维切分 $\leftrightarrow$ 注意力头维切分”转置：
  - **Attention 前**：每卡本地 $Q$ 体积为 $\frac{B_{\text{tok}} d b_a}{P}$，本地 $K$ 与 $V$ 体积各为 $\frac{H_{\text{kv}}}{H_q}\cdot\frac{B_{\text{tok}} d b_a}{P}$。在 `All-to-All` 中每张卡保留本地 $1/P$ 份、向外发送 $\frac{P-1}{P}$ 份，发送量为 $\left(1 + 2\frac{H_{\text{kv}}}{H_q}\right)\frac{P-1}{P}\cdot\frac{B_{\text{tok}} d b_a}{P}$；
  - **Attention 后**：每卡将按头切分的局部注意力输出 $O$（体积 $\frac{B_{\text{tok}} d b_a}{P}$）通过反向 `All-to-All` 转回 Token 维切分，发送量为 $1 \cdot \frac{P-1}{P}\cdot\frac{B_{\text{tok}} d b_a}{P}$。
  - 合计单层单卡通信字节量：

$$V_{\text{Ulysses}}^{\text{layer}} = \left(2 + 2\frac{H_{\text{kv}}}{H_q}\right)\frac{P-1}{P} \cdot \frac{B_{\text{tok}} d b_a}{P}$$

- **两者精确通信量之比**：

$$\frac{V_{\text{Ulysses}}^{\text{layer}}}{V_{\text{TP}}^{\text{layer}}} = \frac{1 + H_{\text{kv}}/H_q}{2 P}$$

代入典型模型架构即可看出惊人的量级差距：
- 标准 **MHA**（$H_{\text{kv}}/H_q = 1$）：比值为 $\frac{1}{P}$，8 卡环境下 Ulysses SP 通信量直接省去 **$8\times$**；
- 现代 **GQA**（以 Llama-3 70B 为例，$H_q = 64, H_{\text{kv}} = 8$，即 $H_{\text{kv}}/H_q = 1/8$）：在 $P = 8$ 时比值低至 $\frac{1 + 0.125}{16} = \frac{9}{128} \approx \mathbf{7.03\%}$，即单卡通信字节量锐减 **$14.22\times$**！例如对单条 $64\text{K}$ Token 的长上下文执行 80 层 Prefill，TP=8 需在每卡 NVLink 上收发高达 **$300.65\text{ GB}$** 激活数据，而 Ulysses SP=8 仅需 **$21.14\text{ GB}$**。

#### 2. 决定性架构洞见：KV Cache 物理布局的 100% 字节级兼容

传统认知认为“序列并行按 Token 切分、张量并行按权重切分，二者之间切换必须跨卡重排海量 KV Cache”。Snowflake 团队利用下面这组严格对齐的数据流不变量，彻底打破了这一思维定式：

```text
================================================================================
模式 A：Megatron-LM Tensor Parallelism (TP = P，设 P <= H_kv)
================================================================================
输入 X [B_tok, d]  (所有 P 张卡完整复制同一份输入激活)
   |
   +---> [Col-Parallel W_QKV] (GPU i 持第 i 组 H_q/P 个 Q 头与 H_kv/P 个 K/V 头权重)
   |        输出局部 Q_i [B_tok, d/P], K_i, V_i [B_tok, d_kv/P]
   |
   +---> [写入本地 KV Cache] ===> GPU i 的 HBM 存储第 i 组 (H_kv/P) 个 KV 头的完整历史
   |
   +---> [Local Self-Attention] (全序列历史在本地，头已切分，零跨卡通信)
   |        输出局部 Attn_i [B_tok, d/P]
   |
   +---> [Row-Parallel W_O] ---> 局部结果 Y_i [B_tok, d]
   |
   +===> [同步点 1] AllReduce(Sum) 跨 P 卡求和  (单卡发送 2*(P-1)/P * B_tok*d)
   |
   +---> [Col-Parallel W_gate/W_up] ---> SwiGLU ---> [Row-Parallel W_down]
   |
   +===> [同步点 2] AllReduce(Sum) 跨 P 卡求和  (单卡发送 2*(P-1)/P * B_tok*d)
   |
输出 X' [B_tok, d]  (恢复为所有卡完整复制)

================================================================================
模式 B：Arctic Ulysses Sequence Parallelism (SP = P，设 P <= H_kv)
================================================================================
输入 X_i [B_tok/P, d]  (沿 Token 维均分，GPU i 仅处理本片 B_tok/P 个 Token)
   |
   +---> [本地完整 W_QKV] (每卡对本地 B_tok/P 个 Token 执行投影)
   |        输出局部 Q_i [B_tok/P, d], K_i, V_i [B_tok/P, d_kv]
   |
   +===> [同步点 1] All-to-All (Token 维切分 ---> Head 维切分)
   |        GPU i 汇集完整 B_tok 序列的第 i 组 (H_q/P 个 Q 头, H_kv/P 个 K/V 头)
   |
   +---> [写入本地 KV Cache] ===> GPU i 的 HBM 存储第 i 组 (H_kv/P) 个 KV 头的完整历史
   |        >>> 关键不变量：与模式 A (TP=P) 的 KV 物理布局 100% 字节级一致 <<<
   |
   +---> [Local Self-Attention] (复用完全相同的 PagedAttention / FlashAttention 内核)
   |        输出局部 O_i [B_tok, d/P] (按头切分)
   |
   +===> [同步点 2] All-to-All (Head 维切分 ---> Token 维切分)
   |        恢复为 O_i [B_tok/P, d]
   |
   +---> [本地完整 W_O] ---> [本地完整 FFN (W_gate/W_up/W_down)]
   |        >>> 全程本地独立完成，ZERO AllReduce <<<
   |
输出 X'_i [B_tok/P, d]  (保持 Token 维切分送入下一层，或一步切回 TP 模式)
```

从数据流图可以严格验证：**在执行自注意力的瞬间，无论是 TP=$P$ 还是 Ulysses SP=$P$，第 $i$ 张 GPU 所计算并持久化写入本地 HBM 的恰好都是完全相同的第 $i$ 组 $\frac{H_{\text{kv}}}{P}$ 个 KV 头**！因此：

- 系统可以在第 $t$ 步使用 **Ulysses SP** 以 $14.2\times$ 更低的通信代价极速完成长文本 Prefill 或大 Batch 迭代；
- 在第 $t+1$ 步进入低并发 Decode 时，原地瞬时切换为 **TP=$P$** 以聚合 $P\times$ HBM 权重带宽压低 TPOT——**零字节 KV Cache 搬运、直接复用同一物理页表与 HBM 地址槽**。

#### 3. 边界条件与工程权衡：$P > H_{\text{kv}}$ 与权重显存约束

Shift Parallelism 落地时需正视两项物理边界：
1. **线性层权重存储**：纯 Ulysses SP 在 $QKV$ 投影与 FFN 阶段访问完整权重矩阵（$P \cdot b_w$），而在 TP 模式下权重按 $1/P$ 切分。在单机大显存节点（如 $8\times\text{H100 80GB}$ / H200 / B200）配合 FP8/INT8 量化服务中等规模模型（如 8B–70B），或通过与 ZeRO 风格权重局部通信协同，可完整支撑双模式共存；当单卡显存极度紧张时，可仅在节点内子组（如 SP=$4$ 配合外部 TP=$2$）启用切换。
2. **$P > H_{\text{kv}}$ 的跨越策略**：当希望扩展至跨节点大集群（如 $P = 16 > H_{\text{kv}} = 8$）时，单纯 Ulysses SP 会迫使 KV 头跨卡复制且遭遇节点间 IB 带宽断崖。标准工程解法是**二维混合序列并行**（节点内 NVLink 域运行 $P_u = H_{\text{kv}}$ 路 Ulysses SP，节点间 IB 域沿序列维叠加 Ring/Context Parallelism 异步流水隐藏通信），或在超长上下文 MoE/稠密 Decode 中采用 [Lecture 12](../lec12-moe-serving/) 的 **Helix Parallelism**。

### 6.3 Arctic Inference 全栈协同与工业级生产收益

作为开源 **vLLM 插件**，Arctic Inference 将 Shift Parallelism 与多项推理加速原语深度整合，全面覆盖 Snowflake Cortex AI 的生产场景：

- **Shift Parallelism**：低负载低并发走 TP 保障极致 TPOT，高并发与长输入自动切向 Ulysses SP 消除 `AllReduce` 瓶颈并压低 TTFT；
- **Speculative Decoding**（投机解码，详见 [Lecture 07](../lec07-speculative-decoding/)）：结合内置草稿模型与并行验证进一步击穿低并发 Decode 带宽墙；
- **SwiftKV**：利用 Transformer 深层表示的语义冗余，经轻量微调实现浅层表征快速推导深层 KV Cache，大幅削减长上下文 Prefill 计算量；
- **极致优化的 Embedding 推理管线**：剥离自回归解码头与调度框架冗余开销，最大化纯编码吞吐。

在 Snowflake Cortex AI 真实生产负载评测中，Arctic Inference 同时击败了“静态延迟优先部署”与“静态吞吐优先部署”两类基线：端到端请求完成速度提升最高达 **$3.4\times$**，Token 生成速度提升 **$1.75\times$**，Embedding 推理吞吐高达 **$1.6\text{M tokens/sec/GPU}$**。

---

## 7. 五篇核心论文横向对比、研讨批判与 `CS349D-MiniEngine` 代码映射

### 7.1 Lecture 02 五篇文献全景对照表

| 论文 | 年份与出处 | 并行抽象与决策机制 | 核心通信原语 | KV Cache 处理方式 | 核心系统贡献与边界 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FlexFlow** | MLSys 2019 (`1807.05358`) | **SOAP 四维空间** + 离散事件 Delta Simulator + MCMC 随机搜索 | 算子边界自动插入几何交集 Resharding | 无（静态训练图） | 统一 DP/MP/流水/属性切分；模拟器提速 $1000\times$，端到端训练提速最高 $3.8\times$ |
| **Scaling Inference**（Pope et al.） | MLSys 2023 (`2211.05102`) | **解析屋顶线模型** + TPU v4 1D/2D/3D 权重–激活切分 + MQA + INT8 | Torus 短子环多轴局部 `AllGather`/`ReduceScatter` 与计算重叠 | MQA 压缩 $48\times$；$T > H_{\text{kv}}$ 时按 Batch 维切分去冗余 | 确立 PaLM 540B 延迟–MFU 帕累托前沿（**29 ms/tok**、**76% MFU**），实现 $32\times$ 上下文扩展 |
| **Alpa** | OSDI 2022 (`2201.12023`) | **两层分级编译**：Intra-op ILP（高速子网格）+ Inter-op DP（跨网格流水线） | 网格内 SPMD 集合通信 + 跨网格阶段间异步 P2P | 无（静态训练图） | 解决扁平搜索维数灾难，匹配/超越手工 Megatron-LM 并泛化至 MoE 等异构模型 |
| **LoongServe** | SOSP 2024 (`3695948`) | **弹性序列并行（ESP）**：按请求长度与阶段在迭代级动态扩缩并行组 | 广播微小 $q_t$ 至 KV 持卡节点 + 局部 LSE 统计量归约 | **原地零迁移**（KV 留驻 Prefill 所在 GPU） | 消除变长混合负载下的长尾 HoL 阻塞、GPU 空转与单机 KV 显存倾斜 |
| **Arctic Inference** | 2025 (`2507.11830`) | **Shift Parallelism**：迭代边界在 TP 与 Ulysses SP 间动态切换 | TP 双 `AllReduce` $\leftrightarrow$ Ulysses SP 双 `All-to-All`（GQA 省 **$14.22\times$**） | **100% 统一 KV 头物理布局**，切换零拷贝 | 同池兼得低并发 TPOT 与高并发/长输入 TTFT，生产完成加速 **$3.4\times$**、生成 **$1.75\times$** |

### 7.2 研讨课批判性思考要点

1. **静态模拟器在现代 GPU 微架构下的误差边界**：FlexFlow 与 Alpa 的代价模型均依赖算子级离线 Profile 与解析带宽–延迟加法模型。在 Hopper/Blackwell 架构普遍采用异步 TMA 搬运、Warp Specialization 与持久内核融合（计算、访存与 NVSHMEM 通信深度交织并争抢 L2 Cache）的背景下，离线可加性假设何时失效？
2. **分母崩塌与 $T > H_{\text{kv}}$ 的终极解法**：Pope et al. 的临界批公式证明了当 $S \cdot c_{\text{kv}} \ge \frac{2 P B_{\text{HBM}}}{F_{\text{chip}}}$ 时，单靠扩大 Batch 永远无法脱离内存带宽墙；同时现代 GQA 模型往往只有 $H_{\text{kv}} = 8$ 个 KV 头，当多机集群规模扩展到 $16\text{–}64$ 卡服务百万 Token 上下文时，如何同时避免 KV 头复制并保持 FFN/MoE 的高算力利用？这直接导向 [Lecture 11](../lec11-hybrid-llms/) 的 MLA/稀疏注意力与 [Lecture 12](../lec12-moe-serving/) 的 Helix Parallelism。
3. **同池动态切换（LoongServe / Arctic）vs. 物理异构池分离（DistServe / Dynamo）**：在流量的 Prefill/Decode 比例剧烈波动时，同池弹性切换（无需预留固定 P:D 节点配比、无跨池 KV 搬运）与物理 PD 分离（彻底消除 P/D 显存与算力干扰、允许 P 池与 D 池配置异构硬件与独立并行拓扑）各自的帕累托占优区间由哪些工作负载参数决定？

### 7.3 与课程实战项目 `CS349D-MiniEngine` 的代码与架构映射

在 CS349D 课程大纲演进中，课程首页（`course_index.html`）最初将 tentative Milestone 1 规划为“数据并行与张量并行”，而在正式发布的 `CS349D-miniengine` 实战代码库中，核心里程碑聚焦于单卡内核与调度演进（见 [Milestone 1：基础引擎源码与连续批处理](../milestone1-batching/)、[Milestone 2：Paged KV 与编译加速](../milestone2-paged-kv/) 与 [Milestone 3：Chunked Prefill 与 Radix Cache](../milestone3-chunked-radix/)），多卡分布式并行则作为面向生产扩展与 [Milestone 4](../milestone4-advanced/) 开放赛道（Track 3）的核心架构方向。

以 `CS349D-miniengine` 参考模型 **Qwen3-4B**（定义于 `miniengine/model.py` 的 `ModelConfig`：`num_hidden_layers=36`、`hidden_size=2560`、`intermediate_size=9728`、`num_attention_heads=32`、`num_key_value_heads=8`、`head_dim=128`、`vocab_size=151936`、`tie_word_embeddings=True`）为例，Lecture 02 的分布式切分原则可直接逐行映射到其核心 PyTorch 模块：

```python
# miniengine/model.py 核心层结构（单卡基准）与 TP=T (T <= 8) / Ulysses SP 切分映射
# ModelConfig (Qwen3-4B):
#   hidden_size = 2560, intermediate_size = 9728, num_hidden_layers = 36
#   num_attention_heads = 32, num_key_value_heads = 8, head_dim = 128

class Attention(nn.Module):
    # TP=T (T in {2, 4, 8}, 严格满足 T <= num_key_value_heads=8):
    #   q_proj: ColumnParallel  (2560 -> (32/T) * 128)   [无通信]
    #   k_proj: ColumnParallel  (2560 -> (8/T)  * 128)   [无通信]
    #   v_proj: ColumnParallel  (2560 -> (8/T)  * 128)   [无通信]
    #   q_norm / k_norm: 每头独立作用于 head_dim=128 的 RMSNorm，按头切分后 100% 本地等价，无需跨卡同步！
    #   KV Pool: 每卡仅分配 num_kv_heads // T 个 KV 头，FlashInferContext 页表结构完全不变
    #   o_proj: RowParallel     ((32/T) * 128 -> 2560) + dist.all_reduce(out)  [同步点 1]
    pass

class MLP(nn.Module):
    # SwiGLU: down_proj(F.silu(gate_proj(x)) * up_proj(x))
    # TP=T (9728 可被 2, 4, 8 整除: 9728 / 8 = 1216):
    #   gate_proj: ColumnParallel (2560 -> 9728/T)       [无通信]
    #   up_proj:   ColumnParallel (2560 -> 9728/T)       [无通信]
    #   down_proj: RowParallel    (9728/T -> 2560) + dist.all_reduce(out)      [同步点 2]
    pass
```

该映射精确揭示了在 `CS349D-MiniEngine` 上扩展分布式并行时的四项工程不变量：

1. **GQA 头数上限约束**：Qwen3-4B 的 `num_key_value_heads = 8`、`num_attention_heads = 32` 与 `intermediate_size = 9728` 均被 $T \in \{2, 4, 8\}$ 整除；一旦超过 $T = 8$，将立刻触发前文推导的 KV 头复制退化。
2. **QK-Norm 的零通信本地性**：Qwen3 在 `Attention.forward` 中对投影后的 $Q, K$ 施加了 per-head `RMSNorm(self.head_dim)`（`q_norm` 与 `k_norm`）。由于归一化仅在单个注意力头的 `head_dim=128` 内部归约，按头切分到多卡后完全保持本地数学等价，无需插入额外跨卡同步。
3. **与 Paged KV 池（`FlashInferContext`）及 CUDA Graph 的兼容**：在 TP=$T$ 下，每张卡的 KV 池张量形状只需沿 `num_kv_heads` 缩减为 $8/T$，所有请求共享同一份逻辑页表元数据（`kv_indptr`、`kv_indices`、`kv_last_page_len`）；若进一步实现 **Shift Parallelism**，只需在长 Prefill 批次中改为按 Token 维切分输入并在 `Attention` 前后插入 `dist.all_to_all_single` 转置，即可无缝写入并复用完全相同的本地 $(8/T)$ 头 KV 池。
4. **词表与共享权重切分（`tie_word_embeddings=True`）**：Qwen3-4B 的输入 `embed_tokens` 与输出 `lm_head` 共享 $(151936 \times 2560)$ 权重矩阵；实现多卡 TP 时可采用 `VocabParallelEmbedding`（沿词表维切分 + `AllReduce`）或在 `lm_head` 端保留按词表切分的 logits 并执行分布式采样，确保单卡显存随 $T$ 严格线性下降。

### 7.4 课程脉络衔接

Lecture 02 建立了“**跨多张加速器切分模型计算、聚合 HBM 带宽与控制互联通信**”的系统底座。下一讲 [Lecture 03：现代推理引擎——vLLM (PagedAttention) 与 SGLang](../lec03-serving-engines/) 将视角收拢至单个推理引擎（或单个 TP 组）内部，剖析如何借助操作系统虚拟分页将 KV Cache 碎片率从 $60\%\text{–}80\%$ 压降至 $4\%$ 以下，以及如何通过前端语言与 RadixAttention 前缀树彻底消除重复计算；随后，[Lecture 05：批处理演进](../lec05-batching/) 与 [Lecture 06：Prefill–Decode 分离](../lec06-disaggregation/) 将把本讲揭示的“Prefill 与 Decode 最优并行度存在根本物理冲突”推向彻底的集群级架构解耦。
