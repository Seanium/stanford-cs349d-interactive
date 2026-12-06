在现代 AI 推理基础设施中，单卡算力与高带宽显存（HBM）的硬件成本持续攀升，而单位 Token 的市场定价却不断下探。面对生产环境中同时托管数十至数百个异构大语言模型（LLM）以及微调定制模型的刚性需求，独占式 GPU 分配已无法满足经济性要求。Lecture 18 围绕**GPU 多租户与资源隔离（Multi-tenancy）**展开，系统剖析三篇前沿系统论文：两篇必读论文 **LithOS**（SOSP 2025，`arXiv:2504.15465`，算力与功耗维度的微架构级 GPU 操作系统）与 **Prism / `kvcached`**（`arXiv:2505.04021`，基于 CUDA 虚拟内存管理的 GPU 显存气球框架），以及选读论文 **Fork in the Road**（OSDI 2025，蚂蚁集团 AFaaS 生产级 Serverless 冷启动深度解剖及其对 Serverless GPU 状态快照/写时复制分叉的启示），最后打通至课程实战引擎 **`CS349D-MiniEngine`** 的多租户改造接口。

---

## 1. 多租户 GPU 服务的系统困境与统计复用动机

大规模推理集群的追踪数据分析揭示了一个普遍矛盾：大量低频但必须在线的长尾模型，其平均 GPU 占空比（duty cycle）长期低于 $30\%$；然而一旦突发流量到达，服务等级目标（SLO）仍要求亚秒级首字延迟（TTFT）与几十毫秒级的单步生成延迟（TPOT）。若为每个模型静态独占 GPU，集群将承受极高的闲置浪费；但若尝试将多个模型或异构任务（如在线低延迟 Decode 与高吞吐 Prefill/后台训练）混部在同一张物理 GPU 上，现有软硬件栈会立刻暴露出结构性断层。

### 1.1 为什么 CPU 操作系统的虚拟化原语不能直接照搬到 GPU？

经过数十年演进，CPU 操作系统依赖两大成熟原语实现多租户复用：**微秒级时间片抢占**（基于时钟中断与轻量级寄存器上下文保存）与**按需分页虚拟内存**（基于 4 KB 硬件页表与缺页异常）。然而，GPU 的微架构设计以吞吐优先为核心，与 CPU 存在根本差异：

1. **计算平面的非抢占性与巨型上下文**：现代 NVIDIA GPU 的单个流式多处理器（SM）配备高达 $256\text{ KB}$ 的超大寄存器文件与共享内存（SRAM）。在硬件层保存和恢复全部活跃线程块（Thread Block / CTA）的上下文代价极其高昂。因此，GPU 默认采用**协作式非抢占（run-to-completion）**调度模型——一旦 GigaThread Engine 将大规模内核发射至硬件队列，上层驱动无法在运行中途精细抢占或动态回收部分计算单元。
2. **显存平面的静态锁死与高昂缺页代价**：尽管 Pascal 及后续架构支持 Unified Memory（`cudaMallocManaged`）的硬件缺页机制，但 GPU 缺页中断触发的跨 PCIe 页迁移延迟高达数十微秒至毫秒级，会直接击穿内存带宽受限型（Memory-Bound）解码阶段的 TPOT SLO。因此，vLLM、SGLang 等现代推理引擎普遍在启动时通过 `cudaMalloc` 一次性静态预留 $85\%\text{–}90\%$ 的物理 HBM，导致操作系统或容器编排层完全丧失跨进程动态回收显存的能力。

下表对比了现有工业级 GPU 多租户方案在算力与显存维度上的核心局限：

| 机制 / 系统层级 | 资源切分维度 | 隔离粒度与实现机制 | 面向多租户 ML / LLM 的核心局限 |
| :--- | :--- | :--- | :--- |
| **CUDA 默认时间片** | 时间复用 | 上下文切换（毫秒级中断 / 非抢占内核） | 长内核阻塞短内核，造成严重的队头阻塞（HoL Blocking），尾延迟不可控 |
| **NVIDIA MPS** | 空间 + 时间共享 | 共享同一 CUDA 上下文与硬件队列；仅支持粗粒度 Active Thread Percentage 静态上限 | 缺乏细粒度 SM/TPC 隔离与执行中段抢占；吞吐型大内核（长 Prefill 或训练 GEMM）迅速占满队列与带宽，导致推理 P99 飙升数倍至十余倍 |
| **NVIDIA MIG** | 硬件静态空间切分 | 硬件级切分为固定拓扑切片（如 A100/H100 的 1g/2g/3g/4g/7g） | 分区必须在无负载时静态重配（秒级开销且需清空在飞任务），无法将空闲切片的 SM 或 HBM 动态借给突发租户 |
| **应用层模型换入换出** | 显存时间复用 | 闲置时将模型权重卸载至 Host DRAM/SSD，请求到达时重新 H2D 加载 | 7B–70B 模型跨 PCIe Gen5（实测约 $50\text{–}64\text{ GB/s}$）重载耗时数百毫秒至数秒，并销毁全部前缀 KV Cache，直接击穿 TTFT SLO |

### 1.2 统计复用的数学本质与 Bursty-Group 相关性

设单台（或一组）共享 GPU 托管 $K$ 个模型/租户，每个模型 $i \in \{1, \dots, K\}$ 在观测窗口内的瞬时显存（或算力）需求为随机变量 $V_i$，均值 $\mathbb{E}[V_i] = \mu$，标准差 $\sigma$（变异系数 $\text{CV} = \sigma / \mu$），满足 $1-\alpha$ SLO 不溢出的单模型峰值需求可近似记为 $\max V_i \approx \mu + z_\alpha \sigma$（如 $99\%$ SLO 对应 $z_\alpha \approx 2.33$）。

- **静态独立切分（Static Partitioning）**必须按各模型峰值之和配置容量：

$$C_{\text{static}} = \sum_{i=1}^{K} \max V_i = K(\mu + z_\alpha \sigma)$$

- **弹性共享池（Elastic Shared Pool）**只需按聚合需求 $\sum_{i=1}^{K} V_i$ 的分位数配置容量。由期望线性性，聚合均值严格等于各模型均值之和 $\mathbb{E}\left[\sum_{i=1}^K V_i\right] = K\mu \ll \sum_{i=1}^K \max V_i$。当任意两模型需求的相关系数为 $\rho \in [0, 1]$ 时，聚合方差为 $\mathrm{Var}\left(\sum V_i\right) = K\sigma^2 + K(K-1)\rho\sigma^2$，共享池所需总容量为：

$$C_{\text{shared}}(\rho) = K\mu + z_\alpha \sigma \sqrt{K + K(K-1)\rho}$$

由此可见：当模型突发相互独立（$\rho = 0$）时，峰值缓冲开销从静态切分的 $O(K)$ 压缩至 $O(\sqrt{K})$；但当存在集群中常见的关联突发（**Bursty-Group**，$\rho > 0$）时，缓冲项下界收敛至 $\sqrt{\rho} K$。这要求基础设施既要具备**底层弹性虚拟化机制**（算力细粒度共享与显存弹性池化），又要在**集群调度层实施反相关性放置（anti-correlated placement）**。

---

## 2. 必读论文一：LithOS（SOSP 2025, `arXiv:2504.15465`）——面向机器学习的细粒度 GPU 操作系统

**论文信息**：*LithOS: An Operating System for Efficient Machine Learning on GPUs*（Patrick H. Coppock, Brian Zhang, Eliot H. Solomon, Vasilis Kypriotis, Leon Yang 等，Carnegie Mellon University & Meta，SOSP 2025，`arXiv:2504.15465`）。

### 2.1 研究动机：为何 MPS 与 MIG 无法胜任混合多租户负载

随着数据中心 ML 集群同时承载低延迟在线推理（Latency-Critical Inference）与高吞吐批处理/模型训练（Throughput-Oriented Training / Prefill），工业界现有两大硬件/驱动方案暴露出不可调和的矛盾：

1. **MIG 的刚性与碎片化**：NVIDIA Multi-Instance GPU (MIG) 通过硬件级切分提供强隔离，但其拓扑（如 1g.10gb、2g.20gb 等）固定且粗粒度，无法在微秒或毫秒尺度动态扩缩容。一旦某个 MIG 实例暂时空闲，其锁死的 TPC 与显存带宽无法借给相邻的突发租户。
2. **MPS 的无序争抢与队头阻塞（HoL Blocking）**：NVIDIA Multi-Process Service (MPS) 允许多个进程共享同一硬件上下文与计算资源，并提供了粗粒度的 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 上限控制。然而，MPS 缺乏微架构级的空间划分与内核级抢占能力：
   - 吞吐型任务（如长上下文 Prefill 或反向传播 GEMM）往往发射包含数千个 Thread Blocks 的巨型内核，在硬件队列中执行数毫秒至数十毫秒，直接阻塞后到的轻量级 Decode 内核；
   - 即使同时运行，缺乏精准 TPC 限制的粗放调度会导致大内核抢占全部计算单元与片外 HBM 带宽，使延迟敏感型推理的 P99 尾延迟暴涨一个数量级以上。
3. **算力过配与静态功耗浪费**：不同 ML 算子对流式多处理器集群的扩展性（scaling curve）差异巨大。小 Batch 自回归 Decode 内核通常在少量计算单元上即触及 HBM 带宽墙，继续分配更多计算单元既无加速收益，又平白挤占共置租户资源并维持无效的动态功耗。

### 2.2 系统定位与透明拦截架构

LithOS 是迈向真正 GPU 操作系统（GPU OS）的第一步。与需要修改 PyTorch 源码、重编译 CUDA 内核或改写 PTX 字节码的传统研究不同，LithOS 完全采用 **Rust** 实现，作为一个**对上层 ML 框架与底层硬件完全透明的 OS 抽象层**运行在用户态/驱动边界。

LithOS 拦截所有进出闭源 NVIDIA CUDA 驱动的异步计算发射 API（核心为 `cuLaunchKernel` 及相关流管理与同步原语），在不改动 PyTorch、TensorRT、vLLM 等任何框架代码或已编译二进制的前提下，接管所有 GPU 计算任务的排队、切分、硬件单元绑定与频率调控。其核心架构由四大协同机制构成：

1. **TPC 调度器与动态 TPC 窃取（TPC Scheduler & TPC Stealing）**
2. **硬件对齐透明内核原子化（Transparent Kernel Atomizer）**
3. **轻量级硬件右尺寸化（Hardware Right-Sizing）**
4. **透明功耗管理（Transparent Power Management）**

### 2.3 核心机制一：TPC 调度器与动态 TPC 窃取（TPC Stealing）

在 NVIDIA GPU 微架构中，**TPC（Texture Processing Cluster，纹理处理集群）**是比单个 SM 更基础的硬件空间调度与屏蔽单元（现代架构中通常每个 TPC 包含 2 个 SM，共享部分调度与指令/纹理缓存基础设施）。

- **个体 TPC 级空间调度**：不同于 MPS 的“百分比模糊上限”或 MIG 的“粗粒度实例绑定”，LithOS 的 TPC Scheduler 直接以**单个 TPC** 为最小分配粒度。它利用硬件级 TPC 掩码控制原语（与 `libsmctrl` 等底层硬件掩码机制同源），为每次硬件提交精确指定允许该内核运行的物理 TPC 位图（TPC Mask）。
- **工作守恒与 TPC Stealing**：每个租户在调度器中拥有保障性的逻辑 TPC 配额（guaranteed share）。当某个高优先级推理租户处于请求间隙、CPU 预处理或等待网络返回时，其名下空闲的 TPC 不会静置浪费；TPC Scheduler 会触发 **TPC Stealing（TPC 窃取）**，将这些空闲物理 TPC 瞬时动态重分配给共置的批处理推理或后台训练任务。一旦原租户的新推理请求到达，调度器借助下述 Atomizer 机制迅速收回被借出的 TPC，实现“有独占式的隔离确定性，无独占式的闲置浪费”。

### 2.4 核心机制二：硬件对齐透明内核原子化（Transparent Kernel Atomizer）

仅有 TPC 掩码仍不足以解决尾延迟问题——如果一个训练任务在空闲期通过 TPC Stealing 借用了整张卡的 TPC 并发射了一个耗时 $15\text{ ms}$ 的巨型 GEMM 内核，即便下一微秒高优先级 Decode 请求到达，硬件驱动也无法将正在运行的巨型内核从借出的 TPC 上“踢下来”。

为了在**缺乏细粒度硬件抢占**的现役 GPU 上实现执行中段抢占（mid-execution preemption & reallocation），LithOS 引入了 **Transparent Kernel Atomizer**：

1. **透明网格切片（Grid Slicing without Recompilation）**：当应用调用 `cuLaunchKernel(func, gridDim, blockDim, sharedMem, stream, params, ...)` 发射一个包含 $G$ 个 Thread Blocks 的巨型内核时，LithOS 拦截该调用，利用 CUDA 计算模型中“不同 Thread Block 原则上独立可执行”的语义，在不修改二进制或 PTX 的情况下，将原始 $G$ 维网格拆分为多个仅包含 $b \ll G$ 个 Thread Blocks 的微型子内核调用，称为 **原子（Atoms）**（通过向内核或启动封装传递区块偏移与裁剪后的 `gridDim` 完成）。
2. **执行中段动态抢占边界**：每个 Atom 的物理执行时长被严格限制在几十至百余微秒量级。LithOS 不再将全部 $G$ 个块一次性推入硬件队列，而是仅在队列浅层保持少量在飞 Atoms。每当一个 Atom 完成，调度决策点即被激活：若高优先级任务到达，LithOS 只需等待当前正在占用目标 TPC 的**单个在飞 Atom** 执行完毕，即可立刻修改后续任务的 TPC 掩码，将物理 TPC 收回并交付给高优先级任务，实现微秒级的动态资源重分配。
3. **硬件对齐（Hardware-Aligned Atomization）消除波尾量化**：如果随意切分原子大小 $b$，会导致每个 Atom 尾部无法填满分配给它的 $M$ 个 TPC 的并发槽位（即**波尾量化浪费，Wave Quantization Tail**）。设每个 TPC 可并发驻留 $w$ 个 Thread Blocks（取决于寄存器与共享内存占用决定的 occupancy），单波（wave）满载可执行 $M \cdot w$ 个 Thread Blocks，耗时为 $t_w$。

- **无原子化最坏阻塞时间**：

$$T_{\text{kernel}}(M) = \left\lceil \frac{G}{M \cdot w} \right\rceil t_w$$

- **LithOS 原子化抢占尾延迟上界**：设单次 Atom 软件发射开销为 $c_{\text{launch}}$，调度器响应开销为 $T_{\text{sched}}$，则高优先级任务的抢占等待延迟严格受限于单个 Atom 的执行时长：

$$T_{\text{preempt}}(b, M) \le \left\lceil \frac{b}{M \cdot w} \right\rceil t_w + T_{\text{sched}}$$

- **硬件对齐最优粒度**：令 $b = k \cdot (M \cdot w)$（$k \in \mathbb{Z}^+$），使每个 Atom 恰好覆盖整数 $k$ 个满波，彻底消除波尾浪费，此时由切分引入的相对吞吐损耗为：

$$\epsilon(k) = \frac{T_{\text{total}} - T_{\text{kernel}}}{T_{\text{kernel}}} \approx \frac{c_{\text{launch}}}{k \cdot t_w}$$

通过选择满足 $c_{\text{launch}} / (\epsilon_{\max} t_w) \le k \le (\Delta_{\text{SLO}} - T_{\text{sched}}) / t_w$ 的整数波数 $k$，LithOS 能在将吞吐损耗控制在 $1\%\text{–}3\%$ 以内的同时，将数毫秒至数十毫秒的 HoL 阻塞压低一到两个数量级。

### 2.5 核心机制三：轻量级硬件右尺寸化（Hardware Right-Sizing）

即使多个任务被分配到了各自隔离的 TPC 子集，仍存在严重的“隐性浪费”：对于受限于 HBM 带宽或 L2 缓存容量的算子（例如小 Batch 的 LLM Decode 阶段算子），为其分配 $100\%$ 的 TPC 与仅分配 $30\%$ 的 TPC，执行延迟几乎完全相同；过多的并发 TPC 反而会加剧片外显存控制器争抢与无效功耗。

LithOS 在 Atom 粒度上引入了**轻量级硬件右尺寸化（Hardware Right-Sizing）**机制：
- 利用 ML 负载（如 Transformer 层循环）具有高度重复性的特点，在线采集同一内核/Atom 在全量 TPC 与受限 TPC 配额下的实际执行延迟；
- 构建轻量级性能缩放模型，自动识别算子吞吐收益进入平缓区（收益递减拐点）的临界点，将每个 Atom 动态收缩至**满足性能目标所需的最小 TPC 集合**；
- 多余出来的物理 TPC 被立即释放回全局池，供共置租户并行执行。在 SOSP 2025 的评测中，Right-Sizing 仅以**不足 $4\%$ 的轻微单任务性能代价**，平均节省了 **$25\%$（四分之一）的 GPU 算力容量**。

### 2.6 核心机制四：透明功耗管理（Transparent Power Management）

在算力未被完全吃满或工作负载处于显存带宽受限（Memory-Bound）阶段时，令 GPU 核心以最高时钟频率（最高电压）空转会导致巨大的动态功耗浪费（$P_{\text{dyn}} \propto C V^2 f$）。传统 GPU 驱动的 DVFS 策略仅观测粗粒度的全局 SM 活跃度，在多租户交错场景下往往频繁误判。

LithOS 利用其对所有**在飞（in-flight）Atoms** 的精确全局视野，构建了透明的功耗管理模块：
- 根据当前活跃 Atoms 的工作负载特征（计算密集型 vs 访存密集型）与延迟敏感度，动态调节 GPU 的运行频率与功率上限；
- 在非计算瓶颈窗口主动降频降压，在几乎不拖累核心算子关键路径的前提下最大化能效比。评测表明，LithOS 的透明功耗管理仅以约 **$7\%$ 的性能代价**，平均节省了 **$25\%$（四分之一）的 GPU 能耗**。

### 2.7 LithOS 实验结果汇总与系统边界

在广泛的 ML 多租户工作负载评测中，LithOS 取得了显著超越 NVIDIA 原生方案与此前学术界最优（SotA）方案的成果：

| 评测场景 | 对比基线 | 尾延迟（Tail Latency）改善 | 聚合吞吐（Aggregate Throughput）提升 |
| :--- | :--- | :--- | :--- |
| **多模型推理共置（Inference Stacking）** | vs. NVIDIA MPS | **降低 $13\times$** | 显著提升 |
| **多模型推理共置（Inference Stacking）** | vs. Best SotA | **降低 $3\times$** | **提升 $1.6\times$** |
| **推理-训练混合共置（Hybrid Inference-Training）** | vs. NVIDIA MPS | **降低 $4.7\times$** | 显著提升 |
| **推理-训练混合共置（Hybrid Inference-Training）** | vs. Best SotA | **降低 $1.18\times$** | **提升 $1.35\times$** |

**系统边界与局限性**：
1. **跨 Thread Block 同步约束**：Kernel Atomizer 的透明切分依赖各 CTA 可独立调度完成的前提。对于使用 `Cooperative Groups` 网格级栅栏（grid-level synchronization）、跨 CTA 全局原子锁或持久化巨型内核（Persistent Megakernel，如部分极致融合的 MoE 算子）的特殊内核，强制切分会导致死锁或语义错误，必须回退至非原子化调度。
2. **CUDA Graph 静态捕获张力**：低延迟推理引擎广泛使用 CUDA Graph 将数十个算子打包为单次驱动提交以消除 CPU 发射延迟，这与驱动层按单次 `cuLaunchKernel` 动态拦截重排之间存在架构张力，需要图级别拆解或子图协调。
3. **显存隔离缺位**：LithOS 专注解决计算资源（TPC）、延迟隔离（Atomizer）与能效（Right-Sizing / Power），但它并未触及多 LLM 共置中最棘手的 **HBM 显存容量静态锁死与跨进程 KV Cache 弹性共享** 问题——这正是同讲第二篇必读论文 **Prism** 的主战场。

---

## 3. 必读论文二：Prism 与 `kvcached`（`arXiv:2505.04021`）——基于 GPU 显存气球的多模型弹性服务

**论文信息**：*Prism: Cost-Efficient Multi-LLM Serving via GPU Memory Ballooning*（Shan Yu, Yifan Qiao, Mingyuan Ma, Yangmin Li, Shuo Yang 等，UC Berkeley Sky Computing Lab 等，`arXiv:2505.04021`；开源 GPU 显存气球驱动 **`kvcached`** 发布于 `github.com/ovg-project/kvcached`，已在超过 **10,000+ GPUs** 的生产环境中稳定部署）。

### 3.1 生产集群洞察：Bursty-Group 流量模式与显存“静态死锁”

Prism 作者对大规模生产 LLM 推理集群的长期追踪揭示了一个关键负载规律——**突发群体模式（Bursty-Group Pattern）**：
- 大量低流量但必须保持在线可用的模型，其平均资源利用率很低；
- 请求突发并非单一模型孤立发生，而是**成组模型（a group of models）在同一时间窗口内同步进入活跃期，并随时间在集群内动态迁移**（例如同一 Agent 工作流或特定业务时段联动触发多个模型）。

面对这种高度动态的负载，传统多模型共享策略在**空间共享（Space Sharing）**与**时间共享（Time Sharing）**之间陷入两难：
- **空间共享的静态预分配僵化**：vLLM 与 SGLang 等现代引擎为了绕过运行期 `cudaMalloc` 的全局同步阻塞与碎片问题，在启动时便一次性静态锁定绝大部分空闲显存（如 `gpu_memory_utilization = 0.9`）构建私有 KV Cache 池。如果在单张 80 GB H100 上同时部署两个 16 GB 权重的模型 A 与 B，系统管理员被迫将剩余 48 GB 硬性划为 24 GB + 24 GB。当模型 A 突发需要 36 GB KV Cache 时，即便模型 B 仅使用了 8 GB（仍有 16 GB 闲置），模型 A 仍会立刻遭遇请求排队甚至 OOM！
- **时间共享的换入/换出高延迟**：若将闲置模型的权重整体卸载（offload）到 Host DRAM 或 SSD 并在请求到达时重新拉起，仅权重跨 PCIe 搬运就耗时数百毫秒至数秒，且彻底清空了原模型宝贵的 Prefix KV Cache，无法满足交互式 SLO。

### 3.2 核心设计：GPU 显存气球与统一空间/时间复用

Prism 提出了一个深刻的统一视角：**弹性显存分配（Elastic Memory Allocation）可以将 GPU 的空间共享与时间共享统一在同一个底层机制之下**。

借鉴传统虚拟化监控器（Hypervisor，如 KVM / VMware ESXi）中的**内存气球（Memory Ballooning）**机制，Prism 构建了核心开源组件 **`kvcached`**——一个面向 GPU LLM 推理引擎的跨进程显存气球驱动，使共置在同一物理 GPU 上的多个独立推理引擎（例如 **vLLM 进程与 SGLang 进程同时共置在同一张 H100 上**）能够以**零物理数据拷贝、无需重启引擎、无需修改核心注意力算子**的方式，按需动态扩张与回收物理 HBM。

### 3.3 CUDA VMM 机制与两级零拷贝虚拟地址映射（Two-Level Virtual Address Mapping）

传统 CUDA 分配器（`cudaMalloc`）将**虚拟地址分配**与**物理显存绑定**耦合在同一个不可分割的调用中。`kvcached` 彻底打破了这一耦合，完全基于底层 **NVIDIA CUDA 虚拟内存管理 API（CUDA Virtual Memory Management, VMM）** 重构了显存生命周期：

1. **虚拟地址静态保留（Coarse-Grained Contiguous VA Reservation）**：
   每个共置的推理引擎在初始化时，通过 `kvcached` 调用 `cuMemAddressReserve` 向驱动申请一段足够覆盖最大潜在容量的**连续虚拟地址空间（Virtual Address Space, VA）**——例如为两个模型各自保留高达 48 GB 的虚拟地址区间。关键在于：**保留虚拟地址不消耗任何 1 字节的物理 HBM**！
2. **2 MB 物理显存页池与跨进程共享（Fine-Grained 2 MB Physical Slabs）**：
   CUDA VMM 要求物理分配句柄对齐至硬件最小粒度（在当前 NVIDIA 数据中心 GPU 上为 **2 MB**）。`kvcached` 守护进程或共享池以 **2 MB 物理显存页**（`CUmemGenericAllocationHandle`）为基本单位，通过 `cuMemCreate` 创建物理页，并借助跨进程句柄传递（`cuMemExportToShareableHandle` / `cuMemImportFromShareableHandle`）在共置的 vLLM 与 SGLang 等独立进程间流转物理 HBM 归属权。
3. **两级虚拟地址映射（Two-Level Virtual Address Mapping）与弹性张量 `eTensor`**：
   为了实现既对上层框架“完全透明”，又能在底层毫秒级伸缩物理显存，`kvcached` 采用了**两级虚拟地址映射与抽象架构**：
   - **上层逻辑视图（Engine-Facing Contiguous VA & `eTensor`）**：`kvcached` 将连续预留的虚拟地址段封装为 PyTorch 兼容的**弹性张量（Elastic Tensor, `eTensor`）**，暴露给 vLLM 的 PagedAttention 池或 SGLang 的 RadixAttention 内存池。对于上层引擎而言，张量的基址指针、Shape 与步长在全生命周期内**绝对静止不变**——这意味着 FlashAttention / FlashInfer 内核索引、Block Table 逻辑以及最脆弱的 **CUDA Graph 静态捕获地址全部保持 $100\%$ 兼容**，无需撕毁或重录计算图！
   - **底层物理映射视图（VMM 2 MB Page Mapping）**：当引擎逻辑分配 KV 块并触及尚未映射物理页的虚拟地址区域时，`kvcached` 拦截页请求（由用户态 KV 分配器协同触发，而非高延迟的硬件缺页中断），在微秒级时间内从全局池获取 2 MB 物理句柄并调用 **`cuMemMap`** 与 **`cuMemSetAccess`** 将其映射至目标虚拟地址槽位（气球放气 / 引擎扩容）。反之，当另一引擎显存空闲或面临全局高压时，气球驱动触发引擎驱逐低价值空闲块，随后调用 **`cuMemUnmap`** 与 **`cuMemRelease`** 解除虚拟地址与 2 MB 物理页的绑定，并将该物理页瞬间重映射给需要扩容的兄弟引擎（气球充气 / 内存回收）。整个过程**零物理显存拷贝（Zero-Copy）**。

不仅如此，由于 CUDA VMM 映射对上层张量语义无感知，当突发压力超越所有热模型 KV Cache 的可让渡空间时，Prism 还能将长期休眠模型的**静态权重页**也纳入同一个 `cuMemUnmap` / `cuMemMap` 气球回收体系（或卸载至 Host 内存），从而在单一架构下无缝统一“空间共置”与“时间复用”。

### 3.4 定量性能与碎片约束：VMM 映射开销与 2 MB 页钉扎问题

1. **VMM 系统调用的均摊开销**：
   设单次 2 MB 物理页映射（`cuMemCreate` / 导入 + `cuMemMap` + `cuMemSetAccess`）耗时 $t_{\text{map}} \approx 80\;\mu\text{s}$。以 Llama-3-8B（$L=32$ 层，GQA $H_{\text{kv}}=8$，$d_h=128$，BF16）为例，单 Token 全层 KV 占用为：

$$s_{\text{tok}} = 2 \times 32 \times 8 \times 128 \times 2\text{ B} = 128\text{ KB/token}$$

   每个 $2\text{ MB}$ 物理页在全层池视图下可容纳 $2048\text{ KB} / 128\text{ KB} = 16$ 个 Token（若按单层独立池视图，每层 $4\text{ KB/token}$，单页可容纳 $512$ 个 Token）。均摊至每个 Token 的同步映射耗时仅为 $80\;\mu\text{s} / 16 = 5\;\mu\text{s/token}$，相较于 $15\text{–}40\text{ ms}$ 的 TPOT 占比不足 $0.03\%$。加之 `kvcached` 采用**后台异步预映射水位线（pre-mapping watermarks）**，几乎能将该开销完全隐藏在关键推理路径之外。
2. **零拷贝页重映射 vs 权重换入**：
   在 PCIe Gen5（约 $50\text{ GB/s}$ 有效带宽）上重载一个 8B（$16\text{ GB}$）模型权重至少耗时 $320\text{ ms}$（70B 模型则超过 $2.8\text{ s}$），而 `kvcached` 仅操作 GPU 页表，首包扩展延迟保持在亚毫秒级，带来 $2\text{–}3$ 个数量级的响应速度优势。
3. **2 MB 物理页钉扎碎片（Page Pinning）与紧凑分配策略**：
   这是 `kvcached` 工程实现中最关键的细节之一：引擎内部的 PagedAttention 逻辑页（如 `page_size=16`，单层仅 $32\text{–}64\text{ KB}$）远小于 CUDA VMM 的 $2\text{ MB}$ 物理页粒度。设每个 2 MB 物理页内可切分出 $M_{\text{blk}}$ 个逻辑 KV 页。只要这 $M_{\text{blk}}$ 个槽位中**仍有哪怕 1 个逻辑页被活跃长对话占用**，底层的 2 MB 物理页就会被“钉扎（pinned）”，无法被 `cuMemUnmap` 回收。
   若采用均匀随机分配，当模型真实 KV 占用率为 $u$ 时，一个 2 MB 物理页完全空闲（可回收）的概率仅为：

$$P_{\text{reclaimable}} = (1 - u)^{M_{\text{blk}}}$$

   当 $M_{\text{blk}} = 64$ 且 $u = 15\%$ 时，$P_{\text{reclaimable}} = (0.85)^{64} \approx 0.003\%$（几乎全部不可回收！）。因此，`kvcached` 协同推理引擎实现了**紧凑优先（Best-Fit / Physical-Chunk Locality）分配策略**——新分配优先填满已映射且剩余空槽最少的 2 MB 物理页，必要时配合轻量级页内迁移整理，确保绝大部分空闲逻辑块聚拢在整空的 2 MB 物理块中，实现极高的气球回收率。

### 3.5 与 LithOS 的正交互补关系

Prism 通过 `kvcached` 完美解决了多引擎共置时的 **HBM 显存容量碎片与静态锁死问题**，且已在超过 $10{,}000$ 块 GPU 的真实生产环境落地。但需要注意：**显存共享并不等于算力隔离**。当共置的 vLLM 与 SGLang 进程同时触发高并发推理（例如一个执行长 Prefill、另一个执行低延迟 Decode）时，仅靠 Prism 仍需依赖底层 MPS 或时间片调度，依然会遭遇计算干扰。将 **Prism（显存层气球虚拟化）** 部署在 **LithOS（算力 TPC 窃取、内核原子化与功耗管理）** 之上，构成了完整的多租户 GPU 操作系统全景拼图。

---

## 4. 选读论文：Fork in the Road（OSDI 2025）与 Serverless GPU 毫秒级冷启动

**论文信息**：*Fork in the Road: Reflections and Optimizations for Cold Start Latency in Production Serverless Systems*（Xiaohu Chai, Tianyu Zhou, Keyang Hu 等，蚂蚁集团 / 清华大学 / 上海交通大学，OSDI 2025）。

### 4.1 为什么“极速 `fork` 幻觉”在生产环境中会失效？

当在线托管的模型总数（例如数千个企业级定制 LoRA 或独立微调模型）远远超出集群常驻 GPU 的总显存容量时，即使拥有 Prism 显存气球，也无法将全部权重常驻 HBM——系统必然演变为 **Serverless GPU / Serverless LLM 架构**：大多数冷门模型处于缩容至零（scale-to-zero）或挂起状态，等待请求到来时再瞬间冷启动拉起。

学术界大量研究致力于打造亚 $10\text{ ms}$ 甚至微秒级的容器/进程 `fork()` 与内存快照恢复原语。然而，蚂蚁集团基于运行超过 18 个月的生产级 Serverless 平台 **AFaaS** 发表的 OSDI 2025 反思性论文 *Fork in the Road* 泼了一盆冷静的冷水：**仅仅拥有一个毫秒级 `fork()` 原语，远远不足以实现生产级的毫秒级端到端冷启动**。作者系统解剖了在实验室微基准测试中被掩盖、却在生产集群中主导数百毫秒至数秒尾延迟的三大真实瓶颈，并映射到 Serverless GPU 场景中：

| AFaaS 揭示的生产冷启动三大瓶颈 | 生产 CPU Serverless 根源与解法 | Serverless GPU / LLM 冷启动的精确映射与应对策略 |
| :--- | :--- | :--- |
| **1. 控制面路径延迟（Control Path Latency）** | 调度器选点、元数据检索、跨组件多跳 RPC、容器编排与沙箱创建在生产链路中叠出 $18\text{–}20\text{ ms}$ 乃至数百毫秒开销。AFaaS 提出精简的 **FRI（Function Runtime Interface）** 扁平化本地控制路径。 | 集群级 KV 感知路由选卡、设备插件分配、**CUDA Context 初始化**（`cuCtxCreate` 耗时常达 $100\text{–}300\text{ ms}$）以及多卡推理下的 **NCCL 通信域重建**（可达秒级）。解法：常驻预热 Worker 进程池，保持 CUDA Context 与 NCCL 通信组永不销毁，通过轻量本地 RPC 仅切换页表映射。 |
| **2. 并发资源竞争延迟（Resource Contention Latency）** | 突发扩容时大量实例并发触发缺页中断、竞争 CPU 调度、OS 内核 `mmap_lock` 与共享存储 I/O，造成延迟随并发度非线性雪崩。 | 直接对应 Prism 观测到的 **Bursty-Group** 同步冷启动：同一组关联模型同时被唤醒，多个进程并发通过共享 **PCIe 根复合体（Root Complex）** 与 **CPU-DRAM 通道** 拉取数十 GB 权重，导致主机页锁竞争与带宽拥塞。解法：反相关跨节点分散放置、GPUDirect Storage / RDMA 绕过主机内核锁、分层流水线按层加载。 |
| **3. 用户代码初始化延迟（User Code Initialization Latency）** | 运行时导入、依赖初始化与状态预热存在“留存温热快照占内存”与“冷启动重跑初始化耗时间”的根本权衡（$10\text{ ms}$ 至 $>1\text{ s}$）。 | Python/PyTorch 库导入、Safetensors 权重反序列化、KV Pool 分配、FlashInfer/Triton JIT 内核编译，以及极其耗时的 **CUDA Graph 逐 Batch-Size 捕获（耗时数秒至十余秒）**。 |

### 4.2 有状态 GPU 快照与写时复制分叉（`cudaCheckpoint` / GPU CoW Fork）

针对第 3 类“用户代码初始化与权重反序列化延迟”，Serverless GPU 领域正在将传统的 OS 写时复制（Copy-on-Write, CoW）与快照恢复思想推进至 GPU 硬件状态层面：
1. **有状态 GPU 检查点与恢复（如 NVIDIA `cudaCheckpoint` 与引擎状态快照）**：
   在模型离线预热阶段完成 Python 环境加载、权重反序列化、算子 JIT 编译以及静态张量布局对齐后，利用驱动级状态检查点原语（如 `cudaCheckpoint` API 将设备内存与驱动上下文状态安全挂起并转储至 Host Pinned DRAM，或配合基于 CUDA VMM 的共享物理页模板），冻结一个已完全初始化的“黄金模板态（Golden Snapshot）”。
2. **GPU 显存写时复制分叉（GPU Memory CoW Fork）**：
   当需要快速扩缩容或从休眠态恢复多租户实例时，新实例无需重新从磁盘读取并解析 Safetensors 文件，也无需重走 `cuCtxCreate` 全流程：
   - **只读权重页零拷贝共享 / CoW 映射**：所有共享同一基础模型权重的租户实例，可直接将同一组只读权重物理页映射到各自虚拟地址空间（或在需要加载不同微调 LoRA 适配器时，对基础权重只读共享、仅对差异化激活与 KV Cache 区域触发写时复制或按需 VMM 映射）；
   - **从数秒压缩至毫秒级**：配合预热常驻进程池与预对齐的 Host-to-Device DMA 流水线（第 $l+1$ 层权重在后台传输的同时，GPU 已开始执行第 $l$ 层的 Prefill），原本需要 $3\text{–}10$ 秒的冷启动路径得以压缩至数十毫秒甚至亚百毫秒级。
3. **结合 *Fork in the Road* 的工程警示**：
   即便引入了基于 `cudaCheckpoint` 或 VMM CoW 的高速 GPU 快照分叉，工程师仍必须警惕论文核心教训——切忌陷入“唯快 `fork` 论”。必须在系统端同步配套：（a）**扁平化控制面**（类似 AFaaS 的 FRI 接口，消除冗余控制面 RPC）；（b）**Eager Mode 首包接管 + 后台异步 CUDA Graph 捕获**（绝不在冷启动首请求的关键 TTFT 路径上同步捕获数十组 Batch Size 的 CUDA Graph）；（c）**PCIe/HBM DMA 带宽整形**（防止突发冷启动权重流冲垮同卡热态 Decode 租户的 TPOT）。

---

## 5. 与 `CS349D-MiniEngine` 的代码级接口演进

回顾课程实战代码库 `upstream-miniengine/miniengine/kv_memory_pool.py`（Milestone 2 核心组件），我们可以极其清晰地看到单租户静态显存池与多租户弹性基础设施之间的代码边界。以下是原文件保留的核心类定义与构造、分配逻辑：

```python
# 摘自 upstream-miniengine/miniengine/kv_memory_pool.py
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

    def allocate(self, num_pages: int) -> list[int]:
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
        if not page_indices:
            return
        self._free.extend(page_indices)
```

若将两个独立的 `MiniEngine` 进程共置在同一张物理 GPU 上运行，并直接套用本讲三大系统的抽象进行演进：

1. **接入 Prism / `kvcached` 弹性池**：
   - 将 `self.k_caches` 与 `self.v_caches` 中的 `torch.zeros(shape, ...)` 替换为 `kvcached` 提供的弹性张量 `eTensor(max_shape, ...)`。`shape` 中的 `num_pages` 可直接设为整卡可用显存对应的最大逻辑页数，其虚拟地址空间（VA）在启动后恒定不变，`flash_attn_with_kvcache` 传参及 CUDA Graph 捕获地址无需修改；
   - **钉扎 `SCRATCH_PAGE = 0`**：由于 CUDA Graph 填充写入固定指向 Page 0 的虚拟地址，对应首个 2 MB VMM 物理页必须标记为永久映射（Pinned），同时将高频系统提示词（System Prompt）的前缀页优先填入该 2 MB 物理块的剩余槽位；
   - **改造 `self._free` 为物理块感知的 Best-Fit 分配器**：原代码使用扁平列表 `list(range(1, num_pages))`，在反复 `allocate` / `free` 后会导致活跃逻辑页随机打散在所有 2 MB VMM 物理块上，触发严重的 Page Pinning 碎片。多租户化必须按 `chunk_id = page_id // pages_per_2mb_chunk` 分组管理空闲页，优先从“已映射且剩余空闲槽位最少”的 2 MB 物理块中分配，并在跨进程气球回收时触发稀疏物理块内的页面整理（compaction）与 `cuMemUnmap`。
2. **接入 LithOS 实现算力与尾延迟隔离**：
   - 无需改动 `miniengine/engine.py` 或 `miniengine/scheduler.py` 的任何 PyTorch 代码，在运行两个 `MiniEngine` 进程时直接挂载 LithOS 驱动拦截层。即使进程 A 正在执行 Chunked Prefill 的大矩阵 GEMM，LithOS 的 Kernel Atomizer 与 TPC Stealing 也会将进程 B 的 Decode 抢占延迟压制在单 Atom 微秒级边界内。
3. **协同 Milestone 3 RadixCache 与 Milestone 4 HiCache**：
   - 当全局物理 HBM 触发气球收缩（Balloon Inflation）信号时，各引擎优先从 `miniengine/radix_cache.py` 驱逐最冷的 KV 前缀叶节点，并将其异步卸载至 Milestone 4 的主机分层内存缓存（HiCache），再对释放出的整空 2 MB 物理页执行 `cuMemUnmap` 归还全局池，实现容量弹性与前缀命中率的双重最优。

---

## 6. 本讲核心总结

1. **统计复用的极限与前提**：弹性共享池在独立突发负载下可将峰值冗余从 $O(K)$ 降至 $O(\sqrt{K})$；但在存在 **Bursty-Group** 强相关性（$\rho > 0$）的生产集群中，必须将跨节点反相关调度与单机底层弹性机制协同结合。
2. **LithOS（算力与功耗 OS 化）**：在 Rust 驱动拦截边界以 **TPC 调度与窃取**消除静态分区闲置，以 **硬件对齐透明 Kernel Atomizer** 将抢占尾延迟锁死在微秒级单 Atom 边界（多模型推理尾延迟降 $13\times$ vs MPS），并通过 **Right-Sizing** 与 **透明功耗管理** 分别节省 $25\%$ 的算力与能耗。
3. **Prism / `kvcached`（显存弹性气球化）**：借助 CUDA VMM（`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap` / `cuMemUnmap`）与两级虚拟地址映射（`eTensor`），在不破坏 CUDA Graph 与推理引擎内核的前提下，以 2 MB 物理页为粒度实现跨进程（如 vLLM + SGLang）零拷贝显存气球，统一空间共置与时间复用。
4. **Fork in the Road（全栈冷启动治理）**：生产环境冷启动受限于**控制面路径**、**并发资源竞争**与**用户代码初始化**三大瓶颈；将有状态 GPU 快照/`cudaCheckpoint` 与 GPU CoW 分叉纳入预热 Worker 池、流式控制面与异步图捕获协同栈，方能真正落地毫秒级 Serverless GPU 推理。
