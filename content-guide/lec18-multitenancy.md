从单租户独占推理迈向百模型共置的现代 AI 云平台，核心瓶颈并不在单个注意力算子，而在于**GPU 缺乏操作系统级的计算抢占原语与弹性显存虚拟化层**。本精学导读将系统串联 Lecture 18 的三篇核心论文——**LithOS**（SOSP 2025）、**Prism / `kvcached`**（`arXiv:2505.04021`）与 **Fork in the Road**（OSDI 2025），通过定量数学推导、硬件微架构图解、交互式显存气球模拟与 `CS349D-MiniEngine` 接口剖析，帮你彻底掌握多租户 GPU 操作系统的设计本质。

<div markdown="1" class="guide-hero-grid">
<div markdown="1" class="guide-card accent-blue">
<div class="guide-card-title">算力 OS 层 · LithOS (SOSP 2025)</div>

以 Rust 在驱动边界透明拦截 `cuLaunchKernel`，通过 **TPC 调度与窃取**、**硬件对齐 Kernel Atomizer**、**Right-Sizing** 与 **功耗调控**，解决 MPS 队头阻塞与 MIG 静态碎片。
</div>
<div markdown="1" class="guide-card accent-green">
<div class="guide-card-title">显存虚拟化 · Prism / kvcached</div>

利用 **CUDA VMM（2 MB 物理页）** 与两级虚拟地址映射，在不改动引擎内核与 CUDA Graph 的前提下实现 **GPU 显存气球**，统一多模型空间共享与时间复用。
</div>
<div markdown="1" class="guide-card accent-amber">
<div class="guide-card-title">冷启动全栈 · Fork in the Road</div>

汲取 AFaaS（OSDI 2025）生产级冷启动三大延迟根源（控制面、并发竞争、用户初始化），协同 **`cudaCheckpoint` / GPU CoW** 消除 Serverless GPU 秒级冷启动。
</div>
<div markdown="1" class="guide-card accent-red">
<div class="guide-card-title">实战演进 · MiniEngine 多租户化</div>

对照 `miniengine/kv_memory_pool.py` 静态池与 `SCRATCH_PAGE = 0` 约束，推导单租户引擎平滑接入 `kvcached` 与 LithOS 的精准改造边界。
</div>
</div>

---

## <span class="step-badge">Step 1</span> 全栈背景与统计复用数学推导：为什么静态切分必然浪费 HBM？

在生产级多模型推理集群中，服务商往往需要在有限的高带宽显存（HBM） GPU 上同时保持大量长尾模型的在线可用性（平均占空比常低于 $30\%$），同时又要满足突发流量下的严格 TTFT 与 TPOT SLO。然而，在硬件层面，NVIDIA GPU 缺乏类似 CPU 的微秒级时钟中断抢占与低开销 4 KB 硬件缺页虚拟化；在软件层面，vLLM 与 SGLang 等引擎启动时默认通过 `cudaMalloc` 静态圈占 $85\%\text{–}90\%$ 物理 HBM。

这直接制造了一个尖锐的容量悖论：**静态预留按“单模型最坏峰值之和”买单，而物理负载实际运行在“聚合均值”附近**。

### 定量推导：$\sum \max V_i$ vs $\mathbb{E}\left[\sum V_i\right]$ 与统计复用增益

设一张（或一组）共享 GPU 上共置了 $K$ 个异构模型/租户，模型 $i \in \{1, \dots, K\}$ 在任意时刻的瞬时显存（KV Cache）或算力需求为随机变量 $V_i$，其均值 $\mathbb{E}[V_i] = \mu_i$、标准差为 $\sigma_i$（为便于对比，先设各模型同分布：$\mu_i = \mu$、$\sigma_i = \sigma$，变异系数 $\text{CV} = \sigma / \mu$，突发推理通常 $\text{CV} \ge 1$）。若要求每个模型在 $1 - \alpha$ 置信水平（例如 $99\%$ SLO，对应正态上分位数 $z_\alpha \approx 2.33$）下不发生显存溢出或排队阻塞，则单模型峰值包络近似为 $\max V_i \approx \mu + z_\alpha \sigma$：

1. **静态独立切分（Static Partitioning）的容量陷阱**：
   由于各引擎无法跨边界借用彼此空闲的 HBM，系统必须按各模型各自峰值之和进行配置：

$$C_{\text{static}} = \sum_{i=1}^{K} \max V_i = K(\mu + z_\alpha \sigma) = \mathbb{E}\left[\sum_{i=1}^{K} V_i\right] + K z_\alpha \sigma$$

   当 $\text{CV} = 1.5$、$z_\alpha = 2.33$ 时，静态峰值配置高达平均需求 $\mathbb{E}[\sum V_i] = K\mu$ 的 $1 + 2.33 \times 1.5 = 4.495\times$——意味着集群超过 **$77\%$ 的物理 HBM 长期处于“被预留却空转”的浪费状态**！

2. **共享弹性池（Elastic Shared Pool）的容量压缩**：
   若 $K$ 个模型共享同一个可动态调度物理页的显存池，系统只需保证聚合需求 $S = \sum_{i=1}^{K} V_i$ 不超过池容量。其期望仍为 $\mathbb{E}[S] = \mathbb{E}\left[\sum_{i=1}^K V_i\right] = K\mu$；而当任意两个不同模型的需求相关系数为 $\rho \in [0, 1]$ 时，聚合方差为：

$$\mathrm{Var}(S) = \sum_{i=1}^{K} \mathrm{Var}(V_i) + \sum_{i \neq j} \mathrm{Cov}(V_i, V_j) = K\sigma^2 + K(K-1)\rho\sigma^2$$

   因此，在相同 $1 - \alpha$ SLO 保证下，共享弹性池所需容量为：

$$C_{\text{shared}}(\rho) = \mathbb{E}\left[\sum_{i=1}^{K} V_i\right] + z_\alpha \sigma \sqrt{K + K(K-1)\rho}$$

3. **容量节省比与 Bursty-Group 相关性折损**：

$$\mathcal{G}(K, \rho, \text{CV}) = \frac{C_{\text{static}}}{C_{\text{shared}}(\rho)} = \frac{1 + z_\alpha \cdot \text{CV}}{1 + z_\alpha \cdot \text{CV} \cdot \sqrt{\frac{1 + (K-1)\rho}{K}}}$$

- **独立突发极限（$\rho = 0$）**：峰值冗余从 $O(K)$ 压缩至 $O(\sqrt{K})$。当 $K=8, \text{CV}=1.5$ 时，$C_{\text{static}} = 36\mu$ 而 $C_{\text{shared}}(0) \approx 17.9\mu$，直接省下超过 **$50\%$ 的 GPU 硬件需求**。
- **Bursty-Group 相关性惩罚（$\rho > 0$）**：当 $K \to \infty$ 时，根号项收敛至 $\sqrt{\rho}$ 而非 $0$！Prism 在生产集群追踪中发现，多组关联模型往往同时突发（即 **Bursty-Group** 效应，$\rho > 0$）。这说明仅靠单机显存弹性化还不够，集群调度器必须协同执行**反相关性放置（anti-correlated placement）**，把同属一条业务链的关联模型打散到不同物理节点。

---

## <span class="step-badge">Step 2</span> 多租户 GPU OS 全景架构图：LithOS × Prism (`kvcached`) 协同栈

为什么单有显存共享或单有算力调度都不完整？因为 GPU 多租户面临两条正交的物理资源通道：**计算与功耗平面（TPC / SM / 频率）**以及**显存与虚拟地址平面（HBM 物理页 / CUDA VMM）**。下图展示了将 **Prism (`kvcached`)** 与 **LithOS** 叠合在单一物理 GPU 上的完整 GPU OS 架构：

```text
+-----------------------------------------------------------------------------+
|  多引擎租户层（未修改框架代码，保持 CUDA Graph 与 PagedAttention 地址不变）      |
|  +----------------------------------+  +----------------------------------+ |
|  | 租户 A: vLLM 引擎 (低延迟 Decode) |  | 租户 B: SGLang 引擎 (长 Prefill)  | |
|  |  eTensor 虚拟池: VA [0x1000..]   |  |  eTensor 虚拟池: VA [0x8000..]   | |
|  +-----------------+----------------+  +-----------------+----------------+ |
+--------------------|-------------------------------------|------------------+
                     | CUDA VMM 控制路径                    | cuLaunchKernel()
                     v                                     v
+------------------------------------+  +-------------------------------------+
| 显存虚拟化层: Prism (kvcached)      |  | 算力 OS 层: LithOS (Rust 驱动拦截层)  |
| - 1级: cuMemAddressReserve 连续VA  |  | - TPC Scheduler & TPC Stealing      |
| - 2级: 2MB 物理页动态映射/回收      |  | - Kernel Atomizer (b = k * M * w)   |
|   cuMemMap / cuMemUnmap (零拷贝)   |  | - Hardware Right-Sizing (-25% TPC)  |
| - 跨进程句柄共享 + Best-Fit 紧凑分配 |  | - Transparent Power Mgmt (-25% 能耗)|
+--------------------+---------------+  +------------------+------------------+
                     |                                     | 硬件 TPC Mask + Atoms
                     v                                     v
+-----------------------------------------------------------------------------+
|  NVIDIA GPU 硬件微架构层（以 80 GB H100 / 多 TPC 拓扑为例）                    |
|  +-------------+ +-------------+ +-------------+         +----------------+ |
|  | TPC 0 (2SM) | | TPC 1 (2SM) | | ... TPC N-1 |  <--->  | 共享 L2 Cache  | |
|  | 租户 A 绑定  | | 租户 A->B窃取| | 租户 B 绑定  |         | & HBM 控制器   | |
|  +-------------+ +-------------+ +-------------+         +-------+--------+ |
|  物理 HBM 2 MB Slab 池: [权重A][权重B][2MB KV物理页自由流转区: 零拷贝重映射]   |
+-----------------------------------------------------------------------------+
```

<div class="callout" markdown="1">
**系统架构核心洞察：计算平面与显存平面的正交解耦**

仅部署 **Prism (`kvcached`)** 只能保证两个引擎弹性共享 48 GB 空闲 HBM 而不 OOM，但当租户 B 发射长上下文 Prefill 巨型内核时，依然会在硬件队列和 HBM 带宽上把租户 A 的 Decode TPOT 拖垮；反之，仅部署 **LithOS** 只能保证租户 A 的算力不被阻塞、TPC 得到高效窃取，却无法打破 `cudaMalloc` 静态划归的 24 GB + 24 GB 显存墙。**LithOS（算力/TPC/功耗 OS）+ Prism（CUDA VMM 显存气球）** 的上下正交组合，才构成了真正意义上的多租户 GPU 操作系统底座。
</div>

---

## <span class="step-badge">Step 3</span> LithOS 深度剖析：TPC 窃取与硬件对齐 Kernel Atomizer

**LithOS**（SOSP 2025, `arXiv:2504.15465`, CMU & Meta）完全使用 **Rust** 编写，以透明用户态拦截层介入 ML 框架（PyTorch / TensorRT / vLLM）与闭源 NVIDIA 驱动之间，拦截 `cuLaunchKernel` 等异步 API，无需修改源码或 PTX。

### 3.1 为什么 MPS 与 MIG 都不行？微架构视角的对照

- **NVIDIA MIG**：在硬件层面把 GPC/TPC 与 HBM 控制器切死（如 `1g.10gb`, `3g.40gb`）。隔离性极强，但分区只能在无负载时重配（秒级开销），导致**空闲 TPC 无法跨实例借用**。
- **NVIDIA MPS**：多个进程共享同一 GPU 上下文与硬件队列，仅支持粗粒度的 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 上限。一旦吞吐型任务发射包含数千个 Thread Blocks（CTAs）的巨型内核，硬件 GigaThread Engine 缺乏抢占能力，高优先级小内核只能承受灾难性的**队头阻塞（Head-of-Line Blocking）**。

### 3.2 四大核心机制拆解

1. **TPC 调度器与动态 TPC 窃取（TPC Scheduler & Stealing）**：
   现代 NVIDIA GPU 以 **TPC（Texture Processing Cluster，每 TPC 含 2 个 SM）** 为基本空间屏蔽粒度。LithOS 借助底层硬件 TPC 掩码（类似 `libsmctrl` 的硬件级位图控制），在每次内核发射时精准限定其可使用的物理 TPC 集合。
   - **Work-Conserving TPC Stealing**：当租户 A 处于请求间隙或 CPU 预处理阶段时，调度器瞬时将租户 A 闲置的 TPC 借给租户 B（如后台训练或大 Batch Prefill）；当租户 A 新请求到达时，立刻触发回收。
2. **硬件对齐透明内核原子化（Hardware-Aligned Kernel Atomizer）**：
   如果租户 B 借用全卡 TPC 发射了一个耗时 $12\text{ ms}$ 的巨型 GEMM 内核，单纯改下一轮的 TPC 掩码救不了已经进入硬件队列的这个巨型内核。为此，LithOS 在 `cuLaunchKernel(func, gridDim, ...)` 边界透明拦截大网格内核（总计 $G$ 个 Thread Blocks），在不重编译 PTX 的前提下，将其切分为若干个仅含 $b \ll G$ 个 Thread Blocks 的子任务——**原子（Atoms）**，并保持浅队列发射，使每个 Atom 的执行时间被压制在几十至百余微秒。

   **关键工程细节——硬件对齐消除波尾量化（Wave Quantization）**：
   设内核分配了 $M$ 个 TPC，每个 TPC 因寄存器与 Shared Memory 占用可并发驻留 $w$ 个 Thread Blocks（即单波满载槽位数为 $M \cdot w$），单波执行耗时为 $t_w$。
   - **不对齐切分的代价**：若任意选取 Atom 大小 $b$（不是 $M \cdot w$ 的整数倍），每个 Atom 的最后一波都会空转大量空闲 TPC 槽位，使总执行时间成倍膨胀！
   - **硬件对齐最优公式**：令 $b = k \cdot (M \cdot w)$（$k \in \mathbb{Z}^+$），保证每个 Atom 恰好打满 $k$ 个整数波。设单次 Atom 发射的软件开销为 $c_{\text{launch}}$，调度器切换开销为 $T_{\text{sched}}$，则：
     - **最坏抢占尾延迟**：高优先级任务到达时最多等待当前单个在飞 Atom 完成：

$$T_{\text{preempt}}(k) \le k \cdot t_w + T_{\text{sched}}$$

     - **相对吞吐损耗**：消除了波尾浪费后，额外代价仅来自切分发射开销：

$$\epsilon(k) = \frac{T_{\text{total}} - T_{\text{kernel}}}{T_{\text{kernel}}} \approx \frac{c_{\text{launch}}}{k \cdot t_w}$$

   联立 SLO 延迟预算 $\Delta_{\text{SLO}}$ 与吞吐损失上限 $\epsilon_{\max}$，即可锁定最优整数波数 $k$ 的可行域：

$$\frac{c_{\text{launch}}}{\epsilon_{\max} \cdot t_w} \;\le\; k \;\le\; \frac{\Delta_{\text{SLO}} - T_{\text{sched}}}{t_w}$$

3. **轻量级硬件右尺寸化（Hardware Right-Sizing）**：
   Memory-Bound 算子（如小 Batch LLM Decode）往往在占用 $30\%\text{–}40\%$ TPC 时即已打满 HBM 显存带宽墙。LithOS 在线监测同一算子 Atom 在不同 TPC 数量下的延迟缩放曲线，一旦发现增加 TPC 带来的加速比低于阈值，立即将其收缩至最小必要 TPC 数，释放多余 TPC 给共置租户。实验表明：Right-Sizing 仅以 **$<4\%$** 的轻微性能代价，平均节省 **$25\%$ GPU 算力容量**。
4. **透明功耗管理（Transparent Power Management）**：
   基于对所有在飞 Atoms 算术强度与访存特征的实时观测，LithOS 动态调控虚拟化频率（DVFS）与功率上限，在非计算受限窗口削减动态功耗（$P_{\text{dyn}} \propto C V^2 f$），仅以 **$7\%$** 性能代价平均节省 **$25\%$ 能耗**。

**LithOS 核心评测表现**：
- **多模型推理共置（Inference Stacking）**：尾延迟相比 NVIDIA MPS 降低 **$13\times$**；相比此前最优 SotA 降低 **$3\times$**，同时聚合吞吐提升 **$1.6\times$**。
- **推理-训练混合共置（Hybrid Stacking）**：尾延迟相比 MPS 降低 **$4.7\times$**；相比 SotA 降低 **$1.18\times$**，聚合吞吐提升 **$1.35\times$**。

---

## <span class="step-badge">Step 4</span> Prism (`kvcached`) 深度剖析：CUDA VMM 2 MB 物理页气球与交互模拟

**Prism**（`arXiv:2505.04021`）及其开源显存气球驱动 **`kvcached`**（`github.com/ovg-project/kvcached`，已部署于 **$10{,}000+$ GPUs** 生产集群），解决了多 LLM 共置（例如 **vLLM 与 SGLang 同卡共置**）时静态预分配导致显存死锁的问题。

### 4.1 交互实验：直观对比静态切分与 Prism 显存气球

在下方模拟器中（80 GB H100，模型 A 与 B 各占 16 GB 权重，共享 48 GB KV Pool），拖动滑块模拟非对称突发（如 A=36 GB, B=8 GB）与同步过载（如 A=30 GB, B=30 GB）：

<div data-widget="cs349d-balloon-sim"></div>

### 4.2 CUDA VMM（2 MB 物理页）与两级零拷贝虚拟地址映射机制

`kvcached` 能够让 vLLM 和 SGLang 在**不重启进程、不改写 PagedAttention / FlashInfer 内核、不破坏 CUDA Graph 捕获地址**的前提下弹性借还显存，核心秘密在于用 **CUDA Virtual Memory Management (VMM) API** 彻底解耦“连续虚拟地址”与“离散物理页”：

| VMM 操作阶段 | 核心 CUDA Driver API | 底层动作与工程语义 | 耗时与零拷贝特性 |
| :--- | :--- | :--- | :--- |
| **1. 虚拟地址静态保留** | `cuMemAddressReserve` | 为每个推理引擎保留覆盖全卡最大可能容量的**连续虚拟地址段（VA）**，封装为 PyTorch **`eTensor`** 暴露给引擎。 | **0 字节物理 HBM 消耗**；基址指针终身不变，CUDA Graph 绝对安全。 |
| **2. 2 MB 物理页池创建** | `cuMemCreate` | 按硬件最小分配粒度 $P_{\text{vmm}} = 2\text{ MB}$ 分配物理显存句柄 `CUmemGenericAllocationHandle`。 | 对齐 GPU 硬件大页，避免 4 KB 页表膨胀与 TLB 抖动。 |
| **3. 跨进程句柄流转** | `cuMemExportToShareableHandle` / `cuMemImportFromShareableHandle` | 在同卡共置的 vLLM 进程与 SGLang 进程之间传递 2 MB 物理页句柄所有权。 | 仅传递文件描述符/句柄元数据，**无 HBM 数据拷贝**。 |
| **4. 气球放气（按需扩容）** | `cuMemMap` + `cuMemSetAccess` | 当逻辑 KV 页触及未映射 VA 区间时，按需将空闲 2 MB 物理块挂载至该虚拟地址并开启 GPU 读写权限。 | 单次映射 $t_{\text{map}} \approx 80\;\mu\text{s}$，配合后台预映射水位线，对解码 TPOT 开销 $<0.03\%$。 |
| **5. 气球充气（弹性回收）** | `cuMemUnmap` + `cuMemRelease` | 负载回落或兄长引擎告警时，通知引擎驱逐低价值空闲块，随后解绑并归还整空 2 MB 物理页至全局池。 | 相比 PCIe 模型权重重载（320 ms–数秒）快 **2–3 个数量级**。 |

### 4.3 致命陷阱：2 MB 物理页钉扎碎片（Page Pinning）

CUDA VMM 的最小回收粒度是 **$2\text{ MB}$ 物理块**，而引擎 PagedAttention 的逻辑 KV 块往往只有 **$32\text{–}64\text{ KB}$**（单层）。设 1 个 2 MB 物理页可容纳 $M_{\text{blk}}$ 个逻辑页。只要某 2 MB 物理块中**仍有哪怕 1 个逻辑页被活跃长连接钉扎（pinned）**，整个 2 MB 物理块就无法被 `cuMemUnmap` 回收！

若引擎采用简单的随机或 FIFO 空闲链表，在显存平均占用率为 $u$ 时，一个 2 MB 物理块恰好完全空闲（可回收）的概率呈指数级坍塌：

$$P_{\text{reclaimable}} = (1 - u)^{M_{\text{blk}}}$$

例如当 $M_{\text{blk}} = 64$、负载仅 $u = 15\%$ 时，随机分配下整空可回收物理块比例仅为 $(0.85)^{64} \approx 0.003\%$！因此，`kvcached` 必须协同引擎采用**物理块局部性紧凑分配（Chunk-Aware Best-Fit Allocation）**：优先从已映射且剩余空槽最少的 2 MB 物理块中分配新逻辑页，并在压力回收时对极稀疏的 2 MB 块做轻量级片内 KV 拷贝整理（Compaction），腾空整页后立即 `cuMemUnmap`。

<div class="callout" markdown="1">
**两级虚拟地址映射与 `eTensor` 抽象的工程价值**

传统观点认为，一旦显存大小动态变化，就必须重新分配 `torch.Tensor`、重建 Block Table 索引并作废所有已捕获的 CUDA Graph。`kvcached` 通过 **第一级（Engine-Facing 静态连续 VA / `eTensor`）** 骗过上层引擎与 CUDA Graph，同时通过 **第二级（VMM 2 MB 物理页按需映射）** 在底层物理 HBM 上自由腾挪。这使得 vLLM、SGLang 乃至教学引擎 `CS349D-MiniEngine` 只需极小胶水代码即可跨入多租户弹性池时代。
</div>

---

## <span class="step-badge">Step 5</span> Fork in the Road (OSDI 2025) 与 Serverless GPU 冷启动全景

当托管的模型数量达到数百甚至数千个、远超 HBM 物理总容量时，多租户系统进一步步入 **Serverless GPU** 范式：大量长尾模型平时处于挂起/缩容至零状态，请求到达瞬间需要毫秒级冷启动拉起。

选读论文 ***Fork in the Road: Reflections and Optimizations for Cold Start Latency in Production Serverless Systems***（Xiaohu Chai 等，蚂蚁集团 / 清华 / 上海交大，OSDI 2025）基于蚂蚁生产级平台 **AFaaS**（运行 18 个月以上）的实战经验，指出了学术界长期存在的一个盲区——**即使把隔离基准测试中的 `fork()` 或快照恢复优化到亚 $10\text{ ms}$，生产环境端到端冷启动依然高达数百毫秒至数秒**！

### 5.1 生产冷启动三大真实瓶颈与 Serverless GPU 协同治理

| 生产级冷启动瓶颈（OSDI '25 AFaaS） | 传统 Serverless 真实表现 | Serverless GPU / LLM 中的对应瓶颈与解决栈 |
| :--- | :--- | :--- |
| **1. 控制面路径延迟** | 多跳 RPC、元数据查询、容器编排拉长至数十至数百 ms（AFaaS 以精简 **FRI** 接口大幅压平）。 | 集群 KV 路由决策、GPU 设备分配、`cuCtxCreate` 初始化（$100\text{–}300\text{ ms}$）与 NCCL 通信组重建（秒级）。**解法**：常驻预热 GPU Worker 池（保持 CUDA Context 与 NCCL 永活），轻量本地 RPC 仅触发页表映射切换。 |
| **2. 并发资源竞争延迟** | 突发扩容时海量实例同时缺页中断、争抢 OS `mmap_lock` 与磁盘 I/O。 | 对应 **Bursty-Group** 同步拉起：多进程同时经共享 **PCIe Root Complex** 拉取数十 GB 权重引发通道与页锁拥塞。**解法**：反相关放置 + GPUDirect Storage / RDMA + 带宽整形与按层流水线 DMA 加载。 |
| **3. 用户代码初始化延迟** | 语言运行时导入、对象初始化与“留存快照占内存 vs 重跑初始化耗时间”的根本权衡。 | Python/PyTorch 导入、Safetensors 权重反序列化、JIT 内核编译与**数秒至十余秒的 CUDA Graph 逐 Batch 捕获**。 |

### 5.2 有状态 GPU 快照与写时复制分叉（`cudaCheckpoint` / GPU CoW Fork）

为了击穿第 3 类“数秒级权重反序列化与初始化”，现代 Serverless GPU 系统将状态快照与写时复制引入 GPU 栈：
1. **有状态 GPU 快照（`cudaCheckpoint` / Golden Template）**：在离线预热阶段完成模型权重布局对齐、JIT 编译与初始化后，冻结设备显存与驱动状态至主机 Pinned DRAM 或共享 VMM 物理句柄池。
2. **GPU 显存写时复制分叉（GPU CoW Fork）**：突发请求到达时，新租户实例直接通过 VMM 页表映射只读共享基础权重物理页，仅对独占的激活区、微调 LoRA 增量或动态 KV 区域按需分配/写时复制，将数秒级的磁盘读取与 Safetensors 反序列化压缩至**数十毫秒级**。
3. **Eager 首包 + 异步图捕获**：吸取 *Fork in the Road* 的教训，冷启动首请求绝不在关键路径上同步捕获数十组 Batch Size 的 CUDA Graph，而是由 Eager Mode 立即接管首包 TTFT，同时在后台异步完成 CUDA Graph 增量捕获。

---

## <span class="step-badge">Step 6</span> 与 `CS349D-MiniEngine` 的衔接与核心总结

在课程项目 `upstream-miniengine/miniengine/kv_memory_pool.py` 中，`KVMemoryPool` 明确声明：
- 每层维护固定形状张量 `K, V : (num_pages, page_size, num_kv_heads, head_dim)`，且 *"the cache itself never reallocates"*；
- 保留 `SCRATCH_PAGE = 0` 作为 CUDA Graph padding 的垃圾写入槽；
- 空闲页管理使用简单的扁平列表 `self._free = list(range(1, num_pages))`。

若将两个 `MiniEngine` 进程共置在一张 GPU 上，只需三步最小改动即可对接本讲架构：
1. **用 `kvcached` `eTensor` 替换静态 `torch.zeros`**：逻辑形状按最大容量预留虚拟地址，保持 `flash_attn_with_kvcache` 传参和 CUDA Graph 捕获地址零改动；
2. **钉扎 `SCRATCH_PAGE = 0` 物理块 + 块感知分配器**：将 `chunk_id = 0` 的首个 2 MB 物理页永久 `PINNED`，并将 `self._free` 升级为按 `chunk_id = page_id // pages_per_chunk` 索引的 **Best-Fit 紧凑优先链表**；
3. **透明挂载 LithOS 与协同 HiCache**：无需修改 `engine.py` / `scheduler.py`，通过 LithOS 隔离共置进程的 Chunked Prefill 与 Decode 算力干扰；并在全局气球告警时优先将 `radix_cache.py` 中的冷叶节点卸载至 Milestone 4 的 HiCache 主机内存层，再 `cuMemUnmap` 归还整块 2 MB 物理页。

---

## <span class="step-badge">Step 7</span> 深度推导与工程自测练习

{% details 练习 1：统计复用数学与 Bursty-Group 相关性对集群容量的定量影响 %}
某推理集群托管 $K = 16$ 个同规模 LLM 模型，每个模型的瞬时 KV Cache 需求均值 $\mu = 4\text{ GB}$，标准差 $\sigma = 6\text{ GB}$（$\text{CV} = 1.5$），SLO 要求 $99\%$ 时刻不发生显存溢出（取 $z_\alpha = 2.33$）。
1. 分别计算：**静态独立切分**、**完全独立突发（$\rho = 0$）下的 Prism 共享气球池**、以及 **Bursty-Group 强相关性（$\rho = 0.25$）下的 Prism 共享气球池** 所需的总 KV Cache 显存容量；
2. 若单台 GPU 节点仅有 $128\text{ GB}$ 可用共享 KV 池，分析为什么相关系数 $\rho = 0.25$ 会导致单机失效，并给出调度器的放置优化原则。

**完整解答**：
1. **静态独立切分**：
   单模型峰值配置 $\max V_i = \mu + z_\alpha \sigma = 4 + 2.33 \times 6 = 17.98\text{ GB}$。
   $16$ 个模型静态总需求：$C_{\text{static}} = 16 \times 17.98 = \mathbf{287.68\text{ GB}}$（对比聚合均值 $\mathbb{E}[\sum V_i] = 64\text{ GB}$，静态切分多消耗了 $223.68\text{ GB}$ 冗余缓冲区）。
2. **独立突发共享池（$\rho = 0$）**：

$$C_{\text{shared}}(0) = 16 \times 4 + 2.33 \times 6 \times \sqrt{16} = 64 + 55.92 = \mathbf{119.92\text{ GB}}$$

   相比静态切分节省 **$58.3\%$**（节省比 $2.40\times$），完全能够塞进单台 $128\text{ GB}$ 共享 KV 池中。
3. **Bursty-Group 相关性共享池（$\rho = 0.25$）**：

$$\sqrt{K + K(K-1)\rho} = \sqrt{16 + 16 \times 15 \times 0.25} = \sqrt{76} \approx 8.718$$

$$C_{\text{shared}}(0.25) = 64 + 2.33 \times 6 \times 8.718 \approx \mathbf{185.88\text{ GB}}$$

   超出 $128\text{ GB}$ 单机容量达 $57.88\text{ GB}$！
4. **放置优化原则**：集群调度器不可将同一 Bursty-Group（高正相关 $\rho$，如同一 Agent 工作流的上下游模型）堆叠在同一台物理机器上，而必须基于历史共现相关矩阵实施**反相关性混部（anti-correlated placement）**，把同一关联组打散跨节点放置，使单机有效相关系数 $\rho_{\text{eff}} \to 0$。
{% enddetails %}

{% details 练习 2：LithOS Kernel Atomizer 的硬件对齐波宽与尾延迟权衡计算 %}
假设某 GPU 共有 $M = 64$ 个 TPC，每个 TPC 在执行大型训练 GEMM 内核时并发驻留 $w = 4$ 个 Thread Blocks，单波耗时 $t_w = 50\;\mu\text{s}$，该 GEMM 内核总计发射 $G = 20{,}480$ 个 Thread Blocks。LithOS 拦截后将其原子化，已知单次 Atom 软件发射开销 $c_{\text{launch}} = 3\;\mu\text{s}$，调度器抢占响应开销 $T_{\text{sched}} = 15\;\mu\text{s}$。
1. 计算无原子化时该内核引发的最坏 HoL 阻塞时间；
2. 若误设未对齐硬件波宽的原子大小 $b = 300$，计算波尾量化导致的吞吐损耗；
3. 若要求共置在线推理的最坏抢占延迟不超过 $200\;\mu\text{s}$，求最优硬件对齐原子大小 $b^*$ 及其实际吞吐损耗。

**完整解答**：
1. **无原子化阻塞时长**：
   单满波容纳 $M \cdot w = 64 \times 4 = 256$ 个 Thread Blocks，总波数 $20{,}480 / 256 = 80$ 波：

$$T_{\text{kernel}} = 80 \times 50\;\mu\text{s} = \mathbf{4{,}000\;\mu\text{s}\;(4.0\text{ ms})}$$

2. **$b = 300$ 的波尾量化灾难**：
   每个 Atom 需执行 $\lceil 300 / 256 \rceil = 2$ 波（第 2 波仅 44 个有效块，空转浪费 212 个槽位！），单 Atom 耗时 $2 \times 50 + 3 = 103\;\mu\text{s}$。
   共切分为 $\lceil 20{,}480 / 300 \rceil = 69$ 个 Atoms（前 68 个各 300 块，最后 1 个 80 块耗时 $50 + 3 = 53\;\mu\text{s}$），总耗时 $68 \times 103 + 53 = 7{,}057\;\mu\text{s}$，吞吐损耗高达 **$(7{,}057 - 4{,}000)/4{,}000 = \mathbf{76.4\%}$**！
3. **最优硬件对齐粒度 $b^*$**：
   令 $b = k \cdot (M \cdot w) = 256k$ 消除波尾浪费。由延迟约束：

$$50k + 15 \le 200 \implies k \le 3.7 \implies k^* = 3,\quad b^* = 3 \times 256 = \mathbf{768\text{ Thread Blocks}}$$

   - 最坏抢占延迟：$3 \times 50 + 15 = \mathbf{165\;\mu\text{s}} \le 200\;\mu\text{s}$（相比 $4.0\text{ ms}$ 压缩 **$24.2\times$**）；
   - 共切分为 $\lceil 20{,}480 / 768 \rceil = 27$ 个 Atoms（前 26 个各 3 波，第 27 个 2 波），总耗时 $26 \times (150 + 3) + (100 + 3) = 4{,}081\;\mu\text{s}$，相对吞吐损耗仅 **$(4{,}081 - 4{,}000)/4{,}000 = \mathbf{2.02\%}$**。
{% enddetails %}

{% details 练习 3：Prism 2 MB 物理页钉扎碎片计算与 MiniEngine + Serverless 冷启动协同设计 %}
在 `CS349D-MiniEngine` 中运行 Qwen3-4B（$L = 36$ 层，$H_{\text{kv}} = 8$，$d_h = 128$，BF16），设定 `page_size = 16`。若迁移至基于 `kvcached` 的按层独立 K/V 虚拟数组（CUDA VMM 物理页粒度 $P_{\text{vmm}} = 2\text{ MB}$）：
1. 计算单层 1 个 K 逻辑页的字节数，以及 1 个 2 MB 物理页容纳的逻辑页数 $M_{\text{blk}}$；
2. 若某时刻负载利用率仅 $u = 15\%$，但逻辑页随机打散分布，计算整空可回收物理页的概率 $P_{\text{reclaimable}}$；
3. 结合 *Fork in the Road*（OSDI 2025），说明如果再将该系统扩展为包含 200 个长尾微调模型的 Serverless GPU 平台，为什么仅靠 `kvcached` + `cudaCheckpoint` 仍可能出现数百毫秒冷启动毛刺？

**完整解答**：
1. **逻辑页大小与 $M_{\text{blk}}$**：

$$s_{\text{blk}} = 16 \times 8 \times 128 \times 2\text{ B} = 32{,}768\text{ B} = 32\text{ KB}, \qquad M_{\text{blk}} = \frac{2{,}048\text{ KB}}{32\text{ KB}} = \mathbf{64\text{ 个逻辑页}}$$

2. **随机分配下的整页可回收比例**：

$$P_{\text{reclaimable}} = (1 - u)^{M_{\text{blk}}} = (0.85)^{64} \approx \mathbf{3.04 \times 10^{-5}\;(0.003\%)}$$

   几乎所有 2 MB 物理块都被至少 1 个活跃逻辑页“钉扎”，气球完全失灵！必须将 `KVMemoryPool._free` 改造为**Chunk-Aware Best-Fit 紧凑分配器**（优先填满最接近满载的 2 MB 块，并对 `chunk_id = 0` 及其 `SCRATCH_PAGE = 0` 永久钉扎），必要时对仅余 1–2 个活跃页的稀疏块做片内拷贝整理后 `cuMemUnmap`。
3. **Serverless GPU 的隐藏毛刺根源（AFaaS 教训）**：
   即使 `cudaCheckpoint` / GPU CoW 消除了权重反序列化耗时、`kvcached` 消除了静态显存切分障碍，依然存在三类生产级瓶颈：（a）**控制面路径延迟**（若调度器与设备分配经过多跳 RPC 或重建 CUDA Context/NCCL，仍需百毫秒）；（b）**PCIe/HBM 并发资源竞争**（Bursty-Group 同时从 Host DRAM/NVMe 向 GPU DMA 灌入权重，不仅争抢 PCIe Root Complex，还会通过写满 L2 Cache 与 HBM 内存控制器隐蔽拉高同卡热态 Decode 租户的 TPOT）；（c）**同步 CUDA Graph 捕获**（若冷启动时同步录制多档 Batch Size 的 CUDA Graph，会直接将数秒延迟暴露给首包 TTFT）。因此必须配套常驻 Worker 池、DMA 带宽整形（Pacing）与 Eager 首包 + 后台异步图捕获。
{% enddetails %}
