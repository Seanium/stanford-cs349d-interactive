现代 AI 推理集群面临一组尖锐的经济学与系统学矛盾：单卡高带宽显存（HBM）与算力成本居高不下，但单位 Token 定价持续下行；生产平台必须同时在线托管数十乃至数百个异构模型与定制微调版本，其中大量长尾模型的平均 GPU 占空比长期低于 $30\%$，却在突发流量到达时对首字延迟（TTFT）与单步解码延迟（TPOT）施加严格 SLO 约束。单租户独占 GPU 造成严重算力与显存空转，而简单地将多个推理引擎或训练任务混部到同一张卡上，又会立刻撞上 **GPU 缺乏操作系统级计算抢占原语与弹性显存虚拟化层** 的硬件断层。

本精学指南对应 Stanford CS349D Spring 2026 第 18 讲（Mon Jun 1: *Multi-tenancy*，同期 Milestone 4 截止），从概率统计复用、微架构波宽对齐、CUDA 虚拟内存页表与 Serverless 冷启动关键路径出发，系统拆解本讲三篇核心文献：必读论文一 **[LithOS](https://arxiv.org/abs/2504.15465)**（SOSP 2025）、必读论文二 **[Prism / `kvcached`](https://arxiv.org/abs/2505.04021)**（开源部署超 $10{,}000+$ GPUs）与选读论文 **[Fork in the Road](https://www.usenix.org/conference/osdi25/presentation/chai-xiaohu)**（OSDI 2025，蚂蚁集团 AFaaS 生产实践），并落实到课程引擎 `CS349D-MiniEngine` 的多租户改造接口。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 算力 OS 层 · LithOS (SOSP 2025)</div>
    <p>以 Rust 在驱动边界透明拦截 <code>cuLaunchKernel</code>，通过 <strong>TPC 空间调度与窃取</strong>、<strong>硬件对齐 Kernel Atomizer</strong>、<strong>Right-Sizing</strong> 与 <strong>功耗调控</strong>，击穿 MPS 队头阻塞与 MIG 静态碎片。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. 显存气球 · Prism / kvcached</div>
    <p>基于 <strong>CUDA VMM（2 MB 物理页）</strong> 构建两级虚拟地址映射，在不改动引擎内核与 CUDA Graph 的前提下实现 <strong>GPU 显存气球</strong>，以单一机制统一多模型空间共享与时间复用。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. 冷启动解剖 · Fork in the Road</div>
    <p>汲取 AFaaS（OSDI 2025）生产级冷启动三大延迟根源（控制面、并发竞争、用户初始化），协同 <code>cudaCheckpoint</code> / GPU CoW 与异步图捕获消除 Serverless GPU 秒级冷启动。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 工程衔接 · MiniEngine 多租户化</div>
    <p>对照 <code>miniengine/kv_memory_pool.py</code> 静态张量与 <code>SCRATCH_PAGE = 0</code> 约束，推导单租户引擎平滑接入 <code>kvcached</code>、块感知分配器与 LithOS 的最小侵入改造边界。</p>
  </div>
</div>

---

## 一、多租户 GPU 的系统断层与统计复用第一性原理

### 1.1 微架构断层：为何 CPU 虚拟化原语不能直接照搬到 GPU？

通用 CPU 操作系统历经数十年演化，建立了两项低开销多租户原语：**微秒级时间片抢占**（依赖硬件时钟中断与轻量级通用寄存器上下文保存）与 **按需分页虚拟内存**（依赖 4 KB 硬件页表、多级 TLB 与缺页中断）。GPU 围绕吞吐优先设计，在计算平面与显存平面均与 CPU 存在根本架构分歧：

1. **计算平面的巨型上下文与非抢占语义**：现代 NVIDIA GPU 单个流式多处理器（SM）拥有高达 $256\text{ KB}$ 的超大寄存器文件与片上共享内存（SRAM）。在硬件层保存并恢复整卡上百个 SM 的活跃线程块（Thread Block / CTA）上下文代价极高，因此 GPU 默认采用 **协作式非抢占（run-to-completion）** 调度模型——一旦硬件 GigaThread Engine 将包含数千个 CTA 的巨型内核推入执行队列，驱动与上层框架无法在运行中途剥夺或重分配其占用的物理计算单元。
2. **显存平面的静态圈占与高昂缺页代价**：虽然 Pascal 及后续架构支持 Unified Memory（`cudaMallocManaged`）硬件缺页，但 GPU 缺页中断触发跨 PCIe 页迁移的延迟高达数十微秒至毫秒级，足以击穿 Memory-Bound 解码阶段的 TPOT SLO。为换取极致访存确定性与 CUDA Graph 指针不变性，vLLM、SGLang 等主流引擎启动时默认通过 `cudaMalloc` 一次性静态圈占 $85\%\text{–}90\%$ 物理 HBM，使操作系统完全丧失跨进程动态回收显存的抓手。

下表对照现有工业界 GPU 多租户机制在算力与显存维度上的刚性局限：

| 机制 / 系统层级 | 资源切分维度 | 隔离粒度与底层机制 | 面向多租户 ML / LLM 的核心局限 |
| :--- | :--- | :--- | :--- |
| **CUDA 默认时间片** | 时间复用 | 驱动级上下文切换（毫秒级时间片 / 非抢占内核） | 巨型内核阻塞轻量解码内核，造成不可控的队头阻塞（HoL Blocking） |
| **NVIDIA MPS** | 空间 + 时间共享 | 共享同一 CUDA 上下文与硬件队列；仅提供粗粒度 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 静态上限 | 缺乏个体 SM/TPC 隔离与执行中段抢占；长 Prefill 或训练 GEMM 迅速塞满硬件队列与 HBM 带宽，在线推理 P99 尾延迟恶化数倍至十几倍 |
| **NVIDIA MIG** | 硬件静态空间切分 | 物理切分 GPC/TPC 与 HBM 控制器（如 A100/H100 的 `1g`/`2g`/`3g`/`4g`/`7g` 拓扑） | 分区必须在无负载时静态重配（秒级开销且需清空在飞任务），空闲切片的算力与 HBM 无法动态借给突发租户 |
| **应用层权重换入换出** | 显存时间复用 | 闲置时卸载权重至 Host DRAM/SSD，请求到达时重新 H2D 加载 | 7B–70B 模型经 PCIe Gen5（实测 $50\text{–}64\text{ GB/s}$）重载耗时数百毫秒至数秒，并销毁前缀 KV Cache，直接击穿 TTFT SLO |

### 1.2 数学推导：统计复用收益、相关性惩罚与协方差推广

为定量刻画“静态切分按单模型峰值之和买单，而弹性池按聚合分位数买单”的容量剪刀差，建立如下多租户需求模型。

<div class="formula-card">

<div class="box-label">公式推导 · 静态切分 vs 弹性共享池容量界与 Bursty-Group 渐近惩罚</div>

设一张（或一组）共享 GPU 托管 $K$ 个模型/租户，模型 $i \in \{1, \dots, K\}$ 在观测窗口内的瞬时显存（KV Cache）或算力需求为随机变量 $V_i$，均值 $\mathbb{E}[V_i] = \mu_i$、标准差 $\sigma_i$。先考察同分布对称情形（$\mu_i = \mu$、$\sigma_i = \sigma$，变异系数 $\text{CV} = \sigma / \mu$，突发推理负载通常满足 $\text{CV} \ge 1$），要求系统以 $1 - \alpha$ 置信水平（例如 $99\%$ SLO 达标率，对应标准正态上分位数 $z_\alpha \approx 2.33$）不发生显存溢出或排队阻塞。

**Step 1：静态独立切分的总容量（$O(K)$ 峰值冗余）**

由于各进程被 `cudaMalloc` 或 MIG 硬件边界割裂，无法借用彼此闲置容量，每个模型必须独自配置其 $1-\alpha$ 峰值包络 $\max V_i \approx \mu + z_\alpha \sigma$：

$$C_{\text{static}} = \sum_{i=1}^{K} \max V_i = \sum_{i=1}^{K} (\mu + z_\alpha \sigma) = K\mu + K z_\alpha \sigma = \mathbb{E}\!\left[\sum_{i=1}^{K} V_i\right] + K z_\alpha \sigma$$

当 $\text{CV} = 1.5$、$z_\alpha = 2.33$ 时，$C_{\text{static}} / (K\mu) = 1 + 2.33 \times 1.5 = 4.495\times$——超过 **$77.8\%$ 的物理 HBM 长期处于“已预留但空转”的浪费状态**。

**Step 2：弹性共享池的聚合方差与容量压缩**

若 $K$ 个模型共享可动态流转物理页的弹性池，系统只需覆盖聚合随机变量 $S = \sum_{i=1}^{K} V_i$ 的 $1-\alpha$ 分位数。由期望线性性，聚合均值严格不变：$\mathbb{E}[S] = K\mu$。设任意两个不同模型的需求相关系数均为 $\rho \in [-\frac{1}{K-1}, 1]$，展开聚合方差：

$$\mathrm{Var}(S) = \sum_{i=1}^{K} \mathrm{Var}(V_i) + \sum_{i=1}^{K}\sum_{j \neq i} \mathrm{Cov}(V_i, V_j) = K\sigma^2 + K(K-1)\rho\sigma^2 = \sigma^2 \big[K + K(K-1)\rho\big]$$

由此得到相同 $1-\alpha$ SLO 下的弹性共享池容量：

$$C_{\text{shared}}(\rho) = \mathbb{E}[S] + z_\alpha \sqrt{\mathrm{Var}(S)} = K\mu + z_\alpha \sigma \sqrt{K + K(K-1)\rho}$$

**Step 3：统计复用容量节省比 $\mathcal{G}(K, \rho, \text{CV})$ 与两类极限**

将两式作比，消去公共因子 $K\mu$（利用 $\sigma/\mu = \text{CV}$）：

$$\mathcal{G}(K, \rho, \text{CV}) = \frac{C_{\text{static}}}{C_{\text{shared}}(\rho)} = \frac{K\mu(1 + z_\alpha \cdot \text{CV})}{K\mu\left(1 + z_\alpha \cdot \text{CV} \cdot \sqrt{\frac{1 + (K-1)\rho}{K}}\right)} = \frac{1 + z_\alpha \cdot \text{CV}}{1 + z_\alpha \cdot \text{CV} \cdot \sqrt{\frac{1 + (K-1)\rho}{K}}}$$

考察关键渐近行为：

1. **完全独立突发（$\rho = 0$）**：峰值缓冲项从 $O(K)$ 压缩至 $O(\sqrt{K})$。当 $K=8, \text{CV}=1.5, z_\alpha=2.33$ 时，$C_{\text{static}} = 36\mu$，而 $C_{\text{shared}}(0) = 8\mu(1 + 3.495/\sqrt{8}) \approx 17.89\mu$，容量节省比 $\mathcal{G} \approx \mathbf{2.01\times}$（直接节省超过 **$50\%$** 的 GPU 显存硬件）。
2. **Bursty-Group 正相关性惩罚（$\rho > 0$）**：当共置模型数 $K \to \infty$ 时，根号项并不趋于 $0$，而是收敛至常数 $\sqrt{\rho}$：

$$\lim_{K \to \infty} \mathcal{G}(K, \rho, \text{CV}) = \frac{1 + z_\alpha \cdot \text{CV}}{1 + z_\alpha \cdot \text{CV} \cdot \sqrt{\rho}}$$

即使仅存在 $\rho = 0.25$ 的中等相关性，$\sqrt{\rho} = 0.5$，无限多模型共置也最多只能削减一半的峰值缓冲！

**Step 4：异构协方差矩阵推广与反相关性放置准则**

对于异构模型（协方差矩阵 $\boldsymbol{\Sigma}_{ij} = \mathrm{Cov}(V_i, V_j)$），聚合标准差为 $\sqrt{\mathbf{1}^\top \boldsymbol{\Sigma} \mathbf{1}} = \sqrt{\sum_i \sigma_i^2 + 2\sum_{i < j}\rho_{ij}\sigma_i\sigma_j}$。若集群调度器主动将 **负相关（错峰，如不同时区或互补业务）** 或 **零相关** 的模型混部在同一物理节点（$\rho_{ij} \le 0$），交叉项 $2\sum_{i<j}\rho_{ij}\sigma_i\sigma_j \le 0$ 会直接抵消单模型波动，使聚合容量逼近均值下界 $\sum \mu_i$。

</div>

---

## 二、多租户 GPU OS 全景栈：LithOS × Prism 正交协同架构

单靠显存共享或单靠算力隔离，均无法构成完备的多租户 GPU 操作系统。物理 GPU 暴露两条正交的竞争资源通道：**计算与功耗平面（TPC / SM / 核心频率）** 与 **显存与虚拟地址平面（HBM 物理页 / CUDA VMM 页表）**。将必读论文 **LithOS** 与 **Prism (`kvcached`)** 叠合在单张物理 GPU 上，形成如下双平面正交协同栈：

```text
+-------------------------------------------------------------------------------+
|  多引擎租户层（零源码修改：保持 PagedAttention Block Table 与 CUDA Graph 不变）  |
|  +-----------------------------------+  +-----------------------------------+ |
|  | 租户 A：vLLM 引擎（低延迟 Decode） |  | 租户 B：SGLang 引擎（长 Prefill）  | |
|  |  eTensor 静态连续 VA: [0x1000..]  |  |  eTensor 静态连续 VA: [0x8000..]  | |
|  +-----------------+-----------------+  +-----------------+-----------------+ |
+--------------------|--------------------------------------|-------------------+
                     | CUDA VMM 控制面（异步水位触发）        | cuLaunchKernel()
                     v                                      v
+--------------------------------------+  +-------------------------------------+
| 显存虚拟化平面：Prism (kvcached)      |  | 算力 OS 平面：LithOS (Rust 拦截层)   |
| • 1 级映射：cuMemAddressReserve 连续VA|  | • TPC Scheduler & TPC Stealing      |
| • 2 级映射：2 MB 物理页按需 Map/Unmap |  | • 硬件对齐 Kernel Atomizer          |
| • 跨进程句柄流转（零 HBM 数据拷贝）    |  |   b = k · (M · w)，消除波尾量化      |
| • Chunk-Aware Best-Fit 抗钉扎碎片    |  | • Hardware Right-Sizing (-25% TPC)  |
| • 统一空间共享与时间复用（权重+KV）    |  | • Transparent Power Mgmt (-25% 能耗) |
+--------------------+-----------------+  +------------------+------------------+
                     | 硬件 GPU 页表更新                      | TPC Mask + 浅队列 Atoms
                     v                                       v
+-------------------------------------------------------------------------------+
|  NVIDIA GPU 物理微架构层（以 80 GB H100 / 多 TPC 拓扑为例）                      |
|  +--------------+ +--------------+ +--------------+        +----------------+ |
|  | TPC 0 (2 SM) | | TPC 1 (2 SM) | | ... TPC N-1  | <----> | 共享 L2 Cache  | |
|  |  租户 A 独占  | | 租户 A→B 窃取 | |  租户 B 绑定  |        | & HBM 控制器   | |
|  +--------------+ +--------------+ +--------------+        +-------+--------+ |
|  物理 HBM 2 MB Slab 池：[权重 A][权重 B][2 MB KV 物理页自由流转区 · 零拷贝重映射] |
+-------------------------------------------------------------------------------+
```

<div class="intuition-box">

<div class="box-label">系统架构核心洞察 · 为什么计算平面与显存平面必须正交叠合？</div>

1. **仅有 Prism（显存弹性 ≠ 算力隔离）**：两个引擎能够弹性共享 48 GB 空闲 HBM 而不 OOM，但一旦租户 B 发射耗时 $12\text{ ms}$ 的长上下文 Prefill 巨型内核，依然会在硬件队列、SM 调度与 HBM 带宽上把租户 A 的 Decode TPOT 拖垮。
2. **仅有 LithOS（算力隔离 ≠ 显存弹性）**：租户 A 的解码算力获得微秒级抢占保护，空闲 TPC 也能被高效窃取，但双进程启动时仍受困于 `cudaMalloc` 划死的 $24\text{ GB} + 24\text{ GB}$ 显存墙，面对非对称突发照样排队或 OOM。
3. **LithOS + Prism 协同闭环**：前者在微秒尺度管理 **TPC 掩码、原子化抢占与功耗频率**，后者在亚毫秒尺度管理 **2 MB 物理页表映射与跨进程气球回收**，共同补齐 GPU 操作系统缺失的两块底座。

</div>

---

## 三、必读论文一：LithOS——面向机器学习的细粒度 GPU 操作系统

**文献出处**：Patrick H. Coppock, Brian Zhang, Eliot H. Solomon, Vasilis Kypriotis, Leon Yang 等（Carnegie Mellon University & Meta），*LithOS: An Operating System for Efficient Machine Learning on GPUs*，SOSP 2025，[`arXiv:2504.15465`](https://arxiv.org/abs/2504.15465)。

### 3.1 透明驱动拦截架构与四大正交机制

传统学术界实现 GPU 细粒度调度往往要求修改 PyTorch 框架源码、重编译 CUDA 内核或在 PTX 字节码层面插入软件抢占检查点，工程部署门槛极高。**LithOS 完全使用 Rust 实现**，作为一个透明的用户态/驱动边界拦截层介入未修改的 ML 框架（PyTorch / TensorRT / vLLM）与闭源 NVIDIA 驱动之间，拦截 `cuLaunchKernel` 等异步计算发射 API，接管全部内核的排队、切分、硬件单元绑定与频率控制。

| 核心机制 | 解决的系统痛点 | 底层实现原语与运行机制 | 量化收益 / 关键特性 |
| :--- | :--- | :--- | :--- |
| **1. TPC 调度器与动态窃取**（TPC Scheduler & Stealing） | MIG 静态分区孤岛、MPS 粗粒度无序争抢 | 以 **单个 TPC**（每 TPC 含 2 个 SM）为基本空间屏蔽粒度，通过底层硬件 TPC 掩码（类似 `libsmctrl`）限定每次发射的物理 TPC 位图；当高优先级租户空闲时瞬时将闲置 TPC 借给后台任务（Work-Conserving），新请求到达立即回收 | 兼得接近 MIG 的空间隔离确定性与超过 MPS 的高硬件利用率 |
| **2. 透明内核原子化**（Kernel Atomizer） | 巨型内核霸占硬件队列引发的不可抢占 HoL 阻塞 | 拦截 `cuLaunchKernel(func, gridDim, ...)`，不改源码/PTX，将包含 $G$ 个 Thread Blocks 的大网格切分为若干仅含 $b \ll G$ 个块的微型子任务——**原子（Atoms）**，浅队列发射，实现执行中段动态抢占与 TPC 重分配 | 将毫秒级队头阻塞压缩至几十至百余微秒（抢占粒度细化 $>100\times$） |
| **3. 轻量级硬件右尺寸化**（Hardware Right-Sizing） | Memory-Bound 算子过配 TPC 却无加速收益 | 利用 ML 算子循环重复特性，在线监测同一 Atom 在不同 TPC 数量下的延迟缩放曲线，自动识别 HBM 带宽墙拐点并将算子收缩至最小必要 TPC 数，释放多余 TPC 给共置租户 | 仅以 **$<4\%$** 单任务性能代价，平均节省 **$25\%$（四分之一）GPU 算力容量** |
| **4. 透明功耗管理**（Transparent Power Mgmt） | 全局粗粒度 DVFS 在混部场景误判，非计算受限窗口高频空转 | 基于对所有在飞（in-flight）Atoms 实时算术强度与延迟敏感度的精确观测，动态调节运行频率与功率上限，在访存受限或轻载窗口主动降频降压 | 仅以 **$7\%$** 性能代价，平均节省 **$25\%$（四分之一）GPU 能耗** |

### 3.2 第一性原理推导：内核原子化的波尾量化、抢占界与功耗立方律

单纯把大内核切小并不等于高效抢占——若切分粒度没有对齐 GPU 物理并发波宽，将诱发灾难性的 **波尾量化浪费（Wave Quantization Tail）**。

<div class="formula-card">

<div class="box-label">公式推导 · 硬件对齐 Kernel Atomizer 的延迟-吞吐帕累托边界</div>

设某巨型内核共包含 $G$ 个独立 Thread Blocks（CTAs），当前被分配了 $M$ 个物理 TPC。受每个 SM 的寄存器文件与 Shared Memory 占用（Occupancy）约束，每个 TPC 最多并发驻留 $w$ 个 Thread Blocks。因此，单次硬件满波（Full Wave）的并发槽位数为：

$$W = M \cdot w$$

设单波执行耗时为 $t_w$，LithOS 拦截并分发单个 Atom 的固定软件/驱动发射开销为 $c_{\text{launch}}$，高优先级任务到达触发调度器重分配 TPC 掩码的控制开销为 $T_{\text{sched}}$。

**Step 1：无原子化时的最坏 HoL 阻塞时间**

整个内核一次性进入硬件队列，不可中断，其总执行时间（亦即最坏抢占等待时间）为：

$$T_{\text{kernel}}(M) = \left\lceil \frac{G}{M \cdot w} \right\rceil t_w$$

**Step 2：任意切分粒度 $b$ 下的波尾量化浪费与总耗时**

将 $G$ 个块切分为 $N_a = \lceil G / b \rceil$ 个 Atoms（前 $N_a - 1$ 个各含 $b$ 块，最后一个含残余块数 $r = G - (N_a - 1)b \in (0, b]$）。每个满载 Atom 需执行的波数为 $\lceil b / (Mw) \rceil$，若 $b$ 不是 $Mw$ 的整数倍，则每个 Atom 的最后一波都会出现空转槽位，定义 **波尾量化膨胀因子** $\eta_{\text{tail}}(b)$：

$$\eta_{\text{tail}}(b) = \frac{\left\lceil \frac{b}{M \cdot w} \right\rceil \cdot (M \cdot w)}{b} - 1 \ge 0$$

例如，若 $Mw = 256$ 而误取 $b = 257$，则 $\lceil 257/256 \rceil = 2$，每执行 1 个有效块就浪费 255 个槽位，$\eta_{\text{tail}}(257) \approx \mathbf{99.2\%}$（耗时近乎翻倍）。切分后的精确总耗时为：

$$T_{\text{total}}(b, M) = (N_a - 1)\!\left(\left\lceil \frac{b}{M \cdot w} \right\rceil t_w + c_{\text{launch}}\right) + \left(\left\lceil \frac{r}{M \cdot w} \right\rceil t_w + c_{\text{launch}}\right)$$

当 $G \gg b$ 时，近似为：

$$T_{\text{total}}(b, M) \approx \frac{G}{b}\left(\left\lceil \frac{b}{M \cdot w} \right\rceil t_w + c_{\text{launch}}\right) = T_{\text{kernel}}(M) \cdot \left(1 + \eta_{\text{tail}}(b) + \frac{c_{\text{launch}}}{\frac{b}{M\cdot w}\, t_w}\right)$$

**Step 3：硬件对齐消除波尾浪费与最优整数波数 $k$ 可行域**

令原子大小严格对齐硬件波宽的整数倍：

$$b = k \cdot (M \cdot w), \qquad k \in \mathbb{Z}^+$$

此时 $\lceil b / (Mw) \rceil = k$，波尾浪费 $\eta_{\text{tail}}(b) \equiv 0$ 彻底归零！系统仅剩两项干净的权衡指标：
1. **最坏抢占尾延迟**：高优先级任务到达时，最多等待当前正在目标 TPC 上运行的单个在飞 Atom 完工并完成掩码切换：

$$T_{\text{preempt}}(k) \le k \cdot t_w + T_{\text{sched}}$$

2. **相对吞吐损耗**：完全由 $c_{\text{launch}}$ 均摊到 $k$ 个满波时长中决定：

$$\epsilon(k) = \frac{T_{\text{total}} - T_{\text{kernel}}}{T_{\text{kernel}}} \approx \frac{c_{\text{launch}}}{k \cdot t_w}$$

给定在线推理抢占延迟预算 $\Delta_{\text{SLO}}$ 与后台吞吐损耗上限 $\epsilon_{\max}$，联立 $T_{\text{preempt}}(k) \le \Delta_{\text{SLO}}$ 与 $\epsilon(k) \le \epsilon_{\max}$，解得最优整数波数 $k$ 的双向可行域：

$$\frac{c_{\text{launch}}}{\epsilon_{\max} \cdot t_w} \;\le\; k \;\le\; \frac{\Delta_{\text{SLO}} - T_{\text{sched}}}{t_w}$$

**数值算例**：设 $t_w = 40\;\mu\text{s}$、$c_{\text{launch}} = 2\;\mu\text{s}$、$T_{\text{sched}} = 15\;\mu\text{s}$、$\epsilon_{\max} = 2.5\%$、$\Delta_{\text{SLO}} = 120\;\mu\text{s}$。代入得 $2.0 \le k \le 2.625 \implies k^* = 2$。每个 Atom 恰好打满 2 波（耗时 $80\;\mu\text{s}$），仅以 $2.5\%$ 的吞吐损耗就将 $12\text{ ms}$ 的巨型内核抢占延迟压降至 $95\;\mu\text{s}$（细化 **$126\times$**）。

</div>

<div class="formula-card">

<div class="box-label">公式推导 · Right-Sizing 带宽饱和拐点与 DVFS 功耗立方律</div>

1. **Hardware Right-Sizing 的带宽拐点模型**：
   对于算术强度为 $I$（FLOP/Byte）的算子（如小 Batch LLM Decode，见 [Lecture 01](../lec01-introduction/)），设整卡共有 $M_{\text{all}}$ 个 TPC，单 TPC 峰值算力为 $F_{\text{TPC}}$，整卡有效 HBM 带宽为 $B_{\text{HBM}}$。分配 $M$ 个 TPC 时，由 Roofline 模型可得该算子的实际吞吐上界为：

   $$P(M) = \min\!\big(M \cdot F_{\text{TPC}},\; I \cdot B_{\text{HBM}}\big)$$

   一旦 $M$ 超过饱和临界点 $M_{\text{knee}} = \left\lceil \frac{I \cdot B_{\text{HBM}}}{F_{\text{TPC}}} \right\rceil$，算子即触及 HBM 带宽天花板，继续增加 $M_{\text{all}} - M_{\text{knee}}$ 个 TPC 的边际加速比 $\partial P / \partial M = 0$。例如在 H100 上（硬件拐点 $I^*_{\text{hw}} = M_{\text{all}} F_{\text{TPC}} / B_{\text{HBM}} \approx 295\text{ FLOP/Byte}$），若某 Decode 算子算术强度 $I \approx 60\text{ FLOP/Byte}$，理论上仅需约 $60/295 \approx 20\%\text{–}35\%$ 的 TPC 即可打满 HBM 带宽，其余 $65\%\text{–}80\%$ TPC 均可被 LithOS 回收并安全分配给计算密集型共置任务（仅在片外带宽争抢边界产生 $<4\%$ 轻微性能代价，平均释放 $25\%$ GPU 容量）。

2. **Transparent Power Management 的超线性节能原理**：
   CMOS 动态功耗满足 $P_{\text{dyn}} = \alpha C V^2 f$，而数字电路最大稳定频率受供电电压约束（近似满足 $V \propto f^\gamma$，现代先进制程中 $\gamma \in [0.5, 1.0]$），故动态功耗随频率呈超线性（最高接近立方）缩放：

   $$P_{\text{dyn}}(f) \propto f^{1 + 2\gamma} \quad (\text{典型 } P_{\text{dyn}} \propto f^{2.5}\text{–}f^3)$$

   当 LithOS 观测到在飞 Atoms 处于 Memory-Bound 或轻载阶段、将核心频率温和下调 $\Delta f / f = -10\%$（对应端到端性能代价约 $7\%$）时，动态功耗缩放因子为 $(0.9)^{2.5} \approx 0.769$ 至 $(0.9)^3 = 0.729$——即以 **$7\%$ 性能代价换取约 $25\%$ 能耗节省**，完美吻合 SOSP 2025 实测结果。

</div>

### 3.3 SOSP 2025 评测数据与系统边界

在跨推理、训练与混合工作负载的大规模评测中，LithOS 取得了全面领先于 NVIDIA 原生方案与此前学术界最优方案（best SotA）的结果：

| 评测场景 / 机制 | 对比基线 | 尾延迟（Tail Latency）改善 | 聚合吞吐 / 资源与能耗收益 |
| :--- | :--- | :--- | :--- |
| **多模型推理共置**（Inference Stacking） | vs. NVIDIA MPS | **降低 $13\times$** | 显著消除排队抖动与吞吐塌陷 |
| **多模型推理共置**（Inference Stacking） | vs. Best SotA | **降低 $3\times$** | 聚合吞吐 **提升 $1.6\times$** |
| **推理-训练混合共置**（Hybrid Stacking） | vs. NVIDIA MPS | **降低 $4.7\times$** | 高优先级推理稳定满足 SLO |
| **推理-训练混合共置**（Hybrid Stacking） | vs. Best SotA | **降低 $1.18\times$** | 聚合吞吐 **提升 $1.35\times$** |
| **硬件右尺寸化**（Right-Sizing） | 自身消融对照 | 单任务性能代价 **$<4\%$** | 平均节省 **$25\%$ GPU 算力容量** |
| **透明功耗管理**（Power Management） | 自身消融对照 | 单任务性能代价 **$7\%$** | 平均节省 **$25\%$ GPU 能耗** |

**工程局限与边界分析**：
1. **跨 CTA 同步与持久化内核（Persistent Megakernels）**：Kernel Atomizer 依赖标准 CUDA 编程模型中“不同 Thread Block 之间无跨块栅栏依赖”的语义前提。对于依赖 `Cooperative Groups` 网格级同步、跨 CTA 原子自旋锁或常驻化融合内核（如 [Lecture 12](../lec12-moe-serving/) 的 FlashMoE 持久化内核），强行切分网格会导致死锁或语义错误，必须退化为非原子化或依赖内核级协作让出。
2. **与静态 CUDA Graph 的张力**：低延迟 LLM 推理引擎高度依赖 CUDA Graph 整图发射以消除 Python/CPU 调度开销。驱动边界对单次 `cuLaunchKernel` 的动态拦截与静态捕获图节点之间存在结构张力，需要图级重写或将长内核拆分为可调度子图节点。
3. **片外共享访存通道的隐性干扰**：即使 LithOS 将物理 TPC 完美隔离，不同租户仍共享 **L2 Cache 与 HBM 显存带宽控制器**。高带宽访存的 Prefill 或权重 DMA 流仍可能通过 L2 缓存驱逐与 HBM 队列拥塞轻微拖慢共置 Decode 租户。
4. **显存容量隔离缺位**：LithOS 专注计算与功耗平面，未触及多 LLM 共置下更棘手的 HBM 容量碎片与静态显存墙——这正是同讲第二篇必读论文 **Prism** 的核心靶点。

---

## 四、必读论文二：Prism (`kvcached`)——基于 CUDA VMM 的 GPU 显存气球

**文献出处**：Shan Yu, Yifan Qiao, Mingyuan Ma, Yangmin Li, Shuo Yang 等，*Prism: Cost-Efficient Multi-LLM Serving via GPU Memory Ballooning*，[`arXiv:2505.04021`](https://arxiv.org/abs/2505.04021)；开源核心驱动 **[`kvcached`](https://github.com/ovg-project/kvcached)** 已无缝集成至 vLLM 与 SGLang，并在超过 **$10{,}000+$ GPUs** 的生产推理集群中稳定运行。

### 4.1 生产追踪发现：Bursty-Group 流量与空间/时间复用的统一

Prism 对超大规模生产推理平台的真实流量分析揭示了关键的 **突发群体模式（Bursty-Group Pattern）**：并非每个模型独立随机起伏，而是若干组关联模型在同一时段成群活跃，且活跃群体随时间动态迁移；与此同时，大量必须保持在线的长尾模型平均 GPU 占空比低于 $30\%$。

面对这种动态迁移的突发群体，传统多模型共享策略陷入两难：
- **空间共享（Spatial Sharing）的静态死锁**：主流引擎（vLLM、SGLang）启动时通过 `gpu_memory_utilization` 静态圈占全部剩余显存。在 80 GB H100 上共置模型 A（16 GB 权重）与模型 B（16 GB 权重）时，剩余 48 GB 被静态切成 $24\text{ GB} + 24\text{ GB}$。一旦模型 A 突发需要 36 GB KV Cache，即便模型 B 仅用 8 GB（空置 16 GB），模型 A 仍立刻排队甚至 OOM。
- **时间复用（Temporal Sharing）的换出停顿**：若将空闲模型卸载回 Host DRAM 以腾出 HBM，不仅重载权重需耗时数百毫秒至数秒，还会彻底清空该模型的 Radix/Prefix KV Cache，重创多轮对话 TTFT。

Prism 借鉴虚拟机监控器（VMware ESXi / KVM）的 **Memory Ballooning（内存气球）** 原语，提出核心架构洞察：**弹性 GPU 显存分配可以将空间共享与时间复用统一在单一底层机制之下**——热态模型间通过气球毫秒级互借 KV 物理页（空间弹性），极端压力下休眠模型的权重物理页亦可通过同一 VMM 接口卸载与重映射（时间复用）。

### 4.2 交互模拟：对比静态 50/50 切分与 Prism GPU 显存气球

下方交互组件模拟了一张 **80 GB H100** 同卡共置模型 A（16 GB 权重）与模型 B（16 GB 权重），两者共享剩余 **48 GB KV Cache 物理池** 的运行状态。请按以下三组参数依次操作，观察临界区态跃迁：

<div data-widget="cs349d-balloon-sim"></div>

<div class="intuition-box">

<div class="box-label">交互实验操作指南 · 观察三类典型容量区态</div>

1. **区态一 · 对称安全区（调至 A = 18 GB，B = 18 GB）**：总需求 $36\text{ GB} \le 48\text{ GB}$ 且单模型均 $\le 24\text{ GB}$，静态 50/50 切分与 Prism 气球均处于安全区，但静态方案下模型 A 与 B 各白白锁定了 6 GB 无法跨界流转的冗余显存。
2. **区态二 · 非对称突发区（默认 A = 36 GB，B = 8 GB；或反拉至 A = 6 GB，B = 40 GB）**：总需求 $44\text{–}46\text{ GB} \le 48\text{ GB}$。观察 KPI 卡片变化——静态 50/50 切分立刻标红触发 **溢出排队（>24 GB）**，同时浪费另一侧 16–18 GB 闲置 HBM；而 Prism 显存气球将物理页无缝划归突发侧，**显存利用率攀升至 $92\%\text{–}96\%$ 且零排队**。
3. **区态三 · Bursty-Group 同步过载区（同时拉高 A = 30 GB，B = 30 GB）**：总需求 $60\text{ GB} > 48\text{ GB}$。此时物理 HBM 已被彻底打穿，气球无法凭空造出物理内存，系统状态切换为 **触发优雅背压**（启动准入控制、驱逐低价值前缀 KV 或跨节点路由分流）——直接印证了 Section 一推导的“强正相关 $\rho \to 1$ 吞噬统计复用增益”定理。

</div>

### 4.3 两级虚拟地址映射与 CUDA VMM 五阶段生命周期

传统观点认为，一旦推理引擎的 KV Cache 容量动态伸缩，就必须重新分配 `torch.Tensor`、重写 PagedAttention 块表索引并作废全部已捕获的 CUDA Graph。`kvcached` 借助 NVIDIA **CUDA Virtual Memory Management (VMM) Driver API**，通过 **两级虚拟地址映射** 彻底破解这一僵局：
- **第一级（Engine-Facing 静态连续 VA / `eTensor`）**：启动时向引擎暴露一个地址与形状终身不变的巨型虚拟张量 `eTensor`，彻底骗过上层 PagedAttention 索引计算、FlashAttention / FlashInfer 内核与静态捕获的 CUDA Graph；
- **第二级（Physical-Facing 2 MB 物理页按需绑定）**：底层以硬件大页粒度 $P_{\text{vmm}} = 2\text{ MB}$ 动态挂载/解绑物理 HBM 句柄，跨进程流转物理页所有权且 **零 HBM 数据拷贝**。

| 阶段 | 核心 CUDA VMM Driver API | 底层硬件与控制面动作 | 耗时与工程属性 |
| :--- | :--- | :--- | :--- |
| **1. 虚拟地址静态保留** | `cuMemAddressReserve` | 为每个共置引擎预留覆盖全卡最大可能容量的连续虚拟地址区间（VA），封装为 PyTorch **`eTensor`** 暴露给引擎 | **0 字节物理 HBM 占用**；指针基址终身不变，CUDA Graph 绝对安全 |
| **2. 物理页池分配** | `cuMemCreate` | 按硬件最小对齐粒度 $P_{\text{vmm}} = 2\text{ MB}$ 分配物理显存句柄 `CUmemGenericAllocationHandle` | 对齐 GPU 硬件大页，避免 4 KB 页表膨胀与 TLB 抖动 |
| **3. 跨进程句柄共享** | `cuMemExportToShareableHandle` / `cuMemImportFromShareableHandle` | 在同卡共置的 vLLM、SGLang 等独立进程间移交 2 MB 物理页句柄所有权 | 仅传递操作系统文件描述符/句柄元数据，**零物理数据拷贝** |
| **4. 气球放气（按需扩容）** | `cuMemMap` + `cuMemSetAccess` | 当引擎逻辑 KV 页触及未映射虚拟区间时，将空闲 2 MB 物理块挂载至目标 VA 并开启 GPU 读写权限 | 单次映射 $t_{\text{map}} \approx 80\;\mu\text{s}$；配合后台水位预映射，对解码 TPOT 开销 **$<0.03\%$** |
| **5. 气球充气（弹性回收）** | `cuMemUnmap` + `cuMemRelease` | 负载回落或相邻模型触发显存告警时，通知引擎驱逐低价值空闲块，解绑并归还整空 2 MB 物理页至全局池 | 仅修改 GPU 页表，比 PCIe 权重重载（$320\text{ ms}\text{–}2.8\text{ s}$）快 **$2\text{–}3$ 个数量级** |

### 4.4 第一性原理推导：VMM 均摊代价、换出延迟鸿沟与 2 MB 页钉扎坍塌

<div class="formula-card">

<div class="box-label">公式推导 · VMM 控制面开销、权重换出对比与 2 MB 物理页钉扎碎片</div>

**1. 单位 Token 的 VMM 均摊映射开销**

设单个 CUDA VMM 物理页大小 $P_{\text{vmm}} = 2\text{ MB} = 2{,}048\text{ KB}$，单次完整映射（句柄导入 + `cuMemMap` + `cuMemSetAccess`）耗时 $t_{\text{map}} \approx 80\;\mu\text{s}$。以标准 GQA 模型 Llama-3-8B / Qwen3-8B（$L = 32$ 层，$H_{\text{kv}} = 8$ 个 KV 头，$d_h = 128$，BF16 每元素 $b_{\text{elem}} = 2\text{ B}$）为例，单个 Token 在全部层的 KV Cache 占用为：

$$s_{\text{tok}} = 2 \cdot L \cdot H_{\text{kv}} \cdot d_h \cdot b_{\text{elem}} = 2 \times 32 \times 8 \times 128 \times 2\text{ B} = 131{,}072\text{ B} = 128\text{ KB/token}$$

- **全层聚合连续映射视图**：每个 $2\text{ MB}$ 物理页容纳的 Token 数为 $N_{\text{tok/chunk}} = \frac{2{,}048\text{ KB}}{128\text{ KB}} = 16\text{ tokens}$；
- **按层独立数组视图**：单层每 Token 占 $4\text{ KB}$，单层一个 $2\text{ MB}$ 页容纳 $512$ 个 Token（跨 $32$ 层同步扩展即映射 $32$ 个 2 MB 页 = $64\text{ MB}$，共容纳 $512$ 个 Token，平均每个 2 MB 页仍折合 $512 / 32 = 16\text{ tokens}$）。

无论采用哪种布局，均摊到每个生成 Token 上的 VMM 映射延迟均为：

$$t_{\text{vmm/tok}} = \frac{t_{\text{map}}}{N_{\text{tok/chunk}}} = \frac{80\;\mu\text{s}}{16} = 5\;\mu\text{s/token}$$

对比典型 LLM 解码单步耗时 $\text{TPOT} \approx 15\text{–}40\text{ ms}$，同步映射占比仅 $5 / 20{,}000 = \mathbf{0.025\%}$（不足 $0.03\%$）；叠加后台异步预映射水位线（Pre-mapping Watermark），关键解码路径上的额外延迟趋近于零。

**2. 对比传统模型换出/重载（Weight Swapping）的延迟鸿沟**

设模型 BF16 权重体积为 $W$，PCIe Gen5 实测有效 H2D 带宽 $B_{\text{PCIe}} \approx 50\text{ GB/s}$：

$$T_{\text{swap}} = \frac{W}{B_{\text{PCIe}}} + T_{\text{init}} \ge \begin{cases} \dfrac{16\text{ GB}}{50\text{ GB/s}} = \mathbf{320\text{ ms}} & (\text{8B 模型}) \\[10pt] \dfrac{140\text{ GB}}{50\text{ GB/s}} = \mathbf{2.8\text{ s}} & (\text{70B 模型}) \end{cases}$$

而 `kvcached` 的气球流转仅操作页表项，**零物理字节搬运**，首次增量扩展延迟保持在亚毫秒级，比权重换入快 **$2\text{–}3$ 个数量级**。

**3. 致命陷阱：2 MB 物理页钉扎碎片（Page Pinning）的指数坍塌**

CUDA VMM 的最小回收粒度为 $P_{\text{vmm}} = 2\text{ MB}$，而引擎 PagedAttention（见 [Lecture 03](../lec03-serving-engines/)）的单个逻辑 KV 页体积 $s_{\text{blk}}$ 仅 **$32\text{–}64\text{ KB}$**（单层视角）。设单个 2 MB 物理页可容纳 $M_{\text{blk}} = P_{\text{vmm}} / s_{\text{blk}}$ 个逻辑页。只要某 2 MB 物理页内 **仍有哪怕 1 个逻辑页被活跃长连接或前缀缓存钉扎（pinned）**，整个 2 MB 物理页就无法执行 `cuMemUnmap` 回收！

若引擎沿用朴素的随机或 FIFO 扁平空闲链表，在平均显存占用率为 $u \in (0, 1)$ 时，任意一个 2 MB 物理页恰好 **全部 $M_{\text{blk}}$ 个槽位均为空闲** 的概率呈指数级坍塌：

$$P_{\text{reclaimable}}^{\text{random}} = (1 - u)^{M_{\text{blk}}}$$

- 当 $M_{\text{blk}} = 32$、$u = 20\%$ 时，$P_{\text{reclaimable}} = 0.8^{32} \approx \mathbf{0.079\%}$；
- 当 $M_{\text{blk}} = 64$、$u = 15\%$ 时，$P_{\text{reclaimable}} = 0.85^{64} \approx \mathbf{0.003\%}$！

这意味着即便模型实际只使用了 $15\%$ 显存，气球驱动在随机分配下几乎一页也回收不了。

**4. 破局方案：Chunk-Aware Best-Fit 紧凑分配与片内整理的成本界**

将引擎分配器改造为 **物理块局部性紧凑分配（Chunk-Aware Best-Fit）**：新请求优先从 **已映射且剩余空槽最少（最接近满载）** 的 2 MB 物理块分配逻辑页，使活跃页高度聚集在最少数物理块内，理论整空可回收比例从 $(1-u)^{M_{\text{blk}}}$ 跃升至接近 **$1 - u$**。

对于极少数因长尾会话残存 $r$ 个活跃逻辑页（例如 $r = 1\text{–}2$）的稀疏 2 MB 块，触发轻量级 **片内 KV 整理（Intra-HBM Compaction）**：在 H100 内部 HBM 带宽 $B_{\text{HBM}} = 3.35\text{ TB/s}$ 下，搬移 $r = 2$ 个 $32\text{ KB}$ 逻辑页至其他紧凑物理块并原子更新 Block Table 的纯拷贝耗时仅为：

$$t_{\text{compact}} = \frac{2 \cdot r \cdot s_{\text{blk}}}{B_{\text{HBM}}} \approx \frac{2 \times 2 \times 32\text{ KB}}{3.35\text{ TB/s}} \approx 0.04\;\mu\text{s}$$

（叠加内核发射开销约数微秒）——以微秒级片内整理换取整整 $2\text{ MB}$ 物理 HBM 立刻 `cuMemUnmap` 释放，收益代价比极高。

</div>

### 4.5 分布式边界与工程权衡

- **张量并行（TP）跨卡气球一致性**：当共置大模型跨 4 卡或 8 卡运行 TP（见 [Lecture 02](../lec02-parallelism/)）时，各 GPU 上 KV Cache 的逻辑页索引必须保持严格同步。若 8 张卡中 7 张 `kvcached` 映射成功而第 8 张因共置的异构小模型突发而触发背压，会导致跨卡集合通信死锁。因此，TP 组内的气球扩缩容必须引入轻量级两阶段预留协议（协调器对全组检查最小共同可映射水位后再统一提交）。
- **前缀缓存驱逐 vs 准入拒绝的跨租户公平性**：当高优先级模型 A 申请新 KV 页、而模型 B 持有大量 RadixAttention 热前缀缓存（见 [Lecture 08](../lec08-sglang-guest/)）时，气球回收需要引入基于效用/重算代价的定价策略，而非盲目清空某个租户的全部热前缀。
- **为什么不用硬件 Unified Memory（`cudaMallocManaged`）？**：硬件自动缺页不仅在首次访问时触发停顿整个 Warp/SM 的高延迟缺页中断、缺乏跨进程显存配额感知，更无法与引擎的 Radix 树驱逐逻辑联动（硬件无法区分哪些 KV 页是可廉价丢弃的冷前缀、哪些是正在解码的活跃状态）。

---

## 五、选读精要：Fork in the Road 与 Serverless GPU 冷启动全景

**文献出处**：Xiaohu Chai 等（清华大学 / 蚂蚁集团 / 上海交通大学），*Fork in the Road: Reflections and Optimizations for Cold Start Latency in Production Serverless Systems*，OSDI 2025，[USENIX OSDI '25 论文页](https://www.usenix.org/conference/osdi25/presentation/chai-xiaohu)。

当托管的长尾微调模型规模达到数百至数千个，物理 HBM 总容量已无法常驻全部模型权重时，多租户 GPU 集群自然演进为 **Serverless GPU / Serverless LLM** 范式：冷门模型缩容至零（scale-to-zero），请求到达时须在数百毫秒内完成拉起与首包返回。

*Fork in the Road* 总结了蚂蚁集团生产级无服务器平台 **AFaaS** 连续运行 **18 个月以上** 的核心反思，直指学术界长期忽视的一个结构性盲区：**即便学术原型在隔离微基准中把 `fork()` 或容器快照恢复压低至 $<10\text{ ms}$，真实生产环境的端到端冷启动延迟依然高达数百毫秒至数秒**。论文解剖出三大生产级冷启动瓶颈，每一项都能精准映射至 Serverless GPU 的真实路径：

| 生产级冷启动瓶颈（AFaaS / OSDI '25） | 传统 CPU Serverless 根源与 AFaaS 解法 | Serverless GPU / LLM 对应延迟源 | Serverless GPU 协同治理栈 |
| :--- | :--- | :--- | :--- |
| **1. 控制面路径延迟**（Control Path） | 多跳 RPC、元数据查询、容器编排与节点代理通信叠加数十至数百 ms；AFaaS 设计精简 **FRI（Function Runtime Interface）** 压平控制链 | 集群 KV/模型路由选卡、GPU 设备分配、**`cuCtxCreate` 驱动上下文初始化（$100\text{–}300\text{ ms}$）**、多卡 **NCCL 通信域重建（秒级）** | **常驻预热 GPU Worker 池**：保持进程、CUDA Context 与 NCCL 通信组永活；轻量本地 RPC 仅触发 `kvcached` VMM 页表切换，控制面压至 $<5\text{ ms}$ |
| **2. 并发资源竞争延迟**（Resource Contention） | 突发扩容时海量实例同时缺页、争抢 CPU 调度、Linux 页表锁 `mmap_lock` 与磁盘 I/O，延迟随并发非线性恶化 | **Bursty-Group 同步冷启动**：$n$ 个关联模型并发经共享 **PCIe Root Complex** 与 Host DRAM 通道拉取数十 GB 权重，引发总线拥塞与页缓存锁争抢 | **反相关跨节点放置** + **分层权重缓存（Host Pinned DRAM / GPUDirect Storage / RDMA）** + **按层流水线 DMA** 与带宽整形 |
| **3. 用户代码初始化延迟**（User Code Init） | 依赖导入、运行时预热与对象构造；面临“常驻温快照占内存 vs 重跑初始化耗时间”的根本权衡 | Python/PyTorch 导入、Safetensors 反序列化与张量转置、FlashInfer/Triton JIT 编译、以及 **数秒至十余秒的 CUDA Graph 逐 Batch 捕获** | **有状态 GPU 快照（`cudaCheckpoint`）+ GPU CoW Fork** + AOT 持久化算子缓存 + **Eager 首包接管 + 后台异步 CUDA Graph 捕获** |

### 5.1 关键路径定量拆解与 `cudaCheckpoint` / GPU CoW 机制

<div class="formula-card">

<div class="box-label">公式推导 · Serverless GPU 冷启动端到端延迟分解与并发 PCIe 膨胀</div>

将 Serverless LLM 从请求抵达至首个 Token 生成的端到端冷启动延迟分解为四项串联阶段：

$$T_{\text{cold}}(n) = T_{\text{ctrl}} + T_{\text{ctx/nccl}} + T_{\text{load}}(n) + T_{\text{init}}$$

当一个 Bursty-Group 内的 $n$ 个模型（单模型权重体积 $W$）同时在同一节点触发冷启动并共享总有效带宽为 $B_{\text{PCIe}}$ 的 PCIe 根复合体时，并发带宽竞争使权重加载项线性膨胀为：

$$T_{\text{load}}(n) = \frac{n \cdot W}{B_{\text{PCIe}}} + T_{\text{lock}}(n)$$

以单卡加载 16 GB（8B BF16）权重、$B_{\text{PCIe}} = 50\text{ GB/s}$ 为例：
- **朴素冷启动（$n = 4$ 并发突发）**：$T_{\text{ctrl}} \approx 80\text{ ms}$、$T_{\text{ctx/nccl}} \approx 300\text{ ms}$、$T_{\text{load}}(4) \ge 4 \times 16 / 50 = 1{,}280\text{ ms}$、$T_{\text{init}}$（反序列化 + CUDA Graph 捕获）$\approx 4{,}000\text{ ms}$，合计 **$T_{\text{cold}} > 5.6\text{ s}$**。
- **全栈优化后**：
  1. 常驻 Worker 池令 $T_{\text{ctx/nccl}} \to 0$，精简控制面令 $T_{\text{ctrl}} \le 5\text{ ms}$；
  2. **有状态 GPU 快照（`cudaCheckpoint`）与 GPU CoW Fork**：离线预热将权重按 GPU 硬件对齐布局冻结至 Host Pinned DRAM 或共享 VMM 物理池，唤醒时对共享基座权重直接只读页表映射（仅对微调 LoRA 增量或独占激活区写时复制），彻底消除 Safetensors 反序列化与转置；
  3. **按层流水线 DMA（Layer-Pipelined Loading）**：对 $L$ 层 Transformer，加载完第 1 层权重（耗时 $W / (L \cdot B_{\text{PCIe}})$）即刻启动第 1 层 Prefill，令第 $l+1$ 层 H2D 传输与第 $l$ 层计算重叠，首包等待加载开销被压缩为 $\max\!\big(T_{\text{prefill}},\; W / B_{\text{eff}}\big)$ 甚至更低（共享基座 + LoRA 场景仅需传输数十 MB 适配器，耗时 $<5\text{ ms}$）；
  4. **Eager 首包 + 异步图捕获**：冷启动首个请求直接走 Eager Mode 抢占 TTFT，把数秒级的 CUDA Graph 多档 Batch 捕获完全移出关键路径，端到端冷启动压缩至 **数十至百余毫秒**。

</div>

<div class="intuition-box">

<div class="box-label">生产隐藏陷阱 · H2D 权重 DMA 引发的“静默解码抖动”</div>

即便同时部署了 **LithOS**（完美隔离 TPC）与 **Prism**（零碎片 VMM 映射），在 Serverless GPU 混部中仍潜伏着一个极易被忽视的硬件级干扰：当冷启动模型以 $50\text{ GB/s}$ 速率通过 DMA 向 HBM 持续灌入数十 GB 权重时，大量写流量会持续冲刷 **L2 Cache** 并争抢 **HBM 显存控制器带宽**。此时监控面板显示共置热态模型的 TPC 利用率一切正常，但其 Memory-Bound 解码阶段的有效带宽已被悄然蚕食，导致 **TPOT P99 出现“静默抖动”**。工程上必须对冷启动 H2D 权重传输实施 **带宽整形（DMA Pacing / 令牌桶限速）** 或与热态解码微步错峰调度。

</div>

---

## 六、工程实战衔接：`CS349D-MiniEngine` 多租户化改造边界

回到课程核心代码库 `upstream/miniengine/miniengine/kv_memory_pool.py`（对应 [Milestone 2](../milestone2-paged-kv/) 的分页显存池实现），检查其核心数据结构与不变式：

```python
# 摘自 upstream/miniengine/miniengine/kv_memory_pool.py
class KVMemoryPool:
    """Pre-allocated paged KV cache pool.
    Per layer we keep two tensors:
        K, V : (num_pages, page_size, num_kv_heads, head_dim)
    Page 0 is reserved as a graph-padding scratch sink.
    The cache itself never reallocates.
    """
    SCRATCH_PAGE = 0  # never handed out — graph padding writes here

    def __init__(self, num_pages, page_size, num_layers, num_kv_heads, head_dim, dtype, device):
        shape = (num_pages, page_size, num_kv_heads, head_dim)
        self.k_caches = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        self.v_caches = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        # 扁平空闲页列表（无 2 MB 物理块局部性感知）
        self._free: list[int] = list(range(1, num_pages))
```

若要求在同一张物理 GPU 上同时部署**两个独立的 `MiniEngine` 进程**（例如分别服务 Qwen3-4B 通用对话模型与定制微调代码模型），现有静态架构会立即暴露出三大冲突，对应恰好三步最小侵入式工程改造：

### 三步最小侵入式改造清单

1. **用 `kvcached` `eTensor` 替换 `torch.zeros`（解决静态 HBM 死锁，零改动注意力内核与 CUDA Graph）**：
   - 将 `KVMemoryPool.__init__` 中的 `torch.zeros(shape, ...)` 替换为由 `kvcached` 基于 `cuMemAddressReserve` 构造的虚拟连续张量 `eTensor`，逻辑形状按单卡最大容量 `max_num_pages` 静态预留。
   - **关键不变式保全**：`kv_caches` 的张量基址指针、`shape` 布局以及 `flash_attn_with_kvcache` / `slot_mapping` 寻址代码 **一行不改**，已捕获的 CUDA Graph 全部有效。
2. **永久钉扎 `chunk_id = 0` + 升级 Chunk-Aware Best-Fit 分配器（消除 2 MB 物理页钉扎碎片）**：
   - 由于 `SCRATCH_PAGE = 0` 持续接收欠满 CUDA Graph Batch 的 Padding 垃圾写入，必须将包含 Page 0 的首个 2 MB 物理块（`chunk_id = 0`）永久标记为 `PINNED` 永不 `cuMemUnmap`；同时优先把高频常驻的 System Prompt 前缀页也打包填入 `chunk_id = 0` 的剩余槽位，避免白白浪费一个 2 MB 物理页。
   - 废除扁平的 `self._free.extend(page_indices)` 队列，改为按物理块编号 `chunk_id = page_id // pages_per_chunk` 索引的 **Best-Fit 紧凑优先结构**：

```python
# Chunk-Aware Best-Fit 分配器改造骨架（配合 kvcached 2 MB 物理页回收）
class ElasticKVMemoryPool:
    SCRATCH_PAGE = 0

    def allocate_one(self) -> int:
        # 1. 优先从已映射且剩余空槽最少（最接近满载）的 2 MB 物理块中分配，保持紧凑性
        target_chunk = self._pick_most_full_mapped_chunk()
        if target_chunk is None:
            # 2. 若所有已映射块均已满，向 kvcached 申请 1 个 2 MB 物理页并 cuMemMap
            target_chunk = self._map_new_vmm_chunk()
        return self.chunk_free_lists[target_chunk].pop()

    def free(self, page_indices: list[int]) -> None:
        for pid in page_indices:
            cid = pid // self.pages_per_chunk
            self.chunk_free_lists[cid].append(pid)
            # 3. 非 PINNED（cid != 0）且整块全部空闲时，立即通知 kvcached 执行 cuMemUnmap 归还全局池
            if cid != 0 and len(self.chunk_free_lists[cid]) == self.pages_per_chunk:
                self._unmap_vmm_chunk(cid)
```

3. **透明挂载 LithOS + 协同 Radix 前缀树与 HiCache 分层卸载**：
   - **算力平面**：无需改动 `miniengine/engine.py` 或 `scheduler.py` 任何 Python 代码，直接将两个 `MiniEngine` 进程托管于 LithOS 拦截层下。即使进程 A 正在执行 [Milestone 3](../milestone3-chunked-radix/) 的 Chunked Prefill 大内核，LithOS 仍能以单 Atom 边界保护进程 B 的 Decode TPOT P99。
   - **显存压力联动**：当全局 `kvcached` 气球发出回收告警时，优先扫描 `radix_cache.py` 中引用计数为 0 的冷叶节点；并非直接丢弃，而是异步卸载至 [Milestone 4](../milestone4-advanced/) 的 **HiCache** 主机内存层（呼应 [Lecture 09](../lec09-context-management/) 分层缓存），腾空整块 2 MB HBM 物理页后即刻 `cuMemUnmap` 移交给突发进程。

---

## 七、深度推导与工程自测演练

{% details 演练 1：统计复用与 Bursty-Group 相关性对集群容量的定量冲击 %}

**题目**：某推理集群计划托管 $K = 16$ 个同规模 LLM 模型，每个模型的瞬时 KV Cache 需求均值 $\mu = 4\text{ GB}$，标准差 $\sigma = 6\text{ GB}$（即 $\text{CV} = 1.5$），SLO 要求 $99\%$ 时刻不发生显存溢出（取 $z_\alpha = 2.33$）。
1. 分别计算：**静态独立切分**、**完全独立突发（$\rho = 0$）下的 Prism 共享气球池**、以及 **Bursty-Group 强相关性（$\rho = 0.25$）下的 Prism 共享气球池** 所需的总 KV Cache 显存容量；
2. 若单台 GPU 节点仅有 $128\text{ GB}$ 可用共享 KV 池，分析为什么 $\rho = 0.25$ 会导致单机失效，并结合协方差公式给出调度器的放置优化原则。

**完整解答**：

1. **三种方案总容量定量对比**：
   - **静态独立切分**：单模型需预留 $\max V_i = \mu + z_\alpha \sigma = 4 + 2.33 \times 6 = 17.98\text{ GB}$。$16$ 个模型总需求：

   $$C_{\text{static}} = 16 \times 17.98 = \mathbf{287.68\text{ GB}}$$

   （对比聚合期望 $\mathbb{E}[\sum V_i] = 64\text{ GB}$，静态切分白白多出 $223.68\text{ GB}$ 冗余缓冲区。）
   - **完全独立突发共享池（$\rho = 0$）**：

   $$C_{\text{shared}}(0) = 16 \times 4 + 2.33 \times 6 \times \sqrt{16} = 64 + 55.92 = \mathbf{119.92\text{ GB}}$$

   相比静态切分节省率高达 $1 - 119.92 / 287.68 = \mathbf{58.3\%}$（节省比 $2.40\times$），可从容塞入单台 $128\text{ GB}$ 共享池。
   - **Bursty-Group 相关性共享池（$\rho = 0.25$）**：

   $$\sqrt{K + K(K-1)\rho} = \sqrt{16 + 16 \times 15 \times 0.25} = \sqrt{76} \approx 8.718$$

   $$C_{\text{shared}}(0.25) = 64 + 2.33 \times 6 \times 8.718 \approx 64 + 121.88 = \mathbf{185.88\text{ GB}}$$

   已超出单台 $128\text{ GB}$ 物理容量达 **$57.88\text{ GB}$**！

2. **失效根因与放置优化原则**：
   - 当 $\rho = 0.25$ 时，方差展开中的 $K(K-1)\rho\sigma^2 = 60\sigma^2$ 项是独立方差项 $K\sigma^2 = 16\sigma^2$ 的 $3.75$ 倍，使峰值缓冲从 $O(\sqrt{K})$ 退化向 $O(K)$。
   - **优化原则**：集群调度器必须基于历史流量协方差矩阵 $\boldsymbol{\Sigma}$ 实施 **反相关性混部（Anti-Correlated Placement）**，将属于同一 Bursty-Group（如同一 Agent 工作流上下游联动的 Router / Planner / Coder 模型）打散放置到不同物理节点，而在单节点内混部不同业务线或跨时区错峰模型，使单机有效相关系数 $\rho_{\text{eff}} \le 0$。

{% enddetails %}

{% details 演练 2：LithOS Kernel Atomizer 硬件对齐波宽与尾延迟权衡计算 %}

**题目**：假设某 GPU 共有 $M = 64$ 个 TPC，每个 TPC 在执行大型训练 GEMM 内核时并发驻留 $w = 4$ 个 Thread Blocks，单波耗时 $t_w = 50\;\mu\text{s}$，该内核共发射 $G = 20{,}480$ 个 Thread Blocks。LithOS 拦截后将其原子化，已知单次 Atom 发射软件开销 $c_{\text{launch}} = 3\;\mu\text{s}$，调度器抢占响应开销 $T_{\text{sched}} = 15\;\mu\text{s}$。
1. 计算无原子化时该内核引发的最坏 HoL 阻塞时间；
2. 若误设未对齐硬件波宽的原子大小 $b = 300$，计算波尾量化与发射开销共同导致的总吞吐损耗；
3. 若要求共置在线推理的最坏抢占延迟不超过 $200\;\mu\text{s}$，求最优硬件对齐原子大小 $b^*$、实际最坏抢占延迟及吞吐损耗。

**完整解答**：

1. **无原子化最坏 HoL 阻塞**：
   单满波槽位数 $M \cdot w = 64 \times 4 = 256$ 个 Thread Blocks，总波数 $20{,}480 / 256 = 80$ 波：

   $$T_{\text{kernel}} = 80 \times 50\;\mu\text{s} = \mathbf{4{,}000\;\mu\text{s}\;(4.0\text{ ms})}$$

2. **$b = 300$ 的波尾量化灾难**：
   每个满载 Atom 需执行 $\lceil 300 / 256 \rceil = 2$ 波（第 2 波仅 44 个有效块，空转浪费 212 个槽位，波尾膨胀因子 $\eta_{\text{tail}} = 512/300 - 1 = 70.7\%$！），单 Atom 耗时 $2 \times 50 + 3 = 103\;\mu\text{s}$。
   共切分为 $\lceil 20{,}480 / 300 \rceil = 69$ 个 Atoms（前 68 个各 300 块，最后 1 个残余 $20{,}480 - 68 \times 300 = 80$ 块，耗时 $1 \times 50 + 3 = 53\;\mu\text{s}$）：

   $$T_{\text{total}}(300) = 68 \times 103 + 53 = 7{,}057\;\mu\text{s}$$

   总吞吐损耗高达 **$(7{,}057 - 4{,}000) / 4{,}000 = \mathbf{76.4\%}$**！

3. **最优硬件对齐粒度 $b^*$**：
   令 $b = k \cdot (M \cdot w) = 256k$ 彻底消除波尾量化。由延迟约束 $k \cdot t_w + T_{\text{sched}} \le 200\;\mu\text{s}$：

   $$50k + 15 \le 200 \implies k \le 3.7 \implies k^* = 3,\quad b^* = 3 \times 256 = \mathbf{768\text{ Thread Blocks}}$$

   - **最坏抢占延迟**：$T_{\text{preempt}} = 3 \times 50 + 15 = \mathbf{165\;\mu\text{s}} \le 200\;\mu\text{s}$（相比 $4.0\text{ ms}$ 压缩 **$24.2\times$**）；
   - **精确总耗时与吞吐损耗**：共切分为 $\lceil 20{,}480 / 768 \rceil = 27$ 个 Atoms（前 26 个各 3 波，第 27 个残余 $20{,}480 - 26 \times 768 = 512$ 块 = 恰好 2 满波！）：

   $$T_{\text{total}}(768) = 26 \times (3 \times 50 + 3) + (2 \times 50 + 3) = 26 \times 153 + 103 = 4{,}081\;\mu\text{s}$$

   相对吞吐损耗仅 **$(4{,}081 - 4{,}000) / 4{,}000 = \mathbf{2.025\%}$**（与近似公式 $c_{\text{launch}} / (k t_w) = 3 / 150 = 2.00\%$ 高度吻合）。

{% enddetails %}

{% details 演练 3：Qwen3-4B 在 MiniEngine 中的 2 MB 物理页钉扎碎片计算与改造 %}

**题目**：在 `CS349D-MiniEngine` 中运行 Qwen3-4B（$L = 36$ 层，$H_{\text{kv}} = 8$，$d_h = 128$，BF16），设定 `page_size = 16`。若迁移至基于 `kvcached` 的按层独立 K/V 虚拟数组（CUDA VMM 物理页粒度 $P_{\text{vmm}} = 2\text{ MB}$）：
1. 计算单层 1 个 K 逻辑页的字节数，以及 1 个 2 MB 物理页容纳的逻辑页数 $M_{\text{blk}}$；
2. 若某时刻负载利用率仅 $u = 15\%$，但在长短请求交替后逻辑页均匀随机散布在所有已映射物理块中，计算整空可回收物理页的概率 $P_{\text{reclaimable}}$；
3. 给出 `KVMemoryPool` 空闲列表数据结构改造方案以及 `SCRATCH_PAGE = 0` 的映射策略。

**完整解答**：

1. **单逻辑页字节数与 $M_{\text{blk}}$**：

   $$s_{\text{blk}} = \text{page\_size} \times H_{\text{kv}} \times d_h \times 2\text{ B} = 16 \times 8 \times 128 \times 2\text{ B} = 32{,}768\text{ B} = \mathbf{32\text{ KB}}$$

   $$M_{\text{blk}} = \frac{P_{\text{vmm}}}{s_{\text{blk}}} = \frac{2{,}048\text{ KB}}{32\text{ KB}} = \mathbf{64\text{ 个逻辑页}}$$

2. **随机分配下的整页可回收概率**：

   $$P_{\text{reclaimable}} = (1 - u)^{M_{\text{blk}}} = (0.85)^{64} \approx \mathbf{3.04 \times 10^{-5}\;(0.003\%)}$$

   几乎每一个 2 MB 物理块都至少被 1 个活跃逻辑页钉扎，气球回收完全失灵。

3. **MiniEngine 协同改造方案**：
   - **Chunk-Aware Best-Fit 优先队列**：按 `chunk_id = page_id // 64` 维护物理块桶，每次 `allocate()` 优先从已映射且剩余空槽最少的物理块中分配；当全局显存压力触发回收时，对仅残余 1–2 个活跃页的稀疏块执行微秒级片内 HBM 拷贝整理（同步刷新请求 Block Table），整空后立即 `cuMemUnmap`。
   - **固定钉扎 `chunk_id = 0`**：由于 `SCRATCH_PAGE = 0` 绑定在静态 CUDA Graph 地址上，必须将 `chunk_id = 0` 设为永久 `PINNED` 永不解绑，并将全局高频常驻的 System Prompt 前缀页优先塞入 `chunk_id = 0` 的其余 63 个槽位，消除首块空间浪费。

{% enddetails %}

{% details 演练 4：500 模型 Serverless GPU 平台联合架构设计与隐藏陷阱剖析 %}

**题目**：为一家托管 500 个企业级定制微调 LLM（尺寸 7B–32B）的云厂商设计多租户 GPU 平台。流量呈典型 **Bursty-Group** 特征：任意时刻仅约 30 个模型活跃，热点每 5 分钟切换一次，要求热态模型 TPOT P99 $< 40\text{ ms}$，冷启动模型 TTFT P99 $< 800\text{ ms}$。请综合本讲三篇论文，给出显存层、算力层、冷启动路径三层协同设计，并指出最易被忽视的隐藏性能陷阱。

**完整解答**：

1. **显存层（Prism / `kvcached` 统一虚拟池）**：单台 8×H100 节点由 `kvcached` 统一虚拟化 640 GB HBM；热态模型权重与动态 KV 共享 2 MB 物理页池，温态模型权重常驻节点大容量 Host Pinned DRAM（如 2 TB）。热点切换时，气球优先驱逐空闲模型的冷前缀 KV 页（或卸载至 HiCache）并 `cuMemUnmap`，将物理页零拷贝重映射给新唤醒模型。
2. **算力层（LithOS TPC 隔离 + 原子化 + Right-Sizing）**：单卡划分低延迟 Decode 与高吞吐 Prefill 优先级队列；Kernel Atomizer 将长上下文 Prefill 内核切分为硬件对齐的微秒级 Atoms，把共置热态解码的抢占尾延迟锁在 $<100\;\mu\text{s}$，确保 TPOT P99 $< 40\text{ ms}$；Right-Sizing 自动回收访存受限 Decode 多余的 TPC，释放算力给并发 Prefill 或异步解压缩。
3. **冷启动全栈路径（AFaaS 三大瓶颈治理）**：
   - *控制面*：常驻预热 GPU Worker 进程池（CUDA Context 与 NCCL 通信域永不销毁），借助精简本地 RPC 将选卡与页表切换压至 $<5\text{ ms}$；
   - *并发竞争*：将同属一个 Bursty-Group 的关联模型跨节点反相关分散放置，并采用按层流水线 DMA（边传第 $l+1$ 层权重、边算第 $l$ 层 Prefill）削平 PCIe 带宽尖峰；
   - *用户初始化*：权重采用预对齐 GPU 布局的二进制快照（`cudaCheckpoint` / GPU CoW 共享基座 + 仅加载 LoRA 增量），首包走 Eager Mode 抢占 TTFT，后台异步增量捕获 CUDA Graph。
4. **最易被忽视的隐藏性能陷阱——DMA 写流量诱发的 L2/HBM 静默解码抖动**：即使 TPC 与虚拟显存完美隔离，冷启动模型以 $50\text{ GB/s}$ 向 HBM 持续灌入 32B 权重仍会冲刷共享 L2 Cache 并拥塞 HBM 控制器，悄然推高同卡热态 Decode 的 TPOT 尾延迟。必须对 H2D 权重加载实施 **DMA 带宽整形（Pacing）**，或将冷启动集中路由至独立预热卡/错峰窗口。

{% enddetails %}

---

<div class="takeaway">

**本讲核心工程法则（Key Takeaways）**

1. **统计复用与相关性定理**：面对低占空比突发负载，静态切分的峰值冗余随租户数呈 $O(K)$ 线性膨胀，而弹性共享池在独立突发下将其压缩至 $O(\sqrt{K})$；但生产集群存在 **Bursty-Group 相关性（$\rho > 0$）**，使压缩率受限于 $\sqrt{\rho}$，因此底层弹性机制必须与集群级 **反相关性放置** 协同发力。
2. **算力与功耗 OS 化（LithOS）**：在缺乏硬件细粒度抢占的现役 GPU 上，Rust 驱动拦截层以 **TPC 调度与窃取** 打破空间孤岛，以 **硬件对齐 Kernel Atomizer**（$b = k \cdot Mw$）零波尾浪费地将尾延迟压缩至微秒级单 Atom 边界（推理混部尾延迟降 $13\times$ vs MPS），并以 **Right-Sizing**（$<4\%$ 代价省 $25\%$ 算力）与 **功耗管理**（$7\%$ 代价省 $25\%$ 能耗）榨干硬件边际效率。
3. **显存气球统一空间与时间复用（Prism / `kvcached`）**：通过 CUDA VMM 的两级映射（静态连续 `eTensor` VA + 2 MB 物理页按需 `cuMemMap` / `cuMemUnmap`），在不修改引擎内核与 CUDA Graph 的前提下实现零拷贝显存流转；同时必须配套 **Chunk-Aware Best-Fit 分配器与片内整理**，防止 $(1-u)^{M_{\text{blk}}}$ 指数级页钉扎碎片使气球失效。
4. **Serverless GPU 冷启动全栈视角（Fork in the Road）**：当模型数突破单机 HBM 上限时，决定端到端 TTFT 的不只是快照恢复本身，更是 **控制面（CUDA Context/NCCL）**、**并发竞争（PCIe/HBM 争抢）** 与 **运行时初始化（反序列化/CUDA Graph 捕获）** 三大生产瓶颈的协同治理。

</div>

**延伸衔接导航**：回顾单卡 Roofline 与确定性准入见 [Lecture 01 导论](../lec01-introduction/)；回顾分页 KV 块表与前缀树见 [Lecture 03 推理引擎](../lec03-serving-engines/) 与 [Lecture 09 上下文分层管理](../lec09-context-management/)；回顾上一讲多模型训练-推理共置见 [Lecture 17 强化学习后训练系统](../lec17-rl-serving/)；动手改造 `KVMemoryPool` 与 HiCache 分层卸载请对照 [Milestone 2 分页 KV 池](../milestone2-paged-kv/) 与 [Milestone 4 高级特性](../milestone4-advanced/)。
