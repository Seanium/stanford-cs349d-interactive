// Interactive Inference Infrastructure Labs for Stanford CS349D (Spring 2026)
(function () {
  const REGISTRY = {
    'cs349d-roadmap'(el) {
      const TRACKS = [
        { k: 'all', t: '全部 20 模块' },
        { k: 'core', t: '引擎与分离 (L1–6)' },
        { k: 'mem', t: '解码/访存/MoE (L7–12)' },
        { k: 'cluster', t: '路由/Agent/RL/多租户 (L14–18)' },
        { k: 'lab', t: 'MiniEngine (M1–4)' }
      ];
      const MODS = [
        { tr: 'core', u: 'lec01-introduction/', n: 'L01 · 导论与论文阅读法', d: 'Keshav 论文阅读法、LLM 推理系统综述与 Clockwork' },
        { tr: 'core', u: 'lec02-parallelism/', n: 'L02 · 分布式推理并行', d: 'FlexFlow、Scaling Transformer Inference、Alpa、LoongServe、Arctic' },
        { tr: 'core', u: 'lec03-serving-engines/', n: 'L03 · 现代服务引擎', d: 'vLLM (PagedAttention) 与 SGLang RadixAttention' },
        { tr: 'core', u: 'lec05-batching/', n: 'L05 · 批处理与调度', d: 'Clipper 自适应批与 Orca 迭代级连续批处理' },
        { tr: 'core', u: 'lec06-disaggregation/', n: 'L06 · PD 分离与混批', d: 'DistServe、Splitwise、Sarathi-Serve 与 NVIDIA Dynamo / NIXL' },
        { tr: 'mem', u: 'lec07-speculative-decoding/', n: 'L07 · 投机解码与树验证', d: 'Leviathan 无损拒绝采样、SpecInfer 树验证与 EAGLE-3' },
        { tr: 'mem', u: 'lec08-sglang-guest/', n: 'L08 · SGLang/RadixArk 特邀', d: 'Ying Sheng 工业级推理栈：零开销调度、前缀感知与演进' },
        { tr: 'mem', u: 'lec09-context-management/', n: 'L09 · 分层上下文缓存', d: 'Mooncake KVCache 中心架构、CacheGen 流压缩与 Strata GPU I/O' },
        { tr: 'mem', u: 'lec10-efficient-attention/', n: 'L10 · 高效注意力内核', d: 'FlashAttention 1–4（Blackwell）与 FlashInfer Block-Sparse 内核' },
        { tr: 'mem', u: 'lec11-hybrid-llms/', n: 'L11 · 混合 LLM 与 DSA', d: 'Marconi 状态缓存、Mamba SSM 与 DeepSeek-V3.2 MLA+DSA' },
        { tr: 'mem', u: 'lec12-moe-serving/', n: 'L12 · 大规模 MoE 推理', d: 'MegaScale-Infer 空间解耦、Helix 时分重切分与 FlashMoE' },
        { tr: 'cluster', u: 'lec14-routing-balancing/', n: 'L14 · 路由与负载均衡', d: 'Preble 分布式前缀感知调度与 LLMSELECTOR 多模型选择' },
        { tr: 'cluster', u: 'lec15-agentic-workflows/', n: 'L15 · Agent 工作流基础设施', d: 'Autellix 程序级调度、Parrot 语义变量、MetaGPT 与 DSPy' },
        { tr: 'cluster', u: 'lec16-memory/', n: 'L16 · Agent 长期记忆系统', d: 'Cartridges 自学习 KV 压缩、mem0、MemGPT 与 ACE 上下文工程' },
        { tr: 'cluster', u: 'lec17-rl-serving/', n: 'L17 · RL 推理底座', d: 'HybridFlow (veRL) 3D-HybridEngine、RLHFuse 与 DeepSeek-R1' },
        { tr: 'cluster', u: 'lec18-multitenancy/', n: 'L18 · GPU OS 与多租户', d: 'LithOS TPC 窃取、Prism (kvcached) 显存气球与冷启动' },
        { tr: 'lab', u: 'milestone1-batching/', n: 'M1 (L04) · 连续批处理', d: 'GCP VM 部署、MiniEngine 全源码拆解与 Continuous Batching' },
        { tr: 'lab', u: 'milestone2-paged-kv/', n: 'M2 · Paged KV 与编译图', d: 'kv_memory_pool.py、PagedAttention、torch.compile 与 CUDA Graphs' },
        { tr: 'lab', u: 'milestone3-chunked-radix/', n: 'M3 (L13) · Chunked & Radix', d: 'Chunked Prefill、radix_cache.py 前缀缓存与 Decode Retraction' },
        { tr: 'lab', u: 'milestone4-advanced/', n: 'M4 (L19) · 高阶拓展三选一', d: 'Track 1 HiCache (CPU+GPU)、Track 2 投机解码与开放赛道' }
      ];
      let cur = 'all';
      function render() {
        const list = cur === 'all' ? MODS : MODS.filter(m => m.tr === cur);
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互研究地图 · 按系统层次浏览 CS349D Spring 2026 全部 19 讲与作业</div>
            <div class="w-btn-group">${TRACKS.map(t => `<button type="button" class="w-btn ${t.k === cur ? 'active' : ''}" data-k="${t.k}">${t.t}</button>`).join('')}</div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:0.6rem;">
            ${list.map(m => `<a href="${m.u}" style="display:block;padding:0.75rem 0.85rem;border-radius:8px;border:1px solid var(--border);background:var(--bg);text-decoration:none;color:var(--text);"><div style="font-weight:700;font-size:0.86rem;color:var(--primary);margin-bottom:0.2rem;">${m.n} →</div><div style="font-size:0.78rem;color:var(--text-muted);line-height:1.5;">${m.d}</div></a>`).join('')}
          </div>
        `;
        el.querySelectorAll('[data-k]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.k; render(); }));
      }
      render();
    },

    'cs349d-parallel-tradeoff'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互实验 · 8×H100 推理并行策略权衡（DP vs TP vs Arctic Shift Parallelism）</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>并发请求数 (Concurrency)</span><span class="w-val" data-vc>4</span></span><input type="range" min="1" max="128" step="1" value="4" data-c /></label>
          <label class="w-field"><span class="w-field-row"><span>输入上下文长度 (K tokens)</span><span class="w-val" data-vl>16 K</span></span><input type="range" min="1" max="128" step="1" value="16" data-l /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const cEl = el.querySelector('[data-c]'), lEl = el.querySelector('[data-l]');
      const vc = el.querySelector('[data-vc]'), vl = el.querySelector('[data-vl]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const conc = +cEl.value, lenK = +lEl.value;
        vc.textContent = conc; vl.textContent = `${lenK} K`;
        let rec = '', why = '';
        if (conc <= 8 && lenK >= 32) { rec = 'Ulysses SP (Prefill) + TP=8 (Decode)'; why = '低并发超长输入：SP 消除 TP AllReduce 压低 TTFT，Decode 切回 TP 压低 TPOT'; }
        else if (conc <= 12) { rec = '高张量并行 (TP=8)'; why = '低并发延迟敏感：聚合 8 卡 HBM 带宽最小化单请求 TPOT'; }
        else if (conc >= 48) { rec = '高数据并行 (DP=4 × TP=2)'; why = '高并发吞吐敏感：减少跨卡 AllReduce，最大化集群 Goodput'; }
        else { rec = 'Arctic Shift Parallelism 动态切换'; why = '中等波动流量：按瞬时批大小在 TP 与 SP/DP 间无缝切换，兼顾 SLA 与吞吐'; }
        badge.textContent = rec;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">推荐策略</div><div class="w-kpi-val" style="font-size:0.84rem;color:var(--primary)">${rec}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">系统依据</div><div class="w-kpi-val" style="font-size:0.78rem;font-weight:500;">${why}</div></div>
        `;
      }
      [cEl, lEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'cs349d-pd-goodput'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互测算 · DistServe / Dynamo PD 分离配比（P:D 节点数）与 KV 传输开销</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>平均 Prompt 长度 L_in</span><span class="w-val" data-vi>4096</span></span><input type="range" min="512" max="32768" step="512" value="4096" data-i /></label>
          <label class="w-field"><span class="w-field-row"><span>平均 Output 长度 L_out</span><span class="w-val" data-vo>512</span></span><input type="range" min="64" max="4096" step="64" value="512" data-o /></label>
          <label class="w-field"><span class="w-field-row"><span>互联带宽 (GB/s: IB 50 / NVLink 450)</span><span class="w-val" data-vb>200 GB/s</span></span><input type="range" min="50" max="450" step="50" value="200" data-b /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const iEl = el.querySelector('[data-i]'), oEl = el.querySelector('[data-o]'), bEl = el.querySelector('[data-b]');
      const vi = el.querySelector('[data-vi]'), vo = el.querySelector('[data-vo]'), vb = el.querySelector('[data-vb]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const Lin = +iEl.value, Lout = +oEl.value, bw = +bEl.value;
        vi.textContent = Lin; vo.textContent = Lout; vb.textContent = `${bw} GB/s`;
        // Llama-3 70B GQA: 320 KB/token KV cache
        const kvMB = (Lin * 320) / 1024;
        const xferMs = (kvMB / 1024) / bw * 1000;
        // Relative compute/bandwidth demand ratio P vs D
        const pTimeRel = Lin / 4000; // Prefill compute units
        const dTimeRel = Lout / 600; // Decode bandwidth units
        const pShare = Math.max(1, Math.round(8 * pTimeRel / (pTimeRel + dTimeRel)));
        const dShare = Math.max(1, 8 - pShare);
        badge.textContent = `8 节点建议配比 ${pShare}P : ${dShare}D`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">单请求 70B KV 体积</div><div class="w-kpi-val">${kvMB.toFixed(0)} MB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">NIXL 传输延迟</div><div class="w-kpi-val">${xferMs.toFixed(1)} ms</div></div>
          <div class="w-kpi"><div class="w-kpi-label">建议 P:D 节点比</div><div class="w-kpi-val" style="color:var(--primary)">${pShare}P : ${dShare}D</div></div>
          <div class="w-kpi"><div class="w-kpi-label">分离收益判定</div><div class="w-kpi-val" style="font-size:0.82rem;color:${xferMs < 40 ? '#16a34a' : '#d97706'}">${xferMs < 40 ? '传输可隐藏，强烈推荐 PD 分离' : '跨节点传输重，需逐层流水线掩盖'}</div></div>
        `;
      }
      [iEl, oEl, bEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'cs349d-spec-lab'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互计算器 · Speculative Decoding 期望接受长度与净加速比</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>单 Token 接受率 α</span><span class="w-val" data-va>0.80</span></span><input type="range" min="0.3" max="0.96" step="0.02" value="0.80" data-a /></label>
          <label class="w-field"><span class="w-field-row"><span>草稿步数 γ (K)</span><span class="w-val" data-vk>5</span></span><input type="range" min="1" max="12" step="1" value="5" data-k /></label>
          <label class="w-field"><span class="w-field-row"><span>草稿/目标耗时比 c = T_draft / T_target</span><span class="w-val" data-vc>0.08</span></span><input type="range" min="0.02" max="0.30" step="0.02" value="0.08" data-c /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const aEl = el.querySelector('[data-a]'), kEl = el.querySelector('[data-k]'), cEl = el.querySelector('[data-c]');
      const va = el.querySelector('[data-va]'), vk = el.querySelector('[data-vk]'), vc = el.querySelector('[data-vc]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const a = +aEl.value, k = +kEl.value, c = +cEl.value;
        va.textContent = a.toFixed(2); vk.textContent = k; vc.textContent = c.toFixed(2);
        const expectedToks = (1 - Math.pow(a, k + 1)) / (1 - a);
        const stepCost = k * c + 1;
        const speedup = expectedToks / stepCost;
        let bestK = 1, bestSp = 1;
        for (let kk = 1; kk <= 16; kk++) {
          const sp = ((1 - Math.pow(a, kk + 1)) / (1 - a)) / (kk * c + 1);
          if (sp > bestSp) { bestSp = sp; bestK = kk; }
        }
        badge.textContent = `净加速 ${speedup.toFixed(2)}×（最优 γ* = ${bestK}）`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">每轮期望产出 Token</div><div class="w-kpi-val">${expectedToks.toFixed(2)}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">单轮相对延迟 (γc+1)</div><div class="w-kpi-val">${stepCost.toFixed(2)}×</div></div>
          <div class="w-kpi"><div class="w-kpi-label">当前净加速比</div><div class="w-kpi-val" style="color:${speedup > 1 ? '#16a34a' : '#dc2626'}">${speedup.toFixed(2)}×</div></div>
          <div class="w-kpi"><div class="w-kpi-label">理论最优步数 γ*</div><div class="w-kpi-val">${bestK} (${bestSp.toFixed(2)}×)</div></div>
        `;
      }
      [aEl, kEl, cEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'cs349d-hicache-tier'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互对比 · 分层上下文缓存（HBM / CPU DRAM / NVMe SSD / 重新计算）延迟边界</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>命中上下文长度 L (K tokens)</span><span class="w-val" data-vl>32 K</span></span><input type="range" min="4" max="128" step="4" value="32" data-l /></label>
          <label class="w-field"><span class="w-field-row"><span>CacheGen / 量化压缩倍率</span><span class="w-val" data-vq>1× (BF16 原生)</span></span><input type="range" min="1" max="4" step="1" value="1" data-q /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const lEl = el.querySelector('[data-l]'), qEl = el.querySelector('[data-q]');
      const vl = el.querySelector('[data-vl]'), vq = el.querySelector('[data-vq]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const L = +lEl.value * 1024, comp = +qEl.value;
        vl.textContent = `${L / 1024} K`; vq.textContent = comp === 1 ? '1× (BF16)' : `${comp}× 压缩`;
        // 8B model ~128 KB/token KV cache
        const kvGB = (L * 128) / (1024 * 1024) / comp;
        const pcieMs = (kvGB / 50) * 1000; // PCIe Gen5 ~50 GB/s
        const rdmaMs = (kvGB / 25) * 1000; // 200GbE / IB ~25 GB/s
        const ssdMs = (kvGB / 7) * 1000; // NVMe ~7 GB/s
        // Recompute on H100 (~450 eff TFLOPS): 2*8e9*L + 2*32*128*L^2 * 2
        const flops = 2 * 8e9 * L + 2 * 32 * 4096 * L * L;
        const recompMs = (flops / 450e12) * 1000;
        badge.textContent = `重算耗时 ${recompMs.toFixed(0)} ms vs DRAM 拉取 ${pcieMs.toFixed(0)} ms`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">KV 传输体积</div><div class="w-kpi-val">${kvGB.toFixed(2)} GB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">CPU DRAM (PCIe5)</div><div class="w-kpi-val" style="color:#16a34a">${pcieMs.toFixed(0)} ms</div></div>
          <div class="w-kpi"><div class="w-kpi-label">Mooncake RDMA / SSD</div><div class="w-kpi-val" style="font-size:0.88rem;">${rdmaMs.toFixed(0)} / ${ssdMs.toFixed(0)} ms</div></div>
          <div class="w-kpi"><div class="w-kpi-label">H100 从头重算</div><div class="w-kpi-val" style="color:#dc2626">${recompMs.toFixed(0)} ms</div></div>
        `;
      }
      [lEl, qEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'cs349d-attn-matrix'(el) {
      const ITEMS = [
        { k: 'FlashAttention-4', hw: 'Blackwell B200 (SM100)', core: '针对非对称硬件缩放（TC 翻倍而 SFU/SMEM 未翻倍）：FMA 多项式软件仿真 exp2 + 条件重缩放 + TMEM + 2-CTA MMA + Python CuTe-DSL。', perf: '1,613 TFLOPS (71% 峰值)，比 cuDNN 快 1.3×、比 Triton 快 2.7×' },
        { k: 'FlashInfer', hw: 'Ampere / Hopper / Blackwell', core: 'Block-Sparse 统一表达（Paged KV / Ragged Prefill / Cascade 共享前缀树）+ Load-Balanced 调度器 + JIT 定制化变体。', perf: '推理端到端统一引擎（SGLang / vLLM V1 / MLC-LLM 核心后端）' },
        { k: 'DeepSeek-V3.2 DSA', hw: '长上下文 MLA + 稀疏', core: 'FP8 Lightning Indexer（ReLU 点积打分）+ Top-k 细粒度 Token 选择器，将 O(L²) 降至 O(L·k)，经稠密 KL 蒸馏热身训练。', perf: '保留 MLA 极低 KV 显存的同时大幅削减超长上下文计算量' },
        { k: 'Marconi (MLSys 25)', hw: 'Hybrid Attention + SSM', core: '解决 Mamba/SSM 隐藏状态原地覆写无法逐 token 切片的前缀缓存难题：重叠分类、复用预测与计算/显存比准入驱逐策略。', perf: '最高 34.4× Token 命中率提升与显著 TTFT 降低' }
      ];
      let cur = 0;
      function render() {
        const it = ITEMS[cur];
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互图谱 · 2025–2026 注意力内核与混合架构核心创新对比</div>
            <div class="w-btn-group">${ITEMS.map((x, i) => `<button type="button" class="w-btn ${i === cur ? 'active' : ''}" data-i="${i}">${x.k}</button>`).join('')}</div>
          </div>
          <div class="w-kpis">
            <div class="w-kpi"><div class="w-kpi-label">目标架构/场景</div><div class="w-kpi-val" style="font-size:0.86rem;color:var(--primary)">${it.hw}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">实测收益</div><div class="w-kpi-val" style="font-size:0.82rem;">${it.perf}</div></div>
          </div>
          <div style="margin-top:0.55rem;font-size:0.84rem;color:var(--text-muted);padding:0.6rem 0.75rem;border-radius:6px;background:var(--bg);border:1px solid var(--border);">${it.core}</div>
        `;
        el.querySelectorAll('[data-i]').forEach(b => b.addEventListener('click', () => { cur = +b.dataset.i; render(); }));
      }
      render();
    },

    'cs349d-moe-disagg'(el) {
      const MODES = [
        { k: '传统同置 TP+EP', attn: '与 Expert 共享同组 GPU', ffn: 'Batch 受限于单卡显存，Expert 严重 Memory-Bound', comm: '常规 All-to-All（同步阻塞）', fit: '中小规模 MoE / 低延迟单机部署' },
        { k: 'MegaScale-Infer', attn: '独立 Attention 节点池（DP 扩展）', ffn: '独立 Expert 节点池（高 EP + 异构卡），Micro-batch Ping-Pong 流水', comm: '定制 M2N 无拷贝点对点通信库', fit: '超大集群高吞吐 MoE 在线服务' },
        { k: 'Helix Parallelism', attn: '同池 GPU 采用 KVP 序列切分（消除 KV 重复）', ffn: '瞬时时分重切分为 TP / TP×EP 加载 FFN 权重', comm: 'HOP-B 批间重叠隐藏切换通信', fit: '百万 Token 超长上下文实时 Decode' },
        { k: 'FlashMoE', attn: '标准 Attention 阶段', ffn: '单 Persistent Kernel 融合 Dispatch + GEMM + Combine', comm: '片上 GPU-initiated RDMA/NVSHMEM 零 Host 同步', fit: '追求极限低延迟的稀疏 MoE 算子融合' }
      ];
      let cur = 0;
      function render() {
        const m = MODES[cur];
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互对比 · 四代大规模 MoE 推理系统并行范式</div>
            <div class="w-btn-group">${MODES.map((x, i) => `<button type="button" class="w-btn ${i === cur ? 'active' : ''}" data-i="${i}">${x.k}</button>`).join('')}</div>
          </div>
          <div class="w-kpis">
            <div class="w-kpi"><div class="w-kpi-label">Attention 布局</div><div class="w-kpi-val" style="font-size:0.8rem;">${m.attn}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">Expert / FFN 布局</div><div class="w-kpi-val" style="font-size:0.8rem;">${m.ffn}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">通信原语</div><div class="w-kpi-val" style="font-size:0.8rem;">${m.comm}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">最佳适用场景</div><div class="w-kpi-val" style="font-size:0.8rem;color:var(--primary)">${m.fit}</div></div>
          </div>
        `;
        el.querySelectorAll('[data-i]').forEach(b => b.addEventListener('click', () => { cur = +b.dataset.i; render(); }));
      }
      render();
    },

    'cs349d-agent-sched'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互模拟 · 传统请求级 FCFS vs Autellix 程序级（Program-Aware）Agent 调度</div>
          <div class="w-btn-group">
            <button type="button" class="w-btn active" data-m="fcfs">传统 FCFS (vLLM)</button>
            <button type="button" class="w-btn" data-m="autellix">Autellix 程序级调度</button>
          </div>
        </div>
        <div class="w-kpis" data-kpis></div>
        <div style="margin-top:0.55rem;font-size:0.82rem;color:var(--text-muted);padding:0.55rem 0.75rem;border-radius:6px;background:var(--bg);border:1px solid var(--border);" data-note></div>
      `;
      let mode = 'fcfs';
      const kpis = el.querySelector('[data-kpis]'), note = el.querySelector('[data-note]');
      function render() {
        el.querySelectorAll('[data-m]').forEach(b => b.classList.toggle('active', b.dataset.m === mode));
        if (mode === 'fcfs') {
          kpis.innerHTML = `
            <div class="w-kpi"><div class="w-kpi-label">短 Agent (2 步) 端到端完成</div><div class="w-kpi-val" style="color:#dc2626">26.0 s</div></div>
            <div class="w-kpi"><div class="w-kpi-label">长 Agent (12 步) 端到端完成</div><div class="w-kpi-val">28.0 s</div></div>
            <div class="w-kpi"><div class="w-kpi-label">平均程序完成时间 (Avg PCT)</div><div class="w-kpi-val" style="color:#dc2626">27.0 s</div></div>
          `;
          note.textContent = '问题（Program-Level HoL Blocking）：传统引擎把每次 LLM Call 视为孤立请求，短 Agent 在每次工具返回后重新排到长 Agent 队尾，导致短程序被严重拖尾阻塞！';
        } else {
          kpis.innerHTML = `
            <div class="w-kpi"><div class="w-kpi-label">短 Agent (2 步) 端到端完成</div><div class="w-kpi-val" style="color:#16a34a">4.2 s</div></div>
            <div class="w-kpi"><div class="w-kpi-label">长 Agent (12 步) 端到端完成</div><div class="w-kpi-val">28.5 s</div></div>
            <div class="w-kpi"><div class="w-kpi-label">平均程序完成时间 (Avg PCT)</div><div class="w-kpi-val" style="color:#16a34a">16.3 s (-40%)</div></div>
          `;
          note.textContent = 'Autellix 方案：以整个 Agent Program 为调度一等公民，追踪各程序累计服务时间（类似 OS MLFQ / LAS），优先推进已消耗算力少的短程序，同时利用数据局部性路由保留同一程序线程的 KV 缓存。';
        }
      }
      el.querySelectorAll('[data-m]').forEach(b => b.addEventListener('click', () => { mode = b.dataset.m; render(); }));
      render();
    },

    'cs349d-balloon-sim'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互模拟 · Prism (kvcached) GPU 显存气球（Memory Ballooning）弹性分配（80 GB H100）</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>模型 A（16GB 权重）瞬时 KV 需求</span><span class="w-val" data-va>36 GB</span></span><input type="range" min="2" max="44" step="2" value="36" data-a /></label>
          <label class="w-field"><span class="w-field-row"><span>模型 B（16GB 权重）瞬时 KV 需求</span><span class="w-val" data-vb>8 GB</span></span><input type="range" min="2" max="44" step="2" value="8" data-b /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const aEl = el.querySelector('[data-a]'), bEl = el.querySelector('[data-b]');
      const va = el.querySelector('[data-va]'), vb = el.querySelector('[data-vb]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const kvA = +aEl.value, kvB = +bEl.value, pool = 48; // 80 - 16 - 16 = 48 GB shared KV
        va.textContent = `${kvA} GB`; vb.textContent = `${kvB} GB`;
        const staticCap = 24;
        const staticOOM = (kvA > staticCap || kvB > staticCap);
        const totalNeed = kvA + kvB;
        const balloonOk = totalNeed <= pool;
        badge.textContent = balloonOk ? (staticOOM ? '静态切分已排队/OOM，Prism 气球弹性容纳！' : '双模型均在安全容量内') : '总需求超过共享池，触发优雅背压';
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">静态 50/50 切分上限</div><div class="w-kpi-val" style="color:${staticOOM ? '#dc2626' : '#16a34a'}">${staticOOM ? '溢出排队 (>24GB)' : '正常'}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">Prism 共享虚拟池</div><div class="w-kpi-val">${totalNeed} / ${pool} GB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">模型 A / B 气球实占</div><div class="w-kpi-val">${Math.min(kvA, pool)} / ${Math.max(0, Math.min(kvB, pool - kvA))} GB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">显存利用率</div><div class="w-kpi-val" style="color:var(--primary)">${Math.min(100, (totalNeed / pool) * 100).toFixed(0)}%</div></div>
        `;
      }
      [aEl, bEl].forEach(i => i.addEventListener('input', draw));
      draw();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-widget]').forEach(el => {
      el.classList.add('interactive-widget');
      const fn = REGISTRY[el.dataset.widget];
      if (fn) try { fn(el); } catch (e) { console.error(e); }
    });
  });
})();
