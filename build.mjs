import fs from 'node:fs';
import path from 'node:path';
import MarkdownIt from 'markdown-it';
import hljs from 'highlight.js';

const ROOT = process.cwd();
const CONTENT_DIR = path.join(ROOT, 'content');
const GUIDE_DIR = path.join(ROOT, 'content-guide');
const SRC_DIR = path.join(ROOT, 'site-src');
const OUT_DIR = path.join(ROOT, 'docs');

export const CHAPTERS = [
  { file: 'index.md',                     slug: '',                           part: 'Overview', short: '课程总览与 19 讲论文谱系',  title: 'Stanford CS349D (Spring 2026)：AI 推理基础设施（中文双版本）', subtitle: '完整涵盖 19 讲 48 篇前沿论文精研与 CS349D-MiniEngine 四大官方里程碑', group: '课程总览' },

  { file: 'lec01-introduction.md',        slug: 'lec01-introduction',         part: 'Lec 01',   short: 'L01 推理导论与论文阅读法',  title: 'Lecture 01：AI 推理基础设施导论、系统综述与 Clockwork',           subtitle: 'Keshav 论文三遍阅读法、LLM 推理系统全景分类学与确定性服务基线', group: '模块 I · 并行、引擎与批处理（L01–L06）' },
  { file: 'lec02-parallelism.md',         slug: 'lec02-parallelism',          part: 'Lec 02',   short: 'L02 分布式并行与 Arctic',   title: 'Lecture 02：分布式推理并行——FlexFlow、Scaling、Alpa 与 Arctic',   subtitle: '多维张量/流水/序列并行的延迟-吞吐帕累托前沿与负载自适应并行切换', group: '模块 I · 并行、引擎与批处理（L01–L06）' },
  { file: 'lec03-serving-engines.md',     slug: 'lec03-serving-engines',      part: 'Lec 03',   short: 'L03 PagedAttention 与引擎', title: 'Lecture 03：现代推理引擎——vLLM (PagedAttention) 与 SGLang',       subtitle: 'KV Cache 显存虚拟化分页与前端结构化生成语言 RadixAttention 协同设计', group: '模块 I · 并行、引擎与批处理（L01–L06）' },
  { file: 'lec05-batching.md',            slug: 'lec05-batching',             part: 'Lec 05',   short: 'L05 连续批处理：Orca/Clipper', title: 'Lecture 05：批处理演进——Clipper 自适应批与 Orca 迭代级调度',      subtitle: '从面向延迟界的多框架预测服务到 Selective & Iteration-Level Batching', group: '模块 I · 并行、引擎与批处理（L01–L06）' },
  { file: 'lec06-disaggregation.md',      slug: 'lec06-disaggregation',       part: 'Lec 06',   short: 'L06 PD 分离：DistServe/Dynamo',title: 'Lecture 06：Prefill-Decode 分离——DistServe、Splitwise 与 Dynamo', subtitle: 'TTFT/TPOT 解耦、Sarathi Chunked Prefill 对照与 NVIDIA NIXL 跨节点传输', group: '模块 I · 并行、引擎与批处理（L01–L06）' },

  { file: 'lec07-speculative-decoding.md',slug: 'lec07-speculative-decoding', part: 'Lec 07',   short: 'L07 投机解码与树并行验证',  title: 'Lecture 07：投机解码——无损拒绝采样、SpecInfer 树验证与 EAGLE-3',   subtitle: '用小模型 Draft + 单次目标模型批量 Verify 击穿自回归 Decode 显存墙', group: '模块 II · 解码加速、访存与混合架构（L07–L12）' },
  { file: 'lec08-sglang-guest.md',        slug: 'lec08-sglang-guest',         part: 'Lec 08',   short: 'L08 特邀报告：SGLang/RadixArk',title: 'Lecture 08（特邀报告）：SGLang 与 RadixArk 生产架构演进（Ying Sheng）', subtitle: '前缀复用调度、零开销 CPU 调度器重叠、Cache-Aware 路由与工业级演进', group: '模块 II · 解码加速、访存与混合架构（L07–L12）' },
  { file: 'lec09-context-management.md',  slug: 'lec09-context-management',   part: 'Lec 09',   short: 'L09 上下文管理：Mooncake/CacheGen', title: 'Lecture 09：长上下文缓存管理——Mooncake、CacheGen 与 Strata',    subtitle: '以 KVCache 为中心的分离式集群、网络流式压缩与 GPU 辅助分层 I/O', group: '模块 II · 解码加速、访存与混合架构（L07–L12）' },
  { file: 'lec10-efficient-attention.md', slug: 'lec10-efficient-attention',  part: 'Lec 10',   short: 'L10 高效注意力：FA1–4/FlashInfer', title: 'Lecture 10：高效注意力内核——FlashAttention 1–4 与 FlashInfer', subtitle: 'IO 感知分块 Online Softmax、Hopper/Blackwell 非对称硬件适配与 Block-Sparse 内核', group: '模块 II · 解码加速、访存与混合架构（L07–L12）' },
  { file: 'lec11-hybrid-llms.md',         slug: 'lec11-hybrid-llms',          part: 'Lec 11',   short: 'L11 混合架构与 DeepSeek DSA', title: 'Lecture 11：混合 LLM 与线性状态推理——Marconi、Mamba 与 DeepSeek-V3.2', subtitle: 'SSM/Transformer 混合前缀缓存状态不可切片难题与 MLA 细粒度稀疏注意力', group: '模块 II · 解码加速、访存与混合架构（L07–L12）' },
  { file: 'lec12-moe-serving.md',         slug: 'lec12-moe-serving',          part: 'Lec 12',   short: 'L12 大规模 MoE 推理系统',  title: 'Lecture 12：MoE 大规模推理——MegaScale-Infer、Helix 与 FlashMoE', subtitle: 'Attention/FFN 空间解耦 Ping-Pong、超长上下文时分重切分与常驻融合内核', group: '模块 II · 解码加速、访存与混合架构（L07–L12）' },

  { file: 'lec14-routing-balancing.md',   slug: 'lec14-routing-balancing',    part: 'Lec 14',   short: 'L14 前缀感知路由与负载均衡',title: 'Lecture 14：推理路由与负载均衡——Preble 与 LLMSELECTOR',           subtitle: '分布式 E2 前缀缓存感知协同调度与多模型成本-准确率路由优化', group: '模块 III · 路由、Agent 与多租户 RL（L14–L18）' },
  { file: 'lec15-agentic-workflows.md',   slug: 'lec15-agentic-workflows',    part: 'Lec 15',   short: 'L15 Agentic 工作流调度',    title: 'Lecture 15：Agent 工作流基础设施——Autellix、Parrot、MetaGPT 与 DSPy', subtitle: '把多步 Agent 程序提升为一等调度对象、消除气泡与语义变量数据流编排', group: '模块 III · 路由、Agent 与多租户 RL（L14–L18）' },
  { file: 'lec16-memory.md',              slug: 'lec16-memory',               part: 'Lec 16',   short: 'L16 Agent 记忆系统与压缩',  title: 'Lecture 16：Agent 长期记忆——Cartridges、mem0、MemGPT 与 ACE',     subtitle: '自学习上下文压缩、动态图结构记忆与虚拟上下文分页管理', group: '模块 III · 路由、Agent 与多租户 RL（L14–L18）' },
  { file: 'lec17-rl-serving.md',          slug: 'lec17-rl-serving',           part: 'Lec 17',   short: 'L17 RL 推理底座与 veRL',    title: 'Lecture 17：大规模 RL 推理——HybridFlow (veRL)、RLHFuse 与 DeepSeek-R1', subtitle: '混合控制流 / 3D-HybridEngine 权重重切分与消除长尾 Rollout 气泡', group: '模块 III · 路由、Agent 与多租户 RL（L14–L18）' },
  { file: 'lec18-multitenancy.md',        slug: 'lec18-multitenancy',         part: 'Lec 18',   short: 'L18 GPU 多租户：LithOS/Prism', title: 'Lecture 18：GPU 多租户与资源隔离——LithOS、Prism 与 Fork in the Road', subtitle: 'TPC 空间窃取微架构调度、kvcached 显存气球模型与 Serverless 冷启动', group: '模块 III · 路由、Agent 与多租户 RL（L14–L18）' },

  { file: 'milestone1-batching.md',       slug: 'milestone1-batching',        part: 'M1 · L04', short: 'M1 源码底座与连续批处理',   title: 'MiniEngine Milestone 1（含 L04 PA 课）：基础引擎源码与连续批处理', subtitle: 'GCP L4 VM 部署、`miniengine/` 全模块代码解析与 Padded Batched / Continuous Batching', group: '模块 IV · MiniEngine 四大官方实战里程碑' },
  { file: 'milestone2-paged-kv.md',       slug: 'milestone2-paged-kv',        part: 'M2',       short: 'M2 Paged KV 与 CUDA Graph', title: 'MiniEngine Milestone 2：预分配 Paged KV 池、PagedAttention 与编译加速', subtitle: '静态显存池 `kv_memory_pool.py`、Packed Varlen Prefill 与 `torch.compile` / CUDA Graphs', group: '模块 IV · MiniEngine 四大官方实战里程碑' },
  { file: 'milestone3-chunked-radix.md',  slug: 'milestone3-chunked-radix',   part: 'M3 · L13', short: 'M3 Chunked Prefill 与 Radix', title: 'MiniEngine Milestone 3（含 L13 PA 课）：分块预填充、Radix 缓存与 Retraction', subtitle: '`--prefill-chunk-size` 激活峰控、`radix_cache.py` 前缀复用及 Decode OOM 抢占恢复', group: '模块 IV · MiniEngine 四大官方实战里程碑' },
  { file: 'milestone4-advanced.md',       slug: 'milestone4-advanced',        part: 'M4 · L19', short: 'M4 高阶三选一与 L19 展示', title: 'MiniEngine Milestone 4（含 L19 展示）：HiCache、投机解码与开放赛道', subtitle: 'Track 1 GPU+CPU 分层缓存、Track 2 Qwen3-0.6B/EAGLE-3 投机解码与 Track 3 自主提案', group: '模块 IV · MiniEngine 四大官方实战里程碑' }
];

const COURSE_URL = 'https://web.stanford.edu/class/cs349d/';
const LAB_URL = 'https://github.com/stanford-mast/CS349D-miniengine';
const REPO_URL = 'https://github.com/Seanium/stanford-cs349d-interactive';

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function makeMd() {
  return new MarkdownIt({
    html: true,
    linkify: false,
    typographer: false,
    highlight(str, lang) {
      if (lang && hljs.getLanguage(lang)) {
        try { return `<pre><code class="hljs language-${lang}">${hljs.highlight(str, { language: lang, ignoreIllegals: true }).value}</code></pre>`; } catch {}
      }
      return `<pre><code class="hljs">${escapeHtml(str)}</code></pre>`;
    }
  });
}

function stripFrontmatter(mdText) {
  const m = mdText.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
  return m ? mdText.slice(m[0].length) : mdText;
}

function normalizeKramdownMath(rawText, forceInline = false) {
  return rawText.replace(/\$\$([\s\S]*?)\$\$/g, (match, inner, offset, full) => {
    const hasBlockEnv = /\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}/.test(inner);
    if (hasBlockEnv || inner.includes('\n')) return `\\[${inner}\\]`;
    if (forceInline) return `\\(${inner}\\)`;
    const lineStart = full.lastIndexOf('\n', offset - 1) + 1;
    let lineEnd = full.indexOf('\n', offset + match.length);
    if (lineEnd === -1) lineEnd = full.length;
    const before = full.slice(lineStart, offset).trim().replace(/^[>\s]+/, '');
    const after = full.slice(offset + match.length, lineEnd).trim();
    return (before === '' && after === '') ? `\\[${inner}\\]` : `\\(${inner}\\)`;
  });
}

function renderMarkdownProtected(rawMd, mdEngine) {
  const store = [];
  const hold = (text) => { const id = store.length; store.push(text); return `@@HOLD_${id}@@`; };
  let s = rawMd;
  s = s.replace(/(^|\n)(```[^\n]*\n[\s\S]*?\n```|~~~[^\n]*\n[\s\S]*?\n~~~)/g, (_, pre, block) => pre + hold(block));
  s = s.replace(/`[^`\n]+`/g, (m) => hold(m));
  s = normalizeKramdownMath(s, false);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => hold(m));
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => hold(m));
  s = s.replace(/\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}[\s\S]*?\\end\{\1\}/g, (m) => hold(m));
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => hold(m));
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => hold(m));
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  const mathPlaceholders = new Set();
  for (let i = 0; i < store.length; i++) {
    const v = store[i];
    if (v.startsWith('```') || v.startsWith('~~~') || v.startsWith('`')) s = s.replace(`@@HOLD_${i}@@`, () => v);
    else mathPlaceholders.add(i);
  }
  let html = mdEngine.render(s);
  for (const i of mathPlaceholders) html = html.replaceAll(`@@HOLD_${i}@@`, () => store[i]);
  return html;
}

function renderInlineProtected(rawText, mdEngine) {
  const store = [];
  let s = rawText;
  s = s.replace(/`[^`\n]+`/g, (m) => { const i = store.length; store.push({ t: m, code: true }); return `@@IH_${i}@@`; });
  s = normalizeKramdownMath(s, true);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  for (let i = 0; i < store.length; i++) if (store[i].code) s = s.replace(`@@IH_${i}@@`, () => store[i].t);
  let html = mdEngine.renderInline(s);
  for (let i = 0; i < store.length; i++) if (!store[i].code) html = html.replaceAll(`@@IH_${i}@@`, () => store[i].t);
  return html;
}

function slugify(text, used) {
  let base = text.replace(/<[^>]+>/g, '').toLowerCase().replace(/[^\p{L}\p{N}\s-]/gu, '').trim().replace(/\s+/g, '-') || 'sec';
  let id = base, n = 2;
  while (used.has(id)) id = `${base}-${n++}`;
  used.add(id);
  return id;
}

function processChapterContent(rawBody, assetPrefix, mdEngine) {
  const footnotes = [];
  const blockStore = [];
  const stashBlock = (html) => { const id = blockStore.length; blockStore.push(html); return `\n\n<div data-stash="${id}"></div>\n\n`; };
  let text = rawBody;

  text = text.replace(/!\[((?:[^\[\]]|\[[^\]]*\])*)\]\((\/?assets\/[^)]+)\)/g, (_, alt, p) => {
    const clean = p.replace(/^\/+/, '');
    const encoded = clean.split('/').map(seg => encodeURIComponent(decodeURIComponent(seg))).join('/');
    const capHtml = alt ? renderInlineProtected(alt, mdEngine) : '';
    return stashBlock(`<figure class="book-figure"><img src="${assetPrefix}${encoded}" alt="${escapeHtml(alt)}" loading="lazy" />${capHtml ? `<figcaption>${capHtml}</figcaption>` : ''}</figure>`);
  });

  text = text.replace(/<d-footnote>([\s\S]*?)<\/d-footnote>/g, (_, inner) => {
    const idx = footnotes.length + 1;
    const rendered = renderInlineProtected(inner.trim(), mdEngine);
    footnotes.push({ idx, html: rendered });
    return `<button type="button" class="fn-ref" id="fnref-${idx}" data-fn="${idx}">[${idx}]</button><span class="fn-inline" id="fn-inline-${idx}" hidden><strong>[注 ${idx}]</strong> ${rendered}</span>`;
  });

  function replaceBalanced(input) {
    const openRe = /<(p|h[1-6]|div)\b([^>]*?)\s+markdown=(?:"1"|'1'|1)([^>]*)>/i;
    let out = input, guard = 0;
    while (guard++ < 500) {
      const m = openRe.exec(out);
      if (!m) break;
      const tag = m[1].toLowerCase(), attrs = m[2] + m[3], startIdx = m.index, contentStart = startIdx + m[0].length;
      const tagTokenRe = new RegExp(`<(\\/?)${tag}\\b[^>]*>`, 'gi');
      tagTokenRe.lastIndex = contentStart;
      let depth = 1, endTagStart = -1, endTagEnd = -1, tm;
      while ((tm = tagTokenRe.exec(out)) !== null) {
        if (tm[1] === '/') { depth--; if (depth === 0) { endTagStart = tm.index; endTagEnd = tm.index + tm[0].length; break; } }
        else if (!tm[0].endsWith('/>')) depth++;
      }
      if (endTagStart === -1) break;
      const rawInner = replaceBalanced(out.slice(contentStart, endTagStart));
      let renderedInner = tag === 'div' ? renderMarkdownProtected(rawInner.trim(), mdEngine) : renderInlineProtected(rawInner.trim(), mdEngine);
      for (let i = 0; i < blockStore.length; i++) renderedInner = renderedInner.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
      out = out.slice(0, startIdx) + stashBlock(`<${tag}${attrs}>${renderedInner}</${tag}>`) + out.slice(endTagEnd);
    }
    return out;
  }
  text = replaceBalanced(text);

  text = text.replace(/\{%\s*details\s+([\s\S]*?)%\}([\s\S]*?)\{%\s*enddetails\s*%\}/g, (_, summary, body) => {
    let innerHtml = renderMarkdownProtected(body.trim(), mdEngine);
    for (let i = 0; i < blockStore.length; i++) innerHtml = innerHtml.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
    const sumHtml = renderInlineProtected(summary.trim(), mdEngine);
    return stashBlock(`<details class="problem-details"><summary>${sumHtml}</summary><div class="details-body">${innerHtml}</div></details>`);
  });

  let html = renderMarkdownProtected(text, mdEngine);
  for (let i = 0; i < blockStore.length; i++) html = html.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
  html = html.replace(/<table>([\s\S]*?)<\/table>/g, '<div class="table-wrap"><table>$1</table></div>');

  const toc = [], usedIds = new Set();
  html = html.replace(/<(h[23])>([\s\S]*?)<\/\1>/g, (_, tag, inner) => {
    let customId = null;
    let cleanInner = inner.replace(/\s*\{#([a-zA-Z0-9_-]+)\}\s*$/, (__, id) => { customId = id; return ''; });
    const id = customId || slugify(cleanInner, usedIds);
    usedIds.add(id);
    toc.push({ tag, id, text: cleanInner.replace(/<[^>]+>/g, '').trim() });
    return `<${tag} id="${id}">${cleanInner}</${tag}>`;
  });

  return { html, toc, footnotes };
}

function buildSidebar(currentSlug, editionPrefix) {
  const groups = [], gMap = new Map();
  for (const ch of CHAPTERS) {
    if (!gMap.has(ch.group)) { const arr = []; gMap.set(ch.group, arr); groups.push({ name: ch.group, items: arr }); }
    gMap.get(ch.group).push(ch);
  }
  return groups.map(g => {
    const links = g.items.map(ch => {
      const href = ch.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${ch.slug}/`;
      return `<a class="nav-link${ch.slug === currentSlug ? ' active' : ''}" href="${href}"><span class="nav-part">${ch.part}</span><span>${ch.short}</span></a>`;
    }).join('\n');
    return `<div class="sidebar-group-title">${g.name}</div>\n${links}`;
  }).join('\n');
}

function buildPageHtml(ch, idx, rendered, edition) {
  const isRoot = ch.slug === '';
  const isGuide = edition === 'guide';
  const editionPrefix = isRoot ? './' : '../';
  const assetPrefix = isGuide ? (isRoot ? '../' : '../../') : (isRoot ? './' : '../');
  const prev = idx > 0 ? CHAPTERS[idx - 1] : null;
  const next = idx < CHAPTERS.length - 1 ? CHAPTERS[idx + 1] : null;
  const prevHref = prev ? (prev.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${prev.slug}/`) : null;
  const nextHref = next ? `${editionPrefix}${next.slug}/` : null;
  const fullHref = isGuide ? (isRoot ? '../index.html' : `../../${ch.slug}/`) : (isRoot ? './index.html' : './');
  const guideHref = isGuide ? (isRoot ? './index.html' : './') : (isRoot ? './guide/' : `../guide/${ch.slug}/`);
  const tocHtml = rendered.toc.length
    ? `<aside class="toc-sidebar" aria-label="本页目录"><div class="toc-title">本页目录</div><ul class="toc-list">${rendered.toc.map(t => `<li class="toc-${t.tag}"><a href="#${t.id}">${escapeHtml(t.text)}</a></li>`).join('')}</ul></aside>`
    : `<aside class="toc-sidebar"></aside>`;
  const footnotesHtml = rendered.footnotes.length
    ? `<section class="endnotes-section" id="footnotes"><h2>本节注释</h2><ol>${rendered.footnotes.map(f => `<li id="fn-${f.idx}">${f.html} <a class="fn-back" href="#fnref-${f.idx}">↩ 返回正文</a></li>`).join('')}</ol></section>`
    : '';

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(ch.title)} · ${isGuide ? '交互精学版' : '完整精译版'} · Stanford CS349D</title>
  <meta name="description" content="${escapeHtml(ch.subtitle)}" />
  <link rel="stylesheet" href="${assetPrefix}assets/styles.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/highlight.js@11.10.0/styles/github-dark.min.css" />
  <script>
    window.MathJax = {
      tex: { inlineMath: [['$', '$'], ['\\\\(', '\\\\)']], displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']], processEscapes: true, tags: 'ams' },
      options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }
    };
  </script>
  <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head>
<body>
  <div class="progress-bar" id="readProgress"></div>
  <header class="site-header">
    <div class="header-left">
      <button type="button" class="menu-btn" id="menuToggle" aria-label="打开章节目录">☰</button>
      <a class="brand" href="${editionPrefix}index.html">CS349D · AI 推理基础设施<span>${isGuide ? '交互精学版' : '完整精译版'}</span></a>
    </div>
    <div class="header-right">
      <nav class="version-switch" aria-label="切换阅读版本">
        <a href="${guideHref}" class="${isGuide ? 'active' : ''}">交互精学版</a>
        <a href="${fullHref}" class="${!isGuide ? 'active' : ''}">完整精译版</a>
      </nav>
      <a class="icon-btn" href="${COURSE_URL}" target="_blank" rel="noopener">课程官网 ↗</a>
      <a class="icon-btn" href="${LAB_URL}" target="_blank" rel="noopener">MiniEngine ↗</a>
      <a class="icon-btn" href="${REPO_URL}" target="_blank" rel="noopener" aria-label="GitHub 仓库" title="查看 GitHub 仓库">
        <svg viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
      </a>
      <button type="button" class="icon-btn" id="themeToggle">☾ 深色</button>
    </div>
  </header>
  <div class="sidebar-backdrop" id="sidebarBackdrop" hidden></div>
  <div class="page-shell">
    <aside class="sidebar" id="sidebarNav" aria-label="全书章节导航">${buildSidebar(ch.slug, editionPrefix)}</aside>
    <main class="article-wrap">
      <header class="chapter-header">
        <div class="chapter-kicker">${escapeHtml(ch.part)} · ${isGuide ? '交互精学版' : '完整精译版'} · Stanford CS349D</div>
        <h1 class="chapter-title">${escapeHtml(ch.title)}</h1>
        <p class="chapter-subtitle">${escapeHtml(ch.subtitle)}</p>
        <div class="chapter-meta">
          <span>原课：<a href="${COURSE_URL}" target="_blank" rel="noopener">Stanford CS349D ↗</a></span>
          <span>·</span>
          <span>实验：<a href="${LAB_URL}" target="_blank" rel="noopener">CS349D-miniengine ↗</a></span>
          <span>·</span>
          <a href="${isGuide ? fullHref : guideHref}">${isGuide ? '切换至完整精译版 →' : '切换至交互精学版 →'}</a>
        </div>
      </header>
      <article class="prose">${rendered.html}</article>
      ${footnotesHtml}
      <nav class="chapter-pager" aria-label="章节导航">
        ${prev ? `<a class="pager-card prev" href="${prevHref}"><span class="pager-dir">← 上一章 (${escapeHtml(prev.part)})</span><span class="pager-title">${escapeHtml(prev.short)}</span></a>` : '<div></div>'}
        ${next ? `<a class="pager-card next" href="${nextHref}"><span class="pager-dir">下一章 (${escapeHtml(next.part)}) →</span><span class="pager-title">${escapeHtml(next.short)}</span></a>` : '<div></div>'}
      </nav>
    </main>
    ${tocHtml}
  </div>
  <div class="lightbox" id="imgLightbox" hidden><img id="lightboxImg" src="" alt="" /></div>
  <script src="${assetPrefix}assets/app.js"></script>
  ${isGuide ? `<script src="${assetPrefix}assets/widgets.js"></script>` : ''}
</body>
</html>`;
}

function pruneStaleDirs(dir, validNames, preserve = new Set()) {
  if (!fs.existsSync(dir)) return;
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    if (!ent.isDirectory() || preserve.has(ent.name)) continue;
    if (!validNames.has(ent.name)) fs.rmSync(path.join(dir, ent.name), { recursive: true, force: true });
  }
}

function build() {
  const validSlugs = new Set(CHAPTERS.filter(c => c.slug).map(c => c.slug));
  pruneStaleDirs(OUT_DIR, validSlugs, new Set(['assets', 'guide']));
  pruneStaleDirs(path.join(OUT_DIR, 'guide'), validSlugs, new Set(['assets']));
  fs.mkdirSync(path.join(OUT_DIR, 'assets'), { recursive: true });
  fs.copyFileSync(path.join(SRC_DIR, 'styles.css'), path.join(OUT_DIR, 'assets', 'styles.css'));
  fs.copyFileSync(path.join(SRC_DIR, 'app.js'), path.join(OUT_DIR, 'assets', 'app.js'));
  fs.copyFileSync(path.join(SRC_DIR, 'widgets.js'), path.join(OUT_DIR, 'assets', 'widgets.js'));
  fs.writeFileSync(path.join(OUT_DIR, '.nojekyll'), '');

  const mdEngine = makeMd();
  let fullCount = 0, guideCount = 0;

  for (let i = 0; i < CHAPTERS.length; i++) {
    const ch = CHAPTERS[i];
    const fullPath = path.join(CONTENT_DIR, ch.file);
    if (fs.existsSync(fullPath)) {
      const raw = stripFrontmatter(fs.readFileSync(fullPath, 'utf8'));
      const assetPrefix = ch.slug === '' ? './' : '../';
      const rendered = processChapterContent(raw, assetPrefix, mdEngine);
      const outDir = ch.slug === '' ? OUT_DIR : path.join(OUT_DIR, ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, 'full'));
      fullCount++;
    }
    const guidePath = path.join(GUIDE_DIR, ch.file);
    if (fs.existsSync(guidePath)) {
      const raw = stripFrontmatter(fs.readFileSync(guidePath, 'utf8'));
      const assetPrefix = ch.slug === '' ? '../' : '../../';
      const rendered = processChapterContent(raw, assetPrefix, mdEngine);
      const outDir = ch.slug === '' ? path.join(OUT_DIR, 'guide') : path.join(OUT_DIR, 'guide', ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, 'guide'));
      guideCount++;
    }
  }
  console.log(`\nBuilt Full: ${fullCount}/${CHAPTERS.length} | Guide: ${guideCount}/${CHAPTERS.length}`);
}

build();
