import fs from 'node:fs';
import path from 'node:path';
import MarkdownIt from 'markdown-it';
import hljs from 'highlight.js';

const ROOT = process.cwd();
const CONTENT_DIR = path.join(ROOT, 'content');
const SRC_DIR = path.join(ROOT, 'site-src');
const OUT_DIR = path.join(ROOT, 'docs');

export const CHAPTERS = [
  { file: 'index.md',                   slug: '',                           part: 'Part 0',  short: '课程全景与 19 讲论文谱系', title: 'Stanford CS349D (Spring 2026)：AI 推理基础设施',         subtitle: '完整整合 19 讲 48 篇前沿论文调研与 CS349D-MiniEngine 四大实战里程碑', group: '总览与基础引擎' },
  { file: 'parallelism-engines.md',     slug: 'parallelism-engines',        part: 'Part 1',  short: '推理并行与核心引擎 (L2–3)', title: 'L2–L3 & L8：推理并行策略与现代服务引擎架构',             subtitle: 'FlexFlow、Scaling Inference、LoongServe、Arctic Shift、PagedAttention 与 SGLang', group: '总览与基础引擎' },
  { file: 'batching-disaggregation.md', slug: 'batching-disaggregation',    part: 'Part 2',  short: '批处理与 PD 分离 (L5–6)',   title: 'L5–L6：批处理调度演进与 Prefill-Decode 分离架构',        subtitle: 'Clipper、Orca、Sarathi-Serve、Splitwise、DistServe 与 NVIDIA Dynamo / NIXL',    group: '调度与解码加速' },
  { file: 'speculative-decoding.md',    slug: 'speculative-decoding',       part: 'Part 3',  short: '投机解码与树状验证 (L7)',   title: 'L7：投机解码（Speculative Decoding）与树状并行验证',     subtitle: '无损拒绝采样定理、SpecInfer 树注意力与 EAGLE-3 轻量草稿头',                      group: '调度与解码加速' },
  { file: 'context-kv-caching.md',      slug: 'context-kv-caching',         part: 'Part 4',  short: '分层上下文缓存 (L9)',       title: 'L9：长上下文 KV 管理、分层缓存与流式压缩',               subtitle: 'Mooncake 以 KV 为中心的分离架构、CacheGen 压缩流传输与 Strata GPU 辅助 I/O',      group: '显存与算子前沿' },
  { file: 'efficient-attention-hybrid.md', slug: 'efficient-attention-hybrid', part: 'Part 5', short: '高效注意力与混合模型 (L10–11)', title: 'L10–L11：高效注意力内核（FA1–4/FlashInfer）与混合 LLM', subtitle: 'Blackwell FA4 非对称缩放、Marconi 混合前缀缓存、DeepSeek-V3.2 DSA 与 Mamba',      group: '显存与算子前沿' },
  { file: 'moe-serving.md',             slug: 'moe-serving',                part: 'Part 6',  short: '大规模 MoE 推理 (L12)',     title: 'L12：混合专家（MoE）大规模分布式推理系统',               subtitle: 'MegaScale-Infer 分离式 EP、Helix 时分重切分与 FlashMoE 单核融合通信',           group: '显存与算子前沿' },
  { file: 'routing-agentic-workflows.md', slug: 'routing-agentic-workflows', part: 'Part 7', short: '路由与 Agentic 调度 (L14–15)', title: 'L14–L15：集群路由、模型选择与 Agentic 工作流调度',     subtitle: 'Preble 前缀路由、LLMSELECTOR 复合系统、Autellix 代理程序调度与 Parrot 语义变量', group: '集群、Agent 与多租户' },
  { file: 'agent-memory-rl-serving.md', slug: 'agent-memory-rl-serving',    part: 'Part 8',  short: '记忆系统与 RL 推理 (L16–17)', title: 'L16–L17：Agent 长期记忆与 RL 后训练推理基础设施',       subtitle: 'Cartridges 自学习 KV 压缩、Mem0/MemGPT、HybridFlow (veRL) 与 RLHFuse',         group: '集群、Agent 与多租户' },
  { file: 'gpu-multitenancy.md',        slug: 'gpu-multitenancy',           part: 'Part 9',  short: 'GPU OS 与多租户 (L18)',     title: 'L18：GPU 操作系统、显存气球与多租户弹性服务',            subtitle: 'LithOS TPC 窃取与核原子化、Prism GPU 显存气球（kvcached）与冷启动剖析',          group: '集群、Agent 与多租户' },
  { file: 'miniengine-labs.md',         slug: 'miniengine-labs',            part: 'Part 10', short: 'MiniEngine 四大作业全解',   title: 'Coursework：CS349D-MiniEngine 源码精读与四大里程碑实战', subtitle: '全量解剖 miniengine/ 9 大模块及 M1 批处理 → M2 分页 → M3 Radix/分块 → M4 HiCache/投机', group: '工程实战作业' }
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

  text = text.replace(/!\[([^\]]*)\]\((\/?assets\/[^)]+)\)/g, (_, alt, p) => {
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
    const openRe = /<(p|h[1-6]|div)\s+markdown=(?:"1"|'1'|1)([^>]*)>/i;
    let out = input, guard = 0;
    while (guard++ < 500) {
      const m = openRe.exec(out);
      if (!m) break;
      const tag = m[1].toLowerCase(), attrs = m[2], startIdx = m.index, contentStart = startIdx + m[0].length;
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

function buildSidebar(currentSlug, prefix) {
  const groups = [], gMap = new Map();
  for (const ch of CHAPTERS) {
    if (!gMap.has(ch.group)) { const arr = []; gMap.set(ch.group, arr); groups.push({ name: ch.group, items: arr }); }
    gMap.get(ch.group).push(ch);
  }
  return groups.map(g => {
    const links = g.items.map(ch => {
      const href = ch.slug === '' ? `${prefix}index.html` : `${prefix}${ch.slug}/`;
      return `<a class="nav-link${ch.slug === currentSlug ? ' active' : ''}" href="${href}"><span class="nav-part">${ch.part.replace('Part ', 'P')}</span><span>${ch.short}</span></a>`;
    }).join('\n');
    return `<div class="sidebar-group-title">${g.name}</div>\n${links}`;
  }).join('\n');
}

function buildPageHtml(ch, idx, rendered) {
  const isRoot = ch.slug === '';
  const prefix = isRoot ? './' : '../';
  const prev = idx > 0 ? CHAPTERS[idx - 1] : null;
  const next = idx < CHAPTERS.length - 1 ? CHAPTERS[idx + 1] : null;
  const prevHref = prev ? (prev.slug === '' ? `${prefix}index.html` : `${prefix}${prev.slug}/`) : null;
  const nextHref = next ? `${prefix}${next.slug}/` : null;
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
  <title>${escapeHtml(ch.title)} · 交互精学版 · Stanford CS349D</title>
  <meta name="description" content="${escapeHtml(ch.subtitle)}" />
  <link rel="stylesheet" href="${prefix}assets/styles.css" />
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
      <a class="brand" href="${prefix}index.html">CS349D · AI 推理基础设施<span>交互精学版</span></a>
    </div>
    <div class="header-right">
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
    <aside class="sidebar" id="sidebarNav" aria-label="全书章节导航">${buildSidebar(ch.slug, prefix)}</aside>
    <main class="article-wrap">
      <header class="chapter-header">
        <div class="chapter-kicker">${escapeHtml(ch.part)} · Stanford CS349D (Spring 2026)</div>
        <h1 class="chapter-title">${escapeHtml(ch.title)}</h1>
        <p class="chapter-subtitle">${escapeHtml(ch.subtitle)}</p>
        <div class="chapter-meta">
          <span>原课程：<a href="${COURSE_URL}" target="_blank" rel="noopener">Stanford CS349D (Christos Kozyrakis) ↗</a></span>
          <span>·</span>
          <span>作业仓库：<a href="${LAB_URL}" target="_blank" rel="noopener">CS349D-miniengine ↗</a></span>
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
  <script src="${prefix}assets/app.js"></script>
  <script src="${prefix}assets/widgets.js"></script>
</body>
</html>`;
}

function build() {
  fs.mkdirSync(path.join(OUT_DIR, 'assets'), { recursive: true });
  fs.copyFileSync(path.join(SRC_DIR, 'styles.css'), path.join(OUT_DIR, 'assets', 'styles.css'));
  fs.copyFileSync(path.join(SRC_DIR, 'app.js'), path.join(OUT_DIR, 'assets', 'app.js'));
  fs.copyFileSync(path.join(SRC_DIR, 'widgets.js'), path.join(OUT_DIR, 'assets', 'widgets.js'));
  fs.writeFileSync(path.join(OUT_DIR, '.nojekyll'), '');

  const mdEngine = makeMd();
  let count = 0;
  for (let i = 0; i < CHAPTERS.length; i++) {
    const ch = CHAPTERS[i];
    const srcPath = path.join(CONTENT_DIR, ch.file);
    if (!fs.existsSync(srcPath)) continue;
    const raw = stripFrontmatter(fs.readFileSync(srcPath, 'utf8'));
    const prefix = ch.slug === '' ? './' : '../';
    const rendered = processChapterContent(raw, prefix, mdEngine);
    const outDir = ch.slug === '' ? OUT_DIR : path.join(OUT_DIR, ch.slug);
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered));
    count++;
    console.log(`[GUIDE] ${ch.part.padEnd(7)} -> ${path.relative(ROOT, path.join(outDir, 'index.html'))}`);
  }
  console.log(`\nBuilt ${count}/${CHAPTERS.length} chapters.`);
}

build();
