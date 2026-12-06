// GlassBox GPT — UI. Talks to the trainer worker and renders the live glass-box views.
import { DATASETS, PRESETS } from './datasets.js';
import { encodeBrain, decodeBrain } from './checkpoint.js';

const $ = (s) => document.querySelector(s);
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const fmt = (n) => n >= 1e9 ? (n / 1e9).toFixed(2) + 'B' : n >= 1e6 ? (n / 1e6).toFixed(2) + 'M' : n >= 1e3 ? (n / 1e3).toFixed(1) + 'k' : String(Math.round(n));

// ------------------------------------------------------------------ i18n
const I18N = {
  en: {},
  zh: {
    tagline: '一个真正的 Transformer，在你的浏览器里从零开始训练。没有任何黑箱。',
    data: '数据', model: '模型', threads: '线程', train: '训练', pause: '暂停', resetTitle: '重新初始化权重',
    export: '下载大脑 (.gbx)', import: '加载大脑…', demoShakespeare: '加载预训练：莎士比亚', demoAddition: '加载预训练：两位数加法', aboutBtn: '这是什么？',
    demoTang: '加载预训练：全唐诗', benchBtn: '⚡ 算力跑分对比', benchTitle: '算力跑分对比', close: '关闭',
    benchDetails: 'Tiny · 每批 16 条序列，每条 64 个词元，词表大小为 65。每个引擎先预热 2 步，再计时训练 6 步。',
    benchWait: '等待当前操作完成…', benchActive: '正在测试 {engine}…', benchDone: '测试完成。倍速以纯 JS 为基准。',
    benchRate: '词元/秒', benchMs: '毫秒/步',
    promptAria: '文本续写提示词', probeAria: 'X 光探针文本（按回车或点击编辑）', loadingDemo: '正在加载预训练大脑…', loadFail: '加载失败：{e}',
    step: '步数', loss: '损失', val: '未见文本损失', ppl: '困惑度', speed: '词元 / 秒', seen: '已学词元', params: '参数量', dsinfo: '数据集',
    lossTitle: '学习曲线', lossHint: '训练批次上的交叉熵（青色）以及它从未见过的文本上的交叉熵（粉色）。虚线 = 瞎猜的水平。',
    dreamTitle: '它在做梦', dreamHint: '网络此刻自由生成的文本，每隔几秒刷新一次。',
    embTitle: '嵌入星系', embHint: '每个字符学到的向量，用 PCA 投影到二维。作用相似的字符会彼此靠拢：元音、数字、大写、标点……',
    attTitle: '实时注意力', attHint: '把鼠标移到某个字符上：弧线显示每个注意力头为了预测下一个字符，从前面哪些字符读取信息。点击缩略图可单独查看某个头。',
    xrayTitle: 'X 光：一个预测是如何形成的', xrayHint: '点击文本可以编辑。每个字符按模型看到它时的“惊讶程度”着色（越红越意外）。悬停某个字符，查看它原本猜的是什么，以及这个猜测如何在一层层网络中逐渐成形（logit lens）。',
    nextChar: '对这个字符的猜测', lensTitle: 'Logit lens —— 每一层的猜测',
    timeTitle: '延时摄影', timeHint: '在里程碑时刻冻结的样本。从上往下读，看语言如何浮现。',
    accTitle: '它能算出从没见过的加法吗？', accHint: '在 60 道从未训练过的加法题上的完全正确率（贪心解码）。没有人告诉过它“+”是什么意思。',
    talkTitle: '和它对话', temp: '温度', continue: '续写',
    neuronTitle: '神经元图谱', neuronHint: '在 X 光文本上最活跃的 MLP 神经元。每一行高亮让某个神经元兴奋的字符。很多神经元会自发变成探测器：空格、行首、元音、数字、进位……',
    footer: '手写反向传播（经梯度检验）· 零依赖 · 使用本机 CPU 或 GPU 训练',
    engine: '算力', auto: '自动', checking: '检测中', pureJS: '纯 JS', unavailable: '不支持',
    fallback: '已切换至 {backend}（{reason}）',
    customTitle: '用你自己的文本训练', cancel: '取消', useText: '使用这段文本',
    layer: '第 {n} 层', embedRow: '嵌入层', afterBlock: '第 {n} 块后', allHeads: '全部', editHint: '✎ 点击编辑',
    reinit: '已重新初始化：{p} 个参数', ready: '准备就绪', imported: '已加载大脑（第 {s} 步）', saved: '大脑已下载',
    tooShort: '文本太短了（至少需要 2000 个字符）', expects: '期望', heads: '注意力头', dsDesc: '{c} 字符 · 词表 {v}',
    scanning: '自动扫描中 · 悬停以固定', query: '查询位置', training: '训练中', paused: '已暂停', vowels: '元音', consonants: '辅音', capitals: '大写', digits: '数字', punct: '标点', space: '空白', other: '其他', cjk: '汉字',
  },
};
const EN = {
  auto: 'Auto', checking: 'Checking', pureJS: 'Pure JS', unavailable: 'Unavailable',
  fallback: 'Switched to {backend} ({reason})',
  layer: 'Layer {n}', embedRow: 'embedding', afterBlock: 'after block {n}', allHeads: 'all', editHint: '✎ click to edit',
  reinit: 'Re-initialised: {p} parameters', ready: 'Ready', imported: 'Brain loaded (step {s})', saved: 'Brain downloaded',
  tooShort: 'Text too short (need at least 2,000 characters)', expects: 'expects', heads: 'heads', dsDesc: '{c} chars · vocab {v}',
  scanning: 'auto-scanning · hover to pin', query: 'query', training: 'training', paused: 'paused', pause: 'Pause', train: 'Train',
  vowels: 'vowels', consonants: 'consonants', capitals: 'capitals', digits: 'digits', punct: 'punctuation', space: 'whitespace', other: 'other', cjk: 'hanzi',
  demoShakespeare: 'Load pre-trained Shakespeare', demoAddition: 'Load pre-trained Addition',
  benchWait: 'Waiting for the current operation…', benchActive: 'Measuring {engine}…',
  benchDone: 'Finished. Speedups are relative to Pure JS.', benchRate: 'tokens/s', benchMs: 'ms/step',
  promptAria: 'Text completion prompt', probeAria: 'X-ray probe text (press Enter or click to edit)', loadingDemo: 'Loading pre-trained brain…', loadFail: 'Failed to load: {e}',
};
let lang = localStorage.getItem('gbx-lang') || (navigator.language || '').toLowerCase().startsWith('zh') ? (localStorage.getItem('gbx-lang') || 'zh') : 'en';
const enDefaults = {};
function t(key, vars) {
  let s = (lang === 'zh' && I18N.zh[key]) || EN[key] || enDefaults[key] || key;
  if (vars) for (const k in vars) s = s.replace('{' + k + '}', vars[k]);
  return s;
}
function applyLang() {
  document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
  document.querySelectorAll('[data-i18n]').forEach((n) => {
    const k = n.dataset.i18n;
    if (!(k in enDefaults)) enDefaults[k] = n.textContent;
    n.textContent = t(k);
  });
  document.querySelectorAll('[data-i18n-title]').forEach((n) => {
    const k = n.dataset.i18nTitle;
    if (!(k in enDefaults)) enDefaults[k] = n.title;
    n.title = t(k);
  });
  $('#lang').textContent = lang === 'zh' ? 'EN' : '中';
  $('#prompt')?.setAttribute('aria-label', t('promptAria'));
  $('#probe')?.setAttribute('aria-label', t('probeAria'));
  fillSelects();
  updateTrainBtn();
  aboutHTML();
  dirty.all = true;
  renderLegend();
  renderBenchmark();
  if (S.snap) { renderProbe(); renderXray(); renderNeurons(true); buildAttGrid(); }
}

// ------------------------------------------------------------------ state
const S = {
  worker: null, vocab: [], cfg: null, numParams: 0, running: false, snap: null,
  engine: 'auto', capabilities: null, backend: null, backendWarningUntil: 0,
  loss: [], ema: null, emaHist: [], val: [], acc: [], dsKey: 'shakespeare', preset: 'tiny', customText: '',
  selHead: null, hoverPos: null, scanPos: 0, lastScan: 0, xrayPos: null,
  emb: null, embCur: null, embScale: 1, neuronLayer: 0, neuronRank: null, neuronRankAt: 0, neuronsOn: false,
  dsInfo: '', completionId: 0, stepsAtInit: 0, step: 0, runId: 0,
  embVisible: true, attVisible: true, reducedMotion: window.matchMedia('(prefers-reduced-motion: reduce)').matches,
};
const dirty = { loss: true, acc: true, att: true, emb: true, all: true };
const HEAD_COLORS = ['#75e6ff', '#ff7ad9', '#b6ff6e', '#ffd36e', '#9b8cff', '#6effc8', '#ff9f6e', '#7aa2ff'];
let benchState = null, loadRequest = 0;

function renderBenchmark() {
  if (!benchState) return;
  const { results, errors, active, done } = benchState;
  const list = $('#benchResults');
  list.replaceChildren();
  const max = Math.max(...results.map(row => row.tps));
  for (const { id, label, tps, speedup, msPerStep } of results) {
    const row = el('div', 'bench-row'), head = el('div', 'bench-head');
    row.dataset.id = id;
    const name = el('span'), value = el('b'), detail = el('small');
    name.textContent = id === 'cpu-js' ? t('pureJS') : label;
    value.textContent = Math.round(tps).toLocaleString(lang) + ' ' + t('benchRate');
    detail.textContent = speedup.toFixed(2) + '× · ' + msPerStep.toFixed(2) + ' ' + t('benchMs');
    head.append(name, value);
    const track = el('div', 'bench-track'), fill = el('div', 'bench-fill');
    fill.style.width = (100 * tps / max) + '%';
    track.append(fill);
    row.append(head, track, detail);
    list.append(row);
  }
  for (const error of errors) {
    const message = el('p', 'hint');
    message.textContent = [error.label, error.message].filter(Boolean).join(' · ');
    list.append(message);
  }
  const engine = { 'cpu-js': t('pureJS'), 'wasm-simd': 'WASM SIMD', webgpu: 'WebGPU' }[active];
  $('#benchStatus').textContent = done ? t('benchDone') : engine ? t('benchActive', { engine }) : t('benchWait');
}

function toast(msg) {
  const n = $('#toast'); n.textContent = msg; n.classList.add('show');
  clearTimeout(toast._t); toast._t = setTimeout(() => n.classList.remove('show'), 2400);
}

// ------------------------------------------------------------------ controls
function renderEngines() {
  const list = $('#engine'), caps = S.capabilities;
  const gpu = caps?.webgpu;
  const labels = { 'webgpu': 'WebGPU', 'wasm-simd': 'WASM SIMD', 'cpu-js': t('pureJS') };
  const gpuDetail = gpu?.available ? gpu.name : (gpu?.reason || t('checking'));
  list.replaceChildren(new Option(t('auto'), 'auto'),
    new Option('WebGPU · ' + gpuDetail, 'webgpu'),
    new Option('CPU · WASM SIMD' + (caps && !caps.wasmSimd ? ' · ' + t('unavailable') : ''), 'wasm-simd'),
    new Option('CPU · ' + t('pureJS'), 'cpu-js'));
  list.options[1].disabled = !gpu?.available;
  list.options[2].disabled = !caps?.wasmSimd;
  list.value = S.engine;
  const badge = $('#s-backend');
  badge.textContent = labels[S.backend] || '–';
  badge.dataset.engine = S.backend || '';
  $('#threads').disabled = S.backend === 'webgpu';
}
function fillSelects() {
  renderEngines();
  const ds = $('#dataset'), cur = S.dsKey;
  ds.innerHTML = '';
  for (const [k, d] of Object.entries(DATASETS)) ds.append(new Option(lang === 'zh' ? d.labelZh : d.label, k));
  ds.value = cur;
  const pr = $('#preset'); pr.innerHTML = '';
  for (const [k, p] of Object.entries(PRESETS)) pr.append(new Option(p.label, k));
  pr.value = S.preset;
  const th = $('#threads');
  if (!th.options.length) {
    const hc = navigator.hardwareConcurrency || 4;
    for (let i = 1; i <= Math.min(16, hc); i++) th.append(new Option(String(i), i));
    th.value = String(clamp(Math.floor(hc / 2), 1, 6));
  }
}
function updateTrainBtn() {
  const b = $('#train');
  b.classList.toggle('running', S.running);
  b.querySelector('span').textContent = S.running ? t('pause') : t('train');
}
function setLR(v) { $('#lr').value = Math.log10(v); $('#lrv').textContent = v.toExponential(1).replace('e-', 'e‑'); }

function clearCharts() {
  S.loss = []; S.ema = null; S.emaHist = []; S.val = []; S.acc = []; S.snap = null; S.emb = null; S.embCur = null; S.neuronRank = null;
  $('#timeline').innerHTML = ''; $('#dream').textContent = ''; $('#talkOut').textContent = ''; $('#accEx').innerHTML = '';
  $('#s-loss').textContent = '–'; $('#s-val').textContent = '–'; $('#s-ppl').textContent = '–'; $('#s-tps').textContent = '–'; $('#s-tok').textContent = '0';
  $('#accNow').textContent = '';
  dirty.all = true;
}

async function initRun(keepRunning = true, checkpoint = null) {
  ++loadRequest;
  const reqId = ++S.runId;
  const dsDef = DATASETS[S.dsKey];
  let dataset;
  try { dataset = await dsDef.load(S.customText); } catch (e) { if (reqId === S.runId) toast(t('loadFail', { e: e.message })); return false; }
  if (reqId !== S.runId) return false;
  const preset = PRESETS[S.preset];
  const hp = { ...preset.hp, lr: Math.pow(10, +$('#lr').value) };
  clearCharts();
  $('#accCard').classList.toggle('hidden', !dataset.evalSet);
  if (!$('#prompt').value || $('#prompt').dataset.auto === '1') { $('#prompt').value = defaultPrompt(S.dsKey); $('#prompt').dataset.auto = '1'; }
  const chars = dataset.text.length;
  S.dsInfo = { chars };
  S.worker.postMessage({ type: 'init', runId: reqId, dataset, cfg: preset.cfg, checkpoint, hp, engine: S.engine,
    threads: +$('#threads').value, seed: (Math.random() * 1e9) | 0 }, checkpoint ? [checkpoint.params.buffer] : []);
  S.worker.postMessage({ type: 'neurons', on: S.neuronsOn });
  S.running = !!keepRunning;
  if (keepRunning) S.worker.postMessage({ type: 'start' });
  updateTrainBtn();
  dirty.all = true;
  return true;
}
function defaultPrompt(k) { return { shakespeare: 'JULIET:\nO Romeo, ', tang: '白日', addition: '\n45+38=', custom: '' }[k] ?? ''; }

function bindControls() {
  $('#engine').onchange = (e) => {
    S.engine = e.target.value;
    S.worker.postMessage({ type: 'engine', engine: S.engine });
  };
  $('#dataset').onchange = (e) => {
    const v = e.target.value;
    if (v === 'custom') { $('#customDlg').showModal(); $('#customText').focus(); return; }
    S.dsKey = v; initRun();
  };
  $('#customDlg').addEventListener('close', () => {
    if ($('#customDlg').returnValue === 'ok') {
      const txt = $('#customText').value;
      if (txt.length < 2000) { toast(t('tooShort')); $('#dataset').value = S.dsKey; return; }
      S.customText = txt; S.dsKey = 'custom'; initRun();
    } else $('#dataset').value = S.dsKey;
  });
  $('#preset').onchange = (e) => { S.preset = e.target.value; setLR(PRESETS[S.preset].hp.lr); initRun(); };
  $('#threads').onchange = (e) => S.worker.postMessage({ type: 'threads', threads: +e.target.value });
  $('#lr').oninput = (e) => { const v = Math.pow(10, +e.target.value); setLR(v); S.worker.postMessage({ type: 'hp', hp: { lr: v } }); };
  $('#train').onclick = () => {
    S.running = !S.running;
    S.worker.postMessage({ type: S.running ? 'start' : 'pause' });
    updateTrainBtn();
  };
  $('#reset').onclick = () => initRun(S.running);
  $('#more').onclick = (e) => { e.stopPropagation(); $('#menu').classList.toggle('hidden'); };
  document.addEventListener('click', (e) => { if (!$('#menu').contains(e.target)) $('#menu').classList.add('hidden'); });
  $('#lang').onclick = () => { lang = lang === 'zh' ? 'en' : 'zh'; localStorage.setItem('gbx-lang', lang); applyLang(); };
  $('#export').onclick = () => { $('#menu').classList.add('hidden'); S.worker.postMessage({ type: 'export' }); };
  $('#import').onchange = (e) => { $('#menu').classList.add('hidden'); const f = e.target.files[0]; if (f) importBrain(f); e.target.value = ''; };
  for (const name of ['shakespeare', 'tang', 'addition']) {
    $('#load-' + name).onclick = () => { $('#menu').classList.add('hidden'); loadPretrained('pretrained/' + name + '-tiny.gbx'); };
  }
  $('#benchBtn').onclick = () => {
    $('#menu').classList.add('hidden');
    $('#benchDlg').showModal();
    if (!benchState || benchState.done) {
      benchState = { results: [], errors: [], done: false };
      renderBenchmark();
      S.worker.postMessage({ type: 'benchmark' });
    }
  };
  $('#about').onclick = () => { $('#menu').classList.add('hidden'); $('#aboutDlg').showModal(); };
  $('#temp').oninput = (e) => { $('#tempv').textContent = (+e.target.value).toFixed(2); };
  $('#prompt').oninput = () => { $('#prompt').dataset.auto = '0'; };
  const go = () => {
    const prompt = $('#prompt').value.replace(/\\n/g, '\n');
    S.completionId++;
    $('#talkOut').innerHTML = `<span class="dim">${esc(prompt)}</span><span class="cursor">▍</span>`;
    S.worker.postMessage({ type: 'complete', id: S.completionId, prompt, n: S.dsKey === 'tang' ? 80 : 300, temperature: +$('#temp').value, seed: (Math.random() * 1e9) | 0 });
  };
  $('#go').onclick = go;
  $('#prompt').onkeydown = (e) => { if (e.key === 'Enter') go(); };
  // probe editing: click or press Enter/Space to swap in a textarea
  const probe = $('#probe');
  probe.removeAttribute('contenteditable');
  probe.title = '';
  const openProbeEditor = () => {
    if (probe.querySelector('textarea')) return;
    const ta = el('textarea', 'probe-edit');
    ta.value = S.snap ? S.snap.probeText : '';
    ta.maxLength = S.cfg ? S.cfg.T : 64;
    ta.spellcheck = false;
    probe.innerHTML = ''; probe.append(ta); ta.focus();
    const commit = () => { const v = ta.value; S.worker.postMessage({ type: 'probe', text: v.length >= 2 ? v : (S.snap ? S.snap.probeText : v) }); probe.innerHTML = ''; renderProbe(); };
    ta.addEventListener('blur', commit);
    ta.addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) ta.blur(); if (e.key === 'Escape') ta.blur(); });
  };
  probe.addEventListener('click', openProbeEditor);
  probe.addEventListener('keydown', (e) => {
    if ((e.key === 'Enter' || e.key === ' ') && e.target === probe) { e.preventDefault(); openProbeEditor(); }
  });
  window.addEventListener('resize', () => { dirty.all = true; });
  window.matchMedia('(prefers-reduced-motion: reduce)').addEventListener?.('change', (e) => { S.reducedMotion = e.matches; dirty.all = true; });
  // observe visibility for expensive panels
  new IntersectionObserver((ents) => {
    const on = ents[0].isIntersecting;
    if (on !== S.neuronsOn) { S.neuronsOn = on; S.worker && S.worker.postMessage({ type: 'neurons', on }); }
  }).observe($('.c-neuron'));
  new IntersectionObserver((ents) => { S.embVisible = ents[0].isIntersecting; if (S.embVisible) dirty.emb = true; }).observe($('#embChart'));
  new IntersectionObserver((ents) => { S.attVisible = ents[0].isIntersecting; if (S.attVisible) dirty.att = true; }).observe($('#attArcs'));
}

// ------------------------------------------------------------------ checkpoint files (.gbx)
function exportBrain(m) {
  const buf = encodeBrain({ cfg: m.cfg, step: m.step, vocab: m.vocab, dataset: m.dataset, params: m.params });
  const a = el('a'); a.href = URL.createObjectURL(new Blob([buf])); a.download = `glassbox-${m.dataset}-step${m.step}.gbx`; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  toast(t('saved'));
}
async function importBrainBuffer(buf) {
  let h;
  try { h = decodeBrain(buf); } catch (e) { toast(t('loadFail', { e: e.message })); return; }
  if (h.dataset && h.dataset !== S.dsKey && DATASETS[h.dataset] && h.dataset !== 'custom') {
    S.dsKey = h.dataset; $('#prompt').dataset.auto = '1';
  }
  const matchPreset = Object.entries(PRESETS).find(([, p]) => p.cfg.L === h.cfg.L && p.cfg.C === h.cfg.C && p.cfg.NH === h.cfg.NH && p.cfg.T === h.cfg.T);
  if (matchPreset && matchPreset[0] !== S.preset) { S.preset = matchPreset[0]; setLR(matchPreset[1].hp.lr); }
  fillSelects();
  await initRun(false, h);
}
async function importBrain(file) {
  const request = ++loadRequest;
  try {
    const buf = await file.arrayBuffer();
    if (request === loadRequest) await importBrainBuffer(buf);
  } catch (e) { if (request === loadRequest) toast(t('loadFail', { e: e.message })); }
}
async function loadPretrained(url) {
  const request = ++loadRequest;
  toast(t('loadingDemo'));
  try {
    const r = await fetch(url);
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const buf = await r.arrayBuffer();
    if (request === loadRequest) await importBrainBuffer(buf);
  } catch (e) { if (request === loadRequest) toast(t('loadFail', { e: e.message })); }
}

// ------------------------------------------------------------------ worker messages
function onMessage(e) {
  const m = e.data;
  if (m.type === 'benchmarkResult') { benchState = m; renderBenchmark(); return; }
  if (m.runId != null && m.runId !== S.runId && m.type !== 'export' && m.type !== 'threads') return;
  switch (m.type) {
    case 'capabilities': S.capabilities = m; renderEngines(); break;
    case 'backend':
      S.backend = m.backend;
      renderEngines();
      if (m.warning) {
        S.backendWarningUntil = performance.now() + 2400;
        toast(t('fallback', { backend: $('#s-backend').textContent, reason: m.warning }));
      }
      break;
    case 'ready':
      S.vocab = m.vocab; S.cfg = m.cfg; S.numParams = m.numParams; S.step = m.step ?? 0;
      $('#s-step').textContent = S.step.toLocaleString();
      $('#s-params').textContent = fmt(m.numParams);
      $('#s-ds').textContent = t('dsDesc', { c: fmt(S.dsInfo.chars || m.trainTokens), v: m.vocab.length });
      S.neuronLayer = Math.min(S.neuronLayer, m.cfg.L - 1);
      buildAttGrid(); buildNeuronTabs(); renderLegend();
      if (performance.now() >= S.backendWarningUntil)
        toast(m.imported ? t('imported', { s: S.step.toLocaleString() }) : t('reinit', { p: m.numParams.toLocaleString() }));
      break;
    case 'stats': {
      S.step = m.step;
      for (const [s, l] of m.lossHist) {
        S.loss.push([s, l]);
        S.ema = S.ema == null ? l : 0.97 * S.ema + 0.03 * l;
        S.emaHist.push([s, S.ema]);
      }
      if (S.loss.length > 6000) { S.loss = S.loss.filter((_, i) => i % 2 === 0); S.emaHist = S.emaHist.filter((_, i) => i % 2 === 0); }
      S.val = m.valHist;
      $('#s-step').textContent = m.step.toLocaleString();
      $('#s-loss').textContent = S.ema != null ? S.ema.toFixed(3) : '–';
      $('#s-val').textContent = m.val != null ? m.val.toFixed(3) : '–';
      $('#s-ppl').textContent = m.val != null ? Math.exp(m.val).toFixed(2) : '–';
      $('#s-tps').textContent = fmt(m.tps);
      $('#s-tok').textContent = fmt(m.tokens);
      dirty.loss = true;
      break;
    }
    case 'snapshot': onSnapshot(m); break;
    case 'sample': {
      $('#dream').textContent = m.text;
      $('#dreamStep').textContent = 'step ' + m.step.toLocaleString();
      if (m.milestone) {
        const it = el('div', 'tl-item');
        it.append(el('div', 'tl-step', 'step ' + m.step.toLocaleString()));
        const pre = el('pre'); pre.textContent = m.text.slice(0, S.dsKey === 'tang' ? 100 : 200); it.append(pre);
        const tl = $('#timeline'); tl.append(it); tl.scrollTop = tl.scrollHeight;
      }
      break;
    }
    case 'eval': {
      S.acc.push([m.step, m.acc]); dirty.acc = true;
      $('#accNow').textContent = Math.round(m.acc * 100) + '%';
      $('#accEx').innerHTML = m.examples.map((x) => x.ok ? `<div class="ex ok">${esc(x.q)}<b>${esc(x.got)}</b></div>` : `<div class="ex bad">${esc(x.q)}<b>${esc(x.got || '∅')}</b> <s>${esc(x.ans)}</s></div>`).join('');
      break;
    }
    case 'completion':
      if (m.id === S.completionId) {
        const prompt = $('#prompt').value.replace(/\\n/g, '\n');
        $('#talkOut').innerHTML = `<span class="dim">${esc(prompt)}</span>${esc(m.text)}`;
      }
      break;
    case 'export': exportBrain(m); break;
    case 'threads': toast(`${m.threads} ${lang === 'zh' ? '个线程' : 'thread' + (m.threads > 1 ? 's' : '')}`); break;
    case 'error': toast(m.message); break;
  }
}

function onSnapshot(m) {
  S.snap = m;
  S.emb = m.emb;
  if (!S.embCur || S.embCur.length !== m.emb.length) S.embCur = Float32Array.from(m.emb);
  dirty.att = true; dirty.emb = true;
  updateAttThumbs();
  if (!$('#probe').querySelector('textarea')) renderProbe();
  renderXray();
  renderNeurons();
}

// ------------------------------------------------------------------ canvas helpers
function fit(cv) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}
const MONO = '"JetBrains Mono","Cascadia Code",Consolas,monospace';

// ------------------------------------------------------------------ loss chart
function drawLoss() {
  const { ctx, w, h } = fit($('#lossChart'));
  const pad = { l: 36, r: 10, t: 10, b: 22 };
  const V = S.vocab.length || 65;
  const ref = Math.log(V);
  const maxStep = Math.max(10, S.step, S.loss.length ? S.loss[S.loss.length - 1][0] : 0);
  const yMax = Math.max(ref * 1.08, 0.5);
  const X = (s) => pad.l + (s / maxStep) * (w - pad.l - pad.r);
  const Y = (v) => pad.t + (1 - clamp(v, 0, yMax) / yMax) * (h - pad.t - pad.b);
  ctx.font = `10px ${MONO}`; ctx.fillStyle = 'rgba(200,215,255,.45)'; ctx.strokeStyle = 'rgba(160,180,255,.08)'; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const v = (yMax * i) / 4, y = Y(v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(v.toFixed(1), 4, y + 3);
  }
  ctx.fillText('0', pad.l, h - 6);
  const ms = String(maxStep.toLocaleString());
  ctx.fillText(ms, w - pad.r - ctx.measureText(ms).width, h - 6);
  // random-guess line
  ctx.setLineDash([4, 4]); ctx.strokeStyle = 'rgba(255,255,255,.25)';
  ctx.beginPath(); ctx.moveTo(pad.l, Y(ref)); ctx.lineTo(w - pad.r, Y(ref)); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = 'rgba(255,255,255,.35)'; ctx.fillText('ln V = ' + ref.toFixed(2), w - pad.r - 80, Y(ref) - 4);
  // raw loss
  if (S.loss.length) {
    ctx.strokeStyle = 'rgba(117,230,255,.18)'; ctx.beginPath();
    S.loss.forEach(([s, l], i) => (i ? ctx.lineTo(X(s), Y(l)) : ctx.moveTo(X(s), Y(l)))); ctx.stroke();
    ctx.strokeStyle = '#75e6ff'; ctx.lineWidth = 2; ctx.shadowColor = '#75e6ff'; ctx.shadowBlur = 8; ctx.beginPath();
    S.emaHist.forEach(([s, l], i) => (i ? ctx.lineTo(X(s), Y(l)) : ctx.moveTo(X(s), Y(l)))); ctx.stroke();
    ctx.shadowBlur = 0;
  }
  if (S.val.length) {
    ctx.strokeStyle = '#ff7ad9'; ctx.lineWidth = 2; ctx.beginPath();
    S.val.forEach(([s, l], i) => (i ? ctx.lineTo(X(s), Y(l)) : ctx.moveTo(X(s), Y(l)))); ctx.stroke();
    ctx.fillStyle = '#ff7ad9';
    const [ls, lv] = S.val[S.val.length - 1]; ctx.beginPath(); ctx.arc(X(ls), Y(lv), 3, 0, 7); ctx.fill();
  }
}

// ------------------------------------------------------------------ accuracy chart
function drawAcc() {
  if ($('#accCard').classList.contains('hidden')) return;
  const { ctx, w, h } = fit($('#accChart'));
  const pad = { l: 30, r: 8, t: 8, b: 16 };
  const maxStep = Math.max(10, S.step);
  const X = (s) => pad.l + (s / maxStep) * (w - pad.l - pad.r), Y = (v) => pad.t + (1 - v) * (h - pad.t - pad.b);
  ctx.font = `10px ${MONO}`; ctx.fillStyle = 'rgba(200,215,255,.45)'; ctx.strokeStyle = 'rgba(160,180,255,.08)';
  for (const v of [0, 0.5, 1]) { ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(w - pad.r, Y(v)); ctx.stroke(); ctx.fillText(Math.round(v * 100) + '%', 0, Y(v) + 3); }
  if (!S.acc.length) return;
  const g = ctx.createLinearGradient(0, pad.t, 0, h - pad.b); g.addColorStop(0, 'rgba(255,159,110,.35)'); g.addColorStop(1, 'rgba(255,159,110,0)');
  ctx.beginPath(); ctx.moveTo(X(S.acc[0][0]), Y(0));
  for (const [s, a] of S.acc) ctx.lineTo(X(s), Y(a));
  ctx.lineTo(X(S.acc[S.acc.length - 1][0]), Y(0)); ctx.fillStyle = g; ctx.fill();
  ctx.strokeStyle = '#ff9f6e'; ctx.lineWidth = 2; ctx.beginPath();
  S.acc.forEach(([s, a], i) => (i ? ctx.lineTo(X(s), Y(a)) : ctx.moveTo(X(s), Y(a)))); ctx.stroke();
}

// ------------------------------------------------------------------ embedding galaxy
function charClass(c) {
  if (c === ' ' || c === '\n' || c === '\t') return 'space';
  if (/[0-9]/.test(c)) return 'digits';
  if (/[aeiou]/.test(c)) return 'vowels';
  if (/[AEIOU]/.test(c)) return 'capitals';
  if (/[a-z]/.test(c)) return 'consonants';
  if (/[A-Z]/.test(c)) return 'capitals';
  if (/[\u4e00-\u9fff]/.test(c)) return 'cjk';
  if (/[\p{P}\p{S}]/u.test(c)) return 'punct';
  return 'other';
}
const CLASS_COLORS = { vowels: '#ff7ad9', consonants: '#75e6ff', capitals: '#9b8cff', digits: '#ffd36e', punct: '#b6ff6e', space: '#8a93b8', cjk: '#75e6ff', other: '#ff9f6e' };
function renderLegend() {
  const present = new Set(S.vocab.map(charClass));
  $('#embLegend').innerHTML = Object.keys(CLASS_COLORS).filter((k) => present.has(k)).map((k) => `<span><i style="background:${CLASS_COLORS[k]}"></i>${t(k)}</span>`).join('');
}
function drawEmb() {
  const cv = $('#embChart');
  const { ctx, w, h } = fit(cv);
  if (!S.emb || !S.embCur) return;
  const V = S.vocab.length;
  // ease current positions toward the latest PCA projection
  let maxAbs = 1e-6, moved = 0;
  const alpha = S.reducedMotion ? 1 : 0.12;
  for (let i = 0; i < S.emb.length; i++) {
    const d = S.emb[i] - S.embCur[i];
    if (Math.abs(d) > 1e-4) moved++;
    S.embCur[i] += d * alpha;
    maxAbs = Math.max(maxAbs, Math.abs(S.embCur[i]));
  }
  S.embScale += (maxAbs - S.embScale) * (S.reducedMotion ? 1 : 0.1);
  if (moved > 0 && !S.reducedMotion) dirty.emb = true;
  const sx = (w / 2 - 18) / S.embScale, sy = (h / 2 - 14) / S.embScale;
  const many = V > 200;
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.font = `${many ? 11 : 13}px ${MONO}`;
  ctx.strokeStyle = 'rgba(160,180,255,.07)';
  ctx.beginPath(); ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, h); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();
  for (let v = 0; v < V; v++) {
    const c = S.vocab[v], x = w / 2 + S.embCur[v * 2] * sx, y = h / 2 - S.embCur[v * 2 + 1] * sy;
    const col = CLASS_COLORS[charClass(c)];
    if (many && v % 9 !== 0 && !/[，。]/.test(c)) { ctx.fillStyle = col + '66'; ctx.fillRect(x - 1, y - 1, 2, 2); continue; }
    ctx.fillStyle = col; ctx.shadowColor = col; ctx.shadowBlur = 6;
    const label = c === '\n' ? '↵' : c === ' ' ? '␣' : c;
    ctx.fillText(label, x, y);
  }
  ctx.shadowBlur = 0;
}

// ------------------------------------------------------------------ attention
function buildAttGrid() {
  const g = $('#attGrid'); g.innerHTML = '';
  if (!S.cfg) return;
  const all = el('button', 'att-all' + (S.selHead ? '' : ' sel'), t('allHeads'));
  all.onclick = () => { S.selHead = null; buildAttGrid(); dirty.att = true; };
  g.append(all);
  for (let l = 0; l < S.cfg.L; l++) for (let h = 0; h < S.cfg.NH; h++) {
    const c = el('canvas', 'att-thumb' + (S.selHead && S.selHead.l === l && S.selHead.h === h ? ' sel' : ''));
    c.width = 64; c.height = 64; c.title = `L${l + 1} H${h + 1}`; c.dataset.l = l; c.dataset.h = h;
    c.style.setProperty('--hc', HEAD_COLORS[h % HEAD_COLORS.length]);
    c.onclick = () => { S.selHead = { l, h }; buildAttGrid(); dirty.att = true; };
    g.append(c);
  }
  updateAttThumbs();
}
function hexRgb(hx) { const n = parseInt(hx.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }
function updateAttThumbs() {
  const m = S.snap; if (!m || !S.cfg) return;
  const { NH } = S.cfg, T = m.T;
  document.querySelectorAll('.att-thumb').forEach((c) => {
    const l = +c.dataset.l, h = +c.dataset.h;
    const ctx = c.getContext('2d');
    const img = ctx.createImageData(T, T);
    const [r, g, b] = hexRgb(HEAD_COLORS[h % HEAD_COLORS.length]);
    const base = (l * NH + h) * T * T;
    for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) {
      const a = j <= i ? Math.sqrt(m.att[base + i * T + j]) : 0, p = (i * T + j) * 4;
      img.data[p] = r * a + 8 * (1 - a); img.data[p + 1] = g * a + 12 * (1 - a); img.data[p + 2] = b * a + 28 * (1 - a); img.data[p + 3] = 255;
    }
    if (c.width !== T) { c.width = T; c.height = T; }
    ctx.putImageData(img, 0, 0);
  });
}
function attLayout(w) {
  const m = S.snap, T = m.T;
  const cw = clamp(Math.floor((w - 20) / T), 9, 18);
  const n = Math.min(T, Math.floor((w - 20) / cw));
  const start = T - n;
  const x0 = (w - n * cw) / 2;
  return { cw, n, start, x0 };
}
function drawAtt(now) {
  const cv = $('#attArcs');
  const { ctx, w, h } = fit(cv);
  const m = S.snap; if (!m || !S.cfg) return;
  const { L, NH } = S.cfg, T = m.T;
  const { cw, n, start, x0 } = attLayout(w);
  const base = h - 34;
  let q = S.hoverPos != null ? S.hoverPos : (S.xrayPos != null ? S.xrayPos : null);
  if (q == null) {
    if (!S.reducedMotion && S.running && now - S.lastScan > 420) {
      S.scanPos = S.scanPos + 1 >= T ? Math.max(start, 1) : Math.max(S.scanPos + 1, start); S.lastScan = now;
    }
    q = S.scanPos;
  }
  q = clamp(q, start, T - 1);
  const xc = (t) => x0 + (t - start) * cw + cw / 2;
  // characters
  ctx.font = `${Math.min(15, cw + 2)}px ${MONO}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  const keyW = new Float32Array(T);
  const heads = S.selHead ? [[S.selHead.l, S.selHead.h]] : [];
  if (!S.selHead) for (let l = 0; l < L; l++) for (let hh = 0; hh < NH; hh++) heads.push([l, hh]);
  // arcs
  ctx.globalCompositeOperation = 'lighter';
  for (const [l, hh] of heads) {
    const col = HEAD_COLORS[hh % HEAD_COLORS.length];
    const row = (l * NH + hh) * T * T + q * T;
    for (let k = Math.max(start, 0); k <= q; k++) {
      const a = m.att[row + k];
      if (a < 0.02) continue;
      keyW[k] = Math.max(keyW[k], a);
      const x1 = xc(q), x2 = xc(k), mid = (x1 + x2) / 2, span = Math.abs(x1 - x2);
      const hgt = Math.min(base - 8, 14 + span * 0.55);
      ctx.strokeStyle = col; ctx.globalAlpha = clamp(a * (S.selHead ? 1.2 : 0.75), 0.05, 1);
      ctx.lineWidth = 0.6 + a * (S.selHead ? 5 : 3.2);
      ctx.beginPath();
      if (k === q) { ctx.arc(x1, base - 9, 6, Math.PI * 0.15, Math.PI * 1.85, true); }
      else { ctx.moveTo(x1, base - 2); ctx.bezierCurveTo(x1, base - hgt, x2, base - hgt, x2, base - 2); }
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1; ctx.globalCompositeOperation = 'source-over';
  for (let t = start; t < T; t++) {
    const c = S.vocab[m.probeIds[t]] ?? '';
    const x = xc(t);
    if (t === q) { ctx.fillStyle = 'rgba(117,230,255,.18)'; ctx.fillRect(x - cw / 2, base + 4, cw, 22); }
    if (keyW[t] > 0) { ctx.fillStyle = `rgba(255,211,110,${keyW[t] * 0.55})`; ctx.fillRect(x - cw / 2 + 1, base + 26, cw - 2, 3); }
    ctx.fillStyle = t === q ? '#ffffff' : 'rgba(220,228,255,.78)';
    ctx.fillText(c === '\n' ? '↵' : c === ' ' ? '·' : c, x, base + 15);
  }
  // caption
  ctx.textAlign = 'left'; ctx.font = `11px ${MONO}`; ctx.fillStyle = 'rgba(200,215,255,.55)';
  const qc = S.vocab[m.probeIds[q]];
  const cap = (S.hoverPos == null && S.xrayPos == null ? t('scanning') + ' · ' : '') + `${t('query')}: "${qc === '\n' ? '↵' : qc}" → ${t('expects')} "` + topGuess(q) + '"' + (S.selHead ? `  ·  L${S.selHead.l + 1} H${S.selHead.h + 1}` : `  ·  ${L * NH} ${t('heads')}`);
  ctx.fillText(cap, 10, 14);
  $('#attSel').textContent = S.selHead ? `L${S.selHead.l + 1} · H${S.selHead.h + 1}` : '';
}
function topGuess(pos) {
  const m = S.snap, { L } = S.cfg, K = m.K;
  const c = S.vocab[m.topIdx[((L + 1) * m.T + pos) * K]];
  return c === '\n' ? '↵' : c;
}
function attHover(e) {
  if (!S.snap) return;
  const cv = $('#attArcs'), r = cv.getBoundingClientRect();
  const { cw, start, x0 } = attLayout(cv.clientWidth);
  const t = Math.floor((e.clientX - r.left - x0) / cw) + start;
  const next = t >= start && t < S.snap.T ? t : null;
  if (next !== S.hoverPos) { S.hoverPos = next; dirty.att = true; }
}

// ------------------------------------------------------------------ X-ray probe
function renderProbe() {
  const m = S.snap; if (!m) return;
  const box = $('#probe'); if (box.querySelector('textarea')) return;
  const { L } = S.cfg, T = m.T;
  const logV = S.vocab.length > 1 ? Math.log(S.vocab.length) : 0;
  let html = '';
  for (let ti = 0; ti < T; ti++) {
    const c = S.vocab[m.probeIds[ti]];
    let s = 0;
    if (ti > 0 && logV > 0) { const p = m.tgtP[(L + 1) * T + ti - 1]; s = clamp(-Math.log(Math.max(p, 1e-9)) / Math.min(logV, 6), 0, 1); }
    const cls = 'pc' + (c === '\n' ? ' nl' : '') + (S.xrayPos === ti ? ' sel' : '');
    html += `<span class="${cls}" data-t="${ti}" style="--s:${s.toFixed(3)}">${c === '\n' ? '↵' : esc(c)}</span>` + (c === '\n' ? '<br>' : '');
  }
  html += `<span class="edit-hint">${t('editHint')}</span>`;
  box.innerHTML = html;
}
function renderXray() {
  const m = S.snap; if (!m || !S.cfg) return;
  const { L } = S.cfg, T = m.T, K = m.K;
  let ti = S.xrayPos;
  if (ti == null || ti >= T) ti = T - 1;
  ti = Math.max(1, ti);
  const pos = ti - 1, truth = m.probeIds[ti];
  const show = (c) => c === '\n' ? '↵' : c === ' ' ? '␣' : esc(c);
  let bars = '';
  const r = (L + 1) * T + pos;
  let hitShown = false;
  for (let k = 0; k < K; k++) {
    const id = m.topIdx[r * K + k], p = m.topP[r * K + k];
    const hit = id === truth; if (hit) hitShown = true;
    bars += `<div class="bar${hit ? ' hit' : ''}"><span class="ch">${show(S.vocab[id])}</span><div class="track"><div class="fill" style="width:${(p * 100).toFixed(1)}%"></div></div><span class="pct">${(p * 100).toFixed(1)}%</span></div>`;
  }
  if (!hitShown) { const p = m.tgtP[r]; bars += `<div class="bar hit"><span class="ch">${show(S.vocab[truth])}</span><div class="track"><div class="fill" style="width:${(p * 100).toFixed(1)}%"></div></div><span class="pct">${(p * 100).toFixed(2)}%</span></div>`; }
  $('#predBars').innerHTML = bars;
  let lens = '';
  for (let l = 0; l <= L; l++) {
    const row = l * T + pos;
    const label = l === 0 ? t('embedRow') : t('afterBlock', { n: l });
    let chips = '';
    for (let k = 0; k < Math.min(5, K); k++) {
      const id = m.topIdx[row * K + k], p = m.topP[row * K + k];
      chips += `<span class="chip${id === truth ? ' hit' : ''}" style="--p:${p.toFixed(3)}">${show(S.vocab[id])} <i>${Math.round(p * 100)}%</i></span>`;
    }
    const pt = m.tgtP[row];
    lens += `<div class="lens-row"><span class="depth">${label}</span><span class="chips">${chips}</span><span class="ptrue" title="p(true)"><b style="width:${(pt * 100).toFixed(1)}%"></b></span></div>`;
  }
  $('#lensView').innerHTML = lens;
}
function bindProbeHover() {
  const box = $('#probe');
  box.addEventListener('mousemove', (e) => {
    const s = e.target.closest('.pc'); if (!s) return;
    const t = +s.dataset.t;
    if (t !== S.xrayPos) {
      S.xrayPos = t;
      box.querySelectorAll('.pc.sel').forEach((n) => n.classList.remove('sel'));
      s.classList.add('sel');
      renderXray(); dirty.att = true;
    }
  });
  box.addEventListener('mouseleave', () => { S.xrayPos = null; box.querySelectorAll('.pc.sel').forEach((n) => n.classList.remove('sel')); renderXray(); dirty.att = true; });
  const cv = $('#attArcs');
  cv.addEventListener('mousemove', attHover);
  cv.addEventListener('mouseleave', () => { S.hoverPos = null; dirty.att = true; });
}

// ------------------------------------------------------------------ neurons
function buildNeuronTabs() {
  const tabs = $('#neuronTabs'); tabs.innerHTML = '';
  if (!S.cfg) return;
  for (let l = 0; l < S.cfg.L; l++) {
    const b = el('button', 'tab' + (l === S.neuronLayer ? ' on' : ''), t('layer', { n: l + 1 }));
    b.onclick = () => { S.neuronLayer = l; S.neuronRank = null; buildNeuronTabs(); renderNeurons(true); };
    tabs.append(b);
  }
}
function renderNeurons(force) {
  const m = S.snap; if (!m || !m.neurons || !S.cfg) return;
  const { C } = S.cfg, H = 4 * C, T = m.T, l = S.neuronLayer;
  const off = l * T * H;
  const now = performance.now();
  if (!S.neuronRank || now - S.neuronRankAt > 4000 || force) {
    const score = [];
    for (let j = 0; j < H; j++) {
      let mx = -1e9, mean = 0, v = 0;
      for (let t = 0; t < T; t++) { const a = m.neurons[off + t * H + j]; mean += a; if (a > mx) mx = a; }
      mean /= T;
      for (let t = 0; t < T; t++) { const d = m.neurons[off + t * H + j] - mean; v += d * d; }
      score.push([j, Math.sqrt(v / T) * (mx > 0 ? 1 : 0.1)]);
    }
    score.sort((a, b) => b[1] - a[1]);
    S.neuronRank = score.slice(0, 12).map((s) => s[0]); S.neuronRankAt = now;
  }
  let html = '';
  for (const j of S.neuronRank) {
    let mx = 1e-6;
    for (let t = 0; t < T; t++) mx = Math.max(mx, m.neurons[off + t * H + j]);
    let row = '';
    for (let t = 0; t < T; t++) {
      const a = clamp(m.neurons[off + t * H + j] / mx, 0, 1), c = S.vocab[m.probeIds[t]];
      row += `<span style="--a:${a.toFixed(2)}">${c === '\n' ? '↵' : c === ' ' ? '&nbsp;' : esc(c)}</span>`;
    }
    html += `<div class="nrow"><span class="nid">L${l + 1}·N${j}</span><span class="ntext">${row}</span></div>`;
  }
  $('#neurons').innerHTML = html;
  $('#neuronSel').textContent = `${H} ${lang === 'zh' ? '个神经元 / 层' : 'neurons / layer'}`;
}

// ------------------------------------------------------------------ about
function aboutHTML() {
  $('#aboutBody').innerHTML = lang === 'zh' ? `
  <h2>GlassBox GPT 是什么？</h2>
  <p>这是一个<b>真正的 GPT</b>（和 ChatGPT 同一种架构：词嵌入 + 位置嵌入、多头因果自注意力、GELU 前馈网络、LayerNorm、残差连接），
  可以在浏览器里用本机 CPU 或 GPU <b>从随机权重开始实时训练</b>。</p>
  <p>训练在 Web Worker 里进行。CPU 支持多线程和 WASM SIMD，WebGPU 在显卡上执行前向传播、反向传播和 AdamW 更新。</p>
  <p>它最特别的地方是：<b>一切都是透明的</b>。你可以看到每一个注意力头在看哪里、每个字符的嵌入向量如何在空间中聚类、某个预测如何在每一层中逐渐成形（logit lens），以及哪些神经元变成了“空格探测器”或“行首探测器”。</p>
  <p>试试“两位数加法”数据集：模型只见过例子，从没被告诉过规则，而 10% 的题目从未出现在训练集中。观察它在这些没见过的题上的准确率从 0% 跳升——这就是“泛化”发生的瞬间。</p>
  <p>可以下载训练好的“大脑”(.gbx)，之后再加载继续训练或对话。</p>`
  : `
  <h2>What is this?</h2>
  <p>A <b>real GPT</b> — the same architecture family as ChatGPT (token + position embeddings, multi-head causal self-attention, GELU MLPs, LayerNorm, residual stream, tied output head) —
  small enough to be <b>trained from random weights, live, in your browser, on your CPU or GPU</b>.</p>
  <p>Training runs in a Web Worker. CPU training supports multiple threads and WASM SIMD. WebGPU runs the forward pass, backward pass and AdamW update on your graphics adapter.</p>
  <p>The point is that <b>nothing is hidden</b>: watch where every attention head looks, how character embeddings self-organise, how a single prediction forms layer by layer (logit lens), and which neurons turn into "space detectors" or "start-of-line detectors".</p>
  <p>Try the <b>Addition</b> dataset: the model only sees examples, never the rule, and 10% of all problems are held out. Watch accuracy on those never-seen sums climb from 0% — generalisation, happening in front of you.</p>
  <p>You can download the trained "brain" (.gbx) and load it later to keep training or chatting.</p>`;
}

// ------------------------------------------------------------------ main loop
function frame(now) {
  if (dirty.loss || dirty.all) { drawLoss(); dirty.loss = false; }
  if (dirty.acc || dirty.all) { drawAcc(); dirty.acc = false; }
  if (S.embVisible && (dirty.emb || dirty.all)) { dirty.emb = false; drawEmb(); }
  const scanning = S.running && !S.reducedMotion && S.hoverPos == null && S.xrayPos == null && (now - S.lastScan > 420);
  if (S.attVisible && (dirty.att || dirty.all || scanning)) { dirty.att = false; drawAtt(now); }
  dirty.all = false;
  requestAnimationFrame(frame);
}

function boot() {
  S.worker = new Worker(new URL('./trainer.worker.js', import.meta.url), { type: 'module' });
  S.worker.onmessage = onMessage;
  S.worker.onerror = (e) => { console.error(e); toast('Worker error: ' + (e.message || 'see console')); };
  fillSelects();
  setLR(PRESETS[S.preset].hp.lr);
  bindControls();
  bindProbeHover();
  applyLang();
  initRun(true);
  requestAnimationFrame(frame);
}
boot();
