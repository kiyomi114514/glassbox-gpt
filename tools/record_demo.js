// Records the final 1080p 30fps demo video (demo/glassbox-gpt-demo.mp4),
// GitHub README GIF (docs/demo.gif), and hero screenshot (docs_screenshot.png)
// from the live browser app via CDP + ffmpeg, with real WebGPU enabled.
// Usage: node tools/record_demo.js [url]
import { spawn, execFileSync } from 'node:child_process';
import { writeFileSync, mkdirSync, rmSync, existsSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const url = process.argv[2] || 'http://localhost:8080/';
const W = 1920, H = 1080;
const framesDir = join(root, 'demo', 'frames');
const outMp4 = join(root, 'demo', 'glassbox-gpt-demo.mp4');
const outGif = join(root, 'docs', 'demo.gif');
const outHero = join(root, 'docs_screenshot.png');

rmSync(framesDir, { recursive: true, force: true });
mkdirSync(framesDir, { recursive: true });
mkdirSync(join(root, 'docs'), { recursive: true });

const cands = [
  process.env.BROWSER,
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
].filter(Boolean);
const exe = cands.find((p) => existsSync(p));
if (!exe) throw new Error('No Edge/Chrome binary found');

const prof = join(tmpdir(), 'gbx-rec-' + Date.now());
mkdirSync(prof, { recursive: true });
const port = 9400 + Math.floor(Math.random() * 400);
const proc = spawn(exe, [
  '--headless=new',
  '--no-sandbox',
  '--enable-unsafe-webgpu',
  `--remote-debugging-port=${port}`,
  `--user-data-dir=${prof}`,
  `--window-size=${W},${H}`,
  '--no-first-run',
  '--hide-scrollbars',
  'about:blank',
], { stdio: 'ignore' });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let targets;
for (let i = 0; i < 60; i++) {
  try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); break; }
  catch { await sleep(200); }
}
const page = targets.find((t) => t.type === 'page');
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener('open', r));

let id = 0;
const pending = new Map();
const send = (method, params = {}) => new Promise((res) => {
  const i = ++id; pending.set(i, res);
  ws.send(JSON.stringify({ id: i, method, params }));
});
ws.addEventListener('message', (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m.result || m.error); pending.delete(m.id); }
});
const ev = async (expr) => {
  const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) console.warn('eval err:', r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result?.value;
};

await send('Runtime.enable');
await send('Page.enable');
await send('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false });
await send('Page.addScriptToEvaluateOnNewDocument', { source: `localStorage.setItem('gbx-lang','en');` });
await send('Page.navigate', { url });
await sleep(2600);

// Inject refined cinema title-card + subtitle overlay
await ev(`(() => {
  const st = document.createElement('style');
  st.textContent = \`
    #gbx-card {
      position: fixed; inset: 0; z-index: 9999; display: flex; flex-direction: column;
      align-items: center; justify-content: center; gap: 20px; text-align: center;
      background:
        radial-gradient(ellipse 65% 50% at 50% 36%, rgba(30, 56, 108, .55), transparent 70%),
        radial-gradient(ellipse 45% 40% at 25% 75%, rgba(155, 140, 255, .18), transparent 65%),
        radial-gradient(ellipse 45% 40% at 75% 75%, rgba(117, 230, 255, .16), transparent 65%),
        rgba(6, 9, 19, .96);
      backdrop-filter: blur(22px); opacity: 0; pointer-events: none; transition: opacity .45s ease;
      font-family: "Inter","SF Pro","Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
    }
    #gbx-card.on { opacity: 1; }
    #gbx-card .eyebrow {
      font-size: 14px; font-weight: 600; letter-spacing: .26em; text-transform: uppercase; color: #75e6ff;
      padding: 7px 18px; border-radius: 999px; border: 1px solid rgba(117,230,255,.38);
      background: rgba(117,230,255,.09); box-shadow: 0 0 24px rgba(117,230,255,.16);
    }
    #gbx-card h1 {
      margin: 0; font-size: 86px; font-weight: 800; letter-spacing: -.035em; color: #f6f9ff;
      text-shadow: 0 10px 40px rgba(0,0,0,.55);
    }
    #gbx-card h1 b {
      background: linear-gradient(90deg, #75e6ff, #9b8cff, #ff7ad9);
      -webkit-background-clip: text; background-clip: text; color: transparent;
    }
    #gbx-card .sub { font-size: 25px; font-weight: 500; color: #d6e2ff; max-width: 1080px; line-height: 1.48; }
    #gbx-card .subzh { font-size: 20px; color: #95a9d6; }
    #gbx-card .pills { display: flex; flex-wrap: wrap; justify-content: center; gap: 12px; margin-top: 12px; }
    #gbx-card .pills span {
      padding: 9px 18px; border-radius: 999px; font-size: 14px; font-weight: 600; color: #e8f1ff;
      background: rgba(255,255,255,.055); border: 1px solid rgba(160,195,255,.22);
      box-shadow: inset 0 1px 0 rgba(255,255,255,.12);
      font-family: "JetBrains Mono", Consolas, monospace;
    }
    #gbx-card .pills span.hi {
      color: #d9ffb3; border-color: rgba(182,255,110,.45);
      background: linear-gradient(90deg, rgba(117,230,255,.14), rgba(182,255,110,.16));
    }
    #gbx-cap {
      position: fixed; left: 50%; bottom: 26px; transform: translateX(-50%); z-index: 9998;
      display: flex; flex-direction: column; align-items: center; gap: 4px;
      padding: 13px 28px; border-radius: 16px;
      background: linear-gradient(180deg, rgba(11, 16, 33, .90), rgba(7, 10, 22, .94));
      backdrop-filter: blur(18px);
      border: 1px solid rgba(117, 230, 255, 0.30);
      box-shadow: inset 0 1px 0 rgba(255,255,255,.10), 0 14px 44px rgba(0,0,0,.62);
      opacity: 0; pointer-events: none; transition: opacity .3s ease;
      font-family: "Inter","SF Pro","Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
      max-width: 1480px; text-align: center;
    }
    #gbx-cap.on { opacity: 1; }
    #gbx-cap .en { font-size: 20px; font-weight: 600; color: #f3f7ff; letter-spacing: -.01em; }
    #gbx-cap .zh { font-size: 15px; color: #9eb3dc; }
  \`;
  document.head.append(st);
  const card = document.createElement('div'); card.id = 'gbx-card';
  document.body.append(card);
  const cap = document.createElement('div'); cap.id = 'gbx-cap';
  cap.innerHTML = '<div class="en"></div><div class="zh"></div>';
  document.body.append(cap);
  window.__setCard = (on, html='') => { if (html) card.innerHTML = html; card.classList.toggle('on', on); };
  window.__setCap = (en, zh='') => {
    cap.querySelector('.en').textContent = en || '';
    cap.querySelector('.zh').textContent = zh || '';
    cap.classList.toggle('on', Boolean(en || zh));
  };
  window.__scroll = (y) => window.scrollTo({ top: y, behavior: 'instant' });
})()`);

let frameIdx = 0;
async function grab(repeat = 1) {
  const shot = await send('Page.captureScreenshot', { format: 'jpeg', quality: 92 });
  const buf = Buffer.from(shot.data, 'base64');
  for (let r = 0; r < repeat; r++) {
    const fn = join(framesDir, `f_${String(++frameIdx).padStart(5, '0')}.jpg`);
    writeFileSync(fn, buf);
  }
}
async function recordSegment(durationMs, sampleEveryMs, repeatPerSample = 1, onTick = null) {
  const t0 = Date.now();
  let k = 0;
  while (Date.now() - t0 < durationMs) {
    const s0 = Date.now();
    if (onTick) await onTick(k, Date.now() - t0);
    await grab(repeatPerSample);
    k++;
    const rem = sampleEveryMs - (Date.now() - s0);
    if (rem > 10) await sleep(rem);
  }
}

const FPS = 15;
console.log('1) Intro title card...');
await ev(`window.__setCard(true, \`
  <div class="eyebrow">OPEN SOURCE · ZERO DEPENDENCIES</div>
  <h1>GlassBox <b>GPT</b></h1>
  <div class="sub">Watch a real Transformer train from scratch — live in your browser, with WebGPU &amp; WASM SIMD.</div>
  <div class="subzh">在浏览器里用纯 JavaScript 从零训练一个真 GPT · 支持 WebGPU 全平台显卡加速与全透明可解释性透视</div>
  <div class="pills">
    <span class="hi">WebGPU · AMD / NVIDIA / Apple M</span>
    <span>WASM 128-bit SIMD</span>
    <span>Hand-written Backprop</span>
    <span>Logit Lens &amp; X-Ray</span>
  </div>
\`)`);
await sleep(500);
await grab(38); // 2.5s

console.log('2) Live training from scratch: WASM SIMD → live switch to WebGPU...');
await ev(`window.__setCard(false); window.__scroll(0); window.__setCap(
  'Step 0 → Training from random noise with hand-written WASM 128-bit SIMD',
  '从完全随机的噪声起步 · 手写 WASM 128-bit SIMD 多线程实时训练，观察损失俯冲与字符星系聚类'
);`);
await sleep(300);
await recordSegment(9000, 150, 1);

// Live switch to WebGPU mid-training without losing weights!
const webgpuOk = await ev(`(() => {
  const sel = document.querySelector('#engine');
  const opt = sel && [...sel.options].find(o => o.value === 'webgpu' && !o.disabled);
  if (!opt) return false;
  sel.value = 'webgpu';
  sel.dispatchEvent(new Event('change'));
  return opt.textContent;
})()`);
console.log('WebGPU switch:', webgpuOk);
if (webgpuOk) {
  await ev(`window.__setCap(
    'Live switch → WebGPU (' + ${JSON.stringify(String(webgpuOk).replace(/^WebGPU\s*·\s*/i, ''))} + ') · Optimizer state preserved, speed skyrockets!',
    '训练中途无缝切换至 WebGPU 显卡加速（零丢权重）· 吞吐量瞬间飙升，语言快速成形'
  );`);
  await sleep(600);
  await recordSegment(11000, 140, 1);
} else {
  await recordSegment(9000, 140, 1);
}

// Capture crisp hero screenshot of the live GPU-accelerated dashboard (without caption overlay)
await ev(`window.__setCap('');`);
await sleep(200);
const heroPng = await send('Page.captureScreenshot', { format: 'png' });
writeFileSync(outHero, Buffer.from(heroPng.data, 'base64'));
console.log('Updated hero screenshot ->', outHero);

console.log('2.5) Live 3-backend Speed Benchmark modal...');
await ev(`window.__setCap(
  'Built-in Speed Benchmark — Pure JS vs Hand-written WASM SIMD vs WebGPU (live on AMD RX 5600 XT)',
  '内置三档算力现场跑分 · 同机实测 Pure JS / 手写 WASM SIMD / WebGPU 真实吞吐对比'
);`);
await ev(`document.querySelector('#benchBtn')?.click()`);
// Wait for benchmark rows to finish populating (all 3 backends)
for (let i = 0; i < 40; i++) {
  const done = await ev(`(() => {
    const dlg = document.querySelector('#benchDlg');
    const rows = dlg ? dlg.querySelectorAll('.bench-row').length : 0;
    const busy = dlg && dlg.dataset.running === '1';
    return rows >= 2 && !busy;
  })()`);
  await grab(2);
  if (done) break;
  await sleep(250);
}
await grab(24);
await ev(`document.querySelector('#benchDlg')?.close()`);
await sleep(250);

console.log('3) Load pre-trained Shakespeare (10,000 steps) & inspect Attention + X-Ray Logit Lens...');
await ev(`window.__setCap(
  'Pre-trained Shakespeare (10,000 steps) — Live Attention Arcs & Head Isolation',
  '一键加载 10,000 步莎士比亚大脑 · 观察清晰的注意力弧线与各个注意力头的分工'
);`);
await ev(`document.querySelector('#load-shakespeare')?.click()`);
await sleep(1600);
for (let y = 0; y <= 540; y += 60) { await ev(`window.__scroll(${y})`); await grab(1); }
await recordSegment(4500, 220, 2, async (k) => {
  if (k === 3) await ev(`document.querySelectorAll('.att-thumb')[2]?.click()`);
  if (k === 9) await ev(`document.querySelectorAll('.att-thumb')[5]?.click()`);
  if (k === 15) await ev(`document.querySelector('.att-all')?.click()`);
});

for (let y = 540; y <= 980; y += 55) { await ev(`window.__scroll(${y})`); await grab(1); }
await ev(`window.__setCap(
  'X-Ray & Logit Lens — Hover any character to see surprise & layer-by-layer guesses, or chat live',
  'X 光与实时对话 · 悬停字符查看惊讶度与逐层 Logit Lens 预测演化，随时输入提示词续写'
);`);
await ev(`(() => {
  const inp = document.querySelector('#prompt');
  if (inp) { inp.value = 'JULIET:\\nO Romeo, '; inp.dataset.auto = '0'; }
  document.querySelector('#go')?.click();
})()`);
const probePositions = [8, 13, 18, 24, 30, 36, 42, 46];
for (let i = 0; i < probePositions.length; i++) {
  await ev(`(() => {
    const pc = document.querySelectorAll('#probe .pc');
    const el = pc[${probePositions[i]}];
    if (el) el.dispatchEvent(new MouseEvent('mousemove', { bubbles: true }));
  })()`);
  await sleep(180);
  await grab(5);
}

console.log('4) Neuron Atlas...');
for (let y = 980; y <= 1450; y += 60) { await ev(`window.__scroll(${y})`); await grab(1); }
await ev(`window.__setCap(
  'Neuron Atlas — Self-emerging space, line-start & punctuation detectors',
  '神经元图谱 · 模型自发长出的空格、行首、标点与字符模式探测器'
);`);
await sleep(350);
await grab(16);
await ev(`document.querySelectorAll('#neuronTabs .tab')[1]?.click()`);
await sleep(250);
await grab(16);

console.log('5) Two-digit Addition (97.4% held-out exact match!)...');
await ev(`window.__scroll(0); window.__setCap(
  'Two-digit Addition (10% held out) — 97.4% exact match on unseen sums without ever being told what "+" means',
  '两位数加法顿悟测试 · 10% 题目从未参与训练，未见题目完全精确率高达 97.4%'
);`);
await ev(`document.querySelector('#load-addition')?.click()`);
await sleep(1600);
await ev(`if (!document.querySelector('#train').classList.contains('running')) document.querySelector('#train').click();`);
await sleep(3200);
const accTop = await ev(`(() => {
  const c = document.querySelector('#accCard');
  return c && !c.classList.contains('hidden') ? Math.max(0, c.getBoundingClientRect().top + window.scrollY - 120) : 600;
})()`);
await ev(`window.__scroll(${accTop})`);
await recordSegment(4200, 200, 2);

console.log('6) Bilingual Chinese UI + Pre-trained Tang Poetry live generation...');
await ev(`window.__scroll(0); window.__setCap(
  'Bilingual UI (EN / 中文) · Pre-trained Classical Tang Poetry (4,000 steps) composing live',
  '中英双语界面 · 一键加载 4,000 步全唐诗大脑，现场续写五/七言绝句'
);`);
await ev(`(() => {
  if (document.documentElement.lang !== 'zh-CN') document.querySelector('#lang')?.click();
  document.querySelector('#load-tang')?.click();
})()`);
await sleep(1800);
await ev(`(() => {
  const inp = document.querySelector('#prompt');
  if (inp) { inp.value = '明月'; inp.dataset.auto = '0'; }
  document.querySelector('#go')?.click();
})()`);
await sleep(1400);
const talkTop = await ev(`(() => {
  const c = document.querySelector('.c-talk');
  return c ? Math.max(0, c.getBoundingClientRect().top + window.scrollY - 220) : 700;
})()`);
await ev(`window.__scroll(${talkTop})`);
await grab(34);

console.log('7) Outro card...');
await ev(`window.__setCap(''); window.__setCard(true, \`
  <div class="eyebrow">RUN LOCALLY OR ON GITHUB PAGES</div>
  <h1>GlassBox <b>GPT</b></h1>
  <div class="sub">node serve.js  →  http://localhost:8080</div>
  <div class="subzh">WebGPU（AMD / NVIDIA / Apple M）· 手写 WASM SIMD · 纯 JS 反向传播 · 零依赖 · MIT 开源</div>
\`)`);
await sleep(450);
await grab(42);

console.log(`Captured ${frameIdx} frames (${(frameIdx / FPS).toFixed(1)}s at ${FPS}fps). Encoding MP4 & GIF...`);
ws.close();
proc.kill();

// Encode 1080p 30fps H.264 MP4
execFileSync('ffmpeg', [
  '-y',
  '-framerate', String(FPS),
  '-i', join(framesDir, 'f_%05d.jpg'),
  '-vf', 'fps=30,format=yuv420p',
  '-c:v', 'libx264',
  '-preset', 'medium',
  '-crf', '18',
  '-movflags', '+faststart',
  outMp4,
], { stdio: 'inherit' });

// Encode compact GitHub README GIF (live SIMD -> WebGPU acceleration + Attention)
const palette = join(framesDir, 'palette.png');
execFileSync('ffmpeg', [
  '-y',
  '-framerate', String(FPS),
  '-start_number', '42',
  '-i', join(framesDir, 'f_%05d.jpg'),
  '-t', '16',
  '-vf', 'fps=8,scale=960:-1:flags=lanczos,palettegen=max_colors=128',
  palette,
], { stdio: 'inherit' });
execFileSync('ffmpeg', [
  '-y',
  '-framerate', String(FPS),
  '-start_number', '42',
  '-i', join(framesDir, 'f_%05d.jpg'),
  '-i', palette,
  '-t', '16',
  '-lavfi', 'fps=8,scale=960:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4',
  outGif,
], { stdio: 'inherit' });

// Save 3 review stills into framesDir before cleanup if requested, or clean up
if (!process.env.KEEP_FRAMES) rmSync(framesDir, { recursive: true, force: true });
console.log('MP4:', outMp4, (statSync(outMp4).size / 1e6).toFixed(2) + ' MB');
console.log('GIF:', outGif, (statSync(outGif).size / 1e6).toFixed(2) + ' MB');
process.exit(0);
