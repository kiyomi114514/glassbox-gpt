// Node 22+, no packages. Set BROWSER to override the Chrome/Edge executable.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

async function verify(origin) {
  const { WebGPUGPT, probeWebGPU } = await import(origin + 'src/webgpu.js');
  const { GPT } = await import(origin + 'src/model.js');
  const { PRESETS } = await import(origin + 'src/datasets.js');
  const { verifyWorker } = await import(origin + 'test/webgpu_worker_check.js');
  const adapter = await probeWebGPU();
  if (!adapter.available) throw new Error(adapter.reason);
  console.log('WebGPU adapter', JSON.stringify(adapter));
  const cfg = { C: 24, NH: 3, L: 3, V: 19, T: 7 }, B = 3;
  const x = Int32Array.from({ length: B * cfg.T }, (_, i) => (7 * i + 3) % cfg.V);
  const y = Int32Array.from(x, i => (i + 3) % cfg.V);
  const cpu = new GPT(cfg, 7), mirror = new GPT(cfg, 7);
  const opts = { lr: 0.002, clip: 0.2 };
  function cpuStep() {
    cpu.zeroGrad();
    const loss = cpu.forward(x, y, B, cfg.T);
    cpu.backward();
    return { loss, gnorm: cpu.update(opts) };
  }
  function compare(a, b, limit, label) {
    let max = 0;
    for (let i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i] - b[i]));
    if (!(max < limit)) throw new Error(label + ' max abs diff ' + max);
    return max;
  }
  // Start with nonzero moments and distinct training and Adam counters.
  cpuStep();
  cpu.step += 100;
  const gpu = await WebGPUGPT.create(cfg, B);
  const parity = [];
  try {
    gpu.syncFromCPU(cpu);
    for (let k = 0; k < 2; k++) {
      const ref = cpuStep(), got = await gpu.trainStep(x, y, opts);
      await gpu.syncToCPU(mirror);
      const enc = gpu.device.createCommandEncoder();
      enc.copyBufferToBuffer(gpu.b.grads, 0, gpu.b.paramRead, 0, cpu.grads.byteLength);
      gpu.device.queue.submit([enc.finish()]);
      await gpu.b.paramRead.mapAsync(GPUMapMode.READ);
      const gradDiff = compare(cpu.grads, new Float32Array(gpu.b.paramRead.getMappedRange()), 1e-4, 'raw gradients');
      gpu.b.paramRead.unmap();
      if (mirror.step !== cpu.step || mirror.adamStep !== cpu.adamStep) throw new Error('Optimizer clock mismatch');
      parity.push({
        grads: gradDiff,
        loss: compare([ref.loss], [got.loss], 1e-4, 'loss'),
        norm: compare([ref.gnorm], [got.gnorm], 1e-4, 'gradient norm'),
        params: compare(cpu.params, mirror.params, 1e-3, 'parameters'),
        m: compare(cpu.m, mirror.m, 1e-5, 'first moment'),
        v: compare(cpu.v, mirror.v, 1e-6, 'second moment'),
      });
    }
  } finally { gpu.destroy(); }
  const throughput = {};
  for (const key of ['tiny', 'medium', 'large']) {
    const cfg = { ...PRESETS[key].cfg, V: 65 };
    const batch = adapter.isFallback ? 2 : PRESETS[key].hp.batch;
    const trainer = await WebGPUGPT.create(cfg, batch);
    try {
      trainer.syncFromCPU(new GPT(cfg, 1));
      const ids = Int32Array.from({ length: batch * cfg.T }, (_, i) => i % 65);
      await trainer.trainStep(ids, ids);
      const start = performance.now();
      for (let i = 0; i < 3; i++) await trainer.trainStep(ids, ids);
      throughput[key] = Math.round(3 * ids.length * 1000 / (performance.now() - start));
    } finally { trainer.destroy(); }
  }
  const worker = await verifyWorker(adapter.isFallback);
  return { adapter, parity, batch: adapter.isFallback ? 2 : PRESETS.tiny.hp.batch, tokensPerSecond: throughput, worker };
}

const candidates = [process.env.BROWSER,
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  '/usr/bin/google-chrome', '/usr/bin/chromium',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'];
const exe = candidates.find(p => p && existsSync(p));
assert.ok(exe, 'Set BROWSER to an installed Edge or Chrome executable');
const profile = await mkdtemp(join(tmpdir(), 'gbx-webgpu-'));
let loaded = false;
const server = createServer(async (req, res) => {
  if (req.url === '/ready') { loaded = true; return res.writeHead(204).end(); }
  if (req.url === '/') return res.writeHead(200, { 'Content-Type': 'text/html' }).end(
    '<title>WebGPU test</title><script type="module">window.verify = ' + verify.toString() + '; fetch("/ready");</script>');
  if (!/^\/src\/[a-z_.]+\.js$/.test(req.url) && req.url !== '/test/webgpu_worker_check.js') return res.writeHead(404).end();
  try {
    const body = await readFile(new URL('..' + req.url, import.meta.url));
    res.writeHead(200, { 'Content-Type': 'text/javascript' }).end(body);
  } catch { res.writeHead(404).end(); }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const url = 'http://127.0.0.1:' + server.address().port + '/';
const browser = spawn(exe, ['--headless=new', '--enable-unsafe-webgpu', '--no-first-run',
  ...(process.env.GBX_CDP_NO_SANDBOX === '1' ? ['--no-sandbox'] : []),
  '--remote-debugging-port=0', '--user-data-dir=' + profile, url], { stdio: ['ignore', 'ignore', 'inherit'] });
const exited = new Promise(resolve => browser.once('exit', resolve));
let ws;
try {
  let page;
  for (let i = 0; i < 100 && !(page && loaded); i++) {
    if (browser.exitCode != null) throw new Error('Browser exited with ' + browser.exitCode);
    try {
      const port = parseInt(await readFile(join(profile, 'DevToolsActivePort'), 'utf8'), 10);
      const pages = await (await fetch('http://127.0.0.1:' + port + '/json/list')).json();
      page = pages.find(t => t.type === 'page' && t.url === url);
    } catch { /* Browser is starting. */ }
    if (!page || !loaded) await delay(200);
  }
  assert.ok(page && loaded, 'Timed out waiting for the local verification page');
  ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
  const reply = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('WebGPU test timed out')), 240000);
    ws.onclose = () => { clearTimeout(timer); reject(new Error('CDP disconnected')); };
    ws.onmessage = ({ data }) => {
      const m = JSON.parse(data);
      if (m.method === 'Runtime.consoleAPICalled') console.log(...m.params.args.map(arg => arg.value));
      if (m.id === 2) { clearTimeout(timer); resolve(m); }
    };
    ws.send(JSON.stringify({ id: 1, method: 'Runtime.enable' }));
    ws.send(JSON.stringify({ id: 2, method: 'Runtime.evaluate',
      params: { expression: 'window.verify(location.href)',
        awaitPromise: true, returnByValue: true } }));
  });
  if (reply.error || reply.result.exceptionDetails) throw new Error(reply.error?.message ||
    reply.result.exceptionDetails.exception?.description || reply.result.exceptionDetails.text);
  console.log(JSON.stringify(reply.result.result.value, null, 2));
} finally {
  ws?.close();
  browser.kill();
  await exited;
  server.closeAllConnections();
  server.close();
  assert.ok(dirname(resolve(profile)) === resolve(tmpdir()) && basename(profile).startsWith('gbx-webgpu-'));
  await rm(profile, { recursive: true, force: true, maxRetries: 8, retryDelay: 250 });
}
