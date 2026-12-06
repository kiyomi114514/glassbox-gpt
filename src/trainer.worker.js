// Trainer worker: owns the model, the data, the optimizer and the training loop.
// Streams live "glass box" snapshots of the model's internals back to the UI.
import { GPT, CharTokenizer, generate, mulberry32 } from './model.js';
import { WebGPUGPT, probeWebGPU } from './webgpu.js';
import { isWasmSimdSupported } from './wasm_simd.js';
import { PRESETS } from './datasets.js';

let gpu = null, engine = 'auto';
const pendingBatches = [];
const wasmSimd = isWasmSimdSupported();
const cpuDefault = wasmSimd ? 'wasm-simd' : 'cpu-js';
const capabilities = probeWebGPU().then(webgpu => {
  self.postMessage({ type: 'capabilities', webgpu, wasmSimd });
  return webgpu;
});
const currentStep = () => gpu?.step ?? model.step;

let model = null, tok = null, train = null, val = null, ds = null;
const defaults = { lr: 3e-3, batch: 16, warmup: 60, wd: 0.01 };
let hp = defaults;
let running = false, threads = 1, helpers = [], rand = mulberry32(1234);
let probeIds = [], probeText = '', lossHist = [], valHist = [];
let lastSnap = 0, lastSample = 0, lastVal = 0, lastEval = 0, tokensSeen = 0;
let pcaVecs = null, evalSet = null, genSeed = 1;
let rate;
let busy = false, scheduled = false;
let runId = 0;
const controls = [], localBatch = {}, valBatch = {};

const post = (m, tr) => self.postMessage({ runId, ...m }, tr || []);

// ---------------------------------------------------------------- setup
function setupHelpers(n, reset = false) {
  if (!Number.isSafeInteger(n) || n < 1) throw new Error('Invalid thread count');
  const count = gpu ? 0 : Math.min(n, hp.batch) - 1;
  for (const h of helpers.splice(reset ? 0 : count)) {
    if (h.pending) h.pending.reject(new Error('Gradient helper stopped'));
    h.w.terminate();
  }
  threads = n;
  while (helpers.length < count) {
    const w = new Worker(new URL('./grad.worker.js', import.meta.url), { type: 'module' });
    const h = { w, pending: null, error: null, buffer: null, batch: {} };
    const fail = (message) => {
      h.error = new Error(message);
      if (h.pending) { h.pending.reject(h.error); h.pending = null; }
    };
    w.onerror = (e) => fail(e.message || 'Gradient helper failed');
    w.onmessageerror = () => fail('Unreadable gradient reply');
    w.onmessage = ({ data }) => {
      if (data.type === 'ready') return;
      if (!h.pending || data.type !== 'grad' || data.id !== h.pending.id) { fail('Unexpected gradient reply'); return; }
      h.buffer = data.buffer;
      h.batch = { x: data.x, y: data.y };
      h.pending.resolve(data.loss);
      h.pending = null;
    };
    helpers.push(h);
    w.postMessage({ type: 'init', cfg: model.cfg, backend: model.backend });
  }
}

// Keep input batches since the last atomic CPU snapshot. A lost device cannot
// be read back, but these updates can be replayed using the saved Adam state.
function discardGPU() {
  const old = gpu;
  gpu = null;
  old?.destroy();
  pendingBatches.length = 0;
}

function runBatch({ x, y, opts }) {
  model.zeroGrad();
  const loss = model.forward(x, y, x.length / model.cfg.T, model.cfg.T);
  model.backward();
  return { loss, lr: opts.lr, gnorm: model.update(opts) };
}

function fallback(error) {
  model.setBackend(cpuDefault);
  for (const batch of pendingBatches) runBatch(batch);
  discardGPU();
  setupHelpers(threads, true);
  post({ type: 'backend', backend: model.backend, warning: error.message });
}

async function syncCPU() {
  if (!gpu || !pendingBatches.length) return;
  try {
    await gpu.syncToCPU(model);
    pendingBatches.length = 0;
  } catch (e) { fallback(e); }
}

async function selectEngine(request) {
  const info = await capabilities;
  const larger = ['medium', 'large'].some(key =>
    Object.entries(PRESETS[key].cfg).every(([k, v]) => model.cfg[k] === v));
  const useGPU = request === 'webgpu' || (request === 'auto' && larger && info.available && !info.isFallback);
  engine = request;
  if (gpu && (!useGPU || gpu.B !== hp.batch)) {
    await syncCPU();
    discardGPU();
  }
  model.setBackend(request === 'cpu-js' ? request : cpuDefault);
  if (useGPU && !gpu) {
    try {
      if (!info.available) throw new Error(info.reason);
      if (model.F !== Float32Array) throw new Error('WebGPU requires float32 weights');
      const deviceModel = await WebGPUGPT.create(model.cfg, hp.batch);
      gpu = deviceModel;
      if (request === 'auto' && gpu.adapterInfo.isFallback) throw new Error('WebGPU returned a software adapter');
      gpu.syncFromCPU(model);
      const deviceError = reason => {
        if (gpu === deviceModel) enqueue({ type: 'deviceLost', owner: deviceModel, reason });
      };
      gpu.device.lost.then(info => deviceError(info.message));
      gpu.device.addEventListener('uncapturederror', event => {
        event.preventDefault();
        deviceError(event.error.message);
      });
    } catch (e) { fallback(e); return; }
  }
  setupHelpers(threads, true);
  post({ type: 'backend', backend: gpu ? 'webgpu' : model.backend });
}

function hyperparameters(previous, changes) {
  const next = { ...previous, ...changes };
  if (!Number.isSafeInteger(next.batch) || next.batch < 1 ||
      ![next.lr, next.wd, next.warmup].every(v => Number.isFinite(v) && v >= 0)) throw new Error('Invalid training settings');
  return next;
}

function resetMetrics() {
  lossHist = []; valHist = []; tokensSeen = 0; pcaVecs = null; genSeed = 1;
  nextMilestone = milestones.findIndex(s => s > model.step);
  if (nextMilestone < 0) nextMilestone = milestones.length;
  lastSnap = lastSample = lastVal = lastEval = performance.now();
  rate = { t: performance.now(), steps: 0, sps: 0, tps: 0, tokens: 0 };
}

async function init(msg) {
  const { text, valText, ...metadata } = msg.dataset;
  const tokenizer = new CharTokenizer(text + (valText || ''));
  const data = Int32Array.from(tokenizer.encode(text));
  const split = valText ? data.length : Math.floor(data.length * 0.9);
  const cfg = msg.checkpoint?.cfg ?? { ...msg.cfg, V: tokenizer.size };
  const settings = hyperparameters(defaults, msg.hp);
  if (split <= cfg.T) throw new Error('Training text is too short for this context length');
  const validation = valText ? Int32Array.from(tokenizer.encode(valText)) : data.subarray(split);
  model = msg.checkpoint ? restoreModel(msg.checkpoint, tokenizer, split) : new GPT(cfg, msg.seed ?? 1337);
  discardGPU();
  runId = msg.runId;
  ds = metadata; tok = tokenizer; train = data.subarray(0, split); val = validation;
  evalSet = ds.evalSet || null;
  hp = settings;
  rand = mulberry32(1234);
  resetMetrics();
  setProbe(msg.probe || ds.probe);
  threads = Math.max(1, msg.threads || 1);
  await selectEngine(msg.engine ?? engine);
  post({ type: 'ready', vocab: tok.chars, numParams: model.numParams, cfg, trainTokens: train.length,
    threads, step: model.step, imported: !!msg.checkpoint });
  snapshot();
  pushSample(true);
  if (msg.checkpoint && evalSet) runEval();
  if (msg.running) { running = true; schedule(); }
}

function restoreModel(checkpoint, tokenizer, trainLength) {
  if (!Array.isArray(checkpoint.vocab) || checkpoint.vocab.length !== tokenizer.size ||
      checkpoint.vocab.some((ch, i) => ch !== tokenizer.chars[i])) {
    throw new Error('This checkpoint was trained on a different vocabulary/dataset.');
  }
  if (checkpoint.cfg.V !== tokenizer.size || checkpoint.cfg.T >= trainLength) throw new Error('Checkpoint dimensions do not match the dataset');
  return GPT.deserialize(checkpoint);
}

function setProbe(text) {
  probeIds = tok.encode(text || '').slice(-model.cfg.T);
  if (probeIds.length < 2) probeIds = tok.encode(ds.probe || '').slice(-model.cfg.T);
  if (!probeIds.length) probeIds = Array.from(train.subarray(0, model.cfg.T));
  probeText = tok.decode(probeIds);
}

function getBatch(batch, src, B, T, random) {
  if (batch.x?.length !== B * T) {
    batch.x = new Int32Array(B * T); batch.y = new Int32Array(B * T);
  }
  for (let b = 0; b < B; b++) {
    const o = Math.floor(random() * (src.length - T));
    for (let t = 0; t < T; t++) { batch.x[b * T + t] = src[o + t]; batch.y[b * T + t] = src[o + t + 1]; }
  }
  return batch;
}

// The same transfer buffer carries weights out and gradients back. Every
// committed step changes the weights; each active shard needs that new version.
function requestGrad(h, B, T) {
  return new Promise((resolve, reject) => {
    if (h.error) { reject(h.error); return; }
    const { x, y } = getBatch(h.batch, train, B, T, rand);
    if (!h.buffer) h.buffer = new model.F(model.numParams);
    h.buffer.set(model.params);
    h.pending = { id: model.step, resolve, reject };
    h.w.postMessage({ type: 'grad', id: model.step, buffer: h.buffer, x, y, B, T },
      [h.buffer.buffer, x.buffer, y.buffer]);
  });
}

async function localGradient(B, T) {
  const { x, y } = getBatch(localBatch, train, B, T, rand);
  model.zeroGrad();
  const loss = model.forward(x, y, B, T);
  model.backward();
  return loss;
}

// ---------------------------------------------------------------- one optimisation step
async function cpuStep() {
  const T = model.cfg.T, B = hp.batch, shards = Math.min(threads, B);
  const base = Math.floor(B / shards), extra = B % shards;
  const jobs = [];
  for (let i = 0; i < shards - 1; i++) jobs.push(requestGrad(helpers[i], base + (i < extra ? 1 : 0), T));
  jobs.push(localGradient(base, T));
  const losses = await Promise.all(jobs);
  let loss = losses[shards - 1];
  if (shards > 1) {
    const g = model.grads, weight = base / B;
    loss *= weight;
    for (let i = 0; i < g.length; i++) g[i] *= weight;
    for (let j = 0; j < shards - 1; j++) {
      const s = (base + (j < extra ? 1 : 0)) / B, rg = helpers[j].buffer;
      for (let i = 0; i < g.length; i++) g[i] += rg[i] * s;
      loss += losses[j] * s;
    }
  }
  const lr = hp.lr * Math.min(1, (model.step + 1) / hp.warmup);
  const gnorm = model.update({ lr, wd: hp.wd });
  return { loss, gnorm, lr };
}

async function step() {
  let result;
  if (gpu) {
    const { x, y } = getBatch({}, train, hp.batch, model.cfg.T, rand);
    const opts = { lr: hp.lr * Math.min(1, (gpu.step + 1) / hp.warmup), wd: hp.wd };
    try {
      result = await gpu.trainStep(x, y, opts);
      pendingBatches.push({ x, y, opts });
    } catch (err) {
      fallback(err);
      result = runBatch({ x, y, opts });
    }
  } else {
    result = await cpuStep();
  }
  tokensSeen += hp.batch * model.cfg.T;
  lossHist.push([currentStep(), result.loss]);
  return result;
}

function valLoss(nb = 4) {
  if (val.length <= model.cfg.T) return null;
  const T = model.cfg.T;
  const random = mulberry32(99);
  let s = 0;
  for (let i = 0; i < nb; i++) { const { x, y } = getBatch(valBatch, val, 8, T, random); s += model.forward(x, y, 8, T); }
  return s / nb;
}

// ---------------------------------------------------------------- introspection
function pca2(wte, V, C) {
  // mean-center, power-iterate top-2 principal axes (warm-started for temporal stability)
  const mean = new Float64Array(C);
  for (let v = 0; v < V; v++) for (let c = 0; c < C; c++) mean[c] += wte[v * C + c] / V;
  const X = new Float64Array(V * C);
  for (let v = 0; v < V; v++) for (let c = 0; c < C; c++) X[v * C + c] = wte[v * C + c] - mean[c];
  const cov = new Float64Array(C * C);
  for (let v = 0; v < V; v++) for (let i = 0; i < C; i++) { const xi = X[v * C + i]; for (let j = 0; j < C; j++) cov[i * C + j] += xi * X[v * C + j]; }
  const vecs = [];
  for (let k = 0; k < 2; k++) {
    let q = pcaVecs ? Float64Array.from(pcaVecs[k]) : Float64Array.from({ length: C }, (_, i) => Math.sin(i * (k + 1) + 1));
    for (let it = 0; it < 40; it++) {
      const nq = new Float64Array(C);
      for (let i = 0; i < C; i++) { let s = 0; for (let j = 0; j < C; j++) s += cov[i * C + j] * q[j]; nq[i] = s; }
      for (const pv of vecs) { let d = 0; for (let i = 0; i < C; i++) d += nq[i] * pv[i]; for (let i = 0; i < C; i++) nq[i] -= d * pv[i]; }
      let n = 0; for (let i = 0; i < C; i++) n += nq[i] * nq[i]; n = Math.sqrt(n) || 1;
      for (let i = 0; i < C; i++) nq[i] /= n;
      q = nq;
    }
    if (pcaVecs) { let d = 0; for (let i = 0; i < C; i++) d += q[i] * pcaVecs[k][i]; if (d < 0) for (let i = 0; i < C; i++) q[i] = -q[i]; }
    vecs.push(q);
  }
  pcaVecs = vecs;
  const xy = new Float32Array(V * 2);
  for (let v = 0; v < V; v++) for (let k = 0; k < 2; k++) { let s = 0; for (let c = 0; c < C; c++) s += X[v * C + c] * vecs[k][c]; xy[v * 2 + k] = s; }
  return xy;
}

function snapshot() {
  const { L, NH, C, V } = model.cfg;
  const T = probeIds.length;
  const x = Int32Array.from(probeIds);
  const y = new Int32Array(T);
  for (let t = 0; t < T - 1; t++) y[t] = probeIds[t + 1];
  y[T - 1] = probeIds[T - 1];
  model.forward(x, y, 1, T);
  const a = model._last.A.v;
  const att = Float32Array.from(a.att.subarray(0, L * NH * T * T));
  const surprise = Float32Array.from(a.losses.subarray(0, T));
  const K = Math.min(V, TOPK);
  // top-K next-token predictions per position, final layer + logit lens at every depth
  const topIdx = new Int32Array((L + 2) * T * K), topP = new Float32Array((L + 2) * T * K);
  const tgtP = new Float32Array((L + 2) * T); // probability given to the true next char, per depth
  const fill = (row, probs) => {
    const idx = topk(probs, K);
    for (let k = 0; k < K; k++) { topIdx[row * K + k] = idx[k]; topP[row * K + k] = probs[idx[k]]; }
  };
  for (let t = 0; t < T; t++) {
    const pr = a.probs.subarray(t * V, (t + 1) * V);
    fill((L + 1) * T + t, pr); tgtP[(L + 1) * T + t] = pr[y[t]];
  }
  let neurons = null;
  if (wantNeurons) neurons = Float32Array.from(a.fch_gelu.subarray(0, L * T * 4 * C));
  for (let t = 0; t < T; t++) {
    const lens = model.logitLens(t);
    for (let l = 0; l <= L; l++) { fill(l * T + t, lens[l]); tgtP[l * T + t] = lens[l][y[t]]; }
  }
  // rows 0..L : logit lens (embeddings, after block 1..L) ; row L+1 : actual output (after final LN)
  const emb = pca2(model.p.wte, V, C);
  const tr = [att.buffer, surprise.buffer, topIdx.buffer, topP.buffer, tgtP.buffer, emb.buffer];
  if (neurons) tr.push(neurons.buffer);
  post({ type: 'snapshot', step: model.step, probeText, probeIds, T, K, att, surprise, topIdx, topP, tgtP, neurons, emb }, tr);
}

const TOPK = 8;
let wantNeurons = false;
function topk(p, k) {
  const idx = [];
  for (let i = 0; i < p.length; i++) {
    if (idx.length < k) { idx.push(i); idx.sort((a, b) => p[b] - p[a]); }
    else if (p[i] > p[idx[k - 1]]) { idx[k - 1] = i; idx.sort((a, b) => p[b] - p[a]); }
  }
  return idx;
}

function pushSample(force) {
  const n = ds.sampleLen || 240;
  const prompt = tok.encode(ds.samplePrompt || '\n');
  const out = generate(model, prompt, n, { temperature: 0.8, rand: mulberry32(genSeed++) });
  const text = tok.decode(prompt) + tok.decode(out);
  const milestone = force || shouldMilestone(model.step);
  post({ type: 'sample', step: model.step, text, milestone });
}
const milestones = [0, 25, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000, 7500, 10000, 15000, 20000];
let nextMilestone = 1;
function shouldMilestone(s) {
  if (nextMilestone < milestones.length && s >= milestones[nextMilestone]) {
    while (nextMilestone < milestones.length && s >= milestones[nextMilestone]) nextMilestone++;
    return true;
  }
  return false;
}

function runEval() {
  if (!evalSet?.length) return;
  // exact-match accuracy with greedy decoding: "a+b=" -> answer + "\n"
  const items = evalSet.slice(0, 60);
  let correct = 0;
  const examples = [];
  for (const [q, ans] of items) {
    const out = tok.decode(generate(model, tok.encode('\n' + q), ans.length + 1, { temperature: 0 }));
    const got = out.split('\n')[0];
    const okk = got === ans;
    if (okk) correct++;
    if (examples.length < 8) examples.push({ q, ans, got, ok: okk });
  }
  const acc = correct / items.length;
  post({ type: 'eval', step: model.step, acc, examples });
}

// ---------------------------------------------------------------- loop
function schedule() {
  if (running && !busy && !scheduled) { scheduled = true; setTimeout(tick, 0); }
}

async function tick() {
  scheduled = false;
  if (!running || busy) return;
  busy = true;
  try {
    const t0 = performance.now();
    let r;
    do {
      r = await step();
      rate.steps++; rate.tokens += hp.batch * model.cfg.T;
    } while (!controls.length && performance.now() - t0 < 60);
    const now = performance.now();
    if (now - rate.t > 1000) {
      rate.sps = rate.steps * 1000 / (now - rate.t);
      rate.tps = rate.tokens * 1000 / (now - rate.t);
      rate.t = now; rate.steps = rate.tokens = 0;
    }
    const inspect = now - lastSnap > 350 || now - lastSample > 2200 ||
      now - lastVal > 2500 || (evalSet && now - lastEval > 3000) || shouldPeekMilestone();
    if ((!controls.length && inspect) || pendingBatches.length >= 32) await syncCPU();
    if (!controls.length && now - lastVal > 2500) {
      const v = valLoss();
      if (v != null) {
        if (valHist.length >= 1024) valHist = valHist.filter((_, i) => i % 2 === 0);
        valHist.push([model.step, v]);
      }
      lastVal = performance.now();
    }
    post({ type: 'stats', step: currentStep(), loss: r.loss, gnorm: r.gnorm, lr: r.lr, sps: rate.sps, tps: rate.tps, tokens: tokensSeen,
      val: valHist.length ? valHist[valHist.length - 1][1] : null, lossHist: lossHist.splice(0), valHist });
    if (!controls.length) {
      if (now - lastSnap > 350) { snapshot(); lastSnap = performance.now(); }
      if (now - lastSample > 2200 || shouldPeekMilestone()) { pushSample(); lastSample = performance.now(); }
      if (evalSet && now - lastEval > 3000) { runEval(); lastEval = performance.now(); }
    }
  } catch (e) {
    running = false;
    setupHelpers(1);
    post({ type: 'error', message: e.message });
  } finally {
    busy = false;
    await drain();
  }
}
function shouldPeekMilestone() { return nextMilestone < milestones.length && currentStep() >= milestones[nextMilestone]; }

// ---------------------------------------------------------------- interactive tools
function completeText(prompt, n, temperature, seed) {
  const ids = tok.encode(prompt);
  const out = generate(model, ids.length ? ids : [0], n, { temperature, rand: mulberry32(seed ?? 7) });
  return tok.decode(out);
}

async function benchmark() {
  const cfg = { ...PRESETS.tiny.cfg, V: 65 }, B = 16, warmup = 2, timed = 6;
  const random = mulberry32(7);
  const ids = Int32Array.from({ length: B * cfg.T + 1 }, () => Math.floor(random() * cfg.V));
  const x = ids.subarray(0, -1), y = ids.subarray(1);
  const results = [], errors = [];
  const report = (active, done = false) => post({ type: 'benchmarkResult', active, done, results, errors });
  const started = performance.now();
  // drain() holds the training loop between committed steps. Keep the user's
  // model, optimizer, GPU, helpers, random stream and run/pause intent intact.
  try {
    const backends = [['cpu-js', 'Pure JS']];
    if (wasmSimd) backends.push(['wasm-simd', 'WASM SIMD']);
    if ((await capabilities).available) backends.push(['webgpu', 'WebGPU']);
    for (const [id, label] of backends) {
      report(id);
      let device = null;
      try {
        const cpu = new GPT(cfg, 1, id === 'webgpu' ? 'cpu-js' : id);
        if (id === 'webgpu') {
          device = await WebGPUGPT.create(cfg, B);
          device.syncFromCPU(cpu);
        }
        const opts = { lr: PRESETS.tiny.hp.lr };
        let start;
        for (let i = 0; i < warmup + timed; i++) {
          if (i === warmup) start = performance.now();
          if (device) await device.trainStep(x, y, opts);
          else {
            cpu.zeroGrad();
            cpu.forward(x, y, B, cfg.T);
            cpu.backward();
            cpu.update(opts);
          }
        }
        const msPerStep = (performance.now() - start) / timed;
        const tps = B * cfg.T * 1000 / msPerStep;
        results.push({ id, label, tps, msPerStep, speedup: tps / (results[0]?.tps ?? tps) });
      } catch (e) {
        errors.push({ id, label, message: e.message });
        if (id === 'cpu-js') break; // The comparison needs a reference measurement.
      } finally { device?.destroy(); }
    }
  } catch (e) {
    errors.push({ message: e.message });
  } finally {
    if (running && rate) rate.t += performance.now() - started;
    report(null, true);
  }
}

async function command(m) {
  if (m.type === 'benchmark') { await benchmark(); return; }
  if (m.type === 'deviceLost') {
    if (gpu === m.owner) fallback(new Error(m.reason || 'WebGPU device lost'));
    return;
  }
  if (m.type === 'engine') {
    if (model) await selectEngine(m.engine);
    else engine = m.engine;
    return;
  }
  if (['pause', 'probe', 'complete', 'snapshot', 'neurons', 'export'].includes(m.type)) await syncCPU();
  if (!model && m.type !== 'init') { if (m.type === 'neurons') wantNeurons = !!m.on; return; }
  switch (m.type) {
    case 'init': running = false; await init(m); break;
    case 'start': if (!running) { rate.t = performance.now(); rate.steps = rate.tokens = 0; running = true; schedule(); } break;
    case 'pause': running = false; break;
    case 'probe': setProbe(m.text); snapshot(); break;
    case 'hp': {
      const previous = hp.batch;
      hp = hyperparameters(hp, m.hp);
      if (hp.batch !== previous) await selectEngine(engine);
      break;
    }
    case 'threads': if (m.threads !== threads) setupHelpers(Math.max(1, m.threads)); post({ type: 'threads', threads }); break;
    case 'complete': post({ type: 'completion', id: m.id, text: completeText(m.prompt, m.n ?? 200, m.temperature ?? 0.8, m.seed) }); break;
    case 'snapshot': snapshot(); break;
    case 'neurons':
      if (wantNeurons !== !!m.on) { wantNeurons = !!m.on; snapshot(); }
      break;
    case 'export': {
      const params = model.params.slice();
      post({ type: 'export', cfg: model.cfg, step: model.step, vocab: tok.chars, params, dataset: ds.name }, [params.buffer]);
      break;
    }
    case 'import': {
      running = false;
      const cfg = m.cfg;
      model = restoreModel(m, tok, train.length);
      discardGPU();
      resetMetrics(); setProbe(probeText);
      await selectEngine(engine);
      post({ type: 'ready', vocab: tok.chars, numParams: model.numParams, cfg, trainTokens: train.length, threads, step: model.step, imported: true });
      snapshot(); pushSample(true);
      if (evalSet) runEval();
      break;
    }
  }
}

// GPU readbacks and helper jobs yield to the event loop. Serialize all controls
// with training, including controls arriving while an earlier command awaits.
async function drain() {
  if (busy) return;
  busy = true;
  try {
    while (controls.length) {
      const m = controls.shift();
      try { await command(m); }
      catch (e) { post({ type: 'error', runId: m.runId ?? runId, message: e.message }); }
    }
  } finally {
    busy = false;
    schedule();
  }
}
function enqueue(m) {
  controls.push(m);
  void drain();
}
self.onmessage = ({ data }) => enqueue(data);
