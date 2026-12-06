// Trainer worker: owns the model, the data, the optimizer and the training loop.
// Streams live "glass box" snapshots of the model's internals back to the UI.
import { GPT, CharTokenizer, generate, mulberry32, sampleFrom } from './model.js';

let model = null, tok = null, train = null, val = null, ds = null;
let hp = { lr: 3e-3, batch: 16, warmup: 60, wd: 0.01 };
let running = false, threads = 1, helpers = [], rand = mulberry32(1234);
let probeIds = [], probeText = '', lossHist = [], valHist = [], sampleTimeline = [];
let lastSnap = 0, lastSample = 0, lastVal = 0, lastEval = 0, tokensSeen = 0;
let pcaVecs = null, evalSet = null, accHist = [], genSeed = 1;
let rate = { t: 0, steps: 0, sps: 0, tps: 0 };
let loopToken = 0;

const post = (m, tr) => self.postMessage(m, tr || []);

// ---------------------------------------------------------------- setup
function setupHelpers(n) {
  for (const h of helpers) h.w.terminate();
  helpers = [];
  for (let i = 0; i < n - 1; i++) {
    const w = new Worker(new URL('./grad.worker.js', import.meta.url), { type: 'module' });
    const h = { w, pending: null };
    w.onmessage = (e) => { if (e.data.type === 'grad' && h.pending) { const p = h.pending; h.pending = null; p(e.data); } };
    w.postMessage({ type: 'init', cfg: model.cfg });
    helpers.push(h);
  }
  threads = n;
}

function init(msg) {
  ds = msg.dataset;
  tok = new CharTokenizer(ds.text + (ds.valText || ''));
  if (ds.valText) {
    train = Int32Array.from(tok.encode(ds.text)); val = Int32Array.from(tok.encode(ds.valText));
  } else {
    const data = Int32Array.from(tok.encode(ds.text));
    const split = Math.floor(data.length * 0.9);
    train = data.subarray(0, split); val = data.subarray(split);
  }
  evalSet = ds.evalSet || null;
  const cfg = { ...msg.cfg, V: tok.size };
  model = new GPT(cfg, msg.seed || 1337);
  hp = { ...hp, ...msg.hp };
  lossHist = []; valHist = []; sampleTimeline = []; accHist = []; tokensSeen = 0; pcaVecs = null; nextMilestone = 1;
  lastSnap = lastSample = lastVal = lastEval = 0;
  setProbe(msg.probe || ds.probe);
  setupHelpers(Math.max(1, msg.threads || 1));
  post({ type: 'ready', vocab: tok.chars, numParams: model.numParams, cfg, trainTokens: train.length, threads });
  snapshot(true);
  pushSample(true);
}

function setProbe(text) {
  probeIds = tok.encode(text).slice(-model.cfg.T);
  if (probeIds.length < 2) probeIds = tok.encode(ds.probe).slice(-model.cfg.T);
  probeText = tok.decode(probeIds);
}

function getBatch(src, B, T) {
  const x = new Int32Array(B * T), y = new Int32Array(B * T);
  for (let b = 0; b < B; b++) {
    const o = Math.floor(rand() * (src.length - T - 1));
    for (let t = 0; t < T; t++) { x[b * T + t] = src[o + t]; y[b * T + t] = src[o + t + 1]; }
  }
  return { x, y };
}

// ---------------------------------------------------------------- one optimisation step
async function step() {
  const T = model.cfg.T, B = hp.batch;
  const { x, y } = getBatch(train, B, T);
  let loss;
  if (threads <= 1) {
    model.zeroGrad();
    loss = model.forward(x, y, B, T);
    model.backward();
  } else {
    // shard the batch: helpers take slices, this worker computes the last one
    const shards = threads;
    const per = Math.ceil(B / shards);
    const jobs = [];
    let start = 0;
    const params = model.params;
    for (let i = 0; i < helpers.length && start < B; i++) {
      const nb = Math.min(per, B - start);
      if (nb <= 0) break;
      const sx = x.slice(start * T, (start + nb) * T), sy = y.slice(start * T, (start + nb) * T);
      const h = helpers[i];
      jobs.push(new Promise((res) => { h.pending = (d) => res({ ...d, nb }); }));
      h.w.postMessage({ type: 'grad', params, x: sx, y: sy, B: nb, T, id: model.step });
      start += nb;
    }
    const myB = B - start;
    model.zeroGrad();
    let myLoss = 0;
    if (myB > 0) {
      myLoss = model.forward(x.subarray(start * T), y.subarray(start * T), myB, T);
      model.backward();
      const s = myB / B;
      const g = model.grads;
      for (let i = 0; i < g.length; i++) g[i] *= s;
    }
    const results = await Promise.all(jobs);
    loss = myLoss * myB / B;
    const g = model.grads;
    for (const r of results) {
      const s = r.nb / B, rg = r.grads;
      for (let i = 0; i < g.length; i++) g[i] += rg[i] * s;
      loss += r.loss * s;
    }
  }
  const lr = hp.lr * Math.min(1, (model.step + 1) / hp.warmup);
  const gnorm = model.update({ lr, wd: hp.wd });
  tokensSeen += B * T;
  lossHist.push([model.step, loss]);
  return { loss, gnorm, lr };
}

function valLoss(nb = 4) {
  if (val.length < model.cfg.T + 2) return null;
  const T = model.cfg.T;
  const saved = rand; rand = mulberry32(99);
  let s = 0;
  for (let i = 0; i < nb; i++) { const { x, y } = getBatch(val, 8, T); s += model.forward(x, y, 8, T); }
  rand = saved;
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

function snapshot(force) {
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
  const K = TOPK;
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
  if (milestone) sampleTimeline.push({ step: model.step, text });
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
  if (!evalSet) return;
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
  accHist.push([model.step, acc]);
  post({ type: 'eval', step: model.step, acc, examples });
}

// ---------------------------------------------------------------- loop
async function loop(token) {
  rate = { t: performance.now(), steps: 0, sps: rate.sps, tps: rate.tps };
  while (running && token === loopToken) {
    const t0 = performance.now();
    let r;
    // run steps for ~60ms, then yield so messages (pause, probe edits) get processed
    while (performance.now() - t0 < 60 && running) { r = await step(); rate.steps++; }
    const now = performance.now();
    if (now - rate.t > 1000) {
      rate.sps = rate.steps * 1000 / (now - rate.t);
      rate.tps = rate.sps * hp.batch * model.cfg.T;
      rate.t = now; rate.steps = 0;
    }
    if (now - lastVal > 2500) { const v = valLoss(); if (v != null) valHist.push([model.step, v]); lastVal = now; }
    if (r) post({ type: 'stats', step: model.step, loss: r.loss, gnorm: r.gnorm, lr: r.lr, sps: rate.sps, tps: rate.tps, tokens: tokensSeen, val: valHist.length ? valHist[valHist.length - 1][1] : null, lossHist: lossHist.splice(0), valHist });
    if (now - lastSnap > 350) { snapshot(); lastSnap = performance.now(); }
    if (now - lastSample > 2200 || shouldPeekMilestone()) { pushSample(); lastSample = performance.now(); }
    if (evalSet && now - lastEval > 3000) { runEval(); lastEval = performance.now(); }
    await new Promise((res) => setTimeout(res, 0));
  }
}
function shouldPeekMilestone() { return nextMilestone < milestones.length && model.step >= milestones[nextMilestone]; }

// ---------------------------------------------------------------- interactive tools
function completeText(prompt, n, temperature, seed) {
  const ids = tok.encode(prompt);
  const out = generate(model, ids.length ? ids : [0], n, { temperature, rand: mulberry32(seed || 7), topK: 0 });
  return tok.decode(out);
}

self.onmessage = async (e) => {
  const m = e.data;
  if (!model && m.type !== 'init') { if (m.type === 'neurons') wantNeurons = !!m.on; return; }
  switch (m.type) {
    case 'init': running = false; loopToken++; init(m); break;
    case 'start': if (!running) { running = true; loop(++loopToken); } break;
    case 'pause': running = false; loopToken++; break;
    case 'probe': setProbe(m.text); snapshot(true); break;
    case 'hp': hp = { ...hp, ...m.hp }; break;
    case 'threads': setupHelpers(Math.max(1, m.threads)); post({ type: 'threads', threads }); break;
    case 'complete': post({ type: 'completion', id: m.id, text: completeText(m.prompt, m.n || 200, m.temperature ?? 0.8, m.seed) }); break;
    case 'snapshot': snapshot(true); break;
    case 'neurons': wantNeurons = !!m.on; snapshot(true); break;
    case 'export': {
      const params = model.params.slice();
      post({ type: 'export', cfg: model.cfg, step: model.step, vocab: tok.chars, params, dataset: ds.name }, [params.buffer]);
      break;
    }
    case 'import': {
      running = false; loopToken++;
      const cfg = m.cfg;
      if (m.vocab.join('') !== tok.chars.join('')) { post({ type: 'error', message: 'This checkpoint was trained on a different vocabulary/dataset.' }); break; }
      model = new GPT(cfg, 1); model.params.set(m.params); model.step = m.step || 0;
      setupHelpers(threads);
      post({ type: 'ready', vocab: tok.chars, numParams: model.numParams, cfg, trainTokens: train.length, threads, imported: true });
      snapshot(true); pushSample(true);
      break;
    }
  }
};
