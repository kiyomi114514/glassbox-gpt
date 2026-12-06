// GlassBox GPT â€?a complete GPT (transformer language model) with hand-written
// forward AND backward passes, in plain JavaScript. Zero dependencies.
// Structure follows GPT-2: token+position embeddings, pre-LayerNorm blocks with
// causal multi-head self-attention and a GELU MLP, final LayerNorm, tied LM head.
// Runs in the browser (inside a Web Worker) and in Node (for tests).

// ---------------------------------------------------------------- utilities
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function makeGaussian(rand) {
  let spare = null;
  return function () {
    if (spare !== null) { const s = spare; spare = null; return s; }
    let u = 0, v = 0;
    while (u === 0) u = rand();
    v = rand();
    const r = Math.sqrt(-2 * Math.log(u));
    spare = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v);
  };
}

// ---------------------------------------------------------------- param layout
export function paramShapes(cfg) {
  const { V, T, C, L } = cfg;
  return [
    ['wte', V * C], ['wpe', T * C],
    ['ln1w', L * C], ['ln1b', L * C],
    ['qkvw', L * 3 * C * C], ['qkvb', L * 3 * C],
    ['attprojw', L * C * C], ['attprojb', L * C],
    ['ln2w', L * C], ['ln2b', L * C],
    ['fcw', L * 4 * C * C], ['fcb', L * 4 * C],
    ['fcprojw', L * C * 4 * C], ['fcprojb', L * C],
    ['lnfw', C], ['lnfb', C],
  ];
}

function makeViews(buf, shapes) {
  const views = {};
  let off = 0;
  for (const [name, n] of shapes) { views[name] = buf.subarray(off, off + n); off += n; }
  return views;
}

function actShapes(cfg, B, T) {
  const { C, L, NH, V } = cfg;
  const BT = B * T;
  return [
    ['encoded', BT * C],
    ['ln1', L * BT * C], ['ln1_mean', L * BT], ['ln1_rstd', L * BT],
    ['qkv', L * BT * 3 * C], ['atty', L * BT * C],
    ['att', L * B * NH * T * T],
    ['attproj', L * BT * C], ['residual2', L * BT * C],
    ['ln2', L * BT * C], ['ln2_mean', L * BT], ['ln2_rstd', L * BT],
    ['fch', L * BT * 4 * C], ['fch_gelu', L * BT * 4 * C],
    ['fcproj', L * BT * C], ['residual3', L * BT * C],
    ['lnf', BT * C], ['lnf_mean', BT], ['lnf_rstd', BT],
    ['logits', BT * V], ['probs', BT * V], ['losses', BT],
  ];
}
const GRAD_ACT_SKIP = new Set(['ln1_mean', 'ln1_rstd', 'ln2_mean', 'ln2_rstd', 'lnf_mean', 'lnf_rstd', 'att', 'probs']);

// ---------------------------------------------------------------- kernels
function encoderForward(out, inp, wte, wpe, B, T, C) {
  for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) {
    const o = (b * T + t) * C, ix = inp[b * T + t] * C, p = t * C;
    for (let i = 0; i < C; i++) out[o + i] = wte[ix + i] + wpe[p + i];
  }
}
function encoderBackward(dwte, dwpe, dout, inp, B, T, C) {
  for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) {
    const o = (b * T + t) * C, ix = inp[b * T + t] * C, p = t * C;
    for (let i = 0; i < C; i++) { const d = dout[o + i]; dwte[ix + i] += d; dwpe[p + i] += d; }
  }
}

function layernormForward(out, mean, rstd, inp, w, bias, BT, C) {
  const eps = 1e-5;
  for (let r = 0; r < BT; r++) {
    const x = r * C;
    let m = 0;
    for (let i = 0; i < C; i++) m += inp[x + i];
    m /= C;
    let v = 0;
    for (let i = 0; i < C; i++) { const d = inp[x + i] - m; v += d * d; }
    v /= C;
    const s = 1 / Math.sqrt(v + eps);
    for (let i = 0; i < C; i++) out[x + i] = (inp[x + i] - m) * s * w[i] + bias[i];
    mean[r] = m; rstd[r] = s;
  }
}
function layernormBackward(dinp, dw, db, dout, inp, w, mean, rstd, BT, C) {
  for (let r = 0; r < BT; r++) {
    const x = r * C, m = mean[r], s = rstd[r];
    let dnm = 0, dnnm = 0;
    for (let i = 0; i < C; i++) {
      const n = (inp[x + i] - m) * s, dn = w[i] * dout[x + i];
      dnm += dn; dnnm += dn * n;
    }
    dnm /= C; dnnm /= C;
    for (let i = 0; i < C; i++) {
      const n = (inp[x + i] - m) * s, d = dout[x + i], dn = w[i] * d;
      db[i] += d; dw[i] += n * d;
      dinp[x + i] += (dn - dnm - n * dnnm) * s;
    }
  }
}

// Core kernel: out[m, n] (+)= bias[n] + sum_k A[m, k] * B[n, k]   (both operands row-major, "A @ B^T")
// 4x4 register blocking: 8 loads feed 16 FMAs per k, ~3x faster than the naive loop in V8.
function mmABt(out, A, B, bias, M, K, N, acc) {
  const M4 = M & ~3, N4 = N & ~3;
  for (let m = 0; m < M4; m += 4) {
    const a0 = m * K, a1 = a0 + K, a2 = a1 + K, a3 = a2 + K;
    for (let n = 0; n < N4; n += 4) {
      const b0 = n * K, b1 = b0 + K, b2 = b1 + K, b3 = b2 + K;
      let s00 = 0, s01 = 0, s02 = 0, s03 = 0, s10 = 0, s11 = 0, s12 = 0, s13 = 0;
      let s20 = 0, s21 = 0, s22 = 0, s23 = 0, s30 = 0, s31 = 0, s32 = 0, s33 = 0;
      for (let k = 0; k < K; k++) {
        const w0 = B[b0 + k], w1 = B[b1 + k], w2 = B[b2 + k], w3 = B[b3 + k];
        let x = A[a0 + k]; s00 += x * w0; s01 += x * w1; s02 += x * w2; s03 += x * w3;
        x = A[a1 + k]; s10 += x * w0; s11 += x * w1; s12 += x * w2; s13 += x * w3;
        x = A[a2 + k]; s20 += x * w0; s21 += x * w1; s22 += x * w2; s23 += x * w3;
        x = A[a3 + k]; s30 += x * w0; s31 += x * w1; s32 += x * w2; s33 += x * w3;
      }
      if (bias) {
        const c0 = bias[n], c1 = bias[n + 1], c2 = bias[n + 2], c3 = bias[n + 3];
        s00 += c0; s01 += c1; s02 += c2; s03 += c3; s10 += c0; s11 += c1; s12 += c2; s13 += c3;
        s20 += c0; s21 += c1; s22 += c2; s23 += c3; s30 += c0; s31 += c1; s32 += c2; s33 += c3;
      }
      let o = m * N + n;
      if (acc) {
        out[o] += s00; out[o + 1] += s01; out[o + 2] += s02; out[o + 3] += s03; o += N;
        out[o] += s10; out[o + 1] += s11; out[o + 2] += s12; out[o + 3] += s13; o += N;
        out[o] += s20; out[o + 1] += s21; out[o + 2] += s22; out[o + 3] += s23; o += N;
        out[o] += s30; out[o + 1] += s31; out[o + 2] += s32; out[o + 3] += s33;
      } else {
        out[o] = s00; out[o + 1] = s01; out[o + 2] = s02; out[o + 3] = s03; o += N;
        out[o] = s10; out[o + 1] = s11; out[o + 2] = s12; out[o + 3] = s13; o += N;
        out[o] = s20; out[o + 1] = s21; out[o + 2] = s22; out[o + 3] = s23; o += N;
        out[o] = s30; out[o + 1] = s31; out[o + 2] = s32; out[o + 3] = s33;
      }
    }
  }
  // ragged edges (right columns for all rows, bottom rows for left columns)
  const edge = (m, n) => {
    const a = m * K, b = n * K;
    let s = bias ? bias[n] : 0;
    for (let k = 0; k < K; k++) s += A[a + k] * B[b + k];
    if (acc) out[m * N + n] += s; else out[m * N + n] = s;
  };
  if (N4 < N) for (let m = 0; m < M; m++) for (let n = N4; n < N; n++) edge(m, n);
  if (M4 < M) for (let m = M4; m < M; m++) for (let n = 0; n < N4; n++) edge(m, n);
}

const _tbuf = { a: new Float32Array(0), b: new Float32Array(0), c: new Float32Array(0) };
function scratch(key, n) { if (_tbuf[key].length < n) _tbuf[key] = new Float32Array(n); return _tbuf[key]; }
function transpose(dst, src, R, Cc) { // src [R, Cc] -> dst [Cc, R]
  for (let r = 0; r < R; r++) { const s = r * Cc; for (let c = 0; c < Cc; c++) dst[c * R + r] = src[s + c]; }
}

// out[r, o] = bias[o] + sum_i inp[r, i] * w[o, i]      (w is [OC, C], row-major, as in GPT-2)
function matmulForward(out, inp, w, bias, BT, C, OC) {
  mmABt(out, inp, w, bias, BT, C, OC, false);
}
function matmulBackward(dinp, dw, dbias, dout, inp, w, BT, C, OC) {
  // dinp[BT, C] += dout[BT, OC] @ w[OC, C]   ==  dout @ (w^T)^T
  const wt = scratch('a', C * OC); transpose(wt, w, OC, C);
  mmABt(dinp, dout, wt, null, BT, OC, C, true);
  // dw[OC, C] += dout^T @ inp                ==  doutT @ (inpT)^T
  const dt = scratch('b', OC * BT); transpose(dt, dout, BT, OC);
  const it = scratch('c', C * BT); transpose(it, inp, BT, C);
  mmABt(dw, dt, it, null, OC, BT, C, true);
  if (dbias) for (let o = 0; o < OC; o++) { let s = 0; const r = o * BT; for (let k = 0; k < BT; k++) s += dt[r + k]; dbias[o] += s; }
}
// inp: qkv [B, T, 3C]; out: [B, T, C]; att: [B, NH, T, T] (post-softmax, causal)
function attentionForward(out, att, inp, B, T, C, NH) {
  const C3 = 3 * C, hs = C / NH, scale = 1 / Math.sqrt(hs);
  for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) for (let h = 0; h < NH; h++) {
    const q = (b * T + t) * C3 + h * hs;
    const a = ((b * NH + h) * T + t) * T;
    let maxv = -1e30;
    for (let t2 = 0; t2 <= t; t2++) {
      const k = (b * T + t2) * C3 + C + h * hs;
      let s = 0;
      for (let i = 0; i < hs; i++) s += inp[q + i] * inp[k + i];
      s *= scale;
      att[a + t2] = s;
      if (s > maxv) maxv = s;
    }
    let sum = 0;
    for (let t2 = 0; t2 <= t; t2++) { const e = Math.exp(att[a + t2] - maxv); att[a + t2] = e; sum += e; }
    const inv = 1 / sum;
    for (let t2 = 0; t2 < T; t2++) att[a + t2] = t2 <= t ? att[a + t2] * inv : 0;
    const o = (b * T + t) * C + h * hs;
    for (let i = 0; i < hs; i++) out[o + i] = 0;
    for (let t2 = 0; t2 <= t; t2++) {
      const v = (b * T + t2) * C3 + 2 * C + h * hs, p = att[a + t2];
      for (let i = 0; i < hs; i++) out[o + i] += p * inp[v + i];
    }
  }
}
const _scratch = { datt: new Float64Array(0) };
function attentionBackward(dinp, dout, inp, att, B, T, C, NH) {
  const C3 = 3 * C, hs = C / NH, scale = 1 / Math.sqrt(hs);
  if (_scratch.datt.length < T) _scratch.datt = new Float64Array(T);
  const datt = _scratch.datt;
  for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) for (let h = 0; h < NH; h++) {
    const q = (b * T + t) * C3 + h * hs;
    const a = ((b * NH + h) * T + t) * T;
    const go = (b * T + t) * C + h * hs;
    // through the weighted sum of values
    let dot = 0;
    for (let t2 = 0; t2 <= t; t2++) {
      const v = (b * T + t2) * C3 + 2 * C + h * hs, p = att[a + t2];
      let s = 0;
      for (let i = 0; i < hs; i++) { s += inp[v + i] * dout[go + i]; dinp[v + i] += p * dout[go + i]; }
      datt[t2] = s;
      dot += p * s;
    }
    // through softmax: dpre = p * (datt - sum(p * datt)); then through q.k
    for (let t2 = 0; t2 <= t; t2++) {
      const dpre = att[a + t2] * (datt[t2] - dot) * scale;
      if (dpre === 0) continue;
      const k = (b * T + t2) * C3 + C + h * hs;
      for (let i = 0; i < hs; i++) { dinp[q + i] += inp[k + i] * dpre; dinp[k + i] += inp[q + i] * dpre; }
    }
  }
}

const GELU_S = Math.sqrt(2 / Math.PI);
function geluForward(out, inp, n) {
  for (let i = 0; i < n; i++) {
    const x = inp[i];
    out[i] = 0.5 * x * (1 + Math.tanh(GELU_S * (x + 0.044715 * x * x * x)));
  }
}
function geluBackward(dinp, inp, dout, n) {
  for (let i = 0; i < n; i++) {
    const x = inp[i], cube = 0.044715 * x * x * x;
    const ta = GELU_S * (x + cube), th = Math.tanh(ta);
    const ch = Math.cosh(ta), sech2 = 1 / (ch * ch);
    const g = 0.5 * (1 + th) + x * 0.5 * sech2 * GELU_S * (1 + 3 * 0.044715 * x * x);
    dinp[i] += g * dout[i];
  }
}
function residualForward(out, a, b, n) { for (let i = 0; i < n; i++) out[i] = a[i] + b[i]; }
function residualBackward(da, db, dout, n) { for (let i = 0; i < n; i++) { da[i] += dout[i]; db[i] += dout[i]; } }

function softmaxForward(probs, logits, BT, V) {
  for (let r = 0; r < BT; r++) {
    const x = r * V;
    let m = -1e30;
    for (let i = 0; i < V; i++) if (logits[x + i] > m) m = logits[x + i];
    let s = 0;
    for (let i = 0; i < V; i++) { const e = Math.exp(logits[x + i] - m); probs[x + i] = e; s += e; }
    const inv = 1 / s;
    for (let i = 0; i < V; i++) probs[x + i] *= inv;
  }
}

// ---------------------------------------------------------------- the model
export class GPT {
  constructor(cfg, seed = 1337) {
    this.cfg = { ...cfg };
    const { C, NH } = cfg;
    if (C % NH !== 0) throw new Error('C must be divisible by NH');
    this.shapes = paramShapes(cfg);
    this.numParams = this.shapes.reduce((s, [, n]) => s + n, 0);
    const F = this.F = cfg.f64 ? Float64Array : Float32Array; // f64 used by gradient checks
    this.params = new F(this.numParams);
    this.grads = new F(this.numParams);
    this.m = new F(this.numParams);
    this.v = new F(this.numParams);
    this.p = makeViews(this.params, this.shapes);
    this.g = makeViews(this.grads, this.shapes);
    this.step = 0;
    this._acts = new Map();
    this.init(seed);
  }

  init(seed) {
    const gauss = makeGaussian(mulberry32(seed));
    const { L } = this.cfg;
    const std = 0.02, projStd = 0.02 / Math.sqrt(2 * L);
    const fill = (a, s) => { for (let i = 0; i < a.length; i++) a[i] = gauss() * s; };
    const p = this.p;
    fill(p.wte, std); fill(p.wpe, std * 0.5);
    fill(p.qkvw, std); fill(p.fcw, std);
    fill(p.attprojw, projStd); fill(p.fcprojw, projStd);
    p.ln1w.fill(1); p.ln2w.fill(1); p.lnfw.fill(1);
    this.m.fill(0); this.v.fill(0); this.step = 0;
  }

  acts(B, T) {
    const key = B + 'x' + T;
    let a = this._acts.get(key);
    if (!a) {
      const shapes = actShapes(this.cfg, B, T);
      const n = shapes.reduce((s, [, k]) => s + k, 0);
      const buf = new this.F(n);
      const gshapes = shapes.filter(([name]) => !GRAD_ACT_SKIP.has(name));
      const gn = gshapes.reduce((s, [, k]) => s + k, 0);
      a = { B, T, buf, v: makeViews(buf, shapes), gbuf: null, gshapes, gn, g: null };
      if (this._acts.size > 8) this._acts.clear();
      this._acts.set(key, a);
    }
    return a;
  }

  // inputs: Int32Array/array of length B*T. targets optional (same length).
  // returns mean loss if targets given, else null. Activations kept for inspection.
  forward(inputs, targets, B, T) {
    const { V, C, L, NH } = this.cfg;
    if (T > this.cfg.T) throw new Error('sequence longer than block size');
    const A = this.acts(B, T), a = A.v, p = this.p;
    const BT = B * T;
    encoderForward(a.encoded, inputs, p.wte, p.wpe, B, T, C);
    for (let l = 0; l < L; l++) {
      const resid = l === 0 ? a.encoded : a.residual3.subarray((l - 1) * BT * C, l * BT * C);
      const sl = (arr, n) => arr.subarray(l * n, (l + 1) * n);
      const ln1 = sl(a.ln1, BT * C), qkv = sl(a.qkv, BT * 3 * C), atty = sl(a.atty, BT * C);
      const att = sl(a.att, B * NH * T * T), attproj = sl(a.attproj, BT * C), res2 = sl(a.residual2, BT * C);
      const ln2 = sl(a.ln2, BT * C), fch = sl(a.fch, BT * 4 * C), fchg = sl(a.fch_gelu, BT * 4 * C);
      const fcproj = sl(a.fcproj, BT * C), res3 = sl(a.residual3, BT * C);
      layernormForward(ln1, sl(a.ln1_mean, BT), sl(a.ln1_rstd, BT), resid, sl(p.ln1w, C), sl(p.ln1b, C), BT, C);
      matmulForward(qkv, ln1, sl(p.qkvw, 3 * C * C), sl(p.qkvb, 3 * C), BT, C, 3 * C);
      attentionForward(atty, att, qkv, B, T, C, NH);
      matmulForward(attproj, atty, sl(p.attprojw, C * C), sl(p.attprojb, C), BT, C, C);
      residualForward(res2, resid, attproj, BT * C);
      layernormForward(ln2, sl(a.ln2_mean, BT), sl(a.ln2_rstd, BT), res2, sl(p.ln2w, C), sl(p.ln2b, C), BT, C);
      matmulForward(fch, ln2, sl(p.fcw, 4 * C * C), sl(p.fcb, 4 * C), BT, C, 4 * C);
      geluForward(fchg, fch, BT * 4 * C);
      matmulForward(fcproj, fchg, sl(p.fcprojw, 4 * C * C), sl(p.fcprojb, C), BT, 4 * C, C);
      residualForward(res3, res2, fcproj, BT * C);
    }
    const last = a.residual3.subarray((L - 1) * BT * C, L * BT * C);
    layernormForward(a.lnf, a.lnf_mean, a.lnf_rstd, last, p.lnfw, p.lnfb, BT, C);
    matmulForward(a.logits, a.lnf, p.wte, null, BT, C, V);
    softmaxForward(a.probs, a.logits, BT, V);
    this._last = { A, inputs, targets, B, T };
    if (!targets) return null;
    let loss = 0;
    for (let r = 0; r < BT; r++) {
      const l = -Math.log(Math.max(a.probs[r * V + targets[r]], 1e-30));
      a.losses[r] = l; loss += l;
    }
    return loss / BT;
  }

  zeroGrad() { this.grads.fill(0); }

  backward() {
    const { A, inputs, targets, B, T } = this._last;
    if (!targets) throw new Error('backward needs targets');
    const { V, C, L, NH } = this.cfg;
    const BT = B * T, a = A.v, p = this.p, g = this.g;
    if (!A.gbuf) { A.gbuf = new this.F(A.gn); A.g = makeViews(A.gbuf, A.gshapes); }
    A.gbuf.fill(0);
    const ga = A.g;
    // softmax + cross-entropy
    const dl = 1 / BT;
    for (let r = 0; r < BT; r++) {
      const x = r * V, tgt = targets[r];
      for (let i = 0; i < V; i++) ga.logits[x + i] = (a.probs[x + i] - (i === tgt ? 1 : 0)) * dl;
    }
    matmulBackward(ga.lnf, g.wte, null, ga.logits, a.lnf, p.wte, BT, C, V);
    const last = a.residual3.subarray((L - 1) * BT * C, L * BT * C);
    const dlast = ga.residual3.subarray((L - 1) * BT * C, L * BT * C);
    layernormBackward(dlast, g.lnfw, g.lnfb, ga.lnf, last, p.lnfw, a.lnf_mean, a.lnf_rstd, BT, C);
    for (let l = L - 1; l >= 0; l--) {
      const sl = (arr, n) => arr.subarray(l * n, (l + 1) * n);
      const resid = l === 0 ? a.encoded : a.residual3.subarray((l - 1) * BT * C, l * BT * C);
      const dresid = l === 0 ? ga.encoded : ga.residual3.subarray((l - 1) * BT * C, l * BT * C);
      const dres3 = sl(ga.residual3, BT * C), dres2 = sl(ga.residual2, BT * C);
      const dfcproj = sl(ga.fcproj, BT * C);
      residualBackward(dres2, dfcproj, dres3, BT * C);
      const dfchg = sl(ga.fch_gelu, BT * 4 * C), dfch = sl(ga.fch, BT * 4 * C);
      matmulBackward(dfchg, sl(g.fcprojw, 4 * C * C), sl(g.fcprojb, C), dfcproj, sl(a.fch_gelu, BT * 4 * C), sl(p.fcprojw, 4 * C * C), BT, 4 * C, C);
      geluBackward(dfch, sl(a.fch, BT * 4 * C), dfchg, BT * 4 * C);
      const dln2 = sl(ga.ln2, BT * C);
      matmulBackward(dln2, sl(g.fcw, 4 * C * C), sl(g.fcb, 4 * C), dfch, sl(a.ln2, BT * C), sl(p.fcw, 4 * C * C), BT, C, 4 * C);
      layernormBackward(dres2, sl(g.ln2w, C), sl(g.ln2b, C), dln2, sl(a.residual2, BT * C), sl(p.ln2w, C), sl(a.ln2_mean, BT), sl(a.ln2_rstd, BT), BT, C);
      const dattproj = sl(ga.attproj, BT * C);
      residualBackward(dresid, dattproj, dres2, BT * C);
      const datty = sl(ga.atty, BT * C);
      matmulBackward(datty, sl(g.attprojw, C * C), sl(g.attprojb, C), dattproj, sl(a.atty, BT * C), sl(p.attprojw, C * C), BT, C, C);
      const dqkv = sl(ga.qkv, BT * 3 * C);
      attentionBackward(dqkv, datty, sl(a.qkv, BT * 3 * C), sl(a.att, B * NH * T * T), B, T, C, NH);
      const dln1 = sl(ga.ln1, BT * C);
      matmulBackward(dln1, sl(g.qkvw, 3 * C * C), sl(g.qkvb, 3 * C), dqkv, sl(a.ln1, BT * C), sl(p.qkvw, 3 * C * C), BT, C, 3 * C);
      layernormBackward(dresid, sl(g.ln1w, C), sl(g.ln1b, C), dln1, resid, sl(p.ln1w, C), sl(a.ln1_mean, BT), sl(a.ln1_rstd, BT), BT, C);
    }
    encoderBackward(g.wte, g.wpe, ga.encoded, inputs, B, T, C);
  }

  gradNorm() {
    let s = 0;
    const g = this.grads;
    for (let i = 0; i < g.length; i++) s += g[i] * g[i];
    return Math.sqrt(s);
  }

  // AdamW with global-norm clipping. Weight decay only on matrices (not LN/bias).
  update({ lr = 1e-3, beta1 = 0.9, beta2 = 0.99, eps = 1e-8, wd = 0.01, clip = 1.0 } = {}) {
    this.step++;
    const norm = this.gradNorm();
    const scale = clip > 0 && norm > clip ? clip / norm : 1;
    const b1c = 1 - Math.pow(beta1, this.step), b2c = 1 - Math.pow(beta2, this.step);
    const P = this.params, G = this.grads, M = this.m, Vv = this.v;
    let off = 0;
    for (const [name, n] of this.shapes) {
      const decay = /w$/.test(name) && !/^ln/.test(name) ? wd : 0;
      for (let i = off; i < off + n; i++) {
        const gr = G[i] * scale;
        M[i] = beta1 * M[i] + (1 - beta1) * gr;
        Vv[i] = beta2 * Vv[i] + (1 - beta2) * gr * gr;
        const mh = M[i] / b1c, vh = Vv[i] / b2c;
        P[i] -= lr * (mh / (Math.sqrt(vh) + eps) + decay * P[i]);
      }
      off += n;
    }
    return norm;
  }

  // ---- introspection helpers (operate on activations of the most recent forward, B=1)
  // Logit lens: project the residual stream after each layer through the final LN + tied head.
  logitLens(pos) {
    const { A, T } = this._last;
    const { C, L, V } = this.cfg;
    const a = A.v, p = this.p;
    const out = [];
    const tmp = new Float32Array(C), mean = new Float32Array(1), rstd = new Float32Array(1);
    const logits = new Float32Array(V), probs = new Float32Array(V);
    for (let l = -1; l < L; l++) {
      const src = l < 0 ? a.encoded : a.residual3.subarray(l * T * C, (l + 1) * T * C);
      layernormForward(tmp, mean, rstd, src.subarray(pos * C, (pos + 1) * C), p.lnfw, p.lnfb, 1, C);
      matmulForward(logits, tmp, p.wte, null, 1, C, V);
      softmaxForward(probs, logits, 1, V);
      out.push(Float32Array.from(probs));
    }
    return out; // L+1 distributions: after embeddings, after block 0, ...
  }

  serialize() {
    return { cfg: this.cfg, step: this.step, params: this.params.slice() };
  }
  static deserialize(obj) {
    const m = new GPT(obj.cfg);
    m.params.set(obj.params);
    m.step = obj.step || 0;
    return m;
  }
}

// ---------------------------------------------------------------- sampling
export function sampleFrom(probs, temperature, rand, topK = 0) {
  const V = probs.length;
  if (temperature <= 0.01) {
    let bi = 0;
    for (let i = 1; i < V; i++) if (probs[i] > probs[bi]) bi = i;
    return bi;
  }
  const w = new Float64Array(V);
  let s = 0;
  const inv = 1 / temperature;
  let thresh = 0;
  if (topK > 0 && topK < V) thresh = Array.from(probs).sort((x, y) => y - x)[topK - 1];
  for (let i = 0; i < V; i++) {
    if (probs[i] < thresh) continue;
    w[i] = Math.pow(Math.max(probs[i], 1e-30), inv); s += w[i];
  }
  let r = rand() * s;
  for (let i = 0; i < V; i++) { r -= w[i]; if (r <= 0) return i; }
  return V - 1;
}

export function generate(model, context, n, { temperature = 0.8, rand = Math.random, topK = 0 } = {}) {
  const T = model.cfg.T, V = model.cfg.V;
  const ids = context.slice();
  const out = [];
  for (let k = 0; k < n; k++) {
    const win = ids.slice(-T);
    if (win.length === 0) win.push(0);
    model.forward(win, null, 1, win.length);
    const probs = model._last.A.v.probs.subarray((win.length - 1) * V, win.length * V);
    const next = sampleFrom(probs, temperature, rand, topK);
    ids.push(next); out.push(next);
  }
  return out;
}

// ---------------------------------------------------------------- tokenizer
export class CharTokenizer {
  constructor(text) {
    this.chars = Array.from(new Set(Array.from(text))).sort();
    this.stoi = new Map(this.chars.map((c, i) => [c, i]));
  }
  get size() { return this.chars.length; }
  encode(s) { const r = []; for (const ch of s) { const i = this.stoi.get(ch); if (i !== undefined) r.push(i); } return r; }
  decode(ids) { return ids.map(i => this.chars[i] ?? '').join(''); }
}
