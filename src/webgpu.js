// GlassBox GPT — WebGPU full-model resident training backend (WGSL Compute Shaders).
// Forward, backward and AdamW use portable float32 compute shaders. Each step
// reads back token losses and the gradient norm. A snapshot copies weights
// and Adam moments together so the CPU can also resume training.

import { paramShapes } from './model.js';

export async function probeWebGPU() {
  if (typeof navigator === 'undefined' || !navigator.gpu) {
    return { available: false, reason: 'WebGPU API not available' };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return { available: false, reason: 'No WebGPU adapter found' };
    return await describeAdapter(adapter);
  } catch (e) {
    return { available: false, reason: e?.message || String(e) };
  }
}

async function describeAdapter(adapter) {
  const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {});
  const parts = [info.description, info.device, info.vendor, info.architecture].filter(Boolean);
  const name = info.description || [info.vendor, info.architecture].filter(Boolean).join(' ') || info.device || 'WebGPU GPU';
  return {
    available: true, name: name.replace(/\s+/g, ' ').trim(), vendor: info.vendor || '',
    isFallback: !!(info.isFallbackAdapter || adapter.isFallbackAdapter || /swiftshader|llvmpipe|lavapipe|basic render driver|software|warp/i.test(parts.join(' '))),
  };
}

const WGSL_SHADERS = /* wgsl */ `
struct U { a: u32, b: u32, c: u32, d: u32, e: u32, f: u32, g: u32, h: u32 };
@group(0) @binding(0) var<uniform> u: U;

// ---------- 1. Encoder forward: out[r, c] = wte[inp[r], c] + wpe[r % T, c]
@group(0) @binding(1) var<storage, read> enc_inp: array<i32>;
@group(0) @binding(2) var<storage, read> enc_wte: array<f32>;
@group(0) @binding(3) var<storage, read> enc_wpe: array<f32>;
@group(0) @binding(4) var<storage, read_write> enc_out: array<f32>;
@compute @workgroup_size(256)
fn encoder_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let BT = u.a; let T = u.b; let C = u.c; let wpeOff = u.d;
  if (idx >= BT * C) { return; }
  let r = idx / C; let c = idx - r * C;
  let tok = u32(enc_inp[r]);
  let pos = r % T;
  enc_out[idx] = enc_wte[tok * C + c] + enc_wpe[wpeOff + pos * C + c];
}

// ---------- 2. Encoder backward (race-free)
@group(0) @binding(1) var<storage, read> eb_inp: array<i32>;
@group(0) @binding(2) var<storage, read> eb_dout: array<f32>;
@group(0) @binding(3) var<storage, read_write> eb_dwte: array<f32>;
@compute @workgroup_size(256)
fn encoder_bwd_wte(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let V = u.a; let BT = u.b; let C = u.c;
  if (idx >= V * C) { return; }
  let v = idx / C; let c = idx - v * C;
  var sum: f32 = 0.0;
  for (var r: u32 = 0u; r < BT; r = r + 1u) {
    if (u32(eb_inp[r]) == v) { sum = sum + eb_dout[r * C + c]; }
  }
  eb_dwte[idx] = eb_dwte[idx] + sum;
}

@group(0) @binding(1) var<storage, read> ebp_dout: array<f32>;
@group(0) @binding(2) var<storage, read_write> ebp_dwpe: array<f32>;
@compute @workgroup_size(256)
fn encoder_bwd_wpe(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let B = u.a; let T = u.b; let C = u.c; let wpeOff = u.d;
  if (idx >= T * C) { return; }
  let t = idx / C; let c = idx - t * C;
  var sum: f32 = 0.0;
  for (var b: u32 = 0u; b < B; b = b + 1u) {
    sum = sum + ebp_dout[(b * T + t) * C + c];
  }
  ebp_dwpe[wpeOff + idx] = ebp_dwpe[wpeOff + idx] + sum;
}

// ---------- 3. LayerNorm forward (1 thread per row)
@group(0) @binding(1) var<storage, read> ln_inp: array<f32>;
@group(0) @binding(2) var<storage, read> ln_w: array<f32>;
@group(0) @binding(3) var<storage, read> ln_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> ln_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> ln_mean: array<f32>;
@group(0) @binding(6) var<storage, read_write> ln_rstd: array<f32>;
@compute @workgroup_size(64)
fn layernorm_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r = gid.x;
  let BT = u.a; let C = u.b; let wOff = u.c; let bOff = u.d;
  if (r >= BT) { return; }
  let x = r * C;
  var m: f32 = 0.0;
  for (var i: u32 = 0u; i < C; i = i + 1u) { m = m + ln_inp[x + i]; }
  m = m / f32(C);
  var v: f32 = 0.0;
  for (var i: u32 = 0u; i < C; i = i + 1u) { let d = ln_inp[x + i] - m; v = v + d * d; }
  let s = inverseSqrt(v / f32(C) + 1e-5);
  for (var i: u32 = 0u; i < C; i = i + 1u) {
    ln_out[x + i] = (ln_inp[x + i] - m) * s * ln_w[wOff + i] + ln_b[bOff + i];
  }
  ln_mean[r] = m;
  ln_rstd[r] = s;
}

// ---------- 4. LayerNorm backward: dinp (1 thread per row) + dw/db (1 thread per channel)
@group(0) @binding(1) var<storage, read> lnb_dout: array<f32>;
@group(0) @binding(2) var<storage, read> lnb_inp: array<f32>;
@group(0) @binding(3) var<storage, read> lnb_w: array<f32>;
@group(0) @binding(4) var<storage, read> lnb_mean: array<f32>;
@group(0) @binding(5) var<storage, read> lnb_rstd: array<f32>;
@group(0) @binding(6) var<storage, read_write> lnb_dinp: array<f32>;
@compute @workgroup_size(64)
fn layernorm_bwd_inp(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r = gid.x;
  let BT = u.a; let C = u.b; let wOff = u.c;
  if (r >= BT) { return; }
  let x = r * C; let m = lnb_mean[r]; let s = lnb_rstd[r];
  var dnm: f32 = 0.0; var dnnm: f32 = 0.0;
  for (var i: u32 = 0u; i < C; i = i + 1u) {
    let n = (lnb_inp[x + i] - m) * s;
    let dn = lnb_w[wOff + i] * lnb_dout[x + i];
    dnm = dnm + dn; dnnm = dnnm + dn * n;
  }
  dnm = dnm / f32(C); dnnm = dnnm / f32(C);
  for (var i: u32 = 0u; i < C; i = i + 1u) {
    let n = (lnb_inp[x + i] - m) * s;
    let dn = lnb_w[wOff + i] * lnb_dout[x + i];
    lnb_dinp[x + i] = lnb_dinp[x + i] + (dn - dnm - n * dnnm) * s;
  }
}

@group(0) @binding(1) var<storage, read> lnp_dout: array<f32>;
@group(0) @binding(2) var<storage, read> lnp_inp: array<f32>;
@group(0) @binding(3) var<storage, read> lnp_mean: array<f32>;
@group(0) @binding(4) var<storage, read> lnp_rstd: array<f32>;
@group(0) @binding(5) var<storage, read_write> lnp_dw: array<f32>;

@compute @workgroup_size(64)
fn layernorm_bwd_wb(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let BT = u.a; let C = u.b; let wOff = u.c; let bOff = u.d;
  if (i >= C) { return; }
  var sw: f32 = 0.0; var sb: f32 = 0.0;
  for (var r: u32 = 0u; r < BT; r = r + 1u) {
    let d = lnp_dout[r * C + i];
    let n = (lnp_inp[r * C + i] - lnp_mean[r]) * lnp_rstd[r];
    sw = sw + n * d; sb = sb + d;
  }
  lnp_dw[wOff + i] = lnp_dw[wOff + i] + sw;
  lnp_dw[bOff + i] = lnp_dw[bOff + i] + sb;
}

// ---------- 5. Tiled 16x16 Matmul: out[m, n] = bias[n] + sum_k A[m, k] * B[n, k]
@group(0) @binding(1) var<storage, read> mm_A: array<f32>;
@group(0) @binding(2) var<storage, read> mm_B: array<f32>;
@group(0) @binding(3) var<storage, read> mm_bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> mm_out: array<f32>;
var<workgroup> tileA: array<f32, 256>;
var<workgroup> tileB: array<f32, 256>;
@compute @workgroup_size(16, 16)
fn matmul_fwd(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let M = u.a; let K = u.b; let N = u.c; let wOff = u.d; let bOff = u.e; let hasBias = u.f;
  let row = gid.y; let col = gid.x;
  var acc: f32 = 0.0;
  let tiles = (K + 15u) / 16u;
  for (var t: u32 = 0u; t < tiles; t = t + 1u) {
    let kA = t * 16u + lid.x;
    let kB = t * 16u + lid.y;
    tileA[lid.y * 16u + lid.x] = 0.0;
    if (row < M && kA < K) { tileA[lid.y * 16u + lid.x] = mm_A[row * K + kA]; }
    tileB[lid.y * 16u + lid.x] = 0.0;
    if (col < N && kB < K) { tileB[lid.y * 16u + lid.x] = mm_B[wOff + col * K + kB]; }
    workgroupBarrier();
    for (var k: u32 = 0u; k < 16u; k = k + 1u) {
      acc = acc + tileA[lid.y * 16u + k] * tileB[k * 16u + lid.x];
    }
    workgroupBarrier();
  }
  if (row < M && col < N) {
    if (hasBias != 0u) { acc = acc + mm_bias[bOff + col]; }
    mm_out[row * N + col] = acc;
  }
}

// ---------- 6. Matmul backward dinp: dinp[m, c] += sum_o dout[m, o] * w[o, c]
@group(0) @binding(1) var<storage, read> mbi_dout: array<f32>;
@group(0) @binding(2) var<storage, read> mbi_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> mbi_dinp: array<f32>;
@compute @workgroup_size(16, 16)
fn matmul_bwd_inp(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let M = u.a; let OC = u.b; let C = u.c; let wOff = u.d;
  let row = gid.y; let col = gid.x;
  var acc: f32 = 0.0;
  let tiles = (OC + 15u) / 16u;
  for (var t: u32 = 0u; t < tiles; t = t + 1u) {
    let oA = t * 16u + lid.x;
    let oB = t * 16u + lid.y;
    tileA[lid.y * 16u + lid.x] = 0.0;
    if (row < M && oA < OC) { tileA[lid.y * 16u + lid.x] = mbi_dout[row * OC + oA]; }
    tileB[lid.y * 16u + lid.x] = 0.0;
    if (oB < OC && col < C) { tileB[lid.y * 16u + lid.x] = mbi_w[wOff + oB * C + col]; }
    workgroupBarrier();
    for (var k: u32 = 0u; k < 16u; k = k + 1u) {
      acc = acc + tileA[lid.y * 16u + k] * tileB[k * 16u + lid.x];
    }
    workgroupBarrier();
  }
  if (row < M && col < C) { mbi_dinp[row * C + col] = mbi_dinp[row * C + col] + acc; }
}

// ---------- 7. Matmul backward dw: dw[o, c] += sum_r dout[r, o] * inp[r, c]
@group(0) @binding(1) var<storage, read> mbw_dout: array<f32>;
@group(0) @binding(2) var<storage, read> mbw_inp: array<f32>;
@group(0) @binding(3) var<storage, read_write> mbw_dw: array<f32>;
@compute @workgroup_size(16, 16)
fn matmul_bwd_w(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let BT = u.a; let OC = u.b; let C = u.c; let wOff = u.d;
  let o = gid.y; let c = gid.x;
  var acc: f32 = 0.0;
  let tiles = (BT + 15u) / 16u;
  for (var t: u32 = 0u; t < tiles; t = t + 1u) {
    let rA = t * 16u + lid.x;
    let rB = t * 16u + lid.y;
    tileA[lid.y * 16u + lid.x] = 0.0;
    if (o < OC && rA < BT) { tileA[lid.y * 16u + lid.x] = mbw_dout[rA * OC + o]; }
    tileB[lid.y * 16u + lid.x] = 0.0;
    if (rB < BT && c < C) { tileB[lid.y * 16u + lid.x] = mbw_inp[rB * C + c]; }
    workgroupBarrier();
    for (var k: u32 = 0u; k < 16u; k = k + 1u) {
      acc = acc + tileA[lid.y * 16u + k] * tileB[k * 16u + lid.x];
    }
    workgroupBarrier();
  }
  if (o < OC && c < C) { mbw_dw[wOff + o * C + c] = mbw_dw[wOff + o * C + c] + acc; }
}

// ---------- 8. Matmul backward bias: db[o] += sum_r dout[r, o]
@group(0) @binding(1) var<storage, read> mbb_dout: array<f32>;
@group(0) @binding(2) var<storage, read_write> mbb_db: array<f32>;
@compute @workgroup_size(64)
fn matmul_bwd_bias(@builtin(global_invocation_id) gid: vec3<u32>) {
  let o = gid.x; let BT = u.a; let OC = u.b; let bOff = u.c;
  if (o >= OC) { return; }
  var s: f32 = 0.0;
  for (var r: u32 = 0u; r < BT; r = r + 1u) { s = s + mbb_dout[r * OC + o]; }
  mbb_db[bOff + o] = mbb_db[bOff + o] + s;
}

// ---------- 9. Causal multi-head attention forward (1 thread per (b, h, t))
@group(0) @binding(1) var<storage, read> af_qkv: array<f32>;
@group(0) @binding(2) var<storage, read_write> af_out: array<f32>;
@group(0) @binding(3) var<storage, read_write> af_att: array<f32>;
@compute @workgroup_size(64)
fn attention_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let B = u.a; let T = u.b; let C = u.c; let NH = u.d;
  if (idx >= B * NH * T) { return; }
  let t = idx % T;
  let bh = idx / T;
  let h = bh % NH;
  let b = bh / NH;
  let hs = C / NH; let C3 = 3u * C;
  let scale = inverseSqrt(f32(hs));
  let q = (b * T + t) * C3 + h * hs;
  let a = idx * T;
  var maxv: f32 = -1e30;
  for (var t2: u32 = 0u; t2 <= t; t2 = t2 + 1u) {
    let k = (b * T + t2) * C3 + C + h * hs;
    var s: f32 = 0.0;
    for (var i: u32 = 0u; i < hs; i = i + 1u) { s = s + af_qkv[q + i] * af_qkv[k + i]; }
    s = s * scale;
    af_att[a + t2] = s;
    if (s > maxv) { maxv = s; }
  }
  var sum: f32 = 0.0;
  for (var t2: u32 = 0u; t2 <= t; t2 = t2 + 1u) {
    let e = exp(af_att[a + t2] - maxv);
    af_att[a + t2] = e;
    sum = sum + e;
  }
  let inv = 1.0 / sum;
  for (var t2: u32 = 0u; t2 <= t; t2 = t2 + 1u) { af_att[a + t2] = af_att[a + t2] * inv; }
  let o = (b * T + t) * C + h * hs;
  for (var i: u32 = 0u; i < hs; i = i + 1u) {
    var s: f32 = 0.0;
    for (var t2: u32 = 0u; t2 <= t; t2 = t2 + 1u) {
      let v = (b * T + t2) * C3 + 2u * C + h * hs + i;
      s = s + af_att[a + t2] * af_qkv[v];
    }
    af_out[o + i] = s;
  }
}

// ---------- 10. Attention backward pass A: compute dpre[b, h, t, t2] and dq[b, t, h] (race-free)
@group(0) @binding(1) var<storage, read> ab_qkv: array<f32>;
@group(0) @binding(2) var<storage, read> ab_att: array<f32>;
@group(0) @binding(3) var<storage, read> ab_dout: array<f32>;
@group(0) @binding(4) var<storage, read_write> ab_dpre: array<f32>;
@group(0) @binding(5) var<storage, read_write> ab_dqkv: array<f32>;
@compute @workgroup_size(64)
fn attention_bwd_q(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let B = u.a; let T = u.b; let C = u.c; let NH = u.d;
  if (idx >= B * NH * T) { return; }
  let t = idx % T; let bh = idx / T; let h = bh % NH; let b = bh / NH;
  let hs = C / NH; let C3 = 3u * C; let scale = inverseSqrt(f32(hs));
  let a = idx * T; let go = (b * T + t) * C + h * hs;
  var dot: f32 = 0.0;
  for (var t2: u32 = 0u; t2 <= t; t2 = t2 + 1u) {
    let v = (b * T + t2) * C3 + 2u * C + h * hs;
    var s: f32 = 0.0;
    for (var i: u32 = 0u; i < hs; i = i + 1u) { s = s + ab_qkv[v + i] * ab_dout[go + i]; }
    ab_dpre[a + t2] = s;
    dot = dot + ab_att[a + t2] * s;
  }
  for (var t2: u32 = 0u; t2 <= t; t2 = t2 + 1u) {
    ab_dpre[a + t2] = ab_att[a + t2] * (ab_dpre[a + t2] - dot) * scale;
  }
  let q = (b * T + t) * C3 + h * hs;
  for (var i: u32 = 0u; i < hs; i = i + 1u) {
    var sq: f32 = 0.0;
    for (var t2: u32 = 0u; t2 <= t; t2 = t2 + 1u) {
      let k = (b * T + t2) * C3 + C + h * hs + i;
      sq = sq + ab_qkv[k] * ab_dpre[a + t2];
    }
    ab_dqkv[q + i] = sq;
  }
}

// ---------- 11. Attention backward pass B: compute dk, dv for each (b, h, t2) (race-free)
@compute @workgroup_size(64)
fn attention_bwd_kv(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let B = u.a; let T = u.b; let C = u.c; let NH = u.d;
  if (idx >= B * NH * T) { return; }
  let t2 = idx % T; let bh = idx / T; let h = bh % NH; let b = bh / NH;
  let hs = C / NH; let C3 = 3u * C;
  let k = (b * T + t2) * C3 + C + h * hs;
  let v = (b * T + t2) * C3 + 2u * C + h * hs;
  for (var i: u32 = 0u; i < hs; i = i + 1u) {
    var sk: f32 = 0.0; var sv: f32 = 0.0;
    for (var t: u32 = t2; t < T; t = t + 1u) {
      let row = (bh * T + t) * T + t2;
      let q = (b * T + t) * C3 + h * hs + i;
      let go = (b * T + t) * C + h * hs + i;
      sk = sk + ab_qkv[q] * ab_dpre[row];
      sv = sv + ab_att[row] * ab_dout[go];
    }
    ab_dqkv[k + i] = sk;
    ab_dqkv[v + i] = sv;
  }
}

// ---------- 12. GELU forward & backward
@group(0) @binding(1) var<storage, read> g_inp: array<f32>;
@group(0) @binding(2) var<storage, read_write> g_out: array<f32>;
@compute @workgroup_size(256)
fn gelu_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.a) { return; }
  let x = g_inp[i];
  let s = 0.7978845608028654;
  let t = tanh(s * (x + 0.044715 * x * x * x));
  g_out[i] = 0.5 * x * (1.0 + t);
}

@group(0) @binding(1) var<storage, read> gb_inp: array<f32>;
@group(0) @binding(2) var<storage, read> gb_dout: array<f32>;
@group(0) @binding(3) var<storage, read_write> gb_dinp: array<f32>;
@compute @workgroup_size(256)
fn gelu_bwd(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.a) { return; }
  let x = gb_inp[i];
  let s = 0.7978845608028654;
  let th = tanh(s * (x + 0.044715 * x * x * x));
  let sech2 = 1.0 - th * th;
  let g = 0.5 * (1.0 + th) + 0.5 * x * sech2 * s * (1.0 + 0.134145 * x * x);
  gb_dinp[i] = g * gb_dout[i];
}

// ---------- 13. Residual forward & backward
@group(0) @binding(1) var<storage, read> r_a: array<f32>;
@group(0) @binding(2) var<storage, read> r_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> r_out: array<f32>;
@compute @workgroup_size(256)
fn residual_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.a) { return; }
  r_out[i] = r_a[i] + r_b[i];
}

@group(0) @binding(1) var<storage, read> rb_dout: array<f32>;
@group(0) @binding(2) var<storage, read_write> rb_da: array<f32>;
@group(0) @binding(3) var<storage, read_write> rb_db: array<f32>;
@compute @workgroup_size(256)
fn residual_bwd(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.a) { return; }
  let d = rb_dout[i];
  rb_da[i] = rb_da[i] + d;
  rb_db[i] = rb_db[i] + d;
}

// ---------- 14. Softmax + CrossEntropy forward + backward (1 thread per row)
@group(0) @binding(1) var<storage, read> sc_logits: array<f32>;
@group(0) @binding(2) var<storage, read> sc_targets: array<i32>;
@group(0) @binding(3) var<storage, read_write> sc_dlogits: array<f32>;
@group(0) @binding(4) var<storage, read_write> sc_losses: array<f32>;
@compute @workgroup_size(64)
fn softmax_ce(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r = gid.x;
  let BT = u.a; let V = u.b;
  if (r >= BT) { return; }
  let x = r * V;
  let tgt = u32(sc_targets[r]);
  var maxv: f32 = -1e30;
  for (var i: u32 = 0u; i < V; i = i + 1u) {
    let v = sc_logits[x + i];
    if (v > maxv) { maxv = v; }
  }
  var sum: f32 = 0.0;
  for (var i: u32 = 0u; i < V; i = i + 1u) { sum = sum + exp(sc_logits[x + i] - maxv); }
  let inv = 1.0 / sum;
  let dl = 1.0 / f32(BT);
  sc_losses[r] = log(sum) - (sc_logits[x + tgt] - maxv);
  for (var i: u32 = 0u; i < V; i = i + 1u) {
    let p = exp(sc_logits[x + i] - maxv) * inv;
    let y = select(0.0, 1.0, i == tgt);
    sc_dlogits[x + i] = (p - y) * dl;
  }
}

// ---------- 15. Grad norm partial reduction + AdamW update
@group(0) @binding(1) var<storage, read> gn_grads: array<f32>;
@group(0) @binding(2) var<storage, read_write> gn_partials: array<f32>;
var<workgroup> smem: array<f32, 256>;
@compute @workgroup_size(256)
fn grad_norm_sq(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let i = gid.x; let N = u.a;
  var v: f32 = 0.0;
  if (i < N) { let g = gn_grads[i]; v = g * g; }
  smem[lid.x] = v;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
    workgroupBarrier();
  }
  if (lid.x == 0u) { gn_partials[wid.x] = smem[0]; }
}

@group(0) @binding(1) var<storage, read> norm_partials: array<f32>;
@group(0) @binding(2) var<storage, read_write> norm_out: array<f32>;
@compute @workgroup_size(1)
fn finish_norm() {
  var sq = 0.0;
  for (var k = 0u; k < u.a; k++) { sq += norm_partials[k]; }
  norm_out[0] = sqrt(sq);
}

struct AdamU { n: u32, lr: f32, b1: f32, b2: f32, b1c: f32, b2c: f32, wd: f32, clip: f32, eps: f32 };
@group(0) @binding(0) var<uniform> au: AdamU;
@group(0) @binding(1) var<storage, read_write> ad_p: array<f32>;
@group(0) @binding(2) var<storage, read> ad_g: array<f32>;
@group(0) @binding(3) var<storage, read_write> ad_m: array<f32>;
@group(0) @binding(4) var<storage, read_write> ad_v: array<f32>;
@group(0) @binding(5) var<storage, read> ad_decay: array<f32>;
@group(0) @binding(6) var<storage, read> ad_norm: array<f32>;
@compute @workgroup_size(256)
fn adamw_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= au.n) { return; }
  let norm = ad_norm[0];
  var scale: f32 = 1.0;
  if (au.clip > 0.0 && norm > au.clip) { scale = au.clip / norm; }
  let gr = ad_g[i] * scale;
  let m = au.b1 * ad_m[i] + (1.0 - au.b1) * gr;
  let v = au.b2 * ad_v[i] + (1.0 - au.b2) * gr * gr;
  ad_m[i] = m; ad_v[i] = v;
  let mh = m / au.b1c; let vh = v / au.b2c;
  let dec = ad_decay[i] * au.wd;
  ad_p[i] = ad_p[i] - au.lr * (mh / (sqrt(vh) + au.eps) + dec * ad_p[i]);
}
`;

// WebGPU reports validation and allocation failures asynchronously.
async function checked(device, operation) {
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  try {
    return await operation();
  } finally {
    const validation = await device.popErrorScope();
    const allocation = await device.popErrorScope();
    if (validation || allocation) throw new Error((validation || allocation).message);
  }
}

export class WebGPUGPT {
  constructor(device, adapterInfo, cfg, B) {
    this.device = device;
    this.adapterInfo = adapterInfo;
    this.cfg = { ...cfg };
    this.B = B;
    this.T = cfg.T;
    this.BT = B * cfg.T;
    this.shapes = paramShapes(cfg);
    this.offsets = {};
    let off = 0;
    for (const [name, n] of this.shapes) { this.offsets[name] = off; off += n; }
    this.numParams = off;
    this.adamStep = 0;
    this.step = 0;
    this._buildPipelines();
    this._allocBuffers();
  }

  static async create(cfg, B) {
    if (cfg.f64) throw new Error('WebGPU requires float32 weights');
    const adapter = await globalThis.navigator?.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter');
    const info = await describeAdapter(adapter);
    const maxBuf = Math.min(adapter.limits.maxStorageBufferBindingSize || 134217728, 268435456);
    const device = await adapter.requestDevice({
      requiredLimits: { maxStorageBufferBindingSize: maxBuf },
    });
    try {
      return await checked(device, () => new WebGPUGPT(device, info, cfg, B));
    } catch (err) {
      device.destroy();
      throw err;
    }
  }

  _buildPipelines() {
    const mod = this.device.createShaderModule({ code: WGSL_SHADERS });
    const names = [
      'encoder_fwd', 'encoder_bwd_wte', 'encoder_bwd_wpe',
      'layernorm_fwd', 'layernorm_bwd_inp', 'layernorm_bwd_wb',
      'matmul_fwd', 'matmul_bwd_inp', 'matmul_bwd_w', 'matmul_bwd_bias',
      'attention_fwd', 'attention_bwd_q', 'attention_bwd_kv',
      'gelu_fwd', 'gelu_bwd', 'residual_fwd', 'residual_bwd',
      'softmax_ce', 'grad_norm_sq', 'finish_norm', 'adamw_step',
    ];
    this.pipes = {};
    for (const n of names) {
      this.pipes[n] = this.device.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: n } });
    }
  }

  _buf(bytes, usage) {
    const size = Math.max(16, (bytes + 3) & ~3);
    return this.device.createBuffer({ size, usage });
  }

  _allocBuffers() {
    const { V, T, C, L, NH } = this.cfg;
    const B = this.B, BT = this.BT;
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const F = 4;
    this.b = {
      params: this._buf(this.numParams * F, S),
      grads: this._buf(this.numParams * F, S),
      m: this._buf(this.numParams * F, S),
      v: this._buf(this.numParams * F, S),
      decay: this._buf(this.numParams * F, S),
      inputs: this._buf(BT * F, S),
      targets: this._buf(BT * F, S),
      encoded: this._buf(BT * C * F, S),
      dencoded: this._buf(BT * C * F, S),
      lnf: this._buf(BT * C * F, S),
      lnf_mean: this._buf(BT * F, S),
      lnf_rstd: this._buf(BT * F, S),
      dlnf: this._buf(BT * C * F, S),
      logits: this._buf(BT * V * F, S),
      dlogits: this._buf(BT * V * F, S),
      losses: this._buf(BT * F, S),
      lossRead: this._buf((BT + 1) * F, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ),
      paramRead: this._buf(3 * this.numParams * F, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ),
      dpre: this._buf(B * NH * T * T * F, S),
      dattproj: this._buf(BT * C * F, S),
      datty: this._buf(BT * C * F, S),
      dqkv: this._buf(BT * 3 * C * F, S),
      dln1: this._buf(BT * C * F, S),
      dfcproj: this._buf(BT * C * F, S),
      dfchg: this._buf(BT * 4 * C * F, S),
      dfch: this._buf(BT * 4 * C * F, S),
      dln2: this._buf(BT * C * F, S),
      norm: this._buf(F, S),
      partials: this._buf(Math.ceil(this.numParams / 256) * F, S),
      dummy: this._buf(16, S),
    };
    this.layers = [];
    for (let l = 0; l < L; l++) {
      this.layers.push({
        ln1: this._buf(BT * C * F, S), ln1_mean: this._buf(BT * F, S), ln1_rstd: this._buf(BT * F, S),
        qkv: this._buf(BT * 3 * C * F, S), att: this._buf(B * NH * T * T * F, S), atty: this._buf(BT * C * F, S),
        attproj: this._buf(BT * C * F, S), res2: this._buf(BT * C * F, S), dres2: this._buf(BT * C * F, S),
        ln2: this._buf(BT * C * F, S), ln2_mean: this._buf(BT * F, S), ln2_rstd: this._buf(BT * F, S),
        fch: this._buf(BT * 4 * C * F, S), fchg: this._buf(BT * 4 * C * F, S),
        fcproj: this._buf(BT * C * F, S), res3: this._buf(BT * C * F, S), dres3: this._buf(BT * C * F, S),
      });
    }
    // Weight decay mask (1 for matrix weights including wte/wpe, 0 for LN/bias)
    const dec = new Float32Array(this.numParams);
    let off = 0;
    for (const [name, n] of this.shapes) {
      const isMatrix = ((/w$/.test(name) && !/^ln/.test(name)) || name === 'wte' || name === 'wpe');
      if (isMatrix) dec.fill(1, off, off + n);
      off += n;
    }
    this.device.queue.writeBuffer(this.b.decay, 0, dec);
    this._uniformPool = [];
    this._uniformIdx = 0;
    this._adamUniform = this._buf(48, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  }

  _u(a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, g = 0, h = 0) {
    let ub = this._uniformPool[this._uniformIdx];
    if (!ub) {
      ub = this._buf(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      this._uniformPool[this._uniformIdx] = ub;
    }
    this._uniformIdx++;
    this.device.queue.writeBuffer(ub, 0, new Uint32Array([a, b, c, d, e, f, g, h]));
    return ub;
  }

  _dispatch(pass, pipeName, buffers, gx, gy = 1) {
    const pipe = this.pipes[pipeName];
    const bg = this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(gx, gy, 1);
  }

  syncFromCPU(cpuModel) {
    this.device.queue.writeBuffer(this.b.params, 0, cpuModel.params);
    this.device.queue.writeBuffer(this.b.m, 0, cpuModel.m);
    this.device.queue.writeBuffer(this.b.v, 0, cpuModel.v);
    this.step = cpuModel.step;
    this.adamStep = cpuModel.adamStep;
  }

  async syncToCPU(cpuModel) {
    const enc = this.device.createCommandEncoder();
    const keys = ['params', 'm', 'v'];
    const bytes = this.numParams * 4;
    keys.forEach((key, i) => enc.copyBufferToBuffer(this.b[key], 0, this.b.paramRead, i * bytes, bytes));
    this.device.queue.submit([enc.finish()]);
    await this.b.paramRead.mapAsync(GPUMapMode.READ);
    const state = new Float32Array(this.b.paramRead.getMappedRange());
    keys.forEach((key, i) => cpuModel[key].set(state.subarray(i * this.numParams, (i + 1) * this.numParams)));
    this.b.paramRead.unmap();
    cpuModel.step = this.step;
    cpuModel.adamStep = this.adamStep;
  }

  trainStep(inputs, targets, options) {
    if (!(inputs instanceof Int32Array && targets instanceof Int32Array &&
          inputs.length === this.BT && targets.length === this.BT)) throw new Error('Invalid GPU batch');
    return checked(this.device, () => this._trainStep(inputs, targets, options));
  }

  async _trainStep(inputs, targets, { lr = 1e-3, beta1 = 0.9, beta2 = 0.99, eps = 1e-8, wd = 0.01, clip = 1.0 } = {}) {
    const { V, T, C, L, NH } = this.cfg;
    const B = this.B, BT = this.BT;
    const b = this.b, o = this.offsets;
    this._uniformIdx = 0;

    this.device.queue.writeBuffer(b.inputs, 0, inputs);
    this.device.queue.writeBuffer(b.targets, 0, targets);

    const enc = this.device.createCommandEncoder();
    enc.clearBuffer(b.grads);
    enc.clearBuffer(b.dencoded);
    enc.clearBuffer(b.dlnf);
    for (let l = 0; l < L; l++) {
      enc.clearBuffer(this.layers[l].dres2);
      enc.clearBuffer(this.layers[l].dres3);
    }

    let pass = enc.beginComputePass();
    const ceil = (n, d) => Math.ceil(n / d);

    // ---- FORWARD
    this._dispatch(pass, 'encoder_fwd', [this._u(BT, T, C, o.wpe), b.inputs, b.params, b.params, b.encoded], ceil(BT * C, 256));
    for (let l = 0; l < L; l++) {
      const ly = this.layers[l];
      const resid = l === 0 ? b.encoded : this.layers[l - 1].res3;
      this._dispatch(pass, 'layernorm_fwd', [this._u(BT, C, o.ln1w + l * C, o.ln1b + l * C), resid, b.params, b.params, ly.ln1, ly.ln1_mean, ly.ln1_rstd], ceil(BT, 64));
      this._dispatch(pass, 'matmul_fwd', [this._u(BT, C, 3 * C, o.qkvw + l * 3 * C * C, o.qkvb + l * 3 * C, 1), ly.ln1, b.params, b.params, ly.qkv], ceil(3 * C, 16), ceil(BT, 16));
      this._dispatch(pass, 'attention_fwd', [this._u(B, T, C, NH), ly.qkv, ly.atty, ly.att], ceil(B * NH * T, 64));
      this._dispatch(pass, 'matmul_fwd', [this._u(BT, C, C, o.attprojw + l * C * C, o.attprojb + l * C, 1), ly.atty, b.params, b.params, ly.attproj], ceil(C, 16), ceil(BT, 16));
      this._dispatch(pass, 'residual_fwd', [this._u(BT * C), resid, ly.attproj, ly.res2], ceil(BT * C, 256));
      this._dispatch(pass, 'layernorm_fwd', [this._u(BT, C, o.ln2w + l * C, o.ln2b + l * C), ly.res2, b.params, b.params, ly.ln2, ly.ln2_mean, ly.ln2_rstd], ceil(BT, 64));
      this._dispatch(pass, 'matmul_fwd', [this._u(BT, C, 4 * C, o.fcw + l * 4 * C * C, o.fcb + l * 4 * C, 1), ly.ln2, b.params, b.params, ly.fch], ceil(4 * C, 16), ceil(BT, 16));
      this._dispatch(pass, 'gelu_fwd', [this._u(BT * 4 * C), ly.fch, ly.fchg], ceil(BT * 4 * C, 256));
      this._dispatch(pass, 'matmul_fwd', [this._u(BT, 4 * C, C, o.fcprojw + l * 4 * C * C, o.fcprojb + l * C, 1), ly.fchg, b.params, b.params, ly.fcproj], ceil(C, 16), ceil(BT, 16));
      this._dispatch(pass, 'residual_fwd', [this._u(BT * C), ly.res2, ly.fcproj, ly.res3], ceil(BT * C, 256));
    }
    const lastRes = this.layers[L - 1].res3;
    this._dispatch(pass, 'layernorm_fwd', [this._u(BT, C, o.lnfw, o.lnfb), lastRes, b.params, b.params, b.lnf, b.lnf_mean, b.lnf_rstd], ceil(BT, 64));
    this._dispatch(pass, 'matmul_fwd', [this._u(BT, C, V, o.wte, 0, 0), b.lnf, b.params, b.dummy, b.logits], ceil(V, 16), ceil(BT, 16));
    this._dispatch(pass, 'softmax_ce', [this._u(BT, V), b.logits, b.targets, b.dlogits, b.losses], ceil(BT, 64));

    // ---- BACKWARD
    this._dispatch(pass, 'matmul_bwd_inp', [this._u(BT, V, C, o.wte), b.dlogits, b.params, b.dlnf], ceil(C, 16), ceil(BT, 16));
    this._dispatch(pass, 'matmul_bwd_w', [this._u(BT, V, C, o.wte), b.dlogits, b.lnf, b.grads], ceil(C, 16), ceil(V, 16));
    const dLastRes = this.layers[L - 1].dres3;
    this._dispatch(pass, 'layernorm_bwd_inp', [this._u(BT, C, o.lnfw), b.dlnf, lastRes, b.params, b.lnf_mean, b.lnf_rstd, dLastRes], ceil(BT, 64));
    this._dispatch(pass, 'layernorm_bwd_wb', [this._u(BT, C, o.lnfw, o.lnfb), b.dlnf, lastRes, b.lnf_mean, b.lnf_rstd, b.grads], ceil(C, 64));

    for (let l = L - 1; l >= 0; l--) {
      const ly = this.layers[l];
      const resid = l === 0 ? b.encoded : this.layers[l - 1].res3;
      const dresid = l === 0 ? b.dencoded : this.layers[l - 1].dres3;
      // Residual and matmul backward add to their destinations. These six are
      // shared across layers. GELU and attention overwrite dfch, dpre and dqkv.
      pass.end();
      for (const scratch of [b.dfcproj, b.dfchg, b.dln2, b.dattproj, b.datty, b.dln1]) enc.clearBuffer(scratch);
      pass = enc.beginComputePass();
      this._dispatch(pass, 'residual_bwd', [this._u(BT * C), ly.dres3, ly.dres2, b.dfcproj], ceil(BT * C, 256));
      this._dispatch(pass, 'matmul_bwd_inp', [this._u(BT, C, 4 * C, o.fcprojw + l * 4 * C * C), b.dfcproj, b.params, b.dfchg], ceil(4 * C, 16), ceil(BT, 16));
      this._dispatch(pass, 'matmul_bwd_w', [this._u(BT, C, 4 * C, o.fcprojw + l * 4 * C * C), b.dfcproj, ly.fchg, b.grads], ceil(4 * C, 16), ceil(C, 16));
      this._dispatch(pass, 'matmul_bwd_bias', [this._u(BT, C, o.fcprojb + l * C), b.dfcproj, b.grads], ceil(C, 64));
      this._dispatch(pass, 'gelu_bwd', [this._u(BT * 4 * C), ly.fch, b.dfchg, b.dfch], ceil(BT * 4 * C, 256));
      this._dispatch(pass, 'matmul_bwd_inp', [this._u(BT, 4 * C, C, o.fcw + l * 4 * C * C), b.dfch, b.params, b.dln2], ceil(C, 16), ceil(BT, 16));
      this._dispatch(pass, 'matmul_bwd_w', [this._u(BT, 4 * C, C, o.fcw + l * 4 * C * C), b.dfch, ly.ln2, b.grads], ceil(C, 16), ceil(4 * C, 16));
      this._dispatch(pass, 'matmul_bwd_bias', [this._u(BT, 4 * C, o.fcb + l * 4 * C), b.dfch, b.grads], ceil(4 * C, 64));
      this._dispatch(pass, 'layernorm_bwd_inp', [this._u(BT, C, o.ln2w + l * C), b.dln2, ly.res2, b.params, ly.ln2_mean, ly.ln2_rstd, ly.dres2], ceil(BT, 64));
      this._dispatch(pass, 'layernorm_bwd_wb', [this._u(BT, C, o.ln2w + l * C, o.ln2b + l * C), b.dln2, ly.res2, ly.ln2_mean, ly.ln2_rstd, b.grads], ceil(C, 64));
      this._dispatch(pass, 'residual_bwd', [this._u(BT * C), ly.dres2, dresid, b.dattproj], ceil(BT * C, 256));
      this._dispatch(pass, 'matmul_bwd_inp', [this._u(BT, C, C, o.attprojw + l * C * C), b.dattproj, b.params, b.datty], ceil(C, 16), ceil(BT, 16));
      this._dispatch(pass, 'matmul_bwd_w', [this._u(BT, C, C, o.attprojw + l * C * C), b.dattproj, ly.atty, b.grads], ceil(C, 16), ceil(C, 16));
      this._dispatch(pass, 'matmul_bwd_bias', [this._u(BT, C, o.attprojb + l * C), b.dattproj, b.grads], ceil(C, 64));
      this._dispatch(pass, 'attention_bwd_q', [this._u(B, T, C, NH), ly.qkv, ly.att, b.datty, b.dpre, b.dqkv], ceil(B * NH * T, 64));
      this._dispatch(pass, 'attention_bwd_kv', [this._u(B, T, C, NH), ly.qkv, ly.att, b.datty, b.dpre, b.dqkv], ceil(B * NH * T, 64));
      this._dispatch(pass, 'matmul_bwd_inp', [this._u(BT, 3 * C, C, o.qkvw + l * 3 * C * C), b.dqkv, b.params, b.dln1], ceil(C, 16), ceil(BT, 16));
      this._dispatch(pass, 'matmul_bwd_w', [this._u(BT, 3 * C, C, o.qkvw + l * 3 * C * C), b.dqkv, ly.ln1, b.grads], ceil(C, 16), ceil(3 * C, 16));
      this._dispatch(pass, 'matmul_bwd_bias', [this._u(BT, 3 * C, o.qkvb + l * 3 * C), b.dqkv, b.grads], ceil(3 * C, 64));
      this._dispatch(pass, 'layernorm_bwd_inp', [this._u(BT, C, o.ln1w + l * C), b.dln1, resid, b.params, ly.ln1_mean, ly.ln1_rstd, dresid], ceil(BT, 64));
      this._dispatch(pass, 'layernorm_bwd_wb', [this._u(BT, C, o.ln1w + l * C, o.ln1b + l * C), b.dln1, resid, ly.ln1_mean, ly.ln1_rstd, b.grads], ceil(C, 64));
    }
    this._dispatch(pass, 'encoder_bwd_wte', [this._u(V, BT, C), b.inputs, b.dencoded, b.grads], ceil(V * C, 256));
    this._dispatch(pass, 'encoder_bwd_wpe', [this._u(B, T, C, o.wpe), b.dencoded, b.grads], ceil(T * C, 256));

    // ---- ADAMW
    const nextAdamStep = this.adamStep + 1;
    const numP = ceil(this.numParams, 256);
    this._dispatch(pass, 'grad_norm_sq', [this._u(this.numParams), b.grads, b.partials], numP);
    this._dispatch(pass, 'finish_norm', [this._u(numP), b.partials, b.norm], 1);
    const ab = new ArrayBuffer(48);
    new Uint32Array(ab, 0, 1)[0] = this.numParams;
    new Float32Array(ab, 4, 8).set([lr, beta1, beta2, 1 - Math.pow(beta1, nextAdamStep), 1 - Math.pow(beta2, nextAdamStep), wd, clip, eps]);
    this.device.queue.writeBuffer(this._adamUniform, 0, ab);
    this._dispatch(pass, 'adamw_step', [this._adamUniform, b.params, b.grads, b.m, b.v, b.decay, b.norm], numP);
    pass.end();

    enc.copyBufferToBuffer(b.norm, 0, b.lossRead, BT * 4, 4);
    enc.copyBufferToBuffer(b.losses, 0, b.lossRead, 0, BT * 4);
    this.device.queue.submit([enc.finish()]);
    await b.lossRead.mapAsync(GPUMapMode.READ);
    const lv = new Float32Array(b.lossRead.getMappedRange());
    let sum = 0;
    for (let i = 0; i < BT; i++) sum += lv[i];
    const gnorm = lv[BT];
    b.lossRead.unmap();
    if (!Number.isFinite(sum) || !Number.isFinite(gnorm)) throw new Error('Non-finite WebGPU step');
    this.step++;
    this.adamStep = nextAdamStep;
    return { loss: sum / BT, gnorm, lr };
  }

  destroy() {
    for (const k in this.b) this.b[k]?.destroy?.();
    for (const ly of this.layers) for (const k in ly) ly[k]?.destroy?.();
    for (const ub of this._uniformPool) ub?.destroy?.();
    this._adamUniform?.destroy?.();
    this.device?.destroy?.();
  }
}
