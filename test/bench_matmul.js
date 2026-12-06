// micro-benchmark of matmul kernel variants
const M = 512, K = 64, N = 256;
const A = new Float32Array(M * K).map(() => Math.random() - 0.5);
const Bm = new Float32Array(N * K).map(() => Math.random() - 0.5);
const out = new Float32Array(M * N);

function naive(out, A, B, M, K, N) {
  for (let m = 0; m < M; m++) for (let n = 0; n < N; n++) {
    let s = 0; const a = m * K, b = n * K;
    for (let k = 0; k < K; k++) s += A[a + k] * B[b + k];
    out[m * N + n] = s;
  }
}
function r4(out, A, B, M, K, N) {
  let m = 0;
  for (; m + 4 <= M; m += 4) {
    const a0 = m * K, a1 = a0 + K, a2 = a1 + K, a3 = a2 + K;
    for (let n = 0; n < N; n++) {
      const b = n * K; let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (let k = 0; k < K; k++) { const w = B[b + k]; s0 += A[a0 + k] * w; s1 += A[a1 + k] * w; s2 += A[a2 + k] * w; s3 += A[a3 + k] * w; }
      out[m * N + n] = s0; out[(m + 1) * N + n] = s1; out[(m + 2) * N + n] = s2; out[(m + 3) * N + n] = s3;
    }
  }
}
function r4x2(out, A, B, M, K, N) {
  for (let m = 0; m < M; m += 4) {
    const a0 = m * K, a1 = a0 + K, a2 = a1 + K, a3 = a2 + K;
    for (let n = 0; n < N; n += 2) {
      const b0 = n * K, b1 = b0 + K;
      let s00 = 0, s01 = 0, s10 = 0, s11 = 0, s20 = 0, s21 = 0, s30 = 0, s31 = 0;
      for (let k = 0; k < K; k++) {
        const w0 = B[b0 + k], w1 = B[b1 + k];
        const x0 = A[a0 + k], x1 = A[a1 + k], x2 = A[a2 + k], x3 = A[a3 + k];
        s00 += x0 * w0; s01 += x0 * w1; s10 += x1 * w0; s11 += x1 * w1;
        s20 += x2 * w0; s21 += x2 * w1; s30 += x3 * w0; s31 += x3 * w1;
      }
      const o = m * N + n;
      out[o] = s00; out[o + 1] = s01; out[o + N] = s10; out[o + N + 1] = s11;
      out[o + 2 * N] = s20; out[o + 2 * N + 1] = s21; out[o + 3 * N] = s30; out[o + 3 * N + 1] = s31;
    }
  }
}
function r4x4(out, A, B, M, K, N) {
  for (let m = 0; m < M; m += 4) {
    const a0 = m * K, a1 = a0 + K, a2 = a1 + K, a3 = a2 + K;
    for (let n = 0; n < N; n += 4) {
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
      let o = m * N + n;
      out[o] = s00; out[o + 1] = s01; out[o + 2] = s02; out[o + 3] = s03; o += N;
      out[o] = s10; out[o + 1] = s11; out[o + 2] = s12; out[o + 3] = s13; o += N;
      out[o] = s20; out[o + 1] = s21; out[o + 2] = s22; out[o + 3] = s23; o += N;
      out[o] = s30; out[o + 1] = s31; out[o + 2] = s32; out[o + 3] = s33;
    }
  }
}
for (const [name, f] of [['naive', naive], ['r4', r4], ['r4x2', r4x2], ['r4x4', r4x4]]) {
  for (let w = 0; w < 5; w++) f(out, A, Bm, M, K, N);
  const t0 = performance.now(); const R = 40;
  for (let r = 0; r < R; r++) f(out, A, Bm, M, K, N);
  const dt = (performance.now() - t0) / R;
  console.log(name.padEnd(6), dt.toFixed(2) + 'ms', (2 * M * K * N / dt / 1e6).toFixed(2) + ' GFLOP/s');
}
const os = await import('node:os'); console.log('cores', os.cpus().length, os.cpus()[0].model);
