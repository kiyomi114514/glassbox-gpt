// Zero-dependency hand-assembled WebAssembly 128-bit SIMD kernel for mmABt:
//   out[m, n] (+)= bias[n] + sum_k A[m, k] * B[n, k]   (Float32, row-major)
// Uses 2x2 outer blocking with f32x4.mul / f32x4.add (4 floats per SIMD op).
// Works in Node.js and all modern browsers (Chrome/Edge/Firefox/Safari) with zero build tools.

function uleb(v) {
  const out = [];
  do { let b = v & 0x7f; v >>>= 7; if (v) b |= 0x80; out.push(b); } while (v);
  return out;
}
function sleb(v) {
  const out = [];
  let more = true;
  while (more) {
    let b = v & 0x7f; v >>= 7;
    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) more = false;
    else b |= 0x80;
    out.push(b);
  }
  return out;
}
function section(id, body) { return [id, ...uleb(body.length), ...body]; }
function strBytes(s) { const b = [...s].map((c) => c.charCodeAt(0)); return [...uleb(b.length), ...b]; }

// WASM opcodes
const I32 = 0x7f, F32 = 0x7d, V128 = 0x7b, VOID = 0x40;
const BLOCK = 0x02, LOOP = 0x03, IF = 0x04, ELSE = 0x05, END = 0x0b, BR = 0x0c, BR_IF = 0x0d;
const LGET = 0x20, LSET = 0x21, LTEE = 0x22;
const F32_LOAD = 0x2a, F32_STORE = 0x38;
const I32_CONST = 0x41, F32_CONST = 0x43;
const I32_EQZ = 0x45, I32_LT_S = 0x48, I32_GE_S = 0x4e;
const I32_ADD = 0x6a, I32_SUB = 0x6b, I32_MUL = 0x6c, I32_AND = 0x71, I32_SHL = 0x74;
const F32_ADD = 0x92, F32_MUL = 0x94;
const SIMD = 0xfd;
// SIMD sub-opcodes (u32 LEB128)
const V128_LOAD = [SIMD, ...uleb(0x00), 0x02, 0x00]; // align=4, offset=0
const V128_CONST_ZERO = [SIMD, ...uleb(0x0c), ...new Array(16).fill(0)];
const F32X4_EXTRACT = (lane) => [SIMD, ...uleb(0x1f), lane];
const F32X4_ADD = [SIMD, ...uleb(0xe4)];
const F32X4_MUL = [SIMD, ...uleb(0xe6)];

function buildMmABtWasm() {
  // Params:
  // 0: outPtr, 1: aPtr, 2: bPtr, 3: biasPtr (-1 if none), 4: M, 5: K, 6: N, 7: acc (0/1)
  // Locals (i32):
  // 8: m, 9: n, 10: k, 11: k4 (K & ~3), 12: kBytes (K<<2), 13: nBytes (N<<2)
  // 14: aRow0, 15: aRow1, 16: bRow0, 17: bRow1, 18: m2 (M & ~1), 19: n2 (N & ~1), 20: oPtr
  // Locals (f32):
  // 21: s00, 22: s01, 23: s10, 24: s11, 25: b0, 26: b1
  // Locals (v128):
  // 27: acc00, 28: acc01, 29: acc10, 30: acc11, 31: va0, 32: va1, 33: vb0, 34: vb1
  const p = { out: 0, a: 1, b: 2, bias: 3, M: 4, K: 5, N: 6, acc: 7 };
  const l = {
    m: 8, n: 9, k: 10, k4: 11, kB: 12, nB: 13, a0: 14, a1: 15, b0: 16, b1: 17, m2: 18, n2: 19, o: 20,
    s00: 21, s01: 22, s10: 23, s11: 24, bi0: 25, bi1: 26,
    v00: 27, v01: 28, v10: 29, v11: 30, va0: 31, va1: 32, vb0: 33, vb1: 34,
  };
  const ic = (v) => [I32_CONST, ...sleb(v)];
  const hsum = (vIdx) => [
    LGET, vIdx, ...F32X4_EXTRACT(0),
    LGET, vIdx, ...F32X4_EXTRACT(1), F32_ADD,
    LGET, vIdx, ...F32X4_EXTRACT(2), F32_ADD,
    LGET, vIdx, ...F32X4_EXTRACT(3), F32_ADD,
  ];
  const f32Zero = [F32_CONST, 0, 0, 0, 0];
  const f32Ld = [F32_LOAD, 0x02, 0x00];
  const f32St = [F32_STORE, 0x02, 0x00];

  // Store helper for single element at (oPtr, sLocal) respecting acc flag
  const storeElem = (oExpr, sLocal) => [
    LGET, p.acc, IF, VOID,
      ...oExpr, LTEE, l.o, LGET, l.o, ...f32Ld, LGET, sLocal, F32_ADD, ...f32St,
    ELSE,
      ...oExpr, LGET, sLocal, ...f32St,
    END,
  ];

  // Single scalar dot for ragged edge at (aRow=l.a0, bRow=l.b0, n=l.n, out=l.o)
  const edgeCell = [
    ...V128_CONST_ZERO, LSET, l.v00,
    ...ic(0), LSET, l.k,
    BLOCK, VOID, LOOP, VOID,
      LGET, l.k, LGET, l.k4, I32_GE_S, BR_IF, 1,
      LGET, l.v00,
      LGET, l.a0, LGET, l.k, ...ic(2), I32_SHL, I32_ADD, ...V128_LOAD,
      LGET, l.b0, LGET, l.k, ...ic(2), I32_SHL, I32_ADD, ...V128_LOAD,
      ...F32X4_MUL, ...F32X4_ADD, LSET, l.v00,
      LGET, l.k, ...ic(4), I32_ADD, LSET, l.k,
      BR, 0,
    END, END,
    ...hsum(l.v00), LSET, l.s00,
    BLOCK, VOID, LOOP, VOID,
      LGET, l.k, LGET, p.K, I32_GE_S, BR_IF, 1,
      LGET, l.s00,
      LGET, l.a0, LGET, l.k, ...ic(2), I32_SHL, I32_ADD, ...f32Ld,
      LGET, l.b0, LGET, l.k, ...ic(2), I32_SHL, I32_ADD, ...f32Ld,
      F32_MUL, F32_ADD, LSET, l.s00,
      LGET, l.k, ...ic(1), I32_ADD, LSET, l.k,
      BR, 0,
    END, END,
    LGET, p.bias, ...ic(0), I32_GE_S, IF, VOID,
      LGET, l.s00, LGET, p.bias, LGET, l.n, ...ic(2), I32_SHL, I32_ADD, ...f32Ld, F32_ADD, LSET, l.s00,
    END,
    ...storeElem([LGET, p.out, LGET, l.m, LGET, l.nB, I32_MUL, I32_ADD, LGET, l.n, ...ic(2), I32_SHL, I32_ADD], l.s00),
  ];

  const code = [
    // precompute k4 = K & ~3, kB = K<<2, nB = N<<2, m2 = M & ~1, n2 = N & ~1
    LGET, p.K, ...ic(-4), I32_AND, LSET, l.k4,
    LGET, p.K, ...ic(2), I32_SHL, LSET, l.kB,
    LGET, p.N, ...ic(2), I32_SHL, LSET, l.nB,
    LGET, p.M, ...ic(-2), I32_AND, LSET, l.m2,
    LGET, p.N, ...ic(-2), I32_AND, LSET, l.n2,

    // Main 2x2 blocked loop: m = 0..m2 step 2, n = 0..n2 step 2
    ...ic(0), LSET, l.m,
    BLOCK, VOID, LOOP, VOID,
      LGET, l.m, LGET, l.m2, I32_GE_S, BR_IF, 1,
      LGET, p.a, LGET, l.m, LGET, l.kB, I32_MUL, I32_ADD, LTEE, l.a0,
      LGET, l.kB, I32_ADD, LSET, l.a1,
      ...ic(0), LSET, l.n,
      BLOCK, VOID, LOOP, VOID,
        LGET, l.n, LGET, l.n2, I32_GE_S, BR_IF, 1,
        LGET, p.b, LGET, l.n, LGET, l.kB, I32_MUL, I32_ADD, LTEE, l.b0,
        LGET, l.kB, I32_ADD, LSET, l.b1,
        ...V128_CONST_ZERO, LSET, l.v00,
        ...V128_CONST_ZERO, LSET, l.v01,
        ...V128_CONST_ZERO, LSET, l.v10,
        ...V128_CONST_ZERO, LSET, l.v11,
        ...ic(0), LSET, l.k,
        // SIMD k loop (step 4)
        BLOCK, VOID, LOOP, VOID,
          LGET, l.k, LGET, l.k4, I32_GE_S, BR_IF, 1,
          // load va0, va1, vb0, vb1 at offset k<<2
          LGET, l.a0, LGET, l.k, ...ic(2), I32_SHL, I32_ADD, ...V128_LOAD, LSET, l.va0,
          LGET, l.a1, LGET, l.k, ...ic(2), I32_SHL, I32_ADD, ...V128_LOAD, LSET, l.va1,
          LGET, l.b0, LGET, l.k, ...ic(2), I32_SHL, I32_ADD, ...V128_LOAD, LSET, l.vb0,
          LGET, l.b1, LGET, l.k, ...ic(2), I32_SHL, I32_ADD, ...V128_LOAD, LSET, l.vb1,
          LGET, l.v00, LGET, l.va0, LGET, l.vb0, ...F32X4_MUL, ...F32X4_ADD, LSET, l.v00,
          LGET, l.v01, LGET, l.va0, LGET, l.vb1, ...F32X4_MUL, ...F32X4_ADD, LSET, l.v01,
          LGET, l.v10, LGET, l.va1, LGET, l.vb0, ...F32X4_MUL, ...F32X4_ADD, LSET, l.v10,
          LGET, l.v11, LGET, l.va1, LGET, l.vb1, ...F32X4_MUL, ...F32X4_ADD, LSET, l.v11,
          LGET, l.k, ...ic(4), I32_ADD, LSET, l.k,
          BR, 0,
        END, END,
        // horizontal sum
        ...hsum(l.v00), LSET, l.s00,
        ...hsum(l.v01), LSET, l.s01,
        ...hsum(l.v10), LSET, l.s10,
        ...hsum(l.v11), LSET, l.s11,
        // tail k loop
        BLOCK, VOID, LOOP, VOID,
          LGET, l.k, LGET, p.K, I32_GE_S, BR_IF, 1,
          LGET, l.a0, LGET, l.k, ...ic(2), I32_SHL, I32_ADD, ...f32Ld, LSET, l.bi0, // reuse bi0=a0k
          LGET, l.a1, LGET, l.k, ...ic(2), I32_SHL, I32_ADD, ...f32Ld, LSET, l.bi1, // reuse bi1=a1k
          // b0k
          LGET, l.s00, LGET, l.bi0, LGET, l.b0, LGET, l.k, ...ic(2), I32_SHL, I32_ADD, ...f32Ld, F32_MUL, F32_ADD, LSET, l.s00,
          LGET, l.s10, LGET, l.bi1, LGET, l.b0, LGET, l.k, ...ic(2), I32_SHL, I32_ADD, ...f32Ld, F32_MUL, F32_ADD, LSET, l.s10,
          // b1k
          LGET, l.s01, LGET, l.bi0, LGET, l.b1, LGET, l.k, ...ic(2), I32_SHL, I32_ADD, ...f32Ld, F32_MUL, F32_ADD, LSET, l.s01,
          LGET, l.s11, LGET, l.bi1, LGET, l.b1, LGET, l.k, ...ic(2), I32_SHL, I32_ADD, ...f32Ld, F32_MUL, F32_ADD, LSET, l.s11,
          LGET, l.k, ...ic(1), I32_ADD, LSET, l.k,
          BR, 0,
        END, END,
        // optional bias
        LGET, p.bias, ...ic(0), I32_GE_S, IF, VOID,
          LGET, p.bias, LGET, l.n, ...ic(2), I32_SHL, I32_ADD, ...f32Ld, LSET, l.bi0,
          LGET, p.bias, LGET, l.n, ...ic(1), I32_ADD, ...ic(2), I32_SHL, I32_ADD, ...f32Ld, LSET, l.bi1,
          LGET, l.s00, LGET, l.bi0, F32_ADD, LSET, l.s00,
          LGET, l.s10, LGET, l.bi0, F32_ADD, LSET, l.s10,
          LGET, l.s01, LGET, l.bi1, F32_ADD, LSET, l.s01,
          LGET, l.s11, LGET, l.bi1, F32_ADD, LSET, l.s11,
        END,
        // write 2x2 tile
        ...storeElem([LGET, p.out, LGET, l.m, LGET, l.nB, I32_MUL, I32_ADD, LGET, l.n, ...ic(2), I32_SHL, I32_ADD], l.s00),
        ...storeElem([LGET, p.out, LGET, l.m, LGET, l.nB, I32_MUL, I32_ADD, LGET, l.n, ...ic(1), I32_ADD, ...ic(2), I32_SHL, I32_ADD], l.s01),
        ...storeElem([LGET, p.out, LGET, l.m, ...ic(1), I32_ADD, LGET, l.nB, I32_MUL, I32_ADD, LGET, l.n, ...ic(2), I32_SHL, I32_ADD], l.s10),
        ...storeElem([LGET, p.out, LGET, l.m, ...ic(1), I32_ADD, LGET, l.nB, I32_MUL, I32_ADD, LGET, l.n, ...ic(1), I32_ADD, ...ic(2), I32_SHL, I32_ADD], l.s11),
        LGET, l.n, ...ic(2), I32_ADD, LSET, l.n,
        BR, 0,
      END, END,
      LGET, l.m, ...ic(2), I32_ADD, LSET, l.m,
      BR, 0,
    END, END,

    // Ragged right column if N is odd (n = n2)
    LGET, l.n2, LGET, p.N, I32_LT_S, IF, VOID,
      LGET, l.n2, LSET, l.n,
      LGET, p.b, LGET, l.n, LGET, l.kB, I32_MUL, I32_ADD, LSET, l.b0,
      ...ic(0), LSET, l.m,
      BLOCK, VOID, LOOP, VOID,
        LGET, l.m, LGET, p.M, I32_GE_S, BR_IF, 1,
        LGET, p.a, LGET, l.m, LGET, l.kB, I32_MUL, I32_ADD, LSET, l.a0,
        ...edgeCell,
        LGET, l.m, ...ic(1), I32_ADD, LSET, l.m,
        BR, 0,
      END, END,
    END,

    // Ragged bottom row if M is odd (m = m2, n = 0..n2-1)
    LGET, l.m2, LGET, p.M, I32_LT_S, IF, VOID,
      LGET, l.m2, LSET, l.m,
      LGET, p.a, LGET, l.m, LGET, l.kB, I32_MUL, I32_ADD, LSET, l.a0,
      ...ic(0), LSET, l.n,
      BLOCK, VOID, LOOP, VOID,
        LGET, l.n, LGET, l.n2, I32_GE_S, BR_IF, 1,
        LGET, p.b, LGET, l.n, LGET, l.kB, I32_MUL, I32_ADD, LSET, l.b0,
        ...edgeCell,
        LGET, l.n, ...ic(1), I32_ADD, LSET, l.n,
        BR, 0,
      END, END,
    END,
    END, // function end
  ];

  const locals = [
    ...uleb(3), // 3 local groups
    ...uleb(13), I32,
    ...uleb(6), F32,
    ...uleb(8), V128,
  ];
  const funcBody = [...locals, ...code];
  const typeSec = section(1, [1, 0x60, 8, I32, I32, I32, I32, I32, I32, I32, I32, 0]);
  const funcSec = section(3, [1, 0]);
  const memSec = section(5, [1, 0x00, ...uleb(16)]); // initial 16 pages (1 MB), grows dynamically
  const expSec = section(7, [
    2,
    ...strBytes('mm'), 0x00, 0,
    ...strBytes('mem'), 0x02, 0,
  ]);
  const codeSec = section(10, [1, ...uleb(funcBody.length), ...funcBody]);
  return new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, ...typeSec, ...funcSec, ...memSec, ...expSec, ...codeSec]);
}

let cached = null;
let supported = null;

export function isWasmSimdSupported() {
  if (supported !== null) return supported;
  try {
    const bytes = buildMmABtWasm();
    supported = typeof WebAssembly !== 'undefined' && WebAssembly.validate(bytes);
  } catch {
    supported = false;
  }
  return supported;
}

export function createWasmSimdKernel() {
  if (!isWasmSimdSupported()) return null;
  if (!cached) {
    const bytes = buildMmABtWasm();
    cached = new WebAssembly.Module(bytes);
  }
  const inst = new WebAssembly.Instance(cached);
  const { mm, mem } = inst.exports;
  let f32 = new Float32Array(mem.buffer);

  function ensureBytes(totalBytes) {
    if (totalBytes <= mem.buffer.byteLength) return;
    const needPages = Math.ceil((totalBytes - mem.buffer.byteLength) / 65536);
    mem.grow(needPages);
    f32 = new Float32Array(mem.buffer);
  }

  return function mmABtWasmSimd(out, A, B, bias, M, K, N, acc) {
    const aLen = M * K, bLen = N * K, oLen = M * N, biLen = bias ? N : 0;
    // Align each region to 16 bytes (4 floats) for clean v128 loads
    const align4 = (x) => (x + 3) & ~3;
    const aOff = 0;
    const bOff = align4(aOff + aLen);
    const biOff = align4(bOff + bLen);
    const oOff = align4(biOff + biLen);
    const totalFloats = oOff + oLen;
    ensureBytes(totalFloats * 4);

    f32.set(A.subarray(0, aLen), aOff);
    f32.set(B.subarray(0, bLen), bOff);
    if (bias) f32.set(bias.subarray(0, N), biOff);
    if (acc) f32.set(out.subarray(0, oLen), oOff);

    mm(oOff * 4, aOff * 4, bOff * 4, bias ? biOff * 4 : -1, M, K, N, acc ? 1 : 0);
    out.set(f32.subarray(oOff, oOff + oLen), 0);
  };
}
