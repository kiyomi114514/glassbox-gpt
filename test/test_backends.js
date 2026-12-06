import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { GPT } from '../src/model.js';
import { isWasmSimdSupported } from '../src/wasm_simd.js';

assert.ok(isWasmSimdSupported(), 'This verification needs a Node build with SIMD');
// Exercise ragged rows, columns and reduction sizes, including tied embeddings.
const cfg = { L: 3, C: 15, NH: 3, T: 7, V: 17 };
for (const f64 of [false, true]) {
  const js = new GPT({ ...cfg, f64 }, 37);
  const simd = new GPT({ ...cfg, f64 }, 37, 'wasm-simd');
  assert.equal(simd.backend, f64 ? 'cpu-js' : 'wasm-simd');
  const x = Int32Array.from({ length: 21 }, (_, i) => (i * 5 + 3) % cfg.V);
  const y = Int32Array.from(x, i => (i + 2) % cfg.V);
  const lossDiff = Math.abs(js.forward(x, y, 3, 7) - simd.forward(x, y, 3, 7));
  js.backward();
  simd.backward();
  const gradDiff = js.grads.reduce((max, g, i) => Math.max(max, Math.abs(g - simd.grads[i])), 0);
  assert.ok(lossDiff < 1e-4 && gradDiff < 1e-4);
  if (f64) assert.equal(lossDiff + gradDiff, 0);
  console.log(f64 ? 'Float64' : 'Float32', { lossDiff, gradDiff });
}
const bench = fileURLToPath(new URL('./bench_tiny.js', import.meta.url));
for (const backend of ['cpu-js', 'wasm-simd']) {
  execFileSync(process.execPath, [bench, backend], { stdio: 'inherit' });
}
