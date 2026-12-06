// Single-thread engine benchmark. Run with node test/bench_tiny.js.
import { readFileSync } from 'node:fs';
import { CharTokenizer, GPT, mulberry32 } from '../src/model.js';

const text = readFileSync(new URL('../data/shakespeare.txt', import.meta.url), 'utf8');
const tok = new CharTokenizer(text), data = tok.encode(text), rand = mulberry32(5);
const T = 64, B = 16, warmup = 4, measured = 12;
const model = new GPT({ L: 2, C: 64, NH: 4, T, V: tok.size }, 1, process.argv[2]);
const x = new Int32Array(B * T), y = new Int32Array(B * T);
const times = [0, 0, 0];
let loss;
for (let step = 0; step < warmup + measured; step++) {
  for (let b = 0; b < B; b++) {
    const start = Math.floor(rand() * (data.length - T));
    for (let t = 0; t < T; t++) { x[b * T + t] = data[start + t]; y[b * T + t] = data[start + t + 1]; }
  }
  const t0 = performance.now();
  model.zeroGrad();
  loss = model.forward(x, y, B, T);
  const t1 = performance.now();
  model.backward();
  const t2 = performance.now();
  model.update({ lr: 3e-3 });
  const t3 = performance.now();
  if (step >= warmup) { times[0] += t1 - t0; times[1] += t2 - t1; times[2] += t3 - t2; }
}
const ms = times.reduce((sum, n) => sum + n, 0);
console.log(`${model.backend}: ${Math.round(measured * B * T * 1000 / ms)} tokens/s, loss ${loss.toFixed(6)}`);
console.log('ms/step (forward + zeroGrad, backward, update)', times.map(n => (n / measured).toFixed(2)).join(', '));
