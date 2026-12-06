// Node test-suite: gradient check (float64), overfit test, and speed benchmark.
import { GPT, mulberry32, CharTokenizer, generate } from '../src/model.js';
import { readFileSync } from 'node:fs';

let failures = 0;
const ok = (cond, msg) => { console.log((cond ? '  PASS ' : '  FAIL ') + msg); if (!cond) failures++; };

// ---------------------------------------------------------------- 1. gradient check
{
  console.log('1) finite-difference gradient check (float64, every parameter tensor)');
  const cfg = { V: 7, T: 5, C: 8, NH: 2, L: 2, f64: true };
  const model = new GPT(cfg, 42);
  // perturb LN params / biases away from trivial init so their grads are exercised
  const rnd = mulberry32(7);
  for (const k of ['ln1w', 'ln1b', 'ln2w', 'ln2b', 'lnfw', 'lnfb', 'qkvb', 'attprojb', 'fcb', 'fcprojb'])
    for (let i = 0; i < model.p[k].length; i++) model.p[k][i] += (rnd() - 0.5) * 0.5;
  for (let i = 0; i < model.params.length; i++) model.params[i] *= 10; // larger weights -> non-trivial attention
  const B = 2, T = 5;
  const x = [], y = [];
  for (let i = 0; i < B * T; i++) { x.push(Math.floor(rnd() * cfg.V)); y.push(Math.floor(rnd() * cfg.V)); }
  model.zeroGrad();
  model.forward(x, y, B, T);
  model.backward();
  const analytic = Float64Array.from(model.grads);
  let worst = 0, worstName = '';
  let off = 0;
  for (const [name, n] of model.shapes) {
    let maxRel = 0;
    const idxs = n <= 24 ? [...Array(n).keys()] : Array.from({ length: 24 }, () => Math.floor(rnd() * n));
    for (const j of idxs) {
      const i = off + j, old = model.params[i], h = 1e-5;
      model.params[i] = old + h; const lp = model.forward(x, y, B, T);
      model.params[i] = old - h; const lm = model.forward(x, y, B, T);
      model.params[i] = old;
      const num = (lp - lm) / (2 * h), an = analytic[i];
      // note: key-bias grads are exactly 0 in theory (softmax shift-invariance), so guard tiny magnitudes
      const rel = Math.abs(num - an) / Math.max(1e-3, Math.abs(num) + Math.abs(an));
      if (rel > maxRel) maxRel = rel;
    }
    if (maxRel > worst) { worst = maxRel; worstName = name; }
    console.log(`     ${name.padEnd(9)} max rel err ${maxRel.toExponential(2)}`);
    off += n;
  }
  ok(worst < 1e-5, `all gradients match (worst ${worst.toExponential(2)} in ${worstName})`);
}

// ---------------------------------------------------------------- 2. learns a pattern
{
  console.log('2) model memorises a repeating sequence');
  const text = 'abcdefgh'.repeat(20);
  const tok = new CharTokenizer(text);
  const data = tok.encode(text);
  const cfg = { V: tok.size, T: 16, C: 32, NH: 4, L: 2 };
  const model = new GPT(cfg, 1);
  const rnd = mulberry32(3);
  let first = 0, last = 0;
  for (let s = 0; s < 150; s++) {
    const B = 4, T = 16, x = [], y = [];
    for (let b = 0; b < B; b++) { const o = Math.floor(rnd() * (data.length - T - 1)); for (let t = 0; t < T; t++) { x.push(data[o + t]); y.push(data[o + t + 1]); } }
    model.zeroGrad();
    const loss = model.forward(x, y, B, T);
    model.backward(); model.update({ lr: 3e-3 });
    if (s === 0) first = loss; last = loss;
  }
  const out = tok.decode(generate(model, tok.encode('abc'), 13, { temperature: 0 }));
  console.log(`     loss ${first.toFixed(3)} -> ${last.toFixed(4)}, greedy "abc" + "${out}"`);
  ok(last < 0.05 && out === 'defghabcdefgh', 'loss collapses and generation is exact');
}

// ---------------------------------------------------------------- 3. shakespeare speed + learning
{
  console.log('3) Tiny-Shakespeare: throughput and early learning');
  const text = readFileSync(new URL('../data/shakespeare.txt', import.meta.url), 'utf8');
  const tok = new CharTokenizer(text);
  const data = tok.encode(text);
  const cfg = { V: tok.size, T: 64, C: 64, NH: 4, L: 2 };
  const model = new GPT(cfg, 1);
  console.log(`     vocab ${tok.size}, params ${model.numParams.toLocaleString()}`);
  const rnd = mulberry32(5);
  const B = 8, T = 64, steps = +(process.env.STEPS || 60);
  let t0 = performance.now(), first = 0, last = 0, ema = 0;
  for (let s = 0; s < steps; s++) {
    const x = [], y = [];
    for (let b = 0; b < B; b++) { const o = Math.floor(rnd() * (data.length - T - 1)); for (let t = 0; t < T; t++) { x.push(data[o + t]); y.push(data[o + t + 1]); } }
    model.zeroGrad();
    const loss = model.forward(x, y, B, T);
    model.backward(); model.update({ lr: 3e-3 });
    if (s === 0) { first = loss; ema = loss; }
    ema = 0.9 * ema + 0.1 * loss; last = ema;
  }
  const dt = (performance.now() - t0) / 1000;
  console.log(`     ${steps} steps in ${dt.toFixed(1)}s = ${(steps / dt).toFixed(1)} steps/s, ${(steps * B * T / dt / 1000).toFixed(1)}k tok/s`);
  console.log(`     loss ${first.toFixed(3)} -> ${last.toFixed(3)} (uniform = ${Math.log(tok.size).toFixed(3)})`);
  console.log('     sample: ' + JSON.stringify(tok.decode(generate(model, tok.encode('ROMEO:'), 80, { temperature: 0.8, rand: mulberry32(1) }))));
  ok(last < first - 0.8, 'loss drops substantially');
}

console.log(failures ? `\n${failures} FAILURE(S)` : '\nALL TESTS PASSED');
process.exit(failures ? 1 : 0);
