// Train both literary demos from seeded weights. Node only, no packages.
import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { Worker, isMainThread, workerData } from 'node:worker_threads';
import { CharTokenizer, GPT, generate, mulberry32 } from '../src/model.js';
import { PRESETS } from '../src/datasets.js';
import { decodeBrain, encodeBrain } from '../src/checkpoint.js';

const output = new URL('../pretrained/', import.meta.url);
const jobs = {
  shakespeare: { steps: 10000, batch: 32, prompt: 'JULIET:\n', sampleLength: 200 },
  tang: { steps: 4000, batch: 16, prompt: '白日', sampleLength: 80 },
};

function learningRate(step, steps) {
  const peak = PRESETS.tiny.hp.lr, warmup = 100, floor = peak * 0.1;
  if (step <= warmup) return peak * step / warmup;
  const phase = Math.PI * (step - warmup) / (steps - warmup);
  return floor + (peak - floor) * (1 + Math.cos(phase)) / 2;
}

function fillBatch(tokens, random, x, y, T) {
  for (let offset = 0; offset < x.length; offset += T) {
    const start = Math.floor(random() * (tokens.length - T));
    x.set(tokens.subarray(start, start + T), offset);
    y.set(tokens.subarray(start + 1, start + T + 1), offset);
  }
}

// Seed two first-layer heads to attend one and two characters back. The
// position embeddings and projections remain ordinary trainable GBX weights.
function seedLocalHeads(model) {
  const { C, NH, T } = model.cfg, width = C / NH;
  const { wpe, qkvw } = model.p;
  for (let pair = 0; pair < width / 2; pair++) {
    const angle = 2 * Math.PI * [1, 3, 5, 9, 13, 19, 23, 29][pair] / T;
    const i = 2 * pair;
    for (let t = 0; t < T; t++) {
      wpe[t * C + i] = 0.08 * Math.cos(angle * t);
      wpe[t * C + i + 1] = 0.08 * Math.sin(angle * t);
    }
    for (let head = 0; head < 2; head++) {
      const q = (head * width + i) * C + i, k = C * C + q;
      const shift = angle * (head + 1);
      qkvw[q] = qkvw[q + C + 1] = Math.cos(shift);
      qkvw[q + 1] = Math.sin(shift);
      qkvw[q + C] = -Math.sin(shift);
      qkvw[k] = qkvw[k + C + 1] = 1;
    }
  }
}

async function train(name) {
  const { steps, batch, prompt, sampleLength } = jobs[name];
  const text = await readFile(new URL('../data/' + name + '.txt', import.meta.url), 'utf8');
  const tokenizer = new CharTokenizer(text);
  const tokens = Int32Array.from(tokenizer.encode(text));
  const split = Math.floor(tokens.length * 0.9);
  const training = tokens.subarray(0, split), validation = tokens.subarray(split);
  const cfg = { ...PRESETS.tiny.cfg, V: tokenizer.size }, T = cfg.T;
  const model = new GPT(cfg, 1337, 'wasm-simd');
  seedLocalHeads(model);
  const random = mulberry32(1234);
  const x = new Int32Array(batch * T), y = new Int32Array(x.length);
  function validationLoss() {
    const sample = mulberry32(99);
    let total = 0;
    for (let i = 0; i < 16; i++) {
      fillBatch(validation, sample, x, y, T);
      total += model.forward(x, y, batch, T);
    }
    return total / 16;
  }
  console.log(name + ': ' + model.backend + ', B=' + batch + ', T=' + T + ', V=' + cfg.V);
  // Average recent iterates to reduce the sampling noise in the shipped weights.
  const average = model.params.slice();
  for (let step = 1; step <= steps; step++) {
    fillBatch(training, random, x, y, T);
    model.zeroGrad();
    model.forward(x, y, batch, T);
    model.backward();
    model.update({ lr: learningRate(step, steps) });
    for (let i = 0; i < average.length; i++) average[i] += 0.01 * (model.params[i] - average[i]);
    if (step % 500 === 0 && step < steps) {
      console.log(name + ': step ' + step + ', val loss ' + validationLoss().toFixed(4));
    }
  }

  const checkpoint = new URL(name + '-tiny.gbx', output);
  const temporary = new URL(checkpoint.href + '.' + process.pid + '.tmp');
  try {
    const bytes = encodeBrain({ cfg, params: average, step: steps, vocab: tokenizer.chars, dataset: name });
    await writeFile(temporary, new Uint8Array(bytes));
    const saved = decodeBrain(Uint8Array.from(await readFile(temporary)).buffer);
    model.params.set(saved.params);
    const val = validationLoss();
    if (!Number.isFinite(val)) throw new Error('Non-finite validation loss: ' + name);
    const sample = tokenizer.decode(generate(model, tokenizer.encode(prompt), sampleLength,
      { temperature: 0.75, rand: mulberry32(7) }));
    await rename(temporary, checkpoint);
    console.log(name + ': step ' + steps + ', final val loss ' + val.toFixed(6) + ', ' +
      bytes.byteLength + ' bytes\n' + prompt + sample);
  } finally { await rm(temporary, { force: true }); }
}

if (isMainThread) {
  await mkdir(output, { recursive: true });
  const names = process.argv.slice(2);
  if (names.some(name => !Object.hasOwn(jobs, name))) throw new Error('Choose shakespeare or tang');
  await Promise.all([...new Set(names.length ? names : Object.keys(jobs))].map(name => new Promise((resolve, reject) => {
    const worker = new Worker(new URL(import.meta.url), { workerData: name });
    worker.on('error', reject);
    worker.on('exit', code => code ? reject(new Error(name + ' exited with ' + code)) : resolve());
  })));
} else {
  await train(workerData);
}
