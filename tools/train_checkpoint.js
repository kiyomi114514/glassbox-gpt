// Reproduce the two public demo checkpoints with Node, from the repository root.
import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { Worker, isMainThread, workerData } from 'node:worker_threads';
import { setImmediate } from 'node:timers/promises';
import { CharTokenizer, GPT, generate, mulberry32 } from '../src/model.js';
import { DATASETS, PRESETS } from '../src/datasets.js';
import { decodeBrain, encodeBrain } from '../src/checkpoint.js';

const output = new URL('../pretrained/', import.meta.url);
const { cfg, hp } = PRESETS.tiny;
const B = workerData === 'shakespeare' ? 32 : hp.batch, T = cfg.T;

function batch(tokens, random, length = T, starts) {
  const x = new Int32Array(B * length), y = new Int32Array(x.length);
  for (let b = 0; b < B; b++) {
    const offset = starts ? starts[Math.floor(random() * starts.length)] : Math.floor(random() * (tokens.length - length));
    x.set(tokens.subarray(offset, offset + length), b * length);
    y.set(tokens.subarray(offset + 1, offset + length + 1), b * length);
  }
  return { x, y };
}

function validationLoss(model, validation) {
  const random = mulberry32(99);
  let loss = 0;
  for (let i = 0; i < 16; i++) {
    const { x, y } = batch(validation, random);
    loss += model.forward(x, y, B, T);
  }
  return loss / 16;
}

function accuracy(model, tokenizer, heldOut) {
  let correct = 0;
  for (const [question, answer] of heldOut) {
    const ids = generate(model, tokenizer.encode('\n' + question), answer.length + 1, { temperature: 0 });
    if (tokenizer.decode(ids) === answer + '\n') correct++;
  }
  return correct / heldOut.length;
}

async function train(name) {
  const addition = name === 'addition';
  const dataset = addition ? await DATASETS.addition.load()
    : { text: await readFile(new URL('../data/shakespeare.txt', import.meta.url), 'utf8') };
  const tokenizer = new CharTokenizer(dataset.text + (dataset.valText || ''));
  const tokens = Int32Array.from(tokenizer.encode(dataset.text));
  const split = addition ? tokens.length : Math.floor(0.9 * tokens.length);
  const training = tokens.subarray(0, split);
  const validation = addition ? Int32Array.from(tokenizer.encode(dataset.valText)) : tokens.subarray(split);
  // Mix isolated questions (the interactive prompt) with full-context running text.
  const starts = [];
  if (addition) for (let i = 0; i < training.length - T; i++) {
    if (training[i] === tokenizer.stoi.get('\n')) starts.push(i);
  }
  const model = new GPT({ ...cfg, V: tokenizer.size }, 1337, 'wasm-simd');
  const checkpoint = new URL(name + '-tiny.gbx', output);
  const random = mulberry32(1234);
  const minSteps = 3500, maxSteps = 4500;
  let best = -Infinity;
  let saved;
  while (model.step < maxSteps) {
    const step = model.step + 1;
    const length = addition && step % 4 !== 0 ? 10 : T;
    const { x, y } = batch(training, random, length, addition ? starts : undefined);
    model.zeroGrad();
    model.forward(x, y, B, length);
    model.backward();
    const progress = Math.max(0, (step - 60) / (maxSteps - 60));
    const lr = hp.lr * Math.min(1, step / 60) * (0.2 + 0.8 * (1 + Math.cos(Math.PI * progress)) / 2);
    model.update({ lr });
    if (step % 250) continue;
    const val = validationLoss(model, validation);
    const acc = addition ? accuracy(model, tokenizer, dataset.evalSet) : null;
    const metrics = 'step ' + step + ', val loss ' + val.toFixed(4)
      + (addition ? ', held-out accuracy ' + (100 * acc).toFixed(1) + '% (1,000 sums)' : '');
    console.log(name + ': ' + metrics);
    await setImmediate(); // Let the worker flush progress between validation runs.
    const score = addition ? acc : -val;
    if (step >= minSteps && (score > best || (score === best && val < saved.val))) {
      const bytes = encodeBrain({ ...model.serialize(), vocab: tokenizer.chars, dataset: name });
      const temporary = new URL(checkpoint.href + '.' + process.pid + '.tmp');
      try {
        await writeFile(temporary, new Uint8Array(bytes));
        await rename(temporary, checkpoint);
      } finally { await rm(temporary, { force: true }); }
      saved = { val, metrics, size: bytes.byteLength };
      best = score;
    }
    if (step >= minSteps && (addition ? acc >= 0.95 : val < 1.58)) break;
  }
  console.log('Saved ' + name + ': ' + saved.metrics + ', ' + saved.size + ' bytes');
  if (!addition) {
    const bytes = Uint8Array.from(await readFile(checkpoint));
    model.params.set(decodeBrain(bytes.buffer).params);
    const prompt = 'JULIET:\n';
    console.log(prompt + tokenizer.decode(generate(model, tokenizer.encode(prompt), 200,
      { temperature: 0.75, rand: mulberry32(7) })));
  }
}

if (isMainThread) {
  await mkdir(output, { recursive: true });
  await Promise.all(['shakespeare', 'addition'].map(name => new Promise((resolve, reject) => {
    const worker = new Worker(new URL(import.meta.url), { workerData: name });
    worker.on('error', reject);
    worker.on('exit', code => code ? reject(new Error(name + ' exited with ' + code)) : resolve());
  })));
} else {
  await train(workerData);
}
