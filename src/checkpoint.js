import { paramShapes } from './model.js';

const MAGIC = 0x31584247;
const FORMAT = 'glassbox-gpt/1';
const weightOffset = length => 8 + Math.ceil(length / 4) * 4;

export function encodeBrain({ cfg, step, vocab, dataset, params }) {
  const header = new TextEncoder().encode(JSON.stringify({ format: FORMAT, cfg, step, vocab, dataset }));
  const offset = weightOffset(header.length);
  const buffer = new ArrayBuffer(offset + 4 * params.length);
  const view = new DataView(buffer);
  view.setUint32(0, MAGIC, true);
  view.setUint32(4, header.length, true);
  new Uint8Array(buffer, 8, header.length).set(header);
  new Float32Array(buffer, offset).set(params);
  return buffer;
}

export function decodeBrain(buffer) {
  const view = new DataView(buffer);
  if (buffer.byteLength < 8 || view.getUint32(0, true) !== MAGIC) throw new Error('Invalid GBX signature');
  const length = view.getUint32(4, true);
  const offset = weightOffset(length);
  if (!length || offset >= buffer.byteLength) throw new Error('Incomplete GBX header');
  const header = new TextDecoder('utf-8', { fatal: true }).decode(new Uint8Array(buffer, 8, length));
  const { format, cfg, step, vocab, dataset } = JSON.parse(header);
  if (format !== FORMAT || !cfg || ![cfg.L, cfg.C, cfg.NH, cfg.T, cfg.V].every(n => Number.isSafeInteger(n) && n > 0)
      || cfg.C % cfg.NH || !Number.isSafeInteger(step) || step < 0 || !Array.isArray(vocab)
      || vocab.length !== cfg.V || !vocab.every(ch => typeof ch === 'string' && [...ch].length === 1)) {
    throw new Error('Invalid GBX metadata');
  }
  const count = paramShapes(cfg).reduce((total, [, n]) => total + n, 0);
  if (buffer.byteLength - offset !== 4 * count) throw new Error('Incomplete GBX weights');
  const params = new Float32Array(buffer, offset);
  if (!params.every(Number.isFinite)) throw new Error('Invalid GBX weights');
  return { cfg, step, vocab, dataset, params };
}
