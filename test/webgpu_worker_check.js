import { PRESETS } from '../src/datasets.js';

// Exercise the actual worker protocol. Only the test bootstrap has access to the
// GPUDevice, so the recovery check needs no production debug messages.
export async function verifyWorker(isFallback) {
  const gpuURL = new URL('../src/webgpu.js', import.meta.url);
  const trainerURL = new URL('../src/trainer.worker.js', import.meta.url);
  const bootstrap = `
    import { WebGPUGPT } from ${JSON.stringify(gpuURL.href)};
    const create = WebGPUGPT.create.bind(WebGPUGPT);
    let device;
    WebGPUGPT.create = async (...args) => {
      const gpu = await create(...args);
      device = gpu.device;
      return gpu;
    };
    self.addEventListener('message', e => {
      if (e.data.type === 'simulateLoss') device.destroy();
    });
    await import(${JSON.stringify(trainerURL.href)});
  `;
  const url = URL.createObjectURL(new Blob([bootstrap], { type: 'text/javascript' }));
  const w = new Worker(url, { type: 'module' });
  const messages = [];
  let wake;
  w.onmessage = ({ data }) => { messages.push(data); wake?.(); };
  w.onerror = e => { messages.push({ type: 'error', message: e.message }); wake?.(); };
  const send = data => w.postMessage(data);
  async function next(type) {
    for (;;) {
      const error = messages.find(m => m.type === 'error');
      if (error) throw new Error(error.message);
      const i = messages.findIndex(m => m.type === type);
      if (i >= 0) return messages.splice(i, 1)[0];
      await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error('Worker timed out waiting for ' + type)), 30000);
        wake = () => { clearTimeout(timer); wake = null; resolve(); };
      });
    }
  }
  function expect(value, message) { if (!value) throw new Error(message); }
  async function backend(expected) {
    const msg = await next('backend');
    expect(msg.backend === expected, 'Expected ' + expected + ', got ' + JSON.stringify(msg));
    return msg;
  }
  async function weights() {
    send({ type: 'export' });
    return next('export');
  }
  const dataset = { name: 'custom', text: 'abcdefg'.repeat(300), probe: 'abc', sampleLen: 2 };
  try {
    const caps = await next('capabilities');
    const cpu = caps.wasmSimd ? 'wasm-simd' : 'cpu-js';
    send({ type: 'init', runId: 1, dataset, cfg: PRESETS.tiny.cfg, hp: { batch: 3 }, threads: 2, engine: 'auto' });
    await backend(cpu);
    await next('ready');
    send({ type: 'start' });
    await next('stats');
    send({ type: 'pause' });
    const before = await weights();
    send({ type: 'engine', engine: 'webgpu' });
    await backend('webgpu');
    send({ type: 'start' });
    let stats;
    do { stats = await next('stats'); } while (stats.step <= before.step);
    send({ type: 'pause' });
    const trained = await weights();
    expect(trained.step > before.step && trained.params.some((v, i) => v !== before.params[i]), 'No GPU training progress');
    send({ type: 'engine', engine: 'cpu-js' });
    await backend('cpu-js');
    const switched = await weights();
    expect(switched.step === trained.step && switched.params.every((v, i) => v === trained.params[i]), 'Switch changed parameters');
    send({ type: 'engine', engine: 'webgpu' });
    await backend('webgpu');
    send({ ...before, type: 'import' });
    await backend('webgpu');
    await next('ready');
    const imported = await weights();
    expect(imported.step === before.step && imported.params.every((v, i) => v === before.params[i]), 'GPU import changed parameters');
    // Stats left over from the pre-import run can have higher display steps.
    messages.splice(0);
    send({ type: 'start' });
    do { stats = await next('stats'); } while (stats.step <= before.step);
    send({ type: 'simulateLoss' });
    const notice = await backend(cpu);
    expect(notice.warning, 'Missing device-loss notification');
    send({ type: 'pause' });
    const recovered = await weights();
    expect(recovered.step >= stats.step && recovered.params.every(Number.isFinite), 'Lost updates during recovery');
    send({ type: 'init', runId: 2, dataset, cfg: PRESETS.large.cfg, hp: { batch: 1 }, engine: 'auto' });
    await backend(isFallback ? cpu : 'webgpu');
    await next('ready');
    return 'Passed auto selection, sharded CPU training, GPU training, pause/export, live switch, import and device loss';
  } finally { w.terminate(); URL.revokeObjectURL(url); }
}
