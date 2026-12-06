// Gradient helper: computes loss + gradients for one shard of a batch (data parallelism).
import { GPT } from './model.js';

let model = null;
self.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === 'init') {
    model = new GPT(msg.cfg, 1, msg.backend);
    self.postMessage({ type: 'ready' });
  } else if (msg.type === 'grad') {
    const { id, buffer, x, y, B, T } = msg;
    model.params.set(buffer);
    model.zeroGrad();
    const loss = model.forward(x, y, B, T);
    model.backward();
    buffer.set(model.grads);
    self.postMessage({ type: 'grad', id, loss, buffer, x, y }, [buffer.buffer, x.buffer, y.buffer]);
  }
};
