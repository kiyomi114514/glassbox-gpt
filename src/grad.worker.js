// Gradient helper: computes loss + gradients for one shard of a batch (data parallelism).
import { GPT } from './model.js';

let model = null;
self.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === 'init') {
    model = new GPT(msg.cfg, 1);
    self.postMessage({ type: 'ready' });
  } else if (msg.type === 'grad') {
    model.params.set(msg.params);
    model.zeroGrad();
    const loss = model.forward(msg.x, msg.y, msg.B, msg.T);
    model.backward();
    const grads = model.grads.slice();
    self.postMessage({ type: 'grad', id: msg.id, loss, grads }, [grads.buffer]);
  }
};
