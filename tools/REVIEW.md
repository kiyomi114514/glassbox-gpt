# GlassBox GPT engine and worker review

## Single-thread throughput

- **4,781 → 5,460 tokens/s (+14.2%)**, comparing the original and revised engines in interleaved runs after the browser checks. These are medians of five fresh Node processes per version. Median backward time fell from 138.72 to 118.32 ms per step.
- Tiny, Shakespeare vocabulary of 65, two layers, 64 channels, four heads, context 64, batch 16. Run `node test/bench_tiny.js` with Node 24.20.0 on an Intel Core i3-12100F. Each run uses the same seeded batches, warms up for four steps, then times 12 complete forward, backward and AdamW updates. Dataset loading, batch sampling and UI work are outside the timer.
- The baseline Node CPU profile put the blocked matrix multiply first, followed by attention backward, attention forward and GELU backward. The changes retain the matrix kernel, tile its transposes, cache layer views, accumulate attention channels in registers, and reuse the forward GELU gate in its derivative.

## Corrections

- The trainer applies control messages in arrival order between committed updates. Pause/restart, thread changes, reinitialization and import previously could strand promises or let an old loop update a replacement model. Helper errors now settle pending jobs and report a training error.
- Uneven batches now give the trainer a shard and weight every mean gradient by its sample count. Active helpers exchange reusable buffers containing weights on the outbound trip and gradients on return. Batch buffers also return for reuse. Resizing the pool retains compatible workers and caps active helpers at batch size minus one.
- Training can sample the final legal window. Validation accepts exactly one available window and uses an independent deterministic sampler. Reinitialization resets sampling and metrics. Imports rebuild probe and PCA state for the restored model dimensions.
- Backward transposes preserve Float64 precision. Cross-entropy uses log-sum-exp for improbable targets, reinitialization clears trained biases, and AdamW includes both embedding matrices in matrix decay. Weight-only checkpoints keep their display step and restart Adam bias correction with fresh moments.
- Generation projects only the final token and shares activation storage across context lengths. Training transposes are released with their model. Removed unused worker histories and bounded validation history.
- Custom probes and prompts preserve Unicode code points. Snapshot prediction counts respect small vocabularies. Low-temperature sampling remains stable, including a zero RNG draw with top-k filtering. Corpus HTTP failures now surface as load errors. The Tang probe uses the corpus spelling `牀`, so its first character survives tokenization.

## Verification

- `node test/test.js` passed all three suites. The worst Float64 finite-difference relative error was `8.88e-8`. Targeted checks also covered extreme cross-entropy, changing decoding windows, Unicode, failed corpus loads and the disjoint 9,000/1,000 addition split.
- A Node worker-thread harness delayed real helper replies, then requested pause/restart, thread changes, reinitialization and import. A five-example batch split over three workers matched a serial update to `6.64e-16` maximum absolute parameter error. It also resumed with eight requested threads and five examples. An injected helper failure left the checkpoint at step zero, and a subsequent start trained successfully.
- A checkpoint with different depth, width and context length produced finite PCA and attention snapshots. A truncated checkpoint raised a worker error and preserved the previous weights.
- `tools/cdp_check.js` exercised the normal dataset controls in headless Chrome with four training threads. Each observation began after a matching probe and a fresh training update, then ran for 30.5 seconds. The checker logged zero page or worker exceptions and zero console errors. Chrome used a fresh local-only profile and software rendering inside the workspace sandbox. The launch also required Chrome's `--no-sandbox` flag because its child processes failed to start inside that sandbox.

| Dataset | Start step | End step | Final displayed loss |
| --- | ---: | ---: | ---: |
| Shakespeare | 8 | 226 | 2.472 |
| Addition | 1 | 309 | 1.737 |
| Tang poems | 1 | 117 | 6.120 |
| Custom, 3,120 characters | 1 | 167 | 0.070 |

## UI findings for the concurrent editor

- `src/app.js` can apply dataset fetches out of order after rapid changes. A request ID checked after `await load()` would keep the selected dataset, metadata and trainer in sync.
- The checkpoint UI sets the displayed step to zero on every ready message and retains old charts on a same-dataset import. It also parses short or malformed checkpoint headers without handling read or JSON errors.
- The logit lens renders five chips even when the worker reports fewer candidates. With a one-character vocabulary the surprise color also divides by `log(1)`. Use `Math.min(5, K)` and define the uniform single-token surprise as zero.
- The animation frame redraws the embedding and attention canvases while offscreen or paused. Tang has 2,399 vocabulary entries. The CSS reduced-motion rule stops CSS animations, while the JavaScript scan and canvas redraw continue.
- `index.html` gives the completion prompt no accessible name. The probe loses keyboard focusability when `src/app.js` removes `contenteditable` and attaches a click-only editor.
