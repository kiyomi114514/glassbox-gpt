# GlassBox GPT backend verification

Headless Edge trained on the AMD Radeon RX 5600 XT. WebGPU identified the adapter as `amd rdna-1` with `isFallback: false`. Windows identifies the card as the RX 5600 XT. The hardware measurements below cover this adapter.

## Training throughput

| Engine | Tiny tokens/s | Medium tokens/s | Large tokens/s |
| --- | ---: | ---: | ---: |
| Pure JS, one CPU thread | 5,776 | — | — |
| WASM SIMD, one CPU thread | 13,244 | — | — |
| WebGPU | 90,619 | 6,515 | 4,679 |

WASM SIMD delivered **2.29×** the single-thread Tiny throughput. Each measurement includes forward, backward and AdamW with batch 16, vocabulary 65 and the preset context length. Node 24.20.0 timed 12 steps after four warmups per CPU engine. Edge timed three GPU steps after one warmup, including the loss and gradient-norm readback. All timings exclude app rendering and sampling.

## Correctness and switching

| Check | Result |
| --- | --- |
| `node test/test.js` | All three suites passed. Worst Float64 finite-difference relative error was 8.88e-8. |
| `node test/test_backends.js` | Float32 maximum absolute differences were 1.90e-9 for loss and 8.94e-8 for gradients. Float64 matched exactly. |
| `node test/test_webgpu_cdp.js` | Two consecutive GPU updates matched CPU with maximum absolute differences of 1.02e-7 for loss, 3.36e-7 for gradients and 1.52e-7 for parameters. Adam moments and both step counters also passed. |

The CDP test used three transformer layers, non-tile-aligned dimensions, nonzero Adam moments and active gradient clipping. It also exercised automatic engine selection, live switching, GPU import, pause/export and recovery after destroying the device during training. The worker retains unsynchronized batches for CPU replay if a device becomes unreadable. A separate UI check exercised the EN/ZH selector, active badge and pretrained Addition import. A CPU-only check exercised both SIMD and pure-JS fallback.

In this Windows workspace, the browser subprocess sandbox crashed before verification. The successful PowerShell run set `$env:GBX_CDP_NO_SANDBOX = '1'` before invoking the CDP test. The test used an isolated temporary profile, a loopback server and GPU acceleration.

## Retrained checkpoints

| File | Steps | Validation loss | Exact held-out addition | File size |
| --- | ---: | ---: | ---: | ---: |
| `pretrained/shakespeare-tiny.gbx` | 4,500 | 1.6780 | — | 433,792 bytes |
| `pretrained/addition-tiny.gbx` | 3,500 | 1.9239 | 974 / 1,000 (97.4%) | 420,272 bytes |

`node tools/train_checkpoint.js` trained both Tiny models from seeded initialization with WASM SIMD. Addition used batch 16. Greedy evaluation required the correct digits and terminating newline for every held-out question. Reloading the saved file reproduced 974 correct answers.

Shakespeare used batch 32 and context 64. Validation sampled 512 deterministic windows from the final 10% of the corpus. Reloading the saved file gave **1.677950**, down from **1.780709** for the earlier checkpoint on the same windows. The run finished above the **1.58** target. The seeded JULIET sample has dialogue-like line breaks but still repeats words and invents some spellings.
