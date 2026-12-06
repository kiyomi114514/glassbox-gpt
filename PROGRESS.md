# GlassBox GPT — progress log (for resuming after quota refresh)

Goal: a zero-dependency web app that trains a real GPT from scratch *in the browser* and makes every
internal visible live (attention arcs, embedding galaxy, logit lens, neuron atlas, sample timeline,
arithmetic grokking meter). Hand-written forward+backward in JS, gradient-checked.

## Layout
- `src/model.js` — GPT engine (forward/backward/AdamW/sampling/logit lens). Verified by `node test/test.js`.
- `src/trainer.worker.js` — training loop + snapshots; `src/grad.worker.js` — data-parallel helpers.
- `src/datasets.js`, `src/app.js`, `index.html`, `style.css` — UI.
- `data/shakespeare.txt`, `data/tang.txt` (built by `tools/build_tang.js`).
- `serve.js` — zero-dep static server: `node serve.js` → http://localhost:8080

## Status
- [x] Engine + gradcheck + overfit test (ALL PASS). 4x4-blocked matmul: ~7 steps/s (B=8,T=64,108k params) single thread.
- [x] Trainer worker + helper workers
- [ ] Datasets, server, UI
- [ ] Browser test (browser subagent) + polish
- [ ] Codex review (codex.exe at C:\Program Files\WindowsApps\OpenAI.Codex_*\app\resources\codex.exe, `codex exec`)
- [ ] README, i18n (中文), checkpoints, stretch: WebGPU

## Notes
- Resume timer set for ~02:35 local (5h after start).
