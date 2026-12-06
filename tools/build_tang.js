// Builds data/tang.txt: regulated Tang poems (五言/七言), one poem per line, rare characters filtered out.
import { writeFileSync } from 'node:fs';
const base = 'https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/master/%E5%85%A8%E5%94%90%E8%AF%97/poet.tang.';
const poems = [];
for (let k = 0; k < 58000; k += 1000) {
  try {
    const r = await fetch(base + k + '.json');
    if (!r.ok) { console.log('skip', k, r.status); continue; }
    const arr = await r.json();
    for (const p of arr) {
      const lines = p.paragraphs || [];
      if (lines.length < 2 || lines.length > 4) continue;
      const ok = lines.every((l) => /^([\u4e00-\u9fff]{5}|[\u4e00-\u9fff]{7})，([\u4e00-\u9fff]{5}|[\u4e00-\u9fff]{7})。$/.test(l));
      if (!ok) continue;
      const len = lines[0].length;
      if (!lines.every((l) => l.length === len)) continue;
      poems.push(lines.join(''));
    }
    console.log(k, poems.length);
    if (poems.length > 26000) break;
  } catch (e) { console.log('err', k, e.message); }
}
const freq = new Map();
for (const p of poems) for (const ch of p) freq.set(ch, (freq.get(ch) || 0) + 1);
const keep = new Set([...freq.entries()].sort((a, b) => b[1] - a[1]).slice(0, 2400).map((e) => e[0]));
const kept = poems.filter((p) => [...p].every((ch) => keep.has(ch)));
// deterministic shuffle so the validation split is a fair sample
let s = 42; const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
for (let i = kept.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [kept[i], kept[j]] = [kept[j], kept[i]]; }
const text = kept.join('\n') + '\n';
writeFileSync(new URL('../data/tang.txt', import.meta.url), text);
console.log('poems', kept.length, 'chars', text.length, 'vocab', new Set(text).size);
