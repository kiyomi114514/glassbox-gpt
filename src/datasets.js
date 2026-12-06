// Dataset definitions. Each resolves to { name, text, probe, samplePrompt, sampleLen, evalSet? }.
import { mulberry32 } from './model.js';

async function loadText(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} (HTTP ${response.status})`);
  return response.text();
}

export const DATASETS = {
  shakespeare: {
    label: 'Shakespeare', labelZh: '莎士比亚',
    blurb: '1 MB of Shakespeare plays. Watch spelling, words, names and dialogue format emerge.',
    blurbZh: '1MB 莎士比亚剧本。看它从乱码中逐步学会拼写、单词、人名和对白格式。',
    async load() {
      const text = await loadText('data/shakespeare.txt');
      return { name: 'shakespeare', text, probe: 'ROMEO:\nBut soft! what light through yonder window breaks?\n', samplePrompt: '\n', sampleLen: 260 };
    },
  },
  tang: {
    label: 'Tang poems', labelZh: '全唐诗',
    blurb: '20k+ regulated Tang poems (5/7-character lines). Watch it discover meter, rhyme and punctuation.',
    blurbZh: '两万多首五言/七言唐诗。看它自己发现字数、对仗、标点和韵律。',
    async load() {
      const text = await loadText('data/tang.txt');
      return { name: 'tang', text, probe: '牀前明月光，疑是地上霜。舉頭望明月，低頭思故鄉。', samplePrompt: '\n', sampleLen: 120 };
    },
  },
  addition: {
    label: 'Addition (grokking)', labelZh: '两位数加法（顿悟）',
    blurb: 'Only examples like "37+48=85", never the rule. 10% of problems are held out: watch accuracy on unseen sums jump.',
    blurbZh: '只给它看 "37+48=85" 这样的例子，从不告诉它规则。10% 的题目从不出现在训练中——看它在没见过的题上准确率突然跃升。',
    async load() {
      const rnd = mulberry32(2024);
      const pairs = [];
      for (let a = 0; a < 100; a++) for (let b = 0; b < 100; b++) pairs.push([a, b]);
      for (let i = pairs.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [pairs[i], pairs[j]] = [pairs[j], pairs[i]]; }
      const held = pairs.slice(0, 1000), trainPairs = pairs.slice(1000);
      const lines = [];
      for (let rep = 0; rep < 12; rep++) {
        for (let i = trainPairs.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [trainPairs[i], trainPairs[j]] = [trainPairs[j], trainPairs[i]]; }
        for (const [a, b] of trainPairs) lines.push(`${a}+${b}=${a + b}`);
      }
      // validation text uses held-out problems only, so "val loss" really measures generalisation
      const valLines = held.map(([a, b]) => `${a}+${b}=${a + b}`);
      const text = lines.join('\n') + '\n';
      const valText = valLines.concat(valLines, valLines).join('\n') + '\n';
      const evalSet = held.map(([a, b]) => [`${a}+${b}=`, String(a + b)]);
      return { name: 'addition', text, valText, probe: '\n23+45=68\n71+19=90\n36+58=94\n8+67=75\n', samplePrompt: '\n', sampleLen: 120, evalSet };
    },
  },
  custom: {
    label: 'Your own text', labelZh: '你自己的文本',
    blurb: 'Paste anything: code, lyrics, a novel, chat logs. Needs ~20k+ characters to be interesting.',
    blurbZh: '粘贴任何东西：代码、歌词、小说、聊天记录。至少两万字符效果更好。',
    async load(text) {
      const chars = [];
      for (const ch of text) { chars.push(ch); if (chars.length === 64) break; }
      return { name: 'custom', text, probe: chars.join(''), samplePrompt: chars[0] || '\n', sampleLen: 240 };
    },
  },
};

export const PRESETS = {
  tiny: { label: 'Tiny · 2 layers · 64d', cfg: { L: 2, C: 64, NH: 4, T: 64 }, hp: { lr: 3e-3, batch: 16 } },
  small: { label: 'Small · 4 layers · 96d', cfg: { L: 4, C: 96, NH: 4, T: 96 }, hp: { lr: 2e-3, batch: 16 } },
  medium: { label: 'Medium · 6 layers · 128d', cfg: { L: 6, C: 128, NH: 8, T: 128 }, hp: { lr: 1.5e-3, batch: 16 } },
  large: { label: 'Large · 6 layers · 192d', cfg: { L: 6, C: 192, NH: 6, T: 128 }, hp: { lr: 1e-3, batch: 16 } },
};
