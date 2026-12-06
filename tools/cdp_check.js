// Headless browser check via Chrome DevTools Protocol (Edge/Chrome), zero deps (Node >= 22 has WebSocket).
// Usage: node tools/cdp_check.js <url> <seconds> <out.png> [evalExpr]
import { spawn } from 'node:child_process';
import { writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const [url = 'http://localhost:8080/', secs = '20', out = 'shot.png', evalExpr = ''] = process.argv.slice(2);
const W = +(process.env.W || 1600), H = +(process.env.H || 2300);
const cands = [
  process.env.BROWSER,
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
].filter(Boolean);
const exe = cands.find((p) => existsSync(p));
const prof = join(tmpdir(), 'gbx-cdp-' + Date.now());
mkdirSync(prof, { recursive: true });
const port = 9300 + Math.floor(Math.random() * 500);
const proc = spawn(exe, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${prof}`, `--window-size=${W},${H}`, '--no-first-run', '--enable-unsafe-webgpu', 'about:blank'], { stdio: 'ignore' });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let targets;
for (let i = 0; i < 50; i++) { try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); break; } catch { await sleep(200); } }
const page = targets.find((t) => t.type === 'page');
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener('open', r));
let id = 0; const pending = new Map();
const send = (method, params = {}, sessionId) => new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params, sessionId })); });
const logs = [];
ws.addEventListener('message', async (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m.result || m.error); pending.delete(m.id); return; }
  const tag = m.sessionId ? '[worker]' : '[page]';
  if (m.method === 'Runtime.consoleAPICalled') logs.push(`${tag} console.${m.params.type}: ` + m.params.args.map((a) => a.value ?? a.description ?? a.type).join(' '));
  if (m.method === 'Runtime.exceptionThrown') { const d = m.params.exceptionDetails; logs.push(`${tag} EXCEPTION: ${d.exception?.description || d.text} @${d.url}:${d.lineNumber}`); }
  if (m.method === 'Log.entryAdded') logs.push(`${tag} log.${m.params.entry.level}: ${m.params.entry.text} ${m.params.entry.url || ''}`);
  if (m.method === 'Target.attachedToTarget') {
    const sid = m.params.sessionId;
    send('Runtime.enable', {}, sid); send('Log.enable', {}, sid);
    send('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: false, flatten: true }, sid);
    send('Runtime.runIfWaitingForDebugger', {}, sid);
  }
});
await send('Runtime.enable'); await send('Log.enable'); await send('Page.enable');
await send('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: false, flatten: true });
await send('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false });
if (process.env.LANG_PREF) await send('Page.addScriptToEvaluateOnNewDocument', { source: `localStorage.setItem('gbx-lang','${process.env.LANG_PREF}')` });
await send('Page.navigate', { url });
await sleep(+secs * 1000);
if (evalExpr) {
  const r = await send('Runtime.evaluate', { expression: evalExpr, awaitPromise: true, returnByValue: true });
  logs.push('[eval] ' + JSON.stringify(r.result?.value ?? r.exceptionDetails?.exception?.description ?? r).slice(0, 4000));
  await sleep(+(process.env.AFTER || 1500));
}
const shot = await send('Page.captureScreenshot', { format: 'png' });
writeFileSync(out, Buffer.from(shot.data, 'base64'));
console.log([...new Set(logs.filter((l) => !/ProtocolLaunch|chrome-extension/.test(l)))].join('\n') || '(no console output)');
console.log('screenshot ->', out);
ws.close(); proc.kill();
process.exit(0);
