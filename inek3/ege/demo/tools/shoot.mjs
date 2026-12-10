// Screenshots of every demo state, desktop (1440) and phone (390, mobile emulation), through real interaction paths.
// usage: node shoot.mjs <cdp_port> <page_base> <out_dir> <upload_file> <live_api> <dead_api>
// Start Chrome headless with a FRESH profile and --remote-debugging-port first (see report section "Screenshots").
import { writeFileSync } from "node:fs";

const [port, base, out, uploadFile, liveApi, deadApi] = process.argv.slice(2);
const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
const ws = new WebSocket(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
let id = 0;
const pending = new Map();
ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); } };
await new Promise((r) => (ws.onopen = r));
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const js = async (expr) => (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;
let width = 1440;
const viewport = async (w) => { width = w; await send("Emulation.setDeviceMetricsOverride", { width: w, height: w < 600 ? 844 : 1000, deviceScaleFactor: w < 600 ? 2 : 1, mobile: w < 600 }); };
const shot = async (name) => {
  await sleep(400);
  const r = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: true });
  writeFileSync(`${out}/${name}.png`, Buffer.from(r.result.data, "base64"));
  console.log("shot", name, await js("document.documentElement.scrollWidth"), "px wide content at", width);
};
const open = async (url) => { await send("Page.navigate", { url }); await sleep(2500); };
const click = (sel) => js(`(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e) return false; e.click(); return true; })()`);
const upload = async () => {
  const doc = await send("DOM.getDocument", {});
  const q = await send("DOM.querySelector", { nodeId: doc.result.root.nodeId, selector: "#file-input" });
  await send("DOM.setFileInputFiles", { nodeId: q.result.nodeId, files: [uploadFile] });
  await sleep(1200);
};
const state = () => js(`JSON.stringify({status: document.getElementById("status").dataset.state, reading: document.getElementById("reading").dataset.state, stamp: !document.getElementById("mock-stamp").hidden, err: document.getElementById("reading-error").hidden ? "" : document.getElementById("reading-error").textContent, rows: document.querySelectorAll("#compare-body tr").length})`);
const log = async (label) => console.log(label.padEnd(30), await state());
const P = `${base}/index.html`;
const live = `${P}?endpoint=${encodeURIComponent(liveApi)}`;

await send("Page.enable");
await send("DOM.enable");

for (const w of [1440, 390]) {
  await viewport(w);
  const tag = w === 1440 ? "desktop" : "phone390";
  // 1. empty (no backend: preview build)
  await open(P); await log(`${tag} empty`); await shot(`${tag}-01-empty`);
  // 2. gallery compare: base vs ours on a photo-style record
  await click('.example[data-id^="mi-"]'); await sleep(400); await log(`${tag} compare`); await shot(`${tag}-02-compare`);
  // 3. unreadable case and blank-page control
  await click('.example[data-id^="hard-"]'); await sleep(400); await log(`${tag} hard`); await shot(`${tag}-03-hard`);
  await click('.example[data-id="blank"]'); await sleep(400); await log(`${tag} blank`); await shot(`${tag}-04-blank`);
  // 4. live: page load does not wake; file chosen wakes; read while booting -> waking; then result
  await open(live); await log(`${tag} live loaded`);
  await upload(); await log(`${tag} live file chosen`);
  await click("#read-btn"); await sleep(2500); await log(`${tag} live waking`); await shot(`${tag}-05-waking`);
  for (let i = 0; i < 8; i++) { await sleep(3000); if (JSON.parse(await state()).reading === "result") break; }
  await log(`${tag} live result`); await shot(`${tag}-06-live-result`);
  // 5. backend unreachable
  await open(`${P}?endpoint=${encodeURIComponent(deadApi)}`); await sleep(800);
  await click('.example[data-id^="norm-"]'); await sleep(300); await log(`${tag} down + example`); await shot(`${tag}-07-down-example`);
  await upload(); await click("#read-btn"); await sleep(1500); await log(`${tag} down + upload + read`); await shot(`${tag}-07b-down-upload`);
  // 6. resting (daily GPU cap reached), forced for the picture
  await open(`${P}?state=resting&example=${encodeURIComponent("afib-318-clean")}`); await log(`${tag} resting`); await shot(`${tag}-08-resting`);
}
ws.close();
