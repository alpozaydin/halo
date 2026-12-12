// Drive the page through real interaction paths at desktop (1440) and phone (390, mobile emulation) widths, check
// what it shows, and save a JPEG screenshot of each state. Exit code 1 if any check fails.
//
// usage: node shoot.mjs <cdp_port> <page_base> <out_dir> <fixtures_dir> <live_api> <dead_api>
// Start Chrome headless with a FRESH profile and --remote-debugging-port first (README, "Screenshots"); start
// backend/local_server.py (the stub) at <live_api>; nothing listens at <dead_api>.
// <fixtures_dir>: written by tools/make_upload_fixtures.py: exif-o1.jpg..exif-o8.jpg (one page, red mark at its
// top-left, stored so that EXIF orientation N turns it upright), sideways-no-exif.jpg (the page on its side in a
// portrait file with no tag, as some D0 phone photos), blank-page.jpg (a portrait photo of blank paper) and
// phone.heic (HEIC, which Chrome cannot decode).
import { writeFileSync } from "node:fs";

const [port, base, out, fx, liveApi, deadApi] = process.argv.slice(2);
const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
const ws = new WebSocket(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
let id = 0;
const pending = new Map();
ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); } };
await new Promise((r) => (ws.onopen = r));
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const js = async (expr) => {
  const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.result?.exceptionDetails) throw new Error(`${expr.slice(0, 80)}: ${JSON.stringify(r.result.exceptionDetails).slice(0, 300)}`);
  return r.result?.result?.value;
};
const fails = [];
const check = (name, ok, detail = "") => { console.log(`${ok ? "PASS" : "FAIL"} ${name}${detail ? `  [${detail}]` : ""}`); if (!ok) fails.push(name); };

let width = 1440;
const viewport = async (w) => { width = w; await send("Emulation.setDeviceMetricsOverride", { width: w, height: w < 600 ? 844 : 1000, deviceScaleFactor: w < 600 ? 2 : 1, mobile: w < 600 }); };
const shots = [];
const shot = async (name) => {
  await sleep(400);
  const r = await send("Page.captureScreenshot", { format: "jpeg", quality: 82, captureBeyondViewport: true });
  writeFileSync(`${out}/${name}.jpg`, Buffer.from(r.result.data, "base64"));
  const sw = await js("document.documentElement.scrollWidth");
  check(`${name}: no sideways scroll`, sw <= width, `${sw} px content at ${width}`);
  shots.push(name);
};
const open = async (url) => { await send("Page.navigate", { url }); await sleep(2200); };
const click = (sel) => js(`(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e) return false; e.click(); return true; })()`);
const upload = async (file) => {
  const doc = await send("DOM.getDocument", {});
  const q = await send("DOM.querySelector", { nodeId: doc.result.root.nodeId, selector: "#file-input" });
  await send("DOM.setFileInputFiles", { nodeId: q.result.nodeId, files: [`${fx}/${file}`] });
  await sleep(1500);
};
const state = async () => JSON.parse(await js(`JSON.stringify({status: document.getElementById("status").dataset.state,
  reading: document.getElementById("reading").dataset.state, stamp: !document.getElementById("mock-stamp").hidden,
  err: document.getElementById("reading-error").hidden ? "" : document.getElementById("reading-error").textContent,
  rows: document.querySelectorAll("#compare-body tr").length,
  verdicts: [...document.querySelectorAll("#verdicts:not([hidden]) .verdict")].map((v) => v.textContent),
  tally: document.getElementById("tally").textContent,
  hint: document.getElementById("upload-hint").hidden ? "" : document.getElementById("upload-hint").textContent,
  turn: !document.getElementById("rotate-btn").hidden})`));
const log = async (label) => { const s = await state(); console.log(label.padEnd(28), JSON.stringify(s)); return s; };
// The preview image (what will be sent): its size and whether the red mark sits at its top-left.
const preview = () => js(`new Promise((res) => { const i = new Image(); i.onload = () => { const c = document.createElement("canvas");
  c.width = i.naturalWidth; c.height = i.naturalHeight; const x = c.getContext("2d"); x.drawImage(i, 0, 0);
  const px = (a, b) => [...x.getImageData(a, b, 1, 1).data.slice(0, 3)];
  res({ w: i.naturalWidth, h: i.naturalHeight, tl: px(30, 30), tr: px(i.naturalWidth - 30, 30), bl: px(30, i.naturalHeight - 30) }); };
  i.src = document.getElementById("preview").src; })`);
const red = ([r, g, b]) => r > 180 && g < 70 && b < 70;
const rowText = (code) => js(`[...document.querySelectorAll("#compare-body tr")].filter((t) => t.querySelector(".code")?.textContent === ${JSON.stringify(code)}).map((t) => t.innerText.replace(/\\s+/g, " "))[0] || ""`);

const P = `${base}/index.html`;
const live = `${P}?endpoint=${encodeURIComponent(liveApi)}`;
await send("Page.enable");
await send("DOM.enable");
await send("Runtime.enable");

// The stub "GPU" scales down after --scaledown-seconds; wait for it so each width shows the cold start.
const coolDown = async () => {
  for (let i = 0; i < 60; i++) {
    const h = await (await fetch(`${liveApi}/v1/health`)).json();
    if (h.status === "cold") return;
    await sleep(2000);
  }
};

for (const w of [1440, 390]) {
  await viewport(w);
  const tag = w === 1440 ? "desktop" : "phone390";
  await coolDown();

  // 1. empty, no backend (preview build with mock answers)
  await open(P); await log(`${tag} empty`); await shot(`${tag}-01-empty`);

  // 2. a gallery reading: measurement rows first, then the statements, the box and the time
  await click('.example[data-id^="mi-"]'); await sleep(400);
  let s = await log(`${tag} compare`);
  check(`${tag} compare: 4 measurement rows + 9 statements + box + time + 4 group rows`, s.rows === 19, String(s.rows));
  const order = await js(`[...document.querySelectorAll("#compare-body tr.group th")].map((t) => t.textContent).join("|")`);
  check(`${tag} compare: measurements come first, as the answer gives them`, order === "Measurements|Rhythm|Diagnostic class|Summary lines", order);
  check(`${tag} compare: QRS row shows the model's value against the 12SL reference`, /off by \d+/.test(await rowText("QRS")), await rowText("QRS"));
  await click("#result details:last-of-type summary"); await sleep(200);
  const how = await js(`document.getElementById("how").innerText`);
  check(`${tag} how panel: answer route user and seed 0`, /Answer route\s+user:/.test(how) && /Seed\s+0, the first/.test(how), how.replace(/\s+/g, " ").slice(0, 160));
  await shot(`${tag}-02-compare`);

  // 3. abstention in the gallery: hard image (fine-tuned abstains, base incomplete), blank page
  await click('.example[data-id^="hard-"]'); await sleep(400);
  s = await log(`${tag} hard`);
  check(`${tag} hard: the fine-tuned model's Unreadable line is shown`, s.verdicts.length === 1 && /Fine-tuned model.*Unreadable: the ECG in this image is too blurred/.test(s.verdicts[0]), s.verdicts.join(" / "));
  await shot(`${tag}-03-hard-abstains`);
  await click('.example[data-id="blank"]'); await sleep(400);
  s = await log(`${tag} blank`);
  check(`${tag} blank: Unreadable line and the tally says who abstained`, /Unreadable: no 12-lead ECG/.test(s.verdicts.join()) && /fine-tuned model said the image is unreadable/.test(s.tally), s.tally);
  await shot(`${tag}-04-blank-abstains`);

  // 4. live, stub backend. EXIF: every orientation comes out upright (the browser applies the tag; the page checks).
  await open(live); await log(`${tag} live loaded`);
  await upload("exif-o6.jpg"); await log(`${tag} live file chosen`);
  await click("#read-btn"); await sleep(2500); await log(`${tag} live waking`); await shot(`${tag}-05-waking`);
  for (let i = 0; i < 10; i++) { await sleep(3000); if ((await state()).reading === "result") break; }
  s = await log(`${tag} live result`);
  check(`${tag} live upload read by both models through the stub`, s.reading === "result" && s.rows === 19 && s.stamp, JSON.stringify(s).slice(0, 120));
  await shot(`${tag}-06-live-result`);

  // 5. live abstention: a portrait photo of blank paper (the portrait hint shows too)
  await upload("blank-page.jpg");
  s = await log(`${tag} blank photo chosen`);
  check(`${tag} portrait photo: turn hint and Turn button shown`, /taller than it is wide/.test(s.hint) && s.turn, s.hint.slice(0, 60));
  await click("#read-btn");
  for (let i = 0; i < 20; i++) { await sleep(1500); if ((await state()).reading === "result") break; }
  s = await log(`${tag} live abstention`);
  check(`${tag} live: the stub LoRA's Unreadable line reaches the page`, /Fine-tuned model.*Unreadable: no 12-lead ECG/.test(s.verdicts.join()), s.verdicts.join(" / "));
  await shot(`${tag}-07-live-abstains`);

  // 6. a sideways photo with no EXIF tag (as 4 of 87 D0 phone photos): the hint, then Turn 90 once
  await upload("sideways-no-exif.jpg");
  s = await log(`${tag} sideways chosen`);
  let p = await preview();
  check(`${tag} sideways photo: hint shown, preview portrait`, /taller than it is wide/.test(s.hint) && p.h > p.w, JSON.stringify(p));
  await shot(`${tag}-08-sideways-hint`);
  await click("#rotate-btn"); await sleep(600);
  s = await log(`${tag} turned once`);
  p = await preview();
  check(`${tag} Turn 90: page upright, hint gone, reading cleared`, p.w > p.h && red(p.tl) && !s.hint && s.reading === "empty", JSON.stringify(p));
  await shot(`${tag}-09-turned`);

  // 7. errors: HEIC in a browser that cannot decode it; a backend that cannot be reached
  await upload("phone.heic");
  s = await log(`${tag} heic`);
  const cleared = await js(`document.getElementById("preview").hidden && document.getElementById("read-btn").disabled && document.getElementById("rotate-btn").hidden`);
  check(`${tag} HEIC in Chrome: plain message, the earlier upload is cleared (nothing left to read by mistake)`, /cannot open HEIC photos/.test(s.err) && cleared, s.err.slice(0, 80));
  await shot(`${tag}-10-heic-error`);
  await open(`${P}?endpoint=${encodeURIComponent(deadApi)}`); await sleep(600);
  await click('.example[data-id^="norm-"]'); await sleep(300); await log(`${tag} down + example`);
  await upload("exif-o1.jpg"); await click("#read-btn"); await sleep(1500);
  s = await log(`${tag} down + upload + read`);
  check(`${tag} backend down: offline message`, /cannot be reached/.test(s.err) && s.status === "down", s.err.slice(0, 60));
  await shot(`${tag}-11-down-error`);

  // 8. resting (daily GPU cap reached), forced for the picture; the stub-path gallery
  await open(`${P}?state=resting&example=${encodeURIComponent("afib-318-clean")}`); await log(`${tag} resting`); await shot(`${tag}-12-resting`);
  await open(`${P}?data=stub`); await click('.example[data-id^="hard-"]'); await sleep(400);
  s = await log(`${tag} stub gallery hard`);
  check(`${tag} stub gallery: the hard image's stored stub reading abstains`, /Unreadable/.test(s.verdicts.join()), s.verdicts.join(" / "));
  await shot(`${tag}-13-stub-gallery-hard`);

  // 9. EXIF (desktop only, after the pictures, since every upload wakes the stub): each orientation comes out upright.
  if (w === 1440) {
    await open(live);
    const auto = await js("window.ECGUpload.browserAppliesOrientation()");
    console.log("browser applies EXIF orientation on decode:", auto);
    for (let o = 1; o <= 8; o++) {
      await upload(`exif-o${o}.jpg`);
      const p = await preview();
      check(`EXIF orientation ${o}: upload sent upright (landscape, mark top-left)`, p.w > p.h && red(p.tl) && !red(p.tr) && !red(p.bl), JSON.stringify(p));
    }
    // The page's own fallback, for a browser that does not apply the tag: decode a copy whose tag says 1 (the raw,
    // unturned pixels), then let upload.js turn them by the tag it read from the original.
    for (let o = 2; o <= 8; o++) {
      await upload(`exif-o${o}.jpg`);
      const r = await js(`(async () => { const f = document.getElementById("file-input").files[0];
        const buf = await f.arrayBuffer(); const at = window.ECGUpload.exifOrientationAt(buf.slice(0, 131072));
        const copy = buf.slice(0); new DataView(copy).setUint16(at.offset, 1, at.little);
        const img = new Image(); img.src = URL.createObjectURL(new Blob([copy], { type: "image/jpeg" })); await img.decode();
        const c = window.ECGUpload.drawUpright(img, img.naturalWidth, img.naturalHeight, at.orientation, 2400);
        const x = c.getContext("2d"); const px = (a, b) => [...x.getImageData(a, b, 1, 1).data.slice(0, 3)];
        return { o: at.orientation, raw: [img.naturalWidth, img.naturalHeight], w: c.width, h: c.height, tl: px(30, 30), tr: px(c.width - 30, 30), bl: px(30, c.height - 30) }; })()`);
      check(`fallback path, orientation ${o}: tag read, raw pixels turned upright`, r.o === o && r.w > r.h && red(r.tl) && !red(r.tr) && !red(r.bl)
        && (o < 5 ? r.raw[0] > r.raw[1] : r.raw[0] < r.raw[1]), JSON.stringify(r));
    }
  }
}
ws.close();
console.log(`\n${shots.length} screenshots; ${fails.length ? `FAILED: ${fails.join("; ")}` : "all checks passed"}`);
process.exit(fails.length ? 1 : 0);
