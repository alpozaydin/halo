// Unit tests for upload.js (pure parts). Run:  node --test inek3/ege/demo/tests/
// The browser parts (decode, canvas) are driven in headless Chrome by tools/shoot.mjs.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";

const require = createRequire(import.meta.url);
const U = require("../upload.js");

// A JPEG head: SOI, an optional APP0, an APP1 Exif segment whose IFD0 holds ``entries`` [[tag, value], ...], then SOS.
function jpegHead(entries, { little = false, app0 = true } = {}) {
  const b = [];
  const u16 = (x) => (little ? [x & 255, x >> 8] : [x >> 8, x & 255]);
  const u32 = (x) => (little ? [x & 255, (x >> 8) & 255, (x >> 16) & 255, x >>> 24] : [x >>> 24, (x >> 16) & 255, (x >> 8) & 255, x & 255]);
  const be16 = (x) => [x >> 8, x & 255];
  b.push(0xff, 0xd8);
  if (app0) b.push(0xff, 0xe0, ...be16(16), 0x4a, 0x46, 0x49, 0x46, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0);
  const tiff = [...(little ? [0x49, 0x49] : [0x4d, 0x4d]), ...u16(42), ...u32(8), ...u16(entries.length)];
  for (const [tag, value] of entries) tiff.push(...u16(tag), ...u16(3), ...u32(1), ...u16(value), 0, 0);
  tiff.push(0, 0, 0, 0);
  const app1 = [0x45, 0x78, 0x69, 0x66, 0, 0, ...tiff];
  b.push(0xff, 0xe1, ...be16(app1.length + 2), ...app1);
  b.push(0xff, 0xda, 0, 8, 1, 1, 0, 0, 0x3f, 0);
  return new Uint8Array(b).buffer;
}

test("orientation read in both byte orders, among other IFD0 tags", () => {
  for (const little of [false, true]) {
    for (let o = 1; o <= 8; o++) {
      assert.equal(U.exifOrientation(jpegHead([[0x010f, 7], [0x0112, o], [0x0131, 2]], { little })), o, `o=${o} little=${little}`);
    }
  }
  assert.equal(U.exifOrientation(jpegHead([[0x0112, 6]], { app0: false })), 6);
});

test("the tag's value offset points at the value, in either byte order", () => {
  for (const little of [false, true]) {
    const buf = jpegHead([[0x010f, 7], [0x0112, 8]], { little });
    const at = U.exifOrientationAt(buf);
    assert.equal(at.orientation, 8);
    assert.equal(new DataView(buf).getUint16(at.offset, at.little), 8);
    new DataView(buf).setUint16(at.offset, 1, at.little);
    assert.equal(U.exifOrientation(buf), 1);
  }
  assert.equal(U.exifOrientationAt(jpegHead([[0x010f, 7]])).offset, null);
});

test("no tag, a bad value, a PNG or a truncated head give 1", () => {
  assert.equal(U.exifOrientation(jpegHead([[0x010f, 7]])), 1);
  assert.equal(U.exifOrientation(jpegHead([[0x0112, 9]])), 1);
  assert.equal(U.exifOrientation(new Uint8Array([0x89, 0x50, 0x4e, 0x47, 13, 10, 26, 10]).buffer), 1);
  assert.equal(U.exifOrientation(jpegHead([[0x0112, 6]]).slice(0, 30)), 1);
  assert.equal(U.exifOrientation(new ArrayBuffer(0)), 1);
});

test("the probe JPEG the page decodes carries orientation 6 (Pillow wrote it)", () => {
  const b64 = U.ORIENTATION_PROBE.split(",")[1];
  assert.equal(U.exifOrientation(new Uint8Array(Buffer.from(b64, "base64")).buffer), 6);
});

// EXIF_FIXTURES="<file>:<orientation>,..." : real camera-style JPEGs (tools/shoot.mjs's fixtures, written by Pillow).
test("Pillow-written photos, when given, read as their tag", { skip: !process.env.EXIF_FIXTURES }, () => {
  for (const pair of process.env.EXIF_FIXTURES.split(",")) {
    const [path, want] = pair.split(":");
    const buf = readFileSync(path);
    const head = buf.buffer.slice(buf.byteOffset, buf.byteOffset + Math.min(buf.length, 131072)); // what the page reads
    assert.equal(U.exifOrientation(head), Number(want), path);
  }
});

// Where PIL's exif_transpose sends a raw corner (x, y) of a w x h image, by orientation (Image.Transpose names).
const PIL = {
  1: (x, y) => [x, y],
  2: (x, y, w) => [w - x, y], // FLIP_LEFT_RIGHT
  3: (x, y, w, h) => [w - x, h - y], // ROTATE_180
  4: (x, y, w, h) => [x, h - y], // FLIP_TOP_BOTTOM
  5: (x, y) => [y, x], // TRANSPOSE
  6: (x, y, w, h) => [h - y, x], // ROTATE_270 (90 clockwise)
  7: (x, y, w, h) => [h - y, w - x], // TRANSVERSE
  8: (x, y, w) => [y, w - x], // ROTATE_90 (90 anticlockwise)
};

test("orientation matrix = PIL exif_transpose on every corner, and the canvas size matches", () => {
  const [w, h] = [400, 300];
  for (let o = 1; o <= 8; o++) {
    const [a, b, c, d, e, f] = U.orientationMatrix(o, w, h);
    const [cw, ch] = U.orientedSize(w, h, o);
    for (const [x, y] of [[0, 0], [w, 0], [0, h], [w, h], [100, 50]]) {
      const got = [a * x + c * y + e, b * x + d * y + f];
      assert.deepEqual(got, PIL[o](x, y, w, h), `o=${o} corner ${x},${y}`);
      assert.ok(got[0] >= 0 && got[0] <= cw && got[1] >= 0 && got[1] <= ch, `o=${o} lands inside ${cw}x${ch}`);
    }
  }
});

test("which files reach the decoder", () => {
  assert.ok(U.looksLikeImage("a.jpg", "image/jpeg"));
  assert.ok(U.looksLikeImage("IMG_0001.HEIC", ""));
  assert.ok(U.looksLikeImage("x.webp", "image/webp"));
  assert.ok(U.looksLikeImage("scan.avif", ""));
  assert.ok(!U.looksLikeImage("report.pdf", "application/pdf"));
  assert.ok(!U.looksLikeImage("notes.txt", ""));
  assert.ok(U.isHeic("IMG_0001.heic", ""));
  assert.ok(U.isHeic("photo", "image/heif"));
  assert.ok(!U.isHeic("photo.jpg", "image/jpeg"));
});

test("downscale caps the longer side and never enlarges", () => {
  assert.equal(U.fitScale(4032, 3024, 2400), 2400 / 4032);
  assert.equal(U.fitScale(3024, 4032, 2400), 2400 / 4032);
  assert.equal(U.fitScale(1000, 800, 2400), 1);
});
