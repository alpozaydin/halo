// Upload helpers for app.js: which files to try, the EXIF orientation of a JPEG and how to draw it upright.
// No build step. In the page they are window.ECGUpload; in Node (tests/upload.test.mjs) module.exports.
//
// Why: the photo is re-encoded on a canvas before it is sent, which drops its EXIF block. So the pixels sent must
// already be upright. Current browsers apply EXIF orientation when they decode an <img>; the page checks that once
// with a 2x1 JPEG tagged "rotate 90" (it decodes 1x2 when applied) and turns the pixels itself only if not.
// A photo saved upright with no EXIF tag (the page lies sideways in a portrait file) cannot be detected this way:
// the page offers a Turn button for it instead.

(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.ECGUpload = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // 2x1 white JPEG with EXIF Orientation 6 (Pillow, quality 50).
  const ORIENTATION_PROBE = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/4QAiRXhpZgAATU0AKgAAAAgAAQESAAMAAAABAAYAAAAAAAD/2wBDABALDA4MChAODQ4SERATGCgaGBYWGDEjJR0oOjM9PDkzODdASFxOQERXRTc4UG1RV19iZ2hnPk1xeXBkeFxlZ2P/2wBDARESEhgVGC8aGi9jQjhCY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2P/wAARCAABAAIDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD0CiiigD//2Q==";

  const HEIC_TYPES = new Set(["image/heic", "image/heif", "image/heic-sequence", "image/heif-sequence"]);
  // Extensions of the photo formats phones and screenshots produce. Anything the browser decodes is accepted;
  // this list only lets a file with an empty MIME type (common for .heic outside Safari) reach the decoder.
  const IMAGE_EXT = /\.(jpe?g|jfif|png|webp|avif|gif|bmp|heic|heif|tiff?)$/i;

  function isHeic(name, type) {
    return HEIC_TYPES.has(String(type || "").toLowerCase()) || /\.(heic|heif)$/i.test(String(name || ""));
  }

  function looksLikeImage(name, type) {
    const t = String(type || "").toLowerCase();
    return t.startsWith("image/") || (!t && IMAGE_EXT.test(String(name || ""))) || isHeic(name, type);
  }

  // EXIF Orientation (tag 0x0112) of a JPEG, 1 to 8; 1 when the file is not a JPEG or carries no tag.
  // Reads the APP1 "Exif" segment's first IFD, in either byte order. ``buf`` is an ArrayBuffer of the file's head.
  function exifOrientation(buf) {
    return exifOrientationAt(buf).orientation;
  }

  // The same, with the byte offset of the tag's value (null when there is no tag): tests write 1 there to get a
  // browser's raw, unturned decode.
  function exifOrientationAt(buf) {
    const none = { orientation: 1, offset: null, little: false };
    const v = new DataView(buf);
    if (v.byteLength < 4 || v.getUint16(0) !== 0xffd8) return none;
    let off = 2;
    while (off + 4 <= v.byteLength) {
      const marker = v.getUint16(off);
      if ((marker & 0xff00) !== 0xff00 || marker === 0xffda) return none; // start of scan: no EXIF before the image
      const len = v.getUint16(off + 2);
      if (marker === 0xffe1 && off + 10 <= v.byteLength && v.getUint32(off + 4) === 0x45786966 && v.getUint16(off + 8) === 0) {
        const tiff = off + 10;
        if (tiff + 8 > v.byteLength) return none;
        const little = v.getUint16(tiff) === 0x4949;
        if (!little && v.getUint16(tiff) !== 0x4d4d) return none;
        const ifd = tiff + v.getUint32(tiff + 4, little);
        if (ifd + 2 > v.byteLength) return none;
        const n = v.getUint16(ifd, little);
        for (let i = 0; i < n; i++) {
          const e = ifd + 2 + i * 12;
          if (e + 12 > v.byteLength) return none;
          if (v.getUint16(e, little) === 0x0112) {
            const o = v.getUint16(e + 8, little);
            return o >= 1 && o <= 8 ? { orientation: o, offset: e + 8, little } : none;
          }
        }
        return none;
      }
      off += 2 + len;
    }
    return none;
  }

  // Size of the upright image for a raw (decoded, unturned) w x h image with EXIF orientation o.
  function orientedSize(w, h, o) {
    return o >= 5 ? [h, w] : [w, h];
  }

  // ctx.transform(a, b, c, d, e, f) that draws a raw w x h image upright for orientation o (as PIL's exif_transpose:
  // 2 mirror, 3 rotate 180, 4 flip, 5 transpose, 6 turn 90 clockwise, 7 transverse, 8 turn 90 anticlockwise).
  function orientationMatrix(o, w, h) {
    switch (o) {
      case 2: return [-1, 0, 0, 1, w, 0];
      case 3: return [-1, 0, 0, -1, w, h];
      case 4: return [1, 0, 0, -1, 0, h];
      case 5: return [0, 1, 1, 0, 0, 0];
      case 6: return [0, 1, -1, 0, h, 0];
      case 7: return [0, -1, -1, 0, h, w];
      case 8: return [0, -1, 1, 0, 0, w];
      default: return [1, 0, 0, 1, 0, 0];
    }
  }

  // Scale that caps the longer side at maxSide (never enlarges).
  function fitScale(w, h, maxSide) {
    return Math.min(1, maxSide / Math.max(w, h));
  }

  // --- browser only below ---
  let autoOriented = null;
  // Whether this browser already turns JPEGs by their EXIF tag when it decodes them (true in current Chrome, Edge,
  // Firefox and Safari). Cached after the first call.
  function browserAppliesOrientation() {
    if (autoOriented) return autoOriented;
    autoOriented = new Promise((resolve) => {
      const img = new Image();
      img.onload = () => resolve(img.naturalWidth === 1 && img.naturalHeight === 2);
      img.onerror = () => resolve(false);
      img.src = ORIENTATION_PROBE;
    });
    return autoOriented;
  }

  // Draw a decoded image upright on a white canvas, longer side at most maxSide. ``o`` is the orientation still
  // to apply: 1 when the browser applied it already.
  function drawUpright(source, rawW, rawH, o, maxSide) {
    const s = fitScale(rawW, rawH, maxSide);
    const w = Math.round(rawW * s), h = Math.round(rawH * s);
    const [cw, ch] = orientedSize(w, h, o);
    const c = document.createElement("canvas");
    c.width = cw;
    c.height = ch;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, cw, ch);
    ctx.transform(...orientationMatrix(o, w, h));
    ctx.drawImage(source, 0, 0, w, h);
    return c;
  }

  // A copy of ``canvas`` turned by quarter turns clockwise (0 to 3).
  function turnCanvas(canvas, turns) {
    const q = ((turns % 4) + 4) % 4;
    if (q === 0) return canvas;
    const c = document.createElement("canvas");
    c.width = q % 2 ? canvas.height : canvas.width;
    c.height = q % 2 ? canvas.width : canvas.height;
    const ctx = c.getContext("2d");
    ctx.translate(c.width / 2, c.height / 2);
    ctx.rotate((q * Math.PI) / 2);
    ctx.drawImage(canvas, -canvas.width / 2, -canvas.height / 2);
    return c;
  }

  return { ORIENTATION_PROBE, isHeic, looksLikeImage, exifOrientation, exifOrientationAt, orientedSize, orientationMatrix, fitScale,
    browserAppliesOrientation, drawUpright, turnCanvas };
});
