"use strict";
/* Homepage: the live filter, lesson progress and topic search. */

/* ---------- 1. Live filter: a real 3x3 convolution over the photo ---------- */
const FILTERS = {
  "Vertical edges": { k: [-1, 0, 1, -2, 0, 2, -1, 0, 1], text: "Compares left with right. It answers strongly where brightness changes sideways, so upright lines light up." },
  "Horizontal edges": { k: [-1, -2, -1, 0, 0, 0, 1, 2, 1], text: "Compares above with below. Watch the roof and the bumper light up instead of the towers." },
  "Outline": { k: [-1, -1, -1, -1, 8, -1, -1, -1, -1], text: "Compares each pixel with its 8 neighbours. Flat areas cancel out to 0 and go dark." },
  "Sharpen": { k: [0, -1, 0, -1, 5, -1, 0, -1, 0], colour: true, text: "Boosts each pixel and subtracts its neighbours. The weights add up to 1, so brightness stays the same." },
  "Emboss": { k: [-2, -1, 0, -1, 1, 1, 0, 1, 2], colour: true, text: "Darkens one side of every edge and brightens the other, so the photo looks pressed into metal." },
};
const BOARD = [15, 51, 38], CHALK = [244, 247, 239];

const canvas = document.getElementById("scan"), ctx = canvas.getContext("2d");
const range = document.getElementById("scan-pos"), kernelBox = document.getElementById("kernel");
const filterBox = document.getElementById("filters"), filterText = document.getElementById("filter-text");
const W = canvas.width, H = canvas.height;
let source = null, result = null, original = null, row = 0.62;

function convolve({ k, colour }) {
  const src = source.data, out = new ImageData(W, H), channels = colour ? 3 : 1;
  const input = new Float32Array(W * H * channels);
  for (let i = 0; i < W * H; i++) {
    if (colour) for (let c = 0; c < 3; c++) input[i * 3 + c] = src[i * 4 + c];
    else input[i] = 0.299 * src[i * 4] + 0.587 * src[i * 4 + 1] + 0.114 * src[i * 4 + 2];
  }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = (y * W + x) * 4;
    out.data[p + 3] = 255;
    for (let c = 0; c < channels; c++) {
      let sum = 0;                                             // multiply 9 pixels by 9 weights, add them up
      for (let m = -1; m <= 1; m++) for (let n = -1; n <= 1; n++) {
        const yy = Math.min(H - 1, Math.max(0, y + m)), xx = Math.min(W - 1, Math.max(0, x + n));
        sum += input[(yy * W + xx) * channels + c] * k[(m + 1) * 3 + n + 1];
      }
      if (colour) out.data[p + c] = sum;                       // the array clips to 0..255 by itself
      else { const v = Math.min(1, Math.abs(sum) / 300); for (let q = 0; q < 3; q++) out.data[p + q] = BOARD[q] + (CHALK[q] - BOARD[q]) * v; }
    }
  }
  return out;
}

function draw() {
  if (!source) return;
  const x = Math.round(range.value / 100 * W), s = 30, y = row * H;
  ctx.drawImage(original, 0, 0);
  if (x > 0) ctx.putImageData(result, 0, 0, 0, 0, x, H);
  ctx.strokeStyle = "#ffb81c";
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
  ctx.lineWidth = 1;
  ctx.fillStyle = "rgb(255 184 28 / 0.25)";
  ctx.fillRect(x - s / 2, y - s / 2, s, s);
  for (let i = 1; i < 3; i++) {
    ctx.strokeRect(x - s / 2 + i * s / 3, y - s / 2, 0, s);
    ctx.strokeRect(x - s / 2, y - s / 2 + i * s / 3, s, 0);
  }
  ctx.lineWidth = 3;
  ctx.strokeRect(x - s / 2, y - s / 2, s, s);
}

function choose(name) {
  const f = FILTERS[name];
  for (const b of filterBox.children) b.setAttribute("aria-pressed", b.textContent === name);
  kernelBox.replaceChildren(...f.k.map(v => {
    const cell = document.createElement("span");
    cell.textContent = String(v).replace("-", "−");
    if (v) cell.className = v > 0 ? "pos" : "neg";
    return cell;
  }));
  kernelBox.setAttribute("aria-label", `3 by 3 filter: ${f.k.join(", ")}`);
  filterText.textContent = f.text;
  if (source) { result = convolve(f); draw(); }
}

let playing = 0;
function play() {                                              // one slow scan when the page opens
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const start = performance.now(), end = 62;
  const tick = now => {
    const t = Math.min(1, (now - start) / 2600);
    range.value = end * (1 - (1 - t) ** 3);
    draw();
    if (t < 1) playing = requestAnimationFrame(tick);
  };
  playing = requestAnimationFrame(tick);
}

for (const name of Object.keys(FILTERS)) {
  const b = document.createElement("button");
  b.type = "button"; b.textContent = name;
  b.onclick = () => choose(name);
  filterBox.append(b);
}
choose("Vertical edges");
range.addEventListener("input", () => { cancelAnimationFrame(playing); draw(); });
const drag = e => {
  cancelAnimationFrame(playing);
  const r = canvas.getBoundingClientRect();
  range.value = (e.clientX - r.left) / r.width * 100;
  row = Math.min(0.95, Math.max(0.05, (e.clientY - r.top) / r.height));
  draw();
};
canvas.addEventListener("pointerdown", e => { canvas.setPointerCapture(e.pointerId); drag(e); });
canvas.addEventListener("pointermove", e => { if (canvas.hasPointerCapture(e.pointerId)) drag(e); });

const img = new Image();
img.onload = () => {
  original = document.createElement("canvas");
  original.width = W; original.height = H;
  const o = original.getContext("2d");
  o.drawImage(img, 0, 0, W, H);
  source = o.getImageData(0, 0, W, H);
  result = convolve(FILTERS["Vertical edges"]);
  draw();
  play();
};
img.src = window.PHOTO;

/* ---------- 2. Lesson progress, kept in this browser only ---------- */
const KEY = "cv-learning-done";
let done = [];
try { done = JSON.parse(localStorage.getItem(KEY)) || []; } catch { /* storage is off: buttons still work */ }
const buttons = [...document.querySelectorAll(".done")];
function showProgress() {
  for (const b of buttons) {
    const on = done.includes(b.dataset.day);
    b.setAttribute("aria-pressed", on);
    b.textContent = on ? "Done" : "Mark as done";
  }
  const n = buttons.filter(b => done.includes(b.dataset.day)).length;
  document.getElementById("progress-text").textContent = n === buttons.length ? "All lessons done. Well done!" : `${n} of ${buttons.length} lessons done`;
  document.getElementById("progress-cells").replaceChildren(...buttons.map(b => {
    const cell = document.createElement("i");
    cell.className = done.includes(b.dataset.day) ? "on" : "";
    return cell;
  }));
}
for (const b of buttons) b.onclick = () => {
  done = done.includes(b.dataset.day) ? done.filter(d => d !== b.dataset.day) : [...done, b.dataset.day];
  try { localStorage.setItem(KEY, JSON.stringify(done)); } catch { /* not saved */ }
  showProgress();
};
showProgress();

/* ---------- 3. Topic search ---------- */
const search = document.getElementById("search"), groups = [...document.querySelectorAll(".group")];
const wide = matchMedia("(min-width: 961px)").matches;
groups[0].open = wide;                                         // show what is inside; on a phone keep the list short
for (const g of groups) g.querySelector("summary").addEventListener("click", () => {
  if (!search.value.trim()) for (const other of groups) if (other !== g) other.open = false;   // one day at a time
});
search.addEventListener("input", () => {
  const words = search.value.toLowerCase().split(/\s+/).filter(Boolean);
  let found = 0;
  document.getElementById("topics").classList.toggle("searching", words.length > 0);
  for (const g of groups) {
    let hits = 0;
    for (const li of g.querySelectorAll("li")) {
      const ok = words.every(w => li.textContent.toLowerCase().includes(w));
      li.hidden = !ok;
      hits += ok;
    }
    g.hidden = !hits;
    g.open = words.length ? hits > 0 : wide && g === groups[0];
    found += hits;
  }
  document.getElementById("search-status").textContent =
    !words.length ? "" : found ? `${found} topic${found === 1 ? "" : "s"} found` : "No topic matches. Try a shorter word, such as “pool” or “edge”.";
});
