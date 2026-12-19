// The comparison: two images stacked in one frame, split by a divider, zoomed and moved together.
// A new photo appears block by block, 16 × 16 of its pixels at a time, in the order a decoder writes them.

import { animate, type JSAnimation } from "animejs";
import { cssColor, still, whenVisible } from "./motion";
import type { Result, Rival } from "./types";
import { $, RIVAL_NAMES, size } from "./util";

const stage = $("stage");
const divider = $("divider");
const ours = $("layer-ours");
const rivalLayer = $("layer-rival");
const reveal = $<HTMLCanvasElement>("reveal");
const images = [ours, rivalLayer].map((l) => l.querySelector("img")!);

let split = 0.5; // divider position, as a share of the frame
let zoom = 0; // 0 fits the photo in the frame; 2 shows each photo pixel as 2 x 2 screen pixels
let center = { x: 0.5, y: 0.5 }; // the point of the photo in the middle of the frame
let photo = { width: 3, height: 2 };
let single = false; // a decoded .lz file has nothing to compare with
let hint: JSAnimation | null = null;
let wipe: JSAnimation | null = null;

const scale = () => zoom || Math.min(stage.clientWidth / photo.width, stage.clientHeight / photo.height);

/** Where the photo is in the frame, in screen pixels. */
function placement() {
  const s = scale();
  const frame = { w: stage.clientWidth, h: stage.clientHeight };
  const shown = { w: photo.width * s, h: photo.height * s };
  // keep the photo covering the frame, or centred on a side where it is smaller than the frame
  const clamp = (c: number, show: number, room: number) =>
    show <= room ? 0.5 : Math.min(1 - room / 2 / show, Math.max(room / 2 / show, c));
  center = { x: clamp(center.x, shown.w, frame.w), y: clamp(center.y, shown.h, frame.h) };
  return { s, frame, shown, x: frame.w / 2 - center.x * shown.w, y: frame.h / 2 - center.y * shown.h };
}

function layout() {
  const { s, shown, x, y } = placement();
  for (const img of images) {
    img.style.width = `${shown.w}px`;
    img.style.height = `${shown.h}px`;
    img.style.transform = `translate(${x}px, ${y}px)`;
    img.style.imageRendering = s >= 2 ? "pixelated" : "auto";
  }
  const percent = single ? 100 : split * 100;
  ours.style.clipPath = `inset(0 ${100 - percent}% 0 0)`;
  divider.style.left = `${percent}%`;
  divider.setAttribute("aria-valuenow", String(Math.round(percent)));
  stage.classList.toggle("zoomed", zoom > 0);
}

export function setZoom(value: number) {
  zoom = value;
  layout();
}

/** Show a result. Resolves when both images are decoded, so a change never flashes an empty frame.
 *  fresh: a different photo, which is revealed block by block. */
export async function show(result: Result, rival: Rival, fresh = false) {
  single = !result.images.jpeg;
  const other = result.images[rival];
  const sources = [result.images.decoded, other ?? result.images.decoded];
  await Promise.all(sources.map((src) => Object.assign(new Image(), { src }).decode()));
  images.forEach((img, i) => (img.src = sources[i]));
  images[0].alt = "The photo decoded from the LatentZip file";
  images[1].alt = single ? "" : `The photo decoded from a ${RIVAL_NAMES[rival]} file of the same size`;
  photo = { width: result.width, height: result.height };
  $("tag-ours").textContent = `LatentZip, ${size(result.stats.latentzip.bytes)}`;
  const rivalStats = result.stats[rival];
  $("tag-rival").textContent = rivalStats ? `${RIVAL_NAMES[rival]}, ${size(rivalStats.bytes)}` : "";
  stage.classList.toggle("single", single);
  stage.classList.toggle("vs-webp", rival === "webp");
  layout();
  if (fresh) blockReveal();
  maybeHint();
}

/** Cover the photo and uncover it in blocks of 16 × 16 photo pixels, from the top left, with a bright edge. */
function blockReveal() {
  wipe?.pause();
  if (still()) return;
  const { s, frame, shown, x, y } = placement();
  const dpr = Math.min(devicePixelRatio, 2);
  Object.assign(reveal, { width: Math.round(frame.w * dpr), height: Math.round(frame.h * dpr) });
  const ctx = reveal.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const cell = 16 * s;
  const step = Math.max(1, Math.ceil(12 / cell)); // on a small screen, several photo blocks share one cell
  const size = cell * step;
  const cols = { from: Math.max(0, Math.floor(-x / size)), to: Math.ceil(Math.min(shown.w, frame.w - x) / size) };
  const rows = { from: Math.max(0, Math.floor(-y / size)), to: Math.ceil(Math.min(shown.h, frame.h - y) / size) };
  const span = cols.to - cols.from + (rows.to - rows.from);
  const cover = cssColor("--film");
  const edge = ["#fe5c6c", "#38d297", "#39bbf4"];
  const band = 4;
  const at = { t: 0 };
  const draw = () => {
    ctx.clearRect(0, 0, frame.w, frame.h);
    const front = at.t * (span + band);
    for (let r = rows.from; r < rows.to; r++) {
      for (let c = cols.from; c < cols.to; c++) {
        const d = r - rows.from + (c - cols.from);
        if (d < front - band) continue;
        if (d >= front) ctx.fillStyle = cover;
        else {
          ctx.globalAlpha = (d - front + band) / band;
          ctx.fillStyle = edge[(r * 3 + c) % 3];
        }
        ctx.fillRect(x + c * size, y + r * size, size + 0.5, size + 0.5);
        ctx.globalAlpha = 1;
      }
    }
  };
  draw();
  reveal.hidden = false;
  wipe = animate(at, {
    t: 1, duration: 650 + span * 6, ease: "inOutSine", onUpdate: draw,
    onComplete: () => (reveal.hidden = true),
  });
}

/** Once, when the comparison first comes into view: swing the divider so it is clear it can be dragged. */
function hintDivider() {
  if (still() || single) return;
  const at = { split };
  hint = animate(at, {
    split: [0.5, 0.28, 0.72, 0.5], duration: 2200, ease: "inOutSine", delay: 300,
    onUpdate: () => {
      split = at.split;
      layout();
    },
  });
}
let hinted = false;
let inView = false;
function maybeHint() {
  if (inView && !hinted && images[0].getAttribute("src")) {
    hinted = true;
    hintDivider();
  }
}
whenVisible(stage, (visible) => {
  inView = visible;
  maybeHint();
}, "-25% 0px");

// Dragging the divider moves the split. Dragging the photo moves the photo when zoomed in, else the split too.
let drag: { what: "split" | "photo"; x: number; y: number } | null = null;

stage.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  hint?.pause();
  const onDivider = divider.contains(e.target as Node);
  if (single && !zoom) return;
  drag = { what: zoom && !onDivider ? "photo" : "split", x: e.clientX, y: e.clientY };
  stage.setPointerCapture(e.pointerId);
  stage.classList.add("dragging");
  if (drag.what === "split") moveSplit(e.clientX);
});
stage.addEventListener("pointermove", (e) => {
  if (!drag) return;
  if (drag.what === "split") return moveSplit(e.clientX);
  const s = scale();
  center.x -= (e.clientX - drag.x) / (photo.width * s);
  center.y -= (e.clientY - drag.y) / (photo.height * s);
  Object.assign(drag, { x: e.clientX, y: e.clientY });
  layout();
});
for (const type of ["pointerup", "pointercancel"] as const)
  stage.addEventListener(type, () => {
    drag = null;
    stage.classList.remove("dragging");
  });

function moveSplit(clientX: number) {
  const box = stage.getBoundingClientRect();
  split = Math.min(1, Math.max(0, (clientX - box.left) / box.width));
  layout();
}

// Arrow keys move the divider; with Shift they move the zoomed photo, so both work without a mouse.
divider.addEventListener("keydown", (e) => {
  const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
  hint?.pause();
  if (e.key === "Home") split = 0;
  else if (e.key === "End") split = 1;
  else if (step && e.shiftKey && zoom) {
    center.x += (step[0] * 60) / (photo.width * zoom);
    center.y += (step[1] * 60) / (photo.height * zoom);
  } else if (step) split = Math.min(1, Math.max(0, split + (step[0] - step[1]) * 0.02));
  else return;
  e.preventDefault();
  layout();
});

new ResizeObserver(layout).observe(stage);
