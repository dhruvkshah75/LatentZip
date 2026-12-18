// The comparison: two images stacked in one frame, split by a divider, zoomed and moved together.

import type { Result, Rival } from "./types";
import { $, RIVAL_NAMES, size } from "./util";

const stage = $("stage");
const divider = $("divider");
const ours = $("layer-ours");
const rivalLayer = $("layer-rival");
const images = [ours, rivalLayer].map((l) => l.querySelector("img")!);

let split = 0.5; // divider position, as a share of the frame
let zoom = 0; // 0 fits the photo in the frame; 2 shows each photo pixel as 2 x 2 screen pixels
let center = { x: 0.5, y: 0.5 }; // the point of the photo in the middle of the frame
let photo = { width: 3, height: 2 };
let single = false; // a decoded .lz file has nothing to compare with

const scale = () => zoom || Math.min(stage.clientWidth / photo.width, stage.clientHeight / photo.height);

function layout() {
  const s = scale();
  const frame = { w: stage.clientWidth, h: stage.clientHeight };
  const shown = { w: photo.width * s, h: photo.height * s };
  // keep the photo covering the frame, or centred on a side where it is smaller than the frame
  const clamp = (c: number, show: number, room: number) =>
    show <= room ? 0.5 : Math.min(1 - room / 2 / show, Math.max(room / 2 / show, c));
  center = { x: clamp(center.x, shown.w, frame.w), y: clamp(center.y, shown.h, frame.h) };
  for (const img of images) {
    img.style.width = `${shown.w}px`;
    img.style.height = `${shown.h}px`;
    img.style.transform = `translate(${frame.w / 2 - center.x * shown.w}px, ${frame.h / 2 - center.y * shown.h}px)`;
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

/** Show a result. Resolves when both images are decoded, so a change never flashes an empty frame. */
export async function show(result: Result, rival: Rival) {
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
  layout();
}

// Dragging the divider moves the split. Dragging the photo moves the photo when zoomed in, else the split too.
let drag: { what: "split" | "photo"; x: number; y: number } | null = null;

stage.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  const onDivider = divider.contains(e.target as Node);
  if (single && !zoom) return;
  drag = { what: zoom && !onDivider ? "photo" : "split", x: e.clientX, y: e.clientY };
  stage.setPointerCapture(e.pointerId);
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
for (const type of ["pointerup", "pointercancel"] as const) stage.addEventListener(type, () => (drag = null));

function moveSplit(clientX: number) {
  const box = stage.getBoundingClientRect();
  split = Math.min(1, Math.max(0, (clientX - box.left) / box.width));
  layout();
}

// Arrow keys move the divider; with Shift they move the zoomed photo, so both work without a mouse.
divider.addEventListener("keydown", (e) => {
  const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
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
