// The roll of film: 24 Kodak photos in a strip, and under it a scrubber in place of a scrollbar.
// The scrubber shows every photo squeezed into one thin column, like the edge of a contact sheet: drag it to move
// along the roll, click a column to open that photo, point at one to see it larger.

import { animate, type JSAnimation } from "animejs";
import { still } from "./motion";
import { $, el } from "./util";

const film = $("film");
const track = $("track");
const barcode = $<HTMLCanvasElement>("barcode");
const gate = $("gate");
const pin = $("pin");
const peek = $("peek");
const count = $("frame-count");
const prev = $<HTMLButtonElement>("film-prev");
const next = $<HTMLButtonElement>("film-next");

let names: string[] = [];
let thumbs: HTMLImageElement[] = [];
let selected = -1;
let pick: (name: string) => void = () => {};
let glide: JSAnimation | null = null;

/** Fill the strip. pick is called with a photo's name when the reader chooses it. */
export function buildFilm(list: string[], onPick: (name: string) => void) {
  names = list;
  pick = onPick;
  thumbs = list.map((name, i) => {
    const input = el("input", { type: "radio", name: "film", value: name });
    input.addEventListener("change", () => pick(name));
    const img = el("img", { src: `kodak/${name}/thumb.jpg`, alt: `Kodak photo ${i + 1}`, draggable: false });
    film.append(el("label", { class: "frame" }, input, img, el("span", {}, String(i + 1))));
    return img;
  });
  $("reel").hidden = !list.length;
  Promise.allSettled(thumbs.map((img) => img.decode())).then(() => {
    drawBarcode();
    centre(false);
  });
  new ResizeObserver(() => {
    drawBarcode();
    syncGate();
  }).observe(track);
  film.addEventListener("scroll", syncGate, { passive: true });
}

/** Mark a photo as the open one and bring it to the middle of the strip. "" marks none (an opened file). */
export function selectFrame(name: string) {
  for (const input of film.querySelectorAll<HTMLInputElement>("input")) input.checked = input.value === name;
  selected = names.indexOf(name);
  prev.disabled = selected <= 0;
  next.disabled = selected < 0 || selected >= names.length - 1;
  pin.hidden = selected < 0;
  pin.style.left = `${((selected + 0.5) / names.length) * 100}%`;
  count.textContent = selected < 0 ? "Your own photo" : `Photo ${selected + 1} of ${names.length}`;
  if (selected >= 0) centre(true);
}

prev.addEventListener("click", () => selected > 0 && pick(names[selected - 1]));
next.addEventListener("click", () => selected < names.length - 1 && pick(names[selected + 1]));

function scrollTo(left: number, smooth: boolean) {
  glide?.pause();
  const max = film.scrollWidth - film.clientWidth;
  const target = Math.min(max, Math.max(0, left));
  if (!smooth || still()) {
    film.scrollLeft = target;
    return;
  }
  const at = { x: film.scrollLeft };
  glide = animate(at, { x: target, duration: 650, ease: "outQuart", onUpdate: () => (film.scrollLeft = at.x) });
}

function centre(smooth: boolean) {
  const frame = film.children[selected] as HTMLElement | undefined;
  if (frame) scrollTo(frame.offsetLeft - (film.clientWidth - frame.offsetWidth) / 2, smooth);
}

// Each photo squeezed into one column: its colours from top to bottom, and a little of left to right.
function drawBarcode() {
  const width = Math.round(track.clientWidth * Math.min(devicePixelRatio, 2));
  const height = 2 * 28;
  if (!width || !thumbs.length) return;
  Object.assign(barcode, { width, height });
  const ctx = barcode.getContext("2d")!;
  const column = width / thumbs.length;
  const gap = Math.max(1, Math.round(devicePixelRatio));
  thumbs.forEach((img, i) => {
    if (img.complete && img.naturalWidth) ctx.drawImage(img, Math.round(i * column), 0, Math.ceil(column) - gap, height);
  });
}

// The gate is the part of the roll that is in view.
function syncGate() {
  const shown = film.clientWidth / film.scrollWidth;
  gate.hidden = shown >= 0.999;
  gate.style.left = `${(film.scrollLeft / film.scrollWidth) * 100}%`;
  gate.style.width = `${shown * 100}%`;
}

const indexAt = (clientX: number) => {
  const box = track.getBoundingClientRect();
  return Math.min(names.length - 1, Math.max(0, Math.floor(((clientX - box.left) / box.width) * names.length)));
};

// Dragging on the scrubber moves the gate; a click without a drag opens the photo under the pointer.
let scrub: { startX: number; offset: number; moved: boolean } | null = null;
track.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  const box = track.getBoundingClientRect();
  const onGate = gate.contains(e.target as Node);
  const gateLeft = (film.scrollLeft / film.scrollWidth) * box.width;
  scrub = { startX: e.clientX, offset: onGate ? e.clientX - box.left - gateLeft : gate.offsetWidth / 2, moved: false };
  track.setPointerCapture(e.pointerId);
  track.classList.add("scrubbing");
});
track.addEventListener("pointermove", (e) => {
  const box = track.getBoundingClientRect();
  if (!scrub) {
    showPeek(indexAt(e.clientX), e.clientX - box.left);
    return;
  }
  if (Math.abs(e.clientX - scrub.startX) > 4) scrub.moved = true;
  if (scrub.moved) {
    glide?.pause();
    film.scrollLeft = ((e.clientX - box.left - scrub.offset) / box.width) * film.scrollWidth;
  }
  showPeek(indexAt(e.clientX), e.clientX - box.left);
});
const endScrub = (e: PointerEvent) => {
  if (!scrub) return;
  if (!scrub.moved && e.type === "pointerup") pick(names[indexAt(e.clientX)]);
  scrub = null;
  track.classList.remove("scrubbing");
};
track.addEventListener("pointerup", endScrub);
track.addEventListener("pointercancel", endScrub);
track.addEventListener("pointerleave", () => !scrub && (peek.hidden = true));

function showPeek(i: number, x: number) {
  const img = thumbs[i];
  if (!img) return;
  peek.replaceChildren(el("img", { src: img.src, alt: "" }), el("span", {}, `Photo ${i + 1}`));
  peek.style.left = `${Math.min(track.clientWidth - 70, Math.max(70, x))}px`;
  peek.hidden = false;
}

// With a mouse, the strip itself can be dragged sideways, and keeps gliding for a moment after it is let go.
let drag: { x: number; left: number; moved: boolean; v: number; t: number } | null = null;
film.addEventListener("pointerdown", (e) => {
  if (e.pointerType !== "mouse" || e.button !== 0) return;
  glide?.pause();
  drag = { x: e.clientX, left: film.scrollLeft, moved: false, v: 0, t: performance.now() };
});
addEventListener("pointermove", (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x;
  if (!drag.moved && Math.abs(dx) > 5) {
    drag.moved = true;
    film.classList.add("dragging");
  }
  if (!drag.moved) return;
  const now = performance.now();
  const before = film.scrollLeft;
  film.scrollLeft = drag.left - dx;
  drag.v = (film.scrollLeft - before) / Math.max(1, now - drag.t);
  drag.t = now;
});
addEventListener("pointerup", () => {
  if (!drag) return;
  if (drag.moved) {
    film.classList.remove("dragging");
    if (performance.now() - drag.t < 80) scrollTo(film.scrollLeft + drag.v * 260, true);
    // the click that ends a drag should not open the photo under the pointer
    const block = (e: Event) => e.preventDefault();
    film.addEventListener("click", block, { capture: true });
    setTimeout(() => film.removeEventListener("click", block, { capture: true }));
  }
  drag = null;
});
