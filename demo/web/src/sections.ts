// How the page moves from one section to the next. Every heading arrives squeezed and widens word by word, the way a
// file is decompressed, and each section then arrives in its own way:
//   the opening sinks back as the page scrolls away from it;
//   the film band's edges dissolve into the page in 16-pixel blocks, the film feeds in from the right, and the
//   comparison opens from the divider like a shutter;
//   the seven steps are dealt out along their rail and the tiles fly into place from deep behind the screen;
//   the commands type themselves.
// With reduced motion everything is simply there.

import { animate, createTimeline, stagger } from "animejs";
import { enter as enterBlocks } from "./blocks";
import { clamp01, cssColor, still } from "./motion";
import { $, el } from "./util";

// Everything here follows the scroll position, read once a frame at most.
const onScroll: (() => void)[] = [];
let queued = false;
const frame = () => {
  queued = false;
  for (const fn of onScroll) fn();
};
const schedule = () => {
  if (!queued) {
    queued = true;
    requestAnimationFrame(frame);
  }
};

/** Run fn once, when the top of the element is `at` of the way down the viewport, or above that: a jump to a later
 *  section, or a reload further down the page, must not leave a section waiting for its entrance. */
let waiting: { element: Element; at: number; fn: () => void }[] = [];
function arrive(element: Element, fn: () => void, at = 0.8) {
  waiting.push({ element, at, fn });
}
onScroll.push(() => {
  const due = waiting.filter((w) => w.element.getBoundingClientRect().top < innerHeight * w.at);
  if (!due.length) return;
  waiting = waiting.filter((w) => !due.includes(w));
  for (const w of due) w.fn();
});

const hide = (elements: Iterable<Element>) => {
  for (const e of elements) (e as HTMLElement).style.opacity = "0";
};
const all = (selector: string, root: ParentNode = document) => [...root.querySelectorAll<HTMLElement>(selector)];

// Headings: each word is set squeezed (the display face goes down to half its width) and widens to its full width.
// Each word keeps the width it will end at while it widens, so the lines never re-wrap on the way.
function split(heading: HTMLElement) {
  const words = heading.textContent!.trim().split(/\s+/);
  heading.replaceChildren(...words.flatMap((w, i) => (i ? [" ", el("span", { class: "word" }, w)] : [el("span", { class: "word" }, w)])));
  hide(heading.children);
}
async function decompress(heading: HTMLElement, delay = 0) {
  await document.fonts.ready;
  const words = [...heading.children] as HTMLElement[];
  for (const w of words) w.style.width = `${w.getBoundingClientRect().width}px`;
  const full = Number(getComputedStyle(heading).getPropertyValue("--w")) || 110;
  animate(words, {
    "--w": [50, full], opacity: [0, 1], duration: 1000, delay: stagger(80, { start: delay }), ease: "outExpo",
    onComplete: () => words.forEach((w) => (w.style.width = "")),
  });
}

// The opening sinks back and fades as the page scrolls away from it, so the next section seems to come up over it.
function recede() {
  const hero = $("hero");
  const scene = hero.querySelector<HTMLElement>(".scene")!;
  const copy = hero.querySelector<HTMLElement>(".hero-copy")!;
  onScroll.push(() => {
    const p = still() ? 0 : clamp01(scrollY / (hero.offsetHeight * 0.95));
    scene.style.transform = p ? `translateY(${p * 90}px) scale(${1 - p * 0.06})` : "";
    scene.style.opacity = p ? String(1 - p * 0.8) : "";
    copy.style.transform = p ? `translateY(${p * 36}px)` : "";
    copy.style.opacity = p ? String(1 - p * 0.55) : "";
  });
}

// The edges of the film band: blocks of film colour, sparse away from the band and dense next to it. They fill in
// as the edge comes up the screen, like a photo being decoded block by block.
const CELL = 16;
function seams() {
  const band = $("compare");
  const list = (["top", "bottom"] as const).map((side) => {
    const canvas = el("canvas", { class: `seam ${side}` });
    canvas.setAttribute("aria-hidden", "true");
    band.append(canvas);
    return { side, canvas, shown: -1 };
  });
  // a fixed random number for each block, so a resize does not reshuffle the pattern
  const noise = (r: number, c: number) => {
    let h = Math.imul((r * 73856093) ^ (c * 19349663), 0x45d9f3b);
    h = Math.imul(h ^ (h >>> 16), 0x45d9f3b);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  };
  const draw = (seam: (typeof list)[number], force = false) => {
    const { canvas, side } = seam;
    const box = canvas.getBoundingClientRect();
    const p = still() ? 1 : Math.round(clamp01((innerHeight * 0.96 - box.top) / (innerHeight * 0.5)) * 60) / 60;
    if (p === seam.shown && !force) return;
    seam.shown = p;
    const w = Math.round(box.width), h = Math.round(box.height);
    if (canvas.width !== w || canvas.height !== h) Object.assign(canvas, { width: w, height: h });
    const ctx = canvas.getContext("2d")!;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = cssColor("--film");
    const rows = Math.round(h / CELL), cols = Math.ceil(w / CELL);
    for (let r = 0; r < rows; r++) {
      const near = side === "top" ? (r + 0.5) / rows : 1 - (r + 0.5) / rows; // 1 next to the band
      const density = near ** 1.6 * p;
      for (let c = 0; c < cols; c++) if (noise(r + (side === "top" ? 0 : 99), c) < density) ctx.fillRect(c * CELL, r * CELL, CELL, CELL);
    }
  };
  onScroll.push(() => list.forEach((seam) => draw(seam)));
  new ResizeObserver(() => list.forEach((seam) => draw(seam, true))).observe(band);
}

// The comparison: the film feeds in from the right with its sprocket holes, then the photo opens from the divider.
function compare() {
  const section = $("compare");
  const lead = section.querySelector(".lead")!;
  const scrub = section.querySelector(".scrub")!;
  const controls = all(".controls > *", section);
  const film = $("film");
  const stage = $("stage");
  hide([lead, film, scrub, ...controls]);
  stage.style.setProperty("--open", "0");
  arrive(section.querySelector(".section-head")!, () => {
    decompress($("compare-title"));
    const frames = all(".frame", film); // none yet if the photo list is still loading
    const timeline = createTimeline({ defaults: { ease: "outCubic" } })
      .add(lead, { opacity: [0, 1], duration: 700 }, 250)
      .add(film, { opacity: [0, 1], "--feed": [260, 0], duration: 1300, ease: "outQuart" }, 300);
    if (frames.length) timeline.add(frames, { translateX: [260, 0], duration: 1300, ease: "outQuart", delay: stagger(18) }, 300);
    timeline
      .add(scrub, { opacity: [0, 1], translateY: [12, 0], duration: 600 }, 800)
      .add(controls, { opacity: [0, 1], translateY: [12, 0], duration: 600, delay: stagger(70) }, 950)
      .add(stage, { "--open": [0, 1], duration: 1100, ease: "inOutQuart" }, 1050)
      .then(() => frames.forEach((f) => (f.style.transform = "")));
  }, 0.85);
}

// The walkthrough: the step numbers are dealt out along the rail and its lines draw between them; the tiles fly in.
function inside() {
  const section = $("inside");
  const lead = section.querySelector(".lead")!;
  const play = $("play");
  const rail = $("steps");
  const step = $("step");
  hide([lead, play, step]);
  for (const part of all(".n, .name, .line", rail)) part.style.opacity = "0";
  arrive(section.querySelector(".section-head")!, () => {
    decompress($("inside-title"));
    createTimeline({ defaults: { ease: "outCubic" } })
      .add(lead, { opacity: [0, 1], duration: 700 }, 250)
      .add(play, { opacity: [0, 1], scale: [0.6, 1], duration: 700, ease: "outBack(1.6)" }, 400)
      .add(all(".n", rail), { opacity: [0, 1], scale: [0, 1], rotate: [-120, 0], duration: 700, ease: "outBack(1.4)", delay: stagger(90) }, 350)
      .add(all(".name", rail), { opacity: [0, 1], translateX: [-10, 0], duration: 500, delay: stagger(90) }, 480)
      .add(all(".line", rail), { opacity: [0, 1], scaleX: [0, 1], duration: 500, delay: stagger(90) }, 520)
      .add(step, { opacity: [0, 1], translateX: [24, 0], duration: 800 }, 900)
      .then(() => all(".n, .name, .line", rail).forEach((p) => p.removeAttribute("style")));
  });
  arrive(section.querySelector(".viewport")!, enterBlocks, 0.7);
}

// The results: the chart draws itself (chart.ts).
function results() {
  const lead = $("results").querySelector(".lead")!;
  hide([lead]);
  arrive($("results").querySelector(".section-head")!, () => {
    decompress($("results-title"));
    animate(lead, { opacity: [0, 1], duration: 700, delay: 250 });
  });
}

// Using it: the commands type themselves, one card after the other, as in a terminal.
function use() {
  const section = $("use");
  const lead = section.querySelector(".lead")!;
  const codes = all(".command code", section);
  hide([lead, ...all(".command .what, .copy", section)]);
  for (const code of codes) {
    code.parentElement!.style.minHeight = `${code.parentElement!.offsetHeight}px`; // the card keeps its size while typing
    code.textContent = "";
  }
  arrive(section.querySelector(".section-head")!, () => {
    decompress($("use-title"));
    animate(lead, { opacity: [0, 1], duration: 700, delay: 250 });
    animate(all(".command .what, .copy", section), { opacity: [0, 1], duration: 500, delay: stagger(120, { start: 400 }) });
    let start = 700;
    for (const code of codes) {
      const text = code.dataset.text!;
      const typed = { n: 0 };
      const duration = text.length * 16;
      animate(typed, {
        n: text.length, duration, delay: start, ease: "linear",
        onBegin: () => code.classList.add("typing"),
        onUpdate: () => (code.textContent = text.slice(0, Math.round(typed.n))),
        onComplete: () => {
          code.textContent = text;
          setTimeout(() => code.classList.remove("typing"), 1400);
        },
      });
      start += duration + 250;
    }
  });
}

export function buildSections() {
  // The commands keep their full text for the copy buttons, also while they are typing themselves.
  for (const code of all(".command code")) code.dataset.text = code.textContent ?? "";
  addEventListener("scroll", schedule, { passive: true });
  addEventListener("resize", schedule);
  seams();
  if (still()) return frame();
  recede();
  for (const id of ["hero-title", "compare-title", "inside-title", "results-title", "use-title"]) split($(id));
  decompress($("hero-title"), 350);
  compare();
  inside();
  results();
  use();
  frame();
}
