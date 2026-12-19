// The "Inside the codec" walkthrough: seven steps from the photo to the file and back.
// The blocks scene (blocks.ts) shows each step in 3-D; without WebGL the flat maps of maps.ts stand in.

import { animate, stagger, type JSAnimation } from "animejs";
import * as blocks from "./blocks";
import { mapFigure, number, rampCss, type Style } from "./maps";
import { still } from "./motion";
import type { Result } from "./types";
import { $, el, milliseconds, size } from "./util";

interface Step {
  name: string;
  view: blocks.View;
  text: (r: Result) => string;
  /** The scale and labels beside the scene. */
  key: (r: Result) => HTMLElement[];
  /** What the reading under the pointer says about a block. */
  read?: (cell: number) => string;
  /** The flat version, without WebGL. */
  flat: (r: Result) => HTMLElement[];
}

const raw = (r: Result) => r.width * r.height * 3;
const picture = (src: string, caption: string) =>
  el("figure", {}, el("div", { class: "picture" }, el("img", { src, alt: caption })), el("figcaption", {}, caption));

/** A colour scale with its two ends, the way the maps are coloured. */
function scale(style: Style, label: string, low: number, high: number, unit = "") {
  const bar = el("span", { class: "ramp" });
  bar.style.background = rampCss(style);
  return el("div", { class: "scale" }, el("span", { class: "label" }, label),
    el("span", { class: "range" }, number(low), bar, `${number(high)}${unit && ` ${unit}`}`));
}
const note = (text: string) => el("p", { class: "key-note" }, text);

const STEPS: Step[] = [
  {
    name: "Photo",
    view: "photo",
    text: (r) =>
      r.images.original
        ? `The photo arrives as ${r.width} × ${r.height} pixels, each with a red, green and blue value. Stored as they are, those numbers take ${size(raw(r))}.`
        : `You opened a finished file, so the original photo is not here. This is what the file decodes to: ${r.width} × ${r.height} pixels, ${size(raw(r))} as plain numbers.`,
    key: (r) => [note(`Each tile is a block of 16 × 16 pixels: ${Math.ceil(r.maps.y.across)} across and ${Math.ceil(r.maps.y.down)} down. Every step below moves the same tiles.`)],
    flat: (r) => [picture(r.images.original ?? r.images.decoded, r.images.original ? "Original photo" : "Decoded photo")],
  },
  {
    name: "Latent",
    view: "latent",
    text: (r) =>
      `A neural network, the encoder, turns the photo into a smaller set of numbers called the latent: 192 channels at 1/16 of the width and height. This is channel ${r.channel + 1}. Each block describes 16 × 16 pixels.`,
    key: (r) => [scale("signed", `Latent, channel ${r.channel + 1} of 192`, r.maps.y.min, r.maps.y.max),
      note("Blocks rise for numbers above zero and sink for numbers below it.")],
    read: (cell) => `${number(blocks.valueOf("y", cell))} in this block`,
    flat: (r) => [mapFigure(r.maps.y, "signed", `Latent, channel ${r.channel + 1} of 192`, "")],
  },
  {
    name: "Hint",
    view: "hint",
    text: (r) =>
      `A second, smaller network sums up the latent in a hint at 1/64 of the width and height. The hint goes into the file first and takes only ${size(r.file.z_bytes)}, ${((100 * r.file.z_bytes) / r.file.bytes).toFixed(1)}% of it.`,
    key: (r) => [scale("signed", "Hint, one of 128 channels", r.maps.z.min, r.maps.z.max),
      note("One number of the hint covers 4 × 4 blocks, 64 × 64 pixels.")],
    read: (cell) => `${number(blocks.valueOf("z", cell))} for these 4 × 4 blocks`,
    flat: (r) => [mapFigure(r.maps.z, "signed", "Hint, one of 128 channels", "")],
  },
  {
    name: "Prediction",
    view: "prediction",
    text: () =>
      "From the hint alone, the codec predicts every number of the latent: a best guess, and how far off that guess may be. Only the difference from the guess has to be stored. A decoder can make the same prediction, because it has the hint too.",
    key: (r) => [scale("signed", "Colour: best guess", r.maps.mean.min, r.maps.mean.max),
      el("div", { class: "scale" }, el("span", { class: "label" }, "Height: how far off it may be"),
        el("span", { class: "range" }, `${number(r.maps.scale.min)} to ${number(r.maps.scale.max)}`))],
    read: (cell) => `Guess ${number(blocks.valueOf("mean", cell))}, may be off by ${number(blocks.valueOf("scale", cell))}`,
    flat: (r) => [mapFigure(r.maps.mean, "signed", "Best guess", ""), mapFigure(r.maps.scale, "amount", "How far off it may be", "")],
  },
  {
    name: "Bit cost",
    view: "bits",
    text: (r) =>
      `Numbers that were predicted well cost almost no bits. Edges and texture are hard to predict, so that is where the file goes: the most expensive block here takes ${Math.round(r.maps.bits.max)} bits, the cheapest ${r.maps.bits.min.toFixed(1)}. Raw pixels would take 6,144 for each.`,
    key: (r) => [scale("heat", "Bits spent on each 16 × 16 block", r.maps.bits.min, r.maps.bits.max, "bits"),
      note("The taller the block, the more bits it costs. The photo shows through where it costs little.")],
    read: (cell) => `${number(blocks.valueOf("bits", cell))} bits for this block`,
    flat: (r) => [mapFigure(r.maps.bits, "heat", "Bits spent on each 16 × 16 block", "bits", r.images.original ?? r.images.decoded)],
  },
  {
    name: "File",
    view: "file",
    text: (r) =>
      `A range coder packs the numbers into bytes, using fewer bits for likely values. The whole .lz file is ${r.file.bytes.toLocaleString("en")} bytes: a short header, then the hint, then the latent.`,
    key: fileView,
    read: (cell) => `This block: ${number(blocks.valueOf("bits", cell))} bits of the latent`,
    flat: () => [], // the file's parts are shown beside the text
  },
  {
    name: "Decoded photo",
    view: "decoded",
    text: (r) =>
      `To open the file, the decoder reads the hint, repeats the prediction, reads the latent and turns it back into pixels. ${size(raw(r))} of pixels went through ${size(r.file.bytes)}, ${Math.round(raw(r) / r.file.bytes)} times less.` +
      (r.time.encode_ms === null
        ? ` Decoding took ${milliseconds(r.time.decode_ms)} on ${r.time.device}.`
        : ` Encoding took ${milliseconds(r.time.encode_ms)} and decoding ${milliseconds(r.time.decode_ms)} on ${r.time.device}.`),
    key: () => [note("The tiles come back in the order the decoder reads them.")],
    flat: (r) => [picture(r.images.decoded, "Decoded from the .lz file")],
  },
];

function fileView(r: Result): HTMLElement[] {
  const parts = [
    { name: "Header", bytes: r.file.header_bytes, key: "header" },
    { name: "Hint", bytes: r.file.z_bytes, key: "hint" },
    { name: "Latent", bytes: r.file.y_bytes, key: "latent" },
  ];
  const bar = el("div", { class: "filebar" });
  bar.setAttribute("role", "img");
  bar.setAttribute("aria-label", parts.map((p) => `${p.name} ${p.bytes} bytes`).join(", "));
  const legend = el("ul", { class: "filelegend" });
  for (const p of parts) {
    const block = el("span", { class: p.key });
    block.style.flexGrow = String(p.bytes);
    bar.append(block);
    const share = ((100 * p.bytes) / r.file.bytes).toFixed(1);
    legend.append(el("li", {}, el("i", { class: p.key }), `${p.name}: ${p.bytes.toLocaleString("en")} bytes, ${share}%`));
  }
  const body = el("tbody");
  for (const f of r.file.header)
    body.append(el("tr", {}, el("th", { scope: "row" }, f.name), el("td", {}, el("code", {}, f.hex)), el("td", {}, f.value)));
  const head = el("thead", {}, el("tr", {}, ...["Header field", "Bytes in the file", "Meaning"].map((t) => el("th", { scope: "col" }, t))));
  return [el("div", { class: "fileview" }, bar, legend, el("div", { class: "scroll" }, el("table", {}, head, body)))];
}

const flat = !blocks.available;
$("inside").classList.toggle("flat", flat);
let current = 0;
let result: Result | null = null;
let timer = 0;
let filling: JSAnimation | null = null;
const readout = $("readout");

const rail = $("steps");
const buttons = STEPS.map((step, i) => {
  const button = el("button", { type: "button" }, el("span", { class: "n" }, String(i + 1)), el("span", { class: "name" }, step.name));
  button.addEventListener("click", () => {
    stop();
    go(i);
  });
  rail.append(el("li", {}, button, el("span", { class: "line" }, el("span", { class: "fill" }))));
  return button;
});
const fills = [...rail.querySelectorAll<HTMLElement>(".fill")];

function go(i: number) {
  const changed = i !== current;
  current = i;
  buttons.forEach((b, j) => {
    if (j === i) b.setAttribute("aria-current", "step");
    else b.removeAttribute("aria-current");
    b.parentElement!.classList.toggle("done", j < i);
  });
  // the line between steps fills up to the step on screen
  if (!timer) fills.forEach((f, j) => f.style.setProperty("--p", j < i ? "1" : "0"));
  // keep the active step in view on a phone, where the rail scrolls sideways (without scrolling the page)
  const item = buttons[i].parentElement!;
  rail.scrollTo({ left: item.offsetLeft - (rail.clientWidth - item.clientWidth) / 2, behavior: still() ? "auto" : "smooth" });
  if (!result) return;
  const step = STEPS[i];
  $("step-number").textContent = String(i + 1);
  $("step-title").textContent = step.name;
  $("step-text").textContent = step.text(result);
  $("step-key").replaceChildren(...step.key(result));
  readout.textContent = step.read ? (matchMedia("(hover: hover)").matches ? "Point at a block to read it." : "Tap a block to read it.") : "";
  readout.hidden = !step.read || flat;
  if (flat) $("step-flat").replaceChildren(...step.flat(result));
  else {
    blocks.setPickable(Boolean(step.read));
    blocks.show(step.view);
  }
  if (changed && !still()) {
    animate($("step").querySelectorAll(".step-head, #step-text, #step-key > *"), {
      opacity: [0, 1], translateY: [10, 0], duration: 520, delay: stagger(60), ease: "outCubic",
    });
  }
}

blocks.onHover((cell) => {
  const read = STEPS[current].read;
  if (!read || !result) return;
  readout.textContent = cell === null ? "Point at a block to read it." : read(cell);
  readout.classList.toggle("on", cell !== null);
});

const STEP_TIME = 2600; // the blocks take 1.5 to 1.9 s to move, then stay a moment
const play = $("play");
const playLabel = play.querySelector(".label")!;
function stop() {
  clearTimeout(timer);
  timer = 0;
  filling?.pause();
  play.classList.remove("playing");
  playLabel.textContent = "Play all steps";
  go(current);
}
/** Play from the step on screen: the line to the next step fills while it is shown. */
function advance() {
  if (current >= STEPS.length - 1) return stop();
  const line = fills[current];
  filling = animate(line, { "--p": [0, 1], duration: still() ? 0 : STEP_TIME, ease: "linear" });
  timer = window.setTimeout(() => {
    go(current + 1);
    advance();
  }, STEP_TIME);
}
play.addEventListener("click", () => {
  if (timer) return stop();
  play.classList.add("playing");
  playLabel.textContent = "Stop";
  if (current === STEPS.length - 1) go(0);
  advance();
});

/** Show this result's steps, staying on the step the reader is at. */
export async function explain(r: Result) {
  result = r;
  if (!flat) await blocks.setResult(r);
  go(current);
}

/** Redraw after a theme change: the flat maps have their colours painted in, and the scales follow the theme. */
export const repaint = () => go(current);
