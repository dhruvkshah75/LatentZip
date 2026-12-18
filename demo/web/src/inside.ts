// The "Inside the codec" walkthrough: seven steps from the photo to the file and back.

import { mapFigure } from "./maps";
import type { Result } from "./types";
import { $, el, milliseconds, size } from "./util";

interface Step {
  name: string;
  text: (r: Result) => string;
  view: (r: Result) => HTMLElement[];
}

const raw = (r: Result) => r.width * r.height * 3;
const picture = (src: string, caption: string) =>
  el("figure", {}, el("div", { class: "picture" }, el("img", { src, alt: caption })), el("figcaption", {}, caption));

const STEPS: Step[] = [
  {
    name: "Photo",
    text: (r) =>
      r.images.original
        ? `The photo arrives as ${r.width} × ${r.height} pixels, each with a red, green and blue value. Stored as they are, those numbers take ${size(raw(r))}.`
        : `You opened a finished file, so the original photo is not here. This is what the file decodes to: ${r.width} × ${r.height} pixels, ${size(raw(r))} as plain numbers.`,
    view: (r) => [picture(r.images.original ?? r.images.decoded, r.images.original ? "Original photo" : "Decoded photo")],
  },
  {
    name: "Latent",
    text: (r) =>
      `A neural network, the encoder, turns the photo into a smaller set of numbers called the latent: 192 channels at 1/16 of the width and height. This is channel ${r.channel + 1}. Each block describes 16 × 16 pixels.`,
    view: (r) => [mapFigure(r.maps.y, "signed", `Latent, channel ${r.channel + 1} of 192`, "")],
  },
  {
    name: "Hint",
    text: (r) =>
      `A second, smaller network sums up the latent in a hint at 1/64 of the width and height. The hint goes into the file first and takes only ${size(r.file.z_bytes)}, ${((100 * r.file.z_bytes) / r.file.bytes).toFixed(1)}% of it.`,
    view: (r) => [mapFigure(r.maps.z, "signed", "Hint, one of 128 channels", "")],
  },
  {
    name: "Prediction",
    text: () =>
      "From the hint alone, the codec predicts every number of the latent: a best guess, and how far off that guess may be. Only the difference from the guess has to be stored. A decoder can make the same prediction, because it has the hint too.",
    view: (r) => [
      mapFigure(r.maps.mean, "signed", "Best guess", ""),
      mapFigure(r.maps.scale, "amount", "How far off it may be", ""),
    ],
  },
  {
    name: "Bit cost",
    text: (r) =>
      `Numbers that were predicted well cost almost no bits. Edges and texture are hard to predict, so that is where the file goes: the most expensive block here takes ${Math.round(r.maps.bits.max)} bits, the cheapest ${r.maps.bits.min.toFixed(1)}. Raw pixels would take 6,144 for each.`,
    view: (r) => [
      mapFigure(r.maps.bits, "heat", "Bits spent on each 16 × 16 block", "bits", r.images.original ?? r.images.decoded),
    ],
  },
  {
    name: "File",
    text: (r) =>
      `A range coder packs the numbers into bytes, using fewer bits for likely values. The whole .lz file is ${r.file.bytes.toLocaleString("en")} bytes: a short header, then the hint, then the latent.`,
    view: fileView,
  },
  {
    name: "Decoded photo",
    text: (r) =>
      `To open the file, the decoder reads the hint, repeats the prediction, reads the latent and turns it back into pixels. ${size(raw(r))} of pixels went through ${size(r.file.bytes)}, ${Math.round(raw(r) / r.file.bytes)} times less.` +
      (r.time.encode_ms === null
        ? ` Decoding took ${milliseconds(r.time.decode_ms)} on ${r.time.device}.`
        : ` Encoding took ${milliseconds(r.time.encode_ms)} and decoding ${milliseconds(r.time.decode_ms)} on ${r.time.device}.`),
    view: (r) => [picture(r.images.decoded, "Decoded from the .lz file")],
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

let current = 0;
let result: Result | null = null;
let timer = 0;

const buttons = STEPS.map((step, i) => {
  const button = el("button", { type: "button" }, step.name);
  button.addEventListener("click", () => {
    stop();
    go(i);
  });
  $("steps").append(el("li", {}, button));
  return button;
});

function go(i: number) {
  current = i;
  buttons.forEach((b, j) => {
    if (j === i) b.setAttribute("aria-current", "step");
    else b.removeAttribute("aria-current");
  });
  // keep the active step in view on a phone, where the list scrolls sideways (without scrolling the page)
  const list = $("steps");
  const item = buttons[i].parentElement!;
  list.scrollTo({ left: item.offsetLeft - (list.clientWidth - item.clientWidth) / 2, behavior: "smooth" });
  if (!result) return;
  $("step-title").textContent = STEPS[i].name;
  $("step-text").textContent = STEPS[i].text(result);
  $("step-view").replaceChildren(...STEPS[i].view(result));
}

const play = $("play");
function stop() {
  clearInterval(timer);
  timer = 0;
  play.textContent = "Play all steps";
}
play.addEventListener("click", () => {
  if (timer) return stop();
  play.textContent = "Stop";
  go(0);
  timer = window.setInterval(() => {
    go(current + 1);
    if (current === STEPS.length - 1) stop();
  }, 5000);
});

/** Show this result's steps, staying on the step the reader is at. */
export function explain(r: Result) {
  result = r;
  go(current);
}

/** Redraw after a theme change: the maps have their colours painted in. */
export const repaint = () => go(current);
