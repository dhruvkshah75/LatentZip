// Colours for the small number maps (latent, hint, prediction, bit cost), and the maps drawn flat on a canvas,
// which the walkthrough uses where WebGL is not available.

import type { SmallMap } from "./types";
import { el } from "./util";

type Colour = [number, number, number];
const hex = (s: string): Colour => [1, 3, 5].map((i) => parseInt(s.slice(i, i + 2), 16)) as Colour;

// One hue for "how much", from the page colour upwards; two hues around grey for "below or above zero".
// Blue and red are the logo's colour channels.
const RAMPS = {
  light: {
    amount: ["#ffffff", "#cdeefc", "#7fd0f7", "#1f9fdc", "#0b4f78"].map(hex),
    signed: ["#0b4f78", "#2f9fd8", "#eceff4", "#f2606e", "#8f1b2b"].map(hex),
  },
  dark: {
    amount: ["#151e33", "#123f63", "#1f7fb5", "#4fc0f2", "#d4f1fd"].map(hex),
    signed: ["#a7e0fb", "#2f9fd8", "#384157", "#f0505f", "#ffc2c8"].map(hex),
  },
};
export const HEAT: Colour = hex("#ff8a3d");

export type Style = "amount" | "signed" | "heat";

/** The colour of a value from 0 to 1, as red, green, blue and alpha from 0 to 255. */
export function colour(style: Style, v: number): [number, number, number, number] {
  if (style === "heat") return [...HEAT, 0.92 * v ** 0.85 * 255];
  const ramp = RAMPS[document.documentElement.dataset.theme === "dark" ? "dark" : "light"][style];
  const at = v * (ramp.length - 1);
  const i = Math.min(Math.floor(at), ramp.length - 2);
  return [0, 1, 2].map((c) => ramp[i][c] + (ramp[i + 1][c] - ramp[i][c]) * (at - i)).concat(255) as Colour &
    [number, number, number, number];
}

/** A CSS gradient through the colours of a style, for the scale under a map. */
export function rampCss(style: Style) {
  const stops = [0, 0.25, 0.5, 0.75, 1].map((v) => {
    const [r, g, b, a] = colour(style, v);
    return `rgb(${r} ${g} ${b} / ${a / 255})`;
  });
  return `linear-gradient(90deg, ${stops.join(",")})`;
}

/** A value of a map in its own units, from the 8-bit number the page receives. */
export const valueAt = (map: SmallMap, byte: number) => map.min + (byte / 255) * (map.max - map.min);
export const number = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(1));
export const bytesOf = (map: SmallMap) => Uint8Array.from(atob(map.data), (c) => c.charCodeAt(0));

const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

/** A map as a figure: the blocks, a scale below, and the value under the pointer. */
export function mapFigure(map: SmallMap, style: Style, caption: string, unit: string, photo?: string): HTMLElement {
  const bytes = bytesOf(map);
  const cells = new ImageData(map.cols, map.rows);
  bytes.forEach((b, i) => cells.data.set(colour(style, b / 255), i * 4));
  const source = el("canvas", { width: map.cols, height: map.rows });
  source.getContext("2d")!.putImageData(cells, 0, 0);

  const canvas = el("canvas", { class: "map", width: 1152, height: Math.round((1152 * map.down) / map.across) });
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", caption);
  const context = canvas.getContext("2d")!;
  const cell = canvas.width / map.across;
  const started = performance.now();
  const duration = reducedMotion.matches ? 0 : 700;
  // blocks appear from the top left to the bottom right, the order the file stores them in
  function draw(now: number) {
    const progress = duration ? Math.min(1, (now - started) / duration) : 1;
    context.imageSmoothingEnabled = false;
    context.clearRect(0, 0, canvas.width, canvas.height);
    const front = progress * (map.rows + map.cols);
    for (let row = 0; row < map.rows; row++) {
      const columns = Math.min(map.cols, Math.ceil(front - row));
      if (columns <= 0) break;
      context.drawImage(source, 0, row, columns, 1, 0, row * cell, columns * cell, cell);
    }
    if (progress < 1) requestAnimationFrame(draw);
  }
  requestAnimationFrame(draw);

  const bar = el("span", { class: "ramp" });
  bar.style.background = rampCss(style);
  const readout = el("span", { class: "readout" });
  canvas.addEventListener("pointermove", (e) => {
    const col = Math.floor((e.offsetX / canvas.clientWidth) * map.across);
    const row = Math.floor((e.offsetY / canvas.clientHeight) * map.down);
    const value = valueAt(map, bytes[row * map.cols + col] ?? 0);
    readout.textContent = `${number(value)} ${unit} here`;
  });
  canvas.addEventListener("pointerleave", () => (readout.textContent = ""));

  const picture = el("div", { class: "picture" }, canvas);
  if (photo) picture.prepend(el("img", { src: photo, alt: "", class: "under" }));
  return el(
    "figure",
    {},
    picture,
    el("figcaption", {}, el("span", {}, caption), readout,
      el("span", { class: "range" }, number(map.min), bar, `${number(map.max)} ${unit}`)),
  );
}
