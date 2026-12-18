// Draws the small number maps (latent, hint, prediction, bit cost) as blocks of colour on a canvas.

import type { SmallMap } from "./types";
import { el } from "./util";

type Colour = [number, number, number];
const hex = (s: string): Colour => [1, 3, 5].map((i) => parseInt(s.slice(i, i + 2), 16)) as Colour;

// One hue for "how much", from the page colour upwards; two hues around grey for "below or above zero".
const RAMPS = {
  light: {
    amount: ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"].map(hex),
    signed: ["#0e3d7e", "#338ced", "#efefef", "#eb6263", "#8c1a1b"].map(hex),
  },
  dark: {
    amount: ["#1c232d", "#0e3d7e", "#1b64be", "#519ced", "#cce3fd"].map(hex),
    signed: ["#9dc8f7", "#2370cd", "#383838", "#dc3c3d", "#f6b3b3"].map(hex),
  },
};
const HEAT: Colour = hex("#f47230");

export type Style = "amount" | "signed" | "heat";

function colour(style: Style, v: number): [number, number, number, number] {
  if (style === "heat") return [...HEAT, 0.92 * v ** 0.85 * 255];
  const ramp = RAMPS[document.documentElement.dataset.theme === "dark" ? "dark" : "light"][style];
  const at = v * (ramp.length - 1);
  const i = Math.min(Math.floor(at), ramp.length - 2);
  return [0, 1, 2].map((c) => ramp[i][c] + (ramp[i + 1][c] - ramp[i][c]) * (at - i)).concat(255) as Colour &
    [number, number, number, number];
}

const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

/** A map as a figure: the blocks, a scale below, and the value under the pointer. */
export function mapFigure(map: SmallMap, style: Style, caption: string, unit: string, photo?: string): HTMLElement {
  const bytes = Uint8Array.from(atob(map.data), (c) => c.charCodeAt(0));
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

  const number = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(1));
  const bar = el("span", { class: "ramp" });
  const stops = [0, 0.25, 0.5, 0.75, 1].map((v) => {
    const [r, g, b, a] = colour(style, v);
    return `rgb(${r} ${g} ${b} / ${a / 255})`;
  });
  bar.style.background = `linear-gradient(90deg, ${stops.join(",")})`;
  const readout = el("span", { class: "readout" });
  canvas.addEventListener("pointermove", (e) => {
    const col = Math.floor((e.offsetX / canvas.clientWidth) * map.across);
    const row = Math.floor((e.offsetY / canvas.clientHeight) * map.down);
    const value = map.min + ((bytes[row * map.cols + col] ?? 0) / 255) * (map.max - map.min);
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
