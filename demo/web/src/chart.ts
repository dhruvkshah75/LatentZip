// PSNR against bits per pixel for the three codecs, with the photo on screen marked.

import { animate, stagger, svg as svgTools } from "animejs";
import { still, whenVisible } from "./motion";
import type { RateDistortion, Result } from "./types";
import { $, el } from "./util";

type Name = keyof RateDistortion["curves"];
const NAMES: Name[] = ["LatentZip", "WebP", "JPEG"];
const BOX = { top: 16, right: 84, bottom: 46, left: 46 };

const svg = (tag: string, attributes: Record<string, string | number>, text = "") => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, String(v));
  node.textContent = text;
  return node;
};

let data: RateDistortion | null = null;
let result: Result | null = null;

const root = $("chart");
const plot = el("div", { class: "plot" });
const tip = el("div", { class: "tip", hidden: true });
root.append(plot);

export function setCurves(rd: RateDistortion) {
  data = rd;
  const rows = NAMES.flatMap((name) =>
    rd.curves[name].map(([bpp, psnr, ms]) =>
      el("tr", {}, el("th", { scope: "row" }, name), ...[bpp.toFixed(3), psnr.toFixed(2), ms.toFixed(4)].map((t) => el("td", {}, t)))),
  );
  const head = el("tr", {}, ...["Codec", "Bits per pixel", "PSNR (dB)", "MS-SSIM"].map((t) => el("th", { scope: "col" }, t)));
  root.append(el("details", {}, el("summary", {}, "Show the numbers as a table"),
    el("div", { class: "scroll" }, el("table", {}, el("thead", {}, head), el("tbody", {}, ...rows)))));
  draw();
}

export function markPhoto(r: Result) {
  result = r;
  draw();
}

function draw() {
  if (!data) return;
  const ours = result?.stats.latentzip;
  const mark = ours?.psnr ? ([ours.bpp, ours.psnr] as const) : null;
  $("chart-note").textContent = mark ? "The ring marks the photo you are looking at, which can be easier or harder than average." : "";

  const width = Math.max(300, plot.clientWidth);
  const height = Math.min(460, Math.max(300, width * 0.5));
  const xMax = Math.max(1.6, mark ? Math.ceil(mark[0] * 5) / 5 : 0);
  const yMin = Math.min(24, mark ? Math.floor(mark[1] / 2) * 2 : 24);
  const yMax = Math.max(38, mark ? Math.ceil(mark[1] / 2) * 2 : 38);
  const x = (v: number) => BOX.left + (v / xMax) * (width - BOX.left - BOX.right);
  const y = (v: number) => height - BOX.bottom - ((v - yMin) / (yMax - yMin)) * (height - BOX.top - BOX.bottom);

  const canvas = svg("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img",
    "aria-label": "Line chart of PSNR against bits per pixel. LatentZip is above WebP, and WebP is above JPEG. The table below holds the numbers." });
  const step = yMax - yMin > 16 ? 4 : 2;
  for (let v = Math.ceil(yMin / step) * step; v <= yMax; v += step)
    canvas.append(svg("line", { class: "grid", x1: BOX.left, x2: width - BOX.right, y1: y(v), y2: y(v) }),
      svg("text", { x: BOX.left - 10, y: y(v) + 4, "text-anchor": "end" }, String(v)));
  const xStep = width < 520 ? 0.4 : 0.2;
  for (let v = 0; v <= xMax + 1e-9; v += xStep)
    canvas.append(svg("text", { x: x(v), y: height - BOX.bottom + 20, "text-anchor": "middle" }, v.toFixed(1)));
  canvas.append(svg("text", { class: "axis", x: (BOX.left + width - BOX.right) / 2, y: height - 6, "text-anchor": "middle" }, "Bits per pixel"),
    svg("text", { class: "axis", x: 0, y: 0, transform: `translate(11 ${(height - BOX.bottom + BOX.top) / 2}) rotate(-90)`, "text-anchor": "middle" }, "PSNR (dB)"));

  const points: { px: number; py: number; text: [string, string] }[] = [];
  for (const name of [...NAMES].reverse()) {
    const inside = data.curves[name].filter(([b, p]) => b <= xMax && p >= yMin && p <= yMax);
    canvas.append(svg("path", { class: `line ${name.toLowerCase()}`, d: inside.map(([b, p], i) => `${i ? "L" : "M"}${x(b)} ${y(p)}`).join("") }));
    inside.forEach(([b, p]) => {
      canvas.append(svg("circle", { class: `dot ${name.toLowerCase()}`, cx: x(b), cy: y(p), r: (name === "LatentZip" ? 6 : 4) - (width < 520 ? 1 : 0) }));
      const level = name === "LatentZip" ? `, quality ${data!.curves.LatentZip.findIndex((c) => c[0] === b) + 1}` : "";
      points.push({ px: x(b), py: y(p), text: [`${p.toFixed(2)} dB at ${b.toFixed(3)} bits per pixel`, name + level] });
    });
    const [b, p] = inside[inside.length - 1];
    // LatentZip's curve ends beside WebP's: on a narrow chart its name only fits above
    const above = name === "LatentZip" && width < 620;
    canvas.append(svg("text", { class: "name", x: x(b) + (above ? 0 : 10), y: y(p) + (above ? -13 : 5), "text-anchor": above ? "middle" : "start" }, name));
  }
  if (mark) {
    canvas.append(svg("circle", { class: "mark", cx: x(mark[0]), cy: y(mark[1]), r: 8 }));
    points.push({ px: x(mark[0]), py: y(mark[1]), text: [`${mark[1].toFixed(2)} dB at ${mark[0].toFixed(3)} bits per pixel`, `This photo, quality ${result!.quality}`] });
  }
  const halo = svg("circle", { class: "halo", r: 11, visibility: "hidden" });
  canvas.append(halo);

  canvas.addEventListener("pointermove", (event) => {
    const e = event as PointerEvent;
    const box = canvas.getBoundingClientRect();
    const [mx, my] = [e.clientX - box.left, e.clientY - box.top];
    const near = points.reduce((a, b) => (Math.hypot(a.px - mx, a.py - my) <= Math.hypot(b.px - mx, b.py - my) ? a : b));
    const far = Math.hypot(near.px - mx, near.py - my) > 60;
    tip.hidden = far;
    halo.setAttribute("visibility", far ? "hidden" : "visible");
    if (far) return;
    halo.setAttribute("cx", String(near.px));
    halo.setAttribute("cy", String(near.py));
    tip.replaceChildren(el("strong", {}, near.text[0]), el("span", {}, near.text[1]));
    tip.style.left = `${Math.min(Math.max(near.px, 125), width - 125)}px`;
    tip.style.top = `${near.py}px`;
  });
  canvas.addEventListener("pointerleave", () => {
    tip.hidden = true;
    halo.setAttribute("visibility", "hidden");
  });
  plot.replaceChildren(canvas, tip);
  if (!drawn && seen) drawIn();
}

// The first time the chart comes into view, its lines draw themselves from the smallest files to the largest.
let drawn = false;
let seen = false;
function drawIn() {
  const canvas = plot.querySelector("svg");
  if (!canvas || !data) return;
  drawn = true;
  if (still()) return;
  const lines = [...canvas.querySelectorAll<SVGPathElement>(".line")].reverse(); // LatentZip first
  animate(svgTools.createDrawable(lines), { draw: ["0 0", "0 1"], duration: 1400, delay: stagger(220), ease: "inOutQuad" });
  const dots = [...canvas.querySelectorAll<SVGCircleElement>(".dot")];
  dots.forEach((d) => d.style.setProperty("opacity", "0"));
  animate(dots, { opacity: [0, 1], scale: [0.2, 1], duration: 500, delay: stagger(22, { start: 300 }), ease: "outBack(2)" });
  for (const t of canvas.querySelectorAll(".name, .mark")) animate(t, { opacity: [0, 1], duration: 600, delay: 1500 });
}
whenVisible(root, (visible) => {
  seen ||= visible;
  if (visible && !drawn) drawIn();
}, "-20% 0px");

let lastWidth = 0;
new ResizeObserver(() => {
  if (plot.clientWidth !== lastWidth) {
    lastWidth = plot.clientWidth;
    draw();
  }
}).observe(plot);
