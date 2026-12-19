// The Z from the middle of the logo, as 14 flat facets (docs/images/mark-*.svg).
// Tones 1 to 3 are the paper folds and follow the theme; r, g and b are the colour channels and stay as they are.

export type Tone = 1 | 2 | 3 | "r" | "g" | "b";
export interface Facet { points: [number, number][]; tone: Tone }

export const VIEWBOX = { width: 126.5, height: 181.1 };

export const FACETS: Facet[] = [
  { tone: 1, points: [[0, 0], [74.2, 41], [0, 40.9]] },
  { tone: 2, points: [[0, 0], [105.1, 0], [65.9, 36.2]] },
  { tone: 3, points: [[105.1, 0], [74.2, 41], [65.9, 36.2]] },
  { tone: 1, points: [[105.1, 0], [126.5, 40.9], [63.1, 90.5], [52.8, 69.7], [74.2, 41]] },
  { tone: "g", points: [[126.5, 40.9], [73.5, 111.4], [63.1, 90.5]] },
  { tone: "r", points: [[52.8, 69.7], [63.1, 90.5], [0, 140.3]] },
  { tone: "b", points: [[63.1, 90.5], [73.5, 111.4], [21, 181.1], [0, 140.3]] },
  { tone: 3, points: [[21, 181.1], [52.2, 140.3], [60, 144.8]] },
  { tone: 2, points: [[21, 181.1], [60, 144.8], [126.5, 181.1]] },
  { tone: 1, points: [[52.2, 140.3], [126.5, 140.3], [126.5, 181.1]] },
  { tone: 2, points: [[0, 40.9], [44.7, 53.2], [27.2, 77.1]] },
  { tone: 3, points: [[0, 40.9], [36, 40.9], [44.7, 53.2]] },
  { tone: 2, points: [[126.5, 140.3], [99.2, 104], [81.6, 127.9]] },
  { tone: 3, points: [[81.6, 127.9], [90.4, 140.3], [126.5, 140.3]] },
];

export const CHANNELS = { r: "#fe5c6c", g: "#38d297", b: "#39bbf4" } as const;
export const TONES = {
  dark: { 1: "#f6f9fa", 2: "#cad4e0", 3: "#67758d" },
  light: { 1: "#1f2a40", 2: "#46546f", 3: "#8b9ab3" },
} as const;

/** The mark as inline SVG. Folds take their colour from --z1, --z2 and --z3, so they follow the theme. */
export function markSvg(className = ""): SVGSVGElement {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${VIEWBOX.width} ${VIEWBOX.height}`);
  svg.setAttribute("aria-hidden", "true");
  if (className) svg.setAttribute("class", className);
  FACETS.forEach((facet, i) => {
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", `M${facet.points.map((p) => p.join(" ")).join("L")}Z`);
    path.setAttribute("fill", typeof facet.tone === "number" ? `var(--z${facet.tone})` : CHANNELS[facet.tone]);
    path.style.setProperty("--i", String(i));
    svg.append(path);
  });
  return svg;
}
