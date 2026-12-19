// Shared pieces for animation: the reader's motion setting, the theme, and three.js set up for exact brand colours.

import * as THREE from "three";

const query = matchMedia("(prefers-reduced-motion: reduce)");
/** True when the reader asked for less motion. Read it each time: the setting can change while the page is open. */
export const still = () => query.matches;

export const isDark = () => document.documentElement.dataset.theme === "dark";

/** Run fn now and after every theme change. */
export function onTheme(fn: () => void) {
  document.addEventListener("themechange", fn);
  fn();
}

/** A colour from a CSS custom property on :root, such as "--ink". */
export const cssColor = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

// Colours are hex values from the design, and should reach the screen as they are, without colour management.
THREE.ColorManagement.enabled = false;

/** A WebGL renderer with a transparent background, or null where WebGL is not available. */
export function renderer(canvas: HTMLCanvasElement): THREE.WebGLRenderer | null {
  try {
    const gl = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "high-performance" });
    gl.outputColorSpace = THREE.LinearSRGBColorSpace;
    gl.setPixelRatio(Math.min(devicePixelRatio, 2));
    gl.setClearColor(0x000000, 0);
    return gl;
  } catch {
    return null;
  }
}

/** Calls fn(true) when the element comes into view and fn(false) when it leaves. */
export function whenVisible(element: Element, fn: (visible: boolean) => void, margin = "120px") {
  new IntersectionObserver(([entry]) => fn(entry.isIntersecting), { rootMargin: margin }).observe(element);
}

export const clamp01 = (v: number) => Math.min(1, Math.max(0, v));
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const easeOutCubic = (t: number) => 1 - (1 - t) ** 3;
export const easeInOutCubic = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
