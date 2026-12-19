// The walkthrough as one 3-D scene. Every step shows the same blocks, one for each 16 × 16 pixels of the photo:
// flat and covered with the photo, raised into the latent, grouped into the hint, coloured by the prediction,
// stacked by the bits they cost, laid end to end as the bytes of the file, and back into the decoded photo.

import { animate, type JSAnimation } from "animejs";
import * as THREE from "three";
import { bytesOf, colour, valueAt } from "./maps";
import { clamp01, cssColor, easeInOutCubic, lerp, onTheme, renderer, still, whenVisible } from "./motion";
import type { Result, SmallMap } from "./types";

export type View = "photo" | "latent" | "hint" | "prediction" | "bits" | "file" | "decoded";

// What each block is doing, as numbers that can be blended: colour, how much photo shows on its top, how grey
// that photo is, its height and where its bottom is, its centre on the plane and its size there.
const F = 11;
const [R, G, B, PHOTO, GRAY, HEIGHT, BASE, X, Y, SX, SY] = Array.from({ length: F }, (_, i) => i);

const POSES: Record<View, { rx: number; rz: number; zoom: number }> = {
  photo: { rx: 0, rz: 0, zoom: 1 },
  latent: { rx: -0.95, rz: -0.42, zoom: 1.08 },
  hint: { rx: -0.95, rz: -0.42, zoom: 1.08 },
  prediction: { rx: -0.95, rz: -0.42, zoom: 1.08 },
  bits: { rx: -0.88, rz: -0.36, zoom: 1.1 },
  file: { rx: -0.62, rz: 0, zoom: 1.05 },
  decoded: { rx: 0, rz: 0, zoom: 1 },
};

const vertexShader = /* glsl */ `
  attribute vec2 aCell;
  attribute vec3 aColor;
  attribute float aPhoto;
  attribute float aGray;
  attribute float aHi;
  uniform vec2 uGrid;
  varying vec2 vUv;
  varying vec3 vColor;
  varying float vPhoto;
  varying float vGray;
  varying float vShade;
  varying float vHi;
  void main() {
    vec2 local = position.xy + 0.5;
    vUv = vec2((aCell.x + local.x) / uGrid.x, 1.0 - (aCell.y + 1.0 - local.y) / uGrid.y);
    vColor = aColor;
    vPhoto = aPhoto;
    vGray = aGray;
    vHi = aHi;
    vShade = normal.z > 0.5 ? 1.0 : normal.z < -0.5 ? 0.45 : abs(normal.x) > 0.5 ? 0.78 : 0.62;
    gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
  }
`;
const fragmentShader = /* glsl */ `
  uniform sampler2D uPhoto;
  varying vec2 vUv;
  varying vec3 vColor;
  varying float vPhoto;
  varying float vGray;
  varying float vShade;
  varying float vHi;
  void main() {
    vec3 p = texture2D(uPhoto, clamp(vUv, 0.001, 0.999)).rgb;
    float g = dot(p, vec3(0.299, 0.587, 0.114));
    vec3 c = mix(vColor, mix(p, vec3(g * 0.62), vGray), vPhoto);
    c = mix(c, vec3(1.0), vHi * 0.45);
    gl_FragColor = vec4(c * vShade, 1.0);
  }
`;

interface Grid {
  cols: number;
  rows: number;
  cells: number;
  maps: Record<keyof Result["maps"], Uint8Array>;
  result: Result;
}

const canvas = document.getElementById("blocks") as HTMLCanvasElement;
const gl = renderer(canvas);
/** False where WebGL is not available: the walkthrough then shows flat pictures instead. */
export const available = gl !== null;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1.6, 0.5, 2000);
const group = new THREE.Group();
scene.add(group);
const box = new THREE.BoxGeometry(1, 1, 1);
const blank = new THREE.DataTexture(new Uint8Array([128, 128, 128, 255]), 1, 1);
blank.needsUpdate = true;
const material = new THREE.ShaderMaterial({
  vertexShader,
  fragmentShader,
  uniforms: { uPhoto: { value: blank }, uGrid: { value: new THREE.Vector2(1, 1) } },
});

let grid: Grid | null = null;
let mesh: THREE.InstancedMesh | null = null;
let from = new Float32Array(0);
let to = new Float32Array(0);
let now = new Float32Array(0);
let delay = new Float32Array(0);
let view: View = "photo";
const textures: { original: THREE.Texture | null; decoded: THREE.Texture | null } = { original: null, decoded: null };
const move = { t: 1 };
const pose = { ...POSES.photo };
let moving: JSAnimation | null = null;
let posing: JSAnimation | null = null;
let hovered = -1;
let pickable = false; // only steps with a value to read light up the block under the pointer
let hoverListener: (cell: number | null) => void = () => {};

const SPREAD = 0.55; // share of a change spent starting blocks one after another
const ONE = 1 - SPREAD; // share each block takes to move

/** Show a new photo's maps, in the step on screen. */
export async function setResult(r: Result) {
  if (!gl) return;
  const y = r.maps.y;
  const cols = Math.ceil(y.across - 1e-6);
  const rows = Math.ceil(y.down - 1e-6);
  const maps = Object.fromEntries(Object.entries(r.maps).map(([k, m]) => [k, bytesOf(m)])) as Grid["maps"];
  const [original, decoded] = await Promise.all([texture(r.images.original ?? r.images.decoded), texture(r.images.decoded)]);
  textures.original?.dispose();
  textures.decoded?.dispose();
  Object.assign(textures, { original, decoded });
  material.uniforms.uGrid.value.set(y.across, y.down);
  const resized = !grid || grid.cols !== cols || grid.rows !== rows;
  grid = { cols, rows, cells: cols * rows, maps, result: r };
  if (resized) build();
  if (entering === "waiting") return enter();
  go(view, !resized);
}

let entering: "no" | "waiting" | "done" = "no";
/** The scene's entrance, the first time it comes into view: the tiles fly in from deep behind the screen and land
 *  in place, corner first. Waits for the first photo if there is none yet. */
export function enter() {
  if (entering === "done" || still()) return;
  if (!grid || !mesh) {
    entering = "waiting";
    return;
  }
  entering = "done";
  for (let i = 0; i < now.length / F; i++) {
    const s = i * F;
    now[s + BASE] -= 5 + Math.random() * 9;
    now[s + SX] *= 0.35;
    now[s + SY] *= 0.35;
  }
  write();
  go(view, true);
}

/** Move the blocks to a step. */
export function show(next: View) {
  view = next;
  if (grid) go(next, true);
}

/** Called with the block under the pointer (its index in reading order), or null. */
export function onHover(fn: (cell: number | null) => void) {
  hoverListener = fn;
}

/** Whether pointing at a block lights it up and reports it. */
export function setPickable(on: boolean) {
  pickable = on;
  if (!on && hovered >= 0) {
    hovered = -1;
    write();
    wake();
  }
}

/** The value of a map under a block, in the map's own units. */
export function valueOf(name: keyof Result["maps"], cell: number): number {
  if (!grid) return 0;
  return valueAt(grid.result.maps[name], byteAt(name, cell));
}

function byteAt(name: keyof Result["maps"], cell: number) {
  const g = grid!;
  const row = Math.floor(cell / g.cols), col = cell % g.cols;
  const map: SmallMap = g.result.maps[name];
  const [r, c] = name === "z" ? [row >> 2, col >> 2] : [row, col]; // the hint has one value for 4 × 4 blocks
  return g.maps[name][r * map.cols + c] ?? 0;
}

function texture(src: string): Promise<THREE.Texture> {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = img.onerror = () => {
      const t = new THREE.Texture(img);
      t.colorSpace = THREE.NoColorSpace;
      t.minFilter = THREE.LinearMipmapLinearFilter;
      t.anisotropy = 4;
      t.needsUpdate = true;
      resolve(t);
    };
    img.src = src;
  });
}

function build() {
  const g = grid!;
  if (mesh) {
    group.remove(mesh);
    mesh.geometry.dispose();
    mesh.dispose();
  }
  const count = g.cells + 2; // and two slabs for the file's header and hint
  mesh = new THREE.InstancedMesh(box, material, count);
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  mesh.frustumCulled = false;
  const cell = new Float32Array(count * 2);
  for (let i = 0; i < g.cells; i++) cell.set([i % g.cols, Math.floor(i / g.cols)], i * 2);
  const attr = (n: number) => new THREE.InstancedBufferAttribute(new Float32Array(count * n), n).setUsage(THREE.DynamicDrawUsage);
  mesh.geometry = box.clone();
  mesh.geometry.setAttribute("aCell", new THREE.InstancedBufferAttribute(cell, 2));
  mesh.geometry.setAttribute("aColor", attr(3));
  mesh.geometry.setAttribute("aPhoto", attr(1));
  mesh.geometry.setAttribute("aGray", attr(1));
  mesh.geometry.setAttribute("aHi", attr(1));
  group.add(mesh);
  from = new Float32Array(count * F);
  to = new Float32Array(count * F);
  now = new Float32Array(count * F);
  delay = new Float32Array(count);
  hovered = -1;
  targets(view, now);
  write();
  fit();
}

/** Fill out with where every block should be in a step. */
function targets(step: View, out: Float32Array) {
  const g = grid!;
  const { cols, rows, cells, result: r } = g;
  const tall = Math.max(cols, rows) * 0.13;
  const ramp = (c: number[]) => [c[0] / 255, c[1] / 255, c[2] / 255]; // ramps give 0 to 255, blocks take 0 to 1
  const surface = hexRgb(cssColor("--surface") || "#ffffff");
  const put = (i: number, s: Partial<Record<number, number>>, colourOf: number[] = surface) => {
    const o = i * F;
    out.set([colourOf[0], colourOf[1], colourOf[2], 0, 0, 0.12, 0, 0, 0, 0.92, 0.92], o);
    for (const [k, v] of Object.entries(s)) out[o + Number(k)] = v as number;
  };
  const gx = (i: number) => (i % cols) - cols / 2 + 0.5;
  const gy = (i: number) => rows / 2 - Math.floor(i / cols) - 0.5;
  const signed = (v: number) => {
    const s = 2 * v - 1;
    return { [HEIGHT]: Math.max(0.12, Math.abs(s) * tall), [BASE]: s < 0 ? s * tall : 0 };
  };

  // the file: the header, the hint, then every block's share of the latent, as long as the bits it costs
  const width = cols * 0.98;
  const total = r.file.bytes;
  const head = Math.max(0.35, (width * r.file.header_bytes) / total);
  const hint = (width * r.file.z_bytes) / total;
  const bits = Array.from({ length: cells }, (_, i) => Math.max(0.02, valueOf("bits", i)));
  const sum = bits.reduce((a, b) => a + b, 0);
  const stripHeight = rows * 0.34;
  const latentColour = hexRgb(cssColor("--latentzip") || "#39bbf4");

  let x = -width / 2 + head + hint;
  for (let i = 0; i < cells; i++) {
    const p = { [X]: gx(i), [Y]: gy(i) };
    const v = (name: keyof Result["maps"]) => byteAt(name, i) / 255;
    switch (step) {
      case "photo":
      case "decoded":
        put(i, { ...p, [PHOTO]: 1, [HEIGHT]: 0.02, [SX]: 1, [SY]: 1 }); // thin, so no sides show between tiles
        break;
      case "latent":
        put(i, { ...p, ...signed(v("y")) }, ramp(colour("signed", v("y"))));
        break;
      case "hint":
        put(i, { ...p, ...signed(v("z")), [SX]: 0.97, [SY]: 0.97 }, ramp(colour("signed", v("z"))));
        break;
      case "prediction":
        put(i, { ...p, [HEIGHT]: 0.12 + v("scale") * tall }, ramp(colour("signed", v("mean"))));
        break;
      case "bits": {
        const heat = colour("heat", v("bits"));
        put(i, { ...p, [PHOTO]: 1 - heat[3] / 255, [GRAY]: 1, [HEIGHT]: 0.12 + v("bits") * tall * 1.15 }, ramp(heat));
        break;
      }
      case "file": {
        const w = ((width - head - hint) * bits[i]) / sum;
        const shade = 0.45 + 0.55 * Math.sqrt(v("bits"));
        put(i, { [X]: x + w / 2, [Y]: 0, [SX]: w, [SY]: stripHeight, [HEIGHT]: 1.6 }, latentColour.map((c) => c * shade));
        x += w;
        break;
      }
    }
  }
  // the two slabs only the file has: flat and out of sight in every other step
  const shown = step === "file";
  const left = -width / 2;
  put(cells, { [X]: left + head / 2, [SX]: shown ? head - 0.08 : 0, [SY]: stripHeight, [HEIGHT]: shown ? 1.6 : 0 },
    hexRgb(cssColor("--muted") || "#8b9ab3"));
  put(cells + 1, { [X]: left + head + hint / 2, [SX]: shown ? hint - 0.08 : 0, [SY]: stripHeight, [HEIGHT]: shown ? 1.6 : 0 },
    hexRgb(cssColor("--hint") || "#e9a23b"));
}

/** Blend from the current state to a step, block by block, in reading order. */
function go(step: View, animated: boolean) {
  const g = grid!;
  from.set(now);
  targets(step, to);
  const serial = step === "file" || step === "decoded"; // the range coder writes and reads in order
  for (let i = 0; i < g.cells; i++) {
    const row = Math.floor(i / g.cols), col = i % g.cols;
    delay[i] = SPREAD * (serial ? i / (g.cells - 1) : (row + col) / (g.rows + g.cols - 2));
  }
  delay[g.cells] = delay[g.cells + 1] = 0;
  material.uniforms.uPhoto.value = (step === "decoded" ? textures.decoded : textures.original) ?? blank;
  moving?.pause();
  posing?.pause();
  const target = POSES[step];
  if (!animated || still()) {
    move.t = 1;
    Object.assign(pose, target);
    blend();
    wake(60);
    return;
  }
  move.t = 0;
  const duration = serial ? 1900 : 1500;
  moving = animate(move, { t: 1, duration, ease: "linear", onUpdate: blend });
  posing = animate(pose, { ...target, duration: 1400, ease: "inOutCubic" });
  wake(duration + 100);
}

function blend() {
  const count = now.length / F;
  for (let i = 0; i < count; i++) {
    const t = easeInOutCubic(clamp01((move.t - delay[i]) / ONE));
    for (let k = 0; k < F; k++) now[i * F + k] = lerp(from[i * F + k], to[i * F + k], t);
  }
  write();
}

const matrix = new THREE.Matrix4();
const position = new THREE.Vector3();
const size = new THREE.Vector3();
const turn = new THREE.Quaternion();
function write() {
  if (!mesh) return;
  const count = now.length / F;
  const colourAttr = mesh.geometry.getAttribute("aColor") as THREE.InstancedBufferAttribute;
  const photoAttr = mesh.geometry.getAttribute("aPhoto") as THREE.InstancedBufferAttribute;
  const grayAttr = mesh.geometry.getAttribute("aGray") as THREE.InstancedBufferAttribute;
  const hiAttr = mesh.geometry.getAttribute("aHi") as THREE.InstancedBufferAttribute;
  for (let i = 0; i < count; i++) {
    const s = i * F;
    const h = Math.max(now[s + HEIGHT], 1e-3);
    position.set(now[s + X], now[s + Y], now[s + BASE] + h / 2);
    size.set(Math.max(now[s + SX], 1e-4), Math.max(now[s + SY], 1e-4), h);
    mesh.setMatrixAt(i, matrix.compose(position, turn, size));
    colourAttr.setXYZ(i, now[s + R], now[s + G], now[s + B]);
    photoAttr.setX(i, now[s + PHOTO]);
    grayAttr.setX(i, now[s + GRAY]);
    hiAttr.setX(i, i === hovered ? 1 : 0);
  }
  mesh.instanceMatrix.needsUpdate = true;
  mesh.boundingSphere = null; // blocks moved: the raycaster must measure them again
  for (const a of [colourAttr, photoAttr, grayAttr, hiAttr]) a.needsUpdate = true;
  dirty = true;
}

// Camera: far enough to fit the grid at the step's zoom, tilted by the step's pose and a little by the pointer.
const tilt = { x: 0, y: 0, tx: 0, ty: 0 };
let distance = 100;
function fit() {
  const { clientWidth: w, clientHeight: h } = canvas;
  if (!w || !h || !gl) return;
  gl.setSize(w, h, false);
  camera.aspect = w / h;
  const g = grid;
  const across = (g?.cols ?? 48) * 1.12;
  const down = (g?.rows ?? 32) * 1.12;
  const tan = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  distance = Math.max(down, across / camera.aspect) / (2 * tan);
  camera.updateProjectionMatrix();
  dirty = true;
}

let dirty = true;
let busyUntil = 0;
let visible = false;
let raf = 0;
function wake(ms = 0) {
  busyUntil = Math.max(busyUntil, performance.now() + ms);
  dirty = true;
  if (visible && !raf) raf = requestAnimationFrame(frame);
}
function frame(time: number) {
  raf = visible ? requestAnimationFrame(frame) : 0;
  if (Math.abs(tilt.tx - tilt.x) + Math.abs(tilt.ty - tilt.y) > 1e-4) {
    tilt.x += (tilt.tx - tilt.x) * 0.08;
    tilt.y += (tilt.ty - tilt.y) * 0.08;
    dirty = true;
  }
  if (time > busyUntil && !dirty) return;
  dirty = false;
  group.rotation.set(pose.rx + tilt.x, tilt.y, pose.rz);
  camera.position.set(0, 0, distance * pose.zoom);
  camera.lookAt(0, 0, 0);
  gl!.render(scene, camera);
}

// Pointing at a block reads its value; the scene leans a little towards the pointer.
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let pending: PointerEvent | null = null;
function pick() {
  const e = pending;
  pending = null;
  if (!e || !mesh || !grid) return;
  const box = canvas.getBoundingClientRect();
  pointer.set(((e.clientX - box.left) / box.width) * 2 - 1, -((e.clientY - box.top) / box.height) * 2 + 1);
  if (!still() && e.pointerType === "mouse") {
    tilt.ty = pointer.x * 0.1;
    tilt.tx = -pointer.y * 0.06;
  }
  group.updateMatrixWorld();
  raycaster.setFromCamera(pointer, camera);
  const hit = raycaster.intersectObject(mesh)[0];
  const cell = pickable && hit?.instanceId !== undefined && hit.instanceId < grid.cells ? hit.instanceId : -1;
  if (cell !== hovered) {
    hovered = cell;
    write();
    hoverListener(cell < 0 ? null : cell);
  }
  wake();
}
canvas.addEventListener("pointermove", (e) => {
  if (!pending) requestAnimationFrame(pick);
  pending = e;
});
canvas.addEventListener("pointerdown", (e) => {
  pending = e;
  pick();
});
canvas.addEventListener("pointerleave", () => {
  Object.assign(tilt, { tx: 0, ty: 0 });
  if (hovered >= 0) {
    hovered = -1;
    write();
    hoverListener(null);
  }
  wake();
});

if (gl) {
  new ResizeObserver(fit).observe(canvas);
  whenVisible(canvas, (v) => {
    visible = v;
    wake();
  });
  // colours come from the theme: redraw the step in the new colours
  onTheme(() => {
    if (!grid) return;
    targets(view, to);
    now.set(to);
    from.set(to);
    write();
    wake();
  });
}

function hexRgb(hex: string): number[] {
  const h = hex.replace("#", "");
  const full = h.length === 3 ? [...h].map((c) => c + c).join("") : h;
  return [0, 2, 4].map((i) => parseInt(full.slice(i, i + 2), 16) / 255);
}
