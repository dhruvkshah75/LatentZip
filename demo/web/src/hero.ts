// The opening scene, drawn after the logo: a photo as a mosaic of pixel blocks on the left, the Z in the middle and
// the decoded photo on the right. Blocks fly through the network lines into the Z, and out again on the other side.

import { createTimeline, stagger } from "animejs";
import * as THREE from "three";
import { clamp01, easeOutCubic, isDark, lerp, onTheme, renderer, still, whenVisible } from "./motion";
import { $ } from "./util";
import { CHANNELS, FACETS, TONES, VIEWBOX } from "./zmark";

const COLS = 30;
const ROWS = 20;
const N = COLS * ROWS;
const PITCH = 0.21;
const TILE = 0.185;
const MOSAIC_X = 8.3; // centre of each mosaic
const Z_HEIGHT = 5.4;
const ROW_END = 4.95; // where the network lines start, just inside each mosaic
const NODE_X = 3.95;
const HUB_X = 2.7;
const NODES = Array.from({ length: 7 }, (_, i) => -1.95 + i * 0.65);

const hero = $("hero");
const canvas = $<HTMLCanvasElement>("hero-canvas");
const labels = { in: $("hero-in"), file: $("hero-file"), out: $("hero-out") };
const again = $<HTMLButtonElement>("hero-again");

const slotX = (c: number) => (c - (COLS - 1) / 2) * PITCH;
const slotY = (r: number) => ((ROWS - 1) / 2 - r) * PITCH;
// blocks travel in the order the codec reads them: from the top left corner to the bottom right
const order = (() => {
  const keys = Array.from({ length: N }, (_, i) => ({ i, key: Math.floor(i / COLS) + (i % COLS) + Math.floor(i / COLS) * 0.01 }));
  keys.sort((a, b) => a.key - b.key);
  const rank = new Float32Array(N);
  keys.forEach(({ i }, k) => (rank[i] = k / (N - 1)));
  return rank;
})();
const channelOf = (i: number) => new THREE.Color([CHANNELS.r, CHANNELS.g, CHANNELS.b][(i * 7 + Math.floor(i / COLS)) % 3]);

const state = {
  facets: FACETS.map(() => ({ t: 0 })),
  mosaic: { t: 0 },
  lines: { t: 0 },
  encode: { t: 0 },
  decode: { t: 0 },
};
let photo = { colours: [] as THREE.Color[], raw: 0, file: 0, width: 0, height: 0, ready: false };
let introDone = false;
let busy: (ms: number) => void = () => {}; // keeps the scene drawing for this long; set once the scene exists

const gl = renderer(canvas);
if (gl) build(gl);
else hero.classList.add("no-gl");

function build(gl: THREE.WebGLRenderer) {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(28, 2, 0.1, 200);
  const root = new THREE.Group();
  scene.add(root);

  // the Z: each facet a thin slab, folded slightly forward or back by its tone so the paper shows depth when tilted
  const scale = Z_HEIGHT / VIEWBOX.height;
  const facetMaterials: { cap: THREE.MeshBasicMaterial; side: THREE.MeshBasicMaterial; tone: (typeof FACETS)[number]["tone"] }[] = [];
  const facets = FACETS.map((facet, i) => {
    const pts = facet.points.map(([x, y]) => new THREE.Vector2((x - VIEWBOX.width / 2) * scale, (VIEWBOX.height / 2 - y) * scale));
    const centre = pts.reduce((a, p) => a.add(p), new THREE.Vector2()).divideScalar(pts.length);
    const geometry = new THREE.ExtrudeGeometry(new THREE.Shape(pts.map((p) => p.clone().sub(centre))), { depth: 0.14, bevelEnabled: false });
    geometry.translate(0, 0, -0.07);
    const cap = new THREE.MeshBasicMaterial();
    const side = new THREE.MeshBasicMaterial();
    facetMaterials.push({ cap, side, tone: facet.tone });
    const mesh = new THREE.Mesh(geometry, [cap, side]);
    const lift = facet.tone === 1 ? 0.05 : facet.tone === 3 ? -0.05 : 0.02;
    const rand = mulberry(i + 3);
    const out = centre.clone().normalize().multiplyScalar(2.4 + rand() * 1.8);
    return {
      mesh,
      end: new THREE.Vector3(centre.x, centre.y, lift),
      start: new THREE.Vector3(centre.x + out.x, centre.y + out.y, -1.5 + rand() * 3),
      spin: new THREE.Euler((rand() - 0.5) * 4, (rand() - 0.5) * 4, (rand() - 0.5) * 3),
    };
  });
  const z = new THREE.Group();
  facets.forEach((f) => z.add(f.mesh));
  root.add(z);

  // network lines like the logo's: every row of blocks to its two nearest nodes, every node to the hub beside the Z
  const linePoints: number[] = [];
  for (const sign of [-1, 1]) {
    for (let r = 0; r < ROWS; r++) {
      const y = slotY(r);
      const near = [...NODES].sort((a, b) => Math.abs(a - y) - Math.abs(b - y)).slice(0, 2);
      for (const n of near) linePoints.push(sign * ROW_END, y, -0.02, sign * NODE_X, n, -0.02);
    }
    for (const n of NODES) linePoints.push(sign * NODE_X, n, -0.02, sign * HUB_X, 0, -0.02);
  }
  const lineGeometry = new THREE.BufferGeometry();
  lineGeometry.setAttribute("position", new THREE.Float32BufferAttribute(linePoints, 3));
  const lineMaterial = new THREE.LineBasicMaterial({ transparent: true, opacity: 0 });
  root.add(new THREE.LineSegments(lineGeometry, lineMaterial));
  const nodeMaterial = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0 });
  const nodeGeometry = new THREE.CircleGeometry(0.075, 20);
  for (const sign of [-1, 1]) {
    for (const [x, y] of [...NODES.map((n) => [NODE_X, n]), [HUB_X, 0]]) {
      const dot = new THREE.Mesh(nodeGeometry, nodeMaterial);
      dot.position.set(sign * x, y, 0);
      if (x === HUB_X) dot.scale.setScalar(1.5);
      root.add(dot);
    }
  }

  // three sets of blocks: the photo on the left, copies flying into the Z, and the decoded photo on the right
  const tile = new THREE.PlaneGeometry(TILE, TILE);
  const material = new THREE.MeshBasicMaterial();
  const sets = [0, 1, 2].map(() => {
    const mesh = new THREE.InstancedMesh(tile, material, N);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.frustumCulled = false;
    root.add(mesh);
    return mesh;
  });
  const [left, flying, right] = sets;
  const channels = Array.from({ length: N }, (_, i) => channelOf(i));
  const m = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const v = new THREE.Vector3();
  const s = new THREE.Vector3();
  const c = new THREE.Color();

  function bezier(t: number, p0: number[], p1: number[], p2: number[], p3: number[], out: THREE.Vector3) {
    const u = 1 - t;
    const a = u * u * u, b = 3 * u * u * t, d = 3 * u * t * t, e = t * t * t;
    return out.set(a * p0[0] + b * p1[0] + d * p2[0] + e * p3[0], a * p0[1] + b * p1[1] + d * p2[1] + e * p3[1],
      a * p0[2] + b * p1[2] + d * p2[2] + e * p3[2]);
  }
  const put = (mesh: THREE.InstancedMesh, i: number, pos: THREE.Vector3, size: number, colour: THREE.Color) => {
    mesh.setMatrixAt(i, m.compose(pos, q, s.setScalar(Math.max(size, 1e-4))));
    mesh.setColorAt(i, colour);
  };

  function update() {
    facets.forEach((f, i) => {
      const t = state.facets[i].t;
      f.mesh.position.lerpVectors(f.start, f.end, t);
      f.mesh.rotation.set(f.spin.x * (1 - t), f.spin.y * (1 - t), f.spin.z * (1 - t));
      f.mesh.scale.setScalar(lerp(0.25, 1, Math.min(1.2, t)));
    });
    lineMaterial.opacity = 0.55 * state.lines.t;
    nodeMaterial.opacity = state.lines.t;
    const colours = photo.colours.length ? photo.colours : channels;
    for (let i = 0; i < N; i++) {
      const r = Math.floor(i / COLS), col = i % COLS;
      const x = slotX(col), y = slotY(r);
      // the photo
      const pop = easeOutCubic(clamp01((state.mosaic.t - order[i] * 0.6) / 0.4));
      put(left, i, v.set(x - MOSAIC_X, y, 0), pop, colours[i]);
      // a copy on its way in: it takes on a colour channel in the network and vanishes into the Z
      const tin = clamp01((state.encode.t - order[i] * 0.62) / 0.38);
      bezier(tin, [x - MOSAIC_X, y, 0], [-ROW_END + 0.4, y, 1.7], [-HUB_X - 0.5, y * 0.25, 0.5], [-0.35, 0, 0.1], v);
      const live = tin > 0 && tin < 1;
      put(flying, i, v, live ? 1 - smooth(0.78, 1, tin) : 0, c.copy(colours[i]).lerp(channels[i], smooth(0.12, 0.65, tin)));
      // the decoded block, coming out of the Z and finding its place
      const tout = clamp01((state.decode.t - order[i] * 0.62) / 0.38);
      bezier(easeOutCubic(tout), [0.35, 0, 0.1], [HUB_X + 0.5, y * 0.25, 0.5], [ROW_END - 0.4, y, 1.7], [x + MOSAIC_X, y, 0], v);
      put(right, i, v, tout > 0 ? smooth(0, 0.22, tout) : 0, c.copy(channels[i]).lerp(colours[i], smooth(0.35, 0.92, tout)));
    }
    for (const set of sets) {
      set.instanceMatrix.needsUpdate = true;
      if (set.instanceColor) set.instanceColor.needsUpdate = true;
    }
  }

  function paint() {
    const tones = isDark() ? TONES.dark : TONES.light;
    for (const f of facetMaterials) {
      const hex = typeof f.tone === "number" ? tones[f.tone] : CHANNELS[f.tone];
      f.cap.color.set(hex);
      f.side.color.set(hex).multiplyScalar(0.72);
    }
    lineMaterial.color.set(isDark() ? "#67758d" : "#8b9ab3");
    nodeMaterial.color.set(isDark() ? "#e6ebf2" : "#46546f");
    dirty = true;
  }

  // the camera fits the whole row of photo, Z and photo, and leaves room for the labels below
  const look = new THREE.Vector3(0, -0.7, 0);
  function fit() {
    const { clientWidth: w, clientHeight: h } = canvas;
    if (!w || !h) return;
    gl.setSize(w, h, false);
    camera.aspect = w / h;
    const width = 2 * (MOSAIC_X + (COLS * PITCH) / 2) + (w < 640 ? 4.4 : 0.8); // a phone needs room for the labels
    const height = Z_HEIGHT + 2.9;
    const tan = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    const distance = Math.max(height, width / camera.aspect) / (2 * tan);
    camera.position.set(0, look.y, distance);
    camera.lookAt(look);
    camera.updateProjectionMatrix();
    dirty = true;
  }

  const anchors = { in: new THREE.Vector3(-MOSAIC_X, -2.35, 0), file: new THREE.Vector3(0, -Z_HEIGHT / 2 - 0.3, 0), out: new THREE.Vector3(MOSAIC_X, -2.35, 0) };
  function placeLabels() {
    for (const key of ["in", "file", "out"] as const) {
      v.copy(anchors[key]).applyMatrix4(root.matrixWorld).project(camera);
      labels[key].style.translate = `${((v.x + 1) / 2) * canvas.clientWidth}px ${((1 - v.y) / 2) * canvas.clientHeight}px`;
    }
    const absorbed = clamp01((state.encode.t - 0.38) / 0.62);
    if (photo.ready) labels.file.querySelector(".detail")!.textContent = `${Math.round(photo.file * (introDone ? absorbed : 0)).toLocaleString("en")} bytes`;
    hero.classList.toggle("decoded", state.decode.t >= 1);
  }

  // the scene tilts a little towards the pointer
  const tilt = { x: 0, y: 0, tx: 0, ty: 0 };
  hero.addEventListener("pointermove", (e) => {
    if (still() || e.pointerType !== "mouse") return;
    const box = hero.getBoundingClientRect();
    tilt.ty = ((e.clientX - box.left) / box.width - 0.5) * 0.22;
    tilt.tx = ((e.clientY - box.top) / box.height - 0.5) * 0.14;
  });
  hero.addEventListener("pointerleave", () => Object.assign(tilt, { tx: 0, ty: 0 }));

  let dirty = true;
  let busyUntil = 0;
  let visible = false;
  let raf = 0;
  busy = (ms) => {
    busyUntil = Math.max(busyUntil, performance.now() + ms);
    wake();
  };
  function frame(now: number) {
    raf = visible ? requestAnimationFrame(frame) : 0;
    if (Math.abs(tilt.tx - tilt.x) + Math.abs(tilt.ty - tilt.y) > 1e-4) {
      tilt.x += (tilt.tx - tilt.x) * 0.07;
      tilt.y += (tilt.ty - tilt.y) * 0.07;
      root.rotation.set(tilt.x, tilt.y, 0);
      dirty = true;
    }
    if (now > busyUntil && !dirty) return;
    dirty = false;
    update();
    root.updateMatrixWorld();
    gl.render(scene, camera);
    placeLabels();
  }
  function wake() {
    if (visible && !raf) raf = requestAnimationFrame(frame);
  }
  whenVisible(hero, (v) => {
    visible = v;
    wake();
  }, "0px");
  new ResizeObserver(fit).observe(canvas);
  onTheme(paint);
  fit();
  start();
}

function start() {
  if (still()) {
    for (const f of [...state.facets, state.mosaic, state.lines, state.encode, state.decode]) f.t = 1;
    introDone = true;
    busy(50);
    return;
  }
  const intro = createTimeline();
  intro
    .add(state.facets, { t: [0, 1], duration: 1300, ease: "outElastic(1, .8)", delay: stagger(60) }, 0)
    .add(state.mosaic, { t: [0, 1], duration: 1000, ease: "linear" }, 300)
    .add(state.lines, { t: [0, 1], duration: 900, ease: "outQuad" }, 800);
  busy(2300);
  intro.then(() => {
    introDone = true;
    if (photo.ready) stream();
  });
}

/** Send the photo through the codec: into the Z, and out the other side. */
function stream() {
  again.hidden = false;
  if (still()) {
    state.encode.t = 1;
    state.decode.t = 1;
    busy(50);
    return;
  }
  state.encode.t = 0;
  state.decode.t = 0;
  createTimeline()
    .add(state.encode, { t: [0, 1], duration: 2600, ease: "linear" }, 0)
    .add(state.decode, { t: [0, 1], duration: 2600, ease: "linear" }, 1400);
  busy(4200);
}
again.addEventListener("click", stream);

/** The photo the scene shows: its thumbnail, its size as pixels and the size of its .lz file. */
export async function setHeroPhoto(src: string | null, width: number, height: number, file: number) {
  const colours: THREE.Color[] = [];
  if (src) {
    const img = Object.assign(new Image(), { src });
    await img.decode().catch(() => null);
    const sample = Object.assign(document.createElement("canvas"), { width: COLS, height: ROWS });
    const ctx = sample.getContext("2d", { willReadFrequently: true })!;
    // centre crop to 3:2, so a portrait photo still fills the mosaic
    const crop = Math.min(img.naturalWidth / 3, img.naturalHeight / 2);
    ctx.drawImage(img, (img.naturalWidth - crop * 3) / 2, (img.naturalHeight - crop * 2) / 2, crop * 3, crop * 2, 0, 0, COLS, ROWS);
    const data = ctx.getImageData(0, 0, COLS, ROWS).data;
    for (let i = 0; i < N; i++) colours.push(new THREE.Color(data[i * 4] / 255, data[i * 4 + 1] / 255, data[i * 4 + 2] / 255));
  }
  const known = width > 0; // without a photo the scene still plays, with made-up colours and no sizes
  photo = { colours, raw: width * height * 3, file, width, height, ready: known };
  labels.in.querySelector(".detail")!.textContent = known ? `${photo.raw.toLocaleString("en")} bytes of pixels` : "";
  labels.out.querySelector(".detail")!.textContent = known ? `${width} × ${height} pixels again` : "";
  if (still() || !gl) labels.file.querySelector(".detail")!.textContent = known ? `${file.toLocaleString("en")} bytes` : "";
  hero.classList.add("ready");
  if (introDone && known) stream();
  busy(50);
}

const smooth = (a: number, b: number, t: number) => {
  const x = clamp01((t - a) / (b - a));
  return x * x * (3 - 2 * x);
};

/** Small seeded random numbers, so the facets fly in from the same places every time. */
function mulberry(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
