import "@fontsource-variable/anybody/wdth.css";
import "@fontsource-variable/archivo/wdth.css";
import "./style.css";

import { animate } from "animejs";
import { markPhoto, setCurves } from "./chart";
import { buildFilm, selectFrame } from "./film";
import { setHeroPhoto } from "./hero";
import { buildSections } from "./sections";
import { explain, repaint } from "./inside";
import { still } from "./motion";
import type { Info, RateDistortion, Result, Rival, Stats } from "./types";
import { $, el, RIVAL_NAMES, segmented, select, size } from "./util";
import { setZoom, show } from "./viewer";
import { markSvg } from "./zmark";

type Source = { kind: "kodak"; name: string } | { kind: "photo"; file: File } | { kind: "lz"; file: File };

let info: Info;
let source: Source;
let result: Result | null = null;
let quality = 2; // at 1, JPEG often cannot go as small as LatentZip, so the sizes would not match
let rival: Rival = "jpeg";
let request = 0; // answers to older requests are dropped
let shownKey = ""; // the photo on screen, so a new one is revealed and a new setting is not
const answers = new Map<string, Result>(); // Kodak and the open photo, so going back is instant

async function getJson<T>(url: string, options?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("The server did not answer. Check that it is running, then try again.");
  }
  if (!response.ok) {
    const detail = (await response.json().catch(() => null))?.detail;
    throw new Error(typeof detail === "string" ? detail : `The server could not do that (error ${response.status}).`);
  }
  return response.json();
}

function fetchResult(): Promise<Result> {
  if (source.kind === "kodak") return getJson(`kodak/${source.name}/q${quality}.json`);
  const body = new FormData();
  body.append("file", source.file);
  if (source.kind === "photo") body.append("quality", String(quality));
  return getJson(source.kind === "photo" ? "api/compress" : "api/decompress", { method: "POST", body });
}

/** Compress (or fetch) the current photo at the current quality and show it everywhere. False if it failed. */
async function refresh(): Promise<boolean> {
  const mine = ++request;
  const key = source.kind === "kodak" ? `${source.name} ${quality}` : `open ${quality}`;
  $("alert").hidden = true;
  const waiting = window.setTimeout(() => {
    $("busy").textContent = source.kind === "lz" ? "Decoding the file" : info.live ? `Compressing at quality ${quality}` : "Loading";
    $("stage").classList.add("loading");
  }, 150); // quick answers should not flicker
  try {
    const answer = answers.get(key) ?? (await fetchResult());
    if (mine !== request) return true;
    if (source.kind !== "lz") answers.set(key, answer);
    result = answer;
    await render();
    return true;
  } catch (e) {
    if (mine !== request) return true;
    $("alert").textContent = (e as Error).message;
    $("alert").hidden = false;
    return false;
  } finally {
    clearTimeout(waiting);
    if (mine === request) {
      $("stage").classList.remove("loading");
      $("busy").textContent = "";
    }
  }
}

// The numbers beside the photo count from their old value to the new one, so a change is easy to follow.
const shownValues = new Map<string, number>();
function counting(key: string, value: number, format: (v: number) => string) {
  const dd = el("dd", {}, format(value));
  const before = shownValues.get(key);
  shownValues.set(key, value);
  if (before !== undefined && before !== value && !still()) {
    const at = { v: before };
    animate(at, { v: value, duration: 600, ease: "outCubic", onUpdate: () => (dd.textContent = format(at.v)), onComplete: () => (dd.textContent = format(value)) });
  }
  return dd;
}

async function render() {
  const r = result!;
  const key = source.kind === "kodak" ? source.name : source.kind === "photo" ? `photo ${source.file.name}` : `lz ${source.file.name}`;
  await show(r, rival, key !== shownKey);
  shownKey = key;
  const isLz = source.kind === "lz";
  for (const id of ["quality", "rival"]) ($(id) as HTMLFieldSetElement).disabled = isLz;
  if (isLz) select("quality", String(r.quality));

  const side = (name: string, s: Stats, about: string) => {
    const list = el("dl");
    const id = name.toLowerCase();
    const add = (label: string, dd: HTMLElement) => list.append(el("div", {}, el("dt", {}, label), dd));
    add("File size", counting(`${id} bytes`, s.bytes, (v) => `${Math.round(v).toLocaleString("en")} bytes`));
    add("Bits per pixel", counting(`${id} bpp`, s.bpp, (v) => v.toFixed(3)));
    if (s.psnr !== undefined)
      add("PSNR", s.psnr === null ? el("dd", {}, "exact copy") : counting(`${id} psnr`, s.psnr, (v) => `${v.toFixed(2)} dB`));
    if (s.ms_ssim !== undefined)
      add("MS-SSIM", s.ms_ssim === null ? el("dd", {}, "photo too small") : counting(`${id} ms`, s.ms_ssim, (v) => v.toFixed(4)));
    add("Smaller than PNG", counting(`${id} png`, r.png_bytes / s.bytes, (v) => `${v.toFixed(0)} times`));
    return el("div", { class: `side ${id}` }, el("h3", {}, name), el("p", {}, about), list);
  };
  const sides = [side("LatentZip", r.stats.latentzip, `Quality ${r.quality} of 4`)];
  const other = r.stats[rival];
  if (other) {
    const over = other.bytes > r.stats.latentzip.bytes;
    const about = over
      ? `Its lowest quality setting is still ${size(other.bytes - r.stats.latentzip.bytes)} over the size of the LatentZip file`
      : `Quality setting ${other.setting}, the best that fits in the same size`;
    sides.push(side(RIVAL_NAMES[rival], other, about));
  }
  $("sides").replaceChildren(...sides);
  $("same-size").hidden = !other;
  $("explain-stats").textContent = other
    ? "PSNR measures how close the pixels are to the original and MS-SSIM how close the structures look. Higher is better for both; MS-SSIM stops at 1."
    : "This is a decoded file, so there is no original to measure it against.";

  const note = isLz
    ? `Decoded from ${(source as { file: File }).file.name}. Choose a Kodak photo or open a new one to compare codecs again.`
    : r.scaled_from
      ? `Your photo was scaled down from ${r.scaled_from[0]} × ${r.scaled_from[1]} to ${r.width} × ${r.height} pixels to keep the demo quick.`
      : "";
  $("note").textContent = note;
  $("note").hidden = !note;

  const download = $<HTMLAnchorElement>("download");
  download.href = r.lz;
  const name = source.kind === "kodak" ? source.name : source.file.name.replace(/\.[^.]*$/, "");
  download.download = `${name}_q${r.quality}.lz`;
  markPhoto(r);
  await explain(r);
}

/** Open something new; if that fails, stay on what was on screen. */
async function open(next: Source) {
  const before = source;
  source = next;
  if (next.kind !== "kodak") for (const q of [1, 2, 3, 4]) answers.delete(`open ${q}`);
  if (next.kind !== "lz") {
    quality = Number(document.querySelector<HTMLInputElement>('input[name="quality"]:checked')!.value);
  }
  if (!(await refresh()) && before) source = before;
  selectFrame(source?.kind === "kodak" ? source.name : "");
}

function openFile(file: File | undefined) {
  if (file) open({ kind: /\.lz$/i.test(file.name) ? "lz" : "photo", file });
}

function buildControls() {
  segmented($("quality"), "quality", [1, 2, 3, 4].map((q) => ({
    value: String(q), label: String(q), title: q === 1 ? "Smallest file" : q === 4 ? "Best quality" : "",
  })), String(quality), (v) => {
    quality = Number(v);
    refresh();
  });
  segmented($("rival"), "rival", [{ value: "jpeg", label: "JPEG" }, { value: "webp", label: "WebP" }], rival, (v) => {
    rival = v as Rival;
    if (result) render();
  });
  segmented($("zoom"), "zoom", [0, 2, 4, 8].map((z) => ({
    value: String(z), label: z ? `${z}×` : "Fit", title: z ? `One photo pixel is ${z} × ${z} on screen` : "",
  })), "0", (v) => setZoom(Number(v)));

  buildFilm(info.images, (name) => open({ kind: "kodak", name }));

  const picker = $<HTMLInputElement>("file");
  picker.addEventListener("change", () => {
    openFile(picker.files?.[0]);
    picker.value = ""; // choosing the same file again should work
  });
}

function buildDrop() {
  const drop = $("drop");
  let depth = 0; // dragenter and dragleave also fire for every child element
  const isFile = (e: DragEvent) => e.dataTransfer?.types.includes("Files");
  addEventListener("dragenter", (e) => { if (isFile(e)) { depth++; drop.hidden = false; } });
  addEventListener("dragleave", (e) => { if (isFile(e) && --depth <= 0) { depth = 0; drop.hidden = true; } });
  addEventListener("dragover", (e) => { if (isFile(e)) e.preventDefault(); });
  addEventListener("drop", (e) => {
    if (!isFile(e)) return;
    e.preventDefault();
    depth = 0;
    drop.hidden = true;
    openFile(e.dataTransfer?.files[0]);
  });
}

function buildTheme() {
  const button = $("theme");
  const label = () => {
    const dark = document.documentElement.dataset.theme === "dark";
    button.setAttribute("aria-label", dark ? "Switch to the light theme" : "Switch to the dark theme");
    button.title = button.getAttribute("aria-label")!;
  };
  button.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("theme", next);
    label();
    document.dispatchEvent(new Event("themechange"));
    repaint();
  });
  label();
}

function buildChrome() {
  for (const slot of document.querySelectorAll(".z-slot")) slot.replaceWith(markSvg(slot.className.replace("z-slot", "").trim()));
  // the bar gets a background once the page has scrolled under it
  const bar = $("bar");
  const onScroll = () => bar.classList.toggle("scrolled", scrollY > 8);
  addEventListener("scroll", onScroll, { passive: true });
  onScroll();
  for (const button of document.querySelectorAll<HTMLButtonElement>(".copy")) {
    button.addEventListener("click", async () => {
      const shown = button.closest(".command")!.querySelector("code")!;
      const code = shown.dataset.text ?? shown.textContent ?? "";
      await navigator.clipboard.writeText(code).catch(() => null);
      button.textContent = "Copied";
      setTimeout(() => (button.textContent = "Copy"), 1600);
    });
  }
}

async function start() {
  buildChrome();
  buildSections();
  buildTheme();
  try {
    const [i, rd] = await Promise.all([getJson<Info>("info.json"), getJson<RateDistortion>("rd.json")]);
    info = i;
    const fewer = (name: "JPEG" | "WebP") => `${Math.round(-rd.bd_rate[name].psnr)}% fewer bits than ${name}`;
    $("headline").textContent = `For the same pixel accuracy it needs ${fewer("JPEG")} and ${fewer("WebP").replace(" bits", "")}, on average over 24 test photos.`;
    setCurves(rd);
  } catch (e) {
    $("alert").textContent = (e as Error).message;
    $("alert").hidden = false;
    setHeroPhoto(null, 0, 0, 0);
    return;
  }
  document.documentElement.classList.toggle("live", info.live);
  buildControls();
  if (info.live) buildDrop();
  // parrots: fine feathers and flat background in one photo
  const first = info.images.includes("kodim23") ? "kodim23" : info.images[0];
  if (first) {
    selectFrame(first);
    await open({ kind: "kodak", name: first });
    if (result) setHeroPhoto(`kodak/${first}/thumb.jpg`, result.width, result.height, result.file.bytes);
  } else {
    setHeroPhoto(null, 0, 0, 0);
    $("note").textContent = "Open a photo to start.";
    $("note").hidden = false;
  }
}

start();
