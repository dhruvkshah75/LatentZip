import "@fontsource-variable/archivo/wdth.css";
import "./style.css";

import { markPhoto, setCurves } from "./chart";
import { explain, repaint } from "./inside";
import type { Info, RateDistortion, Result, Rival, Stats } from "./types";
import { $, el, RIVAL_NAMES, segmented, select, size } from "./util";
import { setZoom, show } from "./viewer";

type Source = { kind: "kodak"; name: string } | { kind: "photo"; file: File } | { kind: "lz"; file: File };

let info: Info;
let source: Source;
let result: Result | null = null;
let quality = 2; // at 1, JPEG often cannot go as small as LatentZip, so the sizes would not match
let rival: Rival = "jpeg";
let request = 0; // answers to older requests are dropped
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

async function render() {
  const r = result!;
  await show(r, rival);
  const isLz = source.kind === "lz";
  for (const id of ["quality", "rival"]) ($(id) as HTMLFieldSetElement).disabled = isLz;
  if (isLz) select("quality", String(r.quality));

  const side = (name: string, s: Stats, about: string) => {
    const list = el("dl");
    const add = (label: string, value: string) => list.append(el("div", {}, el("dt", {}, label), el("dd", {}, value)));
    add("File size", `${s.bytes.toLocaleString("en")} bytes`);
    add("Bits per pixel", s.bpp.toFixed(3));
    if (s.psnr !== undefined) add("PSNR", s.psnr === null ? "exact copy" : `${s.psnr.toFixed(2)} dB`);
    if (s.ms_ssim !== undefined) add("MS-SSIM", s.ms_ssim === null ? "photo too small" : s.ms_ssim.toFixed(4));
    add("Smaller than PNG", `${(r.png_bytes / s.bytes).toFixed(0)} times`);
    return el("div", { class: `side ${name.toLowerCase()}` }, el("h3", {}, name), el("p", {}, about), list);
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
  explain(r);
  markPhoto(r);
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
  select("film", source?.kind === "kodak" ? source.name : "");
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

  for (const [i, name] of info.images.entries()) {
    const input = el("input", { type: "radio", name: "film", value: name });
    input.addEventListener("change", () => open({ kind: "kodak", name }));
    const frame = el("label", {}, input, el("img", { src: `kodak/${name}/thumb.jpg`, alt: `Kodak photo ${i + 1}` }),
      el("span", {}, String(i + 1)));
    $("film").append(frame);
  }
  $("film").hidden = !info.images.length;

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
  const label = () => (button.textContent = document.documentElement.dataset.theme === "dark" ? "Light theme" : "Dark theme");
  button.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("theme", next);
    label();
    repaint();
  });
  label();
}

async function start() {
  buildTheme();
  try {
    const [i, rd] = await Promise.all([getJson<Info>("info.json"), getJson<RateDistortion>("rd.json")]);
    info = i;
    const fewer = (name: "JPEG" | "WebP") => `${Math.round(-rd.bd_rate[name].psnr)}% fewer bits than ${name}`;
    $("headline").textContent = `For the same pixel accuracy it needs ${fewer("JPEG")} and ${fewer("WebP").replace(" bits", "")}, on average over 24 test photos. Drag the divider to compare files of the same size.`;
    setCurves(rd);
  } catch (e) {
    $("alert").textContent = (e as Error).message;
    $("alert").hidden = false;
    return;
  }
  document.documentElement.classList.toggle("live", info.live);
  buildControls();
  if (info.live) buildDrop();
  // parrots: fine feathers and flat background in one photo
  const first = info.images.includes("kodim23") ? "kodim23" : info.images[0];
  if (first) {
    select("film", first);
    open({ kind: "kodak", name: first });
    const film = $("film");
    const frame = film.querySelector<HTMLInputElement>("input:checked")!.parentElement!;
    // the frames have no width until their thumbnails arrive
    Promise.allSettled([...film.querySelectorAll("img")].map((img) => img.decode())).then(() => {
      film.scrollLeft = frame.offsetLeft - (film.clientWidth - frame.clientWidth) / 2;
    });
  } else {
    $("note").textContent = "Open a photo to start.";
    $("note").hidden = false;
  }
}

start();
