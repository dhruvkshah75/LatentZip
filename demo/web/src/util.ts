import { animate } from "animejs";

export const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

/** Make an element. Text always goes in as text, never as HTML. */
export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: Partial<Omit<HTMLElementTagNameMap[K], "style">> & { class?: string } = {},
  ...children: (Node | string)[]
): HTMLElementTagNameMap[K] {
  const { class: className, ...rest } = props;
  const node = Object.assign(document.createElement(tag), rest);
  if (className) node.className = className;
  node.append(...children);
  return node;
}

export function size(bytes: number): string {
  if (bytes < 1000) return `${bytes} bytes`;
  return bytes < 1e6 ? `${(bytes / 1000).toFixed(1)} KB` : `${(bytes / 1e6).toFixed(2)} MB`;
}

export const milliseconds = (ms: number) => (ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`);

export const RIVAL_NAMES = { jpeg: "JPEG", webp: "WebP" } as const;

/** A row of radio buttons drawn as one control, with a marker that slides to the chosen one.
 *  Keyboard support comes from the browser. */
export function segmented(
  root: HTMLElement,
  name: string,
  options: { value: string; label: string; title?: string }[],
  selected: string,
  onChange: (value: string) => void,
) {
  const thumb = el("span", { class: "thumb" });
  thumb.setAttribute("aria-hidden", "true");
  const row = el("div", { class: "options" }, thumb);
  for (const { value, label, title } of options) {
    const input = el("input", { type: "radio", name, value, checked: value === selected });
    input.addEventListener("change", () => {
      slide(row);
      onChange(value);
    });
    row.append(el("label", { title: title ?? "" }, input, el("span", {}, label)));
  }
  root.append(row);
  new ResizeObserver(() => slide(row, false)).observe(row);
}

/** Move a segmented control's marker to its chosen option. */
function slide(row: HTMLElement, smooth = true) {
  const thumb = row.querySelector<HTMLElement>(".thumb")!;
  const chosen = row.querySelector("input:checked")?.parentElement;
  thumb.hidden = !chosen;
  if (!chosen) return;
  const to = { x: chosen.offsetLeft, width: chosen.offsetWidth };
  if (!smooth || !thumb.style.width || matchMedia("(prefers-reduced-motion: reduce)").matches) {
    thumb.style.transform = `translateX(${to.x}px)`;
    thumb.style.width = `${to.width}px`;
    return;
  }
  animate(thumb, { translateX: to.x, width: to.width, duration: 420, ease: "outBack(1.3)" });
}

/** Select an option from code, without firing its change handler. */
export function select(name: string, value: string) {
  for (const i of document.querySelectorAll<HTMLInputElement>(`input[name="${name}"]`)) i.checked = i.value === value;
  const row = document.querySelector<HTMLInputElement>(`input[name="${name}"]`)?.closest<HTMLElement>(".options");
  if (row) slide(row);
}
