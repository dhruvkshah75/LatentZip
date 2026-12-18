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

/** A row of radio buttons drawn as one control. Keyboard support comes from the browser. */
export function segmented(
  root: HTMLElement,
  name: string,
  options: { value: string; label: string; title?: string }[],
  selected: string,
  onChange: (value: string) => void,
) {
  const row = el("div", { class: "options" });
  for (const { value, label, title } of options) {
    const input = el("input", { type: "radio", name, value, checked: value === selected });
    input.addEventListener("change", () => onChange(value));
    row.append(el("label", { title: title ?? "" }, input, el("span", {}, label)));
  }
  root.append(row);
}

/** Select an option from code, without firing its change handler. */
export function select(name: string, value: string) {
  for (const i of document.querySelectorAll<HTMLInputElement>(`input[name="${name}"]`)) i.checked = i.value === value;
}
