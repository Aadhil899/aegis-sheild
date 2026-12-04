// Small DOM helpers shared by every view. No framework, no build step.
export function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

/** Plain-language reading of a face's local score (face detail versus the scene around it), so colour is never the only cue. */
export function faceCue(local) {
  if (local == null) return { level: "unclear", label: "Face found, no reading yet" };
  if (local > 0.25) return { level: "suspicious", label: "Face looks softer or differently textured than the scene" };
  if (local < -0.25) return { level: "consistent", label: "Face matches the scene" };
  return { level: "unclear", label: "Face reading is unclear" };
}

export const $ = (sel, root = document) => root.querySelector(sel);
export const fmt = (n, d = 2) => (n == null || Number.isNaN(n) ? "n/a" : Number(n).toFixed(d));
export const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
export function mmss(t) { t = Math.max(0, t); return `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`; }

let toastEl;
export function toast(msg, ms = 3800) {
  toastEl?.remove();
  toastEl = h("div", { class: "toast", role: "status" }, msg);
  document.body.append(toastEl);
  setTimeout(() => toastEl?.remove(), ms);
}

export function progress() {
  const bar = h("i"), msg = h("div", { class: "prog-msg" }, "Starting");
  const root = h("div", {}, h("div", { class: "progress", role: "progressbar", "aria-valuemin": 0, "aria-valuemax": 100 }, bar), msg);
  let t0 = 0;
  root.set = (p, m) => {
    bar.style.width = `${Math.round(clamp(p, 0, 1) * 100)}%`;
    if (p <= 0.03) t0 = performance.now();
    const el = (performance.now() - t0) / 1000;
    const eta = t0 && p > 0.12 && p < 0.99 ? ` · about ${Math.max(1, Math.round(el * (1 - p) / p))} s left` : "";
    if (m) msg.textContent = m + eta;
  };
  return root;
}

export function dropzone({ title, text, accept, onFile, label = "Choose a file", samples }) {
  const input = h("input", { type: "file", accept, class: "sr", "aria-label": label });
  const zone = h("div", { class: "drop", tabindex: 0, role: "button", "aria-label": label },
    h("h2", {}, title), h("p", {}, text), h("span", { class: "btn on-stage" }, label), input);
  const pick = () => input.click();
  zone.addEventListener("click", pick);
  zone.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
  input.addEventListener("change", () => input.files[0] && onFile(input.files[0]));
  zone.addEventListener("dragover", e => { e.preventDefault(); zone.classList.add("over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("over"));
  zone.addEventListener("drop", e => { e.preventDefault(); zone.classList.remove("over"); e.dataTransfer.files[0] && onFile(e.dataTransfer.files[0]); });
  zone.addEventListener("sample", e => onFile(e.detail));
  if (samples) sampleChips(samples).then(chips => chips && zone.append(chips));
  return zone;
}

/** One-click sample files from the server's samples folder (kind: "image" | "audio" | "video" | list of kinds). */
async function sampleChips(kind) {
  let list = [];
  try { list = await (await fetch("/api/samples")).json(); } catch { return null; }
  const kinds = [].concat(kind);
  list = list.filter(s => kinds.includes(s.kind));
  if (!list.length) return null;
  return h("div", { class: "samples", onclick: e => e.stopPropagation() }, h("span", {}, "Or try a sample:"),
    ...list.slice(0, 4).map(s => h("button", { type: "button", class: "chip", onclick: async e => {
      e.stopPropagation(); const btn = e.currentTarget;
      try { const r = await fetch(`/api/samples/${encodeURIComponent(s.name)}`); const b = await r.blob(); zone_file(b, s.name, btn); } catch { toast("Could not load that sample."); }
    } }, s.name)));
}
function zone_file(blob, name, btn) { btn.closest(".drop").dispatchEvent(new CustomEvent("sample", { detail: new File([blob], name, { type: blob.type }) })); }

export function segmented(options, value, onChange) {
  const root = h("div", { class: "seg", role: "group" });
  const render = () => root.replaceChildren(...options.map(([v, label]) =>
    h("button", { type: "button", "aria-pressed": String(v === value), onclick: () => { value = v; render(); onChange(v); } }, label)));
  render();
  return root;
}

export function check(label, hint, checked, onChange, disabled = false) {
  const input = h("input", { type: "checkbox", checked: checked || null, disabled: disabled || null });
  input.checked = !!checked;
  input.addEventListener("change", () => onChange(input.checked));
  return h("label", { class: "check" }, input, h("span", {}, h("b", {}, label), hint && h("small", {}, hint)));
}

export function slider({ label, min, max, step, value, fmtValue, hint, onInput }) {
  const out = h("span", { class: "num" }, fmtValue(value));
  const input = h("input", { type: "range", min, max, step, value, "aria-label": label });
  input.addEventListener("input", () => { out.textContent = fmtValue(+input.value); onInput(+input.value); });
  return h("div", { class: "field" }, h("div", { class: "lbl" }, h("span", {}, label), out), input, hint && h("div", { class: "hint" }, hint));
}

export function notice(kind, ...kids) { return h("div", { class: `note ${kind}`, role: kind === "bad" ? "alert" : "status" }, ...kids); }

export function downloadLink(url, name, text, cls = "btn shield") {
  return h("a", { class: cls, href: url, download: name }, text);
}

export const BAND = {
  clear: "No synthetic cues found", inconclusive: "Inconclusive", suspicious: "Suspicious", strong: "Strong cues of fakery",
  waiting: "Collecting evidence",
};
