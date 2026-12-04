import { h, $, toast } from "./ui.js";
import { api } from "./api.js";
// Views are loaded on demand, so the first paint only pays for the shell and the page the person opened.

const VIEWS = {
  protect: { title: "Protect", blurb: "Cloak a photo or voice before you post it", load: () => import("./protect.js").then(m => m.protectView) },
  scan: { title: "Scan", blurb: "Check a video for signs it was faked", load: () => import("./scan.js").then(m => m.scanView) },
  verify: { title: "Verify", blurb: "Check a file's signature and history", load: () => import("./verify.js").then(m => m.verifyView) },
  fingerprint: { title: "Fingerprint", blurb: "Register and compare original media", load: () => import("./fingerprint.js").then(m => m.fingerprintView) },
  evidence: { title: "Evidence Vault", blurb: "Preserve, verify and report evidence", load: () => import("./evidence.js").then(m => m.evidenceView) },
};

export const state = { caps: null, current: null, cleanup: null };

async function loadCaps() {
  try { state.caps = await api.get("/api/capabilities"); } catch { state.caps = null; }
  const ready = state.caps?.models.filter(m => m.ready).length ?? 0, total = state.caps?.models.length ?? 0;
  const required = state.caps?.models.filter(m => !m.optional) ?? [];
  const reqOk = required.every(m => m.ready);
  $("#engines-dot").className = "dot " + (!state.caps ? "bad" : reqOk && ready === total ? "ok" : reqOk ? "warn" : "bad");
  $("#engines-label").textContent = !state.caps ? "Server not reachable" : `${ready} of ${total} engines ready` + (state.caps.device ? `, ${state.caps.device}` : "");
  return state.caps;
}
export const refreshCaps = loadCaps;
export const modelReady = key => !!state.caps?.models.find(m => m.key === key)?.ready;

let routeSeq = 0, firstRoute = true;
async function route() {
  const seq = ++routeSeq;
  const key = (location.hash.slice(1) || "protect");
  const v = VIEWS[key] || VIEWS.protect;
  const id = VIEWS[key] ? key : "protect";
  state.cleanup?.(); state.cleanup = null;
  for (const a of document.querySelectorAll("#nav a")) a.toggleAttribute("aria-current", a.dataset.k === id), a.getAttribute("aria-current") === "" && a.setAttribute("aria-current", "page");
  const main = $("#main");
  const title = h("h1", { tabindex: "-1" }, v.title);
  const loading = h("p", { class: "muted", role: "status" }, `Loading ${v.title}…`);
  main.replaceChildren(h("header", { class: "view-head" }, title, h("p", {}, v.blurb + ".")), loading);
  document.title = `${v.title} · Aegis Shield`;
  let make;
  try { make = await v.load(); } catch { loading.textContent = `${v.title} could not be loaded. Reload the page to try again.`; return; }
  if (seq !== routeSeq) return;                       // the person already moved on
  loading.replaceWith(make({ state, modelReady, refreshCaps, openEngines, onLeave: fn => (state.cleanup = fn) }));
  if (!firstRoute) title.focus({ preventScroll: true });   // keyboard and screen-reader users land on the new page's heading
  firstRoute = false;
}

function buildNav() {
  $("#nav").replaceChildren(...Object.entries(VIEWS).map(([k, v]) =>
    h("a", { href: `#${k}`, "data-k": k }, h("b", {}, v.title), h("span", {}, v.blurb))));
}

// ---- engines dialog
const dlg = $("#engines");
async function openEngines() {
  await loadCaps();
  const body = $("#engines-body");
  const row = m => {
    const act = h("div", { class: "act" });
    if (m.ready) act.append(h("span", { class: "status-pill ok" }, "Ready"));
    else if (m.runtime_missing.length) act.append(h("span", { class: "small muted" }, `Needs pip install ${m.runtime_missing.join(", ")}`));
    else {
      const btn = h("button", { class: "btn quiet", onclick: async () => {
        btn.disabled = true;
        try {
          const j = await api.post(`/api/models/${m.key}/install`);
          await api.wait(j, t => { btn.textContent = `${Math.round(t.progress * 100)}%`; });
          toast(`${m.title} installed.`);
        } catch (e) { toast(e.message); }
        openEngines();
      } }, `Install (${m.size_mb} MB)`);
      act.append(btn);
    }
    return h("div", { class: "eng" }, h("b", {}, m.title, m.optional ? h("span", { class: "badge", style: { marginLeft: "8px" } }, "optional") : ""),
      h("small", {}, m.role + ". Licence: " + m.license + (m.note ? ". " + m.note : "")), act);
  };
  body.replaceChildren(
    h("p", { class: "muted", style: { margin: "12px 0 4px" } }, "Model weights are downloaded from their original publishers and checked against a pinned SHA-256. Nothing is bundled and nothing leaves this machine except those downloads."),
    ...(state.caps?.models || []).map(row));
  if (!dlg.open) dlg.showModal();
}
$("#engines-btn").addEventListener("click", openEngines);
$("#engines-close").addEventListener("click", () => dlg.close());

// ---- theme
const root = document.documentElement;
try { const t = localStorage.getItem("aegis-theme"); if (t) root.dataset.theme = t; } catch { /* storage blocked */ }
$("#theme-btn").addEventListener("click", () => {
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  try { localStorage.setItem("aegis-theme", root.dataset.theme); } catch { /* ignore */ }
});

buildNav();
window.addEventListener("hashchange", route);
loadCaps().then(route);

// ---- loading screen: shown only while the engines are still warming up
(async function boot() {
  const el = $("#boot"), list = $("#boot-steps"), rect = $("#boot-rect");
  let st; try { st = await api.get("/api/warmup"); } catch { return; }
  if (st.done) return;
  el.hidden = false;
  const finish = () => { el.classList.add("out"); setTimeout(() => { el.hidden = true; }, 500); loadCaps().then(route); };
  $("#boot-skip").addEventListener("click", () => { stopped = true; finish(); });
  let stopped = false;
  while (!stopped) {
    list.replaceChildren(...st.steps.map(s => h("li", { "data-s": s.state }, h("i"), s.label + (s.state === "skipped" ? " (not installed)" : s.state === "failed" ? " (failed)" : ""))));
    const done = st.steps.filter(s => s.state === "ready" || s.state === "skipped" || s.state === "failed").length;
    rect.setAttribute("y", String(32 - 32 * (done + 0.5 * st.steps.some(s => s.state === "loading")) / st.steps.length));
    if (st.done) { rect.setAttribute("y", "0"); await new Promise(r => setTimeout(r, 450)); if (!stopped) finish(); return; }
    await new Promise(r => setTimeout(r, 500));
    try { st = await api.get("/api/warmup"); } catch { return finish(); }
  }
})();
