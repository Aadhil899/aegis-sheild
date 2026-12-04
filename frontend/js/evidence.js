import { h, dropzone, notice, fmt, mmss } from "./ui.js";
import { api } from "./api.js";

function statusKind(status) {
  if (status === "INTACT") return "ok";
  if (status === "MODIFIED") return "bad";
  if (status === "UNAVAILABLE") return "none";
  return "warn";
}

function evidenceDashboard(onPreserve) {
  const root = h("div", { class: "ev-dashboard" });
  root.replaceChildren(h("p", { class: "muted" }, "Loading evidence statistics..."));
  api.get("/api/evidence").then(r => {
    const s = r.stats;
    root.replaceChildren(
      h("div", { class: "stats ev-stats" },
        h("div", {}, h("b", {}, s.total), h("span", {}, "Evidence records")),
        h("div", {}, h("b", {}, s.intact), h("span", {}, "Intact")),
        h("div", {}, h("b", {}, s.modified), h("span", {}, "Modified")),
        h("div", {}, h("b", {}, s.inconclusive), h("span", {}, "Unavailable / inconclusive")),
      h("div", { class: "panel" }, h("h2", {}, "Recent activity"),
        s.recent_activity?.length ? h("div", {}, ...s.recent_activity.map(e =>
          h("div", { class: "ev-event" },
            h("div", { class: "row", style: { justifyContent: "space-between" } },
              h("b", {}, e.event_type), h("span", { class: "small num" }, new Date(e.timestamp * 1000).toLocaleString())),
            h("p", { class: "small muted" }, e.description),
            h("p", { class: "small num" }, e.event_id)))) :
          h("p", { class: "muted" }, "No evidence activity yet.")),
      h("button", { class: "btn shield", onclick: onPreserve }, "Preserve evidence"));
  }).catch(e => root.replaceChildren(notice("bad", e.message)));
  return root;
}

function preserveView(loadHistory) {
  const stage = h("div", { class: "stage tall" });
  const side = h("div", { class: "stack" });
  let file = null;
  const description = h("textarea", { rows: 4, "aria-label": "Evidence description", placeholder: "Describe the submission. This text is stored exactly as supplied." });
  const scanId = h("input", { type: "text", "aria-label": "Scan ID", placeholder: "Optional completed scan ID" });
  const status = h("div", {});
  const dz = dropzone({
    title: "Preserve original media",
    text: "Submit a real image or video. The original bytes and SHA-256 are preserved locally.",
    accept: "image/*,video/*",
    label: "Choose media",
    onFile(f) {
      file = f;
      stage.replaceChildren(h("div", { class: "fp-preview" }, file.type.startsWith("image/")
        ? h("img", { src: URL.createObjectURL(f), alt: f.name })
        : h("video", { src: URL.createObjectURL(f), controls: true })),
        h("div", { class: "stage-tools" }, h("button", { class: "btn shield", onclick: preserve }, "Preserve evidence")));
      status.replaceChildren();
    },
  });
  async function preserve() {
    if (!file) return;
    status.replaceChildren(h("p", { class: "muted" }, "Preserving original bytes and generating the custody record..."));
    try {
      const r = await api.post("/api/evidence/preserve", { file, description: description.value, scan_id: scanId.value });
      const e = r.evidence;
      status.replaceChildren(notice("ok", h("b", {}, "Evidence preserved. "), `Evidence ID ${e.evidence_id}.`),
        h("dl", { class: "kv", style: { marginTop: "10px" } },
          h("dt", {}, "SHA-256"), h("dd", { class: "num small" }, e.sha256),
          h("dt", {}, "Media"), h("dd", {}, `${e.media_type}, ${e.file_size} bytes`)));
      await loadHistory();
    } catch (e) {
      status.replaceChildren(notice("bad", e.message));
    }
  }
  stage.replaceChildren(dz);
  side.replaceChildren(
    h("div", { class: "panel" }, h("h2", {}, "Evidence description"), description),
    h("div", { class: "panel" }, h("div", { class: "field" }, h("label", {}, "Associated detection scan"), scanId), status));
  return h("div", { class: "cols" }, h("div", { class: "stack" }, stage), side);
}

function downloadReport(evidenceId, kind) {
  const url = kind === "pdf"
    ? `/api/evidence/${encodeURIComponent(evidenceId)}/report`
    : `/api/evidence/${encodeURIComponent(evidenceId)}/report/json`;
  fetch(url).then(async r => {
    if (!r.ok) throw new Error("Could not generate the report.");
    if (kind === "pdf") {
      const a = h("a", { href: URL.createObjectURL(await r.blob()),
        download: `aegis_evidence_${evidenceId}.pdf` });
      document.body.append(a); a.click(); a.remove();
    } else {
      const report = await r.json();
      const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
      const a = h("a", { href: URL.createObjectURL(blob),
        download: `aegis_evidence_${evidenceId}.json` });
      document.body.append(a); a.click(); a.remove();
    }
  }).catch(e => alert(e.message));
}

function detailsPanel(evidenceId, onBack) {
  const root = h("div", { class: "panel" });
  const integrityStatus = h("span", { class: "status-pill" }, "UNAVAILABLE");
  root.replaceChildren(h("p", { class: "muted" }, "Loading evidence details..."));
  api.get(`/api/evidence/${encodeURIComponent(evidenceId)}`).then(r => {
    const e = r.evidence;
    const i = e.integrity;
    const m = e.meta || {};
    const detection = m.detection;
    const fp = m.fingerprint;
    const c2pa = m.c2pa;
    integrityStatus.className = `status-pill ${statusKind(i?.result)}`;
    integrityStatus.textContent = i?.result || "UNAVAILABLE";
    root.replaceChildren(
      h("div", { class: "row", style: { justifyContent: "space-between", marginBottom: "10px" } },
        h("h2", {}, "Evidence details"),
        integrityStatus),
      h("dl", { class: "kv" },
        h("dt", {}, "Evidence ID"), h("dd", { class: "num small" }, e.evidence_id),
        h("dt", {}, "Original name"), h("dd", {}, e.original_name),
        h("dt", {}, "Media"), h("dd", {}, `${e.media_type}, ${e.mime_type}`),
        h("dt", {}, "Size"), h("dd", {}, `${e.file_size} bytes`),
        h("dt", {}, "SHA-256"), h("dd", { class: "num small" }, e.sha256),
        h("dt", {}, "Registered"), h("dd", {}, new Date(e.created * 1000).toLocaleString()),
        h("dt", {}, "Description"), h("dd", {}, m.description || "NOT ANALYSED")),
      h("h3", { style: { marginTop: "14px" } }, "Integrity"),
      h("p", {}, i?.result || "UNAVAILABLE"),
      h("p", { class: "small muted" }, i?.limitations?.join(" ") || "No integrity limitations returned."),
      h("h3", { style: { marginTop: "14px" } }, "Detection"),
      detection ? h("dl", { class: "kv" },
        h("dt", {}, "Scan ID"), h("dd", {}, detection.scan_id || "UNAVAILABLE"),
        h("dt", {}, "Verdict"), h("dd", {}, detection.verdict?.band || "UNAVAILABLE"),
        h("dt", {}, "Fake probability"), h("dd", {}, detection.fake_probability == null ? "NOT ANALYSED" : fmt(detection.fake_probability, 3)),
        h("dt", {}, "Evidence quality"), h("dd", {}, detection.evidence_quality == null ? "NOT ANALYSED" : fmt(detection.evidence_quality, 3)),
        h("dt", {}, "Neural status"), h("dd", {}, detection.neural_inference_status || "NOT ANALYSED")) :
        h("p", { class: "muted" }, "NOT ANALYSED"),
      h("h3", { style: { marginTop: "14px" } }, "Fingerprint"),
      fp ? h("p", {}, fp.category || fp.status || "NOT ANALYSED") : h("p", { class: "muted" }, "NOT ANALYSED"),
      h("h3", { style: { marginTop: "14px" } }, "C2PA"),
      c2pa ? h("p", {}, c2pa.status || "UNAVAILABLE") : h("p", { class: "muted" }, "UNAVAILABLE"),
      h("h3", { style: { marginTop: "14px" } }, "Chain of custody"),
      h("div", {}, (e.timeline || []).map(ev => h("div", { class: "ev-event" },
        h("b", {}, ev.event_type),
        h("p", { class: "small" }, `${new Date(ev.timestamp * 1000).toLocaleString()} — ${ev.description}`),
        h("p", { class: "small num" }, ev.event_id))),
      h("div", { class: "row", style: { marginTop: "14px" } },
        h("button", { class: "btn quiet", onclick: onBack }, "Back"),
        h("button", { class: "btn quiet", onclick: async () => {
          try {
            const r = await api.get(`/api/evidence/${encodeURIComponent(e.evidence_id)}/integrity`);
            integrityStatus.className = `status-pill ${statusKind(r.integrity.result)}`;
            integrityStatus.textContent = r.integrity.result;
          } catch (err) { integrityStatus.className = "status-pill none"; integrityStatus.textContent = "UNAVAILABLE"; }
        } }, "Verify integrity"),
        h("button", { class: "btn shield", onclick: () => downloadReport(e.evidence_id, "pdf") }, "Download PDF"),
        h("button", { class: "btn quiet", onclick: () => downloadReport(e.evidence_id, "json") }, "Export JSON")));
  }).catch(e => root.replaceChildren(notice("bad", e.message)));
  return root;
}

function historyView(openDetails) {
  const root = h("div", { class: "panel" });
  root.replaceChildren(h("p", { class: "muted" }, "Loading evidence history..."));
  api.get("/api/evidence").then(r => {
    root.replaceChildren(h("h2", {}, "Evidence history"),
      r.records.length ? h("div", { class: "ev-history" }, ...r.records.map(e => {
        const integrity = e.meta.integrity?.result;
        return h("div", { class: "ev-record" },
          h("div", { class: "row", style: { justifyContent: "space-between" } },
            h("b", {}, e.original_name),
            h("span", { class: `status-pill ${statusKind(integrity)}` }, integrity || "UNAVAILABLE")),
          h("p", { class: "small num" }, e.evidence_id),
          h("p", { class: "small muted" }, `${e.media_type}, ${new Date(e.created * 1000).toLocaleString()}`),
          h("button", { class: "btn quiet", onclick: () => openDetails(e.evidence_id) }, "View details"));
      })) : h("p", { class: "muted" }, "No preserved evidence yet."));
  }).catch(e => root.replaceChildren(notice("bad", e.message)));
  return root;
}

export function evidenceView() {
  const tabs = h("div", { class: "seg" });
  const body = h("div", {});
  let active = "dashboard";
  let historyRoot = null;

  const render = () => {
    tabs.replaceChildren(
      h("button", { type: "button", "aria-pressed": String(active === "dashboard"), onclick: () => { active = "dashboard"; render(); } }, "Dashboard"),
      h("button", { type: "button", "aria-pressed": String(active === "preserve"), onclick: () => { active = "preserve"; render(); } }, "Preserve"),
      h("button", { type: "button", "aria-pressed": String(active === "history"), onclick: () => { active = "history"; render(); } }, "History"));
    if (active === "dashboard") body.replaceChildren(evidenceDashboard(() => { active = "preserve"; render(); }));
    else if (active === "preserve") body.replaceChildren(preserveView(() => { historyRoot = historyView(() => {}); }));
    else body.replaceChildren(historyView(id => { body.replaceChildren(detailsPanel(id, () => { active = "history"; render(); })); }));
  };
  render();
  return h("div", { class: "stack" }, tabs, body);
}
