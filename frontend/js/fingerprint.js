import { h, dropzone, notice, fmt } from "./ui.js";
import { api } from "./api.js";

function mediaPreview(file) {
  if (!file) return null;
  const url = URL.createObjectURL(file);
  if (file.type.startsWith("image/")) return h("img", { src: url, alt: file.name, style: { maxHeight: "420px" } });
  if (file.type.startsWith("video/")) return h("video", { src: url, controls: true, style: { maxHeight: "420px", width: "100%" } });
  return h("p", { class: "small muted" }, file.name);
}

function comparisonPanel(r) {
  const c = r.comparison;
  const u = c.uploaded_media;
  const kind = c.category === "EXACT MATCH" ? "ok" : c.category === "NO MATCH FOUND" ? "none" : c.category === "INCONCLUSIVE" ? "warn" : "warn";
  return h("div", { class: "panel" },
    h("div", { class: "row", style: { justifyContent: "space-between", marginBottom: "10px" } },
      h("h2", {}, "Comparison result"),
      h("span", { class: `status-pill ${kind}` }, c.category)),
    h("dl", { class: "kv" },
      h("dt", {}, "Uploaded"), h("dd", {}, u.filename),
      h("dt", {}, "Media type"), h("dd", {}, u.kind),
      h("dt", {}, "SHA-256"), h("dd", { class: "num small" }, u.sha256),
      h("dt", {}, "Exact byte match"), h("dd", {}, c.exact_sha256 ? "Yes" : "No"),
      h("dt", {}, "Perceptual distance"), h("dd", {}, c.perceptual_distance == null ? "Not available" : `${c.perceptual_distance} of 64 bits`),
      h("dt", {}, "Similarity"), h("dd", {}, c.similarity == null ? "Not available" : fmt(c.similarity, 3)),
      h("dt", {}, "Reference ID"), h("dd", { class: "num small" }, c.reference_registration_id || "None"),
      h("dt", {}, "Comparison method"), h("dd", {}, c.method)),
    u.kind === "video" ? h("dl", { class: "kv", style: { marginTop: "10px" } },
      h("dt", {}, "Frames examined"), h("dd", {}, c.frames_examined),
      h("dt", {}, "Matching frames"), h("dd", {}, c.matching_frame_count),
      h("dt", {}, "Sustained sequence"), h("dd", {}, c.sustained_sequence_frames == null ? "Not measured" : c.sustained_sequence_frames),
      h("dt", {}, "Video duration"), h("dd", {}, u.video ? `${fmt(u.video.duration, 2)} s` : "Unavailable")) : null,
    c.matching_frames?.length ? h("div", { style: { marginTop: "10px" } },
      h("h3", {}, "Matching frame timestamps"),
      h("div", { class: "fp-matches" }, ...c.matching_frames.slice(0, 20).map(m =>
        h("span", { class: "badge" }, `${fmt(m.uploaded_timestamp, 2)} s \u2192 ${fmt(m.reference_timestamp, 2)} s, ${m.distance}/64 bits`)))) : null,
    h("h3", { style: { marginTop: "14px" } }, "Evidence limitations"),
    h("ul", { class: "reasons" }, ...(c.limitations || []).map(x => h("li", {}, x))),
    h("p", { class: "small muted", style: { marginTop: "10px" } },
      "This is visual/file similarity evidence only. It does not prove authenticity, authorship, or distribution."));
}

function registerPanel(loadHistory) {
  const stage = h("div", { class: "stage tall" });
  const side = h("div", { class: "stack" });
  let file = null;
  const title = h("input", { type: "text", placeholder: "Optional title", "aria-label": "Registration title" });
  const creator = h("input", { type: "text", placeholder: "Optional creator", "aria-label": "Creator" });
  const result = h("div", {});
  const dz = dropzone({
    title: "Register original media", text: "JPG, PNG, WebP, MP4, MOV or WebM, up to 600 MB.",
    accept: "image/*,video/*", label: "Choose media",
    onFile(f) {
      file = f;
      stage.replaceChildren(h("div", { class: "fp-preview" }, mediaPreview(f)),
        h("div", { class: "stage-tools" }, h("button", { class: "btn shield", onclick: register }, "Register fingerprint")));
      result.replaceChildren();
    },
  });
  async function register() {
    if (!file) return;
    result.replaceChildren(h("p", { class: "muted" }, "Generating cryptographic and perceptual fingerprints..."));
    try {
      const r = await api.post("/api/fingerprint/register", { file, title: title.value, creator: creator.value });
      const x = r.registered;
      result.replaceChildren(notice(x.duplicate ? "warn" : "ok",
        h("b", {}, x.duplicate ? "Already registered. " : "Registered. "),
        `Registration ID ${x.registration_id}. SHA-256 ${x.sha256}.`),
      h("dl", { class: "kv", style: { marginTop: "10px" } },
        h("dt", {}, "Media type"), h("dd", {}, x.kind),
        h("dt", {}, "Perceptual fingerprint"), h("dd", { class: "num small" }, x.meta.perceptual_hash || "Video frame hashes"),
        h("dt", {}, "Frames examined"), h("dd", {}, x.meta.video_info?.frames_examined ?? "Not applicable")));
      await loadHistory();
    } catch (e) {
      result.replaceChildren(notice("bad", e.message));
    }
  }
  stage.replaceChildren(dz);
  side.replaceChildren(
    h("div", { class: "panel" }, h("h2", {}, "Registration details"),
      h("div", { class: "field" }, h("label", { for: "fp-title" }, "Title"), title),
      h("div", { class: "field" }, h("label", { for: "fp-creator" }, "Creator"), creator)),
    h("div", { class: "panel" }, h("h2", {}, "Status"), result));
  return h("div", { class: "cols" }, h("div", { class: "stack" }, stage), side);
}

function inspectPanel() {
  const stage = h("div", { class: "stage tall" });
  const side = h("div", { class: "stack" });
  const status = h("div", {});
  const dz = dropzone({
    title: "Inspect uploaded media", text: "Compare actual file bytes and perceptual frame fingerprints against registered media.",
    accept: "image/*,video/*", label: "Choose media",
    async onFile(file) {
      stage.replaceChildren(h("div", { class: "fp-preview" }, mediaPreview(file)));
      status.replaceChildren(h("p", { class: "muted" }, "Comparing media..."));
      try {
        const r = await api.post("/api/fingerprint/inspect", { file });
        status.replaceChildren(comparisonPanel(r));
      } catch (e) {
        status.replaceChildren(notice("bad", e.message));
      }
    },
  });
  stage.replaceChildren(dz);
  side.replaceChildren(h("div", { class: "panel" }, h("h2", {}, "Comparison"), status));
  return h("div", { class: "cols" }, h("div", { class: "stack" }, stage), side);
}

export function fingerprintView() {
  const root = h("div", { class: "stack" });
  const tabs = h("div", { class: "seg" });
  const body = h("div", {});
  let active = "register";

  async function history() {
    try {
      const r = await api.get("/api/fingerprint/records");
      const panel = h("div", { class: "panel" }, h("h2", {}, "Registration history"),
        r.records.length ? h("div", { class: "fp-history" }, ...r.records.map(x =>
          h("div", { class: "fp-record" },
            h("div", {}, h("b", {}, x.title), h("span", { class: "badge", style: { marginLeft: "8px" } }, x.kind)),
            h("p", { class: "small num" }, x.registration_id),
            h("p", { class: "small muted" }, `${new Date(x.created * 1000).toLocaleString()}, ${x.original_name}`),
            h("button", { class: "btn quiet", onclick: async e => {
              e.currentTarget.disabled = true;
              try {
                const d = await api.get(`/api/fingerprint/records/${encodeURIComponent(x.registration_id)}`);
                bodyHistory.replaceChildren(h("div", { class: "panel" }, h("h2", {}, d.record.title),
                  h("dl", { class: "kv" },
                    h("dt", {}, "Registration ID"), h("dd", { class: "num small" }, d.record.registration_id),
                    h("dt", {}, "Media type"), h("dd", {}, d.record.kind),
                    h("dt", {}, "SHA-256"), h("dd", { class: "num small" }, d.record.sha256),
                    h("dt", {}, "Registered"), h("dd", {}, new Date(d.record.created * 1000).toLocaleString()),
                    h("dt", {}, "Original name"), h("dd", {}, d.record.original_name)),
                  h("button", { class: "btn quiet", style: { marginTop: "12px" }, onclick: history }, "Back to history"),
                  h("button", { class: "btn shield", style: { marginLeft: "8px", marginTop: "12px" }, onclick: () => { active = "inspect"; render(); } }, "Inspect another copy"),
                  h("button", { class: "btn bad", style: { marginLeft: "8px", marginTop: "12px" }, onclick: async () => {
                    if (!confirm("Delete this fingerprint registration?")) return;
                    try {
                      const response = await fetch(`/api/fingerprint/records/${encodeURIComponent(x.registration_id)}`, { method: "DELETE" });
                      if (!response.ok) throw new Error("Could not delete this registration.");
                      await history();
                    } catch (e) {
                      bodyHistory.replaceChildren(notice("bad", e.message));
                    }
                  } }, "Delete")));
              } catch (e) {
                bodyHistory.replaceChildren(notice("bad", e.message));
              }
            } }, "View details"))) : h("p", { class: "muted" }, "No media registered yet."));
      bodyHistory.replaceChildren(panel);
    } catch (e) {
      bodyHistory.replaceChildren(notice("bad", e.message));
    }
  }
  const bodyHistory = h("div", {});

  const render = () => {
    tabs.replaceChildren(
      h("button", { type: "button", "aria-pressed": String(active === "register"), onclick: () => { active = "register"; render(); } }, "Register media"),
      h("button", { type: "button", "aria-pressed": String(active === "inspect"), onclick: () => { active = "inspect"; render(); } }, "Inspect media"),
      h("button", { type: "button", "aria-pressed": String(active === "history"), onclick: () => { active = "history"; render(); } }, "History"));
    if (active === "register") body.replaceChildren(registerPanel(history));
    else if (active === "inspect") body.replaceChildren(inspectPanel());
    else { body.replaceChildren(bodyHistory); history(); }
  };
  render();
  return h("div", { class: "stack" }, tabs, body);
}
