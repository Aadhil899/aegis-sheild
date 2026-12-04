import { h, dropzone, notice, fmt } from "./ui.js";
import { api } from "./api.js";

const STATUS = {
  valid_trusted: ["ok", "Valid and trusted"], valid_untrusted: ["warn", "Valid, signer not on a trust list"],
  tampered: ["bad", "Changed after signing"], invalid: ["bad", "Signature failed"], none: ["none", "No credentials"], unreadable: ["none", "Could not read"],
};
const ACTION = { "c2pa.created": "Created", "c2pa.edited": "Edited", "c2pa.opened": "Opened", "c2pa.placed": "Placed" };

function credentialPanel(r) {
  const c = r.credential, [kind, label] = STATUS[c.status] || ["none", c.status];
  return h("div", { class: "panel" },
    h("div", { class: "row", style: { justifyContent: "space-between", marginBottom: "10px" } }, h("h2", { style: { margin: 0 } }, "Content Credentials"), h("span", { class: `status-pill ${kind}` }, label)),
    h("p", { class: "sub" }, r.meaning),
    c.present ? h("dl", { class: "kv" },
      h("dt", {}, "Signed by"), h("dd", {}, c.signer || "unknown"),
      h("dt", {}, "Signed at"), h("dd", {}, c.signed_at || "not recorded"),
      h("dt", {}, "Algorithm"), h("dd", {}, c.algorithm || "n/a"),
      h("dt", {}, "Made with"), h("dd", {}, c.generator || "n/a"),
      h("dt", {}, "History"), h("dd", {}, c.actions.length ? c.actions.map(a => ACTION[a.action] || a.action).join(", then ") : "none recorded"),
      h("dt", {}, "Protection"), h("dd", {}, c.protection ? `${c.protection.summary}. ${c.protection.method || ""}` : "none recorded"),
      h("dt", {}, "Checks"), h("dd", { class: "small" }, c.validation_codes.length ? c.validation_codes.join(", ") : "All passed"),
      h("dt", {}, "SHA-256"), h("dd", { class: "num small" }, r.sha256.slice(0, 40) + "…")) : null);
}

function registryPanel(r) {
  const rows = [];
  if (r.registry_exact) rows.push(h("p", {}, h("b", {}, "Exact match. "), `This file is "${r.registry_exact.title}", which you protected on ${new Date(r.registry_exact.created * 1000).toLocaleString()}.`));
  for (const s of r.registry_similar) rows.push(h("p", {}, h("b", {}, "Face match. "), `The face closely matches "${s.title}" (distance ${s.distance} of 64). This can be a re-uploaded or re-encoded copy.`));
  if (!rows.length) rows.push(h("p", { class: "muted" }, "No match in your local registry."));
  return h("div", { class: "panel" }, h("h2", {}, "Your registry"), h("p", { class: "sub" }, "Credentials are stripped by screenshots and re-encoding. The registry recognises a photo you protected by its content instead."), ...rows);
}

function fingerprintPanel(r) {
  const c = r.fingerprint_comparison;
  if (!c) return null;
  return h("div", { class: "panel" }, h("h2", {}, "Forensic Fingerprint"),
    h("div", { class: "row", style: { justifyContent: "space-between", marginBottom: "8px" } },
      h("span", { class: "status-pill warn" }, c.category),
      h("span", { class: "small num" }, c.reference_registration_id || "No reference match")),
    h("dl", { class: "kv" },
      h("dt", {}, "Exact SHA-256"), h("dd", {}, c.exact_sha256 ? "Yes" : "No"),
      h("dt", {}, "Perceptual distance"), h("dd", {}, c.perceptual_distance == null ? "Unavailable" : `${c.perceptual_distance} of 64`),
      h("dt", {}, "Method"), h("dd", {}, c.method)),
    h("p", { class: "small muted", style: { marginTop: "8px" } },
      "Fingerprints indicate file or visual similarity only and do not prove authenticity or authorship."));
}

function evidencePanel() {
  const out = h("div", {});
  const input = h("input", { type: "file", accept: ".zip", class: "sr", "aria-label": "Choose an evidence bundle" });
  input.addEventListener("change", async () => {
    if (!input.files[0]) return;
    out.replaceChildren(h("p", { class: "muted" }, "Checking…"));
    try {
      const r = await api.post("/api/evidence/verify", { file: input.files[0] });
      out.replaceChildren(notice(r.ok ? "ok" : "bad", h("b", {}, r.ok ? "Intact. " : "Not intact. "), r.reason),
        r.ok ? h("dl", { class: "kv", style: { marginTop: "10px" } }, h("dt", {}, "Created"), h("dd", {}, r.created), h("dt", {}, "Media"), h("dd", {}, r.media_name || "live session"),
          h("dt", {}, "Signed on"), h("dd", {}, r.signed_by_this_machine ? "this computer" : "another computer (key " + r.public_key.slice(0, 12) + "…)")) : h("p", { class: "small", style: { marginTop: "8px" } }, [...(r.changed || []).map(c => `Changed: ${c}. `), ...(r.missing || []).map(c => `Missing: ${c}. `), ...(r.unexpected || []).map(c => `Unexpected: ${c}. `)]));
    } catch (e) { out.replaceChildren(notice("bad", e.message)); }
  });
  return h("div", { class: "panel" }, h("h2", {}, "Evidence bundles"), h("p", { class: "sub" }, "A bundle exported from Scan or from the browser extension is signed. Drop one here to confirm that nothing in it was altered after export."),
    h("button", { class: "btn quiet", onclick: () => input.click() }, "Choose a bundle"), input, h("div", { style: { marginTop: "12px" } }, out));
}

export function verifyView(ctx) {
  const stage = h("div", { class: "stage tall" });
  const below = h("div", { class: "stack" });
  const side = h("div", { class: "stack" });
  const idle = () => stage.replaceChildren(dropzone({ title: "Drop a file to check", text: "A photo, voice clip or video. This reads its Content Credentials and looks for it in your registry.", accept: "image/*,audio/*,video/*", label: "Choose a file", onFile: run }));
  async function run(file) {
    stage.replaceChildren(h("p", {}, "Checking " + file.name + "…")); below.replaceChildren();
    try {
      const r = await api.post("/api/verify", { file });
      const url = URL.createObjectURL(file), isImg = file.type.startsWith("image/"), isAud = file.type.startsWith("audio/");
      stage.replaceChildren(isImg ? h("img", { src: url, alt: file.name, style: { maxHeight: "520px" } }) : isAud ? h("audio", { controls: true, src: url }) : h("video", { controls: true, src: url, style: { maxHeight: "480px" } }),
        h("div", { class: "stage-tools" }, h("button", { class: "btn on-stage", onclick: idle }, "Check another file")));
      below.replaceChildren(credentialPanel(r), registryPanel(r), fingerprintPanel(r));
    } catch (e) { stage.replaceChildren(notice("bad", e.message), h("div", { class: "stage-tools" }, h("button", { class: "btn on-stage", onclick: idle }, "Try again"))); }
  }
  async function history() {
    try {
      const { assets } = await api.get("/api/registry");
      side.replaceChildren(h("div", { class: "panel" }, h("h2", {}, "Assets you protected"),
        assets.length ? h("div", {}, assets.slice(0, 12).map(a => h("div", { class: "cue" }, h("div", { class: "cue-top" }, h("b", {}, a.title), h("span", { class: "badge" }, a.kind)), h("p", {}, `${new Date(a.created * 1000).toLocaleString()}, signed as ${a.creator}`))))
                      : h("p", { class: "muted" }, "Nothing yet. Files you protect appear here.")));
    } catch { side.replaceChildren(); }
    side.append(evidencePanel());
  }
  idle(); history();
  return h("div", { class: "cols" }, h("div", { class: "stack" }, stage, below), side);
}
