import { h, fmt, progress, dropzone, segmented, check, slider, notice, downloadLink, toast, clamp } from "./ui.js";
import { api } from "./api.js";

const ENCODER_NAMES = { arcface: "ArcFace", facenet: "FaceNet", sface: "SFace", ge2e: "GE2E", ecapa: "ECAPA-TDNN" };

/** Two small bars (original grey, protected teal) with the numbers. 1.0 = the model is certain it is you. */
function simCell(u, p) {
  if (u == null && p == null) return h("span", { class: "muted small" }, "face not found");
  const bar = (v, cls) => h("div", { class: `bar-h ${cls}` }, h("i", { style: { width: `${clamp(v, 0, 1) * 100}%` } }));
  return h("div", { class: "pair" },
    h("span", { class: "num small muted" }, fmt(u)),
    h("div", { class: "bars" }, bar(u ?? 0, ""), bar(p ?? 0, "p")),
    h("b", { class: "num" }, fmt(p)));
}

function measurementTable(ev, title, intro) {
  const encs = ev.encoders;
  const rows = ev.rows.filter(r => !r.error);
  let low = 0, total = 0;
  for (const r of rows) for (const e of encs) { const v = r.protected?.[e.key]; if (v != null) { total++; if (v < 0.4) low++; } }
  return h("div", { class: "panel" },
    h("h2", {}, title), h("p", { class: "sub" }, intro),
    h("div", { style: { overflowX: "auto" } },
      h("table", { class: "meas" },
        h("thead", {}, h("tr", {}, h("th", {}, "After"), ...encs.map(e => h("th", {}, ENCODER_NAMES[e.key] || e.key, " ",
          h("span", { class: "badge " + (e.role === "attacked" ? "t" : "") }, e.role === "attacked" ? "targeted" : "held-out"))))),
        h("tbody", {}, rows.map(r => h("tr", {}, h("td", {}, r.condition),
          ...encs.map(e => h("td", { class: "c" }, simCell(r.unprotected?.[e.key], r.protected?.[e.key])))))))),
    h("p", { class: "small muted", style: { marginTop: "10px" } },
      `Grey: your original. Teal: the protected file. Lower teal is better. Held-out models were not used to make the cloak, so they show how far it carries to tools it never saw. ${low} of ${total} readings fell below 0.40.`));
}

/** Before/after slider with an option to view the hidden layer. */
function compare(beforeUrl, afterUrl, diffUrl) {
  let showDiff = false, pos = 0.5;
  const imgBefore = h("img", { alt: "Original photo", src: beforeUrl, draggable: "false" });
  const imgAfter = h("img", { alt: "Protected photo", src: afterUrl, draggable: "false" });
  const top = h("div", { class: "top" }, imgBefore);
  const bar = h("div", { class: "bar" }, h("i"));
  const tagL = h("span", { class: "tag l" }, "Original"), tagR = h("span", { class: "tag r" }, "Protected");
  const box = h("div", { class: "compare", tabindex: 0, role: "slider", "aria-label": "Compare original and protected", "aria-valuemin": 0, "aria-valuemax": 100, "aria-valuenow": 50 }, imgAfter, top, bar, tagL, tagR);
  const apply = () => {
    top.style.width = `${pos * 100}%`; bar.style.left = `${pos * 100}%`; box.setAttribute("aria-valuenow", Math.round(pos * 100));
    imgBefore.style.width = `${box.clientWidth}px`; imgBefore.style.height = `${box.clientHeight}px`;
  };
  const move = e => { const r = box.getBoundingClientRect(); pos = clamp((e.clientX - r.left) / r.width, 0, 1); apply(); };
  box.addEventListener("pointerdown", e => { box.setPointerCapture(e.pointerId); move(e); box.onpointermove = move; });
  box.addEventListener("pointerup", () => { box.onpointermove = null; });
  box.addEventListener("keydown", e => { if (e.key === "ArrowLeft") pos = clamp(pos - 0.04, 0, 1); else if (e.key === "ArrowRight") pos = clamp(pos + 0.04, 0, 1); else return; e.preventDefault(); apply(); });
  imgAfter.addEventListener("load", apply); new ResizeObserver(apply).observe(box);
  const btn = h("button", { class: "btn on-stage", onclick: () => {
    showDiff = !showDiff; imgAfter.src = showDiff ? diffUrl : afterUrl; tagR.textContent = showDiff ? "Hidden layer, amplified 12 times" : "Protected";
    btn.textContent = showDiff ? "Show the photo" : "Show the hidden layer";
  } }, "Show the hidden layer");
  return h("div", { style: { display: "flex", flexDirection: "column", alignItems: "center", width: "100%" } }, box, h("div", { class: "stage-tools" }, btn));
}

// =============================================================== PHOTO
function photoPane(ctx) {
  const S = { file: null, url: null, strength: 8, effort: 30, ensemble: false, fmt: "png", sign: true, creator: "", title: "", noTrain: true, job: null };
  const stage = h("div", { class: "stage tall" });
  const below = h("div", { class: "stack" });
  const inst = h("div", { class: "inst" });

  const showDrop = () => stage.replaceChildren(dropzone({
    title: "Drop a photo of yourself", text: "A clear face at least 48 px wide. JPG, PNG or WebP. The photo is processed on this computer.",
    accept: "image/*", label: "Choose a photo", samples: "image", onFile: f => { S.file = f; S.url = URL.createObjectURL(f); S.job = null; below.replaceChildren(); showPreview(); renderInst(); },
  }));
  const showPreview = () => stage.replaceChildren(h("img", { src: S.url, alt: "Your photo", style: { maxHeight: "560px" } }));

  function renderInst() {
    const ready = ctx.modelReady("scrfd") && ctx.modelReady("arcface");
    const prog = progress(); prog.hidden = true;
    const go = h("button", { class: "btn shield block", disabled: !S.file || !ready || null }, "Protect photo");
    const out = h("div", {});
    const effortHint = h("div", { class: "hint" });
    const setEffortHint = () => { effortHint.textContent = `About ${Math.round(S.effort * (S.ensemble ? 3 : 1.4))} seconds per face on a CPU; much faster on a GPU.`; };
    setEffortHint();
    go.addEventListener("click", async () => {
      go.disabled = true; prog.hidden = false; out.replaceChildren(); below.replaceChildren();
      try {
        const j = await api.post("/api/shield/image", { file: S.file, strength: S.strength, steps: S.effort, ensemble: S.ensemble, fmt: S.fmt, sign: S.sign, creator: S.creator, title: S.title, do_not_train: S.noTrain });
        const done = await api.wait(j, t => prog.set(t.progress, t.message));
        S.job = done; prog.hidden = true; showResult(done, out);
      } catch (e) {
        prog.hidden = true; out.replaceChildren(notice("bad", e.message));
      }
      go.disabled = false;
    });
    inst.replaceChildren(
      h("section", {}, h("h2", {}, "Your photo"),
        S.file ? h("div", { class: "row" }, h("span", { class: "small muted" }, S.file.name), h("button", { class: "btn quiet", onclick: () => { S.file = null; S.job = null; below.replaceChildren(); showDrop(); renderInst(); } }, "Change photo"))
               : h("p", { class: "muted" }, "Choose a photo to get started.")),
      h("section", {}, h("h2", {}, "Protection"),
        slider({ label: "Strength", min: 3, max: 14, step: 1, value: S.strength, fmtValue: v => String(v), hint: "Stronger blocks more tools, but may show as faint texture on skin.", onInput: v => { S.strength = v; } }),
        h("div", { class: "field" }, h("div", { class: "lbl" }, "Search effort"),
          segmented([[15, "Fast"], [30, "Balanced"], [60, "Thorough"]], S.effort, v => { S.effort = v; setEffortHint(); }), effortHint),
        check("Also target a second identity model", ctx.modelReady("facenet") ? "Slower. Helps against tools built on a different recogniser." : "Install the FaceNet engine to use this.", S.ensemble, v => { S.ensemble = v; setEffortHint(); }, !ctx.modelReady("facenet"))),
      h("section", {}, h("h2", {}, "Content Credentials"),
        check("Sign the file", "Adds a tamper-evident signature that records the protection.", S.sign, v => { S.sign = v; }),
        check("Ask AI trainers not to use it", "Adds a do-not-train notice. Compliant crawlers honour it; others ignore it.", S.noTrain, v => { S.noTrain = v; }),
        h("div", { class: "field" }, h("label", { for: "cr" }, "Your name on the signature"), h("input", { id: "cr", type: "text", placeholder: "Optional", oninput: e => { S.creator = e.target.value; } })),
        h("div", { class: "field" }, h("div", { class: "lbl" }, "Save as"), segmented([["png", "PNG, exact"], ["jpg", "JPG, smaller"]], S.fmt, v => { S.fmt = v; }))),
      h("section", {}, !ready ? notice("warn", "The face engines are not installed yet. Open Engines in the sidebar to install them.") : null, go, prog, out));
  }

  function showResult(job, out) {
    const r = job.result, f = job.files;
    stage.replaceChildren(compare(f.original, f.protected, f.difference));
    const v = r.eval.visibility;
    const cred = r.credential;
    const held = r.eval.encoders.filter(e => e.role !== "attacked").map(e => e.key);
    const weak = held.filter(k => { const vs = r.eval.rows.map(x => x.protected?.[k]).filter(x => x != null); return vs.length && vs.reduce((a, b) => a + b, 0) / vs.length > 0.6; });
    out.replaceChildren(
      notice("ok", h("b", {}, "Protected. "), `${r.faces.length} face${r.faces.length === 1 ? "" : "s"} cloaked in ${r.seconds} s.`),
      weak.length ? h("div", { style: { marginTop: "10px" } }, notice("warn", h("b", {}, "Partly effective. "), `${weak.map(k => ENCODER_NAMES[k] || k).join(" and ")} still recognise${weak.length === 1 ? "s" : ""} you. The cloak was built against ${r.surrogates.map(k => ENCODER_NAMES[k] || k).join(" and ")}. Switching on the second identity model adds FaceNet to the targets, and raising strength or effort helps a little. Tools built on recognisers outside that set can still match you, so treat this as one layer, not a guarantee.`)) : null,
      h("div", { class: "stats", style: { margin: "14px 0" } },
        h("div", {}, h("b", {}, fmt(v.psnr_face_db, 1), " dB"), h("span", {}, "Face match (higher is subtler)")),
        h("div", {}, h("b", {}, fmt(v.ssim_face, 3)), h("span", {}, "Face structure kept")),
        h("div", {}, h("b", {}, v.max_change_levels), h("span", {}, "Largest pixel change, of 255"))),
      downloadLink(f.protected + "?download=true", job.result.format ? `protected.${r.format}` : "protected", "Download protected photo", "btn shield block"),
      cred ? h("p", { class: "small muted", style: { marginTop: "10px" } }, `Signed by ${cred.signer}. Recorded: ${cred.assertions.join(", ")}.`) : h("p", { class: "small muted", style: { marginTop: "10px" } }, "Not signed."),
      h("p", { class: "small muted" }, "Re-uploads and screenshots strip signatures. The protected photo is also fingerprinted in your local registry so a copy can still be recognised in Verify."));
    below.replaceChildren(
      measurementTable(r.eval, "Does it hold up?", "How strongly each identity model still recognises you after the file is shared. 1.00 means certain it is you."),
      stressPanel(ctx, job));
  }
  showDrop(); renderInst();
  return h("div", { class: "cols" }, h("div", { class: "stack" }, stage, below), inst);
}

function stressPanel(ctx, job) {
  const root = h("div", { class: "panel" });
  const body = h("div", {});
  const ready = ctx.modelReady("inswapper");
  const input = h("input", { type: "file", accept: "image/*", class: "sr", "aria-label": "Choose a target photo" });
  const prog = progress(); prog.hidden = true;
  const btn = h("button", { class: "btn quiet", onclick: () => input.click() }, "Choose a target photo");
  input.addEventListener("change", async () => {
    if (!input.files[0]) return;
    btn.disabled = true; prog.hidden = false; body.replaceChildren();
    try {
      const j = await api.post(`/api/shield/image/${job.id}/stress`, { target: input.files[0] });
      const d = await api.wait(j, t => prog.set(t.progress, t.message));
      prog.hidden = true; renderStress(d.result, d.files, body);
    } catch (e) { prog.hidden = true; body.replaceChildren(notice("bad", e.message)); }
    btn.disabled = false;
  });
  root.append(h("h2", {}, "Try a real face swapper on it"),
    h("p", { class: "sub" }, "Puts your face onto someone else's photo with inswapper_128, the model behind Roop, FaceFusion and Deep-Live-Cam, once with your original and once with the protected file. Then every identity model scores how much the result still looks like you."),
    ready ? h("div", { class: "row" }, btn, input) : notice("warn", "The swapper engine (555 MB, non-commercial research licence) is not installed. Install it from Engines to run this test."),
    prog, body);
  return root;
}

function renderStress(d, files, body) {
  const u = d.unprotected, p = d.protected;
  const cap = (label, o) => `${label}. ` + (o.face_found ? "Similarity to you: " + Object.entries(o.similarity_to_you).map(([k, v]) => `${ENCODER_NAMES[k] || k} ${fmt(v)}`).join(", ") : "The swapper could not produce a face.");
  const stage = h("div", { class: "stage", style: { marginTop: "12px" } }, h("div", { class: "swap-pair" },
    h("figure", {}, h("img", { src: files.swap_unprotected, alt: "Swap from the original photo" }), h("figcaption", {}, cap("From your original", u))),
    h("figure", {}, h("img", { src: files.swap_protected, alt: "Swap from the protected photo" }), h("figcaption", {}, cap("From the protected photo", p)))));
  const rows = d.encoders.map(e => h("tr", {}, h("td", {}, ENCODER_NAMES[e.key] || e.key, " ", h("span", { class: "badge " + (e.role === "attacked" ? "t" : "") }, e.role === "attacked" ? "targeted" : "held-out")),
    h("td", { class: "c" }, simCell(u.similarity_to_you?.[e.key], p.similarity_to_you?.[e.key]))));
  body.replaceChildren(stage,
    h("table", { class: "meas", style: { marginTop: "12px" } }, h("thead", {}, h("tr", {}, h("th", {}, "Model"), h("th", {}, "Result still looks like you"))), h("tbody", {}, rows)),
    h("p", { class: "small muted", style: { marginTop: "8px" } }, "One photo pair, one swapper. This shows the effect is real, not how often it holds. Swapping a different photo, a newer swapper, or a model trained on your face may behave differently."));
}

// =============================================================== VOICE
function voicePane(ctx) {
  const S = { file: null, url: null, strength: 3, effort: 80, sign: true, creator: "" };
  const SNR = { 1: 34, 2: 28, 3: 22, 4: 18, 5: 14 };
  const stage = h("div", { class: "stage tall" });
  const below = h("div", { class: "stack" });
  const inst = h("div", { class: "inst" });
  const showDrop = () => stage.replaceChildren(dropzone({
    title: "Drop a voice clip", text: "Three seconds or more of clear speech, up to 40 s is optimised. WAV, MP3, M4A, FLAC, or a video's audio.",
    accept: "audio/*,video/*", label: "Choose a recording", samples: "audio", onFile: f => { S.file = f; S.url = URL.createObjectURL(f); below.replaceChildren(); showPreview(); renderInst(); },
  }));
  const showPreview = () => stage.replaceChildren(h("div", { style: { width: "100%", maxWidth: "520px" } }, h("p", { style: { marginBottom: "8px" } }, S.file.name), h("audio", { controls: true, src: S.url })));
  function renderInst() {
    const ready = ctx.modelReady("ge2e");
    const prog = progress(); prog.hidden = true;
    const go = h("button", { class: "btn shield block", disabled: !S.file || !ready || null }, "Protect voice");
    const out = h("div", {});
    go.addEventListener("click", async () => {
      go.disabled = true; prog.hidden = false; out.replaceChildren(); below.replaceChildren();
      try {
        const j = await api.post("/api/shield/voice", { file: S.file, snr_db: SNR[S.strength], steps: S.effort, sign: S.sign, creator: S.creator });
        const d = await api.wait(j, t => prog.set(t.progress, t.message));
        prog.hidden = true; showResult(d, out);
      } catch (e) { prog.hidden = true; out.replaceChildren(notice("bad", e.message)); }
      go.disabled = false;
    });
    inst.replaceChildren(
      h("section", {}, h("h2", {}, "Your recording"), S.file ? h("div", { class: "row" }, h("span", { class: "small muted" }, S.file.name), h("button", { class: "btn quiet", onclick: () => { S.file = null; below.replaceChildren(); showDrop(); renderInst(); } }, "Change")) : h("p", { class: "muted" }, "Choose a clip to get started.")),
      h("section", {}, h("h2", {}, "Protection"),
        slider({ label: "Strength", min: 1, max: 5, step: 1, value: S.strength, fmtValue: v => `${v} of 5`, hint: "Higher lowers the speaker-model match more and may be faintly audible as hiss.", onInput: v => { S.strength = v; } }),
        h("div", { class: "field" }, h("div", { class: "lbl" }, "Search effort"), segmented([[40, "Fast"], [80, "Balanced"], [150, "Thorough"]], S.effort, v => { S.effort = v; }))),
      h("section", {}, h("h2", {}, "Content Credentials"),
        check("Sign the file", "Saves a WAV with a tamper-evident signature.", S.sign, v => { S.sign = v; }),
        h("div", { class: "field" }, h("label", { for: "crv" }, "Your name on the signature"), h("input", { id: "crv", type: "text", placeholder: "Optional", oninput: e => { S.creator = e.target.value; } }))),
      h("section", {}, !ready ? notice("warn", "The voice engine is not installed. Open Engines to install it.") : null, go, prog, out));
  }
  function showResult(job, out) {
    const r = job.result;
    out.replaceChildren(notice("ok", h("b", {}, "Protected. "), `Cloak sits ${fmt(r.snr_db, 1)} dB below your voice (${r.seconds} s to compute).`),
      h("p", { class: "small muted", style: { margin: "10px 0 4px" } }, "Protected clip"), h("audio", { controls: true, src: job.files.protected }),
      h("div", { style: { marginTop: "12px" } }, downloadLink(job.files.protected + "?download=true", "protected.wav", "Download protected WAV", "btn shield block")),
      r.credential ? h("p", { class: "small muted", style: { marginTop: "10px" } }, `Signed by ${r.credential.signer}.`) : null);
    const cv = h("canvas", { class: "wave", role: "img", "aria-label": "Waveform of the original and of the added layer" });
    stage.replaceChildren(h("div", { style: { width: "100%", maxWidth: "720px" } },
      h("p", { style: { marginBottom: "6px" } }, "Your voice (grey) and the layer added to it (teal, enlarged 8 times so it is visible)"), cv,
      h("p", { class: "small", style: { margin: "10px 0 4px" } }, "Original"), h("audio", { controls: true, src: S.url })));
    requestAnimationFrame(() => drawWave(cv, r.wave));
    below.replaceChildren(measurementTable({ encoders: r.eval.encoders, rows: r.eval.rows }, "Does it hold up?",
      "How strongly each speaker model still matches your voice after real audio codecs. 1.00 is a perfect match. On a test clip, two halves of the same person scored about 0.79 on GE2E and 0.64 on ECAPA, so values near or above those mean the model would still match you. No voice cloner was run end to end."));
  }
  showDrop(); renderInst();
  return h("div", { class: "cols" }, h("div", { class: "stack" }, stage, below), inst);
}

function drawWave(cv, wave) {
  const dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  cv.width = W * dpr; cv.height = H * dpr;
  const g = cv.getContext("2d"); g.scale(dpr, dpr);
  const css = getComputedStyle(document.documentElement);
  const draw = (env, color, gain) => {
    g.fillStyle = color;
    const n = env.length;
    for (let i = 0; i < n; i++) { const x = (i / n) * W, w = Math.max(1, W / n), [lo, hi] = env[i];
      const y1 = H / 2 - clamp(hi * gain, -1, 1) * H / 2, y2 = H / 2 - clamp(lo * gain, -1, 1) * H / 2; g.fillRect(x, y1, w, Math.max(1, y2 - y1)); }
  };
  draw(wave.original, css.getPropertyValue("--ink-3").trim() || "#777", 1);
  draw(wave.added, css.getPropertyValue("--shield").trim() || "teal", 8);
}

export function protectView(ctx) {
  let mode = "photo";
  const slot = h("div", {});
  const render = () => slot.replaceChildren(mode === "photo" ? photoPane(ctx) : voicePane(ctx));
  const tabs = segmented([["photo", "Photo"], ["voice", "Voice"]], mode, v => { mode = v; render(); });
  render();
  return h("div", { style: { maxWidth: "1280px", margin: "0 auto" } }, h("div", { style: { marginBottom: "16px" } }, tabs), slot);
}
