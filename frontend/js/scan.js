import { h, progress, dropzone, notice, mmss, clamp, toast, fmt, segmented, faceCue } from "./ui.js";
import { api } from "./api.js";
import { verdictBlock, cueList, gaugeLegend, analysisStrip, roundsRibbon } from "./readout.js";

const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

function overlay(video, canvas, faces, onCue = () => {}) {
  const g = canvas.getContext("2d");
  let raf, shown = null;
  const draw = () => {
    const dpr = devicePixelRatio || 1, W = canvas.clientWidth, H = canvas.clientHeight;
    if (canvas.width !== W * dpr) { canvas.width = W * dpr; canvas.height = H * dpr; }
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const t = video.currentTime;
    let best = null, bd = 0.9;
    for (const f of faces) { const d = Math.abs(f.t - t); if (d < bd) { bd = d; best = f; } }
    const cue = best?.hull ? faceCue(best.local) : null;
    if (cue?.label !== shown) { shown = cue?.label ?? null; onCue(cue); }       // text update only when the reading changes
    if (best?.hull) {
      const col = best.local == null ? "#ffffff" : best.local > 0.25 ? css("--flag") : best.local < -0.25 ? css("--shield") : "#ffffff";
      g.lineWidth = 2.5; g.strokeStyle = col; g.fillStyle = col + "26";
      g.setLineDash(cue.level === "suspicious" ? [8, 5] : []);                    // dashed outline: suspicion is not shown by colour alone
      g.beginPath(); best.hull.forEach(([x, y], i) => (i ? g.lineTo(x * W, y * H) : g.moveTo(x * W, y * H))); g.closePath(); g.fill(); g.stroke();
    }
    raf = requestAnimationFrame(draw);
  };
  draw();
  return () => cancelAnimationFrame(raf);
}

function strip(result, video) {
  const cv = h("canvas", { role: "img", "aria-label": "Timeline of suspicion by second. Click to jump." });
  const tl = result.timeline, dur = result.duration, t0 = result.media ? 0 : 0;
  const total = Math.max(result.media.duration, 1);
  const draw = () => {
    const dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
    cv.width = W * dpr; cv.height = H * dpr;
    const g = cv.getContext("2d"); g.scale(dpr, dpr);
    const X = t => (t / total) * W, mid = 36, flag = css("--flag"), shield = css("--shield"), rule = css("--rule"), ink = css("--ink");
    g.fillStyle = css("--panel-2"); g.fillRect(0, 0, W, 72);
    for (const s of result.flagged || []) { g.fillStyle = flag + "30"; g.fillRect(X(s.start - 0.5), 0, X(s.end - s.start + 1), 72); }
    g.strokeStyle = rule; g.beginPath(); g.moveTo(0, mid); g.lineTo(W, mid); g.stroke();
    const bw = Math.max(2, W / total - 2);
    tl.t.forEach((t, i) => {
      const v = tl.fused[i]; g.fillStyle = v > 0.2 ? flag : v < -0.2 ? shield : css("--ink-3");
      const hh = Math.abs(v) * 34; g.fillRect(X(t) - bw / 2, v >= 0 ? mid - hh : mid, bw, Math.max(1.5, hh));
    });
    // face-visible ribbon
    g.fillStyle = rule; g.fillRect(0, 78, W, 10);
    g.fillStyle = css("--ink-2");
    for (const f of result.faces || []) g.fillRect(X(f.t), 78, Math.max(1, X(0.5)), 10);
    // playhead
    const px = X(video.currentTime || 0); g.fillStyle = ink; g.fillRect(px - 1, 0, 2, 90);
  };
  const seek = e => { const r = cv.getBoundingClientRect(); video.currentTime = clamp((e.clientX - r.left) / r.width, 0, 1) * total; draw(); };
  cv.addEventListener("click", seek);
  video.addEventListener("timeupdate", draw); window.addEventListener("resize", draw);
  requestAnimationFrame(draw);
  const chips = (result.flagged || []).map(s => h("button", { class: "seg-chip", onclick: () => { video.currentTime = s.start; video.play(); } },
    `${mmss(s.start)} to ${mmss(s.end + 1)}, ${s.cues.map(c => ({ resolution: "face vs. scene", neural: "neural", blink: "blinking", lipsync: "lip-sync", pulse: "pulse" }[c] || c)).join(", ")}`));
  return h("div", { class: "strip" },
    h("h3", {}, h("span", {}, "Suspicion by second"), h("span", { class: "small muted" }, "red up: synthetic-looking, teal down: live-looking")),
    cv,
    h("div", { class: "small muted", style: { display: "flex", justifyContent: "space-between", marginTop: "2px" } }, h("span", {}, "0:00"), h("span", {}, "bar under the chart: face found"), h("span", {}, mmss(total))),
    chips.length ? h("div", { class: "segs" }, h("span", { class: "small muted", style: { alignSelf: "center" } }, "Flagged:"), chips) : h("p", { class: "small muted", style: { marginTop: "8px" } }, "No second crossed the flag line."));
}

export function scanView(ctx) {
  const stage = h("div", { class: "stage tall" });
  const below = h("div", { class: "stack" });
  const inst = h("div", { class: "inst" });
  let stopOverlay = null;
  ctx.onLeave(() => stopOverlay?.());
  const ready = ctx.modelReady("scrfd") && ctx.modelReady("landmarks68");
  let neural = ctx.modelReady("dfdc_b7");
  let neuralEvery = 2;                 // seconds of video between neural spot checks: the slowest step of a scan

  const idle = () => {
    stage.replaceChildren(dropzone({ title: "Drop a video to check", text: "MP4, MOV or WebM with a visible face, up to 10 minutes. Sound is used for lip-sync. The file stays on this computer.",
      accept: "video/*", label: "Choose a video", samples: "video", onFile: run }));
    inst.replaceChildren(h("section", {}, h("h2", {}, "How scanning works"),
      h("p", { class: "muted" }, "The video is read in order. It first collects evidence for a few seconds, then publishes a first result and keeps re-analysing, publishing an updated result every few seconds, so you can watch the reading firm up instead of waiting for the end. It looks at how the face's detail compares with the scene around it, runs a trained fake-face classifier on spot checks, and tests blinking, lip-sync and skin-colour pulse where the footage is clean enough."),
      h("p", { class: "muted", style: { marginTop: "8px" } }, "It reports what it saw and how much evidence there was. It never says a video is authentic."),
      !ready ? notice("warn", "The face engines are not installed yet. Open Engines in the sidebar.") : null,
      !neural ? h("p", { class: "small muted", style: { marginTop: "8px" } }, "The neural face check is not installed, so it will be skipped. Install it from Engines for a stronger reading.") : null,
      neural ? h("div", { class: "field", style: { marginTop: "14px" } }, h("div", { class: "lbl" }, h("span", {}, "Neural check")),
        segmented([[3, "Fast"], [2, "Balanced"], [1, "Thorough"]], neuralEvery, v => { neuralEvery = v; }),
        h("div", { class: "hint" }, "How often the slow fake-face classifier looks at the video: every 3, 2 or 1 seconds. Fast finishes sooner and gives the result fewer spot checks to rest on.")) : null));
  };

  async function run(file) {
    stopOverlay?.();
    const prog = progress();
    stage.replaceChildren(h("div", { style: { width: "min(460px,100%)" } }, h("h2", { style: { font: "600 24px/1.2 var(--f-head)", fontStretch: "78%", marginBottom: "8px" } }, "Analysing " + file.name), prog));
    below.replaceChildren(); inst.replaceChildren();
    try {
      const j = await api.post("/api/scan", { file, neural, neural_every: neuralEvery });
      const done = await api.wait(j, t => { prog.set(t.progress, t.message); if (t.partial) interim(t.partial); });
      show(done);
    } catch (e) {
      stage.replaceChildren(h("div", { style: { maxWidth: "460px" } }, notice("bad", e.message), h("p", { style: { marginTop: "12px" } }, h("button", { class: "btn on-stage", onclick: idle }, "Try another video"))));
    }
  }

  // the analysis layer's latest published reading, shown while the scan is still running
  function interim(p) {
    inst.replaceChildren(h("section", {}, h("h2", {}, "Reading so far"), analysisStrip(p), verdictBlock(p.verdict)));
  }

  function show(job) {
    const r = job.result;
    const video = h("video", { src: job.files.media, controls: true, playsinline: true, muted: true });
    const cv = h("canvas", { "aria-hidden": "true" });
    const cueText = h("p", { class: "small", role: "status" }, "Face reading appears here while the video plays.");
    stage.replaceChildren(h("div", { class: "player" }, video, cv), cueText, h("div", { class: "stage-tools" }, h("button", { class: "btn on-stage", onclick: idle }, "Scan another video")));
    video.addEventListener("loadeddata", () => { stopOverlay = overlay(video, cv, r.faces || [], cue => { cueText.textContent = cue ? `${cue.label}.` : "No face in view."; }); }, { once: true });
    below.replaceChildren(strip(r, video), roundsRibbon(r.analysis?.history, t => { video.currentTime = t; }),
      h("div", { class: "panel" }, h("h2", {}, "About this scan"), h("dl", { class: "kv" },
        h("dt", {}, "File"), h("dd", {}, r.media.name),
        h("dt", {}, "Length"), h("dd", {}, `${mmss(r.media.duration)}, ${r.media.width} by ${r.media.height}, ${fmt(r.media.fps, 1)} frames/s`),
        h("dt", {}, "Analysed"), h("dd", {}, `${r.frames} frames at ${r.media.analysed_fps} per second in ${r.media.seconds_to_analyse} s`),
        h("dt", {}, "Face found in"), h("dd", {}, `${r.face_visible_pct}% of analysed frames`),
        h("dt", {}, "Audio"), h("dd", {}, r.has_audio ? "Yes" : "None found"),
        h("dt", {}, "SHA-256"), h("dd", { class: "num small" }, r.media.sha256.slice(0, 32) + "…"))));
    const exp = h("button", { class: "btn quiet block", onclick: async () => {
      exp.disabled = true;
      try {
        const res = await fetch(`/api/jobs/${job.id}/evidence`, { method: "POST", body: new FormData() });
        if (!res.ok) throw new Error("Could not build the bundle.");
        const a = h("a", { href: URL.createObjectURL(await res.blob()), download: `evidence_${job.id}.zip` }); document.body.append(a); a.click(); a.remove();
        toast("Evidence bundle saved. Check it in Verify.");
      } catch (e) { toast(e.message); }
      exp.disabled = false;
    } }, "Export signed evidence");
    inst.replaceChildren(h("section", {}, verdictBlock(r.verdict)), h("section", {}, h("h2", {}, "What the cues saw"), cueList(r.cues), gaugeLegend()),
      h("section", {}, exp,
        r.reuse ? notice("warn", h("b", {}, "Matches a photo you protected. "), `"${r.reuse.title}" appears in this video (${r.reuse.frames} frames). That points to reuse of your protected photo.`) : null,
        r.fingerprint_comparison ? h("div", { class: "panel", style: { marginTop: "12px" } },
          h("h2", {}, "Forensic fingerprint"),
          h("p", {}, `${r.fingerprint_comparison.category}. ${r.fingerprint_comparison.frames_examined != null ? `${r.fingerprint_comparison.frames_examined} frames examined.` : ""}`),
          h("p", { class: "small muted" }, "Similarity evidence is separate from the deepfake verdict and does not prove authenticity or authorship.")) : null));
  }
  idle();
  return h("div", { class: "cols" }, h("div", { class: "stack" }, stage, below), inst);
}
