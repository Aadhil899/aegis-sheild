// Shared verdict, cue and analysis-layer readouts used by the Scan page.
import { h, fmt, BAND, clamp, mmss } from "./ui.js";

export function verdictBlock(v) {
  if (!v || v.band === "waiting") return h("div", { class: "verdict", "data-band": "waiting" }, h("div", { class: "band" }, BAND.waiting), h("p", { class: "muted" }, v?.headline || "Collecting frames."));
  const quality = Math.round((v.evidence_quality ?? v.evidence ?? 0) * 100);
  return h("div", { class: "verdict", "data-band": v.band, "aria-live": "polite" },
    h("div", { class: "band" }, BAND[v.band] || v.band),
    h("p", { class: "head" }, v.headline),
    h("div", { class: "meter", title: "Weighted share of cue data that met its reliability threshold; not a fake probability" },
      h("span", {}, "Evidence quality"), h("div", { class: "track" }, h("i", { style: { width: `${quality}%` } })), h("span", { class: "num" }, `${quality}%`)),
    h("div", { class: "small muted" }, "Evidence quality describes usable cue data. It is not the probability that this media is fake."),
    v.reasons?.length ? h("ul", { class: "reasons" }, v.reasons.map(r => h("li", {}, r))) : null,
    h("div", { class: "small muted" }, v.caveats?.map(c => h("p", { style: { marginTop: "6px" } }, c))));
}

const VALUE_TEXT = {
  pulse: v => `${v.bpm} bpm, signal ${v.snr_db} dB, regions agree ${Math.round(v.agree * 100)}%`,
  blink: v => v.count == null ? `${v.frames ?? 0} frames; sampling ${v.fps ?? "n/a"} fps` :
    `${v.count} blinks, ${v.rate_per_min} per minute at ${v.sample_rate_hz ?? v.fps} fps; eyes visible ${Math.round((v.eye_visibility ?? 0) * 100)}%`,
  lipsync: v => v.corr == null ? `${v.voice_activity_s ?? 0} s voice-like activity; no comparison available` :
    `correlation ${v.corr}, ${v.z} standard deviations above chance, lag ${v.lag_ms} ms; ${v.voice_activity_s} s active`,
  resolution: v => `face is ${v.softer_than_scene} times softer than the scene, face about ${v.face_px} px wide`,
  neural: v => v.fake_probability == null ? `${v.analysed_frames ?? 0} frames analysed; no model score available` :
    `${Math.round(v.fake_probability * 100)}% classifier score over ${v.analysed_frames ?? v.checks} analysed frames`,
};

export function cueList(cues) {
  return h("div", {}, cues.map(c => {
    const counted = c.counted;
    const pos = 50 + clamp(c.suspicion, -1, 1) * 50;
    const why = counted ? `Counted · reliability ${Math.round(c.reliability * 100)}%` :
      `Excluded · ${c.exclusion_reason || "not enough usable data"}`;
    return h("div", { class: "cue" },
      h("div", { class: "cue-top" }, h("b", {}, c.label), h("span", { class: counted ? "badge" : "badge off" }, why)),
      h("div", { class: "gauge" + (counted ? "" : " dim"), role: "img", "aria-label": `Suspicion ${fmt(c.suspicion)} on a scale from -1 to 1` }, h("i", { style: { left: `${pos}%` } })),
      h("p", {}, c.note),
      c.value && typeof c.value === "object" && VALUE_TEXT[c.name] ? h("div", { class: "vals" }, VALUE_TEXT[c.name](c.value)) : null);
  }));
}

export function gaugeLegend() {
  return h("p", { class: "small muted", style: { marginTop: "8px" } }, "Each bar runs from consistent with a live person on the left to consistent with synthetic media on the right.");
}

const STATUS = { settled: "Settled", provisional: "Preliminary", needs_more: "Not enough evidence yet", conflicting: "Cues disagree" };

/** Where a published reading stands: collecting, preliminary, settled, thin or conflicting, and why. */
export function analysisStrip(a) {
  if (!a) return null;
  const collecting = a.phase === "collecting";
  const pct = Math.round(clamp(a.collected_s / a.needed_s, 0, 1) * 100);
  return h("div", { class: "analysis", "data-status": collecting ? "collecting" : a.status },
    h("div", { class: "analysis-top" }, h("b", {}, collecting ? "Collecting evidence" : STATUS[a.status] || a.status),
      collecting ? null : h("span", { class: "small muted num" }, `reading ${a.round}`)),
    collecting ? h("div", { class: "meter" }, h("span", {}, "Footage"), h("div", { class: "track" }, h("i", { style: { width: `${pct}%` } })),
      h("span", { class: "num" }, `${Math.round(a.collected_s)} of ${a.needed_s} s`)) : null,
    h("p", { class: "small" }, a.message),
    a.blocked_by?.length ? h("ul", { class: "reasons" }, a.blocked_by.map(w => h("li", {}, w))) : null,
    a.pending ? h("p", { class: "small muted" }, `The latest readings lean ${(BAND[a.pending.band] || a.pending.band).toLowerCase()}. It takes ${a.pending.need} in a row to change the result (${a.pending.seen} so far).`) : null);
}

/** One block per reading the analysis layer published, coloured by the band it published. Click to jump there. */
export function roundsRibbon(rounds, seek) {
  if (!rounds?.length) return null;
  const changes = rounds.filter(r => r.changed).length;
  return h("div", { class: "panel" }, h("h2", {}, "How the reading evolved"),
    h("p", { class: "sub" }, `${rounds.length} readings were published while the file was read, and the published result changed ${changes === 1 ? "once" : `${changes} times`}. Each block is one reading: colour is the band it published, and faded blocks rested on thin or conflicting evidence. The result above uses the whole file.`),
    h("div", { class: "rounds", role: "list" }, rounds.map(r => {
      const label = `${mmss(r.t)}: ${BAND[r.band] || r.band}, ${(STATUS[r.status] || r.status).toLowerCase()}, evidence ${Math.round(r.evidence * 100)}%`;
      return h("button", { type: "button", role: "listitem", class: "round", "data-band": r.band, "data-status": r.status, title: label, "aria-label": label, onclick: () => seek?.(r.t) });
    })));
}
