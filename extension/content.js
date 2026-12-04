// Injected on demand (activeTab) when the person clicks "Pick a video". It never runs on pages they did not choose.
(() => {
  if (window.__aegisShield) { window.__aegisShield.pick(); return; }
  const SEND_W = 720, FPS = 8, BAND = { clear: "No synthetic cues", inconclusive: "Inconclusive", suspicious: "Suspicious", strong: "Strong cues of a fake", waiting: "Collecting" };
  const COLOR = { clear: "#2f8f55", inconclusive: "#b27a12", suspicious: "#c8324b", strong: "#c8324b", waiting: "#6d767d" };
  let port = null, video = null, timer = null, audio = null, last = null, picking = false, raf = 0, running = false;

  // ---- UI lives in a closed shadow root so the page's CSS cannot touch it and ours cannot leak
  const host = document.createElement("div");
  host.style.cssText = "all:initial;position:fixed;z-index:2147483647;right:16px;bottom:16px;font:14px/1.4 system-ui,sans-serif";
  const root = host.attachShadow({ mode: "closed" });
  root.innerHTML = `
    <style>
      .badge{display:flex;align-items:center;gap:8px;background:#1b1e21;color:#fff;border-radius:999px;padding:8px 14px 8px 10px;cursor:pointer;box-shadow:0 2px 12px rgba(0,0,0,.4);border:2px solid var(--c,#6d767d);font-weight:600}
      .badge i{width:12px;height:12px;border-radius:50%;background:var(--c,#6d767d)}
      .badge.alert{animation:fl .8s ease-in-out 4}
      @keyframes fl{50%{background:#c8324b}}
      .panel{width:330px;background:#24282c;color:#e9ecee;border-radius:10px;padding:14px;margin-bottom:10px;box-shadow:0 4px 24px rgba(0,0,0,.5);max-height:70vh;overflow:auto}
      .panel[hidden]{display:none}
      .band{font:700 26px/1.1 system-ui;color:var(--c)} p{margin:6px 0;color:#b0b8be;font-size:13px}
      .cue{border-top:1px solid #394046;padding:7px 0;font-size:13px}.cue b{color:#e9ecee}
      .g{position:relative;height:6px;border-radius:3px;background:linear-gradient(90deg,#17382466,#2b3034 50%,#4a202966);margin:5px 0}.g i{position:absolute;top:-3px;width:4px;height:12px;background:#fff;border-radius:2px;transform:translateX(-50%)}
      button{font:600 13px system-ui;border:1px solid #5d656c;background:transparent;color:#e9ecee;border-radius:7px;padding:6px 10px;cursor:pointer;margin:4px 6px 0 0}
      .ban{background:#c8324b;color:#fff;border-radius:7px;padding:8px 10px;font-weight:700;margin-bottom:8px}
      .tip{position:fixed;left:50%;top:14px;transform:translateX(-50%);background:#0a6f80;color:#fff;padding:10px 16px;border-radius:8px;font-weight:600;box-shadow:0 2px 12px rgba(0,0,0,.4)}
    </style>
    <div class="tip" hidden></div>
    <div class="panel" hidden></div>
    <div class="badge" role="button" tabindex="0" aria-label="Aegis Shield status"><i></i><span>Aegis: ready</span></div>`;
  const $ = s => root.querySelector(s);
  const badge = $(".badge"), panel = $(".panel"), tip = $(".tip");
  const overlay = document.createElement("canvas");
  overlay.style.cssText = "position:fixed;left:0;top:0;pointer-events:none;z-index:2147483646";
  document.documentElement.append(host, overlay);

  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  badge.addEventListener("click", () => { panel.hidden = !panel.hidden; });
  const setBadge = (band, text) => { host.style.setProperty("--c", COLOR[band] || COLOR.waiting); badge.style.setProperty("--c", COLOR[band] || COLOR.waiting); badge.querySelector("span").textContent = text; };

  // ---- picking a video
  function videosAt(x, y) { return document.elementsFromPoint(x, y).filter(e => e instanceof HTMLVideoElement && e.videoWidth > 0); }
  function pick() {
    picking = true; tip.hidden = false; tip.textContent = "Click the participant's video to check. Press Esc to cancel.";
    const move = e => { const v = videosAt(e.clientX, e.clientY)[0]; if (v) { const r = v.getBoundingClientRect(); outline(r); } else outline(null); };
    const done = () => { picking = false; tip.hidden = true; outline(null); removeEventListener("mousemove", move, true); removeEventListener("click", click, true); removeEventListener("keydown", key, true); };
    const click = e => { const v = videosAt(e.clientX, e.clientY)[0]; if (!v) return; e.preventDefault(); e.stopPropagation(); done(); start(v); };
    const key = e => { if (e.key === "Escape") done(); };
    addEventListener("mousemove", move, true); addEventListener("click", click, true); addEventListener("keydown", key, true);
  }
  function outline(r) {
    const g = overlay.getContext("2d"); overlay.width = innerWidth; overlay.height = innerHeight; g.clearRect(0, 0, innerWidth, innerHeight);
    if (r) { g.strokeStyle = "#0a6f80"; g.lineWidth = 4; g.strokeRect(r.left, r.top, r.width, r.height); }
  }

  // ---- session
  const b64 = bytes => { let s = ""; for (let i = 0; i < bytes.length; i += 4096) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 4096)); return btoa(s); };
  function start(v) {
    stop(true); video = v; running = true;
    port = chrome.runtime.connect({ name: "aegis" });
    port.onMessage.addListener(onMsg);
    port.onDisconnect.addListener(() => { if (running) fail("The extension was reloaded. Pick the video again."); });
    port.postMessage({ t: "start" });
    setBadge("waiting", "Aegis: connecting");
  }
  function startCapture() {
    const off = document.createElement("canvas"), g = off.getContext("2d"); let busy = false;
    timer = setInterval(() => {
      if (busy || !video.videoWidth || video.paused && !video.ended && video.readyState < 2) return;
      busy = true;
      const w = Math.min(SEND_W, video.videoWidth), h = Math.round(w * video.videoHeight / video.videoWidth);
      off.width = w; off.height = h;
      try { g.drawImage(video, 0, 0, w, h); } catch { busy = false; return; }
      const ts = performance.now() / 1000;
      off.toBlob(blob => {
        if (!blob) { busy = false; return; }
        const fr = new FileReader();
        fr.onload = () => { port && port.postMessage({ t: "v", ts, b64: String(fr.result).split(",")[1] }); busy = false; };
        fr.readAsDataURL(blob);
      }, "image/jpeg", 0.72);
    }, 1000 / FPS);
    // taint check: a cross-origin video cannot be read back
    try { g.drawImage(video, 0, 0, 8, 8); off.toBlob(() => {}); g.getImageData(0, 0, 1, 1); } catch { fail("This site protects its video from being read, so it cannot be analysed."); return; }
    startAudio();
    raf = requestAnimationFrame(draw);
  }
  function startAudio() {
    try {
      const stream = (video.captureStream || video.mozCaptureStream).call(video);
      if (!stream.getAudioTracks().length) return;
      const ac = new AudioContext({ sampleRate: 16000 }), src = ac.createMediaStreamSource(new MediaStream(stream.getAudioTracks())), node = ac.createScriptProcessor(2048, 1, 1);
      node.onaudioprocess = e => {
        const f = e.inputBuffer.getChannelData(0), pcm = new Int16Array(f.length);
        for (let i = 0; i < f.length; i++) pcm[i] = Math.max(-1, Math.min(1, f[i])) * 32767;
        port && port.postMessage({ t: "a", ts: performance.now() / 1000 - f.length / 16000, b64: b64(new Uint8Array(pcm.buffer)) });
      };
      const mute = ac.createGain(); mute.gain.value = 0; src.connect(node); node.connect(mute); mute.connect(ac.destination);   // silent: the call's own audio is untouched
      audio = { ac, node };
    } catch { /* no audio: lip-sync and voice checks stay off */ }
  }
  function onMsg(m) {
    if (m.t === "status") { if (m.ok) { setBadge("waiting", "Aegis: collecting"); startCapture(); } else fail(m.text); }
    else if (m.t === "closed") { if (running) fail("The Aegis server closed the connection."); }
    else if (m.t === "state") render(m.msg);
  }
  let earlyN = 0, earlyShown = false;
  function render(s) {
    if (s.type === "error" || s.type === "warning") { panel.hidden = false; panel.innerHTML = `<p>${esc(s.message)}</p>`; return; }
    if (s.type !== "state") return;
    last = s; const v = s.verdict, bad = v.band === "suspicious" || v.band === "strong";
    earlyN = s.early && s.early.active ? earlyN + 1 : 0;            // two readings in a row, so one glitch does not alarm
    const early = !bad && earlyN >= 2;
    const esc2 = early && s.early.escalated;
    const a = s.analysis || {};                                     // the analysis layer: only published results reach this panel
    const tag = a.phase === "collecting" ? ` ${Math.round(a.collected_s)}/${a.needed_s} s` : a.status === "needs_more" ? " (needs more evidence)" : a.status === "conflicting" ? " (cues disagree)" : a.status === "provisional" ? " (preliminary)" : a.status === "settled" ? " (settled reading)" : "";
    setBadge(esc2 ? "suspicious" : v.band, "Aegis: " + (esc2 ? "Suspicious (preliminary)" : early ? "Early warning" : (BAND[v.band] || v.band) + tag));
    if (early && !earlyShown) { earlyShown = true; badge.classList.remove("alert"); void badge.offsetWidth; badge.classList.add("alert"); panel.hidden = false; }
    if (!early) earlyShown = false;
    if (s.alert) { badge.classList.remove("alert"); void badge.offsetWidth; badge.classList.add("alert"); panel.hidden = false; }
    panel.style.setProperty("--c", COLOR[v.band]);
    panel.innerHTML = `${esc2 ? `<div class="ban">${esc(s.early.text)}</div>` : early ? `<div class="ban" style="background:#463614;color:#e2b455">${esc(s.early.text)}</div>` : ""}${bad ? `<div class="ban">${v.band === "strong" ? "Strong cues of a fake face or voice" : "Possible fake: some cues look synthetic"}</div>` : ""}
      <div class="band">${esc(BAND[v.band] || v.band)}</div><p>${esc(v.headline)}</p>
      ${a.phase !== "collecting" && a.message ? `<p><b>${esc(a.message)}</b></p>` : ""}
      ${(a.blocked_by || []).map(w => `<p>${esc(w)}</p>`).join("")}
      ${a.pending ? `<p>Latest readings lean ${esc((BAND[a.pending.band] || a.pending.band).toLowerCase())}. It takes ${a.pending.need} in a row to change the result (${a.pending.seen} so far).</p>` : ""}
      ${a.phase === "collecting" ? "" : `<p>Evidence quality ${Math.round((v.evidence_quality ?? v.evidence ?? 0) * 100)}%. This is usable cue coverage, not a fake probability. Reading ${a.round}. ${s.fps} frames/s.</p>`}
      ${a.phase === "collecting" ? "" : s.cues.map(c => `<div class="cue"><b>${esc(c.label)}</b>${c.counted ? `<div class="g"><i style="left:${50 + Math.max(-1, Math.min(1, Number(c.suspicion) || 0)) * 50}%"></i></div>` : `<p>Excluded: ${esc(c.exclusion_reason || "not enough usable data")}</p>`}${esc(c.note)}</div>`).join("")}
      <div><button data-a="ch">Liveness check</button><button data-a="ex">Export evidence</button><button data-a="st">Stop</button></div>
      ${s.challenge && !s.challenge.done ? `<p><b>${esc(s.challenge.text)}</b> (step ${s.challenge.step} of ${s.challenge.of})</p>` : ""}
      ${s.challenge && s.challenge.done ? `<p>Liveness: ${s.challenge.results.filter(r => r.passed).length} of ${s.challenge.results.length} completed. Not proof either way.</p>` : ""}
      <p>A clean result never proves a video is real.</p>`;
    panel.querySelector('[data-a="ch"]').onclick = () => port && port.postMessage({ t: "cmd", cmd: { type: "challenge" } });
    panel.querySelector('[data-a="ex"]').onclick = () => port && port.postMessage({ t: "cmd", cmd: { type: "export" } });
    panel.querySelector('[data-a="st"]').onclick = () => stop();
  }
  function draw() {
    if (!running || !video) return;
    const g = overlay.getContext("2d"), r = video.getBoundingClientRect();
    overlay.width = innerWidth; overlay.height = innerHeight; g.clearRect(0, 0, overlay.width, overlay.height);
    const f = last && last.face;
    if (f && f.hull && r.width > 0) {
      // the video is drawn letterboxed inside its element (object-fit: contain), so map into the visible picture
      const ar = video.videoWidth / video.videoHeight, er = r.width / r.height;
      let w = r.width, h = r.height, ox = 0, oy = 0;
      if (ar > er) { h = r.width / ar; oy = (r.height - h) / 2; } else { w = r.height * ar; ox = (r.width - w) / 2; }
      const col = f.local == null ? "#ffffff" : f.local > 0.25 ? "#ff6b81" : f.local < -0.25 ? "#5fc8d8" : "#ffffff";
      g.lineWidth = 3; g.strokeStyle = col; g.fillStyle = col + "26"; g.beginPath();
      f.hull.forEach(([x, y], i) => { const px = r.left + ox + x * w, py = r.top + oy + y * h; i ? g.lineTo(px, py) : g.moveTo(px, py); });
      g.setLineDash(f.local != null && f.local > 0.25 ? [8, 5] : []);            // dashed outline: suspicion is not shown by colour alone
      g.closePath(); g.fill(); g.stroke(); g.setLineDash([]);
      // keep these thresholds and words in step with faceCue() in frontend/js/ui.js (content scripts cannot import modules)
      const label = f.local == null ? "Face found, no reading yet" : f.local > 0.25 ? "Face looks softer or differently textured than the scene" : f.local < -0.25 ? "Face matches the scene" : "Face reading is unclear";
      const xs = f.hull.map(p => r.left + ox + p[0] * w), top = Math.min(...f.hull.map(p => r.top + oy + p[1] * h));
      g.font = "600 14px system-ui, sans-serif"; const tw = g.measureText(label).width, lx = Math.max(4, Math.min(...xs)), ly = Math.max(22, top - 8);
      g.fillStyle = "rgba(0,0,0,0.78)"; g.fillRect(lx - 4, ly - 16, tw + 8, 22); g.fillStyle = "#ffffff"; g.fillText(label, lx, ly);
    }
    raf = requestAnimationFrame(draw);
  }
  function fail(text) { stop(true); panel.hidden = false; panel.innerHTML = `<p>${esc(text)}</p>`; setBadge("waiting", "Aegis: stopped"); }
  function stop(quiet) {
    running = false; clearInterval(timer); cancelAnimationFrame(raf);
    try { port && port.postMessage({ t: "stop" }); port && port.disconnect(); } catch { /* ignore */ }
    port = null; if (audio) { try { audio.node.disconnect(); audio.ac.close(); } catch { /* ignore */ } audio = null; }
    overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
    if (!quiet) { setBadge("waiting", "Aegis: stopped"); panel.hidden = true; }
  }
  window.__aegisShield = { pick, stop };
  pick();
})();
