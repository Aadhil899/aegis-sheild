const DEFAULT = "ws://127.0.0.1:8765/ws/live";
const $ = id => document.getElementById(id);
const httpBase = ws => { try { return new URL(ws).origin.replace(/^ws/, "http"); } catch { return "http://127.0.0.1:8765"; } };

async function check() {
  const { server } = await chrome.storage.local.get({ server: DEFAULT });
  $("srv").value = server;
  try {
    const r = await fetch(httpBase(server) + "/api/capabilities"), c = await r.json();
    const ok = c.models.filter(m => m.ready).length;
    $("d").className = "d ok"; $("s").textContent = `Server ready, ${ok} of ${c.models.length} engines installed.`;
  } catch { $("d").className = "d bad"; $("s").textContent = "Server not reachable."; }
}
$("srv").addEventListener("change", async e => { await chrome.storage.local.set({ server: e.target.value.trim() || DEFAULT }); check(); });
async function inject(fn) {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab?.id) return;
  if (fn === "pick") await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["content.js"] });
  else await chrome.scripting.executeScript({ target: { tabId: tab.id }, func: () => window.__aegisShield && window.__aegisShield.stop() });
  window.close();
}
$("pick").addEventListener("click", () => inject("pick"));
$("stop").addEventListener("click", () => inject("stop"));
check();
