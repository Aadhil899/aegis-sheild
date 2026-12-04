// Service worker: relays frames and audio from the page to the local Aegis server and sends readings back.
// Content scripts cannot open the WebSocket themselves because the page's CSP would block it.
const DEFAULT_SERVER = "ws://127.0.0.1:8765/ws/live";

function b64ToBytes(b64) {
  const bin = atob(b64), out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

chrome.runtime.onConnect.addListener(port => {
  if (port.name !== "aegis") return;
  let ws = null, base = "http://127.0.0.1:8765";
  port.onMessage.addListener(async m => {
    if (m.t === "start") {
      const { server } = await chrome.storage.local.get({ server: DEFAULT_SERVER });
      try { base = new URL(server).origin.replace(/^ws/, "http"); } catch { /* keep default */ }
      try { ws = new WebSocket(server); } catch (e) { port.postMessage({ t: "status", ok: false, text: "Bad server address in the extension popup." }); return; }
      ws.binaryType = "arraybuffer";
      ws.onopen = () => port.postMessage({ t: "status", ok: true });
      ws.onerror = () => port.postMessage({ t: "status", ok: false, text: "Could not reach the Aegis server. Start it with: python -m aegis.server" });
      ws.onclose = () => port.postMessage({ t: "closed" });
      ws.onmessage = e => {
        let msg; try { msg = JSON.parse(e.data); } catch { return; }
        if (msg.type === "evidence") { chrome.tabs.create({ url: base + msg.url }); return; }
        try { port.postMessage({ t: "state", msg }); } catch { /* page went away */ }
      };
    } else if ((m.t === "v" || m.t === "a") && ws && ws.readyState === 1) {
      const bytes = b64ToBytes(m.b64), buf = new Uint8Array(9 + bytes.length);
      buf[0] = m.t === "v" ? 1 : 2; new DataView(buf.buffer).setFloat64(1, m.ts, false); buf.set(bytes, 9);
      ws.send(buf);
    } else if (m.t === "cmd" && ws && ws.readyState === 1) {
      ws.send(JSON.stringify(m.cmd));
    } else if (m.t === "stop") {
      ws && ws.close();
    }
  });
  port.onDisconnect.addListener(() => { try { ws && ws.close(); } catch { /* already closed */ } });
});
