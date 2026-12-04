# Aegis Shield browser extension

Checks one participant's video on a web call (Meet, Teams, Zoom web, or any page with a `<video>`) for face-swap and voice-clone cues.
Analysis runs on your own computer: the extension only captures frames and sound from the video you pick and sends them to the local server.

1. Start the server: `python -m aegis.server`
2. Chrome: `chrome://extensions` → Developer mode → Load unpacked → choose this `extension` folder.
3. On the call page, click the Aegis icon → **Pick a video on this page**, then click the participant's video.

It uses `activeTab`, so it only touches a page after you click the icon, and it holds no broad site access.
Limits: it reads the top page and same-origin frames; sites that serve video cross-origin without CORS cannot be read; the call's own audio is never altered.

## Early warning

While the full verdict needs several seconds of clean footage, the badge turns to **Early warning** after about two to three seconds when the face looks much softer than the scene around it (and the neural check does not disagree). It needs a face roughly 110 px wide or larger in the video's own resolution, and it is a hint, never a verdict. The extension sends frames up to 720 px wide.

## How a result is published

The badge does not show raw readings. A server-side analysis layer first **collects evidence** for about eight seconds of
footage with a usable face (the badge counts it: `Aegis: collecting 3/8 s`), then **publishes** a first result, and keeps
**re-analysing**: a new reading every few seconds, sooner while the evidence is thin or the cues disagree. The badge says
which of these it is:

| Badge suffix | Meaning |
| --- | --- |
| `collecting 3/8 s` | Not enough footage yet. No result is shown. |
| `(preliminary)` | A result is published, but it is still thin or still moving. |
| `(needs more evidence)` | Not enough usable evidence yet. The panel says why: face too small, turned away, not visible. |
| `(cues disagree)` | Usable cues point in opposite directions. It keeps collecting before calling it either way. |
| no suffix | Settled: enough evidence, and the last two readings agree. |

The published band changes only after two readings in a row agree on the new band, so one noisy reading cannot flip it.
The amber **Early warning** still appears after two to three seconds, before the first result; it is a hint, not a result.
