# Problem statement and requirements traceability

**Deepfake Shield & Live Fake-Media Detector.** A dual-defence platform that poisons media against AI cloning and detects deepfakes live in video calls.

**Problem.** A 10-second voice note or a few public photos are enough to build a convincing fake video or cloned voice, used to cheat families, impersonate bosses on calls or spread false news. Checking after a fake has gone viral is too late. People need two defences: protect real photos, videos and voices before sharing them, and detect fake faces and cloned voices live.

**Scenario.** (1) A creator runs a photo and voice clip through Shield Studio before posting. It looks and sounds normal to people, adds an invisible protective layer and a tamper-proof stamp, so face-swappers and voice cloners produce broken output. (2) During a live call a scammer uses a cloned voice and swapped face. The browser tool alerts within a second and highlights the suspicious seconds and face regions.

## Traceability

| Requirement | Where it is implemented | Verified by | Status |
|---|---|---|---|
| Protect a photo before posting, invisible to humans | `aegis/shield/image.py` (`cloak_image`), Protect view `frontend/js/protect.js` | `tests/test_shield.py::test_image_cloak_respects_budget_and_hurts_the_target_encoder` | Implemented |
| Protect a voice clip, inaudible to humans | `aegis/shield/audio.py` (`cloak_voice`) | `tests/test_shield.py::test_voice_cloak_snr_floor_and_length` | Implemented |
| Tamper-proof stamp | `aegis/provenance/c2pa_sign.py` (`sign_file`), Verify view | `tests/test_provenance.py::test_sign_read_and_tamper` | Implemented |
| Cloners produce broken output on protected media | Cloak optimises against real face and speaker encoders | `tests/test_shield.py`, `scripts/benchmark_cloak.py` | Implemented; strength against newer cloners is not guaranteed |
| Detect fake faces and cloned voices | `aegis/forensics/` (fake-face classifier, sharpness, blink, lip-sync, pulse, speaker) | `tests/test_signals.py`, `tests/test_layer.py`, `tests/test_layer_analyzer.py` | Implemented |
| Live detection in a video call, in the browser | `extension/` streams to `/ws/live` in `aegis/server/app.py` | `tests/test_server.py` | Implemented |
| Alert when a call turns suspicious | band change to suspicious or strong raises an alert in `/ws/live` | `tests/test_layer.py` | Implemented; the one-second latency has not been measured here |
| Highlight the exact suspicious seconds | `frontend/js/scan.js` flagged segments and timeline | `tests/test_layer_analyzer.py` | Implemented for scanned files |
| Highlight suspicious face regions | Backend sends each face's outline and a local face-versus-scene score (`aegis/server/app.py` `/ws/live`, `aegis/forensics/analyzer.py`). The extension (`extension/content.js`) and Scan view (`frontend/js/scan.js`) draw the outline on the video, dashed with a text label when the face looks softer or differently textured than the scene | `tests/js/ui.test.mjs` (cue wording and thresholds), `tests/test_frontend_static.py` | Implemented for the whole face. It does not mark sub-regions such as the jaw edge, and the drawing itself has not been tested in a browser |
| Share evidence of a fake | Evidence Vault, live evidence export `/api/live-evidence/{id}` | `tests/test_evidence_vault.py`, `tests/test_server.py` | Implemented |
| Runs locally, media stays private | Server binds to 127.0.0.1, Host and Origin checks | `tests/test_server.py` | Implemented |
