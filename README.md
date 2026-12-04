# Aegis Shield

Two-way defence against face-swap and voice-clone fraud, running on your own computer.

See [docs/PROBLEM_STATEMENT.md](docs/PROBLEM_STATEMENT.md) for the problem this project solves and how each requirement maps to code and tests.

- **Protect** a photo or a voice clip before you post it. It adds a change that is hard to see or hear but that confuses the identity models inside real face-swappers and voice cloners, then signs the file with a real C2PA Content Credential.
- **Scan** a video for signs of a swapped face: a trained fake-face classifier, face-versus-scene sharpness, blinking, lip-sync and skin-colour pulse, each weighted by how clean its data is. An analysis layer collects evidence first, publishes a result, then keeps re-analysing and publishing updates, so the reading firms up while the file is read instead of sitting on thin or conflicting evidence (see below). For a live call, use the browser extension, which streams into the same analyser.
- **Verify** a file's signature and history, and check the signed evidence bundles the scanner exports.

Everything is computed by real models on real data. Nothing in the interface is a placeholder number. Where a cue is weak, the interface says so.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build; install all three together
pip install -r requirements-ml.txt
python scripts/fetch_models.py --skip-swapper      # face, voice and detector weights, checked against pinned SHA-256
python -m aegis.server                             # http://127.0.0.1:8765
```

The first page load shows which engines are installed. Missing ones can be installed from **Engines** in the sidebar. Weights are never bundled: they come from their publishers (InsightFace, facenet-pytorch, OpenCV Zoo, Resemblyzer, TaoRuijie, selimsef, clovaai).

Use Python 3.12 or 3.13 (3.14 has no wheels for onnx or Pillow yet) and needs ffmpeg (or `imageio-ffmpeg`). A GPU is used if PyTorch finds one; on two CPU cores a photo takes about a minute and a short video scans at about half real time.

### Demo tips

- The server loads and warms the engines Scan and Protect-photo need at start-up, and a loading screen shows its progress. The held-out judges (FaceNet, SFace, ECAPA) load on first use. Start it a minute before you record.
- **Scan speed**: the slow step is the neural face check. The Scan page has a Fast / Balanced / Thorough control (a spot check every 3, 2 or 1 s of video); Balanced is the default.
- Put your own demo photos, voice clips and videos in `samples/`. They appear as one-click "Or try a sample" buttons on the drop zones.
- The progress bar shows the real optimisation step and the time left. **Fast** (15 steps) takes roughly half as long as **Balanced** (30). Check the protection you give up with `scripts/benchmark_cloak.py` before choosing it.

### Browser extension

`chrome://extensions` → Developer mode → Load unpacked → `extension/`. Click its icon on a call page, choose **Pick a video on this page**, then click the participant's video. See `extension/README.md`.

### Tests

```bash
pip install -r requirements-dev.txt
pytest -m "not slow"     # seconds
pytest                   # also runs the cloak optimisers on real models
node --test tests/js/ui.test.mjs   # front-end helper tests (Node 22+, no install)
```

Tests use real models and skip, rather than fake, anything whose weights are missing.

## How a result is published

`aegis/forensics/layer.py` sits between the analyser and anything that shows a result. Raw cue readings change every
frame and early on rest on very little data, so they are never shown as a verdict.

1. **Collect.** For about 8 s of footage with a usable face, nothing is published. The page shows how far collection has got.
2. **Publish.** The cues are read once over the evidence so far, fused, and published as reading 1. If a face never shows up, a result is still published after 20 s and says why there was not enough to go on.
3. **Refine.** New readings follow every 6 s of footage once a result is settled, and every 3 s while it is thin, conflicting or still moving.

Every published reading carries a status: **settled** (enough evidence, cues agree, the last two readings agree),
**preliminary**, **not enough evidence yet** (with the reason: face too small, turned away, not visible) or **cues disagree**.
The published band changes only after two readings in a row agree on a new band, except that a "not enough evidence"
placeholder is replaced at once by the first reading that has enough. During a scan the Scan page shows the latest reading
while the file is read, and a row of every reading afterwards. The final scan result still uses the whole file.

The timings above are design settings (`LayerConfig`), not values tuned on data. `tests/test_layer.py` checks the rules with
scripted readings and `tests/test_layer_analyzer.py` with synthetic frame records; no real clip has been used to tune them.

## What was measured

See `docs/EVALUATION.md` for the full tables, the exact commands, and the limits. In short:

- Image cloak: on four public photos swapped by the real inswapper_128, the swapped face's ArcFace similarity to the source fell from about 0.88 to below 0, and it also fell on two encoders the cloak never targeted (FaceNet 0.71 → 0.28, SFace 0.75 → 0.18). Four photos, one swapper family: an effect size, not a rate.
- Voice cloak: on one 11 s clip it lowers the match of the targeted speaker encoder (GE2E) and a held-out one (ECAPA-TDNN) from 1.0 to between 0.54 and 0.67, including after Opus, MP3 and AAC. ECAPA's value is still close to its same-speaker level (0.64), and no voice cloner was run end to end, so this is a measurement of encoders, not proof against cloning.
- Early warning in the extension: on a 260 px face the amber heads-up fired about 1.5 s into a swapped clip and never fired on the real clip. It needs a large face, and it is a hint, not a verdict.
- Detector: on one paired real/swapped clip the neural check separates the two at AUC 0.82 and the sharpness cue at 0.80 to 0.87 on large faces, but the sharpness cue is a coin flip below 100 px. The scan flags a stretch of the swapped clip and calls neither clip overall. Treat every cue as a hint.

## Layout

```
aegis/models/       face pipeline (SCRFD, 68-point landmarks, ArcFace), identity encoders, swapper, speaker encoders, fake-face classifier, registry
aegis/shield/       image cloak, voice cloak, differentiable JPEG, evaluation, swapper stress test
aegis/provenance/   C2PA signing and reading, local certificate authority, perceptual-hash registry
aegis/forensics/    signals (pulse, blink, lip-sync), analyser, spatial cue, fusion, analysis layer, liveness
aegis/evidence/     signed evidence bundles
aegis/server/       FastAPI app and job runner
frontend/           the web UI (no build step)
extension/          Chrome extension (Manifest V3)
scripts/            model fetch, red-team clip generator, benchmarks
tests/
```

## Responsible use

Use it on your own media and on calls you take part in. A clean result is never proof that media is authentic, and a flag is a reason to verify through a second channel, not a finding. The cloak was tested against specific tools and will not stop every one. The swapper weights are licensed for non-commercial research and are used only as a test fixture.

## Forensic Fingerprint

The existing local registry now also stores forensic file and perceptual fingerprints for original images and videos.
It is available in the **Fingerprint** section of the web UI and by API.

### Methods

- **Exact match:** SHA-256 of the original uploaded file bytes.
- **Images:** a 64-bit DCT perceptual hash computed from normalized grayscale data, compared with Hamming distance.
- **Videos:** readable frames sampled at a configurable interval, each represented by a 64-bit perceptual hash and timestamp.
- **Partial reuse:** two or more matching sampled frames, or a sustained sequence of matching frames, are reported only as partial or inconclusive evidence.
- No match or insufficient evidence is not converted into a similarity score.

The default thresholds are 8 bits for strong perceptual similarity and 14 bits for partial image/frame similarity. They are documented in each API response and configurable through `AEGIS_FINGERPRINT_STRONG_DISTANCE`, `AEGIS_FINGERPRINT_PARTIAL_DISTANCE`, `AEGIS_FINGERPRINT_VIDEO_INTERVAL`, and `AEGIS_FINGERPRINT_VIDEO_MAX_FRAMES`.

Fingerprint matching indicates visual or byte-level similarity. It does not prove authenticity, authorship, creator identity, or distribution history.

### API

```text
POST   /api/fingerprint/register
POST   /api/fingerprint/inspect
GET    /api/fingerprint/records
GET    /api/fingerprint/records/{registration_id}
DELETE /api/fingerprint/records/{registration_id}
```

Registration and inspection accept multipart `file` uploads. Registration also accepts optional `title` and `creator` form fields.
Supported image formats are JPG, PNG and WebP. Supported video formats are MP4, MOV and WebM.

Uploads are limited to 600 MB by default, must decode successfully, and are written only to temporary directories before processing.
Stored fingerprint records remain in the existing `DATA_DIR/registry.db`; uploaded originals are stored only in a private registration directory for list/detail support and are removed on deletion.

### Testing

```bash
python -m compileall -q aegis scripts tests
python -m pytest tests/test_fingerprint.py
python -m pytest -m "not slow"
```

The fingerprint tests use real OpenCV encoding/decoding and temporary SQLite registries. They cover exact, resized and recompressed images, different/corrupted/empty files, exact/re-encoded/partial/different videos, duplicate registration, retrieval, deletion, API validation and JSON serialization.

## Evidence Vault & Forensic Reports

The **Evidence Vault** preserves real uploaded image and video bytes under `DATA_DIR/evidence/<evidence-id>/` using
unique internal storage names. It extends the existing `registry.db` SQLite database with evidence records and an
append-only custody event chain. No vault report is created from dummy or hardcoded evidence.

### Preservation and integrity

- Original bytes are copied unchanged to controlled storage.
- SHA-256 is calculated from the original upload and stored with the evidence ID.
- Integrity verification recalculates SHA-256 and returns `INTACT`, `MODIFIED`, `UNAVAILABLE`, or `INCONCLUSIVE`.
- A matching SHA-256 proves byte identity only, not authenticity or authorship.
- Detection, fingerprint, and C2PA results are attached only when actual module results exist.

### Chain of custody

Each custody event contains an event ID, evidence ID, event type, UTC timestamp, optional actor, description,
previous event hash, and current canonical-hash. Event hashes use canonical sorted JSON serialization and link
to the previous hash. Chain verification detects modified event fields or broken previous-hash links.
The system is tamper-evident, not tamper-proof or legally certified.

Deletion is audit-preserving: the original bytes are removed and the evidence status becomes `DELETED`, while metadata
and the existing custody timeline remain available. Deleted evidence reports integrity as `UNAVAILABLE`.

### API

```text
POST   /api/evidence/preserve
GET    /api/evidence
GET    /api/evidence/{evidence_id}
GET    /api/evidence/{evidence_id}/integrity
GET    /api/evidence/{evidence_id}/timeline
GET    /api/evidence/{evidence_id}/report
GET    /api/evidence/{evidence_id}/report/json
DELETE /api/evidence/{evidence_id}
```

Preservation accepts an image or video multipart upload plus optional `description` and `scan_id` fields.
PDF reports use ReportLab and contain evidence details, actual integrity/detection/fingerprint/C2PA fields,
chain-of-custody events, limitations, and a disclaimer. JSON reports contain the same structured data.

### Testing

```bash
python -m compileall -q aegis scripts tests
python -m pytest tests/test_evidence_vault.py
python -m pytest tests/test_fingerprint.py
python -m pytest -m "not slow"
```

Evidence tests create real temporary files and records, verify SHA-256 changes, tamper with chain event fields,
generate real PDF bytes and JSON reports, and exercise the HTTP API.
