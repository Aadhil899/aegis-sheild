# Evaluation

Everything here was measured on a two-core CPU machine with real models and real media. The samples are small, so each number is an effect size, not a rate. Where a result is weak, it says so.

The test photos and clips are not shipped with the project. Use your own, and use only media you have the right to use. The swapper (`inswapper_128`) is licensed for non-commercial research and is used here only as a test fixture.

## Setup

```bash
pip install -r requirements.txt -r requirements-ml.txt -r requirements-dev.txt
python scripts/fetch_models.py            # includes the 555 MB swapper, which the cloak benchmark needs
export AEGIS_HOME=$PWD/.aegis             # optional: where weights, keys and the registry live
pytest                                    # the analysis-layer tests need no weights; the rest use real models and skip if weights are missing
```

## 1. Photo cloak against a real swapper

Each photo S is cloaked, then S and cloaked(S) are swapped onto the next photo in the list with `inswapper_128`. Three identity encoders then score how much the swapped face still looks like S. Cloak settings: strength 8 (grey levels), 30 steps. The first cloak targets ArcFace only; the second targets ArcFace and FaceNet. SFace is never targeted.

```bash
python scripts/benchmark_cloak.py bench.json photo1.jpg photo2.jpg photo3.jpg photo4.jpg
```

Mean similarity of the swapped face to the source photo, with the range over the four photos in brackets (1 is the same face):

| Encoder | Original photo | ArcFace cloak | ArcFace + FaceNet cloak |
| --- | --- | --- | --- |
| ArcFace R50 | 0.88 (0.85 to 0.90) | −0.13 (−0.36 to 0.08) | 0.03 (−0.19 to 0.23) |
| FaceNet (VGGFace2) | 0.71 (0.67 to 0.78) | 0.28 (−0.00 to 0.48) | 0.09 (−0.16 to 0.39) |
| SFace | 0.75 (0.71 to 0.77) | 0.18 (0.02 to 0.35) | 0.25 (0.06 to 0.40) |

What this shows:

- The similarity fell on all three encoders, including two the ArcFace-only cloak never targeted.
- The ArcFace-only cloak was strongest on ArcFace. Adding FaceNet pulled FaceNet down further, weakened the ArcFace drop a little, and did not help SFace. The ensemble is a trade, not an upgrade.
- SFace's same-person cosine threshold is 0.363. With the ensemble, one of four photos stayed above it (0.40), and one more with the ArcFace-only cloak came close (0.35). Protection on encoders the cloak never saw is partial.

What it does not show: four photos, one swapper family. A retrained swapper, a diffusion-based editor, or an attacker who denoises or upscales first may be unaffected. The cloak travelled through resize, blur, noise and JPEG during optimisation, but it has not been tested against purification.

### Visibility

One photo, strength 8, 30 steps, ArcFace only:

| Metric | Value |
| --- | --- |
| PSNR, whole image | 44.1 dB |
| PSNR, face region | 33.3 dB |
| SSIM, face region | 0.94 |
| Largest change at any pixel | 11 of 255 levels |
| Pixels changed at all | 8.8% |

The bound on any pixel is 1.4 × strength (texture-weighted: flat skin gets about half the strength, hair and brows up to 1.4 times it). These metrics approximate visibility; they do not replace looking at the result.

## 2. Voice cloak

One 11 s speech clip, default settings, 80 steps, speech-envelope-shaped perturbation, signal-to-noise 23.2 dB (target 22 dB). GE2E is the encoder the cloak attacked. ECAPA-TDNN is held out. Each row is a real round trip: the protected and original files go through the codec with `ffmpeg`, then each is compared with the original voice.

| Condition | GE2E, original | GE2E, protected | ECAPA, original | ECAPA, protected |
| --- | --- | --- | --- | --- |
| As shared (WAV) | 1.00 | 0.59 | 1.00 | 0.58 |
| Opus 24 kbps (voice-note style) | 1.00 | 0.65 | 0.98 | 0.57 |
| Opus 16 kbps | 1.00 | 0.67 | 0.96 | 0.54 |
| MP3 128 kbps | 1.00 | 0.59 | 1.00 | 0.58 |
| MP3 64 kbps | 1.00 | 0.59 | 1.00 | 0.57 |
| AAC 64 kbps | 1.00 | 0.59 | 1.00 | 0.56 |
| Purification: added noise (30 dB SNR) | 0.94 | 0.66 | 0.87 | 0.58 |

For scale, two halves of the same person's speech score 0.79 on GE2E and 0.64 on ECAPA. So the held-out value (0.54 to 0.58) is only a little below the same-speaker level, and the GE2E value is a measurement of the encoder the cloak was built against.

What it does not show: no voice cloner was run end to end, so this measures speaker encoders, not whether a clone sounds wrong. One voice, one clip. The AASIST anti-spoofing model gave 0.42, 0.07, 0.23 and 0.00 on real speech segments, so it never counted in a verdict. It has since been removed from the project: it only added time to every scan.

## 3. Detector

### Data

A real clip is re-encoded through the same OpenCV MJPG → x264 path as the fake, so compression history cannot give the swap away. The fake replaces every large face with `inswapper_128`. Frames are compared index for index.

```bash
python scripts/reencode_real.py real.mp4 real_reenc.mp4
python scripts/make_fake_clip.py real.mp4 source_face.jpg fake.mp4        # writes fake.mp4.labels.json
python scripts/eval_forensics.py real_reenc.mp4 fake.mp4 fake.mp4.labels.json --neural
```

112 paired frames had a usable face in both clips. 94 of them were 70 to 100 px wide, 14 were 140 px or wider.

### Neural face check (DFDC EfficientNet-B7)

Unpaired AUC, P(swapped scores higher than real):

| Face width | Real frames | Swapped frames | AUC | Median, real | Median, swapped |
| --- | --- | --- | --- | --- | --- |
| 70 px and wider | 28 | 30 | 0.82 | 0.28 | 0.82 |
| 70 to 110 px | 24 | 25 | 0.86 | 0.15 | 0.82 |
| 110 px and wider | 4 | 5 | 0.50 | 0.73 | 0.79 |

On large faces the model scored real faces high as well, which is why the neural cue is weighted at 1.2 and can never push a verdict to "strong" on its own.

### Face-versus-scene sharpness

AUC, P(a swapped face scores higher than a real one), over frames paired by index:

| Face width | Frames | Softness | Noise ratio | Band ratio |
| --- | --- | --- | --- | --- |
| 70 to 100 px | 94 | 0.47 | 0.49 | 0.56 |
| 140 px and wider | 14 | 0.84 | 0.80 | 0.87 |

At 70 to 100 px these are a coin flip, so the cue counts only from 110 px and reaches full strength at 160 px. The 14 large-face frames come from one contiguous shot, so the high AUC is a hint, not a result. The measured values seed a prior in `aegis/forensics/spatial.py`. A fourth feature (edge jump) pointed the opposite way and was dropped.

### Whole-clip scan

Both clips scanned through the analyser (the same one the browser extension streams into):

| Clip | Verdict | Fused score | Flagged stretches |
| --- | --- | --- | --- |
| Real, re-encoded | Inconclusive | −0.44 | none |
| Swapped | Inconclusive | 0.33 | 4 to 7 s (neural +0.28 to +0.73 against −0.4 to −0.95 on the real clip; sharpness +0.64 at 1 to 4 s against −0.42) |

The detector does not call this swap. It points at where to look.

### Early warning in the browser extension

The extension shows an amber "Early warning" banner before a verdict is possible. It uses only the two fast cues: face-versus-scene sharpness can raise it alone, and the neural check needs sharpness to agree, because the neural check also scored real large faces high. It needs two readings in a row, and it never changes the verdict band.

Replayed through the live socket at real-time pace, with frames sent at 720 px wide:

| Clip | Face width | First sharpness reading | Early warning | Verdict |
| --- | --- | --- | --- | --- |
| 12 s swap onto a 720 × 1280 clip | about 260 px | 1.5 s | active from 1.5 s | inconclusive |
| The same clip, real | about 260 px | 1.0 s | never | inconclusive |
| Earlier small-face pair, swapped | 70 to 100 px | 1.4 s | 15.2 s, same moment as the alert | alert at 15.2 s |
| Earlier small-face pair, real | 70 to 100 px | 1.8 s | never | inconclusive |

If the early warning holds for 4 s without a 1.5 s gap, the extension shows it as **Suspicious (preliminary)** in red, with the time it has held. On the swapped 260 px clip this happened at 6.0 s (early warning at 1.7 s); neither real clip ever reached it. The verdict band itself is unchanged.

Frame width matters. The same swapped clip sent at 480 px wide gave a sharpness reading of +0.08 (blind), at 640 px +0.52 and at 720 px +0.62, so the extension (and the dashboard's former Live page) sends up to 720 px. The warning is therefore only as early as the face is large: below about 110 px the sharpness cue is switched off. Analysis ran at 1.7 to 2.7 frames per second on this 720 × 1280 clip with two CPU cores. One swap clip and one real clip, so treat this as a check that it works, not a measured false-alarm rate.

### Analysis layer

The layer (`aegis/forensics/layer.py`) decides when a reading may become a published result: collect, publish, refine, with
hysteresis and a status on every reading (see the README). It has been checked on scripted cue readings and on synthetic frame
records driven through the real cue code, not on real clips. The timings (8 s to collect, a reading every 6 s, or every 3 s while thin
or conflicting) are design settings. Nobody has yet measured, on real swapped and real clips, how often a settled result is wrong,
or how much sooner the first result arrives than the old per-frame verdict did.

### Signal checks on synthetic input

| Cue | Test | Result |
| --- | --- | --- |
| Skin-colour pulse | Synthetic face colour with a known rate, noise 0.15 | Rate recovered within 0.2 bpm |
| Skin-colour pulse | Pulse versus no pulse, rising noise | Separated at noise 0.3 and below, not at 0.6 and above |
| Blink | Synthetic eye-aspect-ratio dips | 5 of 5 found |
| Lip-sync | Matched against shifted audio | z = 11.1 matched, −1.2 mismatched |

These are synthetic signals, not real video, so they test the maths and not the cue's value on real calls.

### Speed (two CPU cores, no GPU)

These timings were measured before the AASIST removal, the lazy loading of the held-out judges and the Fast / Balanced /
Thorough neural-check setting, and have not been re-measured since.

| Step | Time |
| --- | --- |
| Face detection (SCRFD), per frame run | about 230 ms |
| 68 landmarks, per face | about 130 ms |
| Live analysis rate | 5.5 to 7 frames per second |
| Face outline first drawn | 1.4 s |
| First counted reading | 2.3 s |
| First alert on the swapped clip | 15.3 s |
| A 9 s clip scanned | 15 to 18 s |
| Photo cloak, 30 steps | about a minute |
| 11 s voice cloak | about 10 s |

The one-second goal in the original brief holds for finding and outlining the face, not for a verdict. A verdict needs several seconds of clean footage, and a cue with no clean data counts for nothing.

## 4. Provenance

- Signing and reading use `c2pa-python`: ES256, a local root certificate and a creator certificate. A file read back reports a valid but untrusted signer, because no public trust list vouches for a local root.
- Editing a signed file reports `assertion.dataHash.mismatch`. Re-encoding or a screenshot strips the credential entirely.
- Perceptual-hash registry, the fallback for stripped files: the same face re-encoded gives a Hamming distance of 2 to 8; different people give 26 to 36; the match threshold is 10. A small set of images only.

## Limits that apply to everything above

- Photo cloak: four photos, one swapper family, no purification attack tested.
- Voice cloak: one clip, encoders only, no voice cloner.
- Detector: one real and swapped clip pair, a handful of large-face frames, no false-positive rate on a wider set of videos, and no check across skin tones, ages or cameras.
- A clean scan is never proof that media is authentic, and a flag is a reason to verify through a second channel, not a finding.
