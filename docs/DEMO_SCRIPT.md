# Three-minute demo script

Start the server a minute early so the engines are warm (the loading screen shows this). Record the screen at 1080p and speed up the waits, with a small "sped up" label on screen.

Prepare before recording: one clear photo of yourself in `samples/`, one swapped clip and its real original (see `docs/EVALUATION.md`), a short voice clip, and, for the extension part, a second person on a call page.

| Time | Show | Say |
| --- | --- | --- |
| 0:00 | The loading screen filling, then Protect | "A 10-second voice note and a few photos are enough to fake you. Aegis defends before you post and detects while you talk. It runs on your own computer, so nothing is uploaded." |
| 0:20 | Protect: click your sample, choose **Fast**, press Protect. Speed up the wait. | "It attacks the identity model that real face-swappers use, and it stays inside the face so it looks normal." |
| 0:50 | The result: before and after slider, then the red-team table | "I ran a real face-swapper on the original and the protected photo. The swapped face matches me far less on all three recognition models, including two the cloak never targeted. Four photos, one swapper family, so it is partial protection, not a guarantee." |
| 1:20 | Verify: the signed file, then an edited copy | "The file carries a real Content Credential. Edit one pixel and it reports tampering. A screenshot strips it, so a perceptual hash registry still recognises the photo." |
| 1:45 | Scan: the swapped clip. Show the "Collecting evidence" counter, the first published reading, then the readings updating, then the flagged seconds and face outline | "The detector first collects evidence, then publishes a result and keeps re-analysing, so the reading firms up while the file is read. It says inconclusive overall on this clip, because its cues are weak on small faces. It points at where to look and never says a video is authentic." |
| 2:15 | Browser extension on a call page: pick the participant's video, then the random liveness challenge with a second person | "On a call the badge counts the evidence it has collected, then shows a result and updates it every few seconds. It tells you when evidence is thin or the cues disagree. The random challenge asks for three actions. A pass is not proof, a failure is a reason to verify another way." |
| 2:45 | The results chart and the roadmap slide | "Every number here was measured, and the limits are on the slide. Next: prove the detector on wider video, harden the cloak, and test voice against a real cloner." |

Avoid saying: that it catches every fake, that the voice cloak stops cloners (none was tested), or that a verdict arrives in one second (the face outline appears in about 1.4 s, the first result needs about 8 s of usable footage).
