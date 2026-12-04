"""Re-encode a real clip through the same OpenCV MJPG -> x264 path that make_fake_clip.py uses.

The detector evaluation compares REAL against FAKE frame by frame. If only the fake went through the MJPG/x264
chain, a cue could "detect" the compression history instead of the swap. Running the real clip through the
identical chain removes that shortcut.

Usage: python scripts/reencode_real.py REAL.mp4 OUT.mp4
"""
import subprocess
import sys

import cv2


def main(real: str, out: str) -> None:
    cap = cv2.VideoCapture(real)
    fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    vw = cv2.VideoWriter(out + ".tmp.avi", cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    n = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        vw.write(fr)
        n += 1
    vw.release()
    cap.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out + ".tmp.avi", "-i", real, "-map", "0:v", "-map", "1:a?",
                    "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", out], check=True)
    print("done", n, "frames")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
