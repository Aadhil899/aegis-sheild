"""Fetch public sample media for trying the app (all from scikit-image's bundled test data; no downloads needed)."""
import sys
from pathlib import Path

import cv2
from skimage import data

out = Path(sys.argv[1] if len(sys.argv) > 1 else "samples")
out.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(out / "astronaut.jpg"), cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR))
print("wrote", out / "astronaut.jpg", "(public-domain NASA photo; a face about 90 px wide, small for the sharpness cue)")
