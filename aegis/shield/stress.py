"""Stress test: feed the original and the protected photo to a real face swapper and measure the result.

The question answered is concrete: *when someone swaps your photo onto a target image, how much of you
survives?* Identity is judged by every encoder available (the attacked one and the held-out ones) by
comparing the swapped face to your original photo.
"""

from __future__ import annotations

import numpy as np

from ..models import identity
from ..models.faces import get_analyzer
from ..models.swapper import swap_face


def stress_test(original: np.ndarray, shielded: np.ndarray, target: np.ndarray, attacked=("arcface",)) -> dict:
    fa = get_analyzer()
    encoders = identity.available_encoders()

    f_orig = fa.largest(original, with_landmarks=False, with_embedding=True, thresh=0.4)
    f_shield = fa.largest(shielded, with_landmarks=False, with_embedding=True, thresh=0.4)
    f_target = fa.largest(target, with_landmarks=False, with_embedding=True, thresh=0.4)
    if f_orig is None or f_shield is None:
        raise ValueError("No face found in your photo.")
    if f_target is None:
        raise ValueError("No face found in the target image.")

    out_plain = swap_face(original, f_orig, target, f_target)
    out_shield = swap_face(shielded, f_shield, target, f_target)

    victim = identity.embed_all(original, f_orig, encoders)
    target_ids = identity.embed_all(target, f_target, encoders)

    def judge(result: np.ndarray) -> dict:
        f = fa.largest(result, with_landmarks=False, thresh=0.3)
        if f is None:
            return {"face_found": False}
        e = identity.embed_all(result, f, encoders)
        return {"face_found": True,
                "similarity_to_you": {k: round(v, 3) for k, v in identity.cosine(victim, e).items()},
                "similarity_to_target": {k: round(v, 3) for k, v in identity.cosine(target_ids, e).items()}}

    return {
        "encoders": [{"key": k, "role": "attacked" if k in attacked else "held-out"} for k in encoders],
        "unprotected": judge(out_plain),
        "protected": judge(out_shield),
        "images": {"unprotected": out_plain, "protected": out_shield},
    }
