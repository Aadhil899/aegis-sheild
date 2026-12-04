import cv2
import numpy as np
import pytest

from conftest import need


@need("scrfd", "landmarks68", "arcface")
def test_detect_landmarks_embed(astronaut):
    from aegis.models.faces import get_analyzer
    from aegis.models import identity
    fa = get_analyzer()
    f = fa.largest(astronaut, with_landmarks=True, with_embedding=True, thresh=0.4)
    assert f is not None and f.width > 60
    x1, y1, x2, y2 = f.bbox
    l = f.lmk68
    assert l.shape == (68, 3)
    assert (l[:, 0] > x1 - 0.2 * f.width).all() and (l[:, 0] < x2 + 0.2 * f.width).all()
    # same person after JPEG q60 and 0.6x resize stays recognisable; embeddings are unit length
    ok, enc = cv2.imencode(".jpg", cv2.resize(astronaut, None, fx=0.6, fy=0.6), [cv2.IMWRITE_JPEG_QUALITY, 60])
    small = cv2.imdecode(enc, 1)
    f2 = fa.largest(small, with_landmarks=False, with_embedding=True, thresh=0.3)
    assert f2 is not None
    assert abs(np.linalg.norm(f.embedding) - 1) < 1e-3
    assert float(f.embedding @ f2.embedding) > 0.8
    other = fa.largest(cv2.cvtColor(__import__("skimage").data.chelsea(), cv2.COLOR_RGB2BGR), with_embedding=True, thresh=0.2)
    assert other is None or float(f.embedding @ other.embedding) < 0.4
