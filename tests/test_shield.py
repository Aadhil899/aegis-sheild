import cv2
import numpy as np
import pytest

from conftest import need


@need("scrfd", "arcface")
@pytest.mark.slow
def test_image_cloak_respects_budget_and_hurts_the_target_encoder(astronaut):
    pytest.importorskip("torch"); pytest.importorskip("onnx2torch")
    from aegis.models import identity
    from aegis.models.faces import get_analyzer
    from aegis.shield.image import CloakParams, cloak_image
    res = cloak_image(astronaut, CloakParams(eps=8.0, steps=8))
    assert res.image.shape == astronaut.shape and res.image.dtype == np.uint8
    d = np.abs(res.image.astype(int) - astronaut.astype(int))
    # per-pixel limit is eps * (0.5 + 0.9 * texture) <= 1.4 * eps: flat skin gets half the budget, hair and brows up to 1.4x
    assert d.max() <= 1.4 * 8.0 + 1, "perturbation must stay within the texture-weighted L-infinity budget (plus rounding)"
    assert d.max() > 0 and (d.max(axis=2) > 0).mean() < 0.5, "only a face-local region may change"
    fa = get_analyzer()
    f0 = fa.largest(astronaut, with_landmarks=False, with_embedding=True, thresh=0.4)
    f1 = fa.largest(res.image, with_landmarks=False, with_embedding=True, thresh=0.3)
    sim = 0.0 if f1 is None else float(f0.embedding @ f1.embedding)
    assert sim < 0.8, f"ArcFace similarity should fall, got {sim:.2f}"


@need("scrfd")
def test_diff_jpeg_close_to_real_jpeg():
    torch = pytest.importorskip("torch")
    from PIL import Image
    import io
    from aegis.shield.diffjpeg import diff_jpeg
    from skimage import data
    img = data.astronaut()[:256, :256]
    x = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255
    y = diff_jpeg(x, 75).clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255
    buf = io.BytesIO(); Image.fromarray(img).save(buf, "JPEG", quality=75)
    ref = np.array(Image.open(buf)).astype(float)
    assert np.abs(y - ref).mean() < 3.0


@need("ge2e")
@pytest.mark.slow
def test_voice_cloak_snr_floor_and_length():
    pytest.importorskip("torch")
    from aegis.shield.audio import VoiceCloakParams, cloak_voice
    sr = 16000
    t = np.arange(0, 4, 1 / sr)
    f0 = 120 + 20 * np.sin(2 * np.pi * 0.7 * t)
    x = sum(np.sin(2 * np.pi * np.cumsum(f0 * k) / sr) / k for k in range(1, 12)).astype(np.float32)
    x *= (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t) ** 2).astype(np.float32) * 0.1
    res = cloak_voice(x, sr, VoiceCloakParams(snr_db=22.0, steps=6))
    assert len(res.audio) == len(x)
    snr = 10 * np.log10(np.sum(x.astype(np.float64) ** 2) / np.sum((res.audio.astype(np.float64) - x) ** 2))
    assert snr >= 21.0 and abs(snr - res.snr_db) < 0.2, "the SNR floor must hold and be reported truthfully"
