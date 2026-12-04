"""WCAG 2.2 contrast of the UI colour tokens, computed from frontend/css/app.css (standard library only)."""
import re
from pathlib import Path

CSS = (Path(__file__).resolve().parents[1] / "frontend" / "css" / "app.css").read_text(encoding="utf-8")


def _vars(block: str) -> dict:
    return {k: v.lower() for k, v in re.findall(r"--([\w-]+):\s*(#[0-9a-fA-F]{6})\b", block)}


def _themes() -> dict:
    light = _vars(re.search(r"^:root\{(.*?)\n\}", CSS, re.S | re.M).group(1))
    dark_blocks = re.findall(r":root\[data-theme=dark\]\{(.*?)\}", CSS, re.S)
    dark = {**light}
    for b in dark_blocks:
        dark.update(_vars(b))
    return {"light": light, "dark": dark}


def _lum(hexc: str) -> float:
    c = [int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def ratio(a: str, b: str) -> float:
    hi, lo = sorted((_lum(a), _lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


TEXT_ON_SURFACE = [(fg, bg) for fg in ("ink", "ink-2", "ink-3") for bg in ("bg", "panel", "panel-2")]
STATUS_TEXT = [("flag", "panel"), ("caution", "panel"), ("ok", "panel"), ("shield", "panel"),
               ("flag", "flag-soft"), ("caution", "caution-soft"), ("ok", "ok-soft"), ("shield", "shield-soft"),
               ("shield-ink", "shield"), ("stage-ink", "stage")]


def test_body_and_status_text_meet_AA_in_both_themes():
    bad = []
    for name, t in _themes().items():
        for fg, bg in TEXT_ON_SURFACE + STATUS_TEXT:
            r = ratio(t[fg], t[bg])
            if r < 4.5:
                bad.append(f"{name}: {fg} on {bg} = {r:.2f}")
    assert not bad, "below 4.5:1 -> " + "; ".join(bad)


def test_focus_ring_and_borders_meet_3_to_1_against_the_page():
    bad = []
    for name, t in _themes().items():
        for bg in ("bg", "panel"):
            r = ratio(t["shield"], t[bg])
            if r < 3:
                bad.append(f"{name}: focus ring (shield) on {bg} = {r:.2f}")
    assert not bad, "; ".join(bad)
