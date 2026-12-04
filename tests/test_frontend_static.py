"""Static accessibility and efficiency checks on the UI shell. Standard library only, so they run anywhere."""
import re
from html.parser import HTMLParser
from pathlib import Path

FRONT = Path(__file__).resolve().parents[1] / "frontend"
INDEX = (FRONT / "index.html").read_text(encoding="utf-8")
CSS = (FRONT / "css" / "app.css").read_text(encoding="utf-8")
MAIN_JS = (FRONT / "js" / "main.js").read_text(encoding="utf-8")


class _Scan(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


def _tags():
    p = _Scan()
    p.feed(INDEX)
    return p.tags


def test_page_declares_language_viewport_and_title():
    tags = _tags()
    assert next(a for t, a in tags if t == "html").get("lang") == "en"
    assert "width=device-width" in next(a for t, a in tags if t == "meta" and a.get("name") == "viewport")["content"]
    assert re.search(r"<title>[^<]+</title>", INDEX)


def test_skip_link_is_first_focusable_and_targets_main():
    tags = _tags()
    first = next(a for t, a in tags if t in ("a", "button", "input"))
    assert first.get("class") == "skip-link" and first["href"] == "#main"
    assert any(t == "main" and a.get("id") == "main" for t, a in tags)


def test_landmarks_and_dialog_have_accessible_names():
    tags = _tags()
    assert any(t == "nav" and a.get("aria-label") for t, a in tags)
    assert any(t == "aside" and a.get("aria-label") for t, a in tags)
    dlg = next(a for t, a in tags if t == "dialog")
    assert dlg.get("aria-labelledby") and f'id="{dlg["aria-labelledby"]}"' in INDEX


def test_decorative_svgs_are_hidden_from_assistive_tech():
    svgs = re.findall(r"<svg\b[^>]*>", INDEX)
    assert svgs and all('aria-hidden="true"' in s for s in svgs)


def test_every_button_has_text_and_stylesheet_has_focus_and_motion_rules():
    assert "<button" in INDEX and not re.search(r"<button[^>]*>\s*</button>", INDEX)
    assert ":focus-visible" in CSS and "prefers-reduced-motion" in CSS and "min-height:44px" in CSS


def test_views_are_lazy_loaded_not_eagerly_imported():
    assert 'from "./protect.js"' not in MAIN_JS and 'from "./scan.js"' not in MAIN_JS
    assert MAIN_JS.count("import(") >= 5
    assert "seq !== routeSeq" in MAIN_JS          # a slow chunk must not overwrite a newer page


UI_JS = (FRONT / "js" / "ui.js").read_text(encoding="utf-8")
EXT_JS = (FRONT.parent / "extension" / "content.js").read_text(encoding="utf-8")


def test_dom_helper_has_no_raw_html_escape_hatch():
    """h() once accepted {html: ...} and assigned innerHTML; every view builds text nodes instead."""
    assert "innerHTML" not in UI_JS
    assert not re.search(r"\bhtml\s*:", "".join(p.read_text(encoding="utf-8") for p in (FRONT / "js").glob("*.js")))


def test_extension_face_labels_match_the_web_ui():
    """content.js cannot import modules, so it repeats faceCue's words; this stops the two drifting apart."""
    for label in ("Face looks softer or differently textured than the scene", "Face matches the scene",
                  "Face reading is unclear", "Face found, no reading yet"):
        assert label in UI_JS and label in EXT_JS
    assert "0.25" in UI_JS and "0.25" in EXT_JS
