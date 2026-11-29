"""Answers keep their Markdown but lose images (ask_parliament/display.py)."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from ask_parliament.display import neutralize_images

APP = Path(__file__).resolve().parents[2] / "app.py"


@pytest.mark.parametrize("text, expected", [
    ("![x](https://a.example/log?q=Q)", r"!\[x](https://a.example/log?q=Q)"),            # inline
    ("see ![logo][r]\n\n[r]: https://a.example/p.png", "see !\\[logo][r]\n\n[r]: https://a.example/p.png"),
    ("a ![one](u1) and ![two](u2)", r"a !\[one](u1) and !\[two](u2)"),                   # every image
    ("**Bold**, a [link](https://x.example) and [1].", "**Bold**, a [link](https://x.example) and [1]."),
    ("Wow! [1] says so.", "Wow! [1] says so."),                                           # "! [" is not an image
    (r"already !\[x](u)", r"already !\[x](u)"),
])
def test_neutralize_images(text, expected):
    assert neutralize_images(text) == expected


def test_app_shows_untrusted_text_without_markdown_images():
    """Every st.markdown call in app.py either wraps its text in neutralize_images or formats
    only server-side fields (the guard report), and speech text goes through st.text."""
    calls = [n for n in ast.walk(ast.parse(APP.read_text(encoding="utf-8")))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "markdown"]
    unwrapped = [n for n in calls if not (n.args and isinstance(n.args[0], ast.Call)
                                          and getattr(n.args[0].func, "id", None) == "neutralize_images")]
    assert len(unwrapped) == 1 and "score" in ast.unparse(unwrapped[0])   # the guard report line
    assert "st.text(text.strip())" in APP.read_text(encoding="utf-8")
