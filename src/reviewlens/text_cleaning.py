import html
import re

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_HTML_RE = re.compile(r"<[^>]+>")
_NON_TEXT_RE = re.compile(r"[^a-zA-Z0-9' ]+")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize an individual review while preserving useful word structure."""
    if not isinstance(text, str):
        return ""

    text = html.unescape(text)
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" URL ", text)
    text = text.lower()
    text = _NON_TEXT_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()
