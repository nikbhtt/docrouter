"""Pull plain text out of the file types an inbox usually holds."""
from __future__ import annotations

import email
import html
import re
from email import policy
from pathlib import Path

TEXT_TYPES = {".txt", ".md", ".csv", ".log"}
HTML_TYPES = {".html", ".htm"}
EMAIL_TYPES = {".eml"}
SUPPORTED = TEXT_TYPES | HTML_TYPES | EMAIL_TYPES

_TAG = re.compile(r"<(script|style)\b.*?</\1>|<[^>]+>", re.S | re.I)
_WS = re.compile(r"[ \t\r\f\v\u00a0\u2007\u202f]+")


def html_to_text(raw: str) -> str:
    return html.unescape(_TAG.sub(" ", raw))


def email_to_text(raw: bytes) -> str:
    msg = email.message_from_bytes(raw, policy=policy.default)
    parts = [str(msg.get("subject", ""))]
    body = msg.get_body(preferencelist=("plain", "html"))
    if body is not None:
        content = body.get_content()
        parts.append(html_to_text(content) if body.get_content_type() == "text/html" else content)
    for att in msg.iter_attachments():
        if att.get_content_type().startswith("text/"):
            parts.append(att.get_content())
    return "\n".join(parts)


def read_text(path: str | Path) -> str:
    """Return normalised text, or raise ValueError for an unsupported file type."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in EMAIL_TYPES:
        text = email_to_text(p.read_bytes())
    elif ext in HTML_TYPES:
        text = html_to_text(p.read_text(encoding="utf-8", errors="replace"))
    elif ext in TEXT_TYPES:
        text = p.read_text(encoding="utf-8", errors="replace")
    else:
        raise ValueError(f"unsupported file type: {ext or '(none)'}")
    return "\n".join(_WS.sub(" ", line).strip() for line in text.splitlines() if line.strip())
