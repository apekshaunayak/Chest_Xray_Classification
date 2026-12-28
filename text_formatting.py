"""Safe Markdown normalization and allowlisted rendering for web HTML and PDFs.

Handles raw and multiply-escaped Markdown (e.g. '###', '\\###', '**', '\\**', '*')
from both newly generated and already-saved AI explanations without mutating
database records or allowing XSS.
"""

import html
import re
from xml.sax.saxutils import escape as xml_escape

from markupsafe import Markup

# Collapse one or more backslashes preceding common Markdown syntax characters.
_ESCAPED_MD_RE = re.compile(r"\\+([#*_\-`\.!~>\[\]()])")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_UL_ITEM_RE = re.compile(r"^(?:[-*+•])\s+(.*)$")
_OL_ITEM_RE = re.compile(r"^(\d+)[.)]\s+(.*)$")
_HR_RE = re.compile(r"^(?:[-*_]\s*){3,}$")

_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_BOLD_STAR_RE = re.compile(r"\*\*([^*\n]+?)\*\*")
_BOLD_UNDER_RE = re.compile(r"__([^_\n]+?)__")
_ITALIC_STAR_RE = re.compile(r"(?<!\*)\*([^*\n]+?)\*(?!\*)")
_ITALIC_UNDER_RE = re.compile(r"(?<![A-Za-z0-9_])_([^_\n]+?)_(?![A-Za-z0-9_])")
_STRAY_BOLD_RE = re.compile(r"\*\*|__")
_STRAY_HEADING_PREFIX_RE = re.compile(r"^#{1,6}\s*")


def normalize_markdown(text):
    """Normalize line endings and unescape multiply-escaped Markdown symbols."""
    if not text:
        return ""
    s = str(text).replace("\r\n", "\n").replace("\r", "\n")
    for _ in range(3):
        updated = _ESCAPED_MD_RE.sub(r"\1", s)
        if updated == s:
            break
        s = updated
    # Remove any double spaces before newline left by stray escape cleanup
    s = re.sub(r"[ \t]+\n", "\n", s)
    # Collapse 3+ blank lines to at most 2
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _format_inline(raw_text, bold_open, bold_close, italic_open, italic_close, code_open, code_close, esc_fn):
    """Escape raw text FIRST, then convert safe inline Markdown tokens only."""
    # Protect inline code spans with placeholders before bold/italic transforms
    code_tokens = []

    def _stash_code(m):
        idx = len(code_tokens)
        code_tokens.append(f"{code_open}{esc_fn(m.group(1))}{code_close}")
        return f"\x00CODE{idx}\x00"

    escaped = esc_fn(raw_text)
    escaped = _INLINE_CODE_RE.sub(_stash_code, escaped)
    escaped = _BOLD_STAR_RE.sub(rf"{bold_open}\1{bold_close}", escaped)
    escaped = _BOLD_UNDER_RE.sub(rf"{bold_open}\1{bold_close}", escaped)
    escaped = _ITALIC_STAR_RE.sub(rf"{italic_open}\1{italic_close}", escaped)
    escaped = _ITALIC_UNDER_RE.sub(rf"{italic_open}\1{italic_close}", escaped)

    # Strip any remaining orphaned Markdown markers so raw '**', '###', or stray '*' never leak
    escaped = _STRAY_BOLD_RE.sub("", escaped)
    escaped = _STRAY_HEADING_PREFIX_RE.sub("", escaped)
    # Strip isolated leftover single asterisks used as broken emphasis (not inside code)
    escaped = re.sub(r"(?<!\w)\*(?!\w)|\*(?=\s|$)|(?<=^)\*", "", escaped)

    for idx, rendered in enumerate(code_tokens):
        escaped = escaped.replace(f"\x00CODE{idx}\x00", rendered)
    return escaped


def _format_inline_html(text):
    return _format_inline(
        text,
        "<strong>", "</strong>",
        "<em>", "</em>",
        "<code>", "</code>",
        lambda s: html.escape(s, quote=True),
    )


def _format_inline_pdf(text):
    return _format_inline(
        text,
        "<b>", "</b>",
        "<i>", "</i>",
        "<font name='Courier'>", "</font>",
        xml_escape,
    )


def _parse_blocks(text):
    """Parse normalized Markdown into simple typed blocks."""
    normalized = normalize_markdown(text)
    if not normalized:
        return []

    blocks = []
    lines = normalized.split("\n")
    para_lines = []
    list_type = None
    list_items = []

    def flush_para():
        nonlocal para_lines
        if para_lines:
            blocks.append(("p", para_lines))
            para_lines = []

    def flush_list():
        nonlocal list_type, list_items
        if list_type and list_items:
            blocks.append((list_type, list_items))
        list_type = None
        list_items = []

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            flush_para()
            flush_list()
            continue

        if _HR_RE.match(stripped):
            flush_para()
            flush_list()
            continue

        hm = _HEADING_RE.match(stripped)
        if hm:
            flush_para()
            flush_list()
            level = len(hm.group(1))
            blocks.append(("h", (level, hm.group(2).strip())))
            continue

        um = _UL_ITEM_RE.match(stripped)
        if um:
            flush_para()
            if list_type != "ul":
                flush_list()
                list_type = "ul"
            list_items.append(um.group(1).strip())
            continue

        om = _OL_ITEM_RE.match(stripped)
        if om:
            flush_para()
            if list_type != "ol":
                flush_list()
                list_type = "ol"
            list_items.append(om.group(2).strip())
            continue

        flush_list()
        para_lines.append(stripped)

    flush_para()
    flush_list()
    return blocks


def render_safe_markdown(text):
    """Render Markdown safely to allowlisted HTML (returned as markupsafe.Markup)."""
    blocks = _parse_blocks(text)
    if not blocks:
        return Markup("")

    parts = []
    for kind, payload in blocks:
        if kind == "h":
            level, content = payload
            tag = "h4" if level <= 3 else "h5"
            parts.append(f"<{tag}>{_format_inline_html(content)}</{tag}>")
        elif kind == "ul":
            items = "".join(f"<li>{_format_inline_html(item)}</li>" for item in payload)
            parts.append(f"<ul>{items}</ul>")
        elif kind == "ol":
            items = "".join(f"<li>{_format_inline_html(item)}</li>" for item in payload)
            parts.append(f"<ol>{items}</ol>")
        elif kind == "p":
            joined = "<br>".join(_format_inline_html(ln) for ln in payload)
            parts.append(f"<p>{joined}</p>")

    return Markup("\n".join(parts))


def render_pdf_explanation_flowables(raw_text, s_body, s_heading, s_bullet):
    """Convert normalized Markdown into clean ReportLab Paragraph flowables."""
    from reportlab.platypus import Paragraph, Spacer

    blocks = _parse_blocks(raw_text)
    if not blocks:
        return [Paragraph("An AI-generated explanation was not available when this report was saved.", s_body)]

    flowables = []
    for kind, payload in blocks:
        if kind == "h":
            _level, content = payload
            flowables.append(Paragraph(_format_inline_pdf(content), s_heading))
        elif kind == "ul":
            for item in payload:
                flowables.append(Paragraph(f"&bull;&nbsp;{_format_inline_pdf(item)}", s_bullet))
            flowables.append(Spacer(1, 2))
        elif kind == "ol":
            for idx, item in enumerate(payload, start=1):
                flowables.append(Paragraph(f"{idx}.&nbsp;{_format_inline_pdf(item)}", s_bullet))
            flowables.append(Spacer(1, 2))
        elif kind == "p":
            joined = "<br/>".join(_format_inline_pdf(ln) for ln in payload)
            flowables.append(Paragraph(joined, s_body))
    return flowables
