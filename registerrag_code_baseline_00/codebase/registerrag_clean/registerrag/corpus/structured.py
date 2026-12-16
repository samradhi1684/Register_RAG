"""
Structure-aware chunking for Markdown documents (dataset-agnostic).

A document is split along its own structure, never mid-sentence:

  heading path  →  blocks (blank-line separated)  →  units

Block kinds and the units they produce
  table      HTML <table> or Markdown pipe table → one unit per data row,
             rendered "Header1: v1 | Header2: v2" so each row is
             self-describing ("HouseholdSize: 4 Person | 80% SMI: $87,036")
  list       one unit per item (continuation lines are merged)
  field      "***key*** : value" metadata lines → one unit per field
  paragraph  regex sentence split; one unit per sentence (sentence_units=True,
             default) or packed into passages of at most `max_words` words

Every unit keeps its heading path (section_path) so later stages can show
the context a sentence was written in.

Text normalisation (applied before chunking):
  - LaTeX-wrapped values "$\\$2,200$", "$75~\\mathrm{MW}$" → "$2,200", "75 MW"
  - escaped dollars "\\$" → "$"
  - image lines "![](images/…)" dropped
"""
from __future__ import annotations
import html
import re
from dataclasses import dataclass, field

# ─────────────────────────────────────────────────────────────────────────────
# Normalisation
# ─────────────────────────────────────────────────────────────────────────────

_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MATHRM = re.compile(r"\\(?:mathrm|text|textbf|mathbf)\{([^{}]*)\}")
# Only unwrap $…$ spans that are really LaTeX (contain \ ~ { } or an escaped
# dollar); plain "$60,943 … $69,646" text in tables must stay untouched.
_INLINE_MATH = re.compile(r"\$([^$\n<>]{0,80}?[\\~{}\x00][^$\n<>]{0,80}?)\$")
_MATH_PERCENT = re.compile(r"\$(\d[\d.,]*\s*\\?%)\$")        # "$225%$" → "225%"
_HTML_WRAP = re.compile(r"</?(?:html|body|head)\s*>", re.I)
_LATEX_SPACE = re.compile(r"~|\\[,;: ]")


def _unmath(inner: str) -> str:
    inner = _MATHRM.sub(r"\1", inner)
    inner = _LATEX_SPACE.sub(" ", inner)
    inner = inner.replace("\\%", "%").replace("\\$", "$")
    inner = inner.replace("{", "").replace("}", "")
    return inner.strip()


def normalize_text(text: str) -> str:
    """Undo PDF/LaTeX conversion artefacts; keep everything else verbatim."""
    text = _IMAGE.sub("", text)
    text = _HTML_WRAP.sub(" ", text)
    # "$\$2,200$" → protect escaped dollars first so the math matcher sees them
    text = text.replace("\\$", "\x00")
    text = _INLINE_MATH.sub(lambda m: _unmath(m.group(1).replace("\x00", "$")), text)
    text = text.replace("\x00", "$")
    text = _MATH_PERCENT.sub(lambda m: m.group(1).replace("\\%", "%"), text)
    text = re.sub(r"\$\s+(?=\d)", "$", text)           # "$ 1 ,000" → "$1 ,000"
    text = re.sub(r"(?<=\d)\s+,(?=\d{3})", ",", text)    # "1 ,000" → "1,000"
    return text


def normalize_answer_text(text: str) -> str:
    """Same artefact clean-up for gold answers / questions."""
    return " ".join(normalize_text(text).split())


# ─────────────────────────────────────────────────────────────────────────────
# Chunking
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    text: str
    kind: str                      # passage | table_row | list_item | field
    section_path: list[str] = field(default_factory=list)


_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_FIELD = re.compile(r"^\s*\*{1,3}\s*([^*:]{2,60}?)\s*\*{1,3}\s*:\s*(.*)$")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+•▪◦●]|\(?\d{1,3}[.)]|\(?[a-zA-Z][.)])\s+")
_PIPE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_PIPE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}")
_TABLE = re.compile(r"<table.*?</table>", re.S | re.I)
_TR = re.compile(r"<tr.*?>(.*?)</tr>", re.S | re.I)
_TD = re.compile(r"<t[dh].*?>(.*?)</t[dh]>", re.S | re.I)
_TAGS = re.compile(r"<[^>]+>")
# Sentence boundary: . ! ? followed by space + capital/digit/quote/bracket.
# Common abbreviations are protected.
_ABBREV = re.compile(r"\b(?:e\.g|i\.e|etc|vs|Inc|Corp|Co|Ltd|No|Sec|U\.S|Mr|Mrs|Ms|Dr|St|Jr|Sr|approx|min|max|kW|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.$")
_SENT_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9$])")


def split_sentences(text: str) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    parts, start = [], 0
    for m in _SENT_END.finditer(text):
        piece = text[start:m.start()].strip()
        if _ABBREV.search(piece):
            continue
        if piece:
            parts.append(piece)
        start = m.end()
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _cells(row_html: str) -> list[str]:
    return [" ".join(html.unescape(_TAGS.sub(" ", c)).split()) for c in _TD.findall(row_html)]


def _table_rows(header: list[str], rows: list[list[str]]) -> list[str]:
    out = []
    for r in rows:
        if not any(r):
            continue
        if header and len(header) == len(r):
            out.append(" | ".join(f"{h}: {v}" if h else v for h, v in zip(header, r) if v))
        else:
            out.append(" | ".join(c for c in r if c))
    return out


def _html_table_units(block: str) -> list[str]:
    rows = [_cells(r) for r in _TR.findall(block)]
    rows = [r for r in rows if any(r)]
    if not rows:
        return []
    if len(rows) == 1:
        return [" | ".join(rows[0])]
    return _table_rows(rows[0], rows[1:])


def _pipe_table_units(lines: list[str]) -> list[str]:
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines if not _PIPE_SEP.match(l)]
    if len(rows) < 2:
        return [" | ".join(r) for r in rows]
    return _table_rows(rows[0], rows[1:])


def _window(sentence: str, max_words: int) -> list[str]:
    """Split a run-on sentence (statute text) at '; ' or, failing that, by word windows."""
    words = sentence.split()
    if len(words) <= 2 * max_words:
        return [sentence]
    parts = [p.strip() for p in re.split(r"(?<=;)\s+", sentence) if p.strip()]
    if len(parts) > 1:
        return [w for p in parts for w in _window(p, max_words)]
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def _pack_passages(sentences: list[str], max_words: int) -> list[str]:
    out, cur, n = [], [], 0
    sentences = [w for s in sentences for w in _window(s, max_words)]
    for s in sentences:
        w = len(s.split())
        if cur and n + w > max_words:
            out.append(" ".join(cur))
            cur, n = [], 0
        cur.append(s)
        n += w
    if cur:
        out.append(" ".join(cur))
    return out


def _sentence_units(sentences: list[str], max_words: int) -> list[str]:
    """One unit per sentence; only run-on sentences (> 2*max_words) are windowed."""
    return [w for s in sentences for w in _window(s, max_words)]


def chunk_markdown(text: str, max_words: int = 80, min_chars: int = 3,
                   sentence_units: bool = True) -> list[Chunk]:
    """Split Markdown text into structure-respecting chunks."""
    pack = _sentence_units if sentence_units else _pack_passages
    text = normalize_text(text)
    # Pull HTML tables out as their own blocks (they can sit mid-line)
    text = _TABLE.sub(lambda m: "\n\n" + m.group(0).replace("\n", " ") + "\n\n", text)

    chunks: list[Chunk] = []
    path: list[tuple[int, str]] = []

    def cur_path() -> list[str]:
        return [h for _, h in path]

    def emit(kind: str, t: str) -> None:
        t = " ".join(t.split())
        if len(t) >= min_chars and re.search(r"\w", t):
            chunks.append(Chunk(t, kind, cur_path()))

    para: list[str] = []
    items: list[str] = []
    pipe: list[str] = []
    fld: list[str] = []            # an open "key: value" field (value may wrap lines)

    def flush_field() -> None:
        if fld:
            emit("field", " ".join(fld))
            fld.clear()

    def flush_para() -> None:
        flush_field()
        if para:
            for p in pack(split_sentences(" ".join(para)), max_words):
                emit("sentence" if sentence_units else "passage", p)
            para.clear()

    def flush_items() -> None:
        for it in items:
            # long list items are split like paragraphs, keeping item order
            for p in pack(split_sentences(it), max_words):
                emit("list_item", p)
        items.clear()

    def flush_pipe() -> None:
        if pipe:
            for r in _pipe_table_units(pipe):
                emit("table_row", r)
            pipe.clear()

    def flush_all() -> None:
        flush_para(); flush_items(); flush_pipe()

    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            flush_all()
            continue
        hm = _HEADING.match(line)
        if hm:
            flush_all()
            level, title = len(hm.group(1)), hm.group(2).strip(" :*")
            while path and path[-1][0] >= level:
                path.pop()
            if title:
                path.append((level, title[:120]))
            continue
        if stripped.lower().startswith("<table") or "<table" in stripped.lower():
            flush_all()
            for r in _html_table_units(stripped):
                emit("table_row", r)
            continue
        if _PIPE_ROW.match(line):
            flush_para(); flush_items()
            pipe.append(line)
            continue
        flush_pipe()
        fm = _FIELD.match(stripped)
        if fm:
            flush_para(); flush_items()
            key, val = fm.group(1).strip(), fm.group(2).strip()
            fld.append(f"{key}: {val}")
            continue
        if fld:
            fld.append(stripped)                 # wrapped field value
            continue
        if _LIST_ITEM.match(line):
            flush_para()
            items.append(_LIST_ITEM.sub("", line, count=1))
            continue
        if items and raw[:1].isspace():
            items[-1] += " " + stripped          # continuation of a list item
            continue
        if items:
            flush_items()
        para.append(stripped)
    flush_all()
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Metadata files ("***key*** : value" headers, e.g. DSIRE program meta)
# ─────────────────────────────────────────────────────────────────────────────

def parse_meta_fields(text: str) -> tuple[str, dict[str, str]]:
    """
    Return (title, fields) from a metadata Markdown file: the first heading is
    the title; "***key*** : value" lines (values may continue on following
    lines until the next field/heading) become fields.
    """
    title, fields, key = "", {}, None
    for raw in normalize_text(text).splitlines():
        line = raw.strip()
        hm = _HEADING.match(raw)
        if hm and not title:
            title = hm.group(2).strip(" :*")
            continue
        if hm:
            key = None
            continue
        fm = _FIELD.match(line)
        if fm:
            key = fm.group(1).strip().lower()
            fields[key] = fm.group(2).strip()
        elif key and line and not line.startswith("----"):
            fields[key] = (fields[key] + " " + line).strip()
    return title, fields
