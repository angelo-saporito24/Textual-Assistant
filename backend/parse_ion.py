"""
parse_ion.py — Convert Perseus TEI (Greek OR English) of Plato's Ion into the
structured JSON the reader serves.  Both editions share the same Stephanus
structure (<div subtype="section" n="530">, <milestone unit="section" n="530a">,
<said who="#Name">), so one parser handles both; only the word-character set
and the work metadata differ by language.

Output shape (per file):
{
  "work": {"id","author","title","language","edition",[ "translator" ],
           "stephanus_range":[530,542]},
  "segments": [
     {"id","locus":"530a","section":"530","speaker":"Σωκράτης"|"Socrates"|null,
      "tokens":[{"i","t","w","kind":"word"|"punct"}, ...]},
     ...
  ]
}

`t` is display text; `w` is the lookup key for word tokens (null for punct).
For Greek, `w` feeds /analyze/word (morphology).  For English, `w` is retained
so words are hoverable (segment highlighting now, token alignment later) but no
morphology is attached.
"""

import re
import json
import html
from pathlib import Path

# Word-character classes per language.
#   grc: Greek + polytonic ranges + elision apostrophe (U+02BC) so ἀλλʼ stays whole
#   eng: Latin (incl. accented) + apostrophe/hyphen so "don't", "well-known" stay whole
_GREEK = r"\u0370-\u03FF\u1F00-\u1FFF"
WORDCHAR = {
    "grc": re.compile(fr"[{_GREEK}\u02BC\u2019']"),
    "eng": re.compile(r"[A-Za-z\u00C0-\u024F\u02BC\u2019'\-]"),
}

def _attr(tag: str, name: str):
    """Read one attribute from a tag regardless of attribute ORDER.  Perseus
    editions differ: grc2 writes <div type=... subtype="section" ... n="530">
    while grc1 writes <div resp=... n="2" subtype="section" ...>.  A positional
    regex silently matches one and not the other — which is why the Euthyphro
    (grc1) parsed to zero segments and why some Apology loci came out as bare
    page numbers with the subsection letter lost."""
    m = re.search(r'\b' + re.escape(name) + r'="([^"]*)"', tag)
    return m.group(1) if m else None


_DIV_OPEN = re.compile(r"<div\b[^>]*>")


def _sections(body: str):
    """[(section_n, inner_html)] for each Stephanus section div, order-independent."""
    marks = []
    for m in _DIV_OPEN.finditer(body):
        tag = m.group(0)
        if _attr(tag, "subtype") != "section":
            continue
        n = _attr(tag, "n")
        if not n or not n.isdigit():
            continue
        marks.append((n, m.end(), m.start()))
    out = []
    for i, (n, content_start, _tag_start) in enumerate(marks):
        end = marks[i + 1][2] if i + 1 < len(marks) else len(body)
        out.append((n, body[content_start:end]))
    return out


def _strip_notes(s: str) -> str:
    """Remove editorial notes entirely (content + tags) — e.g. Loeb footnotes."""
    s = re.sub(r"<note[^>]*>.*?</note>", " ", s, flags=re.DOTALL)
    s = re.sub(r"<note[^>]*/>", " ", s)
    return s


def _tokenize(text: str, lang: str):
    """Split a run of text into ordered word / punctuation tokens."""
    wc = WORDCHAR[lang]
    text = re.sub(r"\s+", " ", text).strip()
    tokens = []

    def flush(run, is_word):
        if not run:
            return
        if is_word:
            tokens.append({"t": run, "w": run, "kind": "word"})
        else:
            for ch in run:
                tokens.append({"t": ch, "w": None, "kind": "punct"})

    for chunk in text.split(" "):
        if not chunk:
            continue
        run = ""
        run_is_word = None
        for ch in chunk:
            is_word = bool(wc.match(ch))
            if run_is_word is None:
                run, run_is_word = ch, is_word
            elif is_word == run_is_word:
                run += ch
            else:
                flush(run, run_is_word)
                run, run_is_word = ch, is_word
        flush(run, run_is_word)

    for i, tok in enumerate(tokens):
        tok["i"] = i
    return tokens


def parse_tei(xml_path: str, lang: str, work: dict) -> dict:
    xml = Path(xml_path).read_text(encoding="utf-8")
    _end = xml.find("</body>")
    body = xml[xml.find("<body"): (_end + len("</body>")) if _end != -1 else len(xml)]
    body = _strip_notes(body)

    segments = []
    for section_n, sec_html in _sections(body):

        # Mark subsection milestones and speaker changes as scannable sentinels.
        def _milestone(m):
            tag = m.group(0)
            if _attr(tag, "unit") == "section":
                n = _attr(tag, "n")
                if n:
                    return f"\n@@SUBSEC:{n}@@"
            return " "                       # page milestones and the rest
        sec_html = re.sub(r"<milestone\b[^>]*/?>", _milestone, sec_html)

        def _said(m):
            who = _attr(m.group(0), "who") or ""
            return f"\n@@SPK:{who.lstrip('#')}@@" if who else " "
        sec_html = re.sub(r"<said\b[^>]*>", _said, sec_html)
        sec_html = re.sub(r"<label>.*?</label>", "", sec_html)
        sec_html = re.sub(r"<[^>]+>", "", sec_html)   # drop remaining tags
        sec_html = html.unescape(sec_html)

        active_speaker = None
        active_locus = section_n
        ordered_runs = []
        cur = {"locus": active_locus, "speaker": None, "text": ""}

        def push(cur):
            if cur["text"].strip():
                ordered_runs.append(dict(cur))

        for part in re.split(r"(@@SUBSEC:[^@]+@@|@@SPK:[^@]+@@)", sec_html):
            if not part:
                continue
            m_sub = re.match(r"@@SUBSEC:([^@]+)@@", part)
            m_spk = re.match(r"@@SPK:([^@]+)@@", part)
            if m_sub:
                push(cur)
                active_locus = m_sub.group(1)
                cur = {"locus": active_locus, "speaker": active_speaker, "text": ""}
            elif m_spk:
                push(cur)
                active_speaker = m_spk.group(1)
                cur = {"locus": active_locus, "speaker": active_speaker, "text": ""}
            else:
                cur["text"] += part
        push(cur)

        for run in ordered_runs:
            toks = _tokenize(run["text"], lang)
            if not toks:
                continue
            segments.append({
                "id": f"{run['locus']}|{run['speaker'] or ''}|{len(segments)}",
                "locus": run["locus"],
                "section": section_n,
                "speaker": run["speaker"],
                "tokens": toks,
            })

    return {"work": work, "segments": segments}


def parse_bekker(xml_path: str, lang: str, work: dict) -> dict:
    """Parse Perseus TEI for a Bekker-cited work (Aristotle).  Unlike the
    Stephanus texts, the citable reference lives in <milestone unit="page"
    n="1094a"/> (Bekker page+column); the <div subtype="section"> numbers are
    only sequential-within-book and collide across books, so we segment on the
    page milestone instead.  Treatises carry no <said>, so speaker is null and
    /api/alignment falls back to whole-locus pooling.  Token shape is identical
    to parse_tei, so morphology / alignment / highlighting work unchanged."""
    xml = Path(xml_path).read_text(encoding="utf-8")
    _end = xml.find("</body>")
    body = xml[xml.find("<body"): (_end + len("</body>")) if _end != -1 else len(xml)]
    body = _strip_notes(body)
    body = re.sub(r"<head[^>]*>.*?</head>", " ", body, flags=re.DOTALL)      # book/chapter headings
    body = re.sub(r"<label[^>]*>.*?</label>", " ", body, flags=re.DOTALL)
    # sentinels: book divs (for metadata) and Bekker page milestones (segment boundary).
    # The Bekker ref (e.g. 1094a) sits in a milestone's n=, but attribute order and
    # unit naming differ between the Greek and English editions — so key on the
    # Bekker-shaped n value itself rather than on unit="page" in a fixed position.
    body = re.sub(r'<div[^>]*subtype="book"[^>]*n="([^"]+)"[^>]*>', r"\n@@BOOK:\1@@", body)

    def _page_sentinel(m):
        mn = re.search(r'\bn="([^"]+)"', m.group(0))
        if mn and re.match(r"^\d{3,4}[a-e]$", mn.group(1)):     # Bekker page+column
            return f"\n@@PAGE:{mn.group(1)}@@"
        return " "
    body = re.sub(r"<milestone\b[^>]*/?>", _page_sentinel, body)
    body = re.sub(r"<[^>]+>", " ", body)          # drop all remaining tags
    body = html.unescape(body)

    segments = []
    book = None
    cur = None

    def push(cur):
        if not cur or not cur["text"].strip():
            return
        toks = _tokenize(cur["text"], lang)
        if not toks:
            return
        segments.append({
            "id": f"{cur['locus']}|{len(segments)}",
            "locus": cur["locus"],
            "section": cur["locus"],          # the Bekker page+column IS the citation
            "speaker": None,                  # treatise: no speaker turns
            "book": cur["book"],
            "tokens": toks,
        })

    for part in re.split(r"(@@BOOK:[^@]+@@|@@PAGE:[^@]+@@)", body):
        if not part:
            continue
        mb = re.match(r"@@BOOK:([^@]+)@@", part)
        mp = re.match(r"@@PAGE:([^@]+)@@", part)
        if mb:
            book = mb.group(1)
        elif mp:
            push(cur)
            cur = {"locus": mp.group(1), "book": book, "text": ""}
        elif cur is not None:                 # ignore any text before the first page milestone
            cur["text"] += part
    push(cur)

    work = dict(work)
    pages = [int(m.group(1)) for s in segments
             for m in [re.match(r"(\d+)", s["locus"])] if m]
    if pages:
        work["bekker_range"] = [min(pages), max(pages)]
    return {"work": work, "segments": segments}


def verse_anchors(xml_path: str) -> dict:
    """{book: sorted[line numbers]} where the facing translation starts a new unit.

    Needed because the two sides are anchored at different granularity: the Greek
    marks every line, but Murray's prose Iliad only carries <milestone unit="line">
    about every fifth line (1, 5, 10, 15 ...).  Segmenting the Greek per line would
    leave four out of five segments with no facing text, so the Greek is grouped to
    these anchors instead and both sides end up with identical loci."""
    xml = Path(xml_path).read_text(encoding="utf-8")
    _end = xml.find("</body>")
    body = xml[xml.find("<body"): (_end + len("</body>")) if _end != -1 else len(xml)]
    out, book = {}, None
    for m in re.finditer(r"<div\b[^>]*>|<milestone\b[^>]*/?>|<l\b[^>]*>", body):
        tag = m.group(0)
        if tag.startswith("<div"):
            if (_attr(tag, "subtype") or "").lower() == "book":
                n = _attr(tag, "n")
                if n:
                    book = n; out.setdefault(book, [])
        else:
            unit = (_attr(tag, "unit") or "").lower()
            if tag.startswith("<l") or unit == "line":
                n = _attr(tag, "n")
                if n and book is not None:
                    mm = re.match(r"(\d+)", n)
                    if mm:
                        out.setdefault(book, []).append(int(mm.group(1)))
    return {b: sorted(set(v)) for b, v in out.items() if v}


def parse_verse(xml_path: str, lang: str, work: dict, lines_per_segment: int = 1,
                anchors: dict | None = None) -> dict:
    """Parse line-structured verse TEI (Homer, Hesiod, tragedy).

    Verse is encoded differently from the prose this project started with.  There
    are no <div subtype="section"> units and no Stephanus/Bekker milestones;
    instead each verse line is an <l n="N"> inside a book div, and the citation is
    book.line ("1.1") — which is also how the AGDT treebank cites Homer, so gold
    annotation lines up with our segments directly.

    The two sides are encoded asymmetrically and this is the crux: the Greek has
    <l> elements, but the facing Loeb translations are PROSE with no <l> at all —
    Murray's Iliad has 427 <p> and zero <l>.  What the English does carry is
    <milestone unit="line" n="N"/> inside those paragraphs, marking where each
    Greek line's content begins.  So both sides are segmented on the same
    book.line citation by treating <l n=> and <milestone unit="line" n=> as the
    same sentinel.

    Attribute VALUES also differ in case between editions — the Greek writes
    subtype="Book", the English subtype="book" — so book detection is
    case-insensitive, for the same reason _attr() ignores attribute order.

    lines_per_segment groups consecutive lines into one segment.  `anchors`
    ({book: [line, ...]}, from verse_anchors() on the facing translation) is the
    better option: it starts a new segment exactly where the translation does, so
    both sides carry the same loci.  It also cuts the Iliad from 15,687 segments
    to about 3,100, comparable to the Republic.
    """
    xml = Path(xml_path).read_text(encoding="utf-8")
    _end = xml.find("</body>")
    body = xml[xml.find("<body"): (_end + len("</body>")) if _end != -1 else len(xml)]
    body = _strip_notes(body)
    body = re.sub(r"<head[^>]*>.*?</head>", " ", body, flags=re.DOTALL)
    body = re.sub(r"<label[^>]*>.*?</label>", " ", body, flags=re.DOTALL)

    def _book(m):
        tag = m.group(0)
        if (_attr(tag, "subtype") or "").lower() == "book":
            n = _attr(tag, "n")
            if n:
                return f"\n@@BOOK:{n}@@"
        return " "
    body = re.sub(r"<div\b[^>]*>", _book, body)

    def _line(m):
        n = _attr(m.group(0), "n")
        return f"\n@@LINE:{n}@@" if n else " "
    body = re.sub(r"<l\b[^>]*>", _line, body)          # Greek verse lines

    def _ms(m):
        tag = m.group(0)
        if (_attr(tag, "unit") or "").lower() == "line":
            n = _attr(tag, "n")
            if n:
                return f"\n@@LINE:{n}@@"
        return " "
    body = re.sub(r"<milestone\b[^>]*/?>", _ms, body)   # English line anchors

    body = re.sub(r"<[^>]+>", " ", body)
    body = html.unescape(body)

    segments, book, cur, held = [], None, None, []

    def flush():
        """Emit one segment from the held lines."""
        if not held:
            return
        text = " ".join(t for _n, t in held if t.strip())
        if not text.strip():
            held.clear(); return
        toks = _tokenize(text, lang)
        if toks:
            first = held[0][0]
            locus = f"{book}.{first}" if book else str(first)
            segments.append({
                "id": f"{locus}|{len(segments)}",
                "locus": locus,
                "section": str(book) if book else "",
                "line": first,
                "speaker": None,
                "tokens": toks,
            })
        held.clear()

    for part in re.split(r"(@@BOOK:[^@]+@@|@@LINE:[^@]+@@)", body):
        if not part:
            continue
        mb = re.match(r"@@BOOK:([^@]+)@@", part)
        ml = re.match(r"@@LINE:([^@]+)@@", part)
        if mb:
            flush(); book = mb.group(1); cur = None
        elif ml:
            cur = ml.group(1)
            mm = re.match(r"(\d+)", cur)
            ln = int(mm.group(1)) if mm else None
            if anchors is not None:
                # start a new segment only where the facing translation does
                if held and ln is not None and ln in set(anchors.get(str(book), ())):
                    flush()
            elif len(held) >= max(1, lines_per_segment):
                flush()
            held.append([cur, ""])
        elif held:
            held[-1][1] += part
    flush()

    work = dict(work)
    nums = []
    for sg in segments:
        m = re.match(r"(\d+)", str(sg.get("line") or ""))
        if m:
            nums.append(int(m.group(1)))
    books = sorted({sg["section"] for sg in segments if sg.get("section")},
                   key=lambda b: int(b) if b.isdigit() else 0)
    if books:
        work["books"] = books
    if nums:
        work["line_range"] = [min(nums), max(nums)]
    return {"work": work, "segments": segments}


ION_GRC = {
    "id": "tlg0059.tlg027", "author": "Plato", "title": "Ion",
    "language": "grc", "edition": "perseus-grc2",
    "stephanus_range": [530, 542],
}
ION_ENG = {
    "id": "tlg0059.tlg027", "author": "Plato", "title": "Ion",
    "language": "eng", "edition": "perseus-eng2",
    "translator": "W. R. M. Lamb (Loeb, 1925)",
    "stephanus_range": [530, 542],
}


def parse_ion(xml_path: str) -> dict:
    return parse_tei(xml_path, "grc", ION_GRC)


def parse_translation(xml_path: str) -> dict:
    return parse_tei(xml_path, "eng", ION_ENG)


if __name__ == "__main__":
    import sys
    src = sys.argv[1] if len(sys.argv) > 1 else "/tmp/ion_perseus-grc2.xml"
    out = sys.argv[2] if len(sys.argv) > 2 else "/home/claude/greek-reader/data/ion.json"
    lang = sys.argv[3] if len(sys.argv) > 3 else "grc"
    work = ION_ENG if lang == "eng" else ION_GRC
    data = parse_tei(src, lang, work)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    nseg = len(data["segments"])
    nword = sum(1 for s in data["segments"] for t in s["tokens"] if t["kind"] == "word")
    print(f"[{lang}] parsed {nseg} segments, {nword} word tokens → {out}")
    for s in data["segments"][:2]:
        line = " ".join(t["t"] for t in s["tokens"])
        print(f"   [{s['locus']}] {s['speaker'] or '—'}: {line[:76]}")
