#!/usr/bin/env python3
"""build_texts.py — build the readable JSON for every work in the registry.

For each work in backend/works.py this fetches the Perseus Greek (perseus-grc2)
and English (perseus-eng2) TEI, parses both with the shared parse_ion.parse_tei,
derives the Stephanus range from the parsed sections, pulls the translator from
the English TEI header, and writes:

    data/<slug>.json        Greek  (segments + word/punct tokens; `w` = morph key)
    data/<slug>_en.json     English (same Stephanus loci, for the facing page)

Both editions share the section/milestone scheme, so the Greek and English
segments line up by `locus` — which is what the reader faces and what the
alignment builder keys on.

Usage (Colab / local):
    python -u build_texts.py                 # fetch everything, write to data/
    python -u build_texts.py --only meno republic
    python -u build_texts.py --tei-dir /tmp/tei   # reuse pre-downloaded TEI
Run with `python -u` in Colab so progress prints live (subprocess buffers stdout).

TEI is cached under --tei-dir (default: tei_cache/, alongside this file) as
<slug>_grc.xml / <slug>_eng.xml so re-runs don't re-download.  That cache is
scratch — it is NOT part of data/ and should not be shipped.
"""

# Windows consoles default to cp1252, which raises UnicodeEncodeError the moment
# this script prints a Greek lemma.  Force UTF-8 on stdout/stderr rather than
# relying on the caller to set PYTHONUTF8.
import sys as _sys
for _s in (_sys.stdout, _sys.stderr):
    try:
        if (getattr(_s, "encoding", "") or "").lower().replace("-", "") != "utf8":
            _s.reconfigure(encoding="utf-8")
    except Exception:
        pass


import os
import re
import sys
import json
import html
import argparse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "backend"))
from parse_ion import parse_tei, parse_bekker, parse_verse, verse_anchors
from works import WORKS, GRC_EDITION, ENG_EDITION, raw_url, ordered_slugs

ROOT = Path(__file__).parent


def _fetch(url: str, dest: Path, timeout=90) -> str:
    """Download `url` to `dest` (cached) and return its text."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest.read_text(encoding="utf-8")
    req = urllib.request.Request(url, headers={"User-Agent": "greek-reader/build"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        text = r.read().decode("utf-8")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    return text


def _tei_path(slug: str, cts: str, edition: str, kind: str, tei_dir: Path) -> Path:
    """Ensure a local TEI file exists (download if needed); return its path."""
    p = tei_dir / f"{slug}_{kind}.xml"
    if not (p.exists() and p.stat().st_size > 0):
        _fetch(raw_url(cts, edition), p)
    return p


def _translator(eng_xml_path: Path) -> str | None:
    """Best-effort translator/editor name from the English TEI <titleStmt>."""
    x = eng_xml_path.read_text(encoding="utf-8")
    head = x[: x.find("</teiHeader>") if "</teiHeader>" in x else 4000]
    for pat in (
        r'<editor[^>]*role="translator"[^>]*>(.*?)</editor>',
        r'<respStmt>\s*<resp>[^<]*translat[^<]*</resp>\s*<name>(.*?)</name>',
        r'<name[^>]*type="translator"[^>]*>(.*?)</name>',
        r'English translation by\s*([^<.,]+)',
    ):
        m = re.search(pat, head, re.I | re.S)
        if m:
            return html.unescape(re.sub(r"\s+", " ", m.group(1))).strip() or None
    return None


def _range(doc) -> list:
    secs = [int(s["section"]) for s in doc["segments"] if s["section"].isdigit()]
    return [min(secs), max(secs)] if secs else []


def build_one(slug: str, meta: dict, tei_dir: Path, out_dir: Path) -> dict:
    cts = meta["cts"]

    scheme = meta.get("scheme", "stephanus")
    parse = {"bekker": parse_bekker, "verse": parse_verse}.get(scheme, parse_tei)

    grc_ed = meta.get("grc_edition", GRC_EDITION)
    eng_ed = meta.get("eng_edition", ENG_EDITION)
    grc_path = _tei_path(slug, cts, grc_ed, "grc", tei_dir)
    grc_meta = {"id": cts, "author": meta["author"], "title": meta["title"],
                "language": "grc", "edition": grc_ed}
    if scheme == "verse":
        # the facing translation defines the segmentation; read its anchors first
        _eng_path = _tei_path(slug, cts, eng_ed, "eng", tei_dir)
        _anchors = verse_anchors(str(_eng_path))
        grc = parse(str(grc_path), "grc", grc_meta, anchors=_anchors)
    else:
        grc = parse(str(grc_path), "grc", grc_meta)
    if scheme != "bekker":
        grc["work"]["stephanus_range"] = _range(grc)

    eng_path = _tei_path(slug, cts, eng_ed, "eng", tei_dir)
    translator = _translator(eng_path)
    eng_meta = {"id": cts, "author": meta["author"], "title": meta["title"],
                "language": "eng", "edition": eng_ed}
    if translator:
        eng_meta["translator"] = translator
    eng = parse(str(eng_path), "eng", eng_meta, anchors=_anchors) \
        if scheme == "verse" else parse(str(eng_path), "eng", eng_meta)
    if scheme != "bekker":
        eng["work"]["stephanus_range"] = _range(eng)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{slug}.json").write_text(
        json.dumps(grc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"{slug}_en.json").write_text(
        json.dumps(eng, ensure_ascii=False, indent=2), encoding="utf-8")

    # facing-page sanity: how well do Greek and English loci line up?
    gl = {s["locus"] for s in grc["segments"]}
    el = {s["locus"] for s in eng["segments"]}
    overlap = len(gl & el) / len(gl | el) if (gl | el) else 0.0
    _rng = lambda d: (d["work"].get("stephanus_range") or d["work"].get("bekker_range")
                      or d["work"].get("line_range"))
    return {
        "scheme": scheme,
        "grc_segments": len(grc["segments"]),
        "grc_words": sum(1 for s in grc["segments"] for t in s["tokens"] if t["kind"] == "word"),
        "grc_range": _rng(grc),
        "eng_segments": len(eng["segments"]),
        "eng_range": _rng(eng),
        "translator": translator,
        "locus_overlap": round(overlap, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--tei-dir", default=str(ROOT / "tei_cache"))
    ap.add_argument("--only", nargs="*", help="subset of slugs to build")
    args = ap.parse_args()

    out_dir, tei_dir = Path(args.out), Path(args.tei_dir)
    slugs = args.only or ordered_slugs()

    print(f"building {len(slugs)} work(s) → {out_dir}")
    for slug in slugs:
        if slug not in WORKS:
            print(f"  ! unknown slug {slug!r}, skipping"); continue
        try:
            r = build_one(slug, WORKS[slug], tei_dir, out_dir)
            flag = "" if r["locus_overlap"] >= 0.9 else "  ⚠ low locus overlap"
            print(f"  ✓ {slug:10} grc {r['grc_segments']:>4}seg/{r['grc_words']:>6}w "
                  f"{r['grc_range']}  · en {r['eng_segments']:>4}seg {r['eng_range']} "
                  f"[{r['translator'] or 'translator?'}] · locus∩ {r['locus_overlap']}{flag}")
        except Exception as e:
            print(f"  ✗ {slug:10} FAILED: {e!r}")
    print("done.")


if __name__ == "__main__":
    main()
