#!/usr/bin/env python3
"""
review_flips.py — turn audit/flip_audit.csv into a readable, in-context review sheet.

Why this exists.  The audit CSV identifies each flip by a token key such as
`1121a|56#22`, which is unreviewable on its own.  Judging whether a re-ranking
is right requires seeing the word IN ITS SENTENCE, next to the facing English —
because the error class that matters most is a lemma that is morphologically
plausible but contextually wrong, and that is invisible from the lemma alone.

Output is a numbered markdown sheet whose numbers match the CSV row order, so
you can read here and mark there.

    python -u review_flips.py                        # all rows
    python -u review_flips.py --window 12            # wider Greek context
    python -u review_flips.py --csv audit/flip_audit.csv --out audit/flip_review.md

HOW TO MARK EACH ROW (in the `correct?` column of the CSV):

    y  the promoted lemma is the right dictionary headword for this form
       in this context
    n  the promoted lemma is wrong — either Morpheus's original was better,
       or both are wrong and the promotion made it worse
    u  undecidable or merely conventional: the same word under a different
       citation convention (χαρίζομαι/χαρίζω), or neither candidate is right

Mark `n` freely.  A high error rate is a finding, not a failure — it tells you
the guardrails need tightening, which is what the audit is for.  A suspiciously
clean result is the outcome to distrust.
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
import csv
import json
import argparse
from collections import defaultdict


def load_works(data_dir):
    """slug -> (greek doc, english doc); indexed by segment id for fast lookup."""
    works = {}
    for f in sorted(os.listdir(data_dir)):
        if not f.endswith(".json") or f.endswith("_en.json"):
            continue
        slug = f[:-5]
        gp = os.path.join(data_dir, f)
        ep = os.path.join(data_dir, f"{slug}_en.json")
        if not os.path.exists(ep):
            continue
        try:
            g = json.load(open(gp, encoding="utf-8"))
            e = json.load(open(ep, encoding="utf-8"))
            if "segments" not in g:
                continue
        except Exception:
            continue
        gseg = {s["id"]: s for s in g["segments"]}
        eby = defaultdict(list)
        for s in e["segments"]:
            eby[s["locus"]].append(s)
        works[slug] = (gseg, eby)
    return works


def greek_context(seg, tok_i, window):
    """The segment's words with the target wrapped in «», trimmed to a window."""
    words = [(t["i"], t["t"]) for t in seg["tokens"] if t.get("kind") == "word"]
    pos = next((k for k, (i, _) in enumerate(words) if i == tok_i), None)
    if pos is None:
        return None, None
    lo, hi = max(0, pos - window), min(len(words), pos + window + 1)
    out = []
    for k in range(lo, hi):
        i, w = words[k]
        out.append(f"«{w}»" if i == tok_i else w)
    prefix = "… " if lo > 0 else ""
    suffix = " …" if hi < len(words) else ""
    return prefix + " ".join(out) + suffix, words[pos][1]


def english_at(eby, locus, limit=340):
    segs = eby.get(locus) or []
    txt = " ".join(t["t"] for s in segs for t in s["tokens"])
    txt = " ".join(txt.split())
    return (txt[:limit] + " …") if len(txt) > limit else txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="audit/flip_audit.csv")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="audit/flip_review.md")
    ap.add_argument("--window", type=int, default=8,
                    help="Greek words of context either side of the target")
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        print(f"{args.csv} not found — run measure_disambiguation.py first.")
        return
    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    if not rows:
        print(f"{args.csv} is empty.")
        return

    works = load_works(args.data)
    print(f"loaded {len(works)} works · {len(rows)} flips to review")

    lines = [
        "# Flip review sheet",
        "",
        f"{len(rows)} re-rankings to judge **in context**. Row numbers match "
        f"`{os.path.basename(args.csv)}`; mark the `correct?` column there.",
        "",
        "- **y** — the promoted lemma is right for this form in this context",
        "- **n** — wrong: Morpheus's original was better, or the promotion made it worse",
        "- **u** — conventional or undecidable (same word, different citation form; "
        "or neither candidate is right)",
        "",
        "The question for each row: *given the sentence, is the promoted lemma the "
        "word actually being used here?* A lemma can be morphologically valid and "
        "still wrong in context — those are the ones worth catching.",
        "",
        "---",
        "",
    ]

    missing = 0
    for n, r in enumerate(rows):
        slug = r.get("work", "")
        key = r.get("token_key", "")
        if "#" not in key or slug not in works:
            missing += 1
            continue
        seg_id, _, ti = key.rpartition("#")
        try:
            tok_i = int(ti)
        except ValueError:
            missing += 1
            continue
        gseg, eby = works[slug]
        seg = gseg.get(seg_id)
        if seg is None:
            missing += 1
            continue
        ctx, surface = greek_context(seg, tok_i, args.window)
        if ctx is None:
            missing += 1
            continue

        was, new = r.get("was_top", ""), r.get("moved", "") or r.get("supported", "")
        try:
            pw, pn = float(r.get("p_was") or 0), float(r.get("p_win") or 0)
        except ValueError:
            pw = pn = 0.0
        mark = (r.get("correct?") or "").strip()

        lines += [
            f"### {n}. `{surface}` — {slug} {seg.get('locus','?')}"
            + (f" ({seg['speaker']})" if seg.get("speaker") else ""),
            "",
            f"- Morpheus ranked **{was}** ({pw:.0%}) → promoted **{new}** ({pn:.0%})",
            f"- driven by facing English **“{r.get('facing','')}”** "
            f"(alignment cosine {r.get('score','?')})",
            f"- gloss of promoted lemma: {r.get('top_gloss','') or '—'}",
            f"- entropy {r.get('H_before','?')} → {r.get('H_after','?')} bits"
            + (f" · pre-marked **{mark}**" if mark else ""),
            "",
            f"**Greek** — {ctx}",
            "",
            f"**English ({seg.get('locus','?')})** — {english_at(eby, seg.get('locus',''))}",
            "",
            "`correct?` → ______",
            "",
            "---",
            "",
        ]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w", encoding="utf-8").write("\n".join(lines))
    print(f"→ {args.out}")
    if missing:
        print(f"  ({missing} row(s) could not be located in the texts and were skipped)")
    print("\nRead the sheet, then mark audit/flip_audit.csv and run:")
    print("  python -u measure_disambiguation.py --scored audit/flip_audit.csv")


if __name__ == "__main__":
    main()
