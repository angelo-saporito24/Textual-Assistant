#!/usr/bin/env python3
"""
build_lemma_prior.py — derive a lemma-frequency prior from hand-annotated gold.

The problem it solves.  Morpheus systematically ranks a rare or derived lemma
above the common one it came from: χράω over χρή, λογάω over λόγος, χρονόω over
χρόνος, ἑ over ὁ, ἄρον over ἄρα.  On the Apology this accounts for roughly a
quarter of all ranking errors, and those errors are invisible to the
facing-translation re-ranking because most of them are function words that the
content-word guardrail deliberately excludes.

Why the frequency table must come from GOLD.  The obvious shortcut — count
lemmas across your own corpus using the cache's own posteriors — does not work.
Measured on held-out Apology errors it picks the correct lemma only 57.8% of the
time, barely better than chance, because the counts inherit the very ranking bias
they are meant to correct.  Counts from 23k hand-annotated tokens beat counts
from 339k of your own by 27 points.  Independence matters more than volume.

    gold source                                 corrects a held-out error
    own cache, soft posterior counts (339k)                     57.8%
    verse gold, genre-mismatched (300k)                         70.2%
    prose gold, Euthyphro + Politics (23k)                      84.6%

Circularity guard.  The output records exactly which files went into the table.
validate_gold.py reads that manifest and refuses to report a clean number if the
work under test contributed to the prior — which would be measuring the prior on
its own training data.

    python -u build_lemma_prior.py --gold gold/*.xml
    python -u build_lemma_prior.py --gold gold/*.xml --exclude apology
    python -u build_lemma_prior.py --gold gold/*.xml --out data/lemma_prior.json

Gold sources are AGDT 2.1 (CC BY-SA 3.0) and the Gorman trees (CC BY-NC-SA 4.0);
the derived table is a frequency count, but keep the NC provenance in mind if you
ever redistribute.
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
import glob
import argparse
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from validate_gold import parse_gold, norm_lemma          # noqa: E402

# Which work slug each gold file describes, so --exclude can hold one out and the
# manifest can warn about circular evaluation.
SLUG_HINTS = [
    ("plato-apology", "apology"),
    ("tlg0059.tlg002", "apology"),
    ("plato-euthyphro", "euthyphro"),
    ("tlg0059.tlg001", "euthyphro"),
    ("aristotle-politics", "politics"),
    ("tlg0086.tlg035", "politics"),
    ("homer-iliad", "iliad"),
    ("homer-odyssey", "odyssey"),
    ("tlg0012.tlg001", "iliad"),
    ("tlg0012.tlg002", "odyssey"),
    ("tlg0020.tlg001", "theogony"),
    ("tlg0020.tlg002", "works_and_days"),
    ("tlg0020.tlg003", "shield"),
]


def slug_of(path):
    b = os.path.basename(path).lower()
    for frag, slug in SLUG_HINTS:
        if frag in b:
            return slug
    m = re.match(r"([a-z0-9]+)", b)
    return m.group(1) if m else b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", nargs="+", required=True,
                    help="gold treebank files (globs are fine)")
    ap.add_argument("--out", default="data/lemma_prior.json")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="work slugs to leave out (for held-out evaluation)")
    ap.add_argument("--min-count", type=int, default=1,
                    help="drop lemmas below this count")
    args = ap.parse_args()

    paths = []
    for g in args.gold:
        paths.extend(sorted(glob.glob(g)) or ([g] if os.path.exists(g) else []))
    if not paths:
        print("no gold files matched."); return

    freq = Counter()
    sources, skipped = [], []
    for p in paths:
        slug = slug_of(p)
        if slug in args.exclude:
            skipped.append({"file": os.path.basename(p), "slug": slug})
            print(f"  – {os.path.basename(p):40} slug={slug:14} EXCLUDED")
            continue
        try:
            toks = parse_gold(p)
        except Exception as e:
            print(f"  ✗ {os.path.basename(p):40} unreadable: {e!r}")
            continue
        c = Counter(norm_lemma(lem) for _, _, lem, _ in toks)
        freq.update(c)
        sources.append({"file": os.path.basename(p), "slug": slug,
                        "tokens": len(toks), "lemmas": len(c)})
        print(f"  ✓ {os.path.basename(p):40} slug={slug:14} "
              f"{len(toks):7,} tokens, {len(c):6,} lemmas")

    if args.min_count > 1:
        freq = Counter({k: v for k, v in freq.items() if v >= args.min_count})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    payload = {
        "meta": {
            "description": "lemma frequency prior derived from hand-annotated gold treebanks",
            "total_tokens": sum(s["tokens"] for s in sources),
            "n_lemmas": len(freq),
            "excluded_slugs": sorted(set(args.exclude)),
            "sources": sources,
            "skipped": skipped,
            "min_count": args.min_count,
        },
        "freq": dict(freq.most_common()),
    }
    json.dump(payload, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print(f"\n  {payload['meta']['total_tokens']:,} gold tokens → "
          f"{len(freq):,} lemmas")
    print(f"  works contributing: "
          f"{', '.join(sorted({s['slug'] for s in sources})) or '(none)'}")
    if args.exclude:
        print(f"  held out: {', '.join(sorted(set(args.exclude)))}")
    print(f"  → {args.out}")
    print("\n  most frequent lemmas:", ", ".join(
        f"{k}({v})" for k, v in list(freq.most_common(8))))


if __name__ == "__main__":
    main()
