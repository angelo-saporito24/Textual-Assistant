#!/usr/bin/env python3
"""
build_gold_cache.py — a hand-annotated form→lemma overlay for forms Morpheus lacks.

The gap this closes.  The lemma cache was built over Attic prose vocabulary, so
Homeric forms are largely missing: 49,113 of the Iliad's 111,895 word tokens
(43.9%) have no cache entry at all.  Unknown tokens score zero under any metric
and no ranking layer can touch them, so this single gap outweighs every
re-ranking improvement combined — the frequency prior corrected 1,612 Iliad
tokens; this reaches roughly 27,000.

Why gold rather than a Morpheus run.  The AGDT treebanks already carry a
scholar-assigned lemma for every token of both epics, so the answers exist and
are better than anything a parser would produce.  Measured: an overlay built from
the Odyssey covers 55.4% of the Iliad's unknown tokens from only 5,341 distinct
form→lemma pairs.  (Accent normalisation, the cheap alternative, was tested and
recovers just 1.2% — the gap is real vocabulary, not orthography.)

TWO THINGS THIS DELIBERATELY DOES NOT DO.

1. It does not overwrite the cache.  The overlay is consulted only when the cache
   misses, and lives in its own file, so the 44,879-form Morpheus cache — a
   user-generated artifact with published entropy numbers attached — is untouched.

2. It does not pretend to be a posterior.  A gold lemma is a single scholar-chosen
   answer, so these entries carry probability 1.0 and entropy 0.0.  That is
   honest, but it means their zero entropy reflects HUMAN certainty, not the
   pipeline resolving anything.  Every entry is therefore flagged
   `source: "gold"`, records serve `gold_resolved: true`, and uncertainty
   statistics should exclude them — otherwise the project's central signal
   quietly stops meaning one thing.

CIRCULARITY.  Building from a work's own gold and then evaluating on that work is
meaningless (it would score ~94% by construction).  Use --exclude to hold out the
work under test, exactly as with build_lemma_prior.py; the manifest records what
went in so validate_gold.py can warn.

    # honest evaluation: read the Iliad using Odyssey-derived forms
    python -u build_gold_cache.py --gold gold/homer-odyssey.tb.xml --out data/lemma_gold.json

    # for reading, use everything available
    python -u build_gold_cache.py --gold "gold/*.xml" --out data/lemma_gold.json

    # held-out variant for measurement
    python -u build_gold_cache.py --gold "gold/*.xml" --exclude iliad --out /tmp/gold_no_iliad.json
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
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from validate_gold import parse_gold                       # noqa: E402
from build_lemma_prior import slug_of                      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", nargs="+", required=True)
    ap.add_argument("--out", default="data/lemma_gold.json")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="work slugs to hold out (for honest evaluation)")
    ap.add_argument("--cache", default="data/lemma_cache.json",
                    help="only forms MISSING from this cache are kept")
    ap.add_argument("--min-count", type=int, default=1)
    ap.add_argument("--keep-known", action="store_true",
                    help="also record forms the cache already has (not recommended:"
                         " it would override Morpheus posteriors with a flat 1.0)")
    args = ap.parse_args()

    paths = []
    for g in args.gold:
        paths.extend(sorted(glob.glob(g)) or ([g] if os.path.exists(g) else []))
    if not paths:
        print("no gold files matched."); return

    cache = {}
    if os.path.exists(args.cache):
        try:
            cache = json.load(open(args.cache, encoding="utf-8"))
        except Exception as e:
            print(f"  ! cache unreadable ({e!r}); every gold form will be kept")
    print(f"  existing cache: {len(cache):,} forms")

    # form -> Counter(lemma), so a form attested with two lemmas keeps both and we
    # can see how often the annotators disagreed
    forms = defaultdict(Counter)
    postag = {}
    sources, skipped = [], []
    for p in paths:
        slug = slug_of(p)
        if slug in args.exclude:
            skipped.append({"file": os.path.basename(p), "slug": slug})
            print(f"  – {os.path.basename(p):34} slug={slug:12} EXCLUDED")
            continue
        try:
            toks = parse_gold(p)
        except Exception as e:
            print(f"  ✗ {os.path.basename(p):34} unreadable: {e!r}")
            continue
        for _loc, form, lem, pos in toks:
            if not form or not lem or lem.startswith("punc"):
                continue
            forms[form][lem] += 1
            postag.setdefault((form, lem), pos)
        sources.append({"file": os.path.basename(p), "slug": slug, "tokens": len(toks)})
        print(f"  ✓ {os.path.basename(p):34} slug={slug:12} {len(toks):7,} tokens")

    out, ambiguous, dropped_known = {}, 0, 0
    for form, lemmas in forms.items():
        if (not args.keep_known) and (cache.get(form)):
            dropped_known += 1
            continue
        total = sum(lemmas.values())
        if total < args.min_count:
            continue
        if len(lemmas) > 1:
            ambiguous += 1
        # keep the full attested distribution, normalised — a form the annotators
        # tagged two ways is genuinely ambiguous and should not be flattened to one
        out[form] = {"lemmas": {l: round(c / total, 4) for l, c in lemmas.most_common()},
                     "n": total,
                     "postag": postag.get((form, lemmas.most_common(1)[0][0]), "")}

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({
        "meta": {
            "description": "hand-annotated form→lemma overlay; consulted only when "
                           "the Morpheus cache misses. source=gold, entropy is human "
                           "certainty and should be excluded from uncertainty stats.",
            "source": "gold",
            "n_forms": len(out),
            "n_multi_lemma_forms": ambiguous,
            "skipped_already_in_cache": dropped_known,
            "excluded_slugs": sorted(set(args.exclude)),
            "sources": sources,
            "skipped": skipped,
        },
        "forms": out,
    }, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)

    print(f"\n  {len(forms):,} distinct gold forms seen")
    print(f"  {dropped_known:,} already in the cache — left to Morpheus")
    print(f"  {len(out):,} NEW forms written"
          f" ({ambiguous:,} attested with more than one lemma)")
    print(f"  contributing: {', '.join(sorted({s['slug'] for s in sources})) or '(none)'}")
    if args.exclude:
        print(f"  held out: {', '.join(sorted(set(args.exclude)))}")
    print(f"  → {args.out}")
    ex = list(out.items())[:6]
    if ex:
        print("\n  samples: " + ", ".join(
            f"{f}→{next(iter(v['lemmas']))}({v['n']})" for f, v in ex))


if __name__ == "__main__":
    main()
