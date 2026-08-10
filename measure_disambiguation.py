#!/usr/bin/env python3
"""
measure_disambiguation.py — quantify the cross-lingual disambiguation effect.

Turns the disambiguation feature from "it fired N times" into the paper's
headline number: how much morphological entropy the facing translation actually
removes, across the whole corpus.

It also emits a STRATIFIED AUDIT SAMPLE, because the entropy reduction is only
meaningful if the flips are right.  The embedding alignment has real error, and a
flip driven by a bad edge produces *spurious* confidence — worse than no
reduction at all.  The sample is stratified by the driving edge's cosine so you
can see whether low-score flips are systematically worse, and pick a defensible
SCORE_MIN.  Hand-score the `correct?` column and re-run with --scored to get
precision-weighted figures.

Run against a live reader (start the server first):

    python -u measure_disambiguation.py
    python -u measure_disambiguation.py --base http://127.0.0.1:8000 --out audit
    python -u measure_disambiguation.py --per-band 12       # bigger audit sample

writes:
    <out>/disambiguation_stats.json   machine-readable, per-work + corpus
    <out>/flip_audit.csv              stratified sample to hand-check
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
import math
import random
import argparse
import urllib.request
from collections import defaultdict

BANDS = [(0.45, 0.55), (0.55, 0.65), (0.65, 0.75), (0.75, 0.85), (0.85, 1.01)]


def get(base, path, timeout=180):
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return json.loads(r.read())


def pct(xs, q):
    if not xs:
        return 0.0
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


def band_of(score):
    for lo, hi in BANDS:
        if lo <= score < hi:
            return f"{lo:.2f}-{hi if hi <= 1 else 1.0:.2f}"
    return "other"


_YES = {"y", "yes", "1", "true", "t", "correct", "ok"}
_NO = {"n", "no", "0", "false", "f", "wrong", "bad"}


def report_scored(path):
    """Read a hand-scored flip_audit.csv and report precision-weighted figures.

    The point: a WRONG flip is not merely a miss.  It sharpens the posterior
    around the wrong lemma, so its entropy 'reduction' is actively harmful.  The
    effective reduction therefore credits correct flips and DEBITS wrong ones —
    which is the honest version of the headline number."""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if not rows:
        print(f"{path}: empty"); return
    scored = []
    for r in rows:
        v = (r.get("correct?") or "").strip().lower()
        if v in _YES:
            r["_ok"] = True
        elif v in _NO:
            r["_ok"] = False
        else:
            continue
        try:
            r["_d"] = float(r.get("delta") or 0.0)
            r["_s"] = float(r.get("score") or 0.0)
        except ValueError:
            continue
        scored.append(r)

    print(f"scored audit: {len(scored)} of {len(rows)} sampled flips marked\n")
    if not scored:
        print("  nothing marked yet — fill in the `correct?` column (y/n).")
        return

    ok = [r for r in scored if r["_ok"]]
    bad = [r for r in scored if not r["_ok"]]
    print(f"  overall precision      {len(ok)}/{len(scored)} = "
          f"{100*len(ok)/len(scored):.0f}%")
    print(f"\n  precision by driving edge cosine:")
    print(f"    {'band':12}{'n':>5}{'correct':>9}{'precision':>11}{'mean Δ(ok)':>12}")
    by = defaultdict(list)
    for r in scored:
        by[band_of(r["_s"])].append(r)
    rec = None
    for lo, hi in BANDS:
        key = f"{lo:.2f}-{hi if hi <= 1 else 1.0:.2f}"
        rs = by.get(key, [])
        if not rs:
            continue
        good = [r for r in rs if r["_ok"]]
        p = len(good) / len(rs)
        md = (sum(r["_d"] for r in good) / len(good)) if good else 0.0
        print(f"    {key:12}{len(rs):5}{len(good):9}{100*p:10.0f}%{md:12.3f}")
        if p >= 0.80 and rec is None:
            rec = lo

    gain = sum(r["_d"] for r in ok)
    loss = sum(r["_d"] for r in bad)
    n = len(scored)
    print(f"\n  entropy accounting over the scored sample:")
    print(f"    credited (correct flips)   {gain:+.3f} bits")
    print(f"    debited  (wrong flips)     {-loss:+.3f} bits")
    print(f"    EFFECTIVE net              {gain-loss:+.3f} bits "
          f"({(gain-loss)/n:+.4f} bits/flip)")
    naive = (gain + loss) / n
    print(f"    (naive, ignoring errors)   {naive:+.4f} bits/flip)")
    if abs(naive) > 1e-9:
        print(f"    → the naive figure overstates the effect by "
              f"{100*(naive-(gain-loss)/n)/abs(naive):.0f}%")
    if rec is not None:
        print(f"\n  suggested SCORE_MIN in app.py: {rec:.2f} "
              f"(lowest band reaching 80% precision)")
    else:
        print(f"\n  no band reached 80% precision — raise SCORE_MIN above "
              f"{BANDS[-1][0]:.2f} or tighten the guardrails.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--out", default="audit")
    ap.add_argument("--per-band", type=int, default=8,
                    help="flips to sample per score band per corpus (audit size)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scored", metavar="CSV",
                    help="analyse a hand-scored flip_audit.csv (no server needed)")
    args = ap.parse_args()
    if args.scored:
        report_scored(args.scored)
        return
    random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    works = get(args.base, "/api/works")["works"]
    print(f"measuring disambiguation across {len(works)} work(s)\n")

    per_work, all_rows = {}, []
    for w in works:
        slug = w["id"]
        d = get(args.base, f"/api/disambiguate?id={slug}")
        if not d.get("available"):
            print(f"  – {slug:22} no embedding edges — skipped")
            continue
        bt = d.get("by_token", {})
        deltas, hb, ha, flips = [], [], [], 0
        for k, e in bt.items():
            b, a = e.get("H_before", 0.0), e.get("H_after", 0.0)
            hb.append(b); ha.append(a); deltas.append(b - a)
            row = {
                "work": slug, "token_key": k,
                "surface": e.get("surface"), "facing": e.get("facing"),
                "score": e.get("score"), "was_top": e.get("was_top"),
                "supported": e.get("supported") or "",
                "moved": e.get("moved") or "", "flip": bool(e.get("moved")),
                "supported_differs": bool(e.get("supported") and e.get("supported") != e.get("was_top")),
                "p_was": e.get("p_was"), "p_win": e.get("p_win"),
                "n_cands": e.get("n_cands"),
                "H_before": b, "H_after": a, "delta": round(b - a, 4),
                "top_gloss": (e.get("reranked") or [{}])[0].get("gloss") or "",
            }
            all_rows.append(row)
            if row["flip"]:
                flips += 1
        n = len(bt)
        per_work[slug] = {
            "n": n, "flips": flips,
            "supported_differs": d.get("n_supported_differs", 0),
            "mean_H_before": round(sum(hb) / n, 4) if n else 0,
            "mean_H_after": round(sum(ha) / n, 4) if n else 0,
            "mean_delta": round(sum(deltas) / n, 4) if n else 0,
            "total_bits_removed": round(sum(deltas), 2),
        }
        s = per_work[slug]
        print(f"  {slug:22} n={n:5} flips={flips:5}  H {s['mean_H_before']:.3f} → "
              f"{s['mean_H_after']:.3f}  (−{s['mean_delta']:.3f} bits/token, "
              f"{s['total_bits_removed']:.0f} bits total)")

    if not all_rows:
        print("\nno disambiguation data — run build_alignment.py first.")
        return

    # ---- corpus aggregate -------------------------------------------------
    N = len(all_rows)
    flips = [r for r in all_rows if r["flip"]]
    deltas = [r["delta"] for r in all_rows]
    fdeltas = [r["delta"] for r in flips]
    total_bits = sum(deltas)

    print(f"\n{'='*66}\nCORPUS TOTAL")
    print(f"  disambiguated tokens        {N:,}")
    sd = [r for r in all_rows if r["supported_differs"]]
    print(f"  flips (top reading CHANGED)  {len(flips):,}  ({100*len(flips)/N:.0f}%)")
    print(f"  translation contradicts top  {len(sd):,}  (of which {len(sd)-len(flips):,} were "
          f"too weak to overturn a confident prior)")
    print(f"  mean H before               {sum(r['H_before'] for r in all_rows)/N:.4f} bits")
    print(f"  mean H after                {sum(r['H_after'] for r in all_rows)/N:.4f} bits")
    print(f"  mean reduction              {sum(deltas)/N:.4f} bits/token "
          f"({100*sum(deltas)/max(1e-9,sum(r['H_before'] for r in all_rows)):.1f}% of prior entropy)")
    print(f"  TOTAL uncertainty removed   {total_bits:,.0f} bits")
    print(f"  mean reduction on flips     {sum(fdeltas)/max(1,len(fdeltas)):.4f} bits")
    print(f"\n  delta distribution (bits): p10 {pct(deltas,.10):.3f} · median "
          f"{pct(deltas,.50):.3f} · p90 {pct(deltas,.90):.3f} · max {max(deltas):.3f}")
    neg = [d for d in deltas if d < 0]
    if neg:
        print(f"  ! {len(neg)} tokens where entropy INCREASED (mean {sum(neg)/len(neg):.3f}) "
              f"— re-ranking against a confident prior")

    # ---- score-band breakdown (the precision question) --------------------
    print(f"\n  flips by driving edge cosine — low bands are the ones to audit:")
    byband = defaultdict(list)
    for r in flips:
        byband[band_of(r["score"] or 0)].append(r)
    print(f"    {'band':12}{'flips':>7}{'mean Δ':>9}{'mean p_win':>12}")
    for lo, hi in BANDS:
        key = f"{lo:.2f}-{hi if hi <= 1 else 1.0:.2f}"
        rs = byband.get(key, [])
        if not rs:
            continue
        print(f"    {key:12}{len(rs):7}{sum(r['delta'] for r in rs)/len(rs):9.3f}"
              f"{sum(r['p_win'] for r in rs)/len(rs):12.3f}")

    # ---- stratified audit sample -----------------------------------------
    sample = []
    for lo, hi in BANDS:
        key = f"{lo:.2f}-{hi if hi <= 1 else 1.0:.2f}"
        rs = byband.get(key, [])
        sample += random.sample(rs, min(args.per_band, len(rs)))
    random.shuffle(sample)

    csv_path = os.path.join(args.out, "flip_audit.csv")
    cols = ["correct?", "work", "surface", "facing", "score", "was_top", "supported", "moved",
            "p_was", "p_win", "H_before", "H_after", "delta", "top_gloss", "token_key"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in sample:
            wr.writerow({"correct?": "", **{c: r.get(c, "") for c in cols[1:]}})

    stats_path = os.path.join(args.out, "disambiguation_stats.json")
    json.dump({
        "corpus": {
            "n_disambiguated": N, "n_flips": len(flips),
            "mean_H_before": round(sum(r["H_before"] for r in all_rows) / N, 4),
            "mean_H_after": round(sum(r["H_after"] for r in all_rows) / N, 4),
            "mean_delta_bits": round(sum(deltas) / N, 4),
            "total_bits_removed": round(total_bits, 2),
            "delta_p10": round(pct(deltas, .10), 4),
            "delta_median": round(pct(deltas, .50), 4),
            "delta_p90": round(pct(deltas, .90), 4),
            "n_entropy_increased": len(neg),
        },
        "per_work": per_work,
        "flips_by_band": {k: {"n": len(v),
                              "mean_delta": round(sum(r["delta"] for r in v) / len(v), 4)}
                          for k, v in byband.items()},
    }, open(stats_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(f"\n  → {stats_path}")
    print(f"  → {csv_path}  ({len(sample)} flips, stratified by cosine)")
    print("\n  NEXT: open flip_audit.csv and mark `correct?` y/n for each row.")
    print("  A high error rate in the low bands means SCORE_MIN (0.45 in app.py)")
    print("  should be raised — that is the number the audit is for.")


if __name__ == "__main__":
    main()
