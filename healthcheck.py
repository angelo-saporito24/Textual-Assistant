#!/usr/bin/env python3
"""
healthcheck.py — end-to-end diagnostic for the Greek reader.

Replaces the ad-hoc browser-console snippets with something repeatable that also
covers what a console cannot: the data layer on disk, the invariants the
alignment pass is supposed to guarantee, and whether the *deployed* frontend is
actually the current one.

Four layers, in dependency order, so a failure early explains the failures after it:

  1. DATA      — every registry work has Greek + facing English; the real lemma
                 cache (not the 55-form demo stub); glosses; LDA model; corpus
                 embeddings; per-work embedding edges.
  2. API       — status flags, work list, and per-work text / translation /
                 alignment / disambiguation / projection.
  3. INVARIANTS— the properties this session's fixes established, each of which
                 regressed at least once: one English partner per Greek word,
                 no elided function words aligned, proper nouns resolved through
                 the transliteration channel, disambiguation payload complete.
  4. DEPLOYMENT— the served index.html contains the current frontend symbols.
                 Catches the "dropped the file but never restarted" case, which
                 has bitten repeatedly.

Cannot be checked here (needs a real browser): that the page renders, that the
work picker populates visually, and that hover cards appear.  For those the
console snippet is still required — this script verifies everything behind them.

Usage (Colab or local, with the server running):
    python -u healthcheck.py
    python -u healthcheck.py --base http://127.0.0.1:8000
    python -u healthcheck.py --quick            # 3 works instead of all 12
    python -u healthcheck.py --works ion meno

Exit code 0 if no FAILs, 1 otherwise, so it can gate a pipeline.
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
import time
import argparse
import urllib.request
import urllib.error
import unicodedata as ud
from collections import defaultdict

P, F, W, I = "PASS", "FAIL", "WARN", "INFO"
_counts = defaultdict(int)
_fails = []

APOS = "\u02bc\u2019'\u1fbd\u0313\u00b4"


def log(kind, label, detail=""):
    _counts[kind] += 1
    mark = {P: "\u2713", F: "\u2717", W: "\u26a0", I: "\u2139"}[kind]
    print(f"  {mark} {label}" + (f"  \u00b7  {detail}" if detail else ""))
    if kind == F:
        _fails.append(label)


def section(title):
    print(f"\n{'='*70}\n{title}\n{'='*70}")


def get(base, path, timeout=300):
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return json.loads(r.read())


def post(base, path, payload, timeout=120):
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def raw(base, path, timeout=120):
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


# --------------------------------------------------------------------------
def check_data(proj, slugs):
    section("1. DATA LAYER (files on disk)")
    data = os.path.join(proj, "data")
    if not os.path.isdir(data):
        log(F, "data/ directory", f"not found at {data}")
        return
    # readable texts
    missing_grc = [s for s in slugs if not os.path.exists(f"{data}/{s}.json")]
    missing_en = [s for s in slugs if not os.path.exists(f"{data}/{s}_en.json")]
    log(P if not missing_grc else F, f"Greek texts ({len(slugs)-len(missing_grc)}/{len(slugs)})",
        "" if not missing_grc else f"missing: {', '.join(missing_grc)} \u2014 run build_texts.py")
    log(P if not missing_en else F, f"facing translations ({len(slugs)-len(missing_en)}/{len(slugs)})",
        "" if not missing_en else f"missing: {', '.join(missing_en)}")

    # lemma cache: real vs demo stub
    lc = f"{data}/lemma_cache.json"
    if not os.path.exists(lc):
        log(F, "lemma_cache.json", "absent \u2014 the reader will fall back to the 55-form demo stub")
    else:
        try:
            n = len(json.load(open(lc, encoding="utf-8")))
            log(P if n > 40000 else W, "lemma_cache.json", f"{n:,} surface forms"
                + ("" if n > 40000 else " \u2014 suspiciously small; is this the demo stub?"))
        except Exception as e:
            log(F, "lemma_cache.json", f"unreadable: {e!r}")

    # glosses is a flat {lemma: [...]}; topics and dtm_meta are wrapper objects,
    # so len() on them would report the number of top-level keys (3) rather than
    # anything meaningful — pull the real counts out instead.
    gp = f"{data}/glosses.json"
    if not os.path.exists(gp):
        log(F, "glosses.json", "absent")
    else:
        try:
            n = len(json.load(open(gp, encoding="utf-8")))
            log(P if n > 80000 else W, "glosses.json", f"{n:,} LSJ lemmas")
        except Exception as e:
            log(F, "glosses.json", f"unreadable: {e!r}")

    tp = f"{data}/topics.json"
    if not os.path.exists(tp):
        log(F, "topics.json", "absent")
    else:
        try:
            o = json.load(open(tp, encoding="utf-8"))
            K = o.get("K") if isinstance(o, dict) else None
            n = len(o.get("topics", [])) if isinstance(o, dict) else len(o)
            log(P if n else W, "topics.json", f"K={K}, {n} topic labels")
        except Exception as e:
            log(F, "topics.json", f"unreadable: {e!r}")

    dp = f"{data}/dtm_meta.json"
    if not os.path.exists(dp):
        log(W, "dtm_meta.json", "absent (intertext degrades)")
    else:
        try:
            o = json.load(open(dp, encoding="utf-8"))
            log(P, "dtm_meta.json",
                f"{len(o.get('vocab', [])):,} vocab \u00b7 {len(o.get('doc_keys', [])):,} chunks")
        except Exception as e:
            log(F, "dtm_meta.json", f"unreadable: {e!r}")

    # heavier artifacts
    for rel, label in [("model/lda_model.pkl", "serialized LDA model"),
                       ("model/theta.npy", "LDA theta"),
                       ("dtm_baseline.npy", "dtm_baseline.npy (intertext)"),
                       ("corpus_emb/embeddings.npy", "SPhilBerta corpus embeddings"),
                       ("corpus_emb/passages.json", "corpus passages")]:
        log(P if os.path.exists(f"{data}/{rel}") else W, label,
            "" if os.path.exists(f"{data}/{rel}") else "absent (some features degrade)")

    # per-work embedding edges
    have = [s for s in slugs if os.path.exists(f"{data}/alignment/{s}_embed_edges.json")]
    kind = P if len(have) == len(slugs) else (W if have else F)
    log(kind, f"embedding edges ({len(have)}/{len(slugs)} works)",
        "" if len(have) == len(slugs)
        else f"missing for {', '.join(s for s in slugs if s not in have)} \u2014 run build_alignment.py")


def check_api(base, slugs):
    section("2. API LAYER")
    try:
        st = get(base, "/api/status")
    except Exception as e:
        log(F, "/api/status reachable", f"{e!r} \u2014 is the server running on this base URL?")
        return None, {}
    log(P, "/api/status reachable")

    g = st.get("glosses") or {}
    log(P if g.get("loaded") else F, "glosses loaded", f"{g.get('lemmas','?'):,} lemmas"
        if isinstance(g.get("lemmas"), int) else str(g.get("status", "")))
    m = st.get("morphology") or {}
    demo = m.get("is_demo_cache")
    log(P if demo is False else F, "real lemma cache in use",
        f"{m.get('cached_forms','?'):,} forms" if isinstance(m.get("cached_forms"), int)
        else ("DEMO STUB" if demo else "unknown"))
    log(P if st.get("model_loaded") else W, "LDA model loaded", str(st.get("model_detail", "")))
    emb = st.get("embeddings") or {}
    log(P if emb.get("loaded") else W, "SPhilBerta embeddings",
        str(emb.get("detail", "")) if emb.get("loaded") else "off or still loading (~15-30s after start)")
    tr = st.get("translation") or {}
    log(P if tr.get("loaded") else F, "facing translation (default work)", str(tr.get("status", "")))

    try:
        tp = get(base, "/api/topics")
        K = tp.get("K") if isinstance(tp, dict) else None
        log(P if K else W, "/api/topics", f"K={K}")
    except Exception as e:
        log(W, "/api/topics", f"{e!r}")

    try:
        wl = get(base, "/api/works")
        served = [w["id"] for w in wl.get("works", [])]
    except Exception as e:
        log(F, "/api/works", f"{e!r}")
        return st, {}
    missing = [s for s in slugs if s not in served]
    log(P if not missing else F, f"/api/works serves {len(served)} work(s)",
        "" if not missing else f"not served: {', '.join(missing)}")
    return st, {w["id"]: w for w in wl.get("works", [])}


def check_works(base, slugs, cache):
    section("3. PER-WORK ENDPOINTS + INVARIANTS")
    grc_stop_elided = set()
    for w in ("δέ ἀλλά οὐδέ μηδέ γε τε ὥστε ἵνα ὅτε καί μέν γάρ οὖν δή".split()):
        for a in APOS:
            grc_stop_elided.add(w[:-1] + a)

    summary = {}
    for slug in slugs:
        t0 = time.time()
        row = {}
        try:
            work = get(base, f"/api/work?id={slug}")
            segs = work.get("segments") or []
            row["segments"] = len(segs)
            if not segs:
                log(F, f"{slug}: /api/work", "zero segments")
                continue
        except Exception as e:
            log(F, f"{slug}: /api/work", f"{e!r}")
            continue

        try:
            en = get(base, f"/api/translation?id={slug}")
            en_ok = en.get("available") is not False and (en.get("segments") or [])
            row["en_segments"] = len(en.get("segments") or [])
        except Exception as e:
            en_ok = False
            log(F, f"{slug}: /api/translation", f"{e!r}")

        # alignment + invariants
        try:
            al = get(base, f"/api/alignment?id={slug}")
            row["align_n"] = al.get("n", 0)
            row["align_lex"] = al.get("n_lexical", 0)
            row["align_emb"] = al.get("n_embed", 0)
            edges = al.get("edges") or []

            per = defaultdict(set)
            for e in edges:
                per[(e["g"][0], e["g"][1])].add((e["e"][0], e["e"][1]))
            maxdeg = max((len(v) for v in per.values()), default=0)
            row["max_partners"] = maxdeg

            gtext = {(s["id"], t["i"]): t["t"] for s in segs for t in s["tokens"]
                     if t.get("kind") == "word"}
            leaks = [gtext[k] for k in per if gtext.get(k) in grc_stop_elided]
            row["elided_leaks"] = len(leaks)
            row["coverage_tokens"] = len(per)

            ok = (al.get("available") and maxdeg <= 1 and not leaks and row["align_n"] > 0)
            log(P if ok else F, f"{slug}: alignment",
                f"n={row['align_n']:,} (lex {row['align_lex']:,}/emb {row['align_emb']:,}) "
                f"\u00b7 max partners/word {maxdeg} \u00b7 elided leaks {len(leaks)}")
        except Exception as e:
            log(F, f"{slug}: /api/alignment", f"{e!r}")

        # disambiguation
        try:
            d = get(base, f"/api/disambiguate?id={slug}")
            if d.get("available"):
                bt = d.get("by_token") or {}
                need = ("surface", "score", "supported", "p_was", "p_win", "n_cands",
                        "H_before", "H_after", "moved", "was_top", "facing")
                sample = next(iter(bt.values())) if bt else {}
                miss = [f for f in need if f not in sample]
                row["disamb_n"] = d.get("n", 0)
                row["disamb_flips"] = d.get("n_flips", 0)
                log(P if not miss else F, f"{slug}: disambiguation",
                    f"n={d.get('n',0):,} flips={d.get('n_flips',0):,}"
                    + ("" if not miss else f" \u2014 payload missing {miss}; app.py is stale"))
            else:
                log(W, f"{slug}: disambiguation", "unavailable (no embedding edges for this work)")
        except Exception as e:
            log(F, f"{slug}: /api/disambiguate", f"{e!r}")

        row["secs"] = round(time.time() - t0, 1)
        summary[slug] = row
    return summary


def check_specifics(base):
    section("4. TARGETED CHECKS (the cases that regressed this session)")
    # per-candidate glosses (the top-2/3 gloss upgrade)
    try:
        d = post(base, "/api/analyze/words", {"words": ["πόθεν", "θεῷ", "καλός"]})
        c = (d.get("πόθεν") or {}).get("lemmas") or []
        glossed = sum(1 for x in c if x.get("gloss"))
        ok = len(c) >= 2 and glossed >= 1 and any(x.get("lemma") == "πόθεν" for x in c)
        log(P if ok else F, "per-candidate glosses (πόθεν)",
            f"{' / '.join(x.get('lemma','?') for x in c)} \u00b7 {glossed} glossed")
        th = (d.get("θεῷ") or {}).get("lemmas") or []
        ok2 = any(x.get("lemma") == "θεός" and x.get("gloss") for x in th)
        log(P if ok2 else W, "θεός surfaces as a candidate with a gloss",
            " / ".join(x.get("lemma", "?") for x in th))
    except Exception as e:
        log(F, "/api/analyze/words", f"{e!r}")

    # proper-noun transliteration channel must beat embedding
    try:
        al = get(base, "/api/alignment?id=ion")
        work = get(base, "/api/work?id=ion")
        en = get(base, "/api/translation?id=ion")
        et = {(s["id"], t["i"]): t["t"] for s in en["segments"] for t in s["tokens"]
              if t.get("kind") == "word"}
        gt = {(s["id"], t["i"]): t["t"] for s in work["segments"] for t in s["tokens"]
              if t.get("kind") == "word"}
        pairs = defaultdict(set)
        via = defaultdict(set)
        for e in al.get("edges") or []:
            k = (e["g"][0], e["g"][1])
            pairs[k].add(et.get((e["e"][0], e["e"][1])))
            via[k].add(e.get("via"))
        found = {}
        for k, g in gt.items():
            if g in ("Ὁμήρῳ", "Ὁμήρου", "Ἐφέσου", "Ἴωνα") and k in pairs:
                found.setdefault(g, (sorted(x for x in pairs[k] if x), sorted(via[k])))
        for name, exp in (("Ὁμήρῳ", "Homer"), ("Ἐφέσου", "Ephesus"), ("Ἴωνα", "Ion")):
            if name in found:
                got, v = found[name]
                log(P if any(exp in (x or "") for x in got) else F,
                    f"proper noun {name} \u2192 {exp}", f"{got} via {v}")
            else:
                log(W, f"proper noun {name}", "not aligned in this build")
    except Exception as e:
        log(W, "proper-noun channel", f"{e!r}")

    # passage projection
    try:
        work = get(base, "/api/work?id=ion")
        txt = " ".join(t["t"] for s in work["segments"][:3] for t in s["tokens"]
                       if t.get("kind") == "word")[:400]
        r = post(base, "/api/analyze/passage",
                 {"text": txt, "work": "ion", "top_k_related": 3})
        tt = r.get("top_topics") or []
        log(P if tt else W, "passage projection (concept space)",
            ", ".join(f"{t.get('label')} {t.get('weight')}" for t in tt[:2]) or "no topics returned")
    except Exception as e:
        log(W, "/api/analyze/passage", f"{e!r}")


def check_deployment(base):
    section("5. DEPLOYMENT (is the served frontend current?)")
    try:
        html = raw(base, "/")
    except Exception as e:
        log(F, "GET / (frontend served)", f"{e!r}")
        return
    log(P, "GET / (frontend served)", f"{len(html):,} bytes")
    markers = {
        "glossCands": "top-candidate gloss upgrade",
        "showOfflineBanner": "offline guardrail",
        "workPick": "multi-work picker",
        "DISAMBIG": "cross-lingual disambiguation overlay",
        "facing-chip": "facing-text provenance chip",
        "--cf:": "violet confidence intensity (4a)",
    }
    for sym, what in markers.items():
        log(P if sym in html else F, f"frontend carries {what}",
            "" if sym in html else f"symbol '{sym}' absent \u2014 old index.html, or server not restarted")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--proj", default=None, help="project dir (auto-detected in Colab)")
    ap.add_argument("--works", nargs="*", help="limit to these slugs")
    ap.add_argument("--quick", action="store_true", help="3 works instead of all")
    args = ap.parse_args()

    proj = args.proj
    if not proj:
        import glob
        cands = [os.path.dirname(os.path.dirname(a))
                 for a in glob.glob("/content/drive/MyDrive/**/backend/app.py", recursive=True)
                 if os.path.exists(os.path.join(os.path.dirname(os.path.dirname(a)),
                                                "data", "ion.json"))]
        proj = cands[0] if cands else "."
    print(f"Greek reader health check\n  base   {args.base}\n  project {proj}")

    # registry
    sys.path.insert(0, os.path.join(proj, "backend"))
    try:
        from works import ordered_slugs
        slugs = ordered_slugs()
    except Exception as e:
        print(f"  ! works.py not importable ({e}); falling back to data/ scan")
        d = os.path.join(proj, "data")
        slugs = sorted(f[:-5] for f in os.listdir(d)
                       if f.endswith(".json") and not f.endswith("_en.json")
                       and os.path.exists(os.path.join(d, f[:-5] + "_en.json"))) if os.path.isdir(d) else []
    if args.works:
        slugs = args.works
    elif args.quick:
        slugs = slugs[:3]
    print(f"  works   {len(slugs)}")

    check_data(proj, slugs)
    st, served = check_api(args.base, slugs)
    summary = {}
    if st is not None:
        summary = check_works(args.base, slugs, served)
        check_specifics(args.base)
        check_deployment(args.base)

    if summary:
        section("COVERAGE SUMMARY")
        print(f"  {'work':22}{'segs':>7}{'align':>9}{'lex':>8}{'emb':>8}{'disamb':>8}{'flips':>7}")
        for s, r in summary.items():
            print(f"  {s:22}{r.get('segments',0):7}{r.get('align_n',0):9,}"
                  f"{r.get('align_lex',0):8,}{r.get('align_emb',0):8,}"
                  f"{r.get('disamb_n',0):8,}{r.get('disamb_flips',0):7,}")

    section("RESULT")
    print(f"  {_counts[P]} passed \u00b7 {_counts[F]} failed \u00b7 {_counts[W]} warnings")
    if _fails:
        print("\n  failures:")
        for f in _fails:
            print(f"    \u2717 {f}")
        print("\n  NOTE: a FAIL early in the list usually explains the ones after it \u2014"
              "\n  fix in order (data \u2192 api \u2192 invariants \u2192 deployment).")
    else:
        print("\n  no failures. Browser-side checks (page renders, picker populates,"
              "\n  hover cards appear) still need the console snippet.")
    sys.exit(1 if _fails else 0)


if __name__ == "__main__":
    main()
