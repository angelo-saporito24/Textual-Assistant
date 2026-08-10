#!/usr/bin/env python3
"""
clausula_rhythm.py — probabilistic prose-rhythm (clausula) analysis.

The reader already treats MORPHOLOGICAL uncertainty as a first-class signal.
This is the prosodic sibling: it measures the rhythm of sentence endings
(clausulae) in the corpus and, crucially, treats the places where the text
UNDERDETERMINES its own rhythm as a distribution rather than guessing.

Why the uncertainty is unavoidable.  Greek syllable weight is partly fixed by
orthography and partly not:

    heavy  — long vowel (η ω), a diphthong, or any vowel closed by 2+ consonants
    light  — short vowel (ε ο) in an open syllable
    UNKNOWN — α ι υ in an open syllable.  These are the *dichrona*: the same
              letter spells both a long and a short vowel and the script does
              not distinguish them.

So a clausula is not one rhythmic pattern but a SET of patterns consistent with
the spelling.  Rather than collapsing that set by fiat, we:

  1. enumerate the consistent patterns for every clausula;
  2. fit a corpus-level pattern distribution by EM, so each clausula's ambiguous
     positions are resolved in proportion to how common those patterns actually
     are (a uniform guess is the starting point, not the answer);
  3. report the residual scansion entropy — how many bits of rhythm the text
     genuinely leaves undetermined.

Steps 2 and 3 are the contribution: existing scansion tools emit a single
deterministic reading, and nothing in the literature reports a distribution over
competing scansions with its entropy.

Convention.  The final syllable of a clausula is metrically indifferent
(syllaba anceps), so the rhythmic pattern is read off the FOUR syllables before
it, giving 16 patterns.  Set --final-determinate to scan all five (32 patterns)
for comparability with the older stylometric literature.

Usage
    python -u clausula_rhythm.py                       # all works in data/
    python -u clausula_rhythm.py --only ion meno
    python -u clausula_rhythm.py --mcl ambiguous       # muta cum liquida sensitivity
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
import json
import math
import argparse
import unicodedata as ud
from collections import Counter, defaultdict

# --- Greek phonology --------------------------------------------------------
YPO = "\u0345"          # combining ypogegrammeni (iota subscript) -> long diphthong
DIA = "\u0308"          # diaeresis -> breaks a diphthong
APOS = "\u02bc\u2019'\u1fbd\u0313\u00b4"

VOWELS = set("αεηιουω")
ALWAYS_LONG = set("ηω")
ALWAYS_SHORT = set("εο")
DICHRONA = set("αιυ")           # α ι υ: ambiguous when the syllable is open
DIPHTHONGS = {"αι", "αυ", "ει", "ευ", "ηυ", "οι", "ου", "υι", "ωυ", "ηι", "ωι"}
DOUBLE_CONS = set("ζξψ")        # count as two consonants
STOPS = set("πβφτδθκγχ")
LIQUIDS = set("λρμν")


def decompose(word):
    """[(base_char, is_vowel, ypogegrammeni, diaeresis)] with diacritics stripped
    but the two structurally significant marks preserved."""
    out = []
    for ch in ud.normalize("NFD", word):
        if ud.combining(ch):
            if not out:
                continue
            if ch == YPO:
                out[-1][2] = True
            elif ch == DIA:
                out[-1][3] = True
            continue
        if ch in APOS:                      # elision: the vowel is simply gone
            continue
        low = ch.lower()
        out.append([low, low in VOWELS, False, False])
    return out


def syllabify(chars, mcl="open"):
    """Split into syllables; return [(nucleus, ypo, n_following_consonants, mcl_flag)].

    n_following_consonants counts the consonants between this nucleus and the
    next one — 2 or more closes the syllable and makes it heavy regardless of
    vowel length.  `mcl_flag` marks a two-consonant cluster that is a stop +
    liquid/nasal, where Attic prose normally does NOT close the syllable."""
    syls = []
    i, n = 0, len(chars)
    while i < n:
        ch, isv, ypo, dia = chars[i]
        if not isv:
            i += 1
            continue
        nucleus, has_ypo = ch, ypo
        # diphthong?  (blocked by a diaeresis on the second element)
        if i + 1 < n and chars[i + 1][1] and not chars[i + 1][3]:
            pair = ch + chars[i + 1][0]
            if pair in DIPHTHONGS:
                nucleus = pair
                has_ypo = ypo or chars[i + 1][2]
                i += 1
        if ypo:
            has_ypo = True
        i += 1
        # consonants up to the next vowel
        cl = []
        while i < n and not chars[i][1]:
            cl.append(chars[i][0]); i += 1
        ncons = sum(2 if c in DOUBLE_CONS else 1 for c in cl)
        is_mcl = (len(cl) == 2 and cl[0] in STOPS and cl[1] in LIQUIDS
                  and not any(c in DOUBLE_CONS for c in cl))
        syls.append((nucleus, has_ypo, ncons, is_mcl))
    return syls


def weight(syl, mcl="open"):
    """'L' heavy, 'S' light, '?' undetermined (open-syllable dichronon)."""
    nucleus, has_ypo, ncons, is_mcl = syl
    if has_ypo or len(nucleus) == 2:        # long diphthong / diphthong
        return "L"
    closed = ncons >= 2
    if closed and is_mcl:
        if mcl == "open":
            closed = False                  # Attic prose default: does not lengthen
        elif mcl == "ambiguous":
            if nucleus in ALWAYS_LONG:
                return "L"
            return "?"                      # weight genuinely undetermined
    if closed:
        return "L"
    if nucleus in ALWAYS_LONG:
        return "L"
    if nucleus in ALWAYS_SHORT:
        return "S"
    return "?"                              # α ι υ, open syllable


SENT_END = re.compile(r"[.;·?!]")


def clausulae_of(doc, n_syl=5, mcl="open", final_determinate=False):
    """Yield (pattern_template, ambiguous_positions) for each sentence ending.
    pattern_template is a list over the scanned positions of 'L'/'S'/'?'."""
    out = []
    for seg in doc["segments"]:
        toks = seg["tokens"]
        for i, t in enumerate(toks):
            if t.get("kind") == "word" or not SENT_END.search(t.get("t", "")):
                continue
            # walk back collecting words until we have enough syllables
            chars, syls = [], []
            for w in reversed(toks[:i]):
                if w.get("kind") != "word":
                    continue
                chars = decompose(w["t"]) + chars
                syls = syllabify(chars, mcl)
                if len(syls) >= n_syl:
                    break
            if len(syls) < n_syl:
                continue
            window = syls[-n_syl:]
            scanned = window if final_determinate else window[:-1]
            tmpl = [weight(s, mcl) for s in scanned]
            out.append(tmpl)
    return out


def patterns_from(tmpl):
    """All concrete L/S patterns consistent with a template containing '?'."""
    idx = [k for k, c in enumerate(tmpl) if c == "?"]
    if not idx:
        return ["".join(tmpl)]
    res = []
    for mask in range(1 << len(idx)):
        p = list(tmpl)
        for b, k in enumerate(idx):
            p[k] = "L" if (mask >> b) & 1 else "S"
        res.append("".join(p))
    return res


def fit_em(templates, n_pos, iters=60, tol=1e-10):
    """EM over the corpus: resolve each clausula's ambiguity in proportion to how
    common the candidate patterns are, then re-estimate the pattern distribution.
    Returns (distribution, n_iterations, log-likelihood trace)."""
    cands = [patterns_from(t) for t in templates]
    allp = ["".join(p) for p in
            [format(m, f"0{n_pos}b").replace("0", "S").replace("1", "L")
             for m in range(1 << n_pos)]]
    prior = {p: 1.0 / len(allp) for p in allp}
    trace = []
    for it in range(iters):
        counts = defaultdict(float)
        ll = 0.0
        for cs in cands:
            z = sum(prior[c] for c in cs)
            if z <= 0:
                continue
            ll += math.log(z)
            for c in cs:
                counts[c] += prior[c] / z
        tot = sum(counts.values()) or 1.0
        new = {p: counts.get(p, 0.0) / tot for p in allp}
        shift = max(abs(new[p] - prior[p]) for p in allp)
        prior = new
        trace.append(ll)
        if shift < tol:
            break
    return prior, it + 1, trace


def H(ps):
    ps = [p for p in ps if p > 0]
    return -sum(p * math.log2(p) for p in ps)


def js_divergence(p, q):
    keys = set(p) | set(q)
    m = {k: 0.5 * (p.get(k, 0) + q.get(k, 0)) for k in keys}
    def kl(a, b):
        return sum(a[k] * math.log2(a[k] / b[k]) for k in keys
                   if a.get(k, 0) > 0 and b.get(k, 0) > 0)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--mcl", choices=["open", "closed", "ambiguous"], default="open",
                    help="muta cum liquida treatment (Attic prose default: open)")
    ap.add_argument("--final-determinate", action="store_true",
                    help="scan all 5 syllables (32 patterns) instead of 4 (16)")
    ap.add_argument("--out", default="audit")
    args = ap.parse_args()

    slugs = args.only or sorted(
        os.path.basename(p)[:-5] for p in
        [os.path.join(args.data, f) for f in os.listdir(args.data)]
        if p.endswith(".json") and not p.endswith("_en.json")
        and os.path.basename(p)[:-5] not in
        ("topics", "glosses", "dtm_meta", "lemma_cache", "demo_lemma_cache"))

    n_pos = 5 if args.final_determinate else 4
    print(f"clausula analysis · {n_pos} scanned positions "
          f"({1<<n_pos} patterns) · muta cum liquida = {args.mcl}\n")

    per_work, all_templates = {}, []
    for slug in slugs:
        p = os.path.join(args.data, f"{slug}.json")
        if not os.path.exists(p):
            continue
        try:
            doc = json.load(open(p, encoding="utf-8"))
            if "segments" not in doc:
                continue
        except Exception:
            continue
        tmpls = clausulae_of(doc, 5, args.mcl, args.final_determinate)
        if not tmpls:
            continue
        amb = [sum(1 for c in t if c == "?") for t in tmpls]
        per_work[slug] = {"templates": tmpls, "amb": amb,
                          "author": doc["work"].get("author", "?")}
        all_templates += tmpls
        print(f"  {slug:22} clausulae {len(tmpls):6}  "
              f"mean ambiguous positions {sum(amb)/len(amb):.2f}/{n_pos}  "
              f"fully determined {100*sum(1 for a in amb if a==0)/len(amb):5.1f}%")

    if not all_templates:
        print("no clausulae found."); return

    print(f"\nfitting corpus pattern distribution by EM over {len(all_templates):,} clausulae …")
    corpus_dist, nit, trace = fit_em(all_templates, n_pos)
    print(f"  converged in {nit} iterations (final log-lik {trace[-1]:,.1f})")

    amb_all = [sum(1 for c in t if c == "?") for t in all_templates]
    mean_amb = sum(amb_all) / len(amb_all)
    # residual scansion entropy: uncertainty left AFTER the corpus prior is applied
    resid = []
    for t in all_templates:
        cs = patterns_from(t)
        z = sum(corpus_dist[c] for c in cs) or 1.0
        resid.append(H([corpus_dist[c] / z for c in cs]))
    naive = sum(amb_all) / len(amb_all)          # bits if each '?' were a coin flip

    print(f"\n{'='*66}\nCORPUS RHYTHM")
    print(f"  clausulae                     {len(all_templates):,}")
    print(f"  mean ambiguous positions      {mean_amb:.3f} of {n_pos}")
    print(f"  naive scansion entropy        {naive:.3f} bits/clausula (each ? a coin flip)")
    print(f"  residual scansion entropy    {sum(resid)/len(resid):.3f} bits/clausula "
          f"(after the corpus prior)")
    print(f"  → the corpus prior removes   "
          f"{100*(naive-sum(resid)/len(resid))/max(1e-9,naive):.1f}% of the raw ambiguity")
    print(f"  entropy of the pattern distribution itself "
          f"{H(list(corpus_dist.values())):.3f} bits (max {n_pos})")
    print(f"\n  most frequent clausula patterns (L=heavy, S=light, final syllable indifferent):")
    for pat, pr in sorted(corpus_dist.items(), key=lambda kv: -kv[1])[:8]:
        print(f"     {pat}  {100*pr:5.2f}%")

    # per-work distributions, resolved under the corpus prior
    print(f"\n  per-work pattern distributions (resolved under the corpus prior):")
    wdist = {}
    for slug, d in per_work.items():
        c = defaultdict(float)
        for t in d["templates"]:
            cs = patterns_from(t)
            z = sum(corpus_dist[x] for x in cs) or 1.0
            for x in cs:
                c[x] += corpus_dist[x] / z
        tot = sum(c.values()) or 1.0
        wdist[slug] = {k: v / tot for k, v in c.items()}
        top = sorted(wdist[slug].items(), key=lambda kv: -kv[1])[:3]
        print(f"     {slug:22} H={H(list(wdist[slug].values())):.3f} bits · top "
              + ", ".join(f"{k} {100*v:.1f}%" for k, v in top))

    # pairwise Jensen-Shannon distance
    order = list(wdist)
    print(f"\n  pairwise Jensen-Shannon divergence (bits, 0 = identical rhythm):")
    print("     " + "".join(f"{s[:8]:>9}" for s in order))
    for a in order:
        row = "".join(f"{js_divergence(wdist[a], wdist[b]):9.4f}" for b in order)
        print(f"     {a[:8]:<8}{row}")

    os.makedirs(args.out, exist_ok=True)
    outp = os.path.join(args.out, "clausula_rhythm.json")
    json.dump({
        "config": {"n_positions": n_pos, "mcl": args.mcl,
                   "final_determinate": args.final_determinate},
        "corpus": {
            "n_clausulae": len(all_templates),
            "mean_ambiguous_positions": round(mean_amb, 4),
            "naive_entropy_bits": round(naive, 4),
            "residual_entropy_bits": round(sum(resid) / len(resid), 4),
            "pattern_distribution_entropy_bits": round(H(list(corpus_dist.values())), 4),
            "pattern_distribution": {k: round(v, 6) for k, v in corpus_dist.items()},
        },
        "per_work": {s: {"n_clausulae": len(per_work[s]["templates"]),
                         "author": per_work[s]["author"],
                         "mean_ambiguous": round(sum(per_work[s]["amb"]) /
                                                 len(per_work[s]["amb"]), 4),
                         "entropy_bits": round(H(list(wdist[s].values())), 4),
                         "distribution": {k: round(v, 6) for k, v in wdist[s].items()}}
                     for s in wdist},
        "js_divergence": {a: {b: round(js_divergence(wdist[a], wdist[b]), 6)
                              for b in order} for a in order},
    }, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n  → {outp}")


if __name__ == "__main__":
    main()
