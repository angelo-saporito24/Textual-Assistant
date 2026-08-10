"""
build_alignment.py — Embedding-based Greek↔English token alignment, all works.

The reader's built-in alignment is lexical: Greek lemma → LSJ gloss → English word.
That only fires when the translator's word matches the dictionary gloss, so it tops
out around 61% of CONTENT tokens (synonym gaps like ῥαψῳδούς↔rhapsodes are invisible
to it — LSJ says "reciter").  This script aligns Greek words to English words by
MEANING-IN-CONTEXT using SPhilBerta's contextual token embeddings + an iterative
mutual-argmax (SimAlign-style) matcher, catching what the lexicon cannot.  The
reader merges these with its lexical edges (hybrid) and also uses them, being
gloss-INDEPENDENT, as the evidence for cross-lingual disambiguation.

Run in Colab (needs sentence-transformers + torch).  Use `python -u` so progress
prints live — a plain subprocess buffers stdout in Colab:

    python -u build_alignment.py                     # every work with data present
    python -u build_alignment.py --only ion meno     # a subset
    python -u build_alignment.py --force             # rebuild works already done
    python -u build_alignment.py --max-segments 40   # quick smoke test per work

writes:  <proj>/data/alignment/<slug>_embed_edges.json   (one file per work)

A GPU makes this dramatically faster; on CPU the large works (Republic ~88k Greek
words, Metaphysics ~79k) take a while.  Works already built are skipped unless
--force, so you can run it in stages.

Tuning (env vars):
    ALIGN_THRESH     min cosine to keep an edge                (default 0.30)
    ALIGN_ITERS      itermax passes                            (default 3)
    ALIGN_CHUNK      max words per encoded chunk               (default 80)
    ALIGN_PREFILTER  1 = drop function words BEFORE matching   (default 1)
    ALIGN_POSW       positional-prior weight, 0 disables        (default 0.10)
    EMB_MODEL        model id                                  (default bowphs/SPhilBerta)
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
import numpy as np

MODEL = os.environ.get("EMB_MODEL", "bowphs/SPhilBerta")
THRESH = float(os.environ.get("ALIGN_THRESH", "0.30"))
ITERS = int(os.environ.get("ALIGN_ITERS", "3"))
CHUNK = int(os.environ.get("ALIGN_CHUNK", "80"))
PREFILTER = os.environ.get("ALIGN_PREFILTER", "1") not in ("0", "false", "False")
POSW = float(os.environ.get("ALIGN_POSW", "0.10"))   # positional-prior weight (0 = off)

# --- stoplists -------------------------------------------------------------
# Mirrors backend/app.py.  Duplicated deliberately: this script runs standalone
# in Colab and must not import app.py (which would load models and data).
#
# THE PRE-FILTER IS THE POINT.  The reader can filter function-word edges after
# the fact, but by then the damage is done: if the article stole "Welcome" in the
# mutual-argmax, dropping that edge leaves χαίρειν unaligned rather than
# reassigning it.  Removing function words BEFORE matching lets content words
# compete only against each other, which recovers exactly those cases.
_EN_FUNC = set("""the a an of to in on at for from with by into onto upon about over under
through between among against toward towards within without and or but nor so yet if than
because while although though unless since i you he she it we they me him her us them my mine
your yours his hers its our ours their theirs myself yourself himself herself itself ourselves
themselves this that these those which whose whom is am are was were be been being have has had
having do does did doing will would shall should may might can could must ought there here also
too either neither""".split())

# ὦ is the vocative particle ("O …"), not a content word — without it the
# dialogue openings burn matches on ὦ↔some / ὦ↔come / ὦ↔son.
_GRC_STOP = set("""ὁ καί δέ τε ἀλλά γάρ μέν οὖν δή μή οὐ οὐδέ μηδέ γε ἄν ὡς εἰ ἐάν ἤ
ὅτι ἵνα ὥστε οὕτω οὕτως τις τίς ὅς ὅστις οὗτος ὅδε ἐκεῖνος αὐτός ἐγώ σύ ἡμεῖς ὑμεῖς
σφεῖς ἐν εἰς ἐκ ἐξ πρός ἐπί διά κατά μετά παρά περί ὑπό ἀπό ἀνά σύν ἐς εἰμί ὦ""".split())

# Surface-form fallback when the lemma cache isn't available.
_GRC_STOP_SURFACE = set("""ὁ ἡ τό οἱ αἱ τά τοῦ τῆς τῶν τόν τήν τούς τάς τῷ τῇ τοῖς ταῖς
καί δέ τε ἀλλά γάρ μέν οὖν δή μή οὐ οὐκ οὐχ οὐδέ μηδέ γε ἄν ὡς εἰ ἐάν ἤ ὅτι ἵνα ὥστε
ἐν εἰς ἐκ ἐξ πρός ἐπί διά κατά μετά παρά περί ὑπό ἀπό ἀνά σύν ὦ""".split())


def _norm_en(w):
    return re.sub(r"[^a-z]", "", w.lower())


def _base(lemma):
    return re.sub(r"\d+$", "", lemma or "")


class Stop:
    """Function-word test for both sides, using the lemma cache when present."""

    def __init__(self, data_dir):
        self.cache = {}
        p = os.path.join(data_dir, "lemma_cache.json")
        if os.path.exists(p):
            try:
                self.cache = json.load(open(p, encoding="utf-8"))
            except Exception as e:
                print(f"  ! lemma_cache unreadable ({e}); using surface stoplist")
        self.have_cache = bool(self.cache)

    def grc(self, surface_key, surface_text):
        """True if this Greek token is a function word (skip it)."""
        d = self.cache.get(surface_key) if self.have_cache else None
        if isinstance(d, dict) and d:
            top = _base(max(d, key=lambda k: d.get(k, 0)))
            return top in _GRC_STOP
        return (surface_text or "").strip() in _GRC_STOP_SURFACE

    def eng(self, text):
        n = _norm_en(text)
        return (not n) or n in _EN_FUNC


# --- token / embedding helpers ---------------------------------------------
def word_tokens(seg):
    """(index, surface, morph_key) for the word tokens the reader renders."""
    return [(t["i"], t["t"], t.get("w"))
            for t in seg["tokens"] if t.get("kind") == "word" and t.get("t")]


def embed_words(words, tok_emb_fn):
    """Pool SPhilBerta subword token-embeddings into one unit vector per word.
    tok_emb_fn(text) -> (emb (n_subtok x dim), offsets [(char_start,char_end)...]).
    Returns (word_indices, matrix (n_words x dim))."""
    if not words:
        return [], np.zeros((0, 1))
    text = " ".join(w for _, w, _ in words)
    spans, pos = [], 0
    for _, w, _ in words:
        start = text.index(w, pos)
        spans.append((start, start + len(w)))
        pos = start + len(w)
    emb, offsets = tok_emb_fn(text)
    idxs, vecs = [], []
    for wi, (a, b) in enumerate(spans):
        sub = [k for k, (oa, ob) in enumerate(offsets) if ob > oa and oa >= a and ob <= b]
        if not sub:                                   # fallback: any overlap
            sub = [k for k, (oa, ob) in enumerate(offsets) if ob > oa and not (ob <= a or oa >= b)]
        if not sub:
            continue
        v = emb[sub].mean(axis=0)
        vecs.append(v / (np.linalg.norm(v) + 1e-9))
        idxs.append(words[wi][0])
    return idxs, (np.stack(vecs) if vecs else np.zeros((0, emb.shape[1])))


def itermax(S, thresh, iters):
    """Iterative mutual-argmax over a (G x E) cosine matrix: repeatedly take
    mutual nearest-neighbour pairs above threshold, masking matched rows/cols.
    Higher recall than a single mutual-argmax, still precision-oriented."""
    G, E = S.shape
    if G == 0 or E == 0:
        return []
    work = S.astype(np.float64).copy()
    out = []
    for _ in range(max(1, iters)):
        g2e = work.argmax(axis=1)
        e2g = work.argmax(axis=0)
        added = False
        for gi in range(G):
            ej = int(g2e[gi])
            if work[gi, ej] >= thresh and int(e2g[ej]) == gi:
                out.append((gi, ej, float(S[gi, ej])))
                work[gi, :] = -1.0
                work[:, ej] = -1.0
                added = True
        if not added:
            break
    return out


def align_pair(gidx, gvec, eidx, evec, thresh, iters, posw=None):
    """Return [(greek_word_i, english_word_i, cosine)] for one chunk pair.

    POSITIONAL PRIOR: SPhilBerta cosines sit compressed high (median ~0.8), so
    the threshold barely discriminates and mutual-argmax will happily pair a
    Greek word with a same-ish-meaning English word at the far end of the chunk
    (τραγῳδίας↔comedy).  Translation preserves word order *locally*, so we
    subtract a mild penalty proportional to the difference in relative position.
    Matching is done on the adjusted score; the reported score stays the true
    cosine.  ALIGN_POSW=0 restores the old behaviour."""
    if len(gidx) == 0 or len(eidx) == 0:
        return []
    S = gvec @ evec.T                                 # unit vectors → cosine
    w = POSW if posw is None else posw
    if w:
        g_rel = (np.arange(len(gidx)) / max(1, len(gidx) - 1)).reshape(-1, 1)
        e_rel = (np.arange(len(eidx)) / max(1, len(eidx) - 1)).reshape(1, -1)
        adj = S - w * np.abs(g_rel - e_rel)
    else:
        adj = S
    return [(gidx[gi], eidx[ej], float(S[gi, ej]))
            for gi, ej, _ in itermax(adj, thresh, iters)]


def chunk_proportional(gw, ew, size):
    """Split a long segment pair into positionally-corresponding chunks.

    Two reasons: (1) the encoder truncates long inputs, so late words would get
    no embedding at all; (2) chunking preserves locality, which keeps a word from
    matching a same-meaning word far away in the segment.  The English side is
    split proportionally so the chunks stay in rough correspondence."""
    if len(gw) <= size and len(ew) <= size:
        return [(gw, ew)]
    n = max(1, int(round(max(len(gw), len(ew)) / float(size))))
    out = []
    for k in range(n):
        ga, gb = len(gw) * k // n, len(gw) * (k + 1) // n
        ea, eb = len(ew) * k // n, len(ew) * (k + 1) // n
        if gw[ga:gb] and ew[ea:eb]:
            out.append((gw[ga:gb], ew[ea:eb]))
    return out


def pair_segments(grc, eng, min_cover=0.6, verbose=True):
    """Return [(greek_segment, english_segment)] pairs.

    Dialogic works pair by speaker turn within a locus (k-th Σωκράτης turn ↔
    k-th Socrates turn), matching the reader's own lexical pairing.  Works with
    no speaker markup (Apology, the Aristotle treatises) pair positionally
    within the locus, which for Bekker columns is effectively 1:1.

    ROBUSTNESS: the two editions do not always attribute speech the same way.
    The Symposium is the case in point — the Greek TEI attributes the whole
    dialogue to the outer narrator (Ἀπολλόδωρος 296/298 segments) while the
    English marks the *embedded* speakers (Phaedrus, Pausanias, Eryximachus …).
    Speaker pairing then matches only the handful of outer-frame turns and
    silently drops ~70% of the work.  So: if speaker pairing covers less than
    `min_cover` of the Greek segments, fall back to positional pairing."""
    from collections import defaultdict

    def ranks(doc):
        r = {}
        for s in doc["segments"]:
            sp = s.get("speaker")
            if sp and sp not in r:
                r[sp] = len(r)
        return r

    grank, erank = ranks(grc), ranks(eng)
    dialogic = bool(grank) and bool(erank)

    gby, eby = defaultdict(list), defaultdict(list)
    for s in grc["segments"]:
        gby[s["locus"]].append(s)
    for s in eng["segments"]:
        eby[s["locus"]].append(s)

    def positional():
        out = []
        for locus, gsegs in gby.items():
            esegs = eby.get(locus, [])
            if not esegs:
                continue
            for k, gs in enumerate(gsegs):
                out.append((gs, esegs[k] if k < len(esegs) else esegs[-1]))
        return out

    if not dialogic:
        return positional()

    pairs = []
    for locus, gsegs in gby.items():
        esegs = eby.get(locus, [])
        if not esegs:
            continue
        e_by_ro, eocc = {}, {}
        for es in esegs:
            r = erank.get(es.get("speaker"))
            if r is None:
                continue
            k = eocc.get(r, 0); eocc[r] = k + 1
            e_by_ro[(r, k)] = es
        gocc = {}
        for gs in gsegs:
            r = grank.get(gs.get("speaker"))
            if r is None:
                continue
            k = gocc.get(r, 0); gocc[r] = k + 1
            es = e_by_ro.get((r, k))
            if es is not None:
                pairs.append((gs, es))

    n_grc = len(grc["segments"]) or 1
    if len(pairs) < min_cover * n_grc:
        alt = positional()
        if len(alt) > len(pairs):
            if verbose:
                print(f"      ! speaker markup disagrees across editions "
                      f"({len(pairs)}/{n_grc} segments paired) — using positional "
                      f"pairing instead ({len(alt)} pairs)")
            return alt
    return pairs


def _make_tok_emb_fn(model):
    """Real SPhilBerta token embeddings via the underlying transformer, with
    char offsets from the fast tokenizer (guaranteed index-aligned)."""
    import torch
    tok = model.tokenizer
    auto = model[0].auto_model
    device = next(auto.parameters()).device

    def fn(text):
        enc = tok(text, return_offsets_mapping=True, return_tensors="pt",
                  truncation=True, max_length=512)
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = auto(**enc)
        return out.last_hidden_state[0].cpu().numpy(), offsets

    return fn


def build_work(slug, data_dir, out_dir, tok_emb_fn, stop, max_segments=None):
    """Align one work; write <slug>_embed_edges.json.  Returns a stats dict."""
    gp = os.path.join(data_dir, f"{slug}.json")
    ep = os.path.join(data_dir, f"{slug}_en.json")
    if not (os.path.exists(gp) and os.path.exists(ep)):
        return {"skipped": "no data (run build_texts.py first)"}
    grc = json.load(open(gp, encoding="utf-8"))
    eng = json.load(open(ep, encoding="utf-8"))

    pairs = list(pair_segments(grc, eng))
    if max_segments:
        pairs = pairs[:max_segments]

    edges, scores, sample = [], [], []
    n_grc_drop = n_eng_drop = 0
    t0 = time.time()
    for pi, (gs, es) in enumerate(pairs):
        gw, ew = word_tokens(gs), word_tokens(es)
        if PREFILTER:
            g2 = [t for t in gw if not stop.grc(t[2], t[1])]
            e2 = [t for t in ew if not stop.eng(t[1])]
            n_grc_drop += len(gw) - len(g2)
            n_eng_drop += len(ew) - len(e2)
            gw, ew = g2, e2
        if not gw or not ew:
            continue
        for gchunk, echunk in chunk_proportional(gw, ew, CHUNK):
            gidx, gvec = embed_words(gchunk, tok_emb_fn)
            eidx, evec = embed_words(echunk, tok_emb_fn)
            gmap = {i: t for i, t, _ in gchunk}
            emap = {i: t for i, t, _ in echunk}
            for gi, ei, sc in align_pair(gidx, gvec, eidx, evec, THRESH, ITERS):
                edges.append({"g": [gs["id"], gi], "e": [es["id"], ei],
                              "score": round(sc, 3), "via": "embed"})
                scores.append(sc)
                if len(sample) < 25:
                    sample.append(f"{gmap.get(gi)} \u2194 {emap.get(ei)}  ({sc:.2f})")
        if pi and pi % 200 == 0:
            print(f"      … {pi}/{len(pairs)} segment pairs, {len(edges)} edges "
                  f"({time.time()-t0:.0f}s)", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{slug}_embed_edges.json")
    json.dump({"model": MODEL, "threshold": THRESH, "iters": ITERS,
               "prefilter": PREFILTER, "chunk": CHUNK, "posw": POSW, "edges": edges},
              open(out_path, "w", encoding="utf-8"), ensure_ascii=False)

    st = {"edges": len(edges), "pairs": len(pairs), "secs": round(time.time() - t0, 1),
          "dropped_grc_func": n_grc_drop, "dropped_eng_func": n_eng_drop,
          "sample": sample}
    if scores:
        s = np.array(scores)
        st.update(cos_min=round(float(s.min()), 2),
                  cos_med=round(float(np.median(s)), 2),
                  cos_max=round(float(s.max()), 2))
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("proj", nargs="?", default=".", help="reader project dir")
    ap.add_argument("--only", nargs="*", help="subset of work slugs")
    ap.add_argument("--force", action="store_true", help="rebuild existing")
    ap.add_argument("--max-segments", type=int, default=None,
                    help="cap segment pairs per work (smoke test)")
    args = ap.parse_args()

    data_dir = os.path.join(args.proj, "data")
    out_dir = os.path.join(data_dir, "alignment")

    sys.path.insert(0, os.path.join(args.proj, "backend"))
    try:
        from works import ordered_slugs
        slugs = args.only or ordered_slugs()
    except Exception as e:
        print(f"! works.py not importable ({e}); defaulting to the Ion")
        slugs = args.only or ["ion"]

    todo = []
    for s in slugs:
        if not os.path.exists(os.path.join(data_dir, f"{s}.json")):
            print(f"  – {s}: no data yet (run build_texts.py) — skipping")
            continue
        if (not args.force) and os.path.exists(os.path.join(out_dir, f"{s}_embed_edges.json")):
            print(f"  – {s}: already built (use --force to redo) — skipping")
            continue
        todo.append(s)
    if not todo:
        print("nothing to do.")
        return

    print(f"loading {MODEL} …", flush=True)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL)
    try:                                              # use the GPU when present
        import torch
        if torch.cuda.is_available():
            model = model.to("cuda")
            print("  using CUDA")
    except Exception:
        pass
    tok_emb_fn = _make_tok_emb_fn(model)
    stop = Stop(data_dir)
    print(f"  function-word pre-filter: {'ON' if PREFILTER else 'OFF'}"
          f" · lemma cache: {'yes' if stop.have_cache else 'no (surface stoplist)'}")
    print(f"  thresh={THRESH} iters={ITERS} chunk={CHUNK} posw={POSW}\n")

    total = 0
    for slug in todo:
        print(f"  {slug} …", flush=True)
        st = build_work(slug, data_dir, out_dir, tok_emb_fn, stop, args.max_segments)
        if st.get("skipped"):
            print(f"    skipped: {st['skipped']}")
            continue
        total += st["edges"]
        print(f"    \u2713 {st['edges']} edges from {st['pairs']} segment pairs "
              f"in {st['secs']}s · cos min {st.get('cos_min')} / med {st.get('cos_med')} "
              f"/ max {st.get('cos_max')}")
        print(f"      pre-filter dropped {st['dropped_grc_func']} Greek + "
              f"{st['dropped_eng_func']} English function words")
        for x in st["sample"][:8]:
            print("       ", x)
    print(f"\n\u2713 done — {total} embedding edges across {len(todo)} work(s) "
          f"→ data/alignment/<slug>_embed_edges.json")
    print("  restart the reader (Step 4) to pick them up.")


if __name__ == "__main__":
    main()
