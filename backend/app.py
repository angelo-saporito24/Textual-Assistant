"""
app.py — FastAPI backend for the Greek dual-reader pseudoskeleton.

Endpoints
  GET /                       → the reader page (static)
  GET /api/status             → what data is loaded (cache, model)
  GET /api/work               → the parsed Ion (segments + tokens)
  GET /api/analyze/word?w=…   → lemma posterior + Shannon entropy for one form
  GET /api/topics             → the paper's K=15 topic labels + top words
  POST /api/analyze/passage   → project text into the 15-topic space
                                (active once the trained LDA is serialized in)

Design notes
  • Morphology is cache-first (see morphology.py), matching the pipeline.
  • The passage endpoint is written to reuse the pipeline's projection recipe
    (project_lemmas → lda.transform → cosine vs training chunks).  It looks for
    serialized artifacts under MODEL_DIR; absent those, it returns
    model_loaded=false plus the static topic reference, so the contract is
    stable and the frontend needs no change when the model arrives.
"""

import os
import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from morphology import MorphologyProvider

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
FRONTEND = ROOT / "frontend"
MODEL_DIR = Path(os.environ.get("MODEL_DIR", DATA / "model"))

app = FastAPI(title="Greek Dual-Reader (pseudoskeleton)")

# --- load static data at startup -------------------------------------------
ION = json.loads((DATA / "ion.json").read_text(encoding="utf-8"))
TOPICS = json.loads((DATA / "topics.json").read_text(encoding="utf-8"))
MORPH = MorphologyProvider()

# Optional facing translation (English, Lamb) — same Stephanus loci as the Greek.
_EN_PATH = DATA / "ion_en.json"
_GLOSS_PATH = DATA / "glosses.json"


def _load_optional(path):
    """Load an optional JSON artifact, returning (data, status_string).  Never
    raises — a missing or corrupt file degrades gracefully and is reported via
    /api/status instead of taking down the server."""
    if not path.exists():
        return None, f"MISSING at {path.resolve()}"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data, "loaded"
    except Exception as e:
        return None, f"FAILED to parse {path.resolve()}: {e!r}"


ION_EN, _EN_STATUS = _load_optional(_EN_PATH)
_gloss_data, _GLOSS_STATUS = _load_optional(_GLOSS_PATH)
GLOSSES = _gloss_data if isinstance(_gloss_data, dict) else {}

print(f"[data] ROOT={ROOT.resolve()}")
print(f"[data] ion_en.json: {_EN_STATUS}"
      + (f" ({len(ION_EN['segments'])} segments)" if ION_EN else ""))
# --- gold-derived lemma frequency prior -------------------------------------
# Morpheus systematically ranks a rare or derived lemma above the common one it
# came from (χράω over χρή, λέγος over λέγω, ἑ over ὁ).  Measured against
# hand-annotated gold on the Apology, promoting the far-more-frequent candidate
# lifts top-1 accuracy on AMBIGUOUS tokens from 58.65% to 77.65% at 93.6%
# precision — and it reaches the function words the content-word guardrail keeps
# the facing-translation re-ranking away from, so the two layers barely overlap.
#
# The prior must be built from GOLD, not from this corpus: counts derived from
# our own cache inherit the very bias they are meant to correct (57.8%, barely
# better than chance).  Keep it genre-matched too — a Homer-weighted prior scores
# 4 points worse on Attic prose.  See build_lemma_prior.py.
# Priors are per-CORPUS-TYPE, not global.  Measured: a Homer-weighted prior scores
# 4 points worse than a prose-only one on Attic prose, because Homeric ἑ is common
# and drags the ὁ/ἑ frequency ratio from 3047x down to 9x — just under the gate.
# A work names its prior in the registry ("prior": "verse" → lemma_prior_verse.json);
# everything else falls back to the generic lemma_prior.json.
PRIOR_GATE = float(os.environ.get("PRIOR_GATE", "10"))
_PRIOR_CACHE = {}


def _prior_load(name=None):
    """Load and cache one prior table by name (None = the generic prose prior)."""
    key = name or "_default"
    if key in _PRIOR_CACHE:
        return _PRIOR_CACHE[key]
    fn = f"lemma_prior_{name}.json" if name else "lemma_prior.json"
    raw, status = _load_optional(DATA / fn)
    freq = (raw or {}).get("freq", {}) if isinstance(raw, dict) else {}
    meta = (raw or {}).get("meta", {}) if isinstance(raw, dict) else {}
    if not freq and name:
        # a named prior that is missing falls back rather than silently doing nothing
        _PRIOR_CACHE[key] = _prior_load(None)
        print(f"[data] lemma_prior_{name}.json: {status} \u2014 falling back to the generic prior")
        return _PRIOR_CACHE[key]
    _PRIOR_CACHE[key] = (freq, meta, fn, status)
    return _PRIOR_CACHE[key]


def _prior_for(slug=None):
    """The frequency table this work should use."""
    name = None
    try:
        name = (_REGISTRY.get((slug or DEFAULT_WORK), {}) or {}).get("prior")
    except Exception:
        name = None
    return _prior_load(name)[0]


LEMMA_PRIOR = _prior_load(None)[0]          # generic, for the startup banner

# --- hand-annotated form→lemma overlay --------------------------------------
# Consulted ONLY when the Morpheus cache misses.  Closes the epic-vocabulary gap
# (43.9% of Iliad tokens have no cache entry), but these are scholar-assigned
# single answers, so their zero entropy is HUMAN certainty rather than the
# pipeline resolving anything.  Records carry gold_resolved=True so the reader can
# label them and uncertainty statistics can exclude them.
_gold_raw, _GOLD_STATUS = _load_optional(DATA / "lemma_gold.json")
GOLD_FORMS = (_gold_raw or {}).get("forms", {}) if isinstance(_gold_raw, dict) else {}
GOLD_META = (_gold_raw or {}).get("meta", {}) if isinstance(_gold_raw, dict) else {}
print(f"[data] lemma_gold.json: {_GOLD_STATUS}"
      + (f" ({len(GOLD_FORMS):,} hand-annotated forms, "
         f"source={GOLD_META.get('source','?')})" if GOLD_FORMS else ""))


def _gold_dist(key):
    """{lemma: prob} from the gold overlay, or {} — never overrides the cache."""
    g = GOLD_FORMS.get(key)
    if not isinstance(g, dict):
        return {}
    lem = g.get("lemmas")
    return dict(lem) if isinstance(lem, dict) and lem else {}


def _dist_of(key):
    """Lemma distribution for a surface form: the Morpheus cache first, the
    hand-annotated overlay only as a fallback."""
    d = MORPH.lemma_dist_cached(key)
    if isinstance(d, dict) and d:
        return d
    return _gold_dist(key)


def _analyze(w):
    """MORPH.analyze plus the gold fallback, so forms absent from the cache still
    produce a usable record instead of an empty one."""
    rec = MORPH.analyze(w)
    if isinstance(rec, dict) and rec.get("status") == "ok":
        return rec
    g = _gold_dist(w)
    if not g:
        return rec
    items = sorted(g.items(), key=lambda kv: -kv[1])
    import math as _m
    ps = [p for _l, p in items if p > 0]
    H = -sum(p * _m.log2(p) for p in ps) if len(ps) > 1 else 0.0
    return {
        "surface": w, "status": "ok", "source": "gold-treebank", "is_demo": False,
        "lemmas": [{"lemma": l, "prob": round(p, 4)} for l, p in items],
        "top_lemma": items[0][0],
        "entropy_bits": round(H, 4),
        "ambiguous": len(items) > 1,
        "n_candidates": len(items),
        # zero entropy here is a scholar's certainty, not a pipeline result —
        # flagged so the reader can say so and stats can exclude it
        "gold_resolved": True,
    }


def _prior_key(lemma):
    import re as _r, unicodedata as _u
    t = _r.sub(r"\d+$", "", lemma or "")
    t = _u.normalize("NFD", t)
    return "".join(c for c in t if not _u.combining(c)).lower()


def _prior_rerank(lemmas, slug=None):
    """Reorder candidates by the gold frequency prior, but only when the evidence
    is lopsided (ratio >= PRIOR_GATE).  A small edge is noise; a 10x edge is a
    real signal.  Returns (reordered_or_None, promoted_lemma_or_None) — None means
    the prior had nothing decisive to say and the raw order stands."""
    table = _prior_for(slug)
    if not table or not lemmas or len(lemmas) < 2:
        return None, None
    # group the digit-suffix homographs the way the reader displays them
    best = cur = None
    bf = -1.0
    for l in lemmas:
        f = float(table.get(_prior_key(l.get("lemma")), 0))
        if f > bf:
            best, bf = l, f
    cur = lemmas[0]
    cf = float(table.get(_prior_key(cur.get("lemma")), 0))
    if best is None or best is cur:
        return None, None
    if bf < max(1.0, cf) * PRIOR_GATE:
        return None, None
    # boost the promoted candidate just above the current leader and renormalise,
    # so the frontend's probability-ordered display picks it up
    out = [dict(l) for l in lemmas]
    top_p = max(float(l.get("prob") or 0) for l in out)
    for l in out:
        if _prior_key(l.get("lemma")) == _prior_key(best.get("lemma")):
            l["prob"] = top_p * 1.5
    tot = sum(float(l.get("prob") or 0) for l in out) or 1.0
    for l in out:
        l["prob"] = round(float(l.get("prob") or 0) / tot, 4)
    out.sort(key=lambda l: -float(l.get("prob") or 0))
    return out, best.get("lemma")


_pg = _prior_load(None)
print(f"[data] lemma_prior.json: {_pg[3]}"
      + (f" ({len(_pg[0]):,} lemmas from {_pg[1].get('total_tokens',0):,} gold tokens, "
         f"gate {PRIOR_GATE:g}x)" if _pg[0] else ""))
print(f"[data] glosses.json: {_GLOSS_STATUS}"
      + (f" ({len(GLOSSES)} lemmas)" if GLOSSES else ""))

# --- multi-work registry -----------------------------------------------------
# The Ion stays the default and is already loaded above.  Other works load
# lazily by slug from data/<slug>.json (+ optional data/<slug>_en.json) and are
# cached.  Morphology, topics and intertext are corpus-wide already, so only the
# text + facing translation + alignment are per-work.
try:
    from works import WORKS as _REGISTRY, ordered_slugs as _ordered_slugs
except Exception as _e:                       # registry optional -> Ion only
    _REGISTRY = {"ion": {"cts": "tlg0059.tlg027", "author": "Plato",
                         "title": "Ion", "order": 0}}
    def _ordered_slugs(): return ["ion"]
    print(f"[works] works.py not importable ({_e!r}); serving Ion only")

# named priors declared by the registry (verse works use a verse-only table)
for _nm in sorted({(v or {}).get("prior") for v in _REGISTRY.values() if (v or {}).get("prior")}):
    _pv = _prior_load(_nm)
    print(f"[data] lemma_prior_{_nm}.json: {_pv[3]}"
          + (f" ({len(_pv[0]):,} lemmas)" if _pv[0] else ""))

DEFAULT_WORK = "ion"
_WORKS_CACHE = {"ion": {"grc": ION, "eng": ION_EN, "en_status": _EN_STATUS}}


def _load_work(slug):
    """Return (resolved_slug, {"grc","eng","en_status"}) for a work, cached.
    Unknown or not-yet-built slugs fall back to the Ion so the reader never
    404s on a bad ?id=."""
    slug = (slug or DEFAULT_WORK).lower()
    if slug not in _WORKS_CACHE:
        if slug not in _REGISTRY or not (DATA / f"{slug}.json").exists():
            slug = DEFAULT_WORK
        if slug not in _WORKS_CACHE:
            grc = json.loads((DATA / f"{slug}.json").read_text(encoding="utf-8"))
            eng, en_status = _load_optional(DATA / f"{slug}_en.json")
            _WORKS_CACHE[slug] = {"grc": grc, "eng": eng, "en_status": en_status}
    return slug, _WORKS_CACHE[slug]


def _available_works():
    """Metadata for every registry work whose data/<slug>.json exists."""
    out = []
    for slug in _ordered_slugs():
        if slug != "ion" and not (DATA / f"{slug}.json").exists():
            continue
        try:
            _, entry = _load_work(slug)
        except Exception:
            continue
        w = entry["grc"]["work"]
        out.append({"id": slug, "author": w.get("author"), "title": w.get("title"),
                    "stephanus_range": w.get("stephanus_range") or w.get("bekker_range"),
                    "has_translation": entry["eng"] is not None,
                    "n_segments": len(entry["grc"]["segments"])})
    return out

# --- optional: trained LDA model (reuses the pipeline's artifacts) ----------
_MODEL = {"loaded": False, "detail": "no serialized model found"}

# Plato periodization (Brandwood-style bands) + Aristotle, for the "this passage
# leans early/middle/late" reading.  Keyed on the doc_meta 'work' field.
_WORK_PERIOD = {
    "apology": "early Plato", "meno": "early Plato", "ion": "early Plato",
    "republic": "middle Plato", "symposium": "middle Plato",
    "phaedrus": "middle Plato", "phaedo": "middle Plato",
    "sophist": "late Plato", "timaeus": "late Plato",
    "metaphysics": "Aristotle", "nicomachean ethics": "Aristotle",
    "poetics": "Aristotle",
}

# Canonical citation spans per work, for turning a chunk index into an
# APPROXIMATE reference (linear interpolation over the span).  Plato → Stephanus
# pages; Aristotle → Bekker numbers.  Marked '~' in the UI: a navigation hint,
# not a quotable citation (chunks are 300-lemma windows, not page-aligned).
_WORK_SPAN = {
    "apology": (17, 42), "meno": (70, 100), "ion": (530, 542),
    "republic": (327, 621), "symposium": (172, 223), "phaedrus": (227, 279),
    "phaedo": (57, 118), "sophist": (216, 268), "timaeus": (17, 92),
    "metaphysics": (980, 1093), "nicomachean ethics": (1094, 1181),
    "poetics": (1447, 1462),
}


def _approx_cite(work, chunk_idx, n_chunks):
    """Approximate reference range for a chunk via linear interpolation over the
    work's citation span.  Returns e.g. '~537–539' or None if unknown."""
    span = _WORK_SPAN.get((work or "").lower())
    if not span or not isinstance(chunk_idx, int) or not isinstance(n_chunks, int) or n_chunks <= 0:
        return None
    s, e = span
    a = s + (e - s) * chunk_idx / n_chunks
    b = s + (e - s) * (chunk_idx + 1) / n_chunks
    lo, hi = int(round(a)), int(round(b))
    return f"~{lo}" if lo == hi else f"~{lo}–{hi}"


def _try_load_model():
    """
    Load serialized pipeline artifacts if present:
      MODEL_DIR/lda_model.pkl      (sklearn LatentDirichletAllocation)
      MODEL_DIR/vocab_index.json   ({lemma: column_index})
      MODEL_DIR/doc_meta.json      (list of {author, work, ...}) [optional]
      MODEL_DIR/theta.npy          (D×K training doc-topic matrix)  [optional]
    These are exactly the objects the notebook builds; a small serialize
    script (see README) dumps them here.  Kept optional so the skeleton runs
    without them.
    """
    try:
        import pickle
        import numpy as np  # noqa
        lda_p = MODEL_DIR / "lda_model.pkl"
        vocab_p = MODEL_DIR / "vocab_index.json"
        if not (lda_p.exists() and vocab_p.exists()):
            return
        lda = pickle.loads(lda_p.read_bytes())
        vocab_index = json.loads(vocab_p.read_text(encoding="utf-8"))
        theta = None
        if (MODEL_DIR / "theta.npy").exists():
            theta = np.load(MODEL_DIR / "theta.npy")
        doc_meta = None
        if (MODEL_DIR / "doc_meta.json").exists():
            doc_meta = json.loads((MODEL_DIR / "doc_meta.json").read_text(encoding="utf-8"))
        # per-period theta centroids for the periodization read
        period_centroids = None
        if theta is not None and doc_meta:
            from collections import defaultdict as _ddm
            buckets = _ddm(list)
            for i, m in enumerate(doc_meta):
                p = _WORK_PERIOD.get((m or {}).get("work"))
                if p and i < len(theta):
                    buckets[p].append(theta[i])
            period_centroids = {p: np.mean(np.stack(v), axis=0)
                                for p, v in buckets.items() if v}
        _MODEL.update({
            "loaded": True, "detail": "ok",
            "lda": lda, "vocab_index": vocab_index,
            "theta": theta, "doc_meta": doc_meta,
            "period_centroids": period_centroids,
            "K": int(getattr(lda, "n_components", TOPICS["K"])),
        })
        print(f"[model] loaded LDA (K={_MODEL['K']}), "
              f"vocab={len(vocab_index)}")
    except Exception as e:  # noqa
        _MODEL.update({"loaded": False, "detail": f"load error: {e}"})
        print(f"[model] {_MODEL['detail']}")


_try_load_model()


# --- optional: baseline DTM for intertextuality (shared rare-lemma bridges) ---
# Loads the same dtm_baseline.npy used to serialize the model.  Gives per-chunk
# lemma sets + document frequencies, so we can find topic-proximate passages that
# also share DISTINCTIVE (rare) vocabulary — the intertextual-echo signal.
_AMBIG_BITS = 0.8   # entropy threshold for "contested", matches the reader UI


def _try_load_dtm():
    if not _MODEL.get("loaded"):
        return
    try:
        import numpy as np
        p = DATA / "dtm_baseline.npy"
        if not p.exists():
            print("[intertext] data/dtm_baseline.npy not found; intertextuality disabled")
            return
        dtm = np.load(p)
        V, N = len(_MODEL["vocab_index"]), len(_MODEL["doc_meta"])
        if dtm.shape != (N, V):
            print(f"[intertext] dtm shape {dtm.shape} != ({N},{V}); skipping")
            return
        df = (dtm > 0).sum(axis=0).astype(np.float64)     # per-lemma document frequency
        idf = np.log(N / (1.0 + df))
        inv = [None] * V
        for lem, j in _MODEL["vocab_index"].items():
            if 0 <= j < V:
                inv[j] = lem
        _MODEL.update({"dtm": dtm, "df": df, "idf": idf, "inv_vocab": inv})
        print(f"[intertext] dtm loaded {dtm.shape}; intertextuality enabled")
    except Exception as e:  # noqa
        print(f"[intertext] load error: {e}")


_try_load_dtm()


# --- optional: precomputed embedding token-alignment (hybrid with lexical) ---
# Built by build_alignment.py; merged into /api/alignment to fill the idiomatic
# gaps the lexical (gloss-based) matcher structurally misses.
def _try_load_embed_alignment():
    """Report which works have precomputed embedding edges.  The edges themselves
    load lazily per work (see _embed_edges_for), so adding a work costs nothing
    at startup."""
    try:
        d = DATA / "alignment"
        found = sorted(p.stem.replace("_embed_edges", "")
                       for p in d.glob("*_embed_edges.json")) if d.exists() else []
        if found:
            print(f"[align] embedding edges available for {len(found)} work(s): "
                  + ", ".join(found))
        else:
            print("[align] no embedding edges (run build_alignment.py for hybrid alignment)")
    except Exception as e:  # noqa
        print(f"[align] embed-alignment scan error: {e}")


_try_load_embed_alignment()


# English function words (articles, prepositions, conjunctions, pronouns, aux).
# Interrogatives (where/why/how/when/who/what) are DELIBERATELY excluded — they're
# content-bearing targets (πόθεν→where, τί→why) we want to keep.
_EN_FUNC = set("""the a an of to in on at for from with by into onto upon about over under
through between among against toward towards within without and or but nor so yet if than
because while although though unless since i you he she it we they me him her us them my mine
your yours his hers its our ours their theirs myself yourself himself herself itself ourselves
themselves this that these those which whose whom is am are was were be been being have has had
having do does did doing will would shall should may might can could must ought there here also
too either neither""".split())

_EMBED_ALIGN_FILTERED = {}


def _filtered_embed_edges(slug=DEFAULT_WORK, grc=None, eng=None):
    """Embedding edges routed through the same stoplists as the lexical pass:
    keep only content↔content pairs (Greek lemma not a function word, English not
    a function word), which strips the article/particle/preposition noise that
    contextual-embedding matching produces.  Cached per work.

    build_alignment.py now applies a function-word pre-filter of its own *before*
    matching, so for newly built works this pass mostly no-ops — but it stays as a
    safety net for edges built by the older Ion-only script."""
    if slug in _EMBED_ALIGN_FILTERED:
        return _EMBED_ALIGN_FILTERED[slug]
    raw = _embed_edges_for(slug)
    kept = []
    if raw and grc is not None and eng is not None:
        gmap = {s["id"]: {t["i"]: t.get("w") for t in s["tokens"] if t.get("kind") == "word"}
                for s in grc["segments"]}
        emap = {s["id"]: {t["i"]: t.get("t") for t in s["tokens"] if t.get("kind") == "word"}
                for s in eng["segments"]}
        for ee in raw:
            try:
                gw = gmap.get(ee["g"][0], {}).get(ee["g"][1])
                et = emap.get(ee["e"][0], {}).get(ee["e"][1])
                if not gw or not et:
                    continue
                if gw in _GRC_STOP_ELIDED:     # δʼ, ἀλλʼ, γʼ — Morpheus leaves these unresolved
                    continue
                en = _norm_en(et)
                if not en or en in _EN_FUNC or en in _MATCH_STOP:
                    continue
                dist = _dist_of(gw)
                if isinstance(dist, dict) and dist:
                    top = max(dist, key=lambda k: _as_float(dist.get(k)))
                    if top in _GRC_STOP:
                        continue
                kept.append({"g": ee["g"], "e": ee["e"], "via": "embed",
                             "score": ee.get("score")})
            except Exception:
                continue
    _EMBED_ALIGN_FILTERED[slug] = kept
    return kept


# --- optional: SPhilBerta cross-lingual embeddings (semantic related passages) ---
_EMB = {"loaded": False, "loading": False, "detail": "disabled (set ENABLE_EMBEDDINGS=1)"}


def _locus_texts(doc):
    """Concatenate each locus's word tokens into one string, preserving order."""
    from collections import OrderedDict
    out = OrderedDict()
    for s in doc["segments"]:
        txt = " ".join(t["t"] for t in s["tokens"] if t["kind"] == "word")
        if not txt:
            continue
        out[s["locus"]] = (out.get(s["locus"], "") + " " + txt).strip()
    return out


def _preview(txt, n=7):
    w = txt.split()
    return " ".join(w[:n]) + ("…" if len(w) > n else "")


def _load_embeddings_blocking():
    try:
        import numpy as np
        from sentence_transformers import SentenceTransformer
        name = os.environ.get("EMB_MODEL", "bowphs/SPhilBerta")
        model = SentenceTransformer(name)

        grc_map = _locus_texts(ION)
        grc_loci = list(grc_map.keys())
        grc_mat = np.asarray(model.encode([grc_map[l] for l in grc_loci],
                                          normalize_embeddings=True))
        eng_loci, eng_mat, eng_prev = [], None, {}
        if ION_EN:
            eng_map = _locus_texts(ION_EN)
            eng_loci = list(eng_map.keys())
            eng_mat = np.asarray(model.encode([eng_map[l] for l in eng_loci],
                                              normalize_embeddings=True))
            eng_prev = {l: _preview(eng_map[l]) for l in eng_loci}

        # corpus-wide index for CROSS-WORK related passages (optional; built by
        # build_corpus_embeddings.py).  Loaded here so it reuses this thread.
        cmat, cmeta = None, []
        cdir = DATA / "corpus_emb"
        if (cdir / "embeddings.npy").exists() and (cdir / "passages.json").exists():
            cmat = np.asarray(np.load(cdir / "embeddings.npy"))
            cmeta = json.loads((cdir / "passages.json").read_text(encoding="utf-8")).get("passages", [])

        _EMB.update({
            "loaded": True, "loading": False, "detail": f"ok ({name})", "model": model,
            "grc_loci": grc_loci, "grc_mat": grc_mat,
            "grc_prev": {l: _preview(grc_map[l]) for l in grc_loci},
            "eng_loci": eng_loci, "eng_mat": eng_mat, "eng_prev": eng_prev,
            "corpus_mat": cmat, "corpus_meta": cmeta,
        })
        print(f"[emb] loaded {name}: {len(grc_loci)} grc loci, {len(eng_loci)} eng loci"
              + (f", {len(cmeta)} corpus passages" if cmeta else ""))
    except Exception as e:  # noqa
        _EMB.update({"loaded": False, "loading": False, "detail": f"load error: {e}"})
        print(f"[emb] {_EMB['detail']}")


def _try_load_embeddings():
    """Load SPhilBerta in a BACKGROUND thread so the server starts listening
    immediately; semantic related-passages come online once encoding finishes
    (~1-2 min on CPU).  Until then the reader works fully minus that one panel."""
    if os.environ.get("ENABLE_EMBEDDINGS", "").lower() not in ("1", "true", "yes"):
        return
    import threading
    _EMB.update({"loading": True, "detail": "loading SPhilBerta in background…"})
    threading.Thread(target=_load_embeddings_blocking, daemon=True).start()
    print("[emb] loading SPhilBerta in a background thread…")


_try_load_embeddings()


# The reader currently serves the Ion; corpus results skip it so that section is
# purely cross-work (within-Ion neighbours come from the locus index above).
# Becomes dynamic once multi-work reading is added.
CURRENT_WORK = "ion"


def _semantic_related(text, exclude_locus="", k=4, exclude_work=DEFAULT_WORK):
    """Embed a query passage and return nearest Ion sections (Greek + English)
    by SPhilBerta cosine, plus cross-work neighbours from the corpus index.
    Loci are Stephanus refs, so results are citable.  exclude_locus drops the
    passage's own section (redundant self-match)."""
    if not _EMB.get("loaded"):
        return None
    try:
        import numpy as np
        q = _EMB["model"].encode([text], normalize_embeddings=True)[0]

        def topk(mat, loci, prev):
            if mat is None or not len(loci):
                return []
            sims = mat @ q
            out = []
            for j in np.argsort(sims)[::-1]:
                loc = loci[int(j)]
                c = float(sims[int(j)])
                if c >= 0.9995 or (exclude_locus and loc == exclude_locus):
                    continue                    # drop the query's own section
                out.append({"locus": loc,
                            "preview": prev.get(loc, ""),
                            "cosine": round(c, 4)})
                if len(out) >= k:
                    break
            return out

        # cross-work neighbours from the corpus index (skip the work being read)
        corpus = []
        cmat, cmeta = _EMB.get("corpus_mat"), _EMB.get("corpus_meta")
        if cmat is not None and cmeta:
            csims = cmat @ q
            for j in np.argsort(csims)[::-1]:
                p = cmeta[int(j)]
                if (p.get("work") or "").lower() == (exclude_work or DEFAULT_WORK).lower():
                    continue
                corpus.append({"work": p.get("work"), "cite": p.get("cite"),
                               "preview": p.get("preview", ""),
                               "cosine": round(float(csims[int(j)]), 4)})
                if len(corpus) >= k:
                    break

        _is_ion = (exclude_work or DEFAULT_WORK).lower() == "ion"
        return {"available": True,
                # per-locus Greek/English neighbours exist only for the Ion (the
                # only work with per-locus embeddings + a facing side in the index)
                "greek": topk(_EMB["grc_mat"], _EMB["grc_loci"], _EMB["grc_prev"]) if _is_ion else [],
                "english": topk(_EMB.get("eng_mat"), _EMB.get("eng_loci", []),
                                _EMB.get("eng_prev", {})) if _is_ion else [],
                "corpus": corpus}
    except Exception as e:  # noqa
        return {"available": False, "detail": repr(e)}


# --- routes ----------------------------------------------------------------
@app.get("/api/status")
def status(id: str = DEFAULT_WORK):
    _slug, _entry = _load_work(id)
    _w = _entry["grc"]
    return {
        "id": _slug,
        "work": _w["work"],
        "n_segments": len(_w["segments"]),
        "n_word_tokens": sum(1 for s in _w["segments"]
                             for t in s["tokens"] if t["kind"] == "word"),
        "morphology": MORPH.status(),
        "root": str(ROOT.resolve()),
        "translation": {"loaded": _entry["eng"] is not None,
                        "exists": (DATA / f"{_slug}_en.json").exists(),
                        "path": str((DATA / f"{_slug}_en.json").resolve()),
                        "status": _entry["en_status"]},
        "glosses": {"loaded": bool(GLOSSES),
                    "lemmas": len(GLOSSES),
                    "exists": _GLOSS_PATH.exists(),
                    "path": str(_GLOSS_PATH.resolve()),
                    "status": _GLOSS_STATUS},
        "model_loaded": _MODEL["loaded"],
        "model_detail": _MODEL["detail"],
        "embeddings": {"loaded": _EMB["loaded"], "loading": _EMB.get("loading", False),
                       "detail": _EMB["detail"],
                       "n_loci": len(_EMB.get("grc_loci", [])),
                       "corpus_passages": len(_EMB.get("corpus_meta") or [])},
    }


@app.get("/api/works")
def works_list():
    """List readable works (those with data/<slug>.json present)."""
    return {"works": _available_works(), "default": DEFAULT_WORK}


@app.get("/api/work")
def work(id: str = DEFAULT_WORK):
    _, entry = _load_work(id)
    return entry["grc"]


@app.get("/api/translation")
def translation(id: str = DEFAULT_WORK):
    """Facing English translation, segmented on the same Stephanus loci."""
    slug, entry = _load_work(id)
    if entry["eng"] is None:
        return JSONResponse({"available": False,
                             "detail": f"no {slug}_en.json in data/"})
    return entry["eng"]


# --- token-level Greek↔English alignment -----------------------------------
import re as _re
from collections import defaultdict as _dd

# Ultra-common English words we refuse to link even on a gloss hit (LSJ glosses
# carry generic filler that would otherwise over-highlight).  Tunable.
_MATCH_STOP = set("""will would shall should may might can could must well thing things
way ways good set go get one put made make makes take takes thou thee thy shalt wilt
wont dost hath doth able like many much more most also be is are was were been am being
have has had do does did not no such same very then now""".split())

# Greek grammatical words that shouldn't produce lexical alignment edges
# (articles, particles, conjunctions, prepositions, pronouns, copula).  Matched
# on the MAP lemma; content words with a minor function-word parse are kept.
_GRC_STOP = set("""ὁ καί δέ τε ἀλλά γάρ μέν οὖν δή μή οὐ οὐδέ μηδέ γε ἄν ὡς εἰ ἐάν ἤ
ὅτι ἵνα ὥστε οὕτω οὕτως τις τίς ὅς ὅστις οὗτος ὅδε ἐκεῖνος αὐτός ἐγώ σύ ἡμεῖς ὑμεῖς
σφεῖς ἐν εἰς ἐκ ἐξ πρός ἐπί διά κατά μετά παρά περί ὑπό ἀπό ἀνά σύν ἐς εἰμί ὦ""".split())


# Elided function words (δʼ ἀλλʼ οὐδʼ γʼ τʼ ὥστʼ …).  Morpheus does not resolve
# these — the cache maps δʼ to δʼ — so they slip past the lemma stoplist entirely.
# Generate the apostrophe forms of every stoplist word and filter on the surface.
_APOS = "\u02bc\u2019'\u1fbd\u0313\u00b4"
_GRC_STOP_ELIDED = set()
for _w in list(_GRC_STOP) + ["γε", "τε", "ὥστε", "ἵνα", "ὅτε", "ἀλλά", "οὐδέ", "μηδέ", "δέ"]:
    if len(_w) > 1:
        for _a in _APOS:
            _GRC_STOP_ELIDED.add(_w[:-1] + _a)


def _norm_en(w: str) -> str:
    return _re.sub(r"[^a-z]", "", w.lower())


def _stem_en(w: str) -> str:
    for suf in ("ing", "edly", "ed", "ies", "es", "ly", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[:-len(suf)]
    return w


def _variants(w: str) -> set:
    n = _norm_en(w)
    return {n, _stem_en(n)} if n else set()


# Rough Greek→Latin transliteration for the proper-noun alignment channel
# (Ὅμηρος→homer(os), Ἔφεσος→ephes(os)).  Handles the rough breathing (→ h) so
# names line up with their capitalised English form.
_GK_LAT = {"α": "a", "β": "b", "γ": "g", "δ": "d", "ε": "e", "ζ": "z", "η": "e",
           "θ": "th", "ι": "i", "κ": "k", "λ": "l", "μ": "m", "ν": "n", "ξ": "x",
           "ο": "o", "π": "p", "ρ": "r", "σ": "s", "ς": "s", "τ": "t", "υ": "u",
           "φ": "ph", "χ": "ch", "ψ": "ps", "ω": "o"}


def _translit_grc(tok: str) -> str:
    import unicodedata as _ud
    d = _ud.normalize("NFD", tok)
    rough = "\u0314" in d
    bare = "".join(c for c in d if not _ud.combining(c))
    out = "".join(_GK_LAT.get(c.lower(), "") for c in bare)
    if rough and out[:1] in "aeiou":
        out = "h" + out
    return out


def _as_float(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def _gloss_variants(dist: dict) -> set:
    """Union of gloss-word variants for the serious lemma candidates of a form.
    Wrong candidates (e.g. πίνω for πόθεν) contribute variants that simply won't
    occur in the aligned English, so they self-filter.  Defensive against
    non-dict inputs and odd probability/gloss values."""
    out = set()
    if not isinstance(dist, dict):
        return out
    for lemma, p in dist.items():
        if _as_float(p) < 0.05:
            continue
        gw_list = GLOSSES.get(lemma) or GLOSSES.get(_re.sub(r"\d+$", "", lemma)) or []
        if isinstance(gw_list, str):
            gw_list = [gw_list]
        for gw in gw_list:
            if isinstance(gw, str):
                if gw[:1].isupper() and not gw.isupper():   # proper-noun reference in the LSJ definition
                    continue                                # (e.g. "Homer" inside ῥαψῳδός) — not the word's meaning
                out |= _variants(gw)
    return out


def _lemma_gloss(lemma, max_words=6):
    """Short English gloss for a lemma from the LSJ gloss map, for the hover
    card.  Strips the cache's disambiguating digit suffix (λέγω1 → λέγω) so the
    lookup hits, then joins the leading gloss words into a readable definition.
    Keyed on the LEMMA, so coverage is far higher than positional alignment."""
    if not lemma or not GLOSSES:
        return None
    words = GLOSSES.get(lemma) or GLOSSES.get(_re.sub(r"\d+$", "", lemma)) or []
    if isinstance(words, str):
        words = [words]
    words = [w for w in words if isinstance(w, str) and w.strip()]
    return ", ".join(words[:max_words]) if words else None


def _with_gloss(rec, slug=None):
    """Attach English glosses to a morphology record.  Every lemma candidate in
    `lemmas` gets its own `gloss` (keyed on that candidate's lemma), so the
    reader can surface the top 2-3 senses and let the probabilistic analysis
    rescue Morpheus mis-ranks: for πόθεν the top lemma πίνω ("drink") is wrong,
    but the correct πόθεν sense rides along as a lower-ranked candidate and can
    still be shown.  A top-level `gloss` (the top lemma's, else the first
    candidate that has one) is kept for backward compatibility."""
    if not (isinstance(rec, dict) and rec.get("status") == "ok"):
        return rec
    lemmas = rec.get("lemmas") or []
    glossed = [{**l, "gloss": _lemma_gloss(l.get("lemma"))}
               for l in lemmas if isinstance(l, dict)]
    out = {**rec, "lemmas": glossed}
    # The raw distribution stays exactly as Morpheus produced it — entropy_bits,
    # `ambiguous` and the Research layer all depend on it, and it is the signal
    # this project is about.  The prior is attached as a separate ranking the
    # reading card prefers, so the layering stays visible rather than baked in.
    ranked, promoted = _prior_rerank(glossed, slug)
    if ranked:
        out["prior_ranked"] = ranked
        out["prior_promoted"] = promoted
    top = _lemma_gloss(rec.get("top_lemma")) \
        or next((l["gloss"] for l in glossed if l.get("gloss")), None)
    if top:
        out["gloss"] = top
    return out


@app.get("/api/alignment")
def alignment(id: str = DEFAULT_WORK):
    """
    Compute token↔token edges for the whole Ion, on demand, from the loaded
    lemma cache + LSJ glosses + the facing English.  Matching is confined to
    speaker-paired *turns* (the k-th Socrates turn in a locus ↔ the k-th
    Socrates turn in the translation, etc.), which keeps a word from matching
    English in a neighbouring sentence of the same section.  Speaker
    correspondence (Σωκράτης↔Socrates, Ἴων↔Ion) is derived from order of first
    appearance, not hardcoded.  Cache-only lemma lookups (fast, no Morpheus);
    malformed cache entries are skipped and reported rather than fatal.
    """
    _slug, _entry = _load_work(id)
    _grc, _eng, _en_status = _entry["grc"], _entry["eng"], _entry["en_status"]
    if _eng is None or not GLOSSES:
        missing = []
        if _eng is None:
            missing.append(f"{_slug}_en.json ({_en_status})")
        if not GLOSSES:
            missing.append(f"glosses.json ({_GLOSS_STATUS})")
        return {"available": False, "edges": [], "n": 0,
                "detail": "alignment needs: " + "; ".join(missing),
                "glosses_path": str(_GLOSS_PATH.resolve())}

    import traceback
    try:
        # Embedding edges (trusted, context-aware, gloss-independent) come first,
        # so the lexical pass can DEFER to them — no lexical guess where embedding
        # already has an answer.  (Ion-only until per-work edges are built.)
        emb = _filtered_embed_edges(_slug, _grc, _eng)
        emb_keys = {(e["g"][0], e["g"][1]) for e in emb}

        # speaker correspondence by order of first appearance (Σωκράτης↔Socrates …)
        def speaker_ranks(doc):
            r = {}
            for s in doc["segments"]:
                sp = s.get("speaker")
                if sp and sp not in r:
                    r[sp] = len(r)
            return r
        grc_rank, en_rank = speaker_ranks(_grc), speaker_ranks(_eng)
        dialogic = bool(grc_rank) and bool(en_rank)

        # Group word tokens into alignment UNITS.  Dialogic works pool per
        # (locus, speaker) — looser than the old k-th-turn pairing (recovers turns
        # that failed to pair) yet still speaker-separated (keeps precision).
        # Speakerless works (Apology, Aristotle) pool per locus.
        def units(doc, rankmap):
            U = _dd(list)
            for s in doc["segments"]:
                r = rankmap.get(s.get("speaker")) if (dialogic and rankmap) else "*"
                for t in s["tokens"]:
                    if t["kind"] == "word":
                        U[(s["locus"], r if dialogic else "*")].append((s["id"], t["i"], t))
            return U
        Ug, Ue = units(_grc, grc_rank), units(_eng, en_rank)

        edges = []
        skipped = 0
        sample_skip = None
        translit_wins = set()   # proper nouns where translit beat the embedding edge

        for key, gtoks in Ug.items():
            etoks_raw = Ue.get(key, [])
            if not etoks_raw:
                continue
            # English content tokens with relative position within the unit
            en, ne = [], max(1, len(etoks_raw) - 1)
            for idx, (eid, ei, t) in enumerate(etoks_raw):
                n = _norm_en(t["t"])
                if not n or n in _MATCH_STOP:
                    continue
                en.append({"id": eid, "i": ei, "var": _variants(t["t"]),
                           "cap": t["t"][:1].isupper(), "rel": idx / ne})
            if not en:
                continue

            ng = max(1, len(gtoks) - 1)
            for idx, (gid, gi, t) in enumerate(gtoks):
                cap = t["t"][:1].isupper()
                # Embedding normally wins (context-aware), but for PROPER NOUNS the
                # transliteration channel is far more reliable: embedding will pair
                # Ἴωνα with a neighbouring "Welcome" while translit gets "Ion"
                # outright.  So capitalised tokens are still allowed to compete.
                if (gid, gi) in emb_keys and not cap:
                    continue
                rel_g = idx / ng
                try:
                    if t["t"] in _GRC_STOP_ELIDED:       # δʼ, ἀλλʼ, γʼ, ὥστʼ …
                        continue
                    dist = _dist_of(t.get("w"))
                    if not isinstance(dist, dict) or not dist:
                        continue
                    if max(dist, key=lambda k2: _as_float(dist.get(k2))) in _GRC_STOP:
                        continue
                    gv = _gloss_variants(dist)       # capitalised refs already dropped
                    best = None                      # (position_distance, eng_token, via) — keep ONE
                    already = (gid, gi) in emb_keys  # embedding has this one; translit may override
                    if gv and not already:
                        for e in en:
                            if e["cap"]:             # a capitalised English word is a proper noun —
                                continue             # only the transliteration channel may claim it
                            hit = gv & e["var"]
                            if hit:
                                d = abs(rel_g - e["rel"])
                                if best is None or d < best[0]:
                                    best = (d, e, sorted(hit)[0])
                    if best is None and t["t"][:1].isupper():
                        # proper-noun channel: transliterate, match a capitalised English word.
                        # Compare on the longest common prefix and prefer the longest
                        # match: accept >=4 chars, or a shorter one only when it spans
                        # the whole shorter string (so Ἴωνα/"iona" can reach "Ion", while
                        # "theodoros"/"theaetetus" sharing only "the" is rejected).
                        tr = _translit_grc(t["t"])
                        if len(tr) >= 3:
                            bestL = 0
                            for e in en:
                                if not e["cap"]:
                                    continue
                                for v in e["var"]:
                                    if len(v) < 3:
                                        continue
                                    L = 0
                                    for a, b in zip(tr, v):
                                        if a != b:
                                            break
                                        L += 1
                                    if L < 3 or (L < 4 and L != min(len(tr), len(v))):
                                        continue
                                    d = abs(rel_g - e["rel"])
                                    if L > bestL or (L == bestL and (best is None or d < best[0])):
                                        bestL, best = L, (d, e, "translit")
                    if best is not None:
                        _, e, via = best
                        edges.append({"g": [gid, gi], "e": [e["id"], e["i"]], "via": via})
                        if via == "translit" and already:
                            translit_wins.add((gid, gi))
                except Exception as ex:              # one bad entry ≠ fatal
                    skipped += 1
                    if sample_skip is None:
                        sample_skip = {"surface": t.get("t"),
                                       "cache_value": repr(_dist_of(t.get("w")))[:120],
                                       "error": repr(ex)}
                    continue

        n_lex = len(edges)
        seen = {(e["g"][0], e["g"][1], e["e"][0], e["e"][1]) for e in edges}
        for ee in emb:                               # merge embedding edges (dedup)
            if (ee["g"][0], ee["g"][1]) in translit_wins:
                continue                             # transliteration is better for proper nouns
            k = (ee["g"][0], ee["g"][1], ee["e"][0], ee["e"][1])
            if k not in seen:
                edges.append(ee); seen.add(k)

        out = {"available": True, "n": len(edges), "edges": edges,
               "n_lexical": n_lex, "n_embed": len(edges) - n_lex}
        if skipped:
            out["skipped"] = skipped
            out["sample_skip"] = sample_skip
        return out
    except Exception as e:
        return {"available": False, "edges": [], "n": 0,
                "error": repr(e), "trace": traceback.format_exc()[-1500:]}


# --- cross-lingual disambiguation ------------------------------------------
# Use the (gloss-independent) embedding alignment to let the facing translation
# re-rank a Greek word's morphological candidates: if a contested word's English
# counterpart matches exactly one candidate's full LSJ gloss, that candidate is
# promoted.  This is a *display-time* interpretation — never written back to the
# cache or the LDA — and every override is labelled with the English word that
# drove it.  Guardrails keep it honest (see below).  Ion-only until per-work
# embedding edges are built (build_alignment.py).
_EMBED_CACHE = {}


def _embed_edges_for(slug):
    if slug not in _EMBED_CACHE:
        p = DATA / "alignment" / f"{slug}_embed_edges.json"
        edges = []
        if p.exists():
            try:
                edges = json.loads(p.read_text(encoding="utf-8")).get("edges", [])
            except Exception:
                edges = []
        _EMBED_CACHE[slug] = edges
    return _EMBED_CACHE[slug]


def _disambiguate(slug, grc, eng):
    import math
    import re
    edges = _embed_edges_for(slug)
    if not edges or not GLOSSES or eng is None:
        return {"available": False, "by_token": {}, "n": 0,
                "detail": "needs embedding edges + glosses + facing translation"}

    grc_w = {f"{s['id']}#{t['i']}": t.get("w")
             for s in grc["segments"] for t in s["tokens"] if t["kind"] == "word"}
    grc_t = {f"{s['id']}#{t['i']}": t.get("t")
             for s in grc["segments"] for t in s["tokens"] if t["kind"] == "word"}
    eng_t = {f"{s['id']}#{t['i']}": t.get("t")
             for s in eng["segments"] for t in s["tokens"] if t["kind"] == "word"}

    # grc token key -> {english_word: best_edge_score}
    aln = {}
    for e in edges:
        try:
            gk = f"{e['g'][0]}#{e['g'][1]}"
            et = _norm_en(eng_t.get(f"{e['e'][0]}#{e['e'][1]}", "") or "")
            if not et:
                continue
            sc = _as_float(e.get("score"))
            d = aln.setdefault(gk, {})
            if sc > d.get(et, -1.0):
                d[et] = sc
        except Exception:
            continue

    def base(l): return re.sub(r"\d+$", "", l or "")

    def gloss_set(lem):
        ws = GLOSSES.get(lem) or GLOSSES.get(base(lem)) or []
        if isinstance(ws, str):
            ws = [ws]
        return {_norm_en(w) for w in ws if isinstance(w, str) and _norm_en(w)}

    def grouped(surface):
        d = _dist_of(surface)
        if not isinstance(d, dict) or not d:
            return []
        g = {}
        for lem, p in d.items():
            b = base(lem)
            g[b] = g.get(b, 0.0) + _as_float(p)
        items = sorted(g.items(), key=lambda kv: -kv[1])
        # Apply the frequency prior FIRST so the facing-translation evidence is
        # composed on top of it (prior x likelihood) rather than fighting the raw
        # Morpheus order.  The two rarely touch the same token, but where they do
        # this is the correct ordering: a global prior, then local evidence.
        ranked, _promoted = _prior_rerank(
            [{"lemma": k, "prob": v} for k, v in items], slug)
        if ranked:
            items = [(l["lemma"], float(l.get("prob") or 0)) for l in ranked]
        return items

    def H(ps):
        ps = [p for p in ps if p > 0]
        return -sum(p * math.log2(p) for p in ps) if ps else 0.0

    SCORE_MIN, LAM = 0.45, 4.0        # edge-score floor; evidence weight on the supported candidate
    by_token, flips, contested = {}, 0, 0
    for gk, ewords in aln.items():
        # content-word facing candidates above the score floor
        facing = [(w, s) for w, s in ewords.items()
                  if s >= SCORE_MIN and len(w) >= 3 and w not in _EN_FUNC and w not in _MATCH_STOP]
        if not facing:
            continue
        cands = grouped(grc_w.get(gk))
        if len(cands) < 2:                       # not contested → nothing to disambiguate
            continue
        fset = {w for w, _ in facing}
        supported = {lem for lem, _ in cands if gloss_set(lem) & fset}
        if len(supported) != 1:                  # need a unique winner
            continue
        win = next(iter(supported))
        if win in _GRC_STOP:                      # don't "disambiguate" grammatical words
            continue
        top0, p0 = cands[0]
        if win == top0 and p0 >= 0.85:           # already confident → skip cosmetic tweak
            continue
        post = {lem: (p * LAM if lem == win else p) for lem, p in cands}
        Z = sum(post.values()) or 1.0
        post = {k: v / Z for k, v in post.items()}
        order = sorted(post, key=lambda k: -post[k])
        drv, drv_score = max(facing, key=lambda x: x[1])
        prior = dict(cands)
        new_top = order[0]
        rank_changed = new_top != top0
        by_token[gk] = {
            "reranked": [{"lemma": lem, "prob": round(post[lem], 4), "gloss": _lemma_gloss(lem)}
                         for lem in order],
            "surface": grc_t.get(gk),
            "facing": drv,
            "score": round(drv_score, 3),      # driving embedding-edge cosine
            # `supported` is what the translation argues for; `moved` is set only when
            # that actually changed the displayed top reading.  The two differ when the
            # prior is confident enough to survive the update (νοῦν: νέω p=.96 stays top
            # even though the facing "mind" supports νόος) — worth keeping distinct, since
            # conflating them overstates how often the reading really changes.
            "supported": win,
            "moved": new_top if rank_changed else None,
            "was_top": top0,
            "p_was": round(prior.get(top0, 0.0), 4),   # prior of the displaced reading
            "p_win": round(post.get(win, 0.0), 4),     # posterior of the supported reading
            "n_cands": len(cands),
            "H_before": round(H([p for _, p in cands]), 3),
            "H_after": round(H(list(post.values())), 3),
        }
        if rank_changed:
            flips += 1
        if win != top0:
            contested += 1
    return {"available": True, "by_token": by_token, "n": len(by_token),
            "n_flips": flips, "n_supported_differs": contested}


@app.get("/api/disambiguate")
def disambiguate(id: str = DEFAULT_WORK):
    """Facing-translation re-ranking of contested morphology (see _disambiguate)."""
    slug, entry = _load_work(id)
    return _disambiguate(slug, entry["grc"], entry["eng"])


@app.get("/api/topics")
def topics():
    return TOPICS


@app.get("/api/analyze/word")
def analyze_word(w: str, id: str = DEFAULT_WORK):
    return _with_gloss(_analyze(w), _load_work(id)[0])


class WordsReq(BaseModel):
    words: list[str]
    id: str = DEFAULT_WORK      # which work, so the right frequency prior applies


@app.post("/api/analyze/words")
def analyze_words(req: WordsReq):
    """Batch morphology: analyze many surface forms in one request, so the
    reader paints the whole text in a single round-trip instead of one call
    per word.  Deduplicates while preserving first-seen order."""
    slug, _ = _load_work(req.id)
    return {w: _with_gloss(_analyze(w), slug) for w in dict.fromkeys(req.words)}


class PassageReq(BaseModel):
    text: str
    top_k_related: int = 5
    exclude_locus: str = ""      # drop this locus from semantic results (self-match)
    work: str = DEFAULT_WORK     # current work, to exclude same-work semantic matches


@app.post("/api/analyze/passage")
def analyze_passage(req: PassageReq):
    """
    Project a passage into the trained 15-topic space.

    Recipe (identical to the notebook's projection cell):
      1. tokenize → surface forms
      2. MAP-lemmatize via the lemma cache
      3. build a vocab-aligned count row over vocab_index
      4. theta = lda.transform(row)
      5. cosine(theta, training theta) → nearest chunks

    Until the model is serialized in, returns model_loaded=false plus the
    static topic reference so the endpoint is still callable.
    """
    rel_sem = _semantic_related(req.text, req.exclude_locus, exclude_work=req.work)   # independent of the LDA model

    if not _MODEL["loaded"]:
        return JSONResponse({
            "model_loaded": False,
            "detail": _MODEL["detail"],
            "hint": ("serialize lda_model.pkl + vocab_index.json into MODEL_DIR "
                     "(see README) to enable live projection"),
            "topic_reference": TOPICS["topics"],
            "related_semantic": rel_sem,
        })

    import re
    import numpy as np
    from collections import Counter

    lda = _MODEL["lda"]
    vocab_index = _MODEL["vocab_index"]

    # 1–2. tokenize + MAP lemmatize via the cache
    forms = re.findall(r"[\u0370-\u03FF\u1F00-\u1FFF\u02BC]+", req.text)
    lemmas = []
    qent = {}                       # lemma -> max lemma-entropy among its query forms
    for f in forms:
        rec = MORPH.analyze(f)
        if rec.get("status") == "ok":
            lem = rec["top_lemma"]
            lemmas.append(lem)
            h = rec.get("entropy_bits", 0.0) or 0.0
            if h > qent.get(lem, -1.0):
                qent[lem] = h

    # 3. vocab-aligned count row
    V = len(vocab_index)
    row = np.zeros((1, V), dtype=np.float64)
    hits = 0
    for lem, cnt in Counter(lemmas).items():
        j = vocab_index.get(lem)
        if j is not None:
            row[0, j] = cnt
            hits += 1

    if hits == 0:
        return {"model_loaded": True, "in_vocab_lemmas": 0,
                "detail": "no in-vocabulary lemmas; cannot project",
                "topic_reference": TOPICS["topics"],
                "related_semantic": rel_sem}

    # 4. project
    theta = lda.transform(row)[0]
    a = theta / (np.linalg.norm(theta) + 1e-12)          # normalized, reused below
    order = np.argsort(theta)[::-1]
    top_topics = [{
        "id": int(k),
        "label": TOPICS["topics"][int(k)]["label"] if int(k) < len(TOPICS["topics"]) else f"T{k}",
        "weight": round(float(theta[k]), 4),
    } for k in order[:5]]

    # 4b. periodization read: cosine of this passage to each period centroid
    period_read = []
    pc = _MODEL.get("period_centroids")
    if pc:
        for period, cen in pc.items():
            c = cen / (np.linalg.norm(cen) + 1e-12)
            period_read.append({"period": period,
                                "score": round(float(a @ c), 4)})
        period_read.sort(key=lambda x: -x["score"])

    # 5. nearest training chunks (if theta matrix present)
    related = []
    intertext = []
    if _MODEL["theta"] is not None:
        T = _MODEL["theta"]
        B = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-12)
        sims = B @ a
        idx = np.argsort(sims)[::-1][:req.top_k_related]
        dm = _MODEL["doc_meta"]
        for i in idx:
            meta = dm[int(i)] if dm and int(i) < len(dm) else {}
            ci, nc = meta.get("chunk_idx"), meta.get("n_chunks")
            related.append({
                "chunk_index": int(i),
                "cosine": round(float(sims[int(i)]), 4),
                "author": meta.get("author"),
                "work": meta.get("work"),
                "chunk_idx": ci,           # position within the work
                "n_chunks": nc,
                "cite": _approx_cite(meta.get("work"), ci, nc),  # approx Stephanus/Bekker
            })

        # 6. intertextual echoes: topic-proximate chunks that also share DISTINCTIVE
        #    (rare) vocabulary — ranked by idf-weighted shared lemmas, with the
        #    morphologically contested bridge lemmas flagged (fuses both signals).
        if _MODEL.get("dtm") is not None:
            dtm, idf, dfv, inv = _MODEL["dtm"], _MODEL["idf"], _MODEL["df"], _MODEL["inv_vocab"]
            Q = sorted({vocab_index[l] for l in qent if l in vocab_index})
            if Q:
                Qidx = np.array(Q)
                present = dtm[:, Qidx] > 0                 # (N, |Q|) shared-lemma mask
                bridge = present @ idf[Qidx]               # idf-weighted shared-vocab weight
                rare_thr = max(5.0, 0.05 * dtm.shape[0])   # "rare" = in <5% of chunks
                # pool: topically plausible, drop near-identical self-matches
                pool = [int(i) for i in np.argsort(sims)[::-1]
                        if sims[int(i)] < 0.999][:40]
                pool = [i for i in pool if bridge[i] > 0]
                pool.sort(key=lambda i: (bridge[i], sims[i]), reverse=True)
                for i in pool[:4]:
                    sj = [int(j) for j in Qidx[present[i]]]
                    sj.sort(key=lambda j: -idf[j])         # rarest shared lemma first
                    shared = []
                    for j in sj[:6]:
                        lem = inv[j] if j < len(inv) else None
                        if not lem:
                            continue
                        shared.append({"lemma": lem, "df": int(dfv[j]),
                                       "rare": bool(dfv[j] <= rare_thr),
                                       "contested": bool(qent.get(lem, 0.0) >= _AMBIG_BITS)})
                    meta = dm[i] if dm and i < len(dm) else {}
                    ci, nc = meta.get("chunk_idx"), meta.get("n_chunks")
                    intertext.append({
                        "work": meta.get("work"), "author": meta.get("author"),
                        "cite": _approx_cite(meta.get("work"), ci, nc),
                        "topic_cosine": round(float(sims[i]), 4),
                        "bridge": round(float(bridge[i]), 3),
                        "shared": shared,
                    })

    return {
        "model_loaded": True,
        "in_vocab_lemmas": hits,
        "top_topics": top_topics,
        "period_read": period_read,
        "related_passages": related,
        "related_semantic": rel_sem,
        "intertext": intertext,
    }


# --- serve the frontend (mounted last so /api/* wins) ----------------------
@app.get("/", response_class=HTMLResponse)
def index():
    return (FRONTEND / "index.html").read_text(encoding="utf-8")


if FRONTEND.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")
