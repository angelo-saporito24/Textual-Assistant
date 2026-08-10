# Greek Dual-Reader — Phase 1 Pseudoskeleton

A local reading environment for Ancient Greek that renders Plato's *Ion* and
puts your Bayesian pipeline's **morphological uncertainty** directly into the
reading surface: hover any word to see its lemma posterior and Shannon entropy.
This is the first demo — the loop **text → hover → morphology on screen** —
built to receive the rest of the pipeline (topic projection, related passages)
without frontend changes.

It reuses your existing work as the spine:
- **Morphology** is a cache lookup over the pipeline's `{surface: {lemma: prob}}`
  format, with entropy `H = −Σ p·log₂p` computed exactly as in `lemmatizer.py`.
- **Topics** are the real K=15 labels/word-lists from the paper (Table 2).
- **Passage projection** reuses the notebook's recipe
  (`project_lemmas → lda.transform → cosine`).

---

## What's real vs. stubbed in this demo

| Layer | State | To make it fully live |
|---|---|---|
| Ion Greek text | **Real** — Perseus `tlg0059.tlg027` (grc2), parsed to segments/tokens | — |
| K=15 topic reference | **Real** — extracted from your notebook output | — |
| Morphology hover | **Works**, but on a **50-form demo stub** (unambiguous forms, entropy 0) | point `LEMMA_CACHE_PATH` at your real `lemma_cache.json` |
| Entropy > 0 display | **Ready**, unused by the stub (all its forms are unambiguous) | appears automatically with the real cache |
| Passage projection / related | **Endpoint ready**, returns `model_loaded:false` | run `serialize_model.py` |

The demo stub already covers ~24% of the *Ion*'s running text (function words),
so a quarter of the page renders "analysed" out of the box. Everything else
shows a neutral "not yet analysed" state rather than invented data.

---

## Run it

```bash
cd greek-reader
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --app-dir backend --port 8000
# open http://127.0.0.1:8000
```

### Light up the full text (your real cache)

```bash
LEMMA_CACHE_PATH=/path/to/lemma_cache.json \
  uvicorn app:app --app-dir backend --port 8000
```

Now every cached form resolves, and the forms the paper flags as
high-entropy show a stronger violet underline. Hover to see the full posterior.

### Enable live morphology fallback (off-container, networked)

```bash
ENABLE_MORPHEUS=1 LEMMA_CACHE_PATH=/path/to/lemma_cache.json \
  uvicorn app:app --app-dir backend --port 8000
```

Uncached forms are fetched from the Perseids Morpheus API and cached in memory.

### Enable topic projection + related passages

```bash
python serialize_model.py --artifacts /path/to/ST451_Project --out data/model
# then restart the server; /api/status shows model_loaded: true
```

This reproduces the paper's **baseline** LDA deterministically (seed 42) from
your saved `dtm_baseline.npy` + `dtm_meta.json`, so projection uses the
published model.

---

## The uncertainty underline (the signature)

Each analysed word carries a bottom border whose colour/weight scales with its
lemma entropy: unambiguous forms (0 bits) read clean; ambiguous forms show a
stronger violet mark. This makes the paper's thesis — *ambiguity as evidence* —
physically visible while reading. Toggle it with the button top-right.

---

## Layout

```
greek-reader/
├── backend/
│   ├── app.py           FastAPI: /api/work, /api/analyze/word, /api/topics,
│   │                    /api/analyze/passage, /api/status  + serves the reader
│   ├── morphology.py    cache-first lemma posteriors + entropy + Morpheus fallback
│   └── parse_ion.py     Perseus TEI → segments/tokens (stdlib only)
├── data/
│   ├── ion.json         parsed Ion (214 segments, 3741 word tokens)
│   ├── demo_lemma_cache.json   50-form honest stub (replaceable)
│   ├── topics.json      real K=15 labels + top words
│   └── model/           (created by serialize_model.py)
├── frontend/
│   └── index.html       reader UI (single file, no build step)
├── serialize_model.py   dump trained LDA → data/model/
├── requirements.txt
└── README.md
```

---

## Scope notes

- **Fixed shelf, philosophy-tier topics.** Topic projection is only meaningful
  on the corpus the model was trained on (Plato/Aristotle). Morphology hover is
  genre-blind and works on any Greek text you load.
- **Next attachments** (designed for, not yet built): SQLite reading position +
  vocabulary capture, a facing public-domain translation column (the Ion has
  Jowett/Lang PD translations available), and the SPhilBERTa cross-lingual layer.
- To read a **different dialogue**, parse its TEI the same way:
  `python backend/parse_ion.py <work.xml> data/ion.json` (any Perseus grc2 file
  with the same section/milestone structure).
