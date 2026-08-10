"""
serialize_model.py — Make the paper's trained LDA available to the reader.

The reader's /api/analyze/passage endpoint projects live passages into the
K=15 topic space using the pipeline's own recipe.  To do that it needs four
artifacts in MODEL_DIR (default: data/model/):

    lda_model.pkl      fitted sklearn LatentDirichletAllocation
    vocab_index.json   {lemma: column_index}
    theta.npy          D×K training doc-topic matrix (for "related passages")
    doc_meta.json      list of {author, work, ...} per training chunk

This script reproduces the paper's BASELINE model deterministically from the
artifacts the notebook already writes to disk — dtm_baseline.npy and
dtm_meta.json — using the exact hyperparameters in lda_fitter._fit_lda
(K=15, online VB, max_iter=100, seed=42).  Because the seed is fixed, the
refit reproduces the published baseline φ/θ rather than a new random model.

Usage
    python serialize_model.py --artifacts /path/to/ST451_Project \
                              --out data/model

Where --artifacts is the directory containing dtm_baseline.npy and
dtm_meta.json (your notebook's working directory).

If your dtm_meta.json uses different key names, adjust MAP_KEYS below.
"""

import os
import json
import pickle
import argparse
from pathlib import Path

import numpy as np
from sklearn.decomposition import LatentDirichletAllocation


# The exact hyperparameters from lda_fitter._fit_lda (baseline).
LDA_PARAMS = dict(
    n_components=15,
    max_iter=100,
    learning_method="online",
    batch_size=128,
    learning_offset=10.0,
    learning_decay=0.7,
    random_state=42,
    n_jobs=1,
)

# Where to find things inside dtm_meta.json (adjust if your keys differ).
MAP_KEYS = {
    "vocab": "vocab",              # list[str]
    "vocab_index": "vocab_index",  # dict[str,int] (optional; derived if absent)
    "doc_meta": "doc_meta",        # list[dict]
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True,
                    help="dir with dtm_baseline.npy and dtm_meta.json")
    ap.add_argument("--out", default="data/model", help="output MODEL_DIR")
    ap.add_argument("--dtm", default="dtm_baseline.npy")
    ap.add_argument("--meta", default="dtm_meta.json")
    args = ap.parse_args()

    art = Path(args.artifacts)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    dtm_path = art / args.dtm
    meta_path = art / args.meta
    if not dtm_path.exists():
        raise SystemExit(f"missing {dtm_path}")
    if not meta_path.exists():
        raise SystemExit(f"missing {meta_path}")

    print(f"loading {dtm_path.name} …")
    X = np.load(dtm_path)
    print(f"  DTM shape: {X.shape}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    vocab = meta[MAP_KEYS["vocab"]]
    vocab_index = meta.get(MAP_KEYS["vocab_index"]) or {
        l: i for i, l in enumerate(vocab)
    }
    doc_meta = meta.get(MAP_KEYS["doc_meta"], [])
    print(f"  vocab: {len(vocab)} | doc_meta rows: {len(doc_meta)}")

    if X.shape[1] != len(vocab):
        print(f"  ! warning: DTM columns ({X.shape[1]}) != vocab ({len(vocab)})")

    print(f"refitting baseline LDA (K={LDA_PARAMS['n_components']}, seed="
          f"{LDA_PARAMS['random_state']}) — reproduces the published model …")
    lda = LatentDirichletAllocation(**LDA_PARAMS)
    lda.fit(X)
    theta = lda.transform(X)
    print(f"  theta shape: {theta.shape}")

    # dump
    (out / "lda_model.pkl").write_bytes(pickle.dumps(lda))
    (out / "vocab_index.json").write_text(
        json.dumps(vocab_index, ensure_ascii=False), encoding="utf-8")
    np.save(out / "theta.npy", theta)
    (out / "doc_meta.json").write_text(
        json.dumps(doc_meta, ensure_ascii=False), encoding="utf-8")

    print(f"\n✓ wrote model artifacts to {out}/")
    print("  restart the server; /api/status will show model_loaded: true")


if __name__ == "__main__":
    main()
