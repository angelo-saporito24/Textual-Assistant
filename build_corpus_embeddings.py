"""
build_corpus_embeddings.py — Embed the full training corpus with SPhilBerta.

Run this ONCE in Colab (like serialize_model.py / the DTM rebuild).  It reads the
12 Plato/Aristotle works from greek_corpus/, splits each into ~128-word passages,
embeds them all with SPhilBerta, and writes an index the reader loads for
CROSS-WORK related passages and the relation graph:

    data/corpus_emb/embeddings.npy    float32 (N_passages x 768), L2-normalized
    data/corpus_emb/passages.json     {model, chunk_words, passages: [ {...} ]}

Each passage record: work, chunk_idx, n_chunks, cite (approx Stephanus/Bekker),
preview, text.  (Septuagint held-out books are skipped — they have no span.)

Usage (from the project root):
    python build_corpus_embeddings.py                 # greek_corpus/ -> data/corpus_emb/
    python build_corpus_embeddings.py <corpus_dir> <out_dir>
"""
import os
import re
import sys
import glob
import json
import numpy as np

CORPUS_DIR = sys.argv[1] if len(sys.argv) > 1 else "greek_corpus"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "data/corpus_emb"
CHUNK_WORDS = int(os.environ.get("CHUNK_WORDS", "128"))   # keep well under SPhilBerta's 512 subwords
MODEL = os.environ.get("EMB_MODEL", "bowphs/SPhilBerta")

GREEK = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF\u02BC]")

# work -> canonical citation span (Plato = Stephanus, Aristotle = Bekker).
# Same table the reader uses; also acts as the whitelist of training works.
WORK_SPAN = {
    "apology": (17, 42), "meno": (70, 100), "ion": (530, 542),
    "republic": (327, 621), "symposium": (172, 223), "phaedrus": (227, 279),
    "phaedo": (57, 118), "sophist": (216, 268), "timaeus": (17, 92),
    "metaphysics": (980, 1093), "nicomachean ethics": (1094, 1181),
    "poetics": (1447, 1462),
}


def approx_cite(work, i, n):
    span = WORK_SPAN.get((work or "").lower())
    if not span or n <= 0:
        return None
    s, e = span
    lo, hi = int(round(s + (e - s) * i / n)), int(round(s + (e - s) * (i + 1) / n))
    return f"~{lo}" if lo == hi else f"~{lo}–{hi}"


def greek_words(tokens):
    """Surface Greek words in order (keep function words for natural text;
    drop punctuation, numerals, Latin citation fragments)."""
    out = []
    for t in tokens:
        w = t.get("w") if isinstance(t, dict) else None
        if w and GREEK.search(w):
            out.append(w)
    return out


def main():
    # --- load the training works from greek_corpus/ ---
    docs = {}
    for p in sorted(glob.glob(os.path.join(CORPUS_DIR, "*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        work = (d.get("work") or "").lower()
        if work not in WORK_SPAN:           # skip Septuagint / anything without a span
            continue
        docs[work] = greek_words(d.get("tokens", []))
    if not docs:
        raise SystemExit(f"No training works found in {CORPUS_DIR}/ "
                         f"(expected files with a 'work' in {sorted(WORK_SPAN)})")

    # --- chunk into passages ---
    passages = []
    for work, words in docs.items():
        chunks = [words[i:i + CHUNK_WORDS] for i in range(0, len(words), CHUNK_WORDS)] or [[]]
        n = len(chunks)
        for i, ch in enumerate(chunks):
            text = " ".join(ch).strip()
            if not text:
                continue
            passages.append({
                "work": work, "chunk_idx": i, "n_chunks": n,
                "cite": approx_cite(work, i, n),
                "preview": " ".join(ch[:8]) + ("…" if len(ch) > 8 else ""),
                "text": text,
            })
    print(f"{len(docs)} works, {len(passages)} passages "
          f"(~{CHUNK_WORDS} words each) — embedding with {MODEL} …")

    # --- embed ---
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL)
    emb = model.encode([p["text"] for p in passages],
                       normalize_embeddings=True, batch_size=64,
                       show_progress_bar=True)
    emb = np.asarray(emb, dtype="float32")

    # --- save ---
    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, "embeddings.npy"), emb)
    json.dump({"model": MODEL, "chunk_words": CHUNK_WORDS, "passages": passages},
              open(os.path.join(OUT_DIR, "passages.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    mb = os.path.getsize(os.path.join(OUT_DIR, "passages.json")) / 1e6
    print(f"\n\u2713 saved {emb.shape} \u2192 {OUT_DIR}/embeddings.npy "
          f"+ passages.json ({mb:.1f} MB)")
    by_work = {}
    for p in passages:
        by_work[p["work"]] = by_work.get(p["work"], 0) + 1
    print("  passages per work:", dict(sorted(by_work.items())))


if __name__ == "__main__":
    main()
