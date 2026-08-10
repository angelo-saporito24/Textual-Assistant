"""
build_corpus_embeddings.py — SPhilBerta passage index over the whole readable corpus.

Rewritten to read the parsed works in data/ rather than the original BML
`greek_corpus/` directory, which only ever held the 12 training works and does not
exist in a fresh clone.  Three consequences, all improvements:

  * every work in the registry is indexed, not 12 — currently 45 works and about
    a million Greek words, against the original 2,779 passages;
  * citations are EXACT.  The old script had flattened section structure before
    chunking and had to linear-interpolate ("~537-539"); the parsed works carry
    real loci, so a passage can report the Stephanus, Bekker or book.line range it
    actually spans;
  * no dependency on anything outside the repository.

Output contract is unchanged, so the backend needs no edits:
    data/corpus_emb/embeddings.npy   (N x 768) float32, L2-normalised
    data/corpus_emb/passages.json    {model, chunk_words, passages:[{work, author,
                                      chunk_idx, n_chunks, cite, preview, text}]}

    python -u build_corpus_embeddings.py                # all registry works
    python -u build_corpus_embeddings.py --dry-run      # chunk + cite, no encoding
    python -u build_corpus_embeddings.py --only iliad odyssey
"""
import os
import sys
import json
import glob
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT_DIR = os.path.join(DATA, "corpus_emb")
MODEL = os.environ.get("EMB_MODEL", "bowphs/SPhilBerta")
CHUNK_WORDS = int(os.environ.get("CHUNK_WORDS", "128"))


def registry():
    sys.path.insert(0, os.path.join(HERE, "backend"))
    try:
        from works import WORKS, ordered_slugs
        return WORKS, ordered_slugs()
    except Exception as e:
        print(f"! works.py not importable ({e}); falling back to a data/ scan")
        slugs = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(DATA, "*.json"))
                       if not p.endswith("_en.json"))
        return {}, slugs


def words_with_loci(doc):
    """[(word, locus)] in reading order, so a chunk knows the span it covers."""
    out = []
    for seg in doc.get("segments", []):
        loc = seg.get("locus") or seg.get("section") or ""
        for t in seg.get("tokens", []):
            if t.get("kind") == "word" and t.get("t"):
                out.append((t["t"], loc))
    return out


def cite_of(span):
    """Exact citation for a chunk: the first and last locus it actually spans."""
    loci = [l for _w, l in span if l]
    if not loci:
        return ""
    a, b = loci[0], loci[-1]
    return a if a == b else f"{a}\u2013{b}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--dry-run", action="store_true",
                    help="build passages and citations but skip encoding (no torch needed)")
    ap.add_argument("--chunk-words", type=int, default=CHUNK_WORDS)
    args = ap.parse_args()

    WORKS, slugs = registry()
    if args.only:
        slugs = args.only

    passages, skipped = [], []
    for slug in slugs:
        p = os.path.join(DATA, f"{slug}.json")
        if not os.path.exists(p):
            skipped.append(slug); continue
        try:
            doc = json.load(open(p, encoding="utf-8"))
        except Exception as e:
            print(f"  ! {slug}: unreadable ({e!r})"); continue
        if "segments" not in doc:
            continue
        wl = words_with_loci(doc)
        if not wl:
            skipped.append(slug); continue
        author = (WORKS.get(slug, {}) or {}).get("author") \
            or (doc.get("work", {}) or {}).get("author") or "?"
        n = max(1, (len(wl) + args.chunk_words - 1) // args.chunk_words)
        for i in range(n):
            span = wl[i * args.chunk_words:(i + 1) * args.chunk_words]
            if not span:
                continue
            words = [w for w, _l in span]
            passages.append({
                "work": slug,
                "author": author,
                "chunk_idx": i,
                "n_chunks": n,
                "cite": cite_of(span),
                "preview": " ".join(words[:8]) + ("\u2026" if len(words) > 8 else ""),
                "text": " ".join(words),
            })
        print(f"  {slug:22}{len(wl):8,} words \u2192 {n:5,} passages "
              f"({passages[-1]['cite'] if passages else ''})")

    if not passages:
        raise SystemExit("no passages built — are the works in data/ present?"
                         " run build_texts.py first.")
    print(f"\n{len({p['work'] for p in passages})} works, {len(passages):,} passages "
          f"(~{args.chunk_words} words each)")

    if args.dry_run:
        by = {}
        for p in passages:
            by[p["work"]] = by.get(p["work"], 0) + 1
        print("  dry run — nothing encoded, nothing written")
        print(f"  citations are exact, e.g. {passages[0]['cite']!r}, "
              f"{passages[len(passages)//2]['cite']!r}")
        return

    print(f"encoding with {MODEL} \u2026")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL)
    try:
        import torch
        if torch.cuda.is_available():
            model = model.to("cuda"); print("  using CUDA")
    except Exception:
        pass
    emb = model.encode([p["text"] for p in passages], normalize_embeddings=True,
                       batch_size=64, show_progress_bar=True)
    emb = np.asarray(emb, dtype="float32")

    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, "embeddings.npy"), emb)
    json.dump({"model": MODEL, "chunk_words": args.chunk_words, "passages": passages},
              open(os.path.join(OUT_DIR, "passages.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    mb = os.path.getsize(os.path.join(OUT_DIR, "passages.json")) / 1e6
    print(f"\n\u2713 {emb.shape} \u2192 data/corpus_emb/embeddings.npy + passages.json ({mb:.1f} MB)")
    print("  restart the reader; semantic and cross-work retrieval will come online")


if __name__ == "__main__":
    main()
