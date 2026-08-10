"""
morphology.py — Word-level morphological analysis for the reader.

This mirrors the pipeline's design exactly:

  1. LEMMA CACHE FIRST.  The pipeline stores, per surface form, a posterior
     distribution over lemmas: {surface: {lemma: prob, ...}}.  Lemma entropy
     H = -Σ p·log2 p is the paper's morphological-uncertainty signal.  A hover
     is, in the common case, a cache lookup + entropy formatting.

  2. LIVE MORPHEUS FALLBACK (optional).  For a surface form not in the cache,
     the pipeline calls the Perseids Morpheus API and collapses the parse
     posterior to a lemma distribution (see lemmatizer._lemma_distribution).
     That path is wired here but only activates if ENABLE_MORPHEUS=1 and the
     network can reach morph.perseids.org — i.e. on your machine, not in a
     locked-down container.  Results are written back into the in-memory cache.

  3. GRACEFUL MISS.  If a form is uncached and Morpheus is unavailable, the
     endpoint returns status="unanalyzed" so the UI can show a neutral state
     rather than inventing data.

Point LEMMA_CACHE_PATH at your real lemma_cache.json to light up the full text.
"""

import os
import json
import math
from pathlib import Path
from typing import Optional


def shannon_entropy(dist: dict) -> float:
    """Lemma entropy in bits: H = -Σ p·log2 p.  0.0 for a single-lemma form."""
    h = -sum(p * math.log2(p) for p in dist.values() if p > 0)
    return float(h) + 0.0  # normalise -0.0 → 0.0


class MorphologyProvider:
    def __init__(self,
                 cache_path: Optional[str] = None,
                 enable_morpheus: Optional[bool] = None):
        # Resolve cache path: explicit arg > env > bundled demo stub.
        self.cache_path = (
            cache_path
            or os.environ.get("LEMMA_CACHE_PATH")
            or str(Path(__file__).parent.parent / "data" / "demo_lemma_cache.json")
        )
        self.enable_morpheus = (
            enable_morpheus
            if enable_morpheus is not None
            else os.environ.get("ENABLE_MORPHEUS", "0") == "1"
        )
        self._cache: dict[str, dict] = {}
        self._is_demo = self.cache_path.endswith("demo_lemma_cache.json")
        self._load_cache()

    def _load_cache(self):
        p = Path(self.cache_path)
        if not p.exists():
            print(f"[morphology] cache not found at {self.cache_path}; "
                  f"starting empty")
            return
        raw = json.loads(p.read_text(encoding="utf-8"))
        # Drop any documentation keys (leading underscore) from stub files.
        self._cache = {k: v for k, v in raw.items() if not k.startswith("_")}
        tag = " (DEMO STUB)" if self._is_demo else ""
        print(f"[morphology] loaded {len(self._cache)} cached forms "
              f"from {self.cache_path}{tag}")

    # -- public API ---------------------------------------------------------
    def analyze(self, surface: str) -> dict:
        """Return the analysis record for a surface form."""
        dist = self._cache.get(surface)
        source = "cache"

        if dist is None and self.enable_morpheus:
            dist = self._query_morpheus(surface)
            if dist is not None:
                self._cache[surface] = dist
                source = "morpheus"

        if dist is None:
            return {
                "surface": surface,
                "status": "unanalyzed",
                "note": ("not in cache; supply your lemma_cache.json or set "
                         "ENABLE_MORPHEUS=1 on a networked machine"),
            }

        # Sort lemmas by descending probability for display.
        ranked = sorted(dist.items(), key=lambda kv: kv[1], reverse=True)
        H = shannon_entropy(dist)
        return {
            "surface": surface,
            "status": "ok",
            "source": source,
            "is_demo": self._is_demo and source == "cache",
            "lemmas": [{"lemma": l, "prob": round(p, 4)} for l, p in ranked],
            "top_lemma": ranked[0][0],
            "entropy_bits": round(H, 4),
            "ambiguous": len(ranked) > 1,
            "n_candidates": len(ranked),
        }

    # -- optional live fallback (runs only off-container) --------------------
    def _query_morpheus(self, surface: str) -> Optional[dict]:
        """
        Query the Perseids Morpheus API and collapse the parse posterior to a
        lemma distribution.  Mirrors lemmatizer._lemma_distribution().  Network
        access to morph.perseids.org is required; returns None on any failure.
        """
        try:
            import urllib.request
            import urllib.parse
            from collections import defaultdict

            url = ("https://morph.perseids.org/analysis/word?lang=grc&engine="
                   "morpheusgrc&word=" + urllib.parse.quote(surface))
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                data = json.loads(r.read().decode("utf-8"))

            bodies = (data.get("RDF", {}).get("Annotation", {})
                          .get("Body", []))
            if isinstance(bodies, dict):
                bodies = [bodies]
            lemma_probs: dict[str, float] = defaultdict(float)
            for b in bodies:
                entry = b.get("rest", {}).get("entry", {})
                lemma = entry.get("dict", {}).get("hdwd", {}).get("$")
                if lemma:
                    lemma_probs[lemma] += 1.0
            if not lemma_probs:
                return None
            total = sum(lemma_probs.values())
            return {l: c / total for l, c in lemma_probs.items()}
        except Exception as e:  # noqa
            print(f"[morphology] Morpheus lookup failed for {surface!r}: {e}")
            return None

    # -- introspection for the UI ------------------------------------------
    def lemma_dist_cached(self, surface):
        """Cache-only lemma distribution (no Morpheus).  Used by bulk
        alignment so it never triggers slow live lookups."""
        return self._cache.get(surface)

    def status(self) -> dict:
        return {
            "cache_path": self.cache_path,
            "cached_forms": len(self._cache),
            "is_demo_cache": self._is_demo,
            "morpheus_enabled": self.enable_morpheus,
        }
