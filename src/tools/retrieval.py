"""Document search for ``search_docs``: Qdrant hybrid retrieval with a multilingual reranker.

The product pages and policies are German; customer emails are German or English. So the
retriever has to match "Can I return opened earbuds?" to "Rückgabe nur mit unbeschädigter
Hygieneversiegelung". Three stages:

  1. Dense: a multilingual embedding model puts German sections and English or German
     questions in the same vector space (cross-lingual by construction).
  2. Sparse: BM25-style keyword vectors (umlaut folding, a small English-to-German word list,
     5-letter prefixes for German inflection) catch exact terms like SKUs, "65W" or "IPX4".
     Qdrant applies the IDF weighting (``Modifier.IDF``).
  3. Qdrant fuses both candidate lists with Reciprocal Rank Fusion; a multilingual
     cross-encoder then re-scores the top candidates and the best ``top_k`` are returned.

Search modes (``--search`` / ``$VOLTMARKT_SEARCH``), recorded in every run's config.json:
    hybrid         dense + sparse, no reranker (default)
    hybrid-rerank  dense + sparse + reranker
    dense          dense only
    dense-rerank   dense + reranker
    keyword        the original keyword stand-in (no models; used by the unit tests)

Without ``--search``, runs use ``hybrid``: the reranker was ~6.5 s per search on CPU for a
small gain (see DEFAULT_SEARCH). Qdrant runs in-process (``QdrantClient(":memory:")``), so no server is needed. The index
is ~160 sections and is rebuilt at start-up from cached embeddings in ``.cache/index/``.
Set ``$QDRANT_URL`` to use a Qdrant server instead (e.g. the docker-compose service).

One-time setup (downloads the models, ~1.6 GB, and caches the document embeddings):
    python -m src.tools.retrieval build
Try a query:
    python -m src.tools.retrieval search "Can I return opened earbuds?"
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import sys
import time
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Protocol, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOCS_DIR = REPO_ROOT / "data" / "shop"
CACHE_DIR = Path(os.environ.get("VOLTMARKT_CACHE_DIR") or REPO_ROOT / ".cache")

SEARCH_ENV_VAR = "VOLTMARKT_SEARCH"
# Default chosen from the benchmark (eval/retrieval_bench.py, 51 queries, author's CPU, 2026-12-08):
#   hybrid         doc@3 0.980  section@3 0.920  MRR 0.971  p50    33 ms
#   hybrid-rerank  doc@3 1.000  section@3 1.000  MRR 0.990  p50  6541 ms
# The reranker fixes one or two queries but costs ~200x the time per search, on every email.
DEFAULT_SEARCH = "hybrid"
SEARCH_MODES = ("hybrid-rerank", "hybrid", "dense", "dense-rerank", "keyword")

# Both models are multilingual (German + English among ~50 languages), Apache-2.0, run on CPU
# via ONNX (fastembed), and need no query/passage prefixes. Override with the env vars.
EMBED_MODEL = os.environ.get("VOLTMARKT_EMBED_MODEL",
                             "sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
RERANK_MODEL = os.environ.get("VOLTMARKT_RERANK_MODEL", "BAAI/bge-reranker-v2-m3-int8")

CANDIDATES = 20       # per stage (dense, sparse) and after fusion, before reranking
COLLECTION = "voltmarkt_docs"


# --------------------------------------------------------------------------- #
# Chunks
# --------------------------------------------------------------------------- #

_FOLD = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})


def fold(text: str) -> str:
    """Lower-case and spell out umlauts, so 'Ladegerät' matches 'ladegeraet'."""
    return text.lower().translate(_FOLD)


def load_chunks(shop_dir: Path) -> list[dict]:
    """Split every product page and policy into '## ' sections, each tagged with its doc title."""
    chunks = []
    for sub in ("products", "policies"):
        for path in sorted((shop_dir / sub).glob("*.md")):
            text = path.read_text(encoding="utf-8")
            meta = {}
            if text.startswith("---"):
                _, fm, text = text.split("---", 2)
                for line in fm.strip().splitlines():
                    k, _, v = line.partition(":")
                    meta[k.strip()] = v.strip().strip('"')
            title_m = re.search(r"^# (.+)$", text, re.M)
            title = meta.get("title") or meta.get("name") or (title_m.group(1) if title_m else path.stem)
            parts = re.split(r"^## ", text, flags=re.M)
            intro, sections = parts[0], parts[1:]
            intro = re.sub(r"^# .+$", "", intro, flags=re.M).strip()
            if intro:
                sections.insert(0, "Überblick\n" + intro)
            for sec in sections:
                heading, _, body = sec.partition("\n")
                body = body.strip()
                if not body:
                    continue
                chunks.append({
                    "source": f"{sub}/{path.name}", "doc_type": "product" if sub == "products" else "policy",
                    "sku": meta.get("sku"), "title": title, "section": heading.strip(), "text": body,
                })
    return chunks


def chunk_text(c: dict) -> str:
    """What the embedding model and the reranker see: the section with its document's title."""
    sku = f" ({c['sku']})" if c.get("sku") else ""
    return f"{c['title']}{sku} – {c['section']}\n{c['text']}"


def public(c: dict) -> dict:
    return {k: v for k, v in c.items() if not k.startswith("_")}


# --------------------------------------------------------------------------- #
# Keywords (shared by the keyword stand-in and the sparse vectors)
# --------------------------------------------------------------------------- #

# English words mapped to the German terms in the docs, so an English question
# still finds the German page by keyword. The dense model covers the rest.
SYNONYMS = {
    "headphones": ["kopfhoerer"], "headphone": ["kopfhoerer"], "headset": ["kopfhoerer"],
    "earbuds": ["in-ear", "ohrhoerer"], "earphones": ["in-ear", "ohrhoerer"],
    "charger": ["ladegeraet", "netzteil"], "charge": ["laden", "ladegeraet"], "charging": ["laden"],
    "cable": ["kabel"], "battery": ["akku", "powerbank"], "speaker": ["lautsprecher"],
    "screen": ["monitor", "display"], "keyboard": ["tastatur"], "mouse": ["maus"],
    "camera": ["webcam", "kamera"], "watch": ["smartwatch", "uhr"], "phone": ["phone", "smartphone"],
    "handy": ["phone", "smartphone"], "drive": ["ssd"], "memory": ["speicher", "microsd"],
    "card": ["microsd", "karte"], "lamp": ["lampe"], "bulb": ["lampe"], "light": ["lampe", "led"],
    "ereader": ["e-book"], "e-reader": ["e-book"], "kindle": ["e-book"], "dock": ["hub"],
    "compatible": ["kompatib"], "compatibility": ["kompatib"], "kompatibel": ["kompatib"],
    "warranty": ["garantie", "gewaehrleistung"], "guarantee": ["garantie"],
    "return": ["rueckgabe", "ruecksendung"], "returns": ["rueckgabe"], "refund": ["erstattung"],
    "shipping": ["versand"], "delivery": ["lieferung"], "deliver": ["lieferung"],
    "delayed": ["verzoegerung"], "late": ["verzoegerung"], "damaged": ["beschaedigt", "transportschaden"],
    "broken": ["defekt", "beschaedigt"], "defective": ["defekt"], "invoice": ["rechnung"],
    "payment": ["zahlung"], "pay": ["zahlung", "bezahlen"], "vat": ["mwst"], "price": ["preis"],
    "box": ["lieferumfang"], "included": ["lieferumfang", "enthalten"], "waterproof": ["wasser", "ip"],
    "hygiene": ["hygiene"], "seal": ["versiegelung"], "reset": ["werkseinstellungen"],
    "complaint": ["beschwerde"], "contact": ["kontakt"], "hours": ["servicezeiten", "erreichbar"],
}
STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "with", "is", "it", "my", "of", "to", "do", "does", "you",
    "have", "has", "can", "i", "me", "this", "that", "be", "in", "on", "at", "what", "how", "which",
    "der", "die", "das", "den", "dem", "und", "oder", "fuer", "mit", "ist", "ein", "eine", "einen",
    "mein", "meine", "haben", "hat", "sie", "ihr", "ich", "gibt", "es", "kann", "wie", "was",
    "zu", "von", "auf", "im", "an", "auch", "nicht", "bei",
}


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[\w\-]+", fold(text)) if t not in STOPWORDS and len(t) > 1]


# --------------------------------------------------------------------------- #
# Retrievers
# --------------------------------------------------------------------------- #

class Retriever(Protocol):
    mode: str

    def search(self, query: str, top_k: int) -> list[tuple[float, dict]]: ...

    def warm_up(self) -> None: ...


class KeywordRetriever:
    """The original stand-in: substring keyword match with IDF weights and a title bonus."""

    mode = "keyword"

    def __init__(self, docs_dir: Path):
        self.docs_dir = Path(docs_dir)
        self._chunks: Optional[list[dict]] = None

    def warm_up(self) -> None:
        if self._chunks is None:
            self._chunks = load_chunks(self.docs_dir)
            for c in self._chunks:
                c["_hay"] = fold(f"{c.get('sku') or ''} {c['title']} {c['section']} {c['text']}")

    def search(self, query: str, top_k: int) -> list[tuple[float, dict]]:
        self.warm_up()
        chunks = self._chunks
        groups = [[t] + SYNONYMS.get(t, []) for t in dict.fromkeys(tokens(query))]
        n = len(chunks)
        idf = []
        for alts in groups:
            df = sum(any(a in c["_hay"] for a in alts) for c in chunks)
            idf.append(math.log(1 + n / df) if df else 0.0)
        scored = []
        for c in chunks:
            score = 0.0
            for alts, w in zip(groups, idf):
                if any(a in c["_hay"] for a in alts):
                    score += w
                    if any(a in fold(c["title"]) for a in alts):
                        score += 1.0  # the doc is about it, not only mentions it
            if score:
                scored.append((score, c))
        scored.sort(key=lambda sc: (-sc[0], sc[1]["source"], sc[1]["section"]))
        return [(s, public(c)) for s, c in scored[:top_k]]


# ---- sparse (BM25-style) vectors ------------------------------------------ #

PREFIX_LEN = 5
K1, B = 1.2, 0.75


def _features(terms: list[str]) -> Counter:
    """Each term counts 1; its 5-letter prefix counts 0.5 (Rückgabe ~ Rückgaberecht ~ rueckgabefrist)."""
    feats: Counter = Counter()
    for t in terms:
        feats[t] += 1.0
        if len(t) > PREFIX_LEN + 1 and not any(ch.isdigit() for ch in t):
            feats["^" + t[:PREFIX_LEN]] += 0.5
    return feats


def _hash(feature: str) -> int:
    return zlib.crc32(feature.encode("utf-8")) & 0x7FFFFFFF


def sparse_doc(text: str, avg_len: float) -> tuple[list[int], list[float]]:
    feats = _features(tokens(text))
    length = sum(feats.values()) or 1.0
    norm = K1 * (1 - B + B * length / (avg_len or length))
    weights: dict[int, float] = {}
    for f, tf in feats.items():
        i = _hash(f)
        weights[i] = weights.get(i, 0.0) + tf * (K1 + 1) / (tf + norm)
    return list(weights), list(weights.values())


def sparse_query(query: str) -> tuple[list[int], list[float]]:
    terms = []
    for t in dict.fromkeys(tokens(query)):
        terms.append(t)
        terms.extend(SYNONYMS.get(t, []))
    weights: dict[int, float] = {}
    for f, w in _features(terms).items():
        i = _hash(f)
        weights[i] = max(weights.get(i, 0.0), min(w, 1.0))
    return list(weights), list(weights.values())


# ---- models ---------------------------------------------------------------- #

class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]: ...


def _need_fastembed():
    try:
        import fastembed  # noqa: F401
    except ImportError:
        raise RuntimeError("search_docs needs fastembed and qdrant-client: pip install -e . "
                           "(or run with --search keyword)") from None


class FastEmbedEmbedder:
    def __init__(self, model: str = EMBED_MODEL, cache_dir: Path = CACHE_DIR / "models"):
        _need_fastembed()
        from fastembed import TextEmbedding

        self.name = model
        self._model = TextEmbedding(model, cache_dir=str(cache_dir))
        self.dim = len(next(iter(self._model.embed(["dim"]))))

    def embed_documents(self, texts):
        return [v.tolist() for v in self._model.passage_embed(list(texts))]

    def embed_query(self, text):
        return next(iter(self._model.query_embed(text))).tolist()


class FastEmbedReranker:
    def __init__(self, model: str = RERANK_MODEL, cache_dir: Path = CACHE_DIR / "models"):
        _need_fastembed()
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = model
        self._model = TextCrossEncoder(model, cache_dir=str(cache_dir))

    def rerank(self, query, texts):
        return [float(s) for s in self._model.rerank(query, list(texts))]


# ---- Qdrant ---------------------------------------------------------------- #

@dataclass
class QdrantRetriever:
    """Dense (+ sparse) retrieval in Qdrant, optionally reranked by a cross-encoder."""

    docs_dir: Path
    hybrid: bool = True
    rerank: bool = True
    embedder_factory: Callable[[], Embedder] = FastEmbedEmbedder
    reranker_factory: Callable[[], Reranker] = FastEmbedReranker
    url: Optional[str] = field(default_factory=lambda: os.environ.get("QDRANT_URL"))
    cache_dir: Optional[Path] = CACHE_DIR / "index"
    log: Callable[[str], None] = lambda msg: print(msg, file=sys.stderr, flush=True)

    def __post_init__(self):
        self.docs_dir = Path(self.docs_dir)
        self.mode = ("hybrid" if self.hybrid else "dense") + ("-rerank" if self.rerank else "")
        self._ready = False

    # -- index
    def warm_up(self) -> None:
        if self._ready:
            return
        t0 = time.perf_counter()
        try:
            from qdrant_client import QdrantClient, models
        except ImportError:
            raise RuntimeError("search_docs needs qdrant-client and fastembed: pip install -e . "
                               "(or run with --search keyword)") from None
        self._m = models
        self.chunks = load_chunks(self.docs_dir)
        texts = [chunk_text(c) for c in self.chunks]
        self.embedder = self.embedder_factory()
        self.reranker = self.reranker_factory() if self.rerank else None
        fp = hashlib.sha256("\n\x00".join([self.embedder.name, *texts]).encode()).hexdigest()[:12]
        self.fingerprint = fp
        self.client = QdrantClient(url=self.url) if self.url else QdrantClient(location=":memory:")
        self.collection = f"{COLLECTION}_{fp}"
        if not (self.url and self.client.collection_exists(self.collection)):
            vectors = self._doc_vectors(texts, fp)
            self._create_collection(texts, vectors)
        self._ready = True
        self.log(f"search_docs: {self.mode} over {len(self.chunks)} sections "
                 f"({self.embedder.name}{', ' + self.reranker.name if self.reranker else ''}) "
                 f"ready in {time.perf_counter() - t0:.1f}s")

    def _doc_vectors(self, texts: list[str], fp: str) -> list[list[float]]:
        path = None
        if self.cache_dir:
            slug = re.sub(r"[^\w.-]+", "_", self.embedder.name)
            path = Path(self.cache_dir) / f"{slug}-{fp}.json"
            if path.is_file():
                import json
                return json.loads(path.read_text(encoding="utf-8"))
        vectors = self.embedder.embed_documents(texts)
        if path:
            import json
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps([[round(x, 6) for x in v] for v in vectors]), encoding="utf-8")
        return vectors

    def _create_collection(self, texts: list[str], vectors: list[list[float]]) -> None:
        m = self._m
        self.client.create_collection(
            self.collection,
            vectors_config={"dense": m.VectorParams(size=self.embedder.dim, distance=m.Distance.COSINE)},
            sparse_vectors_config={"sparse": m.SparseVectorParams(modifier=m.Modifier.IDF)},
        )
        lengths = [sum(_features(tokens(t)).values()) for t in texts]
        avg_len = sum(lengths) / len(lengths)
        points = []
        for i, (c, t, v) in enumerate(zip(self.chunks, texts, vectors)):
            idx, val = sparse_doc(t, avg_len)
            points.append(m.PointStruct(id=i, payload=c, vector={
                "dense": v, "sparse": m.SparseVector(indices=idx, values=val)}))
        self.client.upsert(self.collection, points=points)

    # -- query
    def search(self, query: str, top_k: int) -> list[tuple[float, dict]]:
        self.warm_up()
        m = self._m
        dense = self.embedder.embed_query(query)
        if self.hybrid:
            idx, val = sparse_query(query)
            prefetch = [m.Prefetch(query=dense, using="dense", limit=CANDIDATES)]
            if idx:
                prefetch.append(m.Prefetch(query=m.SparseVector(indices=idx, values=val),
                                           using="sparse", limit=CANDIDATES))
            res = self.client.query_points(self.collection, prefetch=prefetch,
                                           query=m.FusionQuery(fusion=m.Fusion.RRF),
                                           limit=CANDIDATES, with_payload=True)
        else:
            res = self.client.query_points(self.collection, query=dense, using="dense",
                                           limit=CANDIDATES, with_payload=True)
        hits = [(p.score, p.payload) for p in res.points]
        if self.reranker and hits:
            scores = self.reranker.rerank(query, [chunk_text(c) for _, c in hits])
            hits = [(s, c) for s, (_, c) in zip(scores, hits)]
            hits.sort(key=lambda sc: -sc[0])  # stable: ties keep the fused order
        return hits[:top_k]


def make_retriever(mode: Optional[str] = None, docs_dir: Path | None = None, **kwargs) -> Retriever:
    mode = (mode or os.environ.get(SEARCH_ENV_VAR) or DEFAULT_SEARCH).strip().lower()
    if mode not in SEARCH_MODES:
        raise ValueError(f"Unknown search mode {mode!r}; choose one of {', '.join(SEARCH_MODES)}")
    docs_dir = Path(docs_dir or DEFAULT_DOCS_DIR)
    if mode == "keyword":
        return KeywordRetriever(docs_dir)
    return QdrantRetriever(docs_dir, hybrid=mode.startswith("hybrid"), rerank=mode.endswith("-rerank"),
                           **kwargs)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Build or query the search_docs index.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="Download the models and cache the document embeddings")
    s = sub.add_parser("search", help="Run one query and print the hits")
    s.add_argument("query")
    s.add_argument("--top-k", type=int, default=3)
    for p in sub.choices.values():
        p.add_argument("--search", choices=SEARCH_MODES, help=f"Default: ${SEARCH_ENV_VAR} or {DEFAULT_SEARCH}")
        p.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    args = ap.parse_args(argv)
    r = make_retriever(args.search, args.docs_dir)
    if args.cmd == "build":
        if r.mode == "keyword":
            raise SystemExit("keyword search needs no index")
        print(f"Building the index ({r.mode}); the first run downloads the models (~1.6 GB) "
              f"into {CACHE_DIR / 'models'} ...")
        r.warm_up()
        print("Done. Try: python -m src.tools.retrieval search \"Can I return opened earbuds?\"")
        return
    for score, c in r.search(args.query, args.top_k):
        print(f"{score:8.3f}  {c['source']}  § {c['section']}")
        print("          " + c["text"][:160].replace("\n", " ") + ("…" if len(c["text"]) > 160 else ""))


if __name__ == "__main__":
    main()
