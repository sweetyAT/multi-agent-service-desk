"""search_docs retrieval: the Qdrant pipeline with stand-in models, plus run bookkeeping.

The real models (fastembed, ~1.6 GB) are only used when VOLTMARKT_TEST_MODELS=1 and they
are already downloaded (python -m src.tools.retrieval build): see test_real_models_*.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import zlib
from pathlib import Path

import pytest

from src.tools import retrieval
from src.tools.retrieval import (KeywordRetriever, QdrantRetriever, SYNONYMS, load_chunks, make_retriever,
                                 sparse_doc, sparse_query, tokens)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "shop"
needs_qdrant = pytest.mark.skipif(importlib.util.find_spec("qdrant_client") is None,
                                  reason="qdrant-client not installed")


class FakeEmbedder:
    """Hashed bag of words with the English-to-German word list: crude, but cross-lingual."""

    name = "fake-embedder"
    dim = 256

    def __init__(self):
        self.calls = 0

    def _vec(self, text):
        v = [0.0] * self.dim
        for t in tokens(text):
            for w in [t] + SYNONYMS.get(t, []):
                v[zlib.crc32(w.encode()) % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        self.calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeReranker:
    """Scores by how many query words (or their German synonyms) appear in the section."""

    name = "fake-reranker"

    def rerank(self, query, texts):
        terms = {w for t in tokens(query) for w in [t] + SYNONYMS.get(t, [])}
        return [float(sum(w in retrieval.fold(x) for w in terms)) for x in texts]


def fake_retriever(tmp_path=None, **kw):
    kw.setdefault("cache_dir", tmp_path)
    return QdrantRetriever(DOCS, embedder_factory=FakeEmbedder, reranker_factory=FakeReranker,
                           url=None, log=lambda m: None, **kw)


# ----------------------------------------------------------------------------- modes

def test_make_retriever_modes():
    assert isinstance(make_retriever("keyword", DOCS), KeywordRetriever)
    for mode in ("hybrid-rerank", "hybrid", "dense", "dense-rerank"):
        r = make_retriever(mode, DOCS)
        assert isinstance(r, QdrantRetriever) and r.mode == mode
    with pytest.raises(ValueError):
        make_retriever("bm42", DOCS)


def test_default_mode_is_hybrid(monkeypatch):
    monkeypatch.delenv("VOLTMARKT_SEARCH", raising=False)
    assert make_retriever(None, DOCS).mode == "hybrid"


def test_chunks_cover_every_doc():
    chunks = load_chunks(DOCS)
    assert len({c["source"] for c in chunks}) == 25
    assert all(c["text"] and c["section"] for c in chunks)


# ----------------------------------------------------------------------------- sparse

def test_sparse_query_expands_english_and_prefixes():
    idx, val = sparse_query("return earbuds")
    doc_idx, _ = sparse_doc("Rückgabe nur mit unbeschädigter Hygieneversiegelung, In-Ear Ohrhörer", 20)
    assert set(idx) & set(doc_idx), "rueckgabe / ohrhoerer should be shared features"
    assert all(0 < v <= 1 for v in val)


def test_sparse_doc_saturates_repeated_terms():
    idx, val = sparse_doc("usb-c usb-c usb-c usb-c usb-c", 5)
    assert max(val) < retrieval.K1 + 1


# ----------------------------------------------------------------------------- Qdrant

@needs_qdrant
@pytest.mark.parametrize("mode", ["hybrid-rerank", "hybrid", "dense-rerank"])  # the fake dense model alone is too crude
@pytest.mark.parametrize("query, source", [
    ("Ist das Ladegerät PowerCube mit USB-C kompatibel?", "products/VM-1001"),
    ("Can I return opened in-ear headphones? hygiene seal", "policies/rueckgabe-widerruf.md|products/VM-1006"),
    ("Wie lange dauert der Versand?", "policies/versand-lieferung.md"),
    ("Tessin Rapid SSD Garantie", "products/VM-1017"),
])
def test_qdrant_pipeline_finds_the_document(tmp_path, mode, query, source):
    r = fake_retriever(tmp_path, hybrid=mode.startswith("hybrid"), rerank=mode.endswith("rerank"))
    hits = r.search(query, 3)
    assert 1 <= len(hits) <= 3
    assert any(c["source"].startswith(tuple(source.split("|"))) for _, c in hits), [c["source"] for _, c in hits]


@needs_qdrant
def test_dense_only_returns_cosine_scores(tmp_path):
    hits = fake_retriever(tmp_path, hybrid=False, rerank=False).search("Wie lange dauert der Versand?", 4)
    assert len(hits) == 4 and all(-1.0 <= s <= 1.0 for s, _ in hits)
    assert [s for s, _ in hits] == sorted((s for s, _ in hits), reverse=True)


@needs_qdrant
def test_rerank_orders_by_reranker_score(tmp_path):
    hits = fake_retriever(tmp_path).search("Hygieneversiegelung Rückgabe", 5)
    scores = [s for s, _ in hits]
    assert scores == sorted(scores, reverse=True)


@needs_qdrant
def test_embeddings_are_cached_between_starts(tmp_path):
    a = fake_retriever(tmp_path)
    a.warm_up()
    assert a.embedder.calls == 1 and len(list(tmp_path.glob("fake-embedder-*.json"))) == 1
    b = fake_retriever(tmp_path)
    b.warm_up()
    assert b.embedder.calls == 0, "second start should load the cached vectors"
    assert b.fingerprint == a.fingerprint


@needs_qdrant
def test_shopdb_search_docs_uses_the_retriever(tmp_path):
    from src.tools.shop import ShopDB

    db = DOCS / "voltmarkt.db"
    if not db.is_file():
        pytest.skip("build data/shop/voltmarkt.db first")
    shop = ShopDB(db, search=fake_retriever(tmp_path))
    res = shop.search_docs("Does the Voltix Classic charger have USB-C?", top_k=2)
    assert len(res.hits) == 2 and res.hits[0].doc_type in ("product", "policy")
    assert any(h.sku == "VM-1002" for h in res.hits)
    assert shop.search_docs("*").hits == []


@needs_qdrant
def test_sparse_stage_finds_exact_skus(tmp_path):
    hits = fake_retriever(tmp_path, rerank=False).search("VM-1017", 3)
    assert hits[0][1]["sku"] == "VM-1017"


def test_keyword_mode_matches_the_old_stand_in():
    r = KeywordRetriever(DOCS)
    hits = r.search("Ist das Ladegerät PowerCube mit USB-C kompatibel?", 3)
    assert hits[0][1]["source"].startswith("products/VM-1001")
    assert "_hay" not in hits[0][1]


# ----------------------------------------------------------------------------- runs

def test_resume_keeps_keyword_for_runs_from_before_qdrant(tmp_path, monkeypatch):
    from src import runs

    seed = DOCS / "voltmarkt.db"
    if not seed.is_file():
        pytest.skip("build data/shop/voltmarkt.db first")
    run_dir = tmp_path / "baseline-old"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(json.dumps({
        "system": "single_agent", "provider": "groq", "model": "openai/gpt-oss-120b",
        "temperature": None, "split": "dev", "email_ids": ["em-001"]}), encoding="utf-8")
    monkeypatch.setenv("GROQ_API_KEY", "test")
    import argparse
    ap = argparse.ArgumentParser()
    runs.add_common_args(ap)
    args = ap.parse_args(["--resume", str(run_dir)])
    _, slots = runs.plan_runs(args, system="single_agent", prefix="baseline", runs_dir=tmp_path,
                              seed_db=seed, extra_config={})
    assert slots[0].config["search"] == "keyword"
    args = ap.parse_args(["--resume", str(run_dir), "--search", "hybrid-rerank"])
    with pytest.raises(SystemExit, match="must not mix retrievers"):
        runs.plan_runs(args, system="single_agent", prefix="baseline", runs_dir=tmp_path,
                       seed_db=seed, extra_config={})


def test_new_run_records_search_mode(monkeypatch):
    import argparse

    from src import runs
    ap = argparse.ArgumentParser()
    runs.add_common_args(ap)
    monkeypatch.delenv("VOLTMARKT_SEARCH", raising=False)
    assert runs.search_mode(ap.parse_args([])) == "hybrid"
    assert runs.search_mode(ap.parse_args(["--search", "dense"])) == "dense"


# ----------------------------------------------------------------------------- real models

real_models = pytest.mark.skipif(os.environ.get("VOLTMARKT_TEST_MODELS") != "1",
                                 reason="set VOLTMARKT_TEST_MODELS=1 after `python -m src.tools.retrieval build`")


@real_models
def test_real_models_beat_keyword_on_the_benchmark():
    from eval.retrieval_bench import load_queries, run_mode

    qs = load_queries()
    kw, _ = run_mode("keyword", qs)
    for mode in ("hybrid", "hybrid-rerank"):
        best, _ = run_mode(mode, qs)
        assert best["doc@3"] >= kw["doc@3"]
        assert best["doc@3"] >= 0.95
