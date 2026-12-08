"""Unit tests use the keyword search_docs by default: no model downloads, fully deterministic.

The Qdrant pipeline is tested with small stand-in models in tests/test_retrieval.py. To run
the whole suite against the real retriever, set VOLTMARKT_SEARCH=hybrid-rerank yourself.
"""

import os

os.environ.setdefault("VOLTMARKT_SEARCH", "keyword")
