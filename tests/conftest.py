"""Shared fixtures. Tests use no Ollama, no network and no model downloads."""
from __future__ import annotations

import pytest

from backend.agents.retriever import RetrievedContext
from backend.core.vectorstore import DocumentChunk


def make_chunk(cid: str, text: str, doc: str = "doc-1", idx: int = 0) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=cid, text=text, doc_id=doc, doc_name=f"{doc}.pdf",
        chunk_index=idx, page_number=1, score=0.0,
    )


@pytest.fixture
def context_factory():
    def _make(*texts: str) -> RetrievedContext:
        chunks = [make_chunk(f"c{i}", t, idx=i) for i, t in enumerate(texts)]
        return RetrievedContext(chunks, retrieval_method="test")
    return _make
