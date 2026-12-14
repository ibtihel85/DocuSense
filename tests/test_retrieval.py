from backend.agents.retriever import reciprocal_rank_fusion
from tests.conftest import make_chunk


def _bm25(cid: str, text: str = "x") -> dict:
    return {"chunk_id": cid, "text": text, "score": 1.0,
            "metadata": {"doc_id": "d", "doc_name": "d.pdf", "chunk_index": 0}}


def test_chunk_found_by_both_retrievers_ranks_first():
    dense = [make_chunk("a", "alpha"), make_chunk("b", "beta")]
    sparse = [_bm25("b"), _bm25("c")]
    fused = reciprocal_rank_fusion(dense, sparse)
    assert fused[0].chunk_id == "b"
    assert {c.chunk_id for c in fused} == {"a", "b", "c"}


def test_scores_follow_rrf_formula():
    dense = [make_chunk("a", "alpha")]
    fused = reciprocal_rank_fusion(dense, [], k=60, dense_weight=0.6)
    assert abs(fused[0].score - 0.6 / 61) < 1e-12


def test_sparse_only_result_is_reconstructed_as_chunk():
    fused = reciprocal_rank_fusion([], [_bm25("z", "zeta text")])
    assert fused[0].text == "zeta text"
    assert fused[0].doc_name == "d.pdf"


def test_empty_inputs_return_empty():
    assert reciprocal_rank_fusion([], []) == []
