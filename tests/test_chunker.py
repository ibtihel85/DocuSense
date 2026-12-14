from backend.pipeline.chunker import SemanticChunker, estimate_tokens


def test_empty_text_gives_no_chunks():
    assert SemanticChunker().chunk_text("   ") == []


def test_long_text_is_split_with_page_and_ordered_indices():
    sentence = "The processor shall implement appropriate technical measures. "
    text = sentence * 200
    chunks = SemanticChunker(chunk_size=128, chunk_overlap=16, min_chunk_size=10).chunk_text(
        text, page_number=3, start_chunk_index=5
    )
    assert len(chunks) > 1
    assert [c.chunk_index for c in chunks] == list(range(5, 5 + len(chunks)))
    assert all(c.page_number == 3 for c in chunks)
    assert all(c.token_count <= 128 + 32 for c in chunks)


def test_estimate_tokens_is_at_least_one():
    assert estimate_tokens("") == 1
    assert estimate_tokens("a" * 40) == 10
