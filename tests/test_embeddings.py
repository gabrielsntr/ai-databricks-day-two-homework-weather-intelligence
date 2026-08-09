"""Unit tests for embeddings.py chunking and pgvector formatting.

No database, no network: these tests never call get_model(), embed_texts(),
or embed_query(), so model weights are never downloaded. Importing
sentence-transformers (a dependency of embeddings.py) is the only heavy
import here.
"""

from embeddings import chunk_text, to_pgvector


def test_chunk_text_short_text_returns_one_chunk():
    text = "A short weather alert."
    assert chunk_text(text, size=800, overlap=100) == [text]


def test_chunk_text_empty_or_whitespace_returns_no_chunks():
    assert chunk_text("", size=800, overlap=100) == []
    assert chunk_text("   \n\t  ", size=800, overlap=100) == []


def test_chunk_text_exact_multiple_of_size():
    text = "x" * 1600  # exactly 2x chunk size, no whitespace to break on
    chunks = chunk_text(text, size=800, overlap=0)
    assert len(chunks) == 2
    assert "".join(chunks) == text


def test_chunk_text_overlap_correctness():
    # No whitespace, so the sliding window is exact: step = size - overlap.
    text = "0123456789" * 300  # 3000 chars
    chunks = chunk_text(text, size=800, overlap=100)
    assert len(chunks) >= 2
    # chunk[i] and chunk[i+1] should share exactly `overlap` characters.
    assert chunks[0][-100:] == chunks[1][:100]


def test_chunk_text_overlap_equal_to_size_terminates():
    text = "y" * 500
    chunks = chunk_text(text, size=100, overlap=100)
    assert chunks
    assert all(chunk.strip() for chunk in chunks)


def test_chunk_text_overlap_greater_than_size_terminates():
    text = "z" * 500
    chunks = chunk_text(text, size=100, overlap=500)
    assert chunks
    assert all(chunk.strip() for chunk in chunks)


def test_chunk_text_never_emits_empty_chunks():
    text = "  a b c  " * 200
    chunks = chunk_text(text, size=50, overlap=10)
    assert chunks
    assert all(chunk and chunk.strip() == chunk for chunk in chunks)


def test_chunk_text_non_ascii():
    text = "Se emitió una advertencia de inundación repentina cerca del río. " * 20
    chunks = chunk_text(text, size=100, overlap=20)
    assert chunks
    assert all(chunk.strip() for chunk in chunks)
    assert "inundación" in "".join(chunks)


def test_chunk_text_prefers_whitespace_break():
    text = "word " * 200  # single spaces between tokens, no other punctuation
    chunks = chunk_text(text, size=100, overlap=20)
    for chunk in chunks[:-1]:
        assert not chunk.endswith(" ")


def test_chunk_text_uses_settings_defaults_when_unspecified():
    assert chunk_text("short text") == ["short text"]


def test_to_pgvector_uses_square_brackets_not_curly_braces():
    literal = to_pgvector([0.1, 0.2, -0.3])
    assert literal.startswith("[")
    assert literal.endswith("]")
    assert "{" not in literal
    assert "}" not in literal


def test_to_pgvector_formats_values():
    assert to_pgvector([0.5, 1.0, -1.0]) == "[0.5,1.0,-1.0]"


def test_to_pgvector_empty_vector():
    assert to_pgvector([]) == "[]"
