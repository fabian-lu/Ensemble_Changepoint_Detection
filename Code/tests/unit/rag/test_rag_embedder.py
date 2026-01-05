import pytest
import numpy as np


def test_local_embedder_basic(tmp_path):
    try:
        from structural_break_analyzer.rag.embedder import LocalEmbedder
    except ImportError:
        pytest.skip("sentence-transformers not installed")

    try:
        emb = LocalEmbedder(cache_dir=str(tmp_path))
        vec = emb.embed_text("A quick brown fox")
    except Exception as e:
        # Likely no network to fetch the model in constrained environments
        pytest.skip(f"LocalEmbedder unavailable in this environment: {e}")
    assert isinstance(vec, np.ndarray)
    # unit-normalized approximately
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)

    # cache should hit
    vec2 = emb.embed_text("A quick brown fox")
    assert np.allclose(vec, vec2)
