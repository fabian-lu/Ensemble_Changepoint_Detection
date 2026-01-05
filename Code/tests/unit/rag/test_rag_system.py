from datetime import datetime
from pathlib import Path
import types


def test_rag_system_add_and_context_with_fakes(tmp_path, monkeypatch):
    # Fake Embedder returning small fixed vectors
    class FakeEmbedder:
        def __init__(self, *a, **k):
            self.embedding_dim = 3
            self.cache = {}
            self.model_name = "fake"

        def embed_text(self, text: str):
            return __import__("numpy").array([1.0, 0.0, 0.0])

    # Fake Vector Store capturing adds and providing deterministic search
    class FakeVectorStore:
        def __init__(self, embedding_dimension, persist_directory):
            self._docs = []
            self.embedding_dimension = embedding_dimension
            self.persist_directory = persist_directory

        def add_documents(self, docs):
            self._docs.extend(docs)

        def search_hybrid(self, query_embedding, date_range, top_k=3, date_weight=0.3):
            # Return the first few docs with dummy scores
            out = []
            for i, d in enumerate(self._docs[:top_k], 1):
                out.append({
                    "id": d.id,
                    "content": d.content,
                    "metadata": d.metadata,
                    "combined_score": 0.9 - i * 0.1,
                })
            return out

        def search_by_date_range(self, start_date, end_date, limit=None):
            return [{"id": d.id, "content": d.content, "metadata": d.metadata} for d in self._docs[: (limit or 3)]]

        def delete_collection(self):
            self._docs.clear()
        
        def delete_documents(self, doc_ids):
            initial_count = len(self._docs)
            self._docs = [d for d in self._docs if d.id not in doc_ids]
            return len(self._docs) < initial_count
        
        def delete_documents_by_metadata(self, metadata_filter):
            return True  # Simulate success
        
        def delete_documents_by_date_range(self, start_date, end_date):
            return True  # Simulate success

        def get_stats(self):
            return {"total_documents": len(self._docs)}

    # Patch RAGSystem to use fakes
    import structural_break_analyzer.rag.rag_system as rag_system
    monkeypatch.setattr(rag_system, "LocalEmbedder", FakeEmbedder)
    monkeypatch.setattr(rag_system, "ChromaVectorStore", FakeVectorStore)

    # Create small text file to ingest
    d = tmp_path / "docs"
    d.mkdir()
    f1 = d / "note_2020-02-01.txt"
    f1.write_text("An event happened")

    # Instantiate and add documents
    rs = rag_system.RAGSystem(cache_dir=str(tmp_path / ".rag_cache"))
    rs.add_documents([str(d)])

    # Get context around a break date
    ctx = rs.get_context_for_break(datetime(2020, 2, 1), description="event")
    assert "Document 1" in ctx
    assert "An event happened" in ctx


def test_rag_system_cache_management_methods(tmp_path, monkeypatch):
    """Test new cache management methods in RAG system."""
    # Use same fake classes but add cache clearing functionality
    class FakeEmbedder:
        def __init__(self, *a, **k):
            self.embedding_dim = 3
            self.cache = {"item1": "value1", "item2": "value2"}  # Pre-populate cache
            self.model_name = "fake"
            self.cache_dir = k.get('cache_dir')

        def embed_text(self, text: str):
            return __import__("numpy").array([1.0, 0.0, 0.0])

    class FakeVectorStore:
        def __init__(self, embedding_dimension, persist_directory):
            self._docs = []
            self.embedding_dimension = embedding_dimension
            self.persist_directory = persist_directory

        def add_documents(self, docs):
            # Assign IDs to docs
            for i, doc in enumerate(docs):
                doc.id = f"doc_{i+1}"
            self._docs.extend(docs)

        def delete_collection(self):
            self._docs.clear()
        
        def delete_documents(self, doc_ids):
            initial_count = len(self._docs)
            self._docs = [d for d in self._docs if d.id not in doc_ids]
            return len(self._docs) < initial_count
        
        def delete_documents_by_date_range(self, start_date, end_date):
            return True
        
        def delete_documents_by_metadata(self, metadata_filter):
            return True

        def get_stats(self):
            return {"total_documents": len(self._docs)}

    # Patch and create system
    import structural_break_analyzer.rag.rag_system as rag_system
    monkeypatch.setattr(rag_system, "LocalEmbedder", FakeEmbedder)
    monkeypatch.setattr(rag_system, "ChromaVectorStore", FakeVectorStore)

    # Create test documents
    d = tmp_path / "docs"
    d.mkdir()
    (d / "doc1.txt").write_text("Document 1")
    (d / "doc2.txt").write_text("Document 2")

    # Create RAG system and add documents
    rs = rag_system.RAGSystem(cache_dir=str(tmp_path / ".rag_cache"))
    rs.add_documents([str(d)])

    # Test initial state
    stats = rs.get_stats()
    assert stats['vector_store']['total_documents'] == 2
    assert stats['embedder']['cache_size'] == 2

    # Test selective document deletion
    success = rs.delete_documents(["doc_1"])
    assert success

    # Test date-based deletion
    from datetime import datetime
    success = rs.delete_documents_by_date_range(
        datetime(2020, 1, 1), 
        datetime(2020, 12, 31)
    )
    assert success

    # Test metadata-based deletion
    success = rs.delete_documents_by_metadata({"type": "text"})
    assert success

    # Test embedding cache clearing
    rs.clear_embedding_cache()
    # Verify cache was cleared (embedder.cache should be empty)
    assert len(rs.embedder.cache) == 0

    # Test complete cache clearing
    rs.clear_all_cache()  # Should not crash

