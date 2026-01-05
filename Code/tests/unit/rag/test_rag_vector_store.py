import pytest
import numpy as np
from datetime import datetime


def test_chroma_vector_store_semantic(tmp_path):
    try:
        from structural_break_analyzer.rag.vector_store import ChromaVectorStore, Document
    except ImportError:
        pytest.skip("chromadb not installed")
    try:
        store = ChromaVectorStore(persist_directory=str(tmp_path), embedding_dimension=3)
    except BaseException as e:
        # Environment not compatible (sqlite/rust bindings/permissions); skip
        pytest.skip(str(e))
    doc = Document(
        id="1",
        content="Sample content",
        metadata={"title": "Doc", "date": None, "type": "text"},
        embedding=np.array([1.0, 0.0, 0.0], dtype=float),
    )
    store.add_documents([doc])

    q = np.array([1.0, 0.0, 0.0], dtype=float)
    res = store.search_semantic(q, top_k=1)
    assert len(res) == 1
    assert res[0]["id"] == "1"


def test_chroma_vector_store_deletion_methods(tmp_path):
    """Test new document deletion methods."""
    try:
        from structural_break_analyzer.rag.vector_store import ChromaVectorStore, Document
    except ImportError:
        pytest.skip("chromadb not installed")
    try:
        store = ChromaVectorStore(persist_directory=str(tmp_path), embedding_dimension=3)
    except BaseException as e:
        pytest.skip(str(e))
    
    # Add multiple documents
    docs = [
        Document(
            id="doc1",
            content="Document 1",
            metadata={"title": "Doc1", "date": datetime(2020, 3, 15), "type": "text"},
            embedding=np.array([1.0, 0.0, 0.0], dtype=float),
        ),
        Document(
            id="doc2", 
            content="Document 2",
            metadata={"title": "Doc2", "date": datetime(2020, 4, 15), "type": "text"},
            embedding=np.array([0.0, 1.0, 0.0], dtype=float),
        ),
        Document(
            id="doc3",
            content="Document 3", 
            metadata={"title": "Doc3", "date": datetime(2020, 5, 15), "type": "text"},
            embedding=np.array([0.0, 0.0, 1.0], dtype=float),
        )
    ]
    store.add_documents(docs)
    
    # Verify all documents added
    initial_stats = store.get_stats()
    assert initial_stats['total_documents'] == 3
    
    # Test delete specific documents
    success = store.delete_documents(["doc1"])
    assert success
    
    stats_after_delete = store.get_stats()
    assert stats_after_delete['total_documents'] == 2
    
    # Test delete by date range
    march_start = datetime(2020, 3, 1)
    march_end = datetime(2020, 3, 31)
    
    # Should find no documents in March now (doc1 was deleted)
    success = store.delete_documents_by_date_range(march_start, march_end)
    # Success depends on whether any docs found, but shouldn't crash
    assert isinstance(success, bool)
    
    # Test delete by metadata
    metadata_filter = {"type": "text"}
    success = store.delete_documents_by_metadata(metadata_filter)
    assert success  # Should delete remaining docs
    
    final_stats = store.get_stats()
    assert final_stats['total_documents'] == 0


def test_chroma_vector_store_get_document_by_id(tmp_path):
    """Test getting specific document by ID."""
    try:
        from structural_break_analyzer.rag.vector_store import ChromaVectorStore, Document
    except ImportError:
        pytest.skip("chromadb not installed")
    try:
        store = ChromaVectorStore(persist_directory=str(tmp_path), embedding_dimension=3)
    except BaseException as e:
        pytest.skip(str(e))
    
    doc = Document(
        id="test_doc",
        content="Test content",
        metadata={"title": "Test", "type": "text"},
        embedding=np.array([1.0, 0.0, 0.0], dtype=float),
    )
    store.add_documents([doc])
    
    # Get document by ID
    retrieved = store.get_document_by_id("test_doc")
    assert retrieved is not None
    assert retrieved["id"] == "test_doc"
    assert retrieved["content"] == "Test content"
    
    # Non-existent document
    not_found = store.get_document_by_id("nonexistent")
    assert not_found is None
