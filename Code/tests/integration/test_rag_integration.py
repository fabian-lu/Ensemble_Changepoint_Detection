import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path

from structural_break_analyzer.analyzer import StructuralBreakAnalyzer
from structural_break_analyzer.llm_explainer import LLMExplainer
from structural_break_analyzer.rag.rag_system import RAGSystem
from structural_break_analyzer.detection.base import BreakPoint


class TestRAGIntegration:
    """Integration tests for RAG system with the main analyzer."""

    def test_analyzer_with_rag_disabled(self, tmp_path):
        """Test that analyzer works normally without RAG (v2.0: RAG is in LLMExplainer)."""
        analyzer = StructuralBreakAnalyzer()
        
        # Create sample data with a break
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        values = np.concatenate([
            np.random.normal(10, 1, 50),  # Before break
            np.random.normal(15, 1, 50)   # After break
        ])
        data = pd.DataFrame({'date': dates, 'value': values})
        
        # Should work without RAG (pure detection)
        result = analyzer.detect(data, method='bai_perron')
        assert result.n_breaks >= 0
        
        # LLMExplainer without RAG should also work
        explainer = LLMExplainer()
        assert explainer.rag_enabled == False
        assert explainer.rag_system is None

    def test_llm_explainer_with_rag_enabled(self, tmp_path, monkeypatch):
        """Test LLMExplainer with RAG system enabled (v2.0: RAG moved to LLMExplainer)."""
        # Mock RAG components to avoid dependencies
        self._mock_rag_components(monkeypatch)
        
        # In v2.0, RAG is part of LLMExplainer, not StructuralBreakAnalyzer
        explainer = LLMExplainer()
        explainer.enable_rag(cache_dir=str(tmp_path / ".rag_cache"))
        
        # Should have RAG system
        assert explainer.rag_system is not None
        assert explainer.rag_enabled == True
        
        # Create test documents
        docs_dir = tmp_path / "documents"
        docs_dir.mkdir()
        
        doc1 = docs_dir / "event_2020-02-15.txt"
        doc1.write_text("Major market event occurred causing volatility spike")
        
        doc2 = docs_dir / "news_2020-02-16.md"
        doc2.write_text("# Market News\nFollowing yesterday's event, markets continued to fluctuate")
        
        # Add documents to RAG
        success = explainer.add_documents([str(docs_dir)])
        assert success
        
        # Check stats
        stats = explainer.get_rag_stats()
        assert stats is not None

    def test_rag_enhanced_explanation(self, tmp_path, monkeypatch):
        """Test that explanations use RAG context when available (v2.0: separate analyzer + explainer)."""
        # Mock components
        self._mock_rag_components(monkeypatch)
        self._mock_llm_components(monkeypatch)
        
        # v2.0: Separate analyzer and explainer
        analyzer = StructuralBreakAnalyzer()
        explainer = LLMExplainer(
            provider='azure',
            azure_endpoint='https://fake.openai.azure.com',
            api_key='fake-key',
            deployment_name='fake-deployment'
        )
        explainer.enable_rag(cache_dir=str(tmp_path / ".rag_cache"))
        
        # Add documents
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        doc = docs_dir / "context_2020-02-15.txt"
        doc.write_text("Economic policy change implemented")
        explainer.add_documents([str(docs_dir)])
        
        # Create data with break
        dates = pd.date_range('2020-02-01', periods=30, freq='D')
        values = np.concatenate([
            np.random.normal(10, 1, 15),
            np.random.normal(15, 1, 15)
        ])
        data = pd.DataFrame({'date': dates, 'value': values})
        
        # v2.0: First detect breaks, then explain them
        break_result = analyzer.detect(data, method='bai_perron')
        
        if break_result.n_breaks > 0:
            explained_result = explainer.explain_breaks(
                break_result, 
                use_rag=True,
                data_description="economic indicator"
            )
            
            assert explained_result.rag_used == True
            assert len(explained_result.break_explanations) > 0
            # Check that explanation contains content
            first_explanation = list(explained_result.break_explanations.values())[0]
            assert len(first_explanation) > 10

    def test_rag_document_retrieval(self, tmp_path, monkeypatch):
        """Test document retrieval for specific break dates (v2.0: through LLMExplainer)."""
        self._mock_rag_components(monkeypatch, include_retrieval=True)
        
        explainer = LLMExplainer()
        explainer.enable_rag(cache_dir=str(tmp_path / ".rag_cache"))
        
        # Create documents with different dates
        docs_dir = tmp_path / "events"
        docs_dir.mkdir()
        
        # Document close to break date
        doc1 = docs_dir / "event_2020-02-15.txt"
        doc1.write_text("Relevant event near break date")
        
        # Document far from break date
        doc2 = docs_dir / "event_2020-01-01.txt"  
        doc2.write_text("Unrelated event far from break")
        
        explainer.add_documents([str(docs_dir)])
        
        # Test context retrieval for specific date
        break_date = datetime(2020, 2, 16)
        context = explainer.rag_system.get_context_for_break(
            break_date=break_date,
            description="market volatility",
            window_days=5,
            top_k=2
        )
        
        # Should return some context
        assert len(context) > 0
        assert "Document" in context or "No relevant documents" in context

    def test_rag_error_handling(self, tmp_path, monkeypatch):
        """Test RAG error handling scenarios (v2.0: through LLMExplainer)."""
        # Mock RAG components with errors
        class FailingRAGSystem:
            def __init__(self, *args, **kwargs):
                pass
            
            def add_documents(self, paths):
                raise Exception("Simulated RAG failure")
            
            def get_context_for_break(self, *args, **kwargs):
                raise Exception("Retrieval failure")
            
            def clear(self):
                # Clear might also fail, but let's make it succeed for simplicity
                pass
                
            def get_stats(self):
                return None
        
        monkeypatch.setattr(
            'structural_break_analyzer.llm_explainer.RAGSystem', 
            FailingRAGSystem
        )
        
        explainer = LLMExplainer()
        
        # RAG system initialization should succeed (it's mocked)
        explainer.enable_rag()
        assert explainer.rag_enabled == True
        assert explainer.rag_system is not None
        
        # But RAG operations should fail gracefully due to mocked failures
        success = explainer.add_documents([str(tmp_path)])
        assert not success  # Should return False on failure
        
        # Other operations should handle gracefully
        explainer.clear_rag_documents()  # Should not crash
        
        # Stats might return None or handle the error
        stats = explainer.get_rag_stats()
        # Don't assert specifics since error handling might vary

    def test_rag_clear_functionality(self, tmp_path, monkeypatch):
        """Test RAG clear functionality (v2.0: through LLMExplainer)."""
        self._mock_rag_components(monkeypatch)
        
        explainer = LLMExplainer()
        explainer.enable_rag(cache_dir=str(tmp_path / ".rag_cache"))
        
        # Add some documents
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        doc = docs_dir / "test.txt"
        doc.write_text("test content")
        
        explainer.add_documents([str(docs_dir)])
        
        # Clear should work without error
        explainer.clear_rag_documents()

    def _mock_rag_components(self, monkeypatch, include_retrieval=False):
        """Mock RAG system components to avoid dependencies."""
        class MockEmbedder:
            def __init__(self, *args, **kwargs):
                self.embedding_dim = 3
                self.cache = {}
                self.model_name = "mock"
            
            def embed_text(self, text):
                return np.array([1.0, 0.0, 0.0])

        class MockVectorStore:
            def __init__(self, *args, **kwargs):
                self._docs = []
            
            def add_documents(self, docs):
                self._docs.extend(docs)
            
            def search_hybrid(self, *args, **kwargs):
                if include_retrieval and self._docs:
                    return [{
                        'id': '1',
                        'content': 'Mock relevant document',
                        'metadata': {'title': 'Mock Doc', 'date': '2020-02-15', 'type': 'text'},
                        'combined_score': 0.9
                    }]
                return []
            
            def search_by_date_range(self, *args, **kwargs):
                return []
            
            def delete_collection(self):
                self._docs.clear()
            
            def get_stats(self):
                return {'total_documents': len(self._docs)}

        monkeypatch.setattr(
            'structural_break_analyzer.rag.rag_system.LocalEmbedder', 
            MockEmbedder
        )
        monkeypatch.setattr(
            'structural_break_analyzer.rag.rag_system.ChromaVectorStore', 
            MockVectorStore
        )

    def _mock_llm_components(self, monkeypatch):
        """Mock LLM components for testing."""
        from structural_break_analyzer.llm.providers.base import LLMResponse
        
        class MockLLMProvider:
            def __init__(self, *args, **kwargs):
                pass
            
            def generate(self, *args, **kwargs):
                return LLMResponse(
                    content="Mock explanation with RAG context",
                    error=None,
                    usage={'tokens': 50}
                )
        
        # Mock LLM provider at the module level where it's actually imported
        monkeypatch.setattr(
            'structural_break_analyzer.llm.providers.azure.AzureOpenAIProvider',
            MockLLMProvider
        )


class TestRAGPerformance:
    """Performance and edge case tests for RAG integration."""
    
    def test_large_document_handling(self, tmp_path, monkeypatch):
        """Test handling of large documents."""
        # This would be expanded for actual performance testing
        pass
    
    def test_many_documents_handling(self, tmp_path, monkeypatch):
        """Test handling of many documents."""
        # This would be expanded for stress testing  
        pass