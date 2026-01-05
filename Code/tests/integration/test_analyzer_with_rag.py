import pytest
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

from structural_break_analyzer.analyzer import StructuralBreakAnalyzer
from structural_break_analyzer.llm_explainer import LLMExplainer


class TestAnalyzerRAGWorkflow:
    """End-to-end tests for analyzer with RAG workflow."""

    def test_complete_workflow_with_mocked_rag(self, tmp_path, monkeypatch):
        """Test complete analysis workflow with RAG enabled (v2.0: separate analyzer + explainer)."""
        # Mock components to avoid external dependencies
        self._setup_mocks(monkeypatch, tmp_path)
        
        # v2.0: Initialize separate analyzer and explainer
        analyzer = StructuralBreakAnalyzer()
        explainer = LLMExplainer(
            provider='azure',
            azure_endpoint='https://fake.openai.azure.com',
            api_key='fake-key',
            deployment_name='fake-deployment'
        )
        explainer.enable_rag(cache_dir=str(tmp_path / ".rag_cache"))
        
        # Verify systems are initialized
        assert explainer.rag_system is not None
        assert explainer.llm_provider_instance is not None
        
        # Create test documents
        self._create_test_documents(tmp_path)
        
        # Add documents to RAG
        docs_added = explainer.add_documents([str(tmp_path / "context_docs")])
        assert docs_added
        
        # Create time series with structural break
        data = self._create_test_data()
        
        # v2.0: First detect breaks, then explain
        break_result = analyzer.detect(data, method='bai_perron')
        
        # Verify break detection
        assert break_result is not None
        assert hasattr(break_result, 'breaks')
        assert hasattr(break_result, 'summary')
        assert hasattr(break_result, 'metadata')
        
        # If breaks were detected, add explanations
        if break_result.n_breaks > 0:
            explained_result = explainer.explain_breaks(
                break_result,
                use_rag=True,
                data_description="stock market index"
            )
            
            assert explained_result.rag_used == True
            assert len(explained_result.break_explanations) > 0
            
            # Each explanation should have content
            for explanation in explained_result.break_explanations.values():
                assert isinstance(explanation, str)
                assert len(explanation) > 10

        # Test break result serialization
        result_dict = break_result.to_dict()
        assert 'n_breaks' in result_dict
        assert 'method' in result_dict
        assert 'breaks' in result_dict
        assert 'summary' in result_dict

    def test_workflow_without_llm_but_with_rag(self, tmp_path, monkeypatch):
        """Test RAG system without LLM explanations (v2.0: analyzer works independently)."""
        self._setup_mocks(monkeypatch, tmp_path)
        
        # v2.0: Analyzer doesn't need RAG/LLM at all
        analyzer = StructuralBreakAnalyzer()
        
        # LLMExplainer can have RAG but no LLM provider
        explainer = LLMExplainer()  # No provider = no LLM
        explainer.enable_rag(cache_dir=str(tmp_path / ".rag_cache"))
        
        assert explainer.rag_system is not None
        assert explainer.llm_provider_instance is None
        
        # Add documents  
        self._create_test_documents(tmp_path)
        explainer.add_documents([str(tmp_path / "context_docs")])
        
        # Run analysis without explanations (just detection)
        data = self._create_test_data()
        result = analyzer.detect(data, method='bai_perron')
        
        # Should work fine, just no explanations
        assert result is not None
        assert hasattr(result, 'breaks')

    def test_rag_stats_and_management(self, tmp_path, monkeypatch):
        """Test RAG statistics and management functions (v2.0: through LLMExplainer)."""
        self._setup_mocks(monkeypatch, tmp_path)
        
        explainer = LLMExplainer()
        explainer.enable_rag(cache_dir=str(tmp_path / ".rag_cache"))
        
        # Initially empty
        stats = explainer.get_rag_stats()
        assert stats is not None
        
        # Add documents
        self._create_test_documents(tmp_path)
        explainer.add_documents([str(tmp_path / "context_docs")])
        
        # Should have documents now
        stats_after = explainer.get_rag_stats()
        assert stats_after is not None
        
        # Clear documents
        explainer.clear_rag_documents()
        
        # Stats should reflect clearing
        stats_cleared = explainer.get_rag_stats()
        assert stats_cleared is not None

    def test_dependency_import_errors(self, monkeypatch):
        """Test graceful handling of missing RAG dependencies (v2.0: through LLMExplainer)."""
        # Mock import error for RAG components
        def mock_rag_init(*args, **kwargs):
            raise ImportError("sentence-transformers not found")
        
        monkeypatch.setattr(
            'structural_break_analyzer.llm_explainer.RAGSystem', 
            mock_rag_init
        )
        
        # Should initialize without RAG
        explainer = LLMExplainer()
        
        # RAG enable should fail gracefully (handles ImportError internally)
        explainer.enable_rag()  # Should not raise, but handle gracefully
        
        assert explainer.rag_system is None
        assert explainer.rag_enabled == False
        
        # RAG operations should handle gracefully
        assert not explainer.add_documents(['/fake/path'])
        assert explainer.get_rag_stats() is None
        explainer.clear_rag_documents()  # Should not crash

    def _setup_mocks(self, monkeypatch, tmp_path):
        """Set up all necessary mocks for testing."""
        # Mock embedder
        class MockEmbedder:
            def __init__(self, *args, **kwargs):
                self.embedding_dim = 384  # Realistic dimension
                self.cache = {}
                self.model_name = "all-MiniLM-L6-v2"
            
            def embed_text(self, text):
                # Generate a deterministic embedding based on text
                hash_val = hash(text) % 1000000
                return np.random.RandomState(hash_val).normal(0, 1, self.embedding_dim)

        # Mock vector store
        class MockVectorStore:
            def __init__(self, embedding_dimension, persist_directory):
                self._docs = []
                self.embedding_dimension = embedding_dimension
                self.persist_directory = persist_directory
            
            def add_documents(self, docs):
                self._docs.extend(docs)
            
            def search_hybrid(self, query_embedding, date_range, top_k=3, date_weight=0.3):
                # Return mock relevant documents
                results = []
                for i, doc in enumerate(self._docs[:top_k]):
                    results.append({
                        'id': doc.id,
                        'content': doc.content,
                        'metadata': doc.metadata,
                        'combined_score': 0.9 - i * 0.1
                    })
                return results
            
            def search_by_date_range(self, start_date, end_date, limit=None):
                return self._docs[:limit] if limit else self._docs
            
            def delete_collection(self):
                self._docs.clear()
            
            def get_stats(self):
                return {'total_documents': len(self._docs)}

        # Mock LLM provider
        class MockLLMProvider:
            def __init__(self, *args, **kwargs):
                self.call_count = 0
            
            def generate(self, prompt, system_prompt=None, temperature=0.3, max_tokens=300):
                from structural_break_analyzer.llm.providers.base import LLMResponse
                self.call_count += 1
                
                # Generate contextual response based on prompt
                content = f"Analysis suggests this structural break around the specified date " \
                         f"corresponds to significant market event. The statistical change shows " \
                         f"a shift in the underlying trend, with increased volatility patterns."
                
                return LLMResponse(
                    content=content,
                    error=None,
                    usage={'prompt_tokens': 200, 'completion_tokens': 50}
                )

        # Apply mocks
        monkeypatch.setattr(
            'structural_break_analyzer.rag.rag_system.LocalEmbedder',
            MockEmbedder
        )
        monkeypatch.setattr(
            'structural_break_analyzer.rag.rag_system.ChromaVectorStore',
            MockVectorStore
        )
        monkeypatch.setattr(
            'structural_break_analyzer.llm_explainer.AzureOpenAIProvider',
            MockLLMProvider
        )

    def _create_test_documents(self, tmp_path):
        """Create test documents for RAG context."""
        context_dir = tmp_path / "context_docs"
        context_dir.mkdir(exist_ok=True)
        
        # Financial news document
        (context_dir / "market_event_2020-02-15.txt").write_text(
            "Major market correction began due to global uncertainty. "
            "Trading volumes increased significantly with high volatility patterns observed."
        )
        
        # Economic report
        (context_dir / "economic_report_2020-02-16.md").write_text(
            "# Economic Impact Analysis\n\n"
            "The recent market events have led to structural shifts in trading patterns. "
            "Key indicators show increased correlation between equity and bond markets."
        )
        
        # Policy document
        (context_dir / "policy_change_2020-02-14.pdf").write_text(
            "Central bank policy adjustment announced. Interest rate considerations "
            "and monetary policy stance updated in response to market conditions."
        )

    def _create_test_data(self):
        """Create test time series data with structural break."""
        np.random.seed(42)  # For reproducible results
        
        # Create data with clear structural break
        dates = pd.date_range('2020-02-01', periods=60, freq='D')
        
        # Before break: lower mean, lower volatility
        before_break = np.random.normal(100, 2, 30)
        
        # After break: higher mean, higher volatility  
        after_break = np.random.normal(110, 5, 30)
        
        values = np.concatenate([before_break, after_break])
        
        return pd.DataFrame({
            'date': dates,
            'value': values
        })


if __name__ == "__main__":
    # Allow manual testing
    pytest.main([__file__, "-v"])