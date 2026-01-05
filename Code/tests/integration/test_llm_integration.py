import os
import pytest
import pandas as pd
import numpy as np
from datetime import datetime
from dotenv import load_dotenv

from structural_break_analyzer.llm.providers.azure import AzureOpenAIProvider
from structural_break_analyzer.llm.break_explainer import BreakExplainer
from structural_break_analyzer.detection.base import BreakPoint

load_dotenv()


@pytest.mark.integration
# Only run when credentials are set AND explicit opt-in is provided
@pytest.mark.skipif(
    not all([
        os.getenv('AZURE_OPENAI_ENDPOINT'),
        os.getenv('AZURE_OPENAI_API_KEY'),
        os.getenv('AZURE_OPENAI_DEPLOYMENT_NAME'),
        os.getenv('AZURE_OPENAI_RUN_TESTS') == '1'
    ]),
    reason="Azure OpenAI integration disabled (set AZURE_OPENAI_RUN_TESTS=1 to enable)"
)
class TestLLMIntegration:
    """End-to-end integration tests using real Azure OpenAI API."""

    @pytest.fixture
    def azure_provider(self):
        return AzureOpenAIProvider(
            azure_endpoint=os.getenv('AZURE_OPENAI_ENDPOINT'),
            api_key=os.getenv('AZURE_OPENAI_API_KEY'),
            api_version=os.getenv('AZURE_OPENAI_API_VERSION', '2024-10-21'),
            deployment_name=os.getenv('AZURE_OPENAI_DEPLOYMENT_NAME')
        )

    @pytest.fixture
    def explainer(self, azure_provider):
        return BreakExplainer(azure_provider)

    @pytest.fixture
    def sample_financial_data(self):
        """Create realistic financial time series with a clear break."""
        np.random.seed(42)  # For reproducible results
        
        # Pre-break: stable around $100
        pre_break = np.random.normal(100, 5, 60)
        
        # Post-break: jump to $120 (e.g., after earnings announcement)
        post_break = np.random.normal(120, 7, 40)
        
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        values = np.concatenate([pre_break, post_break])
        
        return pd.DataFrame({
            'date': dates,
            'value': values
        })

    @pytest.fixture
    def earnings_break_point(self):
        return BreakPoint(
            index=60,
            date=datetime(2023, 3, 2),  # 61st day
            confidence=0.98,
            magnitude=20.0,
            direction='increase',
            method='bai_perron'
        )

    def test_simple_break_explanation(self, explainer, sample_financial_data, earnings_break_point):
        """Test basic break explanation generation."""
        explanation = explainer.explain_break(
            earnings_break_point,
            sample_financial_data,
            data_description="stock prices",
            additional_context="Company XYZ stock price data"
        )
        
        print(f"\n--- Simple Break Explanation ---")
        print(f"Break: {earnings_break_point.date.strftime('%Y-%m-%d')}")
        print(f"Magnitude: +{earnings_break_point.magnitude}")
        print(f"Explanation: {explanation}")
        
        # Basic validation
        assert isinstance(explanation, str)
        assert len(explanation) > 50  # Should be substantial
        assert not explanation.startswith("Unable to generate")
        
        # Should mention key concepts
        explanation_lower = explanation.lower()
        assert any(word in explanation_lower for word in [
            'increase', 'rise', 'jump', 'change', 'break', 'shift'
        ])

    def test_break_explanation_with_context(self, explainer, sample_financial_data, earnings_break_point):
        """Test break explanation with document context."""
        document_context = """
        Company XYZ Earnings Report - March 2, 2023
        
        Q4 2022 Results Beat Expectations:
        - Revenue: $2.1B (vs $1.8B expected)
        - EPS: $3.45 (vs $2.80 expected)
        - Guidance raised for 2023
        
        CEO announced major partnership with TechCorp effective immediately.
        New product line expected to contribute $500M in annual revenue.
        
        Stock price target raised by analysts from $110 to $130.
        """
        
        explanation = explainer.explain_break_with_documents(
            earnings_break_point,
            sample_financial_data,
            document_context
        )
        
        print(f"\n--- Break Explanation with Context ---")
        print(f"Break: {earnings_break_point.date.strftime('%Y-%m-%d')}")
        print(f"Context: Earnings announcement and partnership")
        print(f"Explanation: {explanation}")
        
        # Validation
        assert isinstance(explanation, str)
        assert len(explanation) > 50
        assert not explanation.startswith("Unable to generate")
        
        # Should reference the context
        explanation_lower = explanation.lower()
        assert any(word in explanation_lower for word in [
            'earnings', 'revenue', 'partnership', 'announcement', 'results'
        ])

    def test_decrease_break_explanation(self, explainer, azure_provider):
        """Test explanation for a decreasing break."""
        # Create data with a decrease
        np.random.seed(123)
        pre_crash = np.random.normal(150, 8, 50)
        post_crash = np.random.normal(100, 12, 50)
        
        dates = pd.date_range('2023-06-01', periods=100, freq='D')
        values = np.concatenate([pre_crash, post_crash])
        
        crash_data = pd.DataFrame({
            'date': dates,
            'value': values
        })
        
        crash_break = BreakPoint(
            index=50,
            date=datetime(2023, 7, 21),
            confidence=0.95,
            magnitude=-50.0,
            direction='decrease',
            method='bai_perron'
        )
        
        explanation = explainer.explain_break(
            crash_break,
            crash_data,
            data_description="cryptocurrency prices",
            additional_context="Market volatility period"
        )
        
        print(f"\n--- Decrease Break Explanation ---")
        print(f"Break: {crash_break.date.strftime('%Y-%m-%d')}")
        print(f"Magnitude: {crash_break.magnitude}")
        print(f"Explanation: {explanation}")
        
        # Validation
        assert isinstance(explanation, str)
        assert len(explanation) > 30
        assert not explanation.startswith("Unable to generate")
        
        explanation_lower = explanation.lower()
        assert any(word in explanation_lower for word in [
            'decrease', 'drop', 'fall', 'decline', 'crash', 'down'
        ])

    def test_provider_direct_call(self, azure_provider):
        """Test direct provider API call."""
        response = azure_provider.generate(
            prompt="Explain what a structural break in time series means in 2 sentences.",
            system_prompt="You are a statistical expert.",
            temperature=0.2,
            max_tokens=150
        )
        
        print(f"\n--- Direct Provider Test ---")
        print(f"Prompt: Explain structural break in 2 sentences")
        print(f"Response: {response.content}")
        print(f"Model: {response.model}")
        print(f"Tokens: {response.usage['total_tokens'] if response.usage else 'N/A'}")
        
        # Validation
        assert response.error is None
        assert response.content
        assert len(response.content) > 20
        assert response.model == os.getenv('AZURE_OPENAI_DEPLOYMENT_NAME')
        assert response.usage is not None
        assert response.usage['total_tokens'] > 0

    def test_caching_works_with_real_api(self, azure_provider):
        """Test that caching works with real API calls."""
        prompt = "What is a structural break? Answer in one sentence."
        
        # First call - should hit API
        response1 = azure_provider.generate(prompt)
        assert response1.cached == False
        
        # Second call - should be cached
        response2 = azure_provider.generate(prompt)
        assert response2.cached == True
        assert response2.content == response1.content
        
        print(f"\n--- Caching Test ---")
        print(f"First call cached: {response1.cached}")
        print(f"Second call cached: {response2.cached}")
        print(f"Content identical: {response1.content == response2.content}")

    def test_error_handling_with_invalid_prompt(self, azure_provider):
        """Test error handling with problematic input."""
        # Test with empty prompt
        response = azure_provider.generate("")
        
        # Should handle gracefully (either work or return error)
        assert isinstance(response.content, str)
        
        print(f"\n--- Error Handling Test ---")
        print(f"Empty prompt error: {response.error}")
        print(f"Empty prompt content: {response.content[:100] if response.content else 'None'}")

    def test_statistical_calculations_integration(self, explainer):
        """Test that statistical calculations work correctly in integration."""
        # Create data with known properties
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        
        # Known trend: increasing then stable
        before_data = np.array([i * 0.1 + 10 for i in range(50)])  # Clear increasing trend
        after_data = np.array([15 + np.random.normal(0, 0.1) for _ in range(50)])  # Stable around 15
        
        data = pd.DataFrame({
            'date': dates,
            'value': np.concatenate([before_data, after_data])
        })
        
        # Test statistics calculation
        before_stats = explainer._calculate_stats(data, 'value', 50, 20, before=True)
        after_stats = explainer._calculate_stats(data, 'value', 50, 20, before=False)
        
        print(f"\n--- Statistical Integration Test ---")
        print(f"Before stats: {before_stats}")
        print(f"After stats: {after_stats}")
        
        # Validate trends are detected correctly
        assert before_stats['trend'] == 'increasing'
        # After data should be stable or decreasing due to small random noise
        assert after_stats['trend'] in ['stable', 'decreasing']
        
        # Validate means make sense
        assert before_stats['mean'] < after_stats['mean']  # Should increase overall
