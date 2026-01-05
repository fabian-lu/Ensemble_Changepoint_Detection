import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from unittest.mock import Mock, MagicMock

from structural_break_analyzer.llm.timeseries_explainer import TimeSeriesExplainer
from structural_break_analyzer.llm.providers.base import LLMResponse
from structural_break_analyzer.timeseries.features import TimeSeriesFeatures


@pytest.fixture
def mock_llm_provider():
    """Create a mock LLM provider."""
    provider = Mock()
    
    # Mock successful response
    response = Mock()
    response.error = None
    response.content = "This is a test explanation of the time series patterns."
    response.model = "test-model"
    response.usage = {"tokens": 100}
    response.cached = False
    
    provider.generate.return_value = response
    return provider


@pytest.fixture
def sample_features():
    """Create sample TimeSeriesFeatures for testing."""
    return TimeSeriesFeatures(
        mean=100.0, std=15.0, min=70.0, max=130.0,
        skewness=0.2, kurtosis=-0.1,
        trend_strength=0.7, trend_slope=0.15, trend_r2=0.7, trend_acceleration=0.001,
        has_seasonality=True, seasonal_period=12, seasonal_strength=0.6,
        seasonal_periods=[12, 4], dominant_frequencies=[0.083, 0.25],
        volatility_mean=0.12, volatility_std=0.03, volatility_clustering=0.25,
        volatility_persistence=0.4,
        acf_1=0.6, acf_5=0.3, pacf_1=0.5, pacf_5=0.1,
        significant_lags=[1, 2, 12], ljung_box_pvalue=0.01,
        is_stationary=False, adf_pvalue=0.15, kpss_pvalue=0.02,
        num_differences_needed=1,
        hurst_exponent=0.65, entropy=0.8, complexity=0.6
    )


@pytest.fixture
def no_pattern_features():
    """Create features for a series with no clear patterns."""
    return TimeSeriesFeatures(
        mean=50.0, std=5.0, min=40.0, max=60.0,
        skewness=0.05, kurtosis=0.0,
        trend_strength=0.05, trend_slope=0.001, trend_r2=0.05,
        has_seasonality=False, seasonal_period=None, seasonal_strength=0.02,
        volatility_mean=0.05, volatility_std=0.01, volatility_clustering=0.05,
        acf_1=0.1, acf_5=0.05, pacf_1=0.08, pacf_5=0.02,
        significant_lags=[], ljung_box_pvalue=0.8,
        is_stationary=True, adf_pvalue=0.001, kpss_pvalue=0.1,
        num_differences_needed=0,
        hurst_exponent=0.51, entropy=1.2, complexity=0.3
    )


class TestTimeSeriesExplainer:
    """Test TimeSeriesExplainer class."""
    
    def test_initialization(self, mock_llm_provider):
        """Test explainer initialization."""
        explainer = TimeSeriesExplainer(mock_llm_provider)
        
        assert explainer.llm == mock_llm_provider
    
    
    def test_detail_level_instructions(self, mock_llm_provider):
        """Test that different detail levels work with separated prompts."""
        from structural_break_analyzer.llm.prompts import get_timeseries_explanation_prompt
        
        features_summary = {'basic_statistics': {'mean': 100}}
        insights = ['Test insight']
        
        # Test that different detail levels generate different prompts
        basic_sys, basic_user = get_timeseries_explanation_prompt(
            features_summary, insights, detail_level="basic"
        )
        detailed_sys, detailed_user = get_timeseries_explanation_prompt(
            features_summary, insights, detail_level="detailed"
        )
        
        assert "2-3 sentence" in basic_user
        assert "comprehensive analysis" in detailed_user
        assert len(detailed_user) > len(basic_user)  # Detailed should be longer
    
    def test_max_tokens_by_detail_level(self, mock_llm_provider):
        """Test max tokens setting by detail level."""
        explainer = TimeSeriesExplainer(mock_llm_provider)
        
        assert explainer._get_max_tokens("basic") == 150
        assert explainer._get_max_tokens("medium") == 400
        assert explainer._get_max_tokens("detailed") == 800
    
    def test_volatility_classification(self, mock_llm_provider):
        """Test volatility level classification."""
        explainer = TimeSeriesExplainer(mock_llm_provider)
        
        assert explainer._classify_volatility(0.02) == "low"
        assert explainer._classify_volatility(0.1) == "moderate"
        assert explainer._classify_volatility(0.2) == "high"
        assert explainer._classify_volatility(0.4) == "very high"
    
    def test_memory_classification(self, mock_llm_provider):
        """Test memory type classification."""
        explainer = TimeSeriesExplainer(mock_llm_provider)
        
        assert "anti-persistent" in explainer._classify_memory(0.3)
        assert "random walk" in explainer._classify_memory(0.5)
        assert "persistent" in explainer._classify_memory(0.7)
    
    def test_explain_features_basic(self, mock_llm_provider, sample_features):
        """Test basic feature explanation."""
        explainer = TimeSeriesExplainer(mock_llm_provider)
        
        explanation = explainer.explain_features(
            sample_features, 
            "stock price data",
            detail_level="basic"
        )
        
        assert isinstance(explanation, str)
        assert explanation == "This is a test explanation of the time series patterns."
        
        # Verify LLM was called with appropriate parameters
        mock_llm_provider.generate.assert_called_once()
        call_args = mock_llm_provider.generate.call_args
        
        assert call_args[1]['temperature'] == 0.3
        assert call_args[1]['max_tokens'] == 150
    
    def test_explain_features_detailed(self, mock_llm_provider, sample_features):
        """Test detailed feature explanation."""
        explainer = TimeSeriesExplainer(mock_llm_provider)
        
        explanation = explainer.explain_features(
            sample_features,
            "economic indicator", 
            detail_level="detailed"
        )
        
        assert isinstance(explanation, str)
        
        # Check that detailed analysis prompt was created
        call_args = mock_llm_provider.generate.call_args
        assert call_args[1]['max_tokens'] == 800
        assert "comprehensive analysis" in call_args[1]['prompt'].lower()
    
    def test_explain_features_with_context(self, mock_llm_provider, sample_features):
        """Test feature explanation with additional context."""
        explainer = TimeSeriesExplainer(mock_llm_provider)
        
        explanation = explainer.explain_features(
            sample_features,
            "sales data",
            context="This is quarterly sales data from 2020-2023",
            detail_level="medium"
        )
        
        assert isinstance(explanation, str)
        
        # Check that context was included in prompt
        call_args = mock_llm_provider.generate.call_args
        prompt = call_args[1]['prompt']
        assert "quarterly sales data" in prompt
    
    def test_generate_insights(self, mock_llm_provider, sample_features):
        """Test insight generation."""
        explainer = TimeSeriesExplainer(mock_llm_provider)
        
        insights = explainer.generate_insights(sample_features, "financial data")
        
        assert isinstance(insights, list)
        assert len(insights) > 0
        
        # Check for expected insight patterns
        insight_text = " ".join(insights)
        assert "trend" in insight_text.lower() or "seasonal" in insight_text.lower()
    
    def test_generate_insights_no_patterns(self, mock_llm_provider, no_pattern_features):
        """Test insight generation for series with no clear patterns."""
        explainer = TimeSeriesExplainer(mock_llm_provider)
        
        insights = explainer.generate_insights(no_pattern_features, "random data")
        
        # Should still generate some insights, even if fewer
        assert isinstance(insights, list)
        # May be empty or have few insights for random data
    
    def test_explain_specific_feature_trend(self, mock_llm_provider, sample_features):
        """Test specific trend explanation."""
        explainer = TimeSeriesExplainer(mock_llm_provider)
        
        explanation = explainer.explain_specific_feature(
            sample_features, 
            "trend",
            "stock prices"
        )
        
        assert isinstance(explanation, str)
        mock_llm_provider.generate.assert_called_once()
        
        # Check that trend-specific information was included
        call_args = mock_llm_provider.generate.call_args
        prompt = call_args[1]['prompt']
        assert "trend" in prompt.lower()
        assert str(sample_features.trend_strength) in prompt
    
    def test_explain_specific_feature_seasonality(self, mock_llm_provider, sample_features):
        """Test specific seasonality explanation."""
        explainer = TimeSeriesExplainer(mock_llm_provider)
        
        explanation = explainer.explain_specific_feature(
            sample_features,
            "seasonality", 
            "sales data"
        )
        
        assert isinstance(explanation, str)
        
        # Check seasonality-specific prompt
        call_args = mock_llm_provider.generate.call_args
        prompt = call_args[1]['prompt']
        assert "seasonal" in prompt.lower()
        assert str(sample_features.seasonal_period) in prompt
    
    def test_explain_specific_feature_volatility(self, mock_llm_provider, sample_features):
        """Test specific volatility explanation."""
        explainer = TimeSeriesExplainer(mock_llm_provider)
        
        explanation = explainer.explain_specific_feature(
            sample_features,
            "volatility",
            "market data"
        )
        
        assert isinstance(explanation, str)
        
        # Check volatility-specific prompt
        call_args = mock_llm_provider.generate.call_args
        prompt = call_args[1]['prompt']
        assert "volatility" in prompt.lower()
        assert str(sample_features.volatility_clustering) in prompt
    
    def test_explain_specific_feature_stationarity(self, mock_llm_provider, sample_features):
        """Test stationarity explanation."""
        explainer = TimeSeriesExplainer(mock_llm_provider)
        
        # Test non-stationary case
        explanation = explainer.explain_specific_feature(
            sample_features,
            "stationarity",
            "economic data"
        )
        
        assert isinstance(explanation, str)
        assert "non-stationary" in explanation
        assert str(sample_features.adf_pvalue) in explanation
    
    def test_explain_specific_feature_distribution(self, mock_llm_provider, sample_features):
        """Test distribution explanation."""
        explainer = TimeSeriesExplainer(mock_llm_provider)
        
        explanation = explainer.explain_specific_feature(
            sample_features,
            "distribution",
            "price data"
        )
        
        assert isinstance(explanation, str)
        assert "skew" in explanation.lower() or "symmetric" in explanation.lower()
        assert "tail" in explanation.lower() or "kurtosis" in explanation.lower()
    
    def test_explain_specific_feature_autocorrelation(self, mock_llm_provider, sample_features):
        """Test autocorrelation explanation."""
        explainer = TimeSeriesExplainer(mock_llm_provider)
        
        explanation = explainer.explain_specific_feature(
            sample_features,
            "autocorrelation",
            "time series"
        )
        
        assert isinstance(explanation, str)
        # Check that LLM was called (since we have significant lags)
        mock_llm_provider.generate.assert_called_once()
        
        # Check that the prompt contains autocorrelation-specific content
        call_args = mock_llm_provider.generate.call_args
        prompt = call_args[1]['prompt']
        assert "autocorrelation" in prompt.lower()
        assert "significant" in prompt.lower()
    
    def test_explain_specific_feature_complexity(self, mock_llm_provider, sample_features):
        """Test complexity explanation."""
        explainer = TimeSeriesExplainer(mock_llm_provider)
        
        explanation = explainer.explain_specific_feature(
            sample_features,
            "complexity",
            "sensor data"
        )
        
        assert isinstance(explanation, str)
        # Check that LLM was called
        mock_llm_provider.generate.assert_called_once()
        
        # Check that the prompt contains complexity-specific content
        call_args = mock_llm_provider.generate.call_args
        prompt = call_args[1]['prompt']
        assert "hurst" in prompt.lower() or "memory" in prompt.lower()
        assert "entropy" in prompt.lower()
    
    def test_explain_unknown_feature(self, mock_llm_provider, sample_features):
        """Test explanation of unknown feature."""
        explainer = TimeSeriesExplainer(mock_llm_provider)
        
        explanation = explainer.explain_specific_feature(
            sample_features,
            "unknown_feature",
            "data"
        )
        
        assert "Unknown feature" in explanation
        assert "available:" in explanation.lower()
    
    def test_llm_error_handling(self, sample_features):
        """Test handling of LLM errors."""
        # Create mock provider that returns error
        error_provider = Mock()
        error_response = Mock()
        error_response.error = "API rate limit exceeded"
        error_response.content = ""
        error_provider.generate.return_value = error_response
        
        explainer = TimeSeriesExplainer(error_provider)
        
        explanation = explainer.explain_features(
            sample_features,
            "test data"
        )
        
        assert "Unable to generate explanation" in explanation
        assert "API rate limit exceeded" in explanation
    
    
    def test_comprehensive_prompt_building(self, mock_llm_provider, sample_features):
        """Test comprehensive prompt building with all features."""
        explainer = TimeSeriesExplainer(mock_llm_provider)
        
        explainer.explain_features(
            sample_features,
            "financial time series",
            context="Daily stock prices from 2020-2023",
            detail_level="detailed"
        )
        
        call_args = mock_llm_provider.generate.call_args
        prompt = call_args[1]['prompt']
        
        # Check that various feature categories are included
        assert "basic_statistics" in prompt
        assert "trend_analysis" in prompt
        assert "seasonality" in prompt
        assert "volatility_profile" in prompt
        assert "stationarity_analysis" in prompt
        assert "memory_and_dependence" in prompt
        assert "complexity_measures" in prompt


if __name__ == "__main__":
    pytest.main([__file__])