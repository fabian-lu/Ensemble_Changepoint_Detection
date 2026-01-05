"""
Tests for the new Multi-Criteria Decision Matrix auto-select functionality.

This module tests the enhanced auto-selection system that analyzes data
characteristics and selects the most suitable detection method.
"""

import pytest
import numpy as np
import pandas as pd
from structural_break_analyzer.analyzer import StructuralBreakAnalyzer


class TestMultiCriteriaAutoSelect:
    """Test suite for the new auto-select functionality."""
    
    @pytest.fixture
    def analyzer(self):
        """Create analyzer instance."""
        return StructuralBreakAnalyzer()
    
    @pytest.fixture
    def small_clean_data(self):
        """Small dataset with clean break - should favor CUSUM."""
        data_before = np.ones(15) * 5.0
        data_after = np.ones(15) * 8.0
        values = np.concatenate([data_before, data_after])
        dates = pd.date_range('2020-01-01', periods=len(values), freq='D')
        return pd.DataFrame({'date': dates, 'value': values})
    
    @pytest.fixture
    def trending_data(self):
        """Trending data - should favor Prophet."""
        trend = np.linspace(0, 10, 100)
        noise = np.random.normal(0, 0.5, 100) 
        values = trend + noise
        dates = pd.date_range('2020-01-01', periods=len(values), freq='D')
        return pd.DataFrame({'date': dates, 'value': values})
    
    @pytest.fixture
    def large_noisy_data(self):
        """Large noisy dataset - should favor robust methods like PELT."""
        np.random.seed(42)
        noise_data = np.random.normal(10, 2, 500)
        noise_data[250:] += 5  # Add break
        dates = pd.date_range('2020-01-01', periods=len(noise_data), freq='D')
        return pd.DataFrame({'date': dates, 'value': noise_data})
    
    @pytest.fixture
    def medium_clean_data(self):
        """Medium-size clean data - should favor statistical methods.""" 
        np.random.seed(42)
        data_before = np.random.normal(10, 0.2, 75)  # Low noise
        data_after = np.random.normal(13, 0.2, 75)
        values = np.concatenate([data_before, data_after])
        dates = pd.date_range('2020-01-01', periods=len(values), freq='D')
        return pd.DataFrame({'date': dates, 'value': values})

    def test_data_characteristics_analysis(self, analyzer, small_clean_data):
        """Test that data characteristics are properly analyzed.""" 
        values = small_clean_data['value'].dropna().values
        chars = analyzer._analyze_data_characteristics(values)
        
        # Should have all expected characteristics
        expected_keys = ['n_obs', 'noise_level', 'trend_strength', 'seasonality', 
                        'stationarity', 'outlier_ratio']
        
        for key in expected_keys:
            assert key in chars, f"Missing characteristic: {key}"
            assert isinstance(chars[key], (int, float)), f"{key} should be numeric"
        
        # Values should be reasonable
        assert chars['n_obs'] == 30, f"Expected 30 observations, got {chars['n_obs']}"
        assert 0 <= chars['noise_level'] <= 10, f"Noise level unreasonable: {chars['noise_level']}"
        assert 0 <= chars['trend_strength'] <= 1, f"Trend strength should be [0,1]: {chars['trend_strength']}"
        assert 0 <= chars['seasonality'] <= 1, f"Seasonality should be [0,1]: {chars['seasonality']}"
        assert 0 <= chars['stationarity'] <= 1, f"Stationarity p-value should be [0,1]: {chars['stationarity']}"
        assert 0 <= chars['outlier_ratio'] <= 1, f"Outlier ratio should be [0,1]: {chars['outlier_ratio']}"

    def test_method_scoring_functions(self, analyzer):
        """Test that method scoring functions work properly."""
        # Test sample size scoring
        score_small = analyzer._sample_size_score('cusum', 25)
        score_large = analyzer._sample_size_score('cusum', 500) 
        assert isinstance(score_small, float)
        assert isinstance(score_large, float)
        assert 0 <= score_small <= 1
        assert 0 <= score_large <= 1
        
        # CUSUM should score well for small samples
        assert score_small > 0.5, "CUSUM should score well for small samples"
        
        # Test noise tolerance scoring
        score_clean = analyzer._noise_tolerance_score('bai_perron', 0.1)  # Clean
        score_noisy = analyzer._noise_tolerance_score('bai_perron', 0.8)  # Noisy
        
        # Bai-Perron should prefer clean data
        assert score_clean > score_noisy, "Bai-Perron should prefer clean data"
        
        # Test trend handling
        score_no_trend = analyzer._trend_handling_score('prophet', 0.1)
        score_strong_trend = analyzer._trend_handling_score('prophet', 0.9)
        
        # Prophet should handle trends better
        assert score_strong_trend > score_no_trend, "Prophet should handle trends better"

    def test_auto_select_small_data_favors_cusum(self, analyzer, small_clean_data):
        """Test that auto-select chooses CUSUM for small clean data."""
        result = analyzer.detect(small_clean_data, method='auto')
        
        # Should select a method suitable for small data
        selected_method = result.method
        
        # CUSUM is ideal for small samples
        assert 'CUSUM' in selected_method or 'cusum' in selected_method.lower(), \
            f"Expected CUSUM for small data, got {selected_method}"
        
        # Should successfully detect break
        assert result.n_breaks >= 1, "Auto-selected method should find the obvious break"

    def test_auto_select_trending_data_favors_prophet(self, analyzer, trending_data):
        """Test that auto-select chooses Prophet for trending data."""
        result = analyzer.detect(trending_data, method='auto')
        
        selected_method = result.method
        
        # Should select Prophet for trending data
        assert 'Prophet' in selected_method, \
            f"Expected Prophet for trending data, got {selected_method}"

    def test_auto_select_large_data_favors_efficient_methods(self, analyzer, large_noisy_data):
        """Test that auto-select chooses efficient methods for large noisy data."""
        result = analyzer.detect(large_noisy_data, method='auto')
        
        selected_method = result.method
        
        # Should select an efficient method suitable for large/noisy data
        efficient_methods = ['Pelt', 'PELT', 'Prophet', 'Binary', 'WildBinary']
        method_is_efficient = any(eff in selected_method for eff in efficient_methods)
        
        assert method_is_efficient, \
            f"Expected efficient method for large noisy data, got {selected_method}"

    def test_auto_select_covers_all_methods(self, analyzer):
        """Test that different data types can select different methods."""
        # Create diverse datasets to trigger different method selections
        datasets = []
        
        # Small data
        small_data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=25), 
            'value': np.concatenate([np.ones(12)*5, np.ones(13)*8])
        })
        datasets.append(('small', small_data))
        
        # Trending data
        trend_data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=150),
            'value': np.linspace(0, 20, 150) + np.random.normal(0, 0.5, 150)
        })
        datasets.append(('trending', trend_data))
        
        # Large data
        large_data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=800),
            'value': np.random.normal(10, 1, 800)
        })
        datasets.append(('large', large_data))
        
        selected_methods = []
        
        for data_type, data in datasets:
            try:
                result = analyzer.detect(data, method='auto')
                selected_methods.append(result.method)
            except Exception as e:
                # Some methods might fail, but auto-select should still work
                pytest.fail(f"Auto-select failed for {data_type} data: {e}")
        
        # Should select different methods for different data types
        unique_methods = set(selected_methods)
        assert len(unique_methods) >= 2, \
            f"Auto-select should choose different methods, got: {selected_methods}"

    def test_auto_select_detector_instance_creation(self, analyzer):
        """Test that _create_detector_instance works for all methods."""
        test_params = {}
        
        all_methods = ['bai_perron', 'cusum', 'chow_test', 'zivot_andrews',
                      'pelt', 'binary_segmentation', 'dynamic_programming', 
                      'mosum', 'wild_binary_segmentation', 'prophet']
        
        for method in all_methods:
            try:
                detector = analyzer._create_detector_instance(method, test_params)
                assert detector is not None, f"Failed to create {method} detector"
                assert hasattr(detector, 'detect'), f"{method} detector missing detect method"
            except ImportError as e:
                # Some methods might have missing dependencies
                pytest.skip(f"Skipping {method} due to missing dependency: {e}")
            except Exception as e:
                pytest.fail(f"Failed to create {method} detector: {e}")

    def test_auto_select_integration(self, analyzer, medium_clean_data):
        """Integration test for complete auto-select pipeline."""
        result = analyzer.detect(medium_clean_data, method='auto')
        
        # Should successfully complete detection
        assert result is not None, "Auto-select should return a result"
        assert hasattr(result, 'method'), "Result should have method attribute"
        assert hasattr(result, 'n_breaks'), "Result should have n_breaks attribute"
        assert hasattr(result, 'breaks'), "Result should have breaks attribute"
        
        # Method should be one of our known methods
        known_methods = ['BaiPerron', 'CUSUM', 'ChowTest', 'ZivotAndrews', 
                        'Pelt', 'BinarySegmentation', 'DynamicProgramming',
                        'MOSUM', 'WildBinarySegmentation', 'Prophet']
        
        method_recognized = any(known in result.method for known in known_methods)
        assert method_recognized, f"Unknown method selected: {result.method}"

    def test_scoring_consistency(self, analyzer):
        """Test that scoring functions return consistent results."""
        # Test with same inputs multiple times
        n_obs = 100
        noise_level = 0.3
        
        scores1 = analyzer._sample_size_score('pelt', n_obs)
        scores2 = analyzer._sample_size_score('pelt', n_obs)
        assert scores1 == scores2, "Scoring should be deterministic"
        
        noise_scores1 = analyzer._noise_tolerance_score('pelt', noise_level)
        noise_scores2 = analyzer._noise_tolerance_score('pelt', noise_level)  
        assert noise_scores1 == noise_scores2, "Noise scoring should be deterministic"

    def test_auto_select_error_handling(self, analyzer):
        """Test auto-select error handling for edge cases."""
        # Too little data
        tiny_data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=5),
            'value': [1, 2, 3, 4, 5]
        })
        
        with pytest.raises(ValueError, match="Time series too short"):
            analyzer.detect(tiny_data, method='auto')
        
        # All NaN data
        nan_data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=50),
            'value': [np.nan] * 50
        })
        
        with pytest.raises(ValueError):
            analyzer.detect(nan_data, method='auto')