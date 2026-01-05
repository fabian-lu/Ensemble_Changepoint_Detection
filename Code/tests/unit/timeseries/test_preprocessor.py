"""
Tests for TimeSeriesPreprocessor.
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch

from structural_break_analyzer.timeseries.preprocessor import TimeSeriesPreprocessor


class TestTimeSeriesPreprocessor:
    """Test TimeSeriesPreprocessor class."""
    
    def test_handle_missing_no_missing_values(self, preprocessed_array):
        """Test handling data with no missing values."""
        result = TimeSeriesPreprocessor.handle_missing(preprocessed_array, method='interpolate')
        
        np.testing.assert_array_equal(result, preprocessed_array)
    
    def test_handle_missing_interpolate(self):
        """Test missing value handling with interpolation."""
        data = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
        
        result = TimeSeriesPreprocessor.handle_missing(data, method='interpolate')
        
        assert not np.any(np.isnan(result))
        assert result[2] == 3.0  # Should interpolate to 3.0
        np.testing.assert_array_equal(result[[0, 1, 3, 4]], data[[0, 1, 3, 4]])
    
    def test_handle_missing_forward_fill(self):
        """Test missing value handling with forward fill."""
        data = np.array([1.0, 2.0, np.nan, np.nan, 5.0])
        
        result = TimeSeriesPreprocessor.handle_missing(data, method='forward_fill')
        
        assert not np.any(np.isnan(result))
        # Should forward fill with 2.0
        expected = np.array([1.0, 2.0, 2.0, 2.0, 5.0])
        np.testing.assert_array_equal(result, expected)
    
    def test_handle_missing_backward_fill(self):
        """Test missing value handling with backward fill."""
        data = np.array([1.0, np.nan, np.nan, 4.0, 5.0])
        
        result = TimeSeriesPreprocessor.handle_missing(data, method='backward_fill')
        
        assert not np.any(np.isnan(result))
        # Should backward fill with 4.0
        expected = np.array([1.0, 4.0, 4.0, 4.0, 5.0])
        np.testing.assert_array_equal(result, expected)
    
    def test_handle_missing_drop(self):
        """Test missing value handling with drop method."""
        data = np.array([1.0, 2.0, np.nan, 4.0, np.nan, 6.0])
        
        result = TimeSeriesPreprocessor.handle_missing(data, method='drop')
        
        assert not np.any(np.isnan(result))
        expected = np.array([1.0, 2.0, 4.0, 6.0])
        np.testing.assert_array_equal(result, expected)
    
    def test_handle_missing_multiple_consecutive_nans(self):
        """Test handling multiple consecutive NaN values."""
        data = np.array([1.0, np.nan, np.nan, np.nan, 5.0])
        
        result = TimeSeriesPreprocessor.handle_missing(data, method='interpolate')
        
        assert not np.any(np.isnan(result))
        # Should interpolate linearly: 1, 2, 3, 4, 5
        expected = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        np.testing.assert_array_equal(result, expected)
    
    def test_remove_outliers_zscore(self, array_with_outliers):
        """Test outlier removal using z-score method."""
        cleaned, mask = TimeSeriesPreprocessor.remove_outliers(
            array_with_outliers, 
            method='zscore', 
            threshold=2.0
        )
        
        assert len(cleaned) == len(array_with_outliers)
        assert len(mask) == len(array_with_outliers)
        assert isinstance(mask, np.ndarray)
        assert mask.dtype == bool
        
        # Should identify some outliers
        n_outliers = (~mask).sum()
        assert n_outliers > 0  # We know there are outliers in the fixture
    
    def test_remove_outliers_iqr(self, array_with_outliers):
        """Test outlier removal using IQR method."""
        cleaned, mask = TimeSeriesPreprocessor.remove_outliers(
            array_with_outliers,
            method='iqr',
            threshold=1.5
        )
        
        assert len(cleaned) == len(array_with_outliers)
        assert len(mask) == len(array_with_outliers)
        
        # Check that outliers were interpolated, not removed
        assert not np.any(np.isnan(cleaned))
    
    def test_remove_outliers_unknown_method(self, preprocessed_array):
        """Test outlier removal with unknown method."""
        cleaned, mask = TimeSeriesPreprocessor.remove_outliers(
            preprocessed_array,
            method='unknown_method'
        )
        
        # Should return original data with all True mask
        np.testing.assert_array_equal(cleaned, preprocessed_array)
        assert np.all(mask)
    
    def test_remove_outliers_no_outliers(self, preprocessed_array):
        """Test outlier removal when no outliers exist."""
        cleaned, mask = TimeSeriesPreprocessor.remove_outliers(
            preprocessed_array,
            method='zscore',
            threshold=10.0  # Very high threshold
        )
        
        # Should find no outliers
        assert np.all(mask)
        np.testing.assert_array_equal(cleaned, preprocessed_array)
    
    def test_detrend_linear(self, array_with_trend):
        """Test linear detrending."""
        detrended, trend = TimeSeriesPreprocessor.detrend(array_with_trend, method='linear')
        
        assert len(detrended) == len(array_with_trend)
        assert len(trend) == len(array_with_trend)
        
        # Mean of detrended data should be close to zero
        assert abs(np.mean(detrended)) < 0.1
        
        # Original data should equal detrended + trend
        np.testing.assert_array_almost_equal(array_with_trend, detrended + trend)
    
    def test_detrend_polynomial(self, array_with_trend):
        """Test polynomial detrending."""
        detrended, trend = TimeSeriesPreprocessor.detrend(array_with_trend, method='polynomial')
        
        assert len(detrended) == len(array_with_trend)
        assert len(trend) == len(array_with_trend)
        
        # Original data should equal detrended + trend
        np.testing.assert_array_almost_equal(array_with_trend, detrended + trend)
    
    def test_detrend_hp_filter(self, array_with_trend):
        """Test HP filter detrending."""
        detrended, trend = TimeSeriesPreprocessor.detrend(array_with_trend, method='hp_filter')
        
        assert len(detrended) == len(array_with_trend)
        assert len(trend) == len(array_with_trend)
        
        # Should smooth out the trend
        assert np.var(trend) > 0  # Trend should capture some variation
    
    def test_detrend_difference(self, array_with_trend):
        """Test differencing detrending."""
        detrended, trend = TimeSeriesPreprocessor.detrend(array_with_trend, method='difference')
        
        assert len(detrended) == len(array_with_trend)
        assert len(trend) == len(array_with_trend)
        
        # Trend should be all zeros for differencing
        np.testing.assert_array_equal(trend, np.zeros_like(trend))
        
        # First element should be zero (diff with prepend=data[0] makes first diff = 0)
        assert detrended[0] == 0
    
    def test_detrend_unknown_method(self, preprocessed_array):
        """Test detrending with unknown method."""
        detrended, trend = TimeSeriesPreprocessor.detrend(preprocessed_array, method='unknown')
        
        # Should return original data
        np.testing.assert_array_equal(detrended, preprocessed_array)
        np.testing.assert_array_equal(trend, np.zeros_like(preprocessed_array))
    
    def test_normalize_standard(self, preprocessed_array):
        """Test standard normalization."""
        normalized, params = TimeSeriesPreprocessor.normalize(preprocessed_array, method='standard')
        
        assert len(normalized) == len(preprocessed_array)
        assert 'mean' in params
        assert 'std' in params
        
        # Normalized data should have approximately zero mean and unit variance
        assert abs(np.mean(normalized)) < 1e-6
        assert abs(np.std(normalized) - 1.0) < 1e-6
    
    def test_normalize_minmax(self, preprocessed_array):
        """Test min-max normalization."""
        normalized, params = TimeSeriesPreprocessor.normalize(preprocessed_array, method='minmax')
        
        assert len(normalized) == len(preprocessed_array)
        assert 'min' in params
        assert 'max' in params
        
        # Normalized data should be in [0, 1] range
        assert np.min(normalized) >= 0
        assert np.max(normalized) <= 1
        assert abs(np.min(normalized) - 0.0) < 1e-6
        assert abs(np.max(normalized) - 1.0) < 1e-6
    
    def test_normalize_robust(self, array_with_outliers):
        """Test robust normalization."""
        normalized, params = TimeSeriesPreprocessor.normalize(array_with_outliers, method='robust')
        
        assert len(normalized) == len(array_with_outliers)
        assert 'median' in params
        assert 'mad' in params
        
        # Median of normalized data should be close to zero
        assert abs(np.median(normalized)) < 0.1
    
    def test_normalize_unknown_method(self, preprocessed_array):
        """Test normalization with unknown method."""
        normalized, params = TimeSeriesPreprocessor.normalize(preprocessed_array, method='unknown')
        
        # Should return original data
        np.testing.assert_array_equal(normalized, preprocessed_array)
        assert params == {}
    
    def test_normalize_constant_data(self):
        """Test normalization with constant data."""
        data = np.ones(100)
        
        # Standard normalization should handle zero variance
        normalized, params = TimeSeriesPreprocessor.normalize(data, method='standard')
        assert not np.any(np.isnan(normalized))
        assert not np.any(np.isinf(normalized))
        
        # Min-max normalization should handle zero range
        normalized, params = TimeSeriesPreprocessor.normalize(data, method='minmax')
        assert not np.any(np.isnan(normalized))
        assert not np.any(np.isinf(normalized))
    
    @patch('structural_break_analyzer.timeseries.preprocessor.adfuller')
    @patch('structural_break_analyzer.timeseries.preprocessor.kpss')
    def test_test_stationarity(self, mock_kpss, mock_adfuller, preprocessed_array):
        """Test stationarity testing."""
        # Mock the test results
        mock_adfuller.return_value = (-3.5, 0.01, 1, 98, {}, 0.0)  # Stationary by ADF
        mock_kpss.return_value = (0.3, 0.1, 3, {})  # Stationary by KPSS
        
        result = TimeSeriesPreprocessor.test_stationarity(preprocessed_array)
        
        assert 'adf_statistic' in result
        assert 'adf_pvalue' in result
        assert 'adf_is_stationary' in result
        assert 'kpss_statistic' in result
        assert 'kpss_pvalue' in result
        assert 'kpss_is_stationary' in result
        assert 'is_stationary' in result
        
        # Both tests indicate stationarity
        assert result['adf_is_stationary'] is True
        assert result['kpss_is_stationary'] is True
        assert result['is_stationary'] is True
    
    @patch('structural_break_analyzer.timeseries.preprocessor.adfuller')
    @patch('structural_break_analyzer.timeseries.preprocessor.kpss')
    def test_test_stationarity_nonstationary(self, mock_kpss, mock_adfuller, preprocessed_array):
        """Test stationarity testing with non-stationary data."""
        # Mock non-stationary results
        mock_adfuller.return_value = (-1.0, 0.7, 1, 98, {}, 0.0)  # Non-stationary by ADF
        mock_kpss.return_value = (2.0, 0.01, 3, {})  # Non-stationary by KPSS
        
        result = TimeSeriesPreprocessor.test_stationarity(preprocessed_array)
        
        assert result['adf_is_stationary'] is False
        assert result['kpss_is_stationary'] is False
        assert result['is_stationary'] is False
    
    def test_make_stationary_already_stationary(self):
        """Test make_stationary on already stationary data."""
        # Create stationary data (white noise)
        np.random.seed(42)
        data = np.random.normal(0, 1, 100)
        
        with patch.object(TimeSeriesPreprocessor, 'test_stationarity', 
                         return_value={'is_stationary': True}):
            stationary_data, diff_order = TimeSeriesPreprocessor.make_stationary(data)
            
            np.testing.assert_array_equal(stationary_data, data)
            assert diff_order == 0
    
    def test_make_stationary_needs_differencing(self, nonstationary_time_series):
        """Test make_stationary on non-stationary data."""
        data = nonstationary_time_series['value'].values
        
        # Mock stationarity tests to simulate needing one difference
        def mock_stationarity_side_effect(test_data):
            if len(test_data) == len(data):
                return {'is_stationary': False}  # Original is non-stationary
            else:
                return {'is_stationary': True}   # Differenced is stationary
        
        with patch.object(TimeSeriesPreprocessor, 'test_stationarity', 
                         side_effect=mock_stationarity_side_effect):
            stationary_data, diff_order = TimeSeriesPreprocessor.make_stationary(data, max_diff=1)
            
            assert diff_order == 1
            assert len(stationary_data) == len(data) - 1  # One less after differencing
    
    def test_make_stationary_max_diff_reached(self):
        """Test make_stationary when max differencing order is reached."""
        data = np.cumsum(np.random.normal(0, 1, 100))  # Non-stationary
        
        with patch.object(TimeSeriesPreprocessor, 'test_stationarity', 
                         return_value={'is_stationary': False}):
            stationary_data, diff_order = TimeSeriesPreprocessor.make_stationary(data, max_diff=2)
            
            assert diff_order == 2  # Should reach max_diff
            assert len(stationary_data) == len(data) - 2  # Two differences
    
    def test_integration_preprocessing_pipeline(self, time_series_with_missing_values):
        """Test integration of multiple preprocessing steps."""
        data = time_series_with_missing_values['value'].values
        
        # Step 1: Handle missing values
        data = TimeSeriesPreprocessor.handle_missing(data, method='interpolate')
        assert not np.any(np.isnan(data))
        
        # Step 2: Remove outliers
        data, outlier_mask = TimeSeriesPreprocessor.remove_outliers(data, method='zscore')
        assert not np.any(np.isnan(data))
        
        # Step 3: Detrend
        data, trend = TimeSeriesPreprocessor.detrend(data, method='linear')
        assert len(data) == len(trend)
        
        # Step 4: Normalize
        data, norm_params = TimeSeriesPreprocessor.normalize(data, method='standard')
        assert abs(np.mean(data)) < 1e-6
        assert abs(np.std(data) - 1.0) < 1e-6
    
    def test_edge_case_single_value_array(self):
        """Test preprocessing with single value array."""
        data = np.array([5.0])
        
        # Should handle single values gracefully
        result = TimeSeriesPreprocessor.handle_missing(data)
        np.testing.assert_array_equal(result, data)
        
        cleaned, mask = TimeSeriesPreprocessor.remove_outliers(data)
        assert len(cleaned) == 1
        assert mask[0] == True  # Use == instead of is for numpy bool
        
        normalized, params = TimeSeriesPreprocessor.normalize(data, method='standard')
        assert not np.any(np.isnan(normalized))
    
    def test_edge_case_empty_array(self):
        """Test preprocessing with empty array."""
        data = np.array([])
        
        result = TimeSeriesPreprocessor.handle_missing(data)
        assert len(result) == 0
        
        cleaned, mask = TimeSeriesPreprocessor.remove_outliers(data)
        assert len(cleaned) == 0
        assert len(mask) == 0
    
    def test_edge_case_all_nan_array(self):
        """Test preprocessing with all NaN array."""
        data = np.array([np.nan, np.nan, np.nan])
        
        # Interpolation should struggle with all NaN
        result = TimeSeriesPreprocessor.handle_missing(data, method='interpolate')
        # May still contain NaN if no valid values exist
        
        # Drop method should return empty array
        result = TimeSeriesPreprocessor.handle_missing(data, method='drop')
        assert len(result) == 0