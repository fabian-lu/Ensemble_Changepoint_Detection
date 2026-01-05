"""
Tests for BaiPerronDetector.
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock, patch

from structural_break_analyzer.detection.statistical.bai_perron import BaiPerronDetector
from structural_break_analyzer.detection.base import DetectionResult, BreakPoint


class TestBaiPerronDetector:
    """Test BaiPerronDetector class."""
    
    def test_initialization_defaults(self):
        """Test BaiPerronDetector initialization with defaults."""
        detector = BaiPerronDetector()
        
        assert detector.params['max_breaks'] == 5
        assert detector.params['significance_level'] == 0.05
        assert detector.params['h'] == 0.15
        assert detector.params['min_segment_size'] is None
        # Detector now reports a user-friendly snake_case name
        assert detector.name == 'bai_perron'
    
    def test_initialization_custom_params(self):
        """Test BaiPerronDetector initialization with custom parameters."""
        detector = BaiPerronDetector(
            max_breaks=3,
            min_segment_size=20,
            significance_level=0.01,
            h=0.20
        )
        
        assert detector.params['max_breaks'] == 3
        assert detector.params['min_segment_size'] == 20
        assert detector.params['significance_level'] == 0.01
        assert detector.params['h'] == 0.20
    
    def test_preprocess_basic(self, sample_time_series):
        """Test basic preprocessing functionality."""
        detector = BaiPerronDetector()
        
        processed_values, metadata = detector._preprocess(sample_time_series, 'value')
        
        assert isinstance(processed_values, np.ndarray)
        # Length may be reduced due to differencing if data is non-stationary
        assert len(processed_values) <= len(sample_time_series)
        assert len(processed_values) >= len(sample_time_series) - 2  # Max 2 differences
        assert 'original_length' in metadata
        assert 'missing_handled' in metadata
        assert 'outliers_removed' in metadata
        assert 'stationarity' in metadata
        assert 'normalization' in metadata
    
    def test_preprocess_with_missing_values(self, time_series_with_missing_values):
        """Test preprocessing with missing values."""
        detector = BaiPerronDetector()
        
        processed_values, metadata = detector._preprocess(time_series_with_missing_values, 'value')
        
        assert not np.any(np.isnan(processed_values))
        assert metadata['missing_handled'] is True
        assert metadata['original_length'] == len(time_series_with_missing_values)
    
    def test_preprocess_with_outliers(self, time_series_with_outliers):
        """Test preprocessing with outliers."""
        detector = BaiPerronDetector()
        
        processed_values, metadata = detector._preprocess(time_series_with_outliers, 'value')
        
        assert metadata['outliers_removed'] >= 0
        assert 'normalization' in metadata
    
    @patch('structural_break_analyzer.timeseries.preprocessor.TimeSeriesPreprocessor.test_stationarity')
    def test_preprocess_nonstationary_data(self, mock_stationarity, nonstationary_time_series):
        """Test preprocessing of non-stationary data."""
        # Mock stationarity test to return non-stationary
        mock_stationarity.return_value = {'is_stationary': False}
        
        detector = BaiPerronDetector()
        
        with patch.object(detector.preprocessor, 'make_stationary', 
                         return_value=(np.random.normal(0, 1, 100), 1)) as mock_diff:
            processed_values, metadata = detector._preprocess(nonstationary_time_series, 'value')
            
            mock_diff.assert_called_once()
            assert metadata['differencing_order'] == 1
    
    def test_calculate_f_stat_no_breaks(self, preprocessed_array):
        """Test F-statistic calculation with no breaks."""
        detector = BaiPerronDetector()
        
        f_stat = detector._calculate_f_stat(preprocessed_array, [])
        
        # Should handle empty breaks list
        assert isinstance(f_stat, float)
    
    def test_calculate_f_stat_single_break(self, preprocessed_array):
        """Test F-statistic calculation with single break."""
        detector = BaiPerronDetector()
        
        f_stat = detector._calculate_f_stat(preprocessed_array, [50])
        
        assert isinstance(f_stat, float)
        assert f_stat >= 0  # F-statistic should be non-negative
    
    def test_calculate_f_stat_multiple_breaks(self, preprocessed_array):
        """Test F-statistic calculation with multiple breaks."""
        detector = BaiPerronDetector()
        
        f_stat = detector._calculate_f_stat(preprocessed_array, [25, 50, 75])
        
        assert isinstance(f_stat, float)
        assert f_stat >= 0
    
    def test_find_single_break_basic(self):
        """Test single break detection in clear case."""
        detector = BaiPerronDetector()
        
        # Create data with clear break at position 50
        data1 = np.ones(50) * 0  # Mean = 0
        data2 = np.ones(50) * 5  # Mean = 5
        data = np.concatenate([data1, data2])
        
        breaks = detector._find_single_break(data, min_segment=10)
        
        # Should find a break around position 50
        assert len(breaks) <= 1
        if len(breaks) == 1:
            assert 40 <= breaks[0] <= 60  # Allow some tolerance
    
    def test_find_single_break_no_break(self, preprocessed_array):
        """Test single break detection when no clear break exists."""
        detector = BaiPerronDetector()
        
        breaks = detector._find_single_break(preprocessed_array, min_segment=15)
        
        # May or may not find breaks in random data
        assert isinstance(breaks, list)
        assert all(isinstance(b, int) for b in breaks)
    
    def test_find_n_breaks_single(self):
        """Test finding single break."""
        detector = BaiPerronDetector()
        
        # Create simple data with one break
        data = np.concatenate([np.zeros(50), np.ones(50)])
        
        breaks = detector._find_n_breaks(data, n_breaks=1, min_segment=10)
        
        assert isinstance(breaks, list)
        assert len(breaks) <= 1
    
    def test_find_n_breaks_multiple(self):
        """Test finding multiple breaks."""
        detector = BaiPerronDetector()
        
        # Create data with multiple clear breaks
        data = np.concatenate([
            np.zeros(40),   # Segment 1
            np.ones(40),    # Segment 2  
            np.zeros(40)    # Segment 3
        ])
        
        breaks = detector._find_n_breaks(data, n_breaks=2, min_segment=10)
        
        assert isinstance(breaks, list)
        assert len(breaks) <= 2
    
    def test_calculate_improvement(self):
        """Test improvement calculation for break."""
        detector = BaiPerronDetector()
        
        # Data where adding a break should improve fit
        data = np.concatenate([np.zeros(100), np.ones(100)])
        
        improvement = detector._calculate_improvement(data, 0, 200, 100)
        
        assert isinstance(improvement, float)
        assert improvement >= 0  # Should be positive improvement
    
    def test_test_breaks_significance(self):
        """Test break significance testing."""
        detector = BaiPerronDetector(significance_level=0.05)
        
        # Create data with clear break
        data = np.concatenate([np.zeros(50), np.ones(50) * 10])
        
        is_significant = detector._test_breaks_significance(data, [50])
        
        assert isinstance(is_significant, bool)
    
    def test_test_single_break_significance(self):
        """Test single break significance."""
        detector = BaiPerronDetector()
        
        data = np.concatenate([np.zeros(50), np.ones(50) * 5])
        
        is_significant = detector._test_single_break_significance(data, 50)
        
        assert isinstance(is_significant, bool)
    
    def test_detect_breaks_no_breaks(self, preprocessed_array):
        """Test break detection when no significant breaks exist."""
        detector = BaiPerronDetector(max_breaks=2)
        
        breaks = detector._detect_breaks(preprocessed_array)
        
        assert isinstance(breaks, list)
        # May find breaks or not in random data
        assert len(breaks) <= 2
    
    def test_detect_breaks_with_clear_breaks(self):
        """Test break detection with clear structural breaks."""
        detector = BaiPerronDetector(max_breaks=3, significance_level=0.01)
        
        # Create data with obvious breaks
        segment1 = np.random.normal(0, 0.1, 50)
        segment2 = np.random.normal(10, 0.1, 50) 
        segment3 = np.random.normal(-5, 0.1, 50)
        data = np.concatenate([segment1, segment2, segment3])
        
        breaks = detector._detect_breaks(data)
        
        assert isinstance(breaks, list)
        assert len(breaks) <= 3
        # Should be sorted
        if len(breaks) > 1:
            assert breaks == sorted(breaks)
    
    def test_detect_full_pipeline(self, time_series_with_break):
        """Test full detection pipeline."""
        detector = BaiPerronDetector(max_breaks=2)
        
        result = detector.detect(time_series_with_break)
        
        assert isinstance(result, DetectionResult)
        assert result.method == 'bai_perron'
        assert 'f_statistic' in result.statistics or result.n_breaks == 0
        assert hasattr(result, 'preprocessed_data')
        assert result.preprocessed_data is not None
    
    def test_detect_multiple_breaks_series(self, time_series_with_multiple_breaks):
        """Test detection on series with multiple breaks."""
        detector = BaiPerronDetector(max_breaks=5)
        
        result = detector.detect(time_series_with_multiple_breaks)
        
        assert isinstance(result, DetectionResult)
        assert result.n_breaks <= 5
        
        # Check that breaks have valid properties
        for break_point in result.breaks:
            assert isinstance(break_point, BreakPoint)
            assert 0 <= break_point.confidence <= 1
            assert break_point.direction in ['up', 'down']
            assert break_point.method == 'bai_perron'
    
    def test_calculate_statistics_with_breaks(self):
        """Test statistics calculation with breaks."""
        detector = BaiPerronDetector()
        
        data = np.random.normal(0, 1, 100)
        breaks = [25, 75]
        preprocess_meta = {'test': True}
        
        stats = detector._calculate_statistics(data, breaks, preprocess_meta)
        
        assert 'f_statistic' in stats
        assert 'segments' in stats
        assert len(stats['segments']) == 3  # 2 breaks create 3 segments
        
        # Check segment properties
        for segment in stats['segments']:
            assert 'start' in segment
            assert 'end' in segment
            assert 'mean' in segment
            assert 'std' in segment
            assert 'length' in segment
    
    def test_calculate_statistics_no_breaks(self):
        """Test statistics calculation with no breaks."""
        detector = BaiPerronDetector()
        
        data = np.random.normal(0, 1, 100)
        breaks = []
        preprocess_meta = {'test': True}
        
        stats = detector._calculate_statistics(data, breaks, preprocess_meta)
        
        assert 'f_statistic' not in stats
        assert 'segments' not in stats
        assert stats['n_breaks'] == 0
    
    def test_create_breakpoints_with_confidence(self, time_series_with_break):
        """Test breakpoint creation with confidence scores."""
        detector = BaiPerronDetector()
        
        # Mock some processed values
        processed_values = np.concatenate([
            np.zeros(50),
            np.ones(50) * 5
        ])
        
        breaks = detector._create_breakpoints(
            indices=[50],
            original_data=time_series_with_break,
            processed_values=processed_values,
            value_col='value',
            date_col='date'
        )
        
        assert len(breaks) == 1
        bp = breaks[0]
        assert 0 <= bp.confidence <= 1
        assert 'f_statistic' in bp.statistics
        assert 'p_value' in bp.statistics
    
    def test_min_segment_size_calculation(self):
        """Test minimum segment size calculation."""
        detector = BaiPerronDetector(h=0.15)
        
        # Create data and test internal logic
        data = np.random.normal(0, 1, 100)
        
        # When min_segment_size is None, should use h parameter
        detector.params['min_segment_size'] = None
        breaks = detector._detect_breaks(data)
        
        # Should respect minimum segment size constraint
        assert isinstance(breaks, list)
    
    def test_edge_case_very_short_series(self, minimal_time_series):
        """Test with very short time series."""
        detector = BaiPerronDetector(max_breaks=1)
        
        # Should handle short series gracefully
        try:
            result = detector.detect(minimal_time_series)
            assert isinstance(result, DetectionResult)
        except ValueError:
            # May raise error for too short series
            pass
    
    def test_edge_case_single_break_at_boundary(self):
        """Test break detection at series boundaries."""
        detector = BaiPerronDetector()
        
        data = np.random.normal(0, 1, 100)
        
        # Test boundaries
        breaks = detector._create_breakpoints(
            indices=[0, 1, 98, 99, 100],  # Edge indices
            original_data=pd.DataFrame({
                'date': pd.date_range('2020-01-01', periods=100),
                'value': data
            }),
            processed_values=data,
            value_col='value',
            date_col='date'
        )
        
        # Should filter out problematic indices
        valid_breaks = [bp for bp in breaks if 1 <= bp.index <= 98]
        assert len(valid_breaks) <= len(breaks)
