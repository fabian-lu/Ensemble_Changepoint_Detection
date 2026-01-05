import pytest
import numpy as np
import pandas as pd
from structural_break_analyzer.detection.statistical.chow_test import ChowTestDetector


class TestChowTestDetector:
    """Test suite for Chow Test detector."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data with structural break."""
        np.random.seed(42)
        n = 100
        
        # Create data with different relationships before/after break
        x1 = np.arange(50)
        y1 = 2 * x1 + np.random.normal(0, 1, 50)  # Slope = 2
        
        x2 = np.arange(50, 100)
        y2 = 0.5 * x2 + 20 + np.random.normal(0, 1, 50)  # Slope = 0.5, different intercept
        
        data = np.concatenate([y1, y2])
        dates = pd.date_range('2020-01-01', periods=n, freq='D')
        return pd.DataFrame({'date': dates, 'value': data})

    @pytest.fixture
    def detector(self):
        """Create detector instance."""
        return ChowTestDetector(significance_level=0.05, trend='ct')

    def test_initialization(self):
        """Test detector initialization."""
        detector = ChowTestDetector(
            significance_level=0.01,
            trend='c',
            search_method='sequential',
            min_segment_size=20,
            test_multiple_points=False
        )
        
        assert detector.significance_level == 0.01
        assert detector.trend == 'c'
        assert detector.search_method == 'sequential'
        assert detector.min_segment_size == 20
        assert detector.test_multiple_points is False

    def test_grid_search_method(self, sample_data):
        """Test grid search method."""
        detector = ChowTestDetector(search_method='grid')
        result = detector.detect(sample_data, 'value', 'date')
        
        assert result.method == 'ChowTestDetector'
        assert result.n_breaks >= 0

    def test_sequential_search_method(self, sample_data):
        """Test sequential search method."""
        detector = ChowTestDetector(search_method='sequential')
        result = detector.detect(sample_data, 'value', 'date')
        
        assert result.method == 'ChowTestDetector'
        assert result.n_breaks >= 0

    def test_different_trend_specifications(self, sample_data):
        """Test different trend specifications."""
        for trend in ['n', 'c', 'ct']:
            detector = ChowTestDetector(trend=trend)
            result = detector.detect(sample_data, 'value', 'date')
            assert result.method == 'ChowTestDetector'

    def test_statistics_include_test_results(self, detector, sample_data):
        """Test that statistics include test results."""
        result = detector.detect(sample_data, 'value', 'date')
        stats = result.statistics
        
        assert 'significance_level' in stats
        assert 'trend_specification' in stats
        assert 'search_method' in stats
        
        if result.n_breaks > 0:
            assert 'break_test_statistics' in stats
            for break_stat in stats['break_test_statistics']:
                assert 'break_index' in break_stat
                assert 'f_statistic' in break_stat
                assert 'p_value' in break_stat

    def test_minimum_segment_size_parameter(self):
        """Test minimum segment size parameter."""
        data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=100, freq='D'),
            'value': np.random.normal(0, 1, 100)
        })
        
        detector = ChowTestDetector(min_segment_size=30)
        result = detector.detect(data, 'value', 'date')
        
        # Check that detected breaks respect minimum segment size
        if result.n_breaks > 0:
            break_positions = [0] + [bp.index for bp in result.breaks] + [100]
            segment_lengths = [break_positions[i+1] - break_positions[i] for i in range(len(break_positions)-1)]
            assert all(length >= 30 for length in segment_lengths)

    def test_insufficient_data_error(self, detector):
        """Test error with insufficient data."""
        small_data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=15, freq='D'),
            'value': np.random.normal(0, 1, 15)
        })
        
        with pytest.raises(ValueError, match="Chow test requires at least 20"):
            detector.detect(small_data, 'value', 'date')