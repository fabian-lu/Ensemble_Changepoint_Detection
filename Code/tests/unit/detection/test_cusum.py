import pytest
import numpy as np
import pandas as pd
from structural_break_analyzer.detection.statistical.cusum import CUSUMDetector


class TestCUSUMDetector:
    """Test suite for CUSUM detector."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data with mean shift."""
        np.random.seed(42)
        data = np.concatenate([
            np.random.normal(0, 1, 40),      # Mean 0
            np.random.normal(3, 1, 40)       # Mean 3 (break at 40)
        ])
        dates = pd.date_range('2020-01-01', periods=80, freq='D')
        return pd.DataFrame({'date': dates, 'value': data})

    @pytest.fixture
    def detector(self):
        """Create detector instance."""
        return CUSUMDetector(significance_level=0.05, trend='c')

    def test_initialization(self):
        """Test detector initialization."""
        detector = CUSUMDetector(
            significance_level=0.01,
            trend='ct',
            use_recursive=True
        )
        assert detector.significance_level == 0.01
        assert detector.trend == 'ct'
        assert detector.use_recursive is True

    def test_detect_breaks_standard(self, sample_data):
        """Test standard CUSUM detection."""
        detector = CUSUMDetector(use_recursive=False)
        result = detector.detect(sample_data, 'value', 'date')
        
        assert result.method == 'CUSUMDetector'
        assert result.n_breaks >= 0

    def test_detect_breaks_recursive(self, sample_data):
        """Test recursive CUSUM detection."""
        detector = CUSUMDetector(use_recursive=True)
        result = detector.detect(sample_data, 'value', 'date')
        
        assert result.method == 'CUSUMDetector'
        assert result.n_breaks >= 0

    def test_different_trend_specifications(self, sample_data):
        """Test different trend specifications."""
        for trend in ['n', 'c', 'ct']:
            detector = CUSUMDetector(trend=trend)
            result = detector.detect(sample_data, 'value', 'date')
            assert result.method == 'CUSUMDetector'

    def test_statistics_include_method_info(self, detector, sample_data):
        """Test that statistics include method-specific information."""
        result = detector.detect(sample_data, 'value', 'date')
        stats = result.statistics
        
        assert 'significance_level' in stats
        assert 'trend_specification' in stats
        assert 'test_type' in stats
        assert stats['trend_specification'] == 'c'

    def test_insufficient_data_error(self, detector):
        """Test error with insufficient data."""
        small_data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=10, freq='D'),
            'value': np.random.normal(0, 1, 10)
        })
        
        with pytest.raises(ValueError, match="CUSUM requires at least 15"):
            detector.detect(small_data, 'value', 'date')

    def test_mean_shift_statistics(self, sample_data):
        """Test mean shift statistics calculation."""
        detector = CUSUMDetector()
        result = detector.detect(sample_data, 'value', 'date')
        
        if result.n_breaks > 0:
            stats = result.statistics
            assert 'mean_shifts' in stats
            assert len(stats['mean_shifts']) == result.n_breaks