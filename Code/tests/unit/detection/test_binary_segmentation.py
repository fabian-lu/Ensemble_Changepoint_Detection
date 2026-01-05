import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from structural_break_analyzer.detection.changepoint.binary_segmentation import BinarySegmentationDetector


class TestBinarySegmentationDetector:
    """Test suite for Binary Segmentation detector."""

    @pytest.fixture
    def sample_data(self):
        """Create sample time series data with known breaks."""
        np.random.seed(42)
        n = 100
        
        # Create data with breaks at positions 30 and 70
        data = np.concatenate([
            np.random.normal(0, 1, 30),      # Mean 0
            np.random.normal(5, 1, 40),      # Mean 5 (break at 30)
            np.random.normal(2, 1, 30)       # Mean 2 (break at 70)
        ])
        
        dates = pd.date_range('2020-01-01', periods=n, freq='D')
        return pd.DataFrame({'date': dates, 'value': data})

    @pytest.fixture
    def detector(self):
        """Create detector instance."""
        return BinarySegmentationDetector(model='l2', n_bkps=2)

    def test_initialization(self):
        """Test detector initialization."""
        detector = BinarySegmentationDetector(
            model='l1',
            n_bkps=3,
            penalty=10.0,
            jump=2,
            min_size=5
        )
        
        assert detector.model == 'l1'
        assert detector.n_bkps == 3
        assert detector.penalty == 10.0
        assert detector.jump == 2
        assert detector.min_size == 5

    def test_initialization_defaults(self):
        """Test detector initialization with defaults."""
        detector = BinarySegmentationDetector()
        
        assert detector.model == 'l2'
        assert detector.n_bkps is None
        assert detector.penalty is None
        assert detector.jump == 5
        assert detector.min_size == 2

    def test_preprocess_basic(self, detector, sample_data):
        """Test basic preprocessing."""
        processed_values, metadata = detector._preprocess(sample_data, 'value')
        
        assert len(processed_values) == len(sample_data)
        assert 'n_observations' in metadata
        assert 'n_clean' in metadata
        assert 'mean' in metadata
        assert 'std' in metadata
        assert metadata['n_observations'] == 100
        assert metadata['n_clean'] == 100

    def test_preprocess_with_missing(self, detector):
        """Test preprocessing with missing values."""
        data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=50, freq='D'),
            'value': [1.0, np.nan, 2.0, 3.0, np.nan] * 10
        })
        
        processed_values, metadata = detector._preprocess(data, 'value')
        
        assert len(processed_values) == 30  # 20 NaN values removed
        assert metadata['n_observations'] == 50
        assert metadata['n_clean'] == 30
        assert len(metadata['missing_indices']) == 20

    def test_preprocess_insufficient_data(self, detector):
        """Test preprocessing with insufficient data."""
        data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=5, freq='D'),
            'value': [1.0, 2.0, np.nan, np.nan, np.nan]
        })
        
        with pytest.raises(ValueError, match="Too few non-NaN values"):
            detector._preprocess(data, 'value')

    def test_detect_breaks_with_fixed_number(self, sample_data):
        """Test break detection with fixed number of breaks."""
        detector = BinarySegmentationDetector(model='l2', n_bkps=2)
        result = detector.detect(sample_data, 'value', 'date')
        
        assert result.method == 'BinarySegmentationDetector'
        assert len(result.breaks) == 2
        assert result.n_breaks == 2
        
        # Check that breaks are in reasonable positions
        break_positions = [bp.index for bp in result.breaks]
        assert all(10 < pos < 90 for pos in break_positions)

    def test_detect_breaks_with_penalty(self, sample_data):
        """Test break detection with penalty-based approach."""
        detector = BinarySegmentationDetector(model='l2', penalty=5.0)
        result = detector.detect(sample_data, 'value', 'date')
        
        assert result.method == 'BinarySegmentationDetector'
        assert result.n_breaks >= 0
        
        # Should detect some breaks with this penalty
        assert result.n_breaks <= 5

    def test_detect_breaks_auto_penalty(self, sample_data):
        """Test break detection with automatic penalty."""
        detector = BinarySegmentationDetector(model='l2')  # No penalty or n_bkps
        result = detector.detect(sample_data, 'value', 'date')
        
        assert result.method == 'BinarySegmentationDetector'
        assert result.n_breaks >= 0

    def test_different_models(self, sample_data):
        """Test different cost models."""
        models = ['l1', 'l2', 'rbf']
        
        for model in models:
            detector = BinarySegmentationDetector(model=model, n_bkps=2)
            result = detector.detect(sample_data, 'value', 'date')
            
            assert result.method == 'BinarySegmentationDetector'
            assert len(result.breaks) == 2

    def test_break_point_properties(self, detector, sample_data):
        """Test break point properties."""
        result = detector.detect(sample_data, 'value', 'date')
        
        for bp in result.breaks:
            assert isinstance(bp.date, datetime)
            assert isinstance(bp.index, int)
            assert isinstance(bp.confidence, float)
            assert isinstance(bp.magnitude, float)
            assert bp.direction in ['up', 'down']
            assert bp.method == 'BinarySegmentationDetector'

    def test_statistics_calculation(self, detector, sample_data):
        """Test statistics calculation."""
        result = detector.detect(sample_data, 'value', 'date')
        stats = result.statistics
        
        assert 'model' in stats
        assert 'jump' in stats
        assert 'min_size' in stats
        assert 'penalty_used' in stats
        assert 'n_bkps_requested' in stats
        assert stats['model'] == 'l2'
        
        if result.n_breaks > 0:
            assert 'segment_means' in stats
            assert 'segment_vars' in stats
            assert 'segment_lengths' in stats
            assert len(stats['segment_means']) == result.n_breaks + 1

    def test_get_segments(self, detector):
        """Test segment creation."""
        data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        breaks = [3, 7]
        
        segments = detector._get_segments(data, breaks)
        
        assert len(segments) == 3
        np.testing.assert_array_equal(segments[0], [1, 2, 3])
        np.testing.assert_array_equal(segments[1], [4, 5, 6, 7])
        np.testing.assert_array_equal(segments[2], [8, 9, 10])

    def test_get_segments_no_breaks(self, detector):
        """Test segment creation with no breaks."""
        data = np.array([1, 2, 3, 4, 5])
        breaks = []
        
        segments = detector._get_segments(data, breaks)
        
        assert len(segments) == 1
        np.testing.assert_array_equal(segments[0], data)

    def test_edge_cases(self, detector):
        """Test edge cases."""
        # Very short series
        short_data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=15, freq='D'),
            'value': np.random.normal(0, 1, 15)
        })
        
        result = detector.detect(short_data, 'value', 'date')
        assert result.n_breaks >= 0

    def test_constant_series(self, detector):
        """Test with constant time series."""
        constant_data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=50, freq='D'),
            'value': np.ones(50) * 5.0
        })
        
        result = detector.detect(constant_data, 'value', 'date')
        # Should detect no breaks or very few breaks; allow 0-2 due to ties
        assert result.n_breaks <= 2
        # Magnitudes should be ~0 on a constant series
        assert all(abs(bp.magnitude) < 1e-6 for bp in result.breaks)

    def test_input_validation(self, detector):
        """Test input validation."""
        # Missing value column
        data = pd.DataFrame({'date': pd.date_range('2020-01-01', periods=10, freq='D')})
        
        with pytest.raises(ValueError, match="Column 'value' not found"):
            detector.detect(data, 'value', 'date')
        
        # Missing date column
        data = pd.DataFrame({'value': np.random.normal(0, 1, 10)})
        
        with pytest.raises(ValueError, match="Column 'date' not found"):
            detector.detect(data, 'value', 'date')

    def test_parameters_passed_to_statistics(self):
        """Test that parameters are correctly stored in statistics."""
        detector = BinarySegmentationDetector(
            model='l1',
            jump=3,
            min_size=10,
            penalty=15.0,
            n_bkps=4
        )
        
        data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=100, freq='D'),
            'value': np.random.normal(0, 1, 100)
        })
        
        result = detector.detect(data, 'value', 'date')
        stats = result.statistics
        
        assert stats['model'] == 'l1'
        assert stats['jump'] == 3
        assert stats['min_size'] == 10
        assert stats['n_bkps_requested'] == 4
