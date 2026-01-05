import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from structural_break_analyzer.detection.changepoint.dynamic_programming import DynamicProgrammingDetector


class TestDynamicProgrammingDetector:
    """Test suite for Dynamic Programming detector."""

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
        return DynamicProgrammingDetector(model='l2', n_bkps=2)

    def test_initialization(self):
        """Test detector initialization."""
        detector = DynamicProgrammingDetector(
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
        detector = DynamicProgrammingDetector()
        
        assert detector.model == 'l2'
        assert detector.n_bkps is None
        assert detector.penalty is None
        assert detector.jump == 1  # Different from Binary Segmentation
        assert detector.min_size == 2

    def test_detect_breaks_with_fixed_number(self, sample_data):
        """Test break detection with fixed number of breaks."""
        detector = DynamicProgrammingDetector(model='l2', n_bkps=2)
        result = detector.detect(sample_data, 'value', 'date')
        
        assert result.method == 'DynamicProgrammingDetector'
        assert len(result.breaks) == 2
        assert result.n_breaks == 2
        
        # Check that breaks are in reasonable positions
        break_positions = [bp.index for bp in result.breaks]
        assert all(10 < pos < 90 for pos in break_positions)

    def test_detect_breaks_with_penalty(self, sample_data):
        """Test break detection with penalty-based approach."""
        detector = DynamicProgrammingDetector(model='l2', penalty=5.0)
        result = detector.detect(sample_data, 'value', 'date')
        
        assert result.method == 'DynamicProgrammingDetector'
        assert result.n_breaks >= 0

    def test_large_dataset_warning(self):
        """Test warning for large datasets."""
        # Create large dataset
        n = 2500
        data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=n, freq='D'),
            'value': np.random.normal(0, 1, n)
        })
        
        detector = DynamicProgrammingDetector(model='l2', n_bkps=2)
        
        # Should work but may show warning
        result = detector.detect(data, 'value', 'date')
        assert result.method == 'DynamicProgrammingDetector'

    def test_statistics_contain_algorithm_info(self, detector, sample_data):
        """Test that statistics contain algorithm-specific information."""
        result = detector.detect(sample_data, 'value', 'date')
        stats = result.statistics
        
        assert 'algorithm' in stats
        assert stats['algorithm'] == 'Dynamic Programming (Optimal Partitioning)'
        
        if result.n_breaks > 0:
            assert 'total_cost' in stats
            assert isinstance(stats['total_cost'], float)

    def test_different_models(self, sample_data):
        """Test different cost models."""
        models = ['l1', 'l2', 'normal']
        
        for model in models:
            detector = DynamicProgrammingDetector(model=model, n_bkps=2)
            result = detector.detect(sample_data, 'value', 'date')
            
            assert result.method == 'DynamicProgrammingDetector'
            assert len(result.breaks) == 2

    def test_optimal_detection_property(self):
        """Test that Dynamic Programming finds optimal solution."""
        # Create clear break pattern
        np.random.seed(123)
        data = np.concatenate([
            np.random.normal(0, 0.5, 50),    # Low variance segment
            np.random.normal(10, 0.5, 50)   # High mean segment
        ])
        
        df = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=100, freq='D'),
            'value': data
        })
        
        detector = DynamicProgrammingDetector(model='l2', n_bkps=1)
        result = detector.detect(df, 'value', 'date')
        
        # Should find break close to position 50
        assert result.n_breaks == 1
        break_pos = result.breaks[0].index
        assert 40 <= break_pos <= 60  # Allow some tolerance

    def test_min_segment_size_respected(self, sample_data):
        """Test that minimum segment size is respected."""
        # Use a feasible configuration: (n_bkps+1) * min_size <= len(series)
        detector = DynamicProgrammingDetector(model='l2', n_bkps=3, min_size=20)
        result = detector.detect(sample_data, 'value', 'date')
        
        # Check that no segments are smaller than min_size
        if result.n_breaks > 0:
            break_positions = [0] + [bp.index for bp in result.breaks] + [len(sample_data)]
            segment_lengths = [break_positions[i+1] - break_positions[i] for i in range(len(break_positions)-1)]
            
            assert all(length >= 20 for length in segment_lengths)

    def test_jump_parameter_effect(self, sample_data):
        """Test effect of jump parameter."""
        # Test with jump=1 (no subsampling)
        detector1 = DynamicProgrammingDetector(model='l2', n_bkps=2, jump=1)
        result1 = detector1.detect(sample_data, 'value', 'date')
        
        # Test with jump=5 (subsampling)
        detector2 = DynamicProgrammingDetector(model='l2', n_bkps=2, jump=5)
        result2 = detector2.detect(sample_data, 'value', 'date')
        
        # Both should detect breaks, but possibly at different positions
        assert result1.method == 'DynamicProgrammingDetector'
        assert result2.method == 'DynamicProgrammingDetector'

    def test_preprocessing_with_normalization(self, detector):
        """Test that preprocessing normalizes data appropriately."""
        # Create data with different scales
        data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=50, freq='D'),
            'value': np.random.normal(1000, 100, 50)  # Large scale
        })
        
        processed_values, metadata = detector._preprocess(data, 'value')
        
        # Should be normalized (mean around 0, std around 1)
        assert abs(np.mean(processed_values)) < 0.1
        assert abs(np.std(processed_values) - 1.0) < 0.1
        
        # Metadata should contain original statistics
        assert abs(metadata['mean'] - 1000) < 200
        assert abs(metadata['std'] - 100) < 50

    def test_constant_data_handling(self, detector):
        """Test handling of constant data."""
        constant_data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=50, freq='D'),
            'value': np.ones(50) * 42.0
        })
        
        processed_values, metadata = detector._preprocess(constant_data, 'value')
        
        # Should handle zero standard deviation
        assert metadata['std'] == 0.0
        assert metadata['mean'] == 42.0
        # Processed values should be centered
        assert np.allclose(processed_values, 0.0)

    def test_segment_statistics_calculation(self, detector, sample_data):
        """Test segment statistics calculation."""
        result = detector.detect(sample_data, 'value', 'date')
        
        if result.n_breaks > 0:
            stats = result.statistics
            assert 'segment_means' in stats
            assert 'segment_vars' in stats
            assert 'segment_lengths' in stats
            
            # Number of segments should be breaks + 1
            expected_segments = result.n_breaks + 1
            assert len(stats['segment_means']) == expected_segments
            assert len(stats['segment_vars']) == expected_segments
            assert len(stats['segment_lengths']) == expected_segments
            
            # Segment lengths should sum to total length
            assert sum(stats['segment_lengths']) == len(sample_data)

    def test_empty_breaks_handling(self):
        """Test handling when no breaks are detected."""
        # Create very smooth data where no breaks should be detected
        smooth_data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=50, freq='D'),
            'value': np.linspace(0, 1, 50) + np.random.normal(0, 0.01, 50)
        })
        
        detector = DynamicProgrammingDetector(model='l2', penalty=100.0)  # High penalty
        result = detector.detect(smooth_data, 'value', 'date')
        
        if result.n_breaks == 0:
            # Should still have valid statistics
            assert result.statistics['n_breaks'] == 0
            assert 'algorithm' in result.statistics

    def test_comparison_with_binary_segmentation_results(self, sample_data):
        """Test that results differ appropriately from Binary Segmentation."""
        # Dynamic Programming should find optimal solution
        dp_detector = DynamicProgrammingDetector(model='l2', n_bkps=2)
        dp_result = dp_detector.detect(sample_data, 'value', 'date')
        
        from structural_break_analyzer.detection.changepoint.binary_segmentation import BinarySegmentationDetector
        bs_detector = BinarySegmentationDetector(model='l2', n_bkps=2)
        bs_result = bs_detector.detect(sample_data, 'value', 'date')
        
        # Both should detect the same number of breaks
        assert dp_result.n_breaks == bs_result.n_breaks
        
        # Positions might differ slightly but should be similar
        if dp_result.n_breaks > 0:
            dp_positions = [bp.index for bp in dp_result.breaks]
            bs_positions = [bp.index for bp in bs_result.breaks]
            
            # Should be reasonably close (within 10% of series length)
            tolerance = len(sample_data) * 0.1
            for dp_pos in dp_positions:
                assert any(abs(dp_pos - bs_pos) <= tolerance for bs_pos in bs_positions)
