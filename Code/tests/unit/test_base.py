"""
Tests for base detection classes and data structures.
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime
from unittest.mock import Mock, patch

from structural_break_analyzer.detection.base import (
    BreakPoint, 
    DetectionResult, 
    DetectionMethod
)


class TestBreakPoint:
    """Test BreakPoint dataclass."""
    
    def test_breakpoint_creation(self):
        """Test basic BreakPoint creation."""
        bp = BreakPoint(
            date=datetime(2020, 1, 15),
            index=50,
            confidence=0.95,
            magnitude=2.5,
            direction='up',
            method='test_method'
        )
        
        assert bp.date == datetime(2020, 1, 15)
        assert bp.index == 50
        assert bp.confidence == 0.95
        assert bp.magnitude == 2.5
        assert bp.direction == 'up'
        assert bp.method == 'test_method'
        assert bp.statistics == {}
    
    def test_breakpoint_with_statistics(self):
        """Test BreakPoint with custom statistics."""
        stats = {'f_stat': 10.5, 'p_value': 0.001}
        bp = BreakPoint(
            date=datetime(2020, 1, 15),
            index=50,
            confidence=0.95,
            magnitude=2.5,
            direction='down',
            method='test_method',
            statistics=stats
        )
        
        assert bp.statistics == stats
    
    def test_breakpoint_post_init(self):
        """Test that statistics dict is initialized if None."""
        bp = BreakPoint(
            date=datetime(2020, 1, 15),
            index=50,
            confidence=0.95,
            magnitude=2.5,
            direction='up',
            method='test_method',
            statistics=None
        )
        
        assert bp.statistics == {}


class TestDetectionResult:
    """Test DetectionResult dataclass."""
    
    def test_detection_result_creation(self):
        """Test basic DetectionResult creation."""
        breaks = [
            BreakPoint(datetime(2020, 1, 15), 50, 0.95, 2.5, 'up', 'test'),
            BreakPoint(datetime(2020, 2, 15), 80, 0.90, 1.8, 'down', 'test')
        ]
        
        result = DetectionResult(
            breaks=breaks,
            method='test_method',
            statistics={'n_obs': 100}
        )
        
        assert len(result.breaks) == 2
        assert result.method == 'test_method'
        assert result.statistics == {'n_obs': 100}
        assert result.n_breaks == 2
        assert result.metadata == {}
    
    def test_detection_result_empty_breaks(self):
        """Test DetectionResult with no breaks."""
        result = DetectionResult(
            breaks=[],
            method='test_method',
            statistics={}
        )
        
        assert result.n_breaks == 0
        assert len(result.breaks) == 0
    
    def test_detection_result_summary(self):
        """Test summary generation."""
        breaks = [
            BreakPoint(datetime(2020, 1, 15), 50, 0.95, 2.5, 'up', 'test'),
        ]
        
        result = DetectionResult(
            breaks=breaks,
            method='TestMethod',
            statistics={}
        )
        
        summary = result.summary()
        assert 'TestMethod' in summary
        assert 'Breaks detected: 1' in summary
        assert '2020-01-15' in summary


class MockDetectionMethod(DetectionMethod):
    """Mock implementation of DetectionMethod for testing."""
    
    def __init__(self, mock_breaks=None, **kwargs):
        super().__init__(**kwargs)
        self.mock_breaks = mock_breaks or []
        self.preprocess_called = False
        self.detect_breaks_called = False
    
    def _detect_breaks(self, data: np.ndarray):
        self.detect_breaks_called = True
        return self.mock_breaks
    
    def _preprocess(self, data: pd.DataFrame, value_col: str):
        self.preprocess_called = True
        values = data[value_col].values.astype(float)
        return values, {'processed': True}


class TestDetectionMethod:
    """Test abstract DetectionMethod base class."""
    
    def test_detection_method_initialization(self):
        """Test DetectionMethod initialization."""
        method = MockDetectionMethod(test_param=42)
        assert method.params['test_param'] == 42
        assert method.name == 'MockDetectionMethod'
    
    def test_detect_basic_flow(self, sample_time_series):
        """Test basic detect method flow."""
        mock_breaks = [25, 75]
        method = MockDetectionMethod(mock_breaks=mock_breaks)
        
        result = method.detect(sample_time_series)
        
        assert method.preprocess_called
        assert method.detect_breaks_called
        assert isinstance(result, DetectionResult)
        assert result.method == 'MockDetectionMethod'
        assert len(result.breaks) == 2
    
    def test_detect_with_custom_columns(self, sample_time_series):
        """Test detect with custom column names."""
        # Rename columns
        df = sample_time_series.copy()
        df = df.rename(columns={'date': 'timestamp', 'value': 'price'})
        
        method = MockDetectionMethod(mock_breaks=[50])
        result = method.detect(df, value_col='price', date_col='timestamp')
        
        assert len(result.breaks) == 1
        assert result.breaks[0].index == 50
    
    def test_detect_no_breaks(self, sample_time_series):
        """Test detect when no breaks are found."""
        method = MockDetectionMethod(mock_breaks=[])
        result = method.detect(sample_time_series)
        
        assert result.n_breaks == 0
        assert len(result.breaks) == 0
    
    def test_validate_input_missing_value_column(self, sample_time_series):
        """Test validation with missing value column."""
        method = MockDetectionMethod()
        
        with pytest.raises(ValueError, match="Column 'nonexistent' not found"):
            method.detect(sample_time_series, value_col='nonexistent')
    
    def test_validate_input_missing_date_column(self, sample_time_series):
        """Test validation with missing date column."""
        method = MockDetectionMethod()
        
        with pytest.raises(ValueError, match="Column 'nonexistent' not found"):
            method.detect(sample_time_series, date_col='nonexistent')
    
    def test_validate_input_all_nan_values(self):
        """Test validation with all NaN values."""
        df = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=10),
            'value': [np.nan] * 10
        })
        
        method = MockDetectionMethod()
        
        with pytest.raises(ValueError, match="contains only NaN values"):
            method.detect(df)
    
    def test_validate_input_too_short_series(self):
        """Test validation with too short time series."""
        df = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=5),
            'value': [1, 2, 3, 4, 5]
        })
        
        method = MockDetectionMethod()
        
        with pytest.raises(ValueError, match="Time series too short"):
            method.detect(df)
    
    def test_create_breakpoints_basic(self, sample_time_series):
        """Test breakpoint creation."""
        method = MockDetectionMethod()
        
        # Mock processed values
        processed_values = np.random.normal(0, 1, len(sample_time_series))
        
        breaks = method._create_breakpoints(
            indices=[25, 75],
            original_data=sample_time_series,
            processed_values=processed_values,
            value_col='value',
            date_col='date'
        )
        
        assert len(breaks) == 2
        assert all(isinstance(bp, BreakPoint) for bp in breaks)
        assert breaks[0].index == 25
        assert breaks[1].index == 75
        assert all(bp.method == 'MockDetectionMethod' for bp in breaks)
    
    def test_create_breakpoints_edge_indices(self, sample_time_series):
        """Test breakpoint creation with edge case indices."""
        method = MockDetectionMethod()
        processed_values = np.random.normal(0, 1, len(sample_time_series))
        
        # Test with edge indices (should be filtered out)
        breaks = method._create_breakpoints(
            indices=[0, 99, 100, -1],  # Edge cases
            original_data=sample_time_series,
            processed_values=processed_values,
            value_col='value',
            date_col='date'
        )
        
        # Should filter out edge indices (0, -1, 100), index 99 should be valid
        assert len(breaks) == 1  # Only index 99 is valid
        assert breaks[0].index == 99
    
    def test_create_breakpoints_direction_calculation(self, time_series_with_break):
        """Test direction calculation in breakpoint creation."""
        method = MockDetectionMethod()
        
        # Create processed values that clearly show the break direction
        n = len(time_series_with_break)
        processed_values = np.concatenate([
            np.ones(50) * 0,    # Low values before break
            np.ones(50) * 5     # High values after break
        ])
        
        breaks = method._create_breakpoints(
            indices=[50],
            original_data=time_series_with_break,
            processed_values=processed_values,
            value_col='value',
            date_col='date'
        )
        
        assert len(breaks) == 1
        assert breaks[0].direction == 'up'
        assert breaks[0].magnitude > 0
    
    def test_calculate_statistics_basic(self):
        """Test basic statistics calculation."""
        method = MockDetectionMethod()
        
        data = np.random.normal(0, 1, 100)
        breaks = [25, 75]
        preprocess_meta = {'test': True}
        
        stats = method._calculate_statistics(data, breaks, preprocess_meta)
        
        assert stats['n_observations'] == 100
        assert stats['n_breaks'] == 2
        assert stats['preprocessing'] == preprocess_meta