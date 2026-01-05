"""
Pytest configuration and fixtures for structural break analyzer tests.
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple


@pytest.fixture
def sample_time_series() -> pd.DataFrame:
    """Create a simple time series without structural breaks."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range('2020-01-01', periods=n, freq='D')
    
    # Simple linear trend with noise
    trend = 0.1 * np.arange(n)
    noise = np.random.normal(0, 0.5, n)
    values = 10 + trend + noise
    
    return pd.DataFrame({
        'date': dates,
        'value': values
    })


@pytest.fixture
def time_series_with_break() -> pd.DataFrame:
    """Create time series with a single structural break at position 50."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range('2020-01-01', periods=n, freq='D')
    
    # First half: mean = 10
    values1 = np.random.normal(10, 1, 50)
    # Second half: mean = 15 (structural break)
    values2 = np.random.normal(15, 1, 50)
    
    values = np.concatenate([values1, values2])
    
    return pd.DataFrame({
        'date': dates,
        'value': values
    })


@pytest.fixture
def time_series_with_multiple_breaks() -> pd.DataFrame:
    """Create time series with multiple structural breaks."""
    np.random.seed(123)
    n = 150
    dates = pd.date_range('2020-01-01', periods=n, freq='D')
    
    # Three segments with different means
    values1 = np.random.normal(10, 1, 50)  # First segment
    values2 = np.random.normal(15, 1, 50)  # Second segment (break at 50)
    values3 = np.random.normal(8, 1, 50)   # Third segment (break at 100)
    
    values = np.concatenate([values1, values2, values3])
    
    return pd.DataFrame({
        'date': dates,
        'value': values
    })


@pytest.fixture
def time_series_with_missing_values() -> pd.DataFrame:
    """Create time series with missing values."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range('2020-01-01', periods=n, freq='D')
    values = np.random.normal(10, 2, n)
    
    # Add some missing values
    missing_indices = [10, 25, 50, 75, 90]
    values[missing_indices] = np.nan
    
    return pd.DataFrame({
        'date': dates,
        'value': values
    })


@pytest.fixture
def time_series_with_outliers() -> pd.DataFrame:
    """Create time series with outliers."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range('2020-01-01', periods=n, freq='D')
    values = np.random.normal(10, 1, n)
    
    # Add outliers
    outlier_indices = [20, 40, 60, 80]
    values[outlier_indices] = [50, -20, 45, -15]  # Extreme values
    
    return pd.DataFrame({
        'date': dates,
        'value': values
    })


@pytest.fixture
def nonstationary_time_series() -> pd.DataFrame:
    """Create a non-stationary time series (random walk)."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range('2020-01-01', periods=n, freq='D')
    
    # Random walk (non-stationary)
    values = np.cumsum(np.random.normal(0, 1, n)) + 100
    
    return pd.DataFrame({
        'date': dates,
        'value': values
    })


@pytest.fixture
def minimal_time_series() -> pd.DataFrame:
    """Create a minimal time series for edge case testing."""
    dates = pd.date_range('2020-01-01', periods=5, freq='D')
    values = [1, 2, 3, 4, 5]
    
    return pd.DataFrame({
        'date': dates,
        'value': values
    })


@pytest.fixture
def large_time_series() -> pd.DataFrame:
    """Create a larger time series for performance testing."""
    np.random.seed(42)
    n = 1000
    dates = pd.date_range('2020-01-01', periods=n, freq='D')
    
    # Multiple segments with breaks
    segment_size = 200
    segments = []
    means = [10, 15, 8, 12, 18]
    
    for i, mean in enumerate(means):
        start_idx = i * segment_size
        end_idx = min((i + 1) * segment_size, n)
        size = end_idx - start_idx
        segment = np.random.normal(mean, 1, size)
        segments.extend(segment)
    
    return pd.DataFrame({
        'date': dates,
        'value': segments[:n]
    })


@pytest.fixture
def preprocessed_array() -> np.ndarray:
    """Simple preprocessed numpy array for testing."""
    np.random.seed(42)
    return np.random.normal(0, 1, 100)


@pytest.fixture
def array_with_trend() -> np.ndarray:
    """Array with clear linear trend."""
    np.random.seed(42)
    n = 100
    trend = 0.5 * np.arange(n)
    noise = np.random.normal(0, 0.1, n)
    return trend + noise


@pytest.fixture
def array_with_outliers() -> np.ndarray:
    """Array with outliers for preprocessing tests."""
    np.random.seed(42)
    data = np.random.normal(0, 1, 100)
    data[20] = 10  # Outlier
    data[50] = -8  # Outlier
    data[80] = 12  # Outlier
    return data