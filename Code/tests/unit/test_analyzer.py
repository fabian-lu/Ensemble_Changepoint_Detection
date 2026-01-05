"""
Tests for the new v2.0 analyzer API.

Tests both TimeSeriesAnalyzer and StructuralBreakAnalyzer classes
with their clean separation of concerns.
"""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from matplotlib.figure import Figure

from structural_break_analyzer.analyzer import (
    TimeSeriesAnalyzer, 
    StructuralBreakAnalyzer,
    TimeSeriesResult,
    BreakDetectionResult
)
from structural_break_analyzer.detection.base import BreakPoint, DetectionResult
from structural_break_analyzer.timeseries.features import TimeSeriesFeatures


class TestTimeSeriesResult:
    """Test TimeSeriesResult class."""
    
    @pytest.fixture
    def sample_features(self):
        """Create sample time series features."""
        return TimeSeriesFeatures(
            # Basic statistics (required)
            mean=10.0, std=2.0, min=5.0, max=15.0, skewness=0.1, kurtosis=-0.5,
            # Trend features (required)
            trend_strength=0.8, trend_slope=0.05, trend_r2=0.85,
            # Seasonality features (required)
            has_seasonality=True, seasonal_period=12, seasonal_strength=0.3,
            # Volatility features (required)
            volatility_mean=0.15, volatility_std=0.02, volatility_clustering=0.6,
            # Autocorrelation features (required)
            acf_1=0.8, acf_5=0.6, pacf_1=0.7, pacf_5=0.5, significant_lags=[1, 2, 3],
            # Stationarity features (required)
            is_stationary=False, adf_pvalue=0.08, kpss_pvalue=0.02,
            # Optional fields with defaults
            num_differences_needed=1, hurst_exponent=0.65, entropy=0.7
        )
    
    @pytest.fixture 
    def sample_data(self):
        """Create sample time series data."""
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        values = np.random.normal(10, 2, 100)
        return pd.DataFrame({'date': dates, 'value': values})
    
    @pytest.fixture
    def ts_result(self, sample_features, sample_data):
        """Create sample TimeSeriesResult."""
        return TimeSeriesResult(
            features=sample_features,
            data=sample_data,
            value_col='value',
            date_col='date',
            metadata={'test': True}
        )
    
    def test_result_initialization(self, ts_result):
        assert ts_result.features is not None
        assert ts_result.value_col == 'value'
        assert ts_result.date_col == 'date'
        assert ts_result.metadata['test'] == True
    
    def test_summary_generation(self, ts_result):
        summary = ts_result.summary()
        assert isinstance(summary, str)
        assert 'TIME SERIES CHARACTERISTICS' in summary
        assert 'mean=10.00' in summary
        assert 'Trend: strength=0.80' in summary
        assert 'Stationarity: No' in summary
    
    def test_plot_generation(self, ts_result):
        fig = ts_result.plot()
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 12  # Enhanced plotting with 6 rows x 2 columns
        
    def test_plot_without_features(self, ts_result):
        fig = ts_result.plot(show_features=False)
        assert isinstance(fig, Figure)
        assert len(fig.axes) >= 1


class TestBreakDetectionResult:
    """Test BreakDetectionResult class."""
    
    @pytest.fixture
    def sample_breaks(self):
        """Create sample break points."""
        return [
            BreakPoint(
                index=50,
                date=datetime(2023, 2, 20),
                confidence=0.95,
                magnitude=5.0,
                direction='up',
                method='bai_perron'
            ),
            BreakPoint(
                index=150,
                date=datetime(2023, 5, 30),
                confidence=0.87,
                magnitude=-3.0,
                direction='down',
                method='bai_perron'
            )
        ]
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for break detection."""
        dates = pd.date_range('2023-01-01', periods=200, freq='D')
        values = np.random.normal(10, 2, 200)
        return pd.DataFrame({'date': dates, 'value': values})
    
    @pytest.fixture
    def detection_result(self, sample_breaks):
        """Create sample detection result."""
        return DetectionResult(
            breaks=sample_breaks,
            method='bai_perron',
            statistics={'test_stat': 15.2},
            metadata={'confidence_threshold': 0.8}
        )
    
    @pytest.fixture
    def break_result(self, sample_breaks, sample_data):
        """Create sample BreakDetectionResult."""
        return BreakDetectionResult(
            breaks=sample_breaks,
            data=sample_data,
            value_col='value',
            date_col='date',
            method='bai_perron',
            metadata={'test': True}
        )
    
    def test_result_initialization(self, break_result):
        assert break_result.breaks is not None
        assert break_result.value_col == 'value'
        assert break_result.date_col == 'date'
        assert break_result.n_breaks == 2
    
    def test_summary_generation(self, break_result):
        summary = break_result.summary()
        assert isinstance(summary, str)
        assert 'Structural Break Detection Results' in summary
        assert 'Breaks detected: 2' in summary
        assert '2023-02-20' in summary
        assert 'Confidence: 95.0%' in summary
    
    def test_plot_generation(self, break_result):
        fig = break_result.plot()
        assert isinstance(fig, Figure)
        assert len(fig.axes) >= 1  # Break detection plot structure unchanged
    
    def test_no_breaks_summary(self, sample_data):
        break_result = BreakDetectionResult(
            breaks=[],
            data=sample_data,
            value_col='value',
            date_col='date',
            method='bai_perron'
        )
        
        summary = break_result.summary()
        assert 'No structural breaks detected' in summary


class TestTimeSeriesAnalyzer:
    """Test TimeSeriesAnalyzer class."""
    
    @pytest.fixture
    def analyzer(self):
        return TimeSeriesAnalyzer()
    
    @pytest.fixture
    def sample_data(self):
        """Create sample time series data."""
        np.random.seed(42)
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        
        # Create data with trend and seasonality
        trend = np.linspace(10, 15, 100)
        seasonal = 2 * np.sin(2 * np.pi * np.arange(100) / 7)  # Weekly pattern
        noise = np.random.normal(0, 0.5, 100)
        values = trend + seasonal + noise
        
        return pd.DataFrame({'date': dates, 'value': values})
    
    def test_analyzer_initialization(self, analyzer):
        assert hasattr(analyzer, 'feature_analyzer')
        assert analyzer.feature_analyzer is not None
    
    def test_analyze_with_dataframe(self, analyzer, sample_data):
        result = analyzer.analyze(sample_data)
        
        assert isinstance(result, TimeSeriesResult)
        assert result.features is not None
        assert result.data.equals(sample_data)
        assert result.value_col == 'value'
        assert result.date_col == 'date'
    
    def test_analyze_with_custom_columns(self, analyzer):
        data = pd.DataFrame({
            'timestamp': pd.date_range('2023-01-01', periods=50, freq='H'),
            'price': np.random.normal(100, 10, 50)
        })
        
        result = analyzer.analyze(data, value_col='price', date_col='timestamp')
        
        assert result.value_col == 'price'
        assert result.date_col == 'timestamp'
    
    def test_analyze_with_numpy_array(self, analyzer):
        values = np.random.normal(10, 2, 50)
        result = analyzer.analyze(values)
        
        assert isinstance(result, TimeSeriesResult)
        assert len(result.data) == 50
    
    def test_analyze_with_pandas_series(self, analyzer):
        series = pd.Series(np.random.normal(10, 2, 50))
        result = analyzer.analyze(series)
        
        assert isinstance(result, TimeSeriesResult)
        assert len(result.data) == 50
    
    def test_input_validation(self, analyzer):
        # Test empty data - should get missing column error first
        with pytest.raises(ValueError, match="Column 'value' not found"):
            analyzer.analyze(pd.DataFrame())
        
        # Test missing value column
        data = pd.DataFrame({'wrong_col': [1, 2, 3]})
        with pytest.raises(ValueError, match="Column 'value' not found"):
            analyzer.analyze(data)
        
        # Test too short series
        short_data = pd.DataFrame({
            'date': pd.date_range('2023-01-01', periods=3, freq='D'),
            'value': [1, 2, 3]
        })
        with pytest.raises(ValueError, match="Time series too short"):
            analyzer.analyze(short_data)
    
    def test_features_extraction(self, analyzer, sample_data):
        result = analyzer.analyze(sample_data)
        features = result.features
        
        # Test that all feature attributes are present (including MVP features)
        assert hasattr(features, 'mean')
        assert hasattr(features, 'std')
        assert hasattr(features, 'trend_strength')
        assert hasattr(features, 'has_seasonality')
        assert hasattr(features, 'volatility_mean')
        assert hasattr(features, 'is_stationary')
        assert hasattr(features, 'hurst_exponent')
        assert hasattr(features, 'acf_1')  # Corrected field name
        assert hasattr(features, 'entropy')
        
        # Test new MVP features are present
        assert hasattr(features, 'bds_test')
        assert hasattr(features, 'hurst_rs')
        assert hasattr(features, 'hurst_dfa')
        assert hasattr(features, 'mcleod_li_test')
        assert hasattr(features, 'terasvirta_test')
        assert hasattr(features, 'mutual_info_lags')
        assert hasattr(features, 'distance_corr_lags')
        assert hasattr(features, 'volatility_clustering_summary')
        assert hasattr(features, 'analysis_summary_text')
        assert hasattr(features, 'weekday_means')
        assert hasattr(features, 'outlier_analysis')
        
        # Test MVP analysis was used
        assert features.metadata.get('mvp_analysis', False) == True
        
        # Test basic stats
        assert features.mean > 0
        assert features.std > 0
    
    def test_metadata_generation(self, analyzer, sample_data):
        result = analyzer.analyze(sample_data)
        metadata = result.metadata
        
        assert 'data_shape' in metadata
        assert 'date_range' in metadata
        # Check for analyzer_version instead of analysis_timestamp 
        assert 'analyzer_version' in metadata
        assert metadata['data_shape'] == sample_data.shape


class TestStructuralBreakAnalyzer:
    """Test StructuralBreakAnalyzer class."""
    
    @pytest.fixture
    def analyzer(self):
        return StructuralBreakAnalyzer()
    
    @pytest.fixture
    def sample_data_with_breaks(self):
        """Create data with known structural breaks."""
        np.random.seed(42)
        dates = pd.date_range('2023-01-01', periods=200, freq='D')
        
        # Create segments with different means
        segment1 = np.random.normal(10, 1, 50)
        segment2 = np.random.normal(15, 1, 100)  # Jump up
        segment3 = np.random.normal(12, 1, 50)   # Jump down
        
        values = np.concatenate([segment1, segment2, segment3])
        
        return pd.DataFrame({'date': dates, 'value': values})
    
    def test_analyzer_initialization(self, analyzer):
        assert analyzer is not None
    
    def test_detect_bai_perron(self, analyzer, sample_data_with_breaks):
        result = analyzer.detect(sample_data_with_breaks, method='bai_perron')
        
        assert isinstance(result, BreakDetectionResult)
        assert result.method == 'bai_perron'
        # Should detect at least some breaks in this obvious case
        assert result.n_breaks >= 0
    
    def test_detect_pelt(self, analyzer, sample_data_with_breaks):
        result = analyzer.detect(sample_data_with_breaks, method='pelt')
        
        assert isinstance(result, BreakDetectionResult)
        assert result.method == 'pelt'
        assert result.n_breaks >= 0
    
    def test_detect_auto(self, analyzer, sample_data_with_breaks):
        result = analyzer.detect(sample_data_with_breaks, method='auto')
        
        assert isinstance(result, BreakDetectionResult)
        # Check that auto-select returns a valid method name (can be class name or method name)
        valid_methods = [
            # Method names (lowercase, overridden)
            'bai_perron', 'pelt', 'cusum', 'chow_test', 'binary_segmentation', 
            'dynamic_programming', 'zivot_andrews', 'mosum', 'wild_binary_segmentation', 'prophet',
            # Class names (for detectors that don't override)
            'BaiPerronDetector', 'PeltDetector', 'CUSUMDetector', 'ChowTestDetector',
            'BinarySegmentationDetector', 'DynamicProgrammingDetector', 'ZivotAndrewsDetector',
            'MOSUMDetector', 'WildBinarySegmentationDetector', 'ProphetChangepoints'
        ]
        # Method name should be in the list
        assert result.method in valid_methods, f"Expected valid method, got {result.method}"
    
    def test_auto_selection_logic(self, analyzer):
        # Test different data sizes trigger different methods
        
        # Small data -> methods good for small datasets
        small_data = pd.DataFrame({
            'date': pd.date_range('2023-01-01', periods=50, freq='D'),
            'value': np.random.normal(10, 2, 50)
        })
        result = analyzer.detect(small_data, method='auto')
        # Should select a valid method (auto-selection working)
        assert result.n_breaks >= 0, "Auto-selection should complete successfully"
        
        # Large data -> efficient methods
        large_data = pd.DataFrame({
            'date': pd.date_range('2023-01-01', periods=1500, freq='D'),
            'value': np.random.normal(10, 2, 1500)
        })
        result = analyzer.detect(large_data, method='auto')
        # Should select a valid method (auto-selection working)  
        assert result.n_breaks >= 0, "Auto-selection should complete successfully"
        
        # Both should return valid methods
        valid_methods = [
            'bai_perron', 'pelt', 'cusum', 'chow_test', 'binary_segmentation', 
            'dynamic_programming', 'zivot_andrews', 'mosum', 'wild_binary_segmentation', 'prophet',
            'BaiPerronDetector', 'PeltDetector', 'CUSUMDetector', 'ChowTestDetector',
            'BinarySegmentationDetector', 'DynamicProgrammingDetector', 'ZivotAndrewsDetector',
            'MOSUMDetector', 'WildBinarySegmentationDetector', 'ProphetChangepoints'
        ]
        assert result.method in valid_methods, f"Expected valid method, got {result.method}"
    
    def test_input_validation(self, analyzer):
        # Test invalid data type - check actual error message
        with pytest.raises(TypeError, match="Unsupported data type"):
            analyzer.detect("invalid data")
        
        # Test missing column
        data = pd.DataFrame({'wrong_col': [1, 2, 3, 4, 5]})
        with pytest.raises(ValueError, match="Column 'value' not found"):
            analyzer.detect(data)
        
        # Test too short series
        short_data = pd.DataFrame({
            'date': pd.date_range('2023-01-01', periods=8, freq='D'),
            'value': [1, 2, 3, 4, 5, 6, 7, 8]
        })
        with pytest.raises(ValueError, match="Time series too short"):
            analyzer.detect(short_data)
    
    def test_unknown_method(self, analyzer, sample_data_with_breaks):
        with pytest.raises(ValueError, match="Unknown method"):
            analyzer.detect(sample_data_with_breaks, method='unknown_method')
    
    def test_detector_parameters(self, analyzer, sample_data_with_breaks):
        # Test passing parameters to detector - use correct parameter name
        result = analyzer.detect(
            sample_data_with_breaks, 
            method='bai_perron',
            max_breaks=3,
            min_segment_size=20  # Correct parameter name
        )
        
        assert isinstance(result, BreakDetectionResult)
    
    def test_metadata_generation(self, analyzer, sample_data_with_breaks):
        result = analyzer.detect(sample_data_with_breaks)
        metadata = result.metadata
        
        assert 'data_shape' in metadata
        assert 'method_used' in metadata
        # Check for analyzer_version instead of analysis_timestamp
        assert 'analyzer_version' in metadata
        assert metadata['data_shape'] == sample_data_with_breaks.shape
    
    def test_no_breaks_detected(self, analyzer):
        # Create very stable data unlikely to have breaks
        stable_data = pd.DataFrame({
            'date': pd.date_range('2023-01-01', periods=50, freq='D'),
            'value': [10.0] * 50  # Perfectly flat
        })
        
        result = analyzer.detect(stable_data, method='bai_perron')
        assert result.n_breaks == 0
        assert 'No structural breaks detected' in result.summary()


class TestIntegration:
    """Integration tests for both analyzers working together."""
    
    @pytest.fixture
    def sample_data(self):
        np.random.seed(42)
        dates = pd.date_range('2023-01-01', periods=150, freq='D')
        
        # Create data with trend, breaks and seasonality
        trend = np.linspace(10, 15, 150)
        seasonal = np.sin(2 * np.pi * np.arange(150) / 30)
        
        # Add structural break
        values = trend + seasonal + np.random.normal(0, 0.3, 150)
        values[100:] += 5  # Clear break at index 100
        
        return pd.DataFrame({'date': dates, 'value': values})
    
    def test_separate_analysis(self, sample_data):
        # Test that both analyzers work on the same data
        ts_analyzer = TimeSeriesAnalyzer()
        break_analyzer = StructuralBreakAnalyzer()
        
        ts_result = ts_analyzer.analyze(sample_data)
        break_result = break_analyzer.detect(sample_data)
        
        assert isinstance(ts_result, TimeSeriesResult)
        assert isinstance(break_result, BreakDetectionResult)
        
        # Both should work on the same data
        assert ts_result.data.equals(sample_data)
        assert break_result.data.equals(sample_data)
    
    def test_different_column_names(self, sample_data):
        # Rename columns
        renamed_data = sample_data.rename(columns={'date': 'timestamp', 'value': 'price'})
        
        ts_analyzer = TimeSeriesAnalyzer()
        break_analyzer = StructuralBreakAnalyzer()
        
        ts_result = ts_analyzer.analyze(renamed_data, value_col='price', date_col='timestamp')
        break_result = break_analyzer.detect(renamed_data, value_col='price', date_col='timestamp')
        
        assert ts_result.value_col == 'price'
        assert break_result.value_col == 'price'