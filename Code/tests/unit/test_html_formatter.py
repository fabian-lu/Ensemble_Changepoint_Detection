"""
Tests for the HTML formatter.

This module tests the HTMLFormatter class for report generation.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import tempfile
import io
import base64

from structural_break_analyzer.narrative.formatters.html_formatter import HTMLFormatter


class MockTimeSeriesResult:
    """Mock TimeSeriesResult for testing."""
    
    def __init__(self):
        self.data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=100),
            'value': np.random.randn(100)
        })
        self.value_col = 'value'
        self.date_col = 'date'
    
    def plot(self, figsize=(12, 8)):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot([1, 2, 3], [1, 2, 3])
        ax.set_title('Mock Time Series Plot')
        return fig


class MockBreakDetectionResult:
    """Mock BreakDetectionResult for testing."""
    
    def __init__(self):
        self.data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=100),
            'value': np.random.randn(100)
        })
        self.n_breaks = 2
        self.method = 'bai_perron'
    
    def plot(self, figsize=(14, 8)):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot([1, 2, 3], [1, 2, 3])
        ax.axvline(x=2, color='red', linestyle='--')
        ax.set_title('Mock Breaks Plot')
        return fig


class MockExplainedTimeSeriesResult:
    """Mock ExplainedTimeSeriesResult for testing."""
    
    def __init__(self):
        self.original_result = MockTimeSeriesResult()
        self.explanation = "Mock explanation for time series"


class MockExplainedBreakDetectionResult:
    """Mock ExplainedBreakDetectionResult for testing."""
    
    def __init__(self):
        self.original_result = MockBreakDetectionResult()
        self.explanation = "Mock explanation for breaks"


class TestHTMLFormatter:
    """Test the HTMLFormatter class."""
    
    @patch('structural_break_analyzer.narrative.formatters.html_formatter.Environment')
    def test_initialization(self, mock_env):
        """Test HTMLFormatter initialization."""
        mock_env_instance = Mock()
        mock_env.return_value = mock_env_instance
        
        formatter = HTMLFormatter()
        
        assert formatter.env == mock_env_instance
        mock_env.assert_called_once()
    
    @patch('structural_break_analyzer.narrative.formatters.html_formatter.Environment')
    def test_template_directory_setup(self, mock_env):
        """Test that template directory is correctly set up."""
        mock_env_instance = Mock()
        mock_env.return_value = mock_env_instance
        
        formatter = HTMLFormatter()
        
        # Check that Environment was called with correct template directory
        call_args = mock_env.call_args
        loader_arg = call_args[1]['loader']
        
        # The loader should be set up with the templates directory
        assert hasattr(loader_arg, 'searchpath') or hasattr(loader_arg, 'path')
    
    @patch('structural_break_analyzer.narrative.formatters.html_formatter.Environment')
    def test_matplotlib_style_configuration(self, mock_env):
        """Test that matplotlib is properly configured."""
        mock_env_instance = Mock()
        mock_env.return_value = mock_env_instance
        
        formatter = HTMLFormatter()
        
        # Import matplotlib to check if it was configured
        import matplotlib.pyplot as plt
        
        # Check some rcParams that should be set
        assert plt.rcParams['figure.facecolor'] == 'white'
        assert plt.rcParams['savefig.facecolor'] == 'white'
        assert plt.rcParams['savefig.dpi'] == 150
    
    def test_fig_to_base64_conversion(self):
        """Test converting matplotlib figure to base64."""
        formatter = HTMLFormatter()
        
        # Create a simple test figure
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([1, 2, 3], [1, 2, 3])
        ax.set_title('Test Plot')
        
        # Convert to base64
        base64_str = formatter._fig_to_base64(fig)
        plt.close(fig)
        
        # Check that it's a valid base64 string
        assert isinstance(base64_str, str)
        assert len(base64_str) > 0
        
        # Try to decode it to verify it's valid base64
        try:
            base64.b64decode(base64_str)
        except Exception:
            pytest.fail("Generated string is not valid base64")
    
    def test_create_timeseries_plot_raw_result(self):
        """Test creating time series plot from raw result."""
        formatter = HTMLFormatter()
        
        timeseries_context = {
            'result': MockTimeSeriesResult(),
            'is_explained': False
        }
        
        html_plot = formatter._create_timeseries_plot(timeseries_context)
        
        # Should return HTML img tag with base64 data
        assert html_plot.startswith('<img src="data:image/png;base64,')
        assert 'alt="Time Series Plot"' in html_plot
        assert html_plot.endswith('">')
    
    def test_create_timeseries_plot_explained_result(self):
        """Test creating time series plot from explained result."""
        formatter = HTMLFormatter()
        
        timeseries_context = {
            'result': MockExplainedTimeSeriesResult(),
            'is_explained': True
        }
        
        html_plot = formatter._create_timeseries_plot(timeseries_context)
        
        # Should return HTML img tag with base64 data
        assert html_plot.startswith('<img src="data:image/png;base64,')
        assert 'alt="Time Series Plot"' in html_plot
        assert html_plot.endswith('">')
    
    def test_create_breaks_plot_raw_result(self):
        """Test creating breaks plot from raw result."""
        formatter = HTMLFormatter()
        
        breaks_context = {
            'result': MockBreakDetectionResult(),
            'is_explained': False
        }
        
        html_plot = formatter._create_breaks_plot(breaks_context)
        
        # Should return HTML img tag with base64 data
        assert html_plot.startswith('<img src="data:image/png;base64,')
        assert 'alt="Structural Breaks Plot"' in html_plot
        assert html_plot.endswith('">')
    
    def test_create_breaks_plot_explained_result(self):
        """Test creating breaks plot from explained result."""
        formatter = HTMLFormatter()
        
        breaks_context = {
            'result': MockExplainedBreakDetectionResult(),
            'is_explained': True
        }
        
        html_plot = formatter._create_breaks_plot(breaks_context)
        
        # Should return HTML img tag with base64 data
        assert html_plot.startswith('<img src="data:image/png;base64,')
        assert 'alt="Structural Breaks Plot"' in html_plot
        assert html_plot.endswith('">')
    
    def test_create_timeseries_plot_error_handling(self):
        """Test error handling in time series plot creation."""
        formatter = HTMLFormatter()
        
        # Create a mock result that will cause an error
        mock_result = Mock()
        mock_result.plot.side_effect = Exception("Plot error")
        
        timeseries_context = {
            'result': mock_result,
            'is_explained': False
        }
        
        html_plot = formatter._create_timeseries_plot(timeseries_context)
        
        # Should return error message
        assert html_plot.startswith('<p>Error generating time series plot:')
        assert 'Plot error' in html_plot
    
    def test_create_breaks_plot_error_handling(self):
        """Test error handling in breaks plot creation."""
        formatter = HTMLFormatter()
        
        # Create a mock result that will cause an error
        mock_result = Mock()
        mock_result.plot.side_effect = Exception("Breaks plot error")
        
        breaks_context = {
            'result': mock_result,
            'is_explained': False
        }
        
        html_plot = formatter._create_breaks_plot(breaks_context)
        
        # Should return error message
        assert html_plot.startswith('<p>Error generating breaks plot:')
        assert 'Breaks plot error' in html_plot
    
    def test_generate_plots_with_timeseries(self):
        """Test plot generation with time series data."""
        formatter = HTMLFormatter()
        
        context = {
            'has_timeseries': True,
            'timeseries': {
                'result': MockTimeSeriesResult(),
                'is_explained': False
            },
            'has_breaks': False
        }
        
        plots = formatter._generate_plots(context)
        
        assert 'timeseries_plot_html' in plots
        assert plots['timeseries_plot_html'].startswith('<img src="data:image/png;base64,')
    
    def test_generate_plots_with_breaks(self):
        """Test plot generation with break detection data."""
        formatter = HTMLFormatter()
        
        context = {
            'has_timeseries': False,
            'has_breaks': True,
            'breaks': {
                'result': MockBreakDetectionResult(),
                'is_explained': False
            }
        }
        
        plots = formatter._generate_plots(context)
        
        assert 'breaks_plot_html' in plots
        assert plots['breaks_plot_html'].startswith('<img src="data:image/png;base64,')
    
    def test_generate_plots_with_both(self):
        """Test plot generation with both time series and breaks data."""
        formatter = HTMLFormatter()
        
        context = {
            'has_timeseries': True,
            'timeseries': {
                'result': MockTimeSeriesResult(),
                'is_explained': False
            },
            'has_breaks': True,
            'breaks': {
                'result': MockBreakDetectionResult(),
                'is_explained': False
            }
        }
        
        plots = formatter._generate_plots(context)
        
        assert 'timeseries_plot_html' in plots
        assert 'breaks_plot_html' in plots
        assert plots['timeseries_plot_html'].startswith('<img src="data:image/png;base64,')
        assert plots['breaks_plot_html'].startswith('<img src="data:image/png;base64,')
    
    def test_generate_plots_error_handling(self):
        """Test error handling in plot generation."""
        formatter = HTMLFormatter()
        
        # Create context with mock results that will cause errors
        mock_ts_result = Mock()
        mock_ts_result.plot.side_effect = Exception("TS plot error")
        
        mock_break_result = Mock()
        mock_break_result.plot.side_effect = Exception("Break plot error")
        
        context = {
            'has_timeseries': True,
            'timeseries': {
                'result': mock_ts_result,
                'is_explained': False
            },
            'has_breaks': True,
            'breaks': {
                'result': mock_break_result,
                'is_explained': False
            }
        }
        
        plots = formatter._generate_plots(context)
        
        # Should handle errors gracefully
        assert 'timeseries_plot_html' in plots
        assert 'breaks_plot_html' in plots
        assert plots['timeseries_plot_html'].startswith('<p>Error generating')
        assert plots['breaks_plot_html'].startswith('<p>Error generating')
    
    @patch('structural_break_analyzer.narrative.formatters.html_formatter.Environment')
    def test_generate_report_full_workflow(self, mock_env):
        """Test the full report generation workflow."""
        # Setup mocks
        mock_template = Mock()
        mock_template.render.return_value = "<html><body>Test Report</body></html>"
        
        mock_env_instance = Mock()
        mock_env_instance.get_template.return_value = mock_template
        mock_env.return_value = mock_env_instance
        
        formatter = HTMLFormatter()
        
        context = {
            'title': 'Test Report',
            'has_timeseries': True,
            'timeseries': {
                'result': MockTimeSeriesResult(),
                'is_explained': False
            },
            'has_breaks': False
        }
        
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir)
            filename = 'test_report'
            
            result_path = formatter.generate_report(context, output_path, filename)
            
            # Check that file was created
            expected_path = output_path / 'test_report.html'
            assert result_path == expected_path
            assert result_path.exists()
            
            # Check file contents
            content = result_path.read_text(encoding='utf-8')
            assert content == "<html><body>Test Report</body></html>"
            
            # Check that template was called with enhanced context (including plots)
            mock_template.render.assert_called_once()
            render_args = mock_template.render.call_args[1]
            assert 'timeseries_plot_html' in render_args
    
    @patch('structural_break_analyzer.narrative.formatters.html_formatter.Environment')
    def test_generate_report_template_error_handling(self, mock_env):
        """Test error handling when template loading fails."""
        # Setup mock to raise an error
        mock_env_instance = Mock()
        mock_env_instance.get_template.side_effect = Exception("Template not found")
        mock_env.return_value = mock_env_instance
        
        formatter = HTMLFormatter()
        
        context = {
            'title': 'Test Report',
            'has_timeseries': False,
            'has_breaks': False
        }
        
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir)
            filename = 'test_report'
            
            # Should raise the template error
            with pytest.raises(Exception, match="Template not found"):
                formatter.generate_report(context, output_path, filename)
    
    def test_matplotlib_backend_configuration(self):
        """Test that matplotlib backend is set to 'Agg'."""
        formatter = HTMLFormatter()
        
        import matplotlib
        assert matplotlib.get_backend() == 'Agg'
    
    def test_plot_cleanup(self):
        """Test that matplotlib figures are properly closed to prevent memory leaks."""
        formatter = HTMLFormatter()
        
        # Mock plt.close to track calls
        with patch('structural_break_analyzer.narrative.formatters.html_formatter.plt.close') as mock_close:
            timeseries_context = {
                'result': MockTimeSeriesResult(),
                'is_explained': False
            }
            
            formatter._create_timeseries_plot(timeseries_context)
            
            # Should call plt.close() to clean up the figure
            mock_close.assert_called_once()
    
    def test_base64_encoding_integrity(self):
        """Test that base64 encoding produces valid, consistent results."""
        formatter = HTMLFormatter()
        
        # Create identical figures
        import matplotlib.pyplot as plt
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        ax1.plot([1, 2, 3], [1, 4, 9])
        ax1.set_title('Test Plot')
        
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.plot([1, 2, 3], [1, 4, 9])
        ax2.set_title('Test Plot')
        
        # Convert both to base64
        base64_1 = formatter._fig_to_base64(fig1)
        base64_2 = formatter._fig_to_base64(fig2)
        
        plt.close(fig1)
        plt.close(fig2)
        
        # Both should be valid base64 strings
        assert isinstance(base64_1, str) and len(base64_1) > 0
        assert isinstance(base64_2, str) and len(base64_2) > 0
        
        # Verify they can be decoded
        try:
            base64.b64decode(base64_1)
            base64.b64decode(base64_2)
        except Exception:
            pytest.fail("Generated base64 strings are not valid")
    
    def test_unicode_handling_in_plots(self):
        """Test handling of unicode characters in plot titles and labels."""
        formatter = HTMLFormatter()
        
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([1, 2, 3], [1, 2, 3])
        ax.set_title('Test Plot with Unicode: ⚡ 📊 🔍')
        ax.set_xlabel('Time (μs)')
        ax.set_ylabel('Value (€)')
        
        # Should handle unicode without errors
        base64_str = formatter._fig_to_base64(fig)
        plt.close(fig)
        
        assert isinstance(base64_str, str)
        assert len(base64_str) > 0