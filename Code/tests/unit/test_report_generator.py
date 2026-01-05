"""
Tests for the report generator and formatters.

This module tests the ReportGenerator class and its various formatters.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from unittest.mock import Mock, patch, MagicMock
import tempfile
import shutil

from structural_break_analyzer.report_generator import ReportGenerator
from structural_break_analyzer.analyzer import TimeSeriesResult, BreakDetectionResult
from structural_break_analyzer.llm_explainer import ExplainedTimeSeriesResult, ExplainedBreakDetectionResult


class MockTimeSeriesResult:
    """Mock TimeSeriesResult for testing."""
    
    def __init__(self):
        self.data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=100),
            'value': np.random.randn(100)
        })
        self.value_col = 'value'
        self.date_col = 'date'
        self.features = {'mean': 0.1, 'std': 1.0}
    
    def summary(self):
        return "Mock time series analysis summary"
    
    def plot(self, figsize=(12, 8)):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(self.data['date'], self.data['value'])
        ax.set_title('Time Series Plot')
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
        self.breaks = [30, 70]
        self.break_dates = ['2020-01-31', '2020-03-11']
    
    def summary(self):
        return "Mock break detection summary"
    
    def plot(self, figsize=(14, 8)):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(self.data['date'], self.data['value'])
        for break_point in self.breaks:
            ax.axvline(x=break_point, color='red', linestyle='--', alpha=0.7)
        ax.set_title('Structural Breaks Plot')
        return fig


class MockExplainedTimeSeriesResult(ExplainedTimeSeriesResult):
    """Mock ExplainedTimeSeriesResult for testing."""
    
    def __init__(self):
        # Don't call super().__init__ to avoid real dependencies
        self.original_result = MockTimeSeriesResult()
        self.explanation = "This is a mock explanation of the time series."
    
    def summary(self):
        return f"{self.original_result.summary()}\n\nExplanation: {self.explanation}"


class MockExplainedBreakDetectionResult(ExplainedBreakDetectionResult):
    """Mock ExplainedBreakDetectionResult for testing."""
    
    def __init__(self):
        # Don't call super().__init__ to avoid real dependencies
        self.original_result = MockBreakDetectionResult()
        self.explanation = "This is a mock explanation of the structural breaks."
        self.rag_used = False
    
    def summary(self):
        return f"{self.original_result.summary()}\n\nExplanation: {self.explanation}"


class TestReportGenerator:
    """Test the ReportGenerator class."""
    
    def test_initialization(self):
        """Test ReportGenerator initialization."""
        generator = ReportGenerator()
        
        assert hasattr(generator, 'formatters')
        assert 'html' in generator.formatters
        assert 'pdf' in generator.formatters
        assert 'markdown' in generator.formatters
    
    def test_list_available_formats(self):
        """Test listing available output formats."""
        generator = ReportGenerator()
        formats = generator.list_available_formats()
        
        assert isinstance(formats, list)
        assert 'html' in formats
        assert 'pdf' in formats
        assert 'markdown' in formats
    
    def test_get_formatter_valid(self):
        """Test getting a valid formatter."""
        generator = ReportGenerator()
        formatter = generator.get_formatter('html')
        
        assert formatter is not None
        assert hasattr(formatter, 'generate_report')
    
    def test_get_formatter_invalid(self):
        """Test getting an invalid formatter raises error."""
        generator = ReportGenerator()
        
        with pytest.raises(ValueError, match="Unknown format"):
            generator.get_formatter('invalid_format')
    
    def test_generate_report_no_results(self):
        """Test generating report with no results raises error."""
        generator = ReportGenerator()
        
        with pytest.raises(ValueError, match="At least one of timeseries_result or break_result must be provided"):
            generator.generate_report()
    
    def test_generate_report_invalid_format(self):
        """Test generating report with invalid format raises error."""
        generator = ReportGenerator()
        ts_result = MockTimeSeriesResult()
        
        with pytest.raises(ValueError, match="Unknown format"):
            generator.generate_report(
                timeseries_result=ts_result,
                format='invalid_format'
            )
    
    @patch('structural_break_analyzer.report_generator.HTMLFormatter')
    def test_generate_report_html_only_timeseries(self, mock_html_formatter):
        """Test generating HTML report with only time series results."""
        # Setup mock formatter
        mock_formatter_instance = Mock()
        mock_formatter_instance.generate_report.return_value = Path('/tmp/test.html')
        mock_html_formatter.return_value = mock_formatter_instance
        
        generator = ReportGenerator()
        generator.formatters['html'] = mock_formatter_instance
        
        ts_result = MockTimeSeriesResult()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            result = generator.generate_report(
                timeseries_result=ts_result,
                format='html',
                output_path=temp_dir
            )
            
            assert 'html' in result
            mock_formatter_instance.generate_report.assert_called_once()
    
    @patch('structural_break_analyzer.report_generator.PDFFormatter')
    def test_generate_report_pdf_only_breaks(self, mock_pdf_formatter):
        """Test generating PDF report with only break detection results."""
        # Setup mock formatter
        mock_formatter_instance = Mock()
        mock_formatter_instance.generate_report.return_value = Path('/tmp/test.pdf')
        mock_pdf_formatter.return_value = mock_formatter_instance
        
        generator = ReportGenerator()
        generator.formatters['pdf'] = mock_formatter_instance
        
        break_result = MockBreakDetectionResult()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            result = generator.generate_report(
                break_result=break_result,
                format='pdf',
                output_path=temp_dir,
                fast_pdf=True
            )
            
            assert 'pdf' in result
            assert mock_formatter_instance.fast_mode is True
            mock_formatter_instance.generate_report.assert_called_once()
    
    @patch('structural_break_analyzer.report_generator.HTMLFormatter')
    @patch('structural_break_analyzer.report_generator.PDFFormatter')
    @patch('structural_break_analyzer.report_generator.MarkdownFormatter')
    def test_generate_report_multiple_formats(self, mock_md_formatter, mock_pdf_formatter, mock_html_formatter):
        """Test generating reports in multiple formats."""
        # Setup mock formatters
        mock_html_instance = Mock()
        mock_html_instance.generate_report.return_value = Path('/tmp/test.html')
        mock_html_formatter.return_value = mock_html_instance
        
        mock_pdf_instance = Mock()
        mock_pdf_instance.generate_report.return_value = Path('/tmp/test.pdf')
        mock_pdf_formatter.return_value = mock_pdf_instance
        
        mock_md_instance = Mock()
        mock_md_instance.generate_report.return_value = Path('/tmp/test.md')
        mock_md_formatter.return_value = mock_md_instance
        
        generator = ReportGenerator()
        generator.formatters['html'] = mock_html_instance
        generator.formatters['pdf'] = mock_pdf_instance
        generator.formatters['markdown'] = mock_md_instance
        
        ts_result = MockTimeSeriesResult()
        break_result = MockBreakDetectionResult()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            result = generator.generate_report(
                timeseries_result=ts_result,
                break_result=break_result,
                format=['html', 'pdf', 'markdown'],
                output_path=temp_dir
            )
            
            assert 'html' in result
            assert 'pdf' in result
            assert 'markdown' in result
            
            mock_html_instance.generate_report.assert_called_once()
            mock_pdf_instance.generate_report.assert_called_once()
            mock_md_instance.generate_report.assert_called_once()
    
    @patch('structural_break_analyzer.report_generator.HTMLFormatter')
    def test_generate_report_explained_results(self, mock_html_formatter):
        """Test generating report with explained results."""
        # Setup mock formatter
        mock_formatter_instance = Mock()
        mock_formatter_instance.generate_report.return_value = Path('/tmp/test.html')
        mock_html_formatter.return_value = mock_formatter_instance
        
        generator = ReportGenerator()
        generator.formatters['html'] = mock_formatter_instance
        
        explained_ts_result = MockExplainedTimeSeriesResult()
        explained_break_result = MockExplainedBreakDetectionResult()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            result = generator.generate_report(
                timeseries_result=explained_ts_result,
                break_result=explained_break_result,
                format='html',
                output_path=temp_dir
            )
            
            assert 'html' in result
            mock_formatter_instance.generate_report.assert_called_once()
            
            # Check context was prepared correctly
            call_args = mock_formatter_instance.generate_report.call_args[1]
            context = call_args['context']
            
            assert context['has_timeseries'] is True
            assert context['has_breaks'] is True
            assert context['timeseries']['is_explained'] is True
            assert context['breaks']['is_explained'] is True
            assert context['breaks']['rag_used'] is False
    
    def test_prepare_report_context_timeseries_only(self):
        """Test preparing report context with only time series data."""
        generator = ReportGenerator()
        ts_result = MockTimeSeriesResult()
        
        context = generator._prepare_report_context(
            timeseries_result=ts_result,
            break_result=None,
            title="Test Report"
        )
        
        assert context['title'] == "Test Report"
        assert context['has_timeseries'] is True
        assert context['has_breaks'] is False
        assert context['timeseries']['is_explained'] is False
        assert context['timeseries']['data_shape'] == ts_result.data.shape
        assert context['timeseries']['value_col'] == ts_result.value_col
    
    def test_prepare_report_context_breaks_only(self):
        """Test preparing report context with only break detection data."""
        generator = ReportGenerator()
        break_result = MockBreakDetectionResult()
        
        context = generator._prepare_report_context(
            timeseries_result=None,
            break_result=break_result,
            title="Break Analysis Report"
        )
        
        assert context['title'] == "Break Analysis Report"
        assert context['has_timeseries'] is False
        assert context['has_breaks'] is True
        assert context['breaks']['is_explained'] is False
        assert context['breaks']['n_breaks'] == break_result.n_breaks
        assert context['breaks']['method'] == break_result.method
    
    def test_prepare_report_context_explained_results(self):
        """Test preparing context with explained results."""
        generator = ReportGenerator()
        explained_ts_result = MockExplainedTimeSeriesResult()
        explained_break_result = MockExplainedBreakDetectionResult()
        
        context = generator._prepare_report_context(
            timeseries_result=explained_ts_result,
            break_result=explained_break_result,
            title="Enhanced Analysis Report"
        )
        
        assert context['has_timeseries'] is True
        assert context['has_breaks'] is True
        assert context['timeseries']['is_explained'] is True
        assert context['breaks']['is_explained'] is True
        assert context['timeseries']['data_shape'] == explained_ts_result.original_result.data.shape
        assert context['breaks']['n_breaks'] == explained_break_result.original_result.n_breaks
    
    @patch('structural_break_analyzer.report_generator.HTMLFormatter')
    def test_generate_report_filename_generation(self, mock_html_formatter):
        """Test automatic filename generation."""
        # Setup mock formatter
        mock_formatter_instance = Mock()
        mock_formatter_instance.generate_report.return_value = Path('/tmp/test.html')
        mock_html_formatter.return_value = mock_formatter_instance
        
        generator = ReportGenerator()
        generator.formatters['html'] = mock_formatter_instance
        
        ts_result = MockTimeSeriesResult()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch('structural_break_analyzer.report_generator.datetime') as mock_datetime:
                mock_datetime.now.return_value.strftime.return_value = "20250826_120000"
                
                result = generator.generate_report(
                    timeseries_result=ts_result,
                    format='html',
                    output_path=temp_dir
                )
                
                # Check that filename was auto-generated
                call_args = mock_formatter_instance.generate_report.call_args[1]
                filename = call_args['filename']
                assert filename == "structural_break_report_20250826_120000"
    
    @patch('structural_break_analyzer.report_generator.HTMLFormatter')
    def test_generate_report_custom_filename(self, mock_html_formatter):
        """Test using custom filename."""
        # Setup mock formatter
        mock_formatter_instance = Mock()
        mock_formatter_instance.generate_report.return_value = Path('/tmp/custom.html')
        mock_html_formatter.return_value = mock_formatter_instance
        
        generator = ReportGenerator()
        generator.formatters['html'] = mock_formatter_instance
        
        ts_result = MockTimeSeriesResult()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            result = generator.generate_report(
                timeseries_result=ts_result,
                format='html',
                output_path=temp_dir,
                filename='custom_report'
            )
            
            # Check that custom filename was used
            call_args = mock_formatter_instance.generate_report.call_args[1]
            filename = call_args['filename']
            assert filename == 'custom_report'
    
    @patch('structural_break_analyzer.report_generator.HTMLFormatter')
    def test_generate_report_formatter_error_handling(self, mock_html_formatter):
        """Test error handling when formatter fails."""
        # Setup mock formatter to raise an exception
        mock_formatter_instance = Mock()
        mock_formatter_instance.generate_report.side_effect = Exception("Formatter error")
        mock_html_formatter.return_value = mock_formatter_instance
        
        generator = ReportGenerator()
        generator.formatters['html'] = mock_formatter_instance
        
        ts_result = MockTimeSeriesResult()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            result = generator.generate_report(
                timeseries_result=ts_result,
                format='html',
                output_path=temp_dir
            )
            
            # Should handle error gracefully
            assert 'html' in result
            assert result['html'].startswith("Error:")
    
    @patch('structural_break_analyzer.report_generator.HTMLFormatter')
    def test_generate_report_template_params(self, mock_html_formatter):
        """Test passing template parameters to formatters."""
        # Setup mock formatter
        mock_formatter_instance = Mock()
        mock_formatter_instance.generate_report.return_value = Path('/tmp/test.html')
        mock_html_formatter.return_value = mock_formatter_instance
        
        generator = ReportGenerator()
        generator.formatters['html'] = mock_formatter_instance
        
        ts_result = MockTimeSeriesResult()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            result = generator.generate_report(
                timeseries_result=ts_result,
                format='html',
                output_path=temp_dir,
                custom_param="test_value",
                another_param=42
            )
            
            # Check that template params were passed
            call_args = mock_formatter_instance.generate_report.call_args[1]
            context = call_args['context']
            
            assert 'template_params' in context
            assert context['template_params']['custom_param'] == "test_value"
            assert context['template_params']['another_param'] == 42
    
    def test_generate_report_output_path_creation(self):
        """Test that output path is created if it doesn't exist."""
        generator = ReportGenerator()
        
        with tempfile.TemporaryDirectory() as base_temp_dir:
            # Create a nested path that doesn't exist
            output_path = Path(base_temp_dir) / "reports" / "2025" / "analysis"
            
            # Mock formatter
            mock_formatter = Mock()
            mock_formatter.generate_report.return_value = output_path / "test.html"
            generator.formatters['html'] = mock_formatter
            
            ts_result = MockTimeSeriesResult()
            
            result = generator.generate_report(
                timeseries_result=ts_result,
                format='html',
                output_path=output_path
            )
            
            # Check that path was created
            assert output_path.exists()
            assert output_path.is_dir()
    
    def test_context_datetime_field(self):
        """Test that context includes generated_at datetime."""
        generator = ReportGenerator()
        ts_result = MockTimeSeriesResult()
        
        before_call = datetime.now()
        
        context = generator._prepare_report_context(
            timeseries_result=ts_result,
            break_result=None,
            title="Test Report"
        )
        
        after_call = datetime.now()
        
        assert 'generated_at' in context
        assert isinstance(context['generated_at'], datetime)
        assert before_call <= context['generated_at'] <= after_call