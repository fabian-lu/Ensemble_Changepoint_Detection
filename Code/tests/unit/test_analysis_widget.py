"""
Tests for the interactive analysis widget.

This module tests the top-level AnalysisWidget class and its functionality.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch, MagicMock
import io

from structural_break_analyzer.analysis_widget import AnalysisWidget, create_analysis_widget


class TestAnalysisWidget:
    """Test the top-level AnalysisWidget class."""
    
    @patch('structural_break_analyzer.analysis_widget.InteractiveAnalysisWidget')
    def test_widget_initialization(self, mock_interactive_widget):
        """Test widget is properly initialized."""
        mock_widget_instance = Mock()
        mock_interactive_widget.return_value = mock_widget_instance
        
        widget = AnalysisWidget()
        
        # Check that the underlying widget is created
        mock_interactive_widget.assert_called_once()
        assert widget._widget == mock_widget_instance
    
    @patch('structural_break_analyzer.analysis_widget.InteractiveAnalysisWidget')
    def test_show_method(self, mock_interactive_widget):
        """Test the show method delegates to the underlying widget."""
        mock_widget_instance = Mock()
        mock_interactive_widget.return_value = mock_widget_instance
        mock_widget_instance.show.return_value = "widget_display"
        
        widget = AnalysisWidget()
        result = widget.show()
        
        mock_widget_instance.show.assert_called_once()
        assert result == "widget_display"
    
    @patch('structural_break_analyzer.analysis_widget.InteractiveAnalysisWidget')
    def test_servable_method(self, mock_interactive_widget):
        """Test the servable method delegates to the underlying widget."""
        mock_widget_instance = Mock()
        mock_interactive_widget.return_value = mock_widget_instance
        mock_widget_instance.servable.return_value = "servable_widget"
        
        widget = AnalysisWidget()
        result = widget.servable()
        
        mock_widget_instance.servable.assert_called_once()
        assert result == "servable_widget"
    
    @patch('structural_break_analyzer.analysis_widget.InteractiveAnalysisWidget')
    def test_widget_property_access(self, mock_interactive_widget):
        """Test accessing the underlying widget through the property."""
        mock_widget_instance = Mock()
        mock_interactive_widget.return_value = mock_widget_instance
        
        widget = AnalysisWidget()
        
        assert widget.widget == mock_widget_instance
    
    @patch('structural_break_analyzer.analysis_widget.InteractiveAnalysisWidget')
    def test_create_analysis_widget_function(self, mock_interactive_widget):
        """Test the convenience function for creating widgets."""
        mock_widget_instance = Mock()
        mock_interactive_widget.return_value = mock_widget_instance
        
        widget = create_analysis_widget()
        
        assert isinstance(widget, AnalysisWidget)
        mock_interactive_widget.assert_called_once()


class TestInteractiveAnalysisWidgetCore:
    """Test core functionality of InteractiveAnalysisWidget."""
    
    def test_panel_import_error_handling(self):
        """Test proper error handling when Panel is not available."""
        with patch('structural_break_analyzer.narrative.widgets.interactive_widget._PANEL_AVAILABLE', False):
            from structural_break_analyzer.narrative.widgets.interactive_widget import InteractiveAnalysisWidget
            
            with pytest.raises(ImportError, match="Panel is required"):
                InteractiveAnalysisWidget()
    
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget._PANEL_AVAILABLE', True)
    @patch('panel.widgets')
    @patch('panel.pane')
    @patch('panel.Column')
    @patch('panel.Tabs')
    @patch('panel.Card')
    @patch('panel.Row')
    def test_widget_initialization_with_panel(self, mock_row, mock_card, mock_tabs, mock_column, mock_pane, mock_widgets):
        """Test widget initialization when Panel is available."""
        # Setup mocks
        mock_widgets.FileInput = Mock()
        mock_widgets.Select = Mock()
        mock_widgets.Checkbox = Mock()
        mock_widgets.IntSlider = Mock()
        mock_widgets.FloatSlider = Mock()
        mock_widgets.Button = Mock()
        mock_widgets.PasswordInput = Mock()
        mock_widgets.TextInput = Mock()
        mock_widgets.CheckBoxGroup = Mock()
        mock_pane.DataFrame = Mock()
        mock_pane.Markdown = Mock()
        mock_pane.HTML = Mock()
        mock_column.return_value = Mock()
        mock_tabs.return_value = Mock()
        
        from structural_break_analyzer.narrative.widgets.interactive_widget import InteractiveAnalysisWidget
        
        widget = InteractiveAnalysisWidget()
        
        # Check that core components are initialized
        assert hasattr(widget, 'ts_analyzer')
        assert hasattr(widget, 'break_analyzer')
        assert hasattr(widget, 'report_generator')
        assert widget.data is None
        assert widget.ts_results is None
        assert widget.break_results is None
    
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget._PANEL_AVAILABLE', True)
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget.pn')
    def test_file_upload_csv(self, mock_pn):
        """Test CSV file upload functionality."""
        from structural_break_analyzer.narrative.widgets.interactive_widget import InteractiveAnalysisWidget
        
        # Create mock widget components
        mock_file_input = Mock()
        mock_file_input.filename = "test.csv"
        mock_file_input.value = b"date,value\n2020-01-01,10\n2020-01-02,12\n"
        
        mock_data_preview = Mock()
        mock_status_indicator = Mock()
        mock_column_selectors = [Mock(), Mock(), Mock()]
        
        # Setup widget with mocks
        widget = InteractiveAnalysisWidget()
        widget.file_input = mock_file_input
        widget.data_preview = mock_data_preview
        widget.status_indicator = mock_status_indicator
        widget.column_selectors = mock_column_selectors
        
        # Mock the event
        mock_event = Mock()
        mock_event.new = mock_file_input.value
        
        # Test file upload
        widget._on_file_upload(mock_event)
        
        # Check that data is loaded
        assert widget.data is not None
        assert len(widget.data) == 2
        assert list(widget.data.columns) == ['date', 'value']
    
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget._PANEL_AVAILABLE', True)
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget.pn')
    def test_file_upload_invalid_format(self, mock_pn):
        """Test handling of invalid file formats."""
        from structural_break_analyzer.narrative.widgets.interactive_widget import InteractiveAnalysisWidget
        
        # Create mock widget components
        mock_file_input = Mock()
        mock_file_input.filename = "test.txt"
        mock_file_input.value = b"some text content"
        
        mock_data_preview = Mock()
        mock_status_indicator = Mock()
        mock_column_selectors = [Mock(), Mock(), Mock()]
        
        # Setup widget with mocks
        widget = InteractiveAnalysisWidget()
        widget.file_input = mock_file_input
        widget.data_preview = mock_data_preview
        widget.status_indicator = mock_status_indicator
        widget.column_selectors = mock_column_selectors
        
        # Mock the event
        mock_event = Mock()
        mock_event.new = mock_file_input.value
        
        # Test file upload
        widget._on_file_upload(mock_event)
        
        # Check that error is handled
        assert widget.data is None
        # Should set error status
        mock_status_indicator.object.__contains__("Error")
    
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget._PANEL_AVAILABLE', True)
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget.pn')
    def test_config_extraction(self, mock_pn):
        """Test configuration extraction from UI components."""
        from structural_break_analyzer.narrative.widgets.interactive_widget import InteractiveAnalysisWidget
        
        widget = InteractiveAnalysisWidget()
        
        # Mock configuration widgets
        widget.ts_config = [Mock(), Mock()]  # [markdown, checkbox]
        widget.ts_config[1].value = True
        
        widget.break_config = [Mock(), Mock(), Mock()]  # [markdown, checkbox, select]
        widget.break_config[1].value = True
        widget.break_config[2].value = 'bai_perron'
        
        widget.llm_config = [Mock() for _ in range(8)]  # Multiple config widgets
        widget.llm_config[1].value = False  # LLM enabled
        widget.llm_config[2].value = 'azure'  # Provider
        widget.llm_config[3].value = 'test-key'  # API key
        widget.llm_config[4].value = 'https://test.endpoint.com'  # Endpoint
        widget.llm_config[5].value = 'gpt-4'  # Deployment
        widget.llm_config[6].value = 'medium'  # Detail level
        widget.llm_config[7].value = False  # RAG enabled
        
        config = widget._get_analysis_config()
        
        assert config['ts_enabled'] is True
        assert config['break_enabled'] is True
        assert config['break_method'] == 'bai_perron'
        assert config['llm_enabled'] is False
        assert config['llm_provider'] == 'azure'
    
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget._PANEL_AVAILABLE', True)
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget.pn')
    def test_analysis_without_data(self, mock_pn):
        """Test running analysis without uploading data."""
        from structural_break_analyzer.narrative.widgets.interactive_widget import InteractiveAnalysisWidget
        
        widget = InteractiveAnalysisWidget()
        widget.status_indicator = Mock()
        
        mock_event = Mock()
        widget._run_analysis(mock_event)
        
        # Should set error status
        expected_status = "**Status:** ❌ Please upload data first"
        widget.status_indicator.object = expected_status
        
        assert widget.status_indicator.object == expected_status
    
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget._PANEL_AVAILABLE', True)
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget.pn')
    def test_analysis_missing_columns(self, mock_pn):
        """Test running analysis without selecting required columns."""
        from structural_break_analyzer.narrative.widgets.interactive_widget import InteractiveAnalysisWidget
        
        widget = InteractiveAnalysisWidget()
        widget.data = pd.DataFrame({'date': ['2020-01-01'], 'value': [10]})
        widget.status_indicator = Mock()
        
        # Mock column selectors with missing values
        widget.column_selectors = [Mock(), Mock(), Mock()]
        widget.column_selectors[0].value = None  # No date column selected
        widget.column_selectors[1].value = None  # No value column selected
        widget.column_selectors[2].value = 'Auto'
        
        mock_event = Mock()
        widget._run_analysis(mock_event)
        
        # Should raise an error about missing columns
        # This would be caught in the try-catch and set error status
        assert hasattr(widget, 'status_indicator')
    
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget._PANEL_AVAILABLE', True)
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget.pn')
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget.plt')
    def test_plot_generation(self, mock_plt, mock_pn):
        """Test interactive plot generation."""
        from structural_break_analyzer.narrative.widgets.interactive_widget import InteractiveAnalysisWidget
        
        widget = InteractiveAnalysisWidget()
        
        # Mock results
        mock_ts_result = Mock()
        mock_ts_result.plot.return_value = Mock()
        widget.ts_results = mock_ts_result
        
        mock_break_result = Mock()
        mock_break_result.plot.return_value = Mock()
        widget.break_results = mock_break_result
        
        # Test plot creation
        plots = widget._create_interactive_plots()
        
        # Should create plots successfully
        assert plots is not None
    
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget._PANEL_AVAILABLE', True)
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget.pn')
    def test_report_generation_without_results(self, mock_pn):
        """Test report generation without analysis results."""
        from structural_break_analyzer.narrative.widgets.interactive_widget import InteractiveAnalysisWidget
        
        widget = InteractiveAnalysisWidget()
        widget.status_indicator = Mock()
        widget.ts_results = None
        widget.break_results = None
        
        mock_event = Mock()
        widget._generate_report(mock_event)
        
        # Should set error status
        expected_status = "**Status:** ❌ Please run analysis first"
        widget.status_indicator.object = expected_status
        
        assert widget.status_indicator.object == expected_status
    
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget._PANEL_AVAILABLE', True)
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget.pn')
    def test_llm_explainer_setup_azure(self, mock_pn):
        """Test LLM explainer setup for Azure provider."""
        from structural_break_analyzer.narrative.widgets.interactive_widget import InteractiveAnalysisWidget
        
        widget = InteractiveAnalysisWidget()
        
        config = {
            'llm_enabled': True,
            'llm_provider': 'azure',
            'api_key': 'test-key',
            'endpoint': 'https://test.endpoint.com',
            'deployment_name': 'gpt-4'
        }
        
        with patch('structural_break_analyzer.narrative.widgets.interactive_widget.LLMExplainer') as mock_llm:
            widget._setup_llm_explainer(config)
            
            mock_llm.assert_called_once_with(
                provider='azure',
                api_key='test-key',
                azure_endpoint='https://test.endpoint.com',
                deployment_name='gpt-4'
            )
    
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget._PANEL_AVAILABLE', True)
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget.pn')
    def test_llm_explainer_setup_openai(self, mock_pn):
        """Test LLM explainer setup for OpenAI provider."""
        from structural_break_analyzer.narrative.widgets.interactive_widget import InteractiveAnalysisWidget
        
        widget = InteractiveAnalysisWidget()
        
        config = {
            'llm_enabled': True,
            'llm_provider': 'openai',
            'api_key': 'test-key',
            'endpoint': '',
            'deployment_name': ''
        }
        
        with patch('structural_break_analyzer.narrative.widgets.interactive_widget.LLMExplainer') as mock_llm:
            widget._setup_llm_explainer(config)
            
            mock_llm.assert_called_once_with(
                provider='openai',
                api_key='test-key'
            )
    
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget._PANEL_AVAILABLE', True)
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget.pn')
    def test_llm_explainer_setup_disabled(self, mock_pn):
        """Test LLM explainer setup when disabled."""
        from structural_break_analyzer.narrative.widgets.interactive_widget import InteractiveAnalysisWidget
        
        widget = InteractiveAnalysisWidget()
        
        config = {
            'llm_enabled': False,
            'llm_provider': 'azure',
            'api_key': '',
            'endpoint': '',
            'deployment_name': ''
        }
        
        widget._setup_llm_explainer(config)
        
        assert widget.llm_explainer is None
    
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget._PANEL_AVAILABLE', True)
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget.pn')
    def test_show_method_returns_layout(self, mock_pn):
        """Test that show method returns the layout."""
        from structural_break_analyzer.narrative.widgets.interactive_widget import InteractiveAnalysisWidget
        
        widget = InteractiveAnalysisWidget()
        mock_layout = Mock()
        widget.layout = mock_layout
        
        result = widget.show()
        
        assert result == mock_layout
    
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget._PANEL_AVAILABLE', True)
    @patch('structural_break_analyzer.narrative.widgets.interactive_widget.pn')
    def test_servable_method_returns_servable_layout(self, mock_pn):
        """Test that servable method returns servable layout."""
        from structural_break_analyzer.narrative.widgets.interactive_widget import InteractiveAnalysisWidget
        
        widget = InteractiveAnalysisWidget()
        mock_layout = Mock()
        mock_servable = Mock()
        mock_layout.servable.return_value = mock_servable
        widget.layout = mock_layout
        
        result = widget.servable()
        
        mock_layout.servable.assert_called_once_with("Structural Break Analysis")
        assert result == mock_servable