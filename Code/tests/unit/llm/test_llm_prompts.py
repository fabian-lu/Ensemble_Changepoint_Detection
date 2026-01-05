import pytest
from datetime import datetime

from structural_break_analyzer.llm.prompts import (
    get_break_explanation_prompt,
    get_break_explanation_with_context
)


class TestPromptFunctions:
    def test_get_break_explanation_prompt_basic(self):
        before_stats = {'mean': 10.0, 'std': 1.5, 'trend': 'stable'}
        after_stats = {'mean': 15.0, 'std': 2.0, 'trend': 'increasing'}
        
        system_prompt, user_prompt = get_break_explanation_prompt(
            break_date="2020-02-20",
            confidence=0.95,
            magnitude=5.0,
            direction="increase",
            before_stats=before_stats,
            after_stats=after_stats,
            data_description="stock prices"
        )
        
        # Check system prompt
        assert "data analyst expert" in system_prompt
        assert "structural breaks" in system_prompt
        assert "time series analysis" in system_prompt
        
        # Check user prompt
        assert "2020-02-20" in user_prompt
        assert "95.0%" in user_prompt
        assert "5.00" in user_prompt
        assert "increase shift" in user_prompt
        assert "stock prices" in user_prompt
        assert "10.00" in user_prompt  # before mean
        assert "15.00" in user_prompt  # after mean
        assert "stable" in user_prompt
        assert "increasing" in user_prompt
        
        # Should return tuple
        assert isinstance(system_prompt, str)
        assert isinstance(user_prompt, str)

    def test_get_break_explanation_prompt_with_context(self):
        before_stats = {'mean': 100.0, 'std': 5.0, 'trend': 'decreasing'}
        after_stats = {'mean': 80.0, 'std': 3.0, 'trend': 'stable'}
        
        system_prompt, user_prompt = get_break_explanation_prompt(
            break_date="2021-03-15",
            confidence=0.87,
            magnitude=-20.0,
            direction="decrease",
            before_stats=before_stats,
            after_stats=after_stats,
            data_description="sales data",
            additional_context="COVID-19 lockdown implemented"
        )
        
        assert "2021-03-15" in user_prompt
        assert "87.0%" in user_prompt
        assert "-20.00" in user_prompt
        assert "decrease shift" in user_prompt
        assert "sales data" in user_prompt
        assert "COVID-19 lockdown implemented" in user_prompt
        assert "Additional Context:" in user_prompt

    def test_get_break_explanation_prompt_no_additional_context(self):
        before_stats = {'mean': 50.0, 'std': 2.0, 'trend': 'stable'}
        after_stats = {'mean': 55.0, 'std': 2.5, 'trend': 'stable'}
        
        system_prompt, user_prompt = get_break_explanation_prompt(
            break_date="2022-01-01",
            confidence=0.75,
            magnitude=5.0,
            direction="increase",
            before_stats=before_stats,
            after_stats=after_stats
        )
        
        # Should not include additional context section when empty
        assert "Additional Context:" not in user_prompt
        # Should use default data description
        assert "time series data" in user_prompt

    def test_get_break_explanation_with_context(self):
        break_info = {
            'date': '2020-06-01',
            'confidence': 0.92,
            'magnitude': 8.5,
            'direction': 'increase',
            'method': 'bai_perron'
        }
        
        statistical_context = {
            'before': {'mean': 45.0, 'std': 3.0, 'trend': 'stable'},
            'after': {'mean': 53.5, 'std': 4.0, 'trend': 'increasing'}
        }
        
        document_context = """
        Company XYZ announced a major product launch on June 1, 2020.
        The new product was expected to increase revenue by 15-20%.
        """
        
        system_prompt, user_prompt = get_break_explanation_with_context(
            break_info=break_info,
            statistical_context=statistical_context,
            document_context=document_context
        )
        
        # Check system prompt
        assert "data analyst expert" in system_prompt
        assert "relevant documents" in system_prompt
        assert "correlation and likely causation" in system_prompt
        
        # Check user prompt contains all information
        assert "2020-06-01" in user_prompt
        assert "0.92" in user_prompt
        assert "8.5" in user_prompt
        assert "increase" in user_prompt
        assert "bai_perron" in user_prompt
        assert "45.0" in user_prompt
        assert "53.5" in user_prompt
        assert "Company XYZ" in user_prompt
        assert "June 1, 2020" in user_prompt
        
        # Check structure
        assert "Break Information:" in user_prompt
        assert "Statistical Context:" in user_prompt
        assert "Relevant Documents:" in user_prompt

    def test_prompt_functions_handle_missing_stats(self):
        # Test with missing stats keys
        before_stats = {'mean': 10.0}  # Missing std and trend
        after_stats = {'std': 2.0}     # Missing mean and trend
        
        system_prompt, user_prompt = get_break_explanation_prompt(
            break_date="2023-01-01",
            confidence=0.8,
            magnitude=3.0,
            direction="increase",
            before_stats=before_stats,
            after_stats=after_stats
        )
        
        # Should handle missing keys gracefully with defaults
        assert "10.00" in user_prompt  # before mean
        assert "0.00" in user_prompt   # missing after mean -> 0
        assert "2.00" in user_prompt   # after std
        assert "stable" in user_prompt # default trend

    def test_prompt_formatting_consistency(self):
        before_stats = {'mean': 12.3456, 'std': 0.9876, 'trend': 'stable'}
        after_stats = {'mean': 15.6789, 'std': 1.2345, 'trend': 'increasing'}
        
        system_prompt, user_prompt = get_break_explanation_prompt(
            break_date="2020-01-01",
            confidence=0.9234,
            magnitude=3.3333,
            direction="increase",
            before_stats=before_stats,
            after_stats=after_stats
        )
        
        # Check number formatting consistency
        assert "92.3%" in user_prompt   # confidence to 1 decimal
        assert "3.33" in user_prompt    # magnitude to 2 decimals
        assert "12.35" in user_prompt   # before mean to 2 decimals
        assert "15.68" in user_prompt   # after mean to 2 decimals
        assert "0.99" in user_prompt    # before std to 2 decimals
        assert "1.23" in user_prompt    # after std to 2 decimals

    def test_return_types(self):
        before_stats = {'mean': 10.0, 'std': 1.0, 'trend': 'stable'}
        after_stats = {'mean': 12.0, 'std': 1.0, 'trend': 'stable'}
        
        result1 = get_break_explanation_prompt(
            "2020-01-01", 0.9, 2.0, "increase", before_stats, after_stats
        )
        
        break_info = {'date': '2020-01-01', 'confidence': 0.9}
        statistical_context = {'before': before_stats, 'after': after_stats}
        
        result2 = get_break_explanation_with_context(
            break_info, statistical_context, "test context"
        )
        
        # Both should return tuples of strings
        assert isinstance(result1, tuple)
        assert len(result1) == 2
        assert isinstance(result1[0], str)
        assert isinstance(result1[1], str)
        
        assert isinstance(result2, tuple)
        assert len(result2) == 2
        assert isinstance(result2[0], str)
        assert isinstance(result2[1], str)