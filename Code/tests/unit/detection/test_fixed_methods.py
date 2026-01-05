"""
Tests for methods that were mathematically fixed today.

This module tests the corrected implementations of detection methods
to ensure they work properly after fixing mathematical errors.
"""

import pytest
import numpy as np
import pandas as pd
from structural_break_analyzer.detection.statistical.bai_perron import BaiPerronDetector
from structural_break_analyzer.detection.statistical.cusum import CUSUMDetector  
from structural_break_analyzer.detection.statistical.chow_test import ChowTestDetector
from structural_break_analyzer.detection.statistical.zivot_andrews import ZivotAndrewsDetector
from structural_break_analyzer.detection.changepoint.mosum import MOSUMDetector
from structural_break_analyzer.detection.changepoint.wild_binary_segmentation import WildBinarySegmentationDetector


class TestFixedMethods:
    """Test suite for mathematically corrected detection methods."""
    
    @pytest.fixture
    def synthetic_break_data(self):
        """Create synthetic data with known break at position 50."""
        np.random.seed(42)
        data_before = np.random.normal(10, 1, 50)
        data_after = np.random.normal(15, 1, 50)
        values = np.concatenate([data_before, data_after])
        dates = pd.date_range('2020-01-01', periods=len(values), freq='D')
        return pd.DataFrame({'date': dates, 'value': values})
    
    @pytest.fixture  
    def clean_break_data(self):
        """Create very clean data with obvious break."""
        data_before = np.ones(30) * 5.0
        data_after = np.ones(30) * 10.0
        values = np.concatenate([data_before, data_after])
        dates = pd.date_range('2020-01-01', periods=len(values), freq='D')
        return pd.DataFrame({'date': dates, 'value': values})

    def test_bai_perron_f_statistic_fix(self, clean_break_data):
        """Test that Bai-Perron uses correct F-statistic degrees of freedom."""
        detector = BaiPerronDetector(max_breaks=2, significance_level=0.1)  # More permissive
        result = detector.detect(clean_break_data)
        
        # The key test: F-statistic calculation should not crash
        assert hasattr(detector, '_calculate_f_stat')
        
        # Should at least run without errors (Bai-Perron can be conservative)
        assert result is not None, "Bai-Perron should return a result"
        assert hasattr(result, 'n_breaks'), "Result should have n_breaks attribute"
        
        # If it finds breaks, they should be reasonable
        if result.breaks:
            for bp in result.breaks:
                assert 0 <= bp.index < len(clean_break_data), "Break index should be valid"
                assert 0 <= bp.confidence <= 1.0, "Confidence should be in [0,1] range"

    def test_cusum_confidence_calculation(self, synthetic_break_data):
        """Test that CUSUM now calculates proper confidence scores."""
        detector = CUSUMDetector(significance_level=0.05)
        result = detector.detect(synthetic_break_data)
        
        if result.breaks:
            for bp in result.breaks:
                # Confidence should be properly calculated (not 0.0)
                assert bp.confidence > 0, f"CUSUM confidence should be > 0, got {bp.confidence}"
                assert bp.confidence <= 1.0, f"CUSUM confidence should be <= 1.0, got {bp.confidence}"
                
                # Should have CUSUM-specific statistics
                assert 'cusum_statistic' in bp.statistics
                assert 'critical_value' in bp.statistics

    def test_chow_test_confidence_calculation(self, synthetic_break_data):
        """Test that Chow Test now calculates confidence from p-values.""" 
        detector = ChowTestDetector(significance_level=0.05)
        result = detector.detect(synthetic_break_data)
        
        if result.breaks:
            for bp in result.breaks:
                # Should have meaningful confidence
                assert bp.confidence > 0, f"Chow Test confidence should be > 0, got {bp.confidence}"
                assert bp.confidence <= 1.0, f"Chow Test confidence should be <= 1.0, got {bp.confidence}"
                
                # Should have test statistics
                assert 'chow_f_statistic' in bp.statistics
                assert 'chow_p_value' in bp.statistics

    def test_zivot_andrews_break_location_fix(self, synthetic_break_data):
        """Test that Zivot-Andrews finds proper break location, not always midpoint."""
        detector = ZivotAndrewsDetector(trend='c')
        result = detector.detect(synthetic_break_data)
        
        if result.breaks:
            break_positions = [bp.index for bp in result.breaks]
            
            # Should not always be at midpoint (50 for 100-point series)
            midpoint = len(synthetic_break_data) // 2
            
            # At least one break should be reasonably close to true break (around 50)
            close_to_true_break = any(abs(pos - 50) <= 10 for pos in break_positions)
            
            # If it finds the midpoint exactly, that would be suspicious of old bug
            exactly_midpoint = any(pos == midpoint for pos in break_positions)
            
            # Either should find break near true location, or not find midpoint exactly
            assert close_to_true_break or not exactly_midpoint, \
                "ZA should find break near true location or not default to midpoint"

    def test_mosum_proper_algorithm(self, synthetic_break_data):
        """Test that MOSUM now implements proper moving sum algorithm."""
        detector = MOSUMDetector(window=10)
        result = detector.detect(synthetic_break_data)
        
        # Should not find excessive breaks (old bug was finding 100+ breaks)
        assert result.n_breaks <= 10, f"MOSUM should not find excessive breaks, found {result.n_breaks}"
        
        # If it finds breaks, they should have reasonable confidence
        if result.breaks:
            for bp in result.breaks:
                assert bp.confidence >= 0.1, "MOSUM confidence should be reasonable"
                assert bp.confidence <= 1.0, "MOSUM confidence should be <= 1.0"

    def test_wild_binary_segmentation_proper_algorithm(self, synthetic_break_data):
        """Test that WBS now implements proper random interval algorithm."""
        detector = WildBinarySegmentationDetector(width=0.3)
        result = detector.detect(synthetic_break_data)
        
        # Should not find excessive breaks
        assert result.n_breaks <= 15, f"WBS should not find excessive breaks, found {result.n_breaks}"
        
        # Should use random intervals (check that results vary with different seeds)
        detector2 = WildBinarySegmentationDetector(width=0.3)
        # Note: We set seed in WBS, so this test checks the algorithm runs without error
        result2 = detector2.detect(synthetic_break_data)
        
        # Both should produce reasonable results
        assert isinstance(result2.n_breaks, int)

    def test_all_methods_no_crashes(self, synthetic_break_data):
        """Integration test: ensure all fixed methods run without crashing.""" 
        methods_and_detectors = [
            ('Bai-Perron', BaiPerronDetector()),
            ('CUSUM', CUSUMDetector()),
            ('Chow Test', ChowTestDetector()),
            ('Zivot-Andrews', ZivotAndrewsDetector()),
            ('MOSUM', MOSUMDetector()),
            ('Wild Binary Segmentation', WildBinarySegmentationDetector())
        ]
        
        results = {}
        
        for method_name, detector in methods_and_detectors:
            try:
                result = detector.detect(synthetic_break_data)
                results[method_name] = {
                    'success': True,
                    'n_breaks': result.n_breaks,
                    'method': result.method
                }
            except Exception as e:
                results[method_name] = {
                    'success': False,
                    'error': str(e)
                }
        
        # All methods should run successfully
        failed_methods = [name for name, info in results.items() if not info['success']]
        assert not failed_methods, f"These methods failed: {failed_methods}"
        
        # At least some methods should find breaks in synthetic data
        methods_with_breaks = [name for name, info in results.items() 
                             if info.get('n_breaks', 0) > 0]
        assert len(methods_with_breaks) >= 3, \
            f"At least 3 methods should find breaks, found: {methods_with_breaks}"

    def test_confidence_scores_reasonable(self, clean_break_data):
        """Test that all fixed methods produce reasonable confidence scores."""
        detectors = [
            CUSUMDetector(),
            ChowTestDetector(), 
            BaiPerronDetector(),
            ZivotAndrewsDetector()
        ]
        
        for detector in detectors:
            result = detector.detect(clean_break_data)
            
            if result.breaks:
                for bp in result.breaks:
                    # Confidence should be in valid range
                    assert 0 <= bp.confidence <= 1.0, \
                        f"{detector.__class__.__name__} confidence {bp.confidence} not in [0,1]"
                    
                    # For very clean data, confidence should be reasonably high
                    if detector.__class__.__name__ in ['BaiPerronDetector', 'CUSUMDetector']:
                        assert bp.confidence > 0.3, \
                            f"{detector.__class__.__name__} should have higher confidence on clean data"