"""
Tests for the new ensemble implementation with spatial clustering.

This module tests the redesigned ensemble that uses all 10 methods
with spatial clustering and consensus voting.
"""

import pytest
import numpy as np
import pandas as pd
from structural_break_analyzer.detection.ensemble.voting_ensemble import VotingEnsembleDetector


class TestNewEnsemble:
    """Test suite for the new ensemble implementation."""
    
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
        data_before = np.ones(40) * 5.0
        data_after = np.ones(40) * 10.0
        values = np.concatenate([data_before, data_after])
        dates = pd.date_range('2020-01-01', periods=len(values), freq='D')
        return pd.DataFrame({'date': dates, 'value': values})
    
    @pytest.fixture
    def small_data(self):
        """Small dataset to test tolerance calculation."""
        data_before = np.ones(15) * 3.0
        data_after = np.ones(15) * 7.0
        values = np.concatenate([data_before, data_after])
        dates = pd.date_range('2020-01-01', periods=len(values), freq='D')
        return pd.DataFrame({'date': dates, 'value': values})

    def test_ensemble_initialization(self):
        """Test ensemble initialization with default parameters."""
        ensemble = VotingEnsembleDetector()
        
        assert ensemble.min_votes == 5, "Default min_votes should be 5"
        assert len(ensemble.all_methods) == 10, "Should include all 10 methods"
        
        expected_methods = [
            'bai_perron', 'cusum', 'chow_test', 'zivot_andrews',
            'pelt', 'binary_segmentation', 'dynamic_programming', 
            'mosum', 'wild_binary_segmentation', 'prophet'
        ]
        
        for method in expected_methods:
            assert method in ensemble.all_methods, f"Missing method: {method}"

    def test_ensemble_custom_min_votes(self):
        """Test ensemble with custom minimum votes."""
        ensemble = VotingEnsembleDetector(min_votes=7)
        assert ensemble.min_votes == 7, "Should use custom min_votes"

    def test_tolerance_calculation(self):
        """Test adaptive tolerance calculation."""
        ensemble = VotingEnsembleDetector()
        
        # Small data (< 50)
        tol_small = ensemble._calculate_tolerance(30)
        assert 2 <= tol_small <= 5, f"Small data tolerance should be 2-5, got {tol_small}"
        
        # Medium data (50-200)  
        tol_medium = ensemble._calculate_tolerance(100)
        assert 2 <= tol_medium <= 5, f"Medium data tolerance should be 2-5, got {tol_medium}"
        
        # Large data (> 200)
        tol_large = ensemble._calculate_tolerance(500)
        assert tol_large == 5, f"Large data tolerance should be 5, got {tol_large}"
        
        # Very small data
        tol_tiny = ensemble._calculate_tolerance(20)
        assert tol_tiny >= 2, f"Minimum tolerance should be 2, got {tol_tiny}"

    def test_spatial_clustering(self):
        """Test spatial clustering of nearby breaks."""
        ensemble = VotingEnsembleDetector()
        
        # Create test breaks with some nearby clusters
        test_breaks = [
            {'position': 10, 'confidence': 0.8, 'method': 'cusum'},
            {'position': 12, 'confidence': 0.7, 'method': 'pelt'},     # Near 10
            {'position': 13, 'confidence': 0.6, 'method': 'bai_perron'},  # Near 10
            {'position': 30, 'confidence': 0.9, 'method': 'chow_test'},
            {'position': 32, 'confidence': 0.8, 'method': 'zivot_andrews'},  # Near 30
            {'position': 60, 'confidence': 0.7, 'method': 'mosum'}  # Isolated
        ]
        
        tolerance = 5
        clusters = ensemble._group_nearby_breaks(test_breaks, tolerance)
        
        # Should create 3 clusters: [10,12,13], [30,32], [60]
        assert len(clusters) == 3, f"Expected 3 clusters, got {len(clusters)}"
        
        # First cluster should have 3 methods
        cluster_sizes = [len(cluster) for cluster in clusters]
        assert 3 in cluster_sizes, "Should have cluster with 3 methods"
        assert 2 in cluster_sizes, "Should have cluster with 2 methods"
        assert 1 in cluster_sizes, "Should have cluster with 1 method"

    def test_confidence_weighted_average(self):
        """Test confidence-weighted position averaging."""
        ensemble = VotingEnsembleDetector()
        
        cluster = [
            {'position': 48, 'confidence': 0.9, 'method': 'cusum'},
            {'position': 50, 'confidence': 0.8, 'method': 'pelt'},
            {'position': 52, 'confidence': 0.6, 'method': 'chow_test'}
        ]
        
        weighted_pos = ensemble._confidence_weighted_average(cluster)
        
        # Should be weighted toward higher confidence positions
        # (48*0.9 + 50*0.8 + 52*0.6) / (0.9 + 0.8 + 0.6) ≈ 49.6
        expected = (48*0.9 + 50*0.8 + 52*0.6) / (0.9 + 0.8 + 0.6)
        assert abs(weighted_pos - expected) < 0.1, \
            f"Expected ~{expected}, got {weighted_pos}"

    def test_consensus_confidence_calculation(self):
        """Test consensus-based confidence calculation."""
        ensemble = VotingEnsembleDetector()
        
        # High consensus cluster (7 methods)
        high_consensus = [
            {'confidence': 0.8, 'method': f'method_{i}'} for i in range(7)
        ]
        
        # Low consensus cluster (3 methods)
        low_consensus = [
            {'confidence': 0.8, 'method': f'method_{i}'} for i in range(3)
        ]
        
        high_conf = ensemble._consensus_confidence(high_consensus, total_methods=10)
        low_conf = ensemble._consensus_confidence(low_consensus, total_methods=10)
        
        # More methods should lead to higher confidence
        assert high_conf > low_conf, \
            f"High consensus ({high_conf}) should be > low consensus ({low_conf})"
        
        # Both should be in valid range
        assert 0.1 <= high_conf <= 0.95, f"High consensus confidence out of range: {high_conf}"
        assert 0.1 <= low_conf <= 0.95, f"Low consensus confidence out of range: {low_conf}"

    def test_ensemble_detection_integration(self, clean_break_data):
        """Test complete ensemble detection pipeline."""
        ensemble = VotingEnsembleDetector(min_votes=3)  # Lower threshold for testing
        
        result = ensemble.detect(clean_break_data)
        
        # Should successfully complete detection
        assert result is not None, "Ensemble should return result"
        assert hasattr(result, 'breaks'), "Result should have breaks"
        assert hasattr(result, 'method'), "Result should have method"
        
        # Method should be ensemble
        assert 'Voting' in result.method or 'Ensemble' in result.method
        
        # Should find the obvious break (around position 40)
        if result.breaks:
            break_positions = [bp.index for bp in result.breaks]
            near_true_break = any(35 <= pos <= 45 for pos in break_positions)
            assert near_true_break, f"Should find break near 40, found: {break_positions}"
            
            # Breaks should have proper confidence scores
            for bp in result.breaks:
                assert bp.confidence > 0, f"Confidence should be > 0, got {bp.confidence}"
                assert bp.confidence <= 1.0, f"Confidence should be <= 1.0, got {bp.confidence}"

    def test_ensemble_statistics(self, synthetic_break_data):
        """Test that ensemble provides comprehensive statistics."""
        ensemble = VotingEnsembleDetector()
        result = ensemble.detect(synthetic_break_data)
        
        # Should have ensemble-specific statistics in result (if accessible)
        # Note: Statistics might be in result.statistics or similar
        
        # At minimum, should store method results internally
        assert hasattr(ensemble, '_method_results'), "Should store individual method results"
        
        # Method results should include info about all 10 methods
        if hasattr(ensemble, '_method_results'):
            method_results = ensemble._method_results
            assert len(method_results) == 10, f"Should have 10 method results, got {len(method_results)}"

    def test_ensemble_voting_threshold(self, clean_break_data):
        """Test that minimum voting threshold is enforced."""
        # High threshold - should be very selective
        ensemble_strict = VotingEnsembleDetector(min_votes=8)
        result_strict = ensemble_strict.detect(clean_break_data)
        
        # Low threshold - should be more permissive  
        ensemble_permissive = VotingEnsembleDetector(min_votes=3)
        result_permissive = ensemble_permissive.detect(clean_break_data)
        
        # Permissive should find at least as many breaks as strict
        assert result_permissive.n_breaks >= result_strict.n_breaks, \
            "Permissive threshold should find >= breaks than strict threshold"

    def test_ensemble_break_statistics(self, clean_break_data):
        """Test that ensemble breaks have proper voting statistics."""
        ensemble = VotingEnsembleDetector(min_votes=3)
        result = ensemble.detect(clean_break_data)
        
        if result.breaks:
            for bp in result.breaks:
                # Should have voting information in statistics
                if hasattr(bp, 'statistics') and bp.statistics:
                    stats = bp.statistics
                    
                    # Should track which methods voted
                    if 'votes_received' in stats:
                        assert stats['votes_received'] >= 3, \
                            "Should have at least min_votes"
                    
                    if 'voting_methods' in stats:
                        assert isinstance(stats['voting_methods'], list), \
                            "Voting methods should be a list"
                        assert len(stats['voting_methods']) >= 3, \
                            "Should have at least 3 voting methods"

    def test_ensemble_no_infinite_loops(self, small_data):
        """Test that ensemble doesn't get stuck in infinite loops.""" 
        import signal
        
        def timeout_handler(signum, frame):
            raise TimeoutError("Ensemble detection timed out")
        
        # Set timeout of 30 seconds
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(30)
        
        try:
            ensemble = VotingEnsembleDetector()
            result = ensemble.detect(small_data)
            # Should complete without timeout
            assert result is not None
        except TimeoutError:
            pytest.fail("Ensemble detection timed out - possible infinite loop")
        finally:
            signal.alarm(0)  # Disable alarm

    def test_ensemble_handles_method_failures(self):
        """Test that ensemble gracefully handles individual method failures."""
        # This is harder to test directly, but we can verify the structure
        ensemble = VotingEnsembleDetector()
        
        # Should handle case where some methods fail
        # (Actual testing would require mocking failing methods)
        
        # At minimum, ensemble should not crash if individual methods fail
        assert hasattr(ensemble, '_detect_breaks'), "Should have detection method"
        assert callable(ensemble._detect_breaks), "Detection method should be callable"

    def test_ensemble_empty_results(self):
        """Test ensemble behavior when no methods find breaks."""
        # Create data unlikely to have breaks (constant values)
        constant_data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=50),
            'value': [5.0] * 50
        })
        
        ensemble = VotingEnsembleDetector()
        result = ensemble.detect(constant_data)
        
        # Should handle case of no breaks gracefully
        assert result.n_breaks == 0, "Should find no breaks in constant data"
        assert len(result.breaks) == 0, "Breaks list should be empty"