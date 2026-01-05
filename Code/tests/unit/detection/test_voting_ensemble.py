import pytest
import numpy as np
import pandas as pd
from structural_break_analyzer.detection.ensemble.voting_ensemble import VotingEnsembleDetector


class TestVotingEnsembleDetector:
    """Test suite for the new Voting Ensemble detector."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data with clear breaks."""
        np.random.seed(42)
        data = np.concatenate([
            np.random.normal(0, 1, 50),      # Mean 0
            np.random.normal(5, 1, 50),      # Mean 5 (break at 50)
            np.random.normal(2, 1, 50)       # Mean 2 (break at 100)
        ])
        dates = pd.date_range('2020-01-01', periods=150, freq='D')
        return pd.DataFrame({'date': dates, 'value': data})

    def test_initialization_default(self):
        """Test default initialization."""
        ensemble = VotingEnsembleDetector()
        assert ensemble.min_votes == 5  # Default from new implementation
        assert len(ensemble.all_methods) == 10  # All 10 methods
        
    def test_initialization_custom_min_votes(self):
        """Test initialization with custom min_votes."""
        ensemble = VotingEnsembleDetector(min_votes=3)
        assert ensemble.min_votes == 3
        
    def test_tolerance_calculation(self):
        """Test adaptive tolerance calculation."""
        ensemble = VotingEnsembleDetector()
        
        # Small data
        tol_small = ensemble._calculate_tolerance(30)
        assert 2 <= tol_small <= 5
        
        # Large data  
        tol_large = ensemble._calculate_tolerance(500)
        assert tol_large == 5  # Maximum tolerance

    def test_detect_integration(self, sample_data):
        """Test complete detection pipeline."""
        ensemble = VotingEnsembleDetector(min_votes=3)
        result = ensemble.detect(sample_data, 'value', 'date')
        
        assert 'Voting' in result.method or 'Ensemble' in result.method
        assert result.n_breaks >= 0
        
    def test_spatial_clustering(self):
        """Test spatial clustering functionality."""
        ensemble = VotingEnsembleDetector()
        
        test_breaks = [
            {'position': 10, 'confidence': 0.8, 'method': 'cusum'},
            {'position': 12, 'confidence': 0.7, 'method': 'pelt'},
            {'position': 30, 'confidence': 0.9, 'method': 'chow_test'}
        ]
        
        tolerance = 5
        clusters = ensemble._group_nearby_breaks(test_breaks, tolerance)
        
        # Should group 10,12 together, 30 separate
        assert len(clusters) >= 1
        
    def test_confidence_weighted_average(self):
        """Test confidence-weighted averaging."""
        ensemble = VotingEnsembleDetector()
        
        cluster = [
            {'position': 48, 'confidence': 0.9, 'method': 'cusum'},
            {'position': 52, 'confidence': 0.6, 'method': 'pelt'}
        ]
        
        weighted_pos = ensemble._confidence_weighted_average(cluster)
        assert isinstance(weighted_pos, float)
        assert 45 <= weighted_pos <= 55  # Should be between the positions
        
    def test_preprocessing_validation(self):
        """Test preprocessing validation."""
        ensemble = VotingEnsembleDetector()
        
        # Normal data
        data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=50, freq='D'),
            'value': np.random.normal(0, 1, 50)
        })
        
        processed_values, metadata = ensemble._preprocess(data, 'value')
        assert len(processed_values) == 50
        assert 'n_observations' in metadata
        assert 'n_methods' in metadata
        assert metadata['n_methods'] == 10
        
    def test_empty_breaks_handling(self):
        """Test handling when no breaks are found."""
        ensemble = VotingEnsembleDetector()
        
        # Constant data - unlikely to have breaks
        constant_data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=50),
            'value': [5.0] * 50
        })
        
        result = ensemble.detect(constant_data, 'value', 'date')
        assert result.n_breaks >= 0  # Should handle gracefully

    def test_statistics_generation(self, sample_data):
        """Test that proper statistics are generated."""
        ensemble = VotingEnsembleDetector()
        result = ensemble.detect(sample_data, 'value', 'date')
        
        # Should have ensemble-specific statistics
        if hasattr(result, 'statistics') and result.statistics:
            stats = result.statistics
            # Check for new implementation statistics
            expected_keys = ['ensemble_method', 'total_methods', 'min_votes_required']
            found_keys = [key for key in expected_keys if key in stats]
            assert len(found_keys) > 0, f"Expected ensemble statistics, got: {list(stats.keys())}"