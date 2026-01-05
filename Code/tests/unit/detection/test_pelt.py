"""
Tests for PeltDetector.
"""

import types
import pytest
import numpy as np
import pandas as pd

from structural_break_analyzer.detection.changepoint.pelt import PeltDetector
from structural_break_analyzer.detection.base import DetectionResult, BreakPoint


def _install_fake_ruptures(monkeypatch, breakplan=None):
    """Install a fake 'ruptures' module into sys.modules.

    breakplan: optional callable taking (mode, n, pen) and returning a list of break indices
               including the trailing n if desired. mode is 'n_bkps' or 'pen'.
    """
    module = types.ModuleType("ruptures")

    class FakePelt:
        def __init__(self, model=None, min_size=None, jump=1):
            self.model = model
            self.min_size = min_size
            self.jump = jump
            self._n = None

        def fit(self, X):
            # X can be (n,) or (n, k)
            self._n = len(X)
            return self

        def predict(self, *args, **kwargs):
            n = self._n or 0
            # Prefer explicit args via kwargs just like ruptures
            if "n_bkps" in kwargs and kwargs["n_bkps"] is not None:
                nb = int(kwargs["n_bkps"])
                mode = "n_bkps"
            else:
                # ruptures uses 'pen' keyword for penalty
                _ = kwargs.get("pen", None)
                mode = "pen"
                nb = None

            if breakplan:
                return breakplan(mode, n, kwargs.get("pen", None))

            # Sensible deterministic defaults if no plan provided
            if mode == "n_bkps":
                # place equally spaced internal breakpoints
                if nb is None or nb <= 0:
                    return [n]
                step = n // (nb + 1)
                cuts = [step * (i + 1) for i in range(nb)] + [n]
                return cuts
            else:
                # penalty path: return a single mid break plus trailing n
                return [n // 2, n]

    module.Pelt = FakePelt
    monkeypatch.setitem(__import__("sys").modules, "ruptures", module)
    return module


class TestPeltDetector:
    def test_initialization_defaults(self, monkeypatch):
        _install_fake_ruptures(monkeypatch)
        det = PeltDetector()

        assert det.params["model"] == "l2"
        assert det.params["penalty"] is None
        assert det.params["n_bkps"] is None
        assert det.params["min_size"] is None
        assert det.params["jump"] == 1
        # Detector now reports a user-friendly snake_case name
        assert det.name == "pelt"

    def test_initialization_custom(self, monkeypatch):
        _install_fake_ruptures(monkeypatch)
        det = PeltDetector(model="rbf", penalty=10.0, n_bkps=None, min_size=5, jump=2)
        assert det.params["model"] == "rbf"
        assert det.params["penalty"] == 10.0
        assert det.params["n_bkps"] is None
        assert det.params["min_size"] == 5
        assert det.params["jump"] == 2

    def test_preprocess_basic(self, monkeypatch, sample_time_series):
        _install_fake_ruptures(monkeypatch)
        det = PeltDetector()
        arr, meta = det._preprocess(sample_time_series, "value")

        assert isinstance(arr, np.ndarray)
        # PELT preprocessing should preserve length (no differencing)
        assert len(arr) == len(sample_time_series)
        assert isinstance(meta, dict)
        assert meta.get("original_length") == len(sample_time_series)
        assert meta.get("final_length") == len(arr)
        assert isinstance(meta.get("transforms", []), list)

    def test_preprocess_with_missing_values(self, monkeypatch, time_series_with_missing_values):
        _install_fake_ruptures(monkeypatch)
        det = PeltDetector()
        arr, meta = det._preprocess(time_series_with_missing_values, "value")
        assert not np.any(np.isnan(arr))
        assert meta.get("original_length") == len(time_series_with_missing_values)
        assert isinstance(meta.get("transforms", []), list)

    def test_detect_breaks_n_bkps_mode(self, monkeypatch):
        _install_fake_ruptures(monkeypatch)
        det = PeltDetector(n_bkps=2)
        data = np.random.normal(0, 1, 100)
        # Should return two internal breakpoints (no trailing n)
        bkps = det._detect_breaks(data)
        assert isinstance(bkps, list)
        assert len(bkps) == 2
        assert all(0 < b < len(data) for b in bkps)
        assert bkps == sorted(bkps)

    def test_detect_breaks_penalty_mode(self, monkeypatch):
        _install_fake_ruptures(monkeypatch)
        det = PeltDetector(penalty=5.0)
        data = np.random.normal(0, 1, 80)
        bkps = det._detect_breaks(data)
        assert isinstance(bkps, list)
        # Our fake returns midpoint when using penalty
        assert bkps == [len(data) // 2]

    def test_detect_breaks_default_penalty(self, monkeypatch):
        # No penalty and no n_bkps -> default pen path; still returns mid by default fake
        _install_fake_ruptures(monkeypatch)
        det = PeltDetector()
        data = np.random.normal(0, 1, 120)
        bkps = det._detect_breaks(data)
        assert bkps == [len(data) // 2]

    def test_create_breakpoints_confidence(self, monkeypatch, time_series_with_break):
        _install_fake_ruptures(monkeypatch)
        det = PeltDetector()
        # processed_values with a clear step at 50 to yield high local z
        processed = np.concatenate([np.zeros(50), np.ones(50) * 5])
        bps = det._create_breakpoints(
            [50], time_series_with_break, processed, value_col="value", date_col="date"
        )
        assert len(bps) == 1
        bp = bps[0]
        assert 0.0 <= bp.confidence <= 1.0
        assert isinstance(bp.statistics, dict)
        assert "local_z" in bp.statistics

    def test_calculate_statistics_segments(self, monkeypatch):
        _install_fake_ruptures(monkeypatch)
        det = PeltDetector(model="l1", penalty=3.5, min_size=10, jump=2)
        data = np.concatenate([np.zeros(40), np.ones(40), np.zeros(40)])
        preprocess_meta = {"example": True}
        stats = det._calculate_statistics(data, [40, 80], preprocess_meta)
        assert stats["algorithm"] == "PELT"
        assert stats["model"] == "l1"
        assert stats["penalty"] == 3.5
        assert stats["min_size"] == 10
        assert stats["jump"] == 2
        assert "segments" in stats and len(stats["segments"]) == 3
        for seg in stats["segments"]:
            assert set(["start", "end", "mean", "std", "length"]).issubset(seg.keys())

    def test_full_pipeline_with_fake_backend(self, monkeypatch, time_series_with_multiple_breaks):
        # Configure fake ruptures to return two breaks at 50 and 100
        def plan(mode, n, pen):
            return [50, 100, n]

        _install_fake_ruptures(monkeypatch, breakplan=plan)
        det = PeltDetector(n_bkps=2)
        res = det.detect(time_series_with_multiple_breaks)

        assert isinstance(res, DetectionResult)
        assert res.method == "pelt"
        assert res.n_breaks == 2
        assert all(isinstance(bp, BreakPoint) for bp in res.breaks)
        assert hasattr(res, "preprocessed_data") and res.preprocessed_data is not None

    def test_edge_filter_trailing_n(self, monkeypatch):
        # Ensure trailing n is filtered out of returned indices
        def plan(mode, n, pen):
            return [n]

        _install_fake_ruptures(monkeypatch, breakplan=plan)
        det = PeltDetector(n_bkps=1)
        data = np.random.normal(0, 1, 60)
        bkps = det._detect_breaks(data)
        assert bkps == []
