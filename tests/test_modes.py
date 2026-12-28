"""
Tests for compression mode selection.
"""

import pytest

from zfpbind.modes import EXPERT_DEFAULTS, MODES, resolve_mode


class TestResolveMode:
    """
    Tests for :func:`zfpbind.modes.resolve_mode`.
    """

    @pytest.mark.parametrize(
        "kwargs, mode, params",
        [
            ({"rate": 8}, "fixed-rate", {"rate": 8.0}),
            ({"precision": 16}, "fixed-precision", {"precision": 16}),
            ({"tolerance": 1e-3}, "fixed-accuracy", {"tolerance": 1e-3}),
            ({"reversible": True}, "reversible", {}),
        ],
    )
    def test_simple_modes(self, kwargs, mode, params):
        """
        Each simple mode is selected by its keyword.
        """
        assert resolve_mode(**kwargs) == (mode, params)

    def test_expert_fills_defaults(self):
        """
        Expert parameters left out take zfp's defaults.
        """
        mode, params = resolve_mode(maxprec=12)
        assert mode == "expert"
        assert params == {**EXPERT_DEFAULTS, "maxprec": 12}

    @pytest.mark.parametrize(
        "kwargs",
        [{}, {"rate": 8, "precision": 4}, {"tolerance": 1, "reversible": True}],
    )
    def test_requires_exactly_one_mode(self, kwargs):
        """
        Selecting zero or several modes is an error.
        """
        with pytest.raises(ValueError, match="exactly one"):
            resolve_mode(**kwargs)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"rate": 0},
            {"rate": -1},
            {"precision": 0},
            {"precision": 65},
            {"tolerance": -1.0},
            {"maxbits": -1},
        ],
    )
    def test_invalid_values(self, kwargs):
        """
        Out of range parameters are rejected.
        """
        with pytest.raises(ValueError):
            resolve_mode(**kwargs)

    def test_mode_names(self):
        """
        All five zfp modes are listed.
        """
        assert len(MODES) == 5
