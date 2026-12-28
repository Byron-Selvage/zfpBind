"""
Shared helpers and fixtures for zfpBind tests.
"""

import numpy as np
import pytest


def smooth_array(shape, dtype=np.float64, seed=0):
    """
    Build a smooth random field in [-1, 1].
    """
    rng = np.random.default_rng(seed)
    data = rng.normal(size=shape)
    for axis in range(len(shape)):
        data = np.cumsum(data, axis=axis)
    data /= np.abs(data).max()
    return data.astype(dtype)


@pytest.fixture
def array_2d():
    """
    A smooth float64 2D array whose shape is not a multiple of zfp's block size.
    """
    return smooth_array((37, 53))
