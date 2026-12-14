"""Tests of :mod:`tastet.selection`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tastet.selection import select_structures


@pytest.mark.parametrize("method", ["kmedoids", "fps"])
def test_k_may_be_a_numpy_integer(method: str) -> None:
    x = np.random.default_rng(0).normal(size=(20, 4))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    meta = pd.DataFrame({"configuration_id": range(1, 21)})
    _, _, picks = select_structures(x @ x.T, meta, k=np.int64(3), method=method)
    assert len(picks) == 3
