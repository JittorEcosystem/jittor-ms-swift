import numpy as np
import pytest

from tools.mimo_projection_fixture import _ranking


def test_ranking_preserves_scores_and_reports_ties():
    scores = np.array([-1, 9, 9, 8], dtype=np.float32)
    before = scores.copy()
    assert _ranking(scores) == {'top': [1, 2], 'scores': [9, 9], 'gap': 0}
    np.testing.assert_array_equal(scores, before)
    assert _ranking(np.array([5, 8, 7.75], dtype=np.float32))['gap'] == 0.25


def test_nonfinite_projection_cannot_supply_a_ranking():
    with pytest.raises(AssertionError):
        _ranking(np.array([1, np.nan], dtype=np.float32))
