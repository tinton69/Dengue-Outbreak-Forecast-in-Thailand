import numpy as np
import pytest

from dengue.metrics import coverage, interval_score, wis


def test_interval_score_inside_is_just_the_width():
    assert interval_score(10, 5, 20, alpha=0.5) == 15


def test_interval_score_penalises_a_miss_by_two_over_alpha():
    # 90% interval [5, 20], truth 25: width 15 + (2 / 0.1) * 5
    assert interval_score(25, 5, 20, alpha=0.1) == pytest.approx(115)


def test_wis_matches_hand_calculation():
    # quantiles 0.05, 0.25, 0.5, 0.75, 0.95 and truth 13
    q = np.array([[5, 8, 10, 12, 20]])
    is50 = (12 - 8) + 4 * (13 - 12)          # 8
    is90 = 20 - 5                            # 15
    expected = (0.5 * 3 + 0.25 * is50 + 0.05 * is90) / 2.5
    assert wis(np.array([13]), q)[0] == pytest.approx(expected)


def test_wis_of_a_perfect_point_forecast_is_zero():
    assert wis(np.array([7]), np.full((1, 5), 7.0))[0] == 0


def test_coverage_counts_endpoints_as_inside():
    y = np.array([1, 2, 3, 4])
    assert coverage(y, np.full(4, 2), np.full(4, 3)) == 0.5
