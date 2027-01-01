"""Model checking returns valid p-values and its MMD test discriminates.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from autostat.checking import check_model, mmd_test
from autostat.describe import components


def test_mmd_does_not_reject_two_samples_from_one_distribution():
    """Same distribution: the permutation p-value stays large."""
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((80, 2)), rng.standard_normal((80, 2))
    assert mmd_test(a, b, rng, shuffles=200) > 0.05


def test_mmd_rejects_two_shifted_samples():
    """A shift of two standard deviations gives a tiny p-value."""
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((80, 2)), rng.standard_normal((80, 2)) + 2.0
    assert mmd_test(a, b, rng, shuffles=200) < 0.01


@pytest.mark.slow
def test_every_airline_check_is_a_probability(airline, airline_final):
    """All seven statistics of every component lie in [0, 1].

    Parameters
    ----------
    airline : tuple of numpy.ndarray
        Fixture: the airline inputs and passenger counts.
    airline_final : GPModel
        Fixture: the final published airline model.
    """
    x, y = airline
    model = airline_final.simplified()
    checks = check_model(model, components(model), x, y, samples=200)
    values = np.array([list(c.as_dict().values()) for c in checks])
    assert ((values >= 0) & (values <= 1)).all()


def test_mmd_finds_no_difference_between_copies_of_one_point():
    """Identical constant samples are indistinguishable, not a certain failure.

    The kernel width came out 0, so the statistic divided by 0 and the test
    reported p = 0, the strongest failure it can report.
    """
    rng = np.random.default_rng(0)
    assert mmd_test(np.ones((40, 2)), np.ones((40, 2)), rng, 50) == 1.0


def test_mmd_width_survives_a_sample_that_mostly_repeats():
    """Most points equal, one outlier: the width comes from the pairs that differ."""
    rng = np.random.default_rng(0)
    a = np.zeros((40, 2))
    a[0] = 5.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = mmd_test(a, a.copy(), rng, 50)
    assert p > 0.05
