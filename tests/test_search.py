"""The search finds structure, refuses bad input and keeps both presets.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import numpy as np
import pytest

from autostat import Experiment, search
from autostat import kernels as ff
from autostat.model import GPModel, fit
from autostat.search import SearchResult
from conftest import nll_at_published


def trend_plus_cycle() -> tuple[np.ndarray, np.ndarray]:
    """Simulate a noisy yearly sinusoid on a linear trend.

    Returns
    -------
    tuple of numpy.ndarray
        Ten years of 120 monthly points.
    """
    rng = np.random.default_rng(0)
    x = np.linspace(2000, 2010, 120)
    y = 0.3 * (x - 2000) + np.sin(2 * np.pi * x) + 0.1 * rng.standard_normal(x.size)
    return x, y


def test_fitting_lowers_the_negative_log_likelihood(airline):
    """The optimiser improves on its starting point.

    Parameters
    ----------
    airline : tuple of numpy.ndarray
        Fixture: the airline inputs and passenger counts.
    """
    x, y = airline
    start = GPModel(
        ff.SumKernel(
            [
                ff.NoiseKernel(sf=0.0),
                ff.SqExpKernel(dimension=0, lengthscale=0.0, sf=0.0),
            ]
        )
    )
    assert fit(start, x, y, iters=50, subset=False).nll < nll_at_published(start, x, y)


def test_search_refuses_inputs_and_targets_of_different_lengths():
    """Mismatched data fail before any fitting."""
    with pytest.raises(ValueError, match="rows"):
        search(np.arange(5.0), np.arange(4.0))


def test_search_refuses_missing_values():
    """NaN in the targets fails before any fitting."""
    with pytest.raises(ValueError, match="finite"):
        search(np.arange(5.0), np.array([1.0, 2.0, np.nan, 4.0, 5.0]))


def test_the_2014_preset_equals_the_defaults():
    """abcd_2014() is the published configuration, which the defaults encode."""
    assert Experiment.abcd_2014() == Experiment()


def test_the_2013_preset_models_noise_in_the_likelihood():
    """cks_2013() puts observation noise in the likelihood, as the 2013 code did."""
    assert Experiment.cks_2013().likelihood_noise


@pytest.mark.slow
def test_the_2014_search_finds_the_yearly_cycle():
    """Three levels under the published settings find a periodic component.

    With three random starts instead of nine the search stops at WN + SE
    (BIC about -8) although WN + Per + Lin reaches -168: the period is the
    parameter that needs a lucky start, which is why the original paid for
    nine.
    """
    x, y = trend_plus_cycle()
    result = search(x, y, Experiment.abcd_2014(max_depth=3, n_jobs=4, iters=100))
    assert "Per" in result.best.kernel.structure()


@pytest.mark.slow
def test_the_2013_search_never_builds_a_changepoint():
    """The 2013 grammar has no changepoint or change-window operator.

    On this series the 2013 preset stops at SE (BIC about -13) where the
    2014 preset finds the cycle: two random starts with a spread of 4 on the
    log scale rarely draw a period near one year. That is a property of the
    preset, documented in the README, not a defect this test hides.
    """
    x, y = trend_plus_cycle()
    result = search(x, y, Experiment.cks_2013(max_depth=2, n_jobs=4))
    structures = {m.kernel.structure() for level in result.levels for m in level}
    assert not any("CP" in s or "CW" in s for s in structures)


def test_the_periodogram_finds_two_hidden_cycles():
    """The two strongest peaks are the two periods that drew the series."""
    from autostat.search import spectral_periods

    x = 2000 + np.arange(120) / 12
    noise = 0.2 * np.random.default_rng(0).standard_normal(120)
    y = np.sin(2 * np.pi * x / 0.305) + 0.5 * np.sin(2 * np.pi * x / 1.19) + noise
    found = spectral_periods(x, y, 0.25, 2.0, 2)
    assert found[0] == pytest.approx(0.305, rel=0.02)
    assert found[1] == pytest.approx(1.19, rel=0.02)


def test_spectral_starts_add_period_hints_only_when_asked():
    """The published settings add no hint; ``spectral_starts`` adds its peaks."""
    from autostat.search import data_shape

    x = (2000 + np.arange(120) / 12)[:, None]
    y = np.sin(2 * np.pi * x[:, 0] / 0.7)
    assert data_shape(x, y, Experiment())["period_hints"] == []
    hints = data_shape(x, y, Experiment(spectral_starts=1))["period_hints"]
    assert len(hints) == 1
    assert np.exp(hints[0]) == pytest.approx(0.7, rel=0.02)


def test_a_collapsing_line_search_keeps_the_best_parameters(monkeypatch):
    """Torch's strong-Wolfe search may raise IndexError; the fit survives it.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Makes the optimiser's step raise.
    """
    import torch

    def collapse(self, closure):
        """Evaluate once, then fail as the collapsed bracket does.

        Parameters
        ----------
        closure : callable
            The objective.

        Raises
        ------
        IndexError
            Always, after one evaluation.
        """
        closure()
        raise IndexError("list index out of range")

    monkeypatch.setattr(torch.optim.LBFGS, "step", collapse)
    x = np.linspace(0, 1, 20)
    model = GPModel(ff.SqExpKernel(0, lengthscale=0.0, sf=0.0), ndata=20)
    fitted = fit(model, x, np.sin(6 * x), iters=5, subset=False)
    assert np.isfinite(fitted.nll)


@pytest.mark.parametrize("n", [64, 96])
def test_the_same_fit_gives_the_same_result(n):
    """Refitting one start gives bit-identical results.

    On macOS, Accelerate's one-column triangular solve varies in its last
    bits at these sizes; amplified by L-BFGS near an ill-conditioned point,
    a constant plus noise once ended 35 BIC apart from the same start.

    Parameters
    ----------
    n : int
        Series length.
    """
    rng = np.random.default_rng(0)
    x = np.linspace(2000, 2010, n)
    y = 50 + rng.standard_normal(n)
    kernel = ff.SumKernel([ff.ConstKernel(sf=-0.84), ff.NoiseKernel(sf=3.6)])
    model = GPModel(kernel, lik_sf=-np.inf, ndata=n)
    fits = [fit(model, x, y, iters=100) for _ in range(4)]
    assert len({(m.nll, *m.theta_vector()) for m in fits}) == 1


def test_a_fit_gives_torch_back_its_thread_count():
    """A fit runs on one thread and restores the caller's setting after."""
    import torch

    from autostat import kernels as ff
    from autostat.model import GPModel, fit

    before = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        x = np.linspace(0, 1, 20)
        fit(GPModel(ff.NoiseKernel(0.0)), x, np.sin(x), iters=5)
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)


def test_an_optimiser_that_raises_is_recorded_on_the_model(monkeypatch):
    """The fit keeps its best point and says the optimiser stopped early.

    The error used to be suppressed without a trace: a model scored at its
    starting parameters looked like one that had converged.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Makes the optimiser raise.
    """
    import torch

    from autostat import kernels as ff
    from autostat.model import GPModel, fit

    def broken(_optimiser, _closure):
        """Fail as a collapsing line search does.

        Parameters
        ----------
        _optimiser : torch.optim.LBFGS
            The optimiser, unused.
        _closure : callable
            Unused.

        Raises
        ------
        RuntimeError
            Always.
        """
        raise RuntimeError("line search collapsed")

    monkeypatch.setattr(torch.optim.LBFGS, "step", broken)
    x = np.linspace(0, 1, 20)
    model = fit(GPModel(ff.NoiseKernel(0.0)), x, np.sin(x), iters=5)
    assert "line search collapsed" in model.optimiser_error
    assert GPModel.from_dict(model.to_dict()).optimiser_error == model.optimiser_error


def test_the_search_says_what_each_level_rests_on(tmp_path):
    """Counts per level and the reason it stopped survive a save and a load.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Where the search is saved.
    """
    x = np.linspace(0, 1, 30)
    y = np.sin(6 * x) + 0.1 * np.random.default_rng(0).standard_normal(30)
    exp = Experiment.abcd_2014(max_depth=2, n_jobs=1, n_rand=2, iters=10)
    result = search(x, y, exp)
    assert [level["level"] for level in result.fitted] == [0, 1]
    assert all(level["candidates"] > 0 for level in result.fitted)
    assert result.stopped == "max_depth"
    result.save(tmp_path / "s.json")
    again = SearchResult.load(tmp_path / "s.json")
    assert (again.fitted, again.stopped) == (result.fitted, result.stopped)
