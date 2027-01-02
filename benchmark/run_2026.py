#!/usr/bin/env python3
"""Run 2026 forecasting methods on the 2014 extrapolation benchmark.

    python benchmark/run_2026.py                       # every method
    python benchmark/run_2026.py --methods auto_ets chronos2
    python benchmark/run_2026.py --methods abcd_2014 --n-jobs 6

What this script does
    The AAAI 2014 paper scored its methods on thirteen series split into a
    training part (the first 90 %) and a held-out tail (the last 10 %). This
    script trains each method on the training part, forecasts the tail and
    writes one Parquet file of predictions per method, with a 90 % interval
    when the method gives one.

The families
    * ``classical``: naive, seasonal naive, automatic exponential smoothing
      (ETS), automatic ARIMA (autoregressive integrated moving average) and
      automatic Theta, from ``statsforecast``.
    * ``machine learning``: gradient-boosted trees (LightGBM) on lags,
      forecasting recursively.
    * ``deep learning``: N-HiTS, N-BEATS and PatchTST from ``neuralforecast``,
      each trained on the one series.

    LightGBM and the deep models have hyper-parameters that nothing inside
    them chooses: ``tuning.py`` picks them per series by rolling-origin
    cross-validation on the training part (skrub grid search, skore report).
    The statistical models choose their own form by AIC and are left so.
    * ``foundation``: Chronos-2, Chronos-Bolt (base), TimesFM 2.5, Mistral's
      Timestral (209M) used zero-shot; NVIDIA's KumoTabular and EpICL, which
      builds on it, in context on lags.
    * ``structure search``: this repository's ports of the 2014 and 2013
      Automatic Statistician, forecasting with the best model and, in the
      ``_mixture`` rows, with every scored structure weighted by BIC. Both
      rows of a preset read one search, kept in ``results/searches/``.
    * ``symbolic regression``: a formula ``y = f(t)`` fitted to the training
      part and continued over the tail, as Eureqa did in 2014: PySR
      (multi-population evolution, Julia backend), gplearn (genetic
      programming) and Operon (genetic programming with local constant
      fitting). Time is centred and scaled on the training part first. They
      give no interval.

    Three 2026 structure-search systems do not run here, for reasons recorded
    in ``benchmark/README.md``: AutoGP.jl needed Julia when the benchmark ran
    (its Python port, ``autostat.smc``, is not benchmarked yet), GPy-ABCD
    needs GPy (which does not build on Python 3.13) and AutoBNN no longer
    imports with current JAX.

What it produces
    ``benchmark/results/<method>.parquet`` with columns ``dataset, step,
    prediction, lower, upper``; also ``benchmark/results/<method>.json`` with
    the family, the time taken, any failure and, for a tuned method, the
    chosen hyper-parameters with their cross-validated RMSE.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import os_helper as osh
import pandas as pd
from joint_bands import DRAWS, gaussian_paths, simultaneous_factor

LOGGER = logging.getLogger("benchmark")
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
#: The benchmark read: ``series.parquet`` (the thirteen series of 2014) or
#: ``recent.parquet`` (thirteen series with their tails in 2026, built by
#: ``recent/make_data.py``, whose results go to ``results-recent/``).
SUITES = {
    "2014": ("series.parquet", "results"),
    "recent": ("recent.parquet", "results-recent"),
}
SUITE = "2014"

#: Seasonal period, in samples, of each series. Monthly series repeat every
#: 12 samples; the temperature series is sampled every 3 days (122 per year)
#: and the births series every 4 days (91 per year); internet traffic is
#: hourly (24 per day); the annual series have no season.
SEASONS = {
    "01-airline": 12,
    "02-solar": 1,
    "03-mauna2003": 12,
    "beveridge-wheat-price-index-1500": 1,
    "daily-minimum-temperatures-in-me": 122,
    "internet-traffic-data-in-bits-fr-2": 24,
    "monthly-average-daily-calls-to-d": 12,
    "monthly-critical-radio-frequenci": 12,
    "monthly-production-of-gas-in-aus": 12,
    "monthly-production-of-sulphuric-": 12,
    "monthly-us-male-1619-years-unemp": 12,
    "number-of-daily-births-in-quebec": 91,
    "real-daily-wages-in-pounds-engla": 1,
}


@dataclass
class Series:
    """One benchmark series, split as in 2014.

    Parameters
    ----------
    name : str
        Dataset name.
    x_train, y_train : numpy.ndarray
        Training inputs (decimal years) and values.
    x_test, y_test : numpy.ndarray
        Held-out inputs and values.
    season : int
        Seasonal period in samples.
    """

    name: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    season: int

    @property
    def horizon(self) -> int:
        """Number of held-out points.

        Returns
        -------
        int
            Length of the test part.
        """
        return len(self.y_test)


#: Mean, lower and upper 90 % bounds; a tuned method appends the record of
#: its cross-validation.
Forecast = tuple


def load_series() -> list[Series]:
    """Read the train and test splits of the current :data:`SUITE`.

    Returns
    -------
    list of Series
        In name order.
    """
    table = pd.read_parquet(DATA / SUITES[SUITE][0])
    if "season" in table:
        seasons = table.groupby("dataset")["season"].first().to_dict()
    else:
        seasons = SEASONS
    out = []
    for name, season in sorted(seasons.items()):
        part = table[table["dataset"] == name]
        train = part[part["split"] == "train"].sort_values("step")
        test = part[part["split"] == "test"].sort_values("step")
        out.append(
            Series(
                name,
                train["x"].to_numpy(),
                train["y"].to_numpy(),
                test["x"].to_numpy(),
                test["y"].to_numpy(),
                season,
            )
        )
    return out


# Classical


def _statsforecast(
    model_factory: Callable[[int], object],
) -> Callable[[Series], Forecast]:
    """Wrap a statsforecast model as a benchmark method.

    Parameters
    ----------
    model_factory : callable
        Builds the model from the seasonal period.

    Returns
    -------
    callable
        Method returning mean and 90 % interval.
    """

    def method(s: Series) -> Forecast:
        """Fit on the training part and forecast the held-out tail.

        Parameters
        ----------
        s : Series
            One benchmark series.

        Returns
        -------
        tuple
            Mean, lower and upper 90 % bounds.
        """
        model = model_factory(s.season)
        model.fit(s.y_train.astype(float))
        out = model.predict(h=s.horizon, level=[90])
        return out["mean"], out.get("lo-90"), out.get("hi-90")

    return method


def _classical() -> dict[str, Callable[[Series], Forecast]]:
    """Build the classical methods.

    Returns
    -------
    dict
        Name to method.
    """
    from statsforecast.models import AutoARIMA, AutoETS, AutoTheta, Naive, SeasonalNaive

    return {
        "naive": _statsforecast(lambda m: Naive()),
        "seasonal_naive": _statsforecast(
            lambda m: SeasonalNaive(season_length=max(m, 1))
        ),
        "auto_ets": _statsforecast(
            lambda m: AutoETS(season_length=m if m <= 24 else 1)
        ),
        "auto_arima": _statsforecast(
            lambda m: AutoARIMA(season_length=m if m <= 24 else 1)
        ),
        "auto_theta": _statsforecast(
            lambda m: AutoTheta(season_length=m if m <= 24 else 1)
        ),
    }


# Machine learning


def _lag_matrix(y: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray]:
    """Build a design of the previous ``lags`` values for each target.

    Parameters
    ----------
    y : numpy.ndarray
        Series.
    lags : int
        Number of lags.

    Returns
    -------
    tuple of numpy.ndarray
        Design ``(n - lags, lags)``, most recent lag first; then the targets.
    """
    rows = [y[i - lags : i][::-1] for i in range(lags, len(y))]
    return np.asarray(rows), y[lags:]


def _recursive(
    predict_one: Callable[[np.ndarray], float], y: np.ndarray, lags: int, h: int
) -> np.ndarray:
    """Forecast ``h`` steps by feeding each prediction back as a lag.

    Parameters
    ----------
    predict_one : callable
        Maps a lag vector to the next value.
    y : numpy.ndarray
        History.
    lags : int
        Lag count.
    h : int
        Steps.

    Returns
    -------
    numpy.ndarray
        Forecasts.
    """
    history = list(y)
    out = []
    for _ in range(h):
        nxt = float(predict_one(np.asarray(history[-lags:][::-1])))
        out.append(nxt)
        history.append(nxt)
    return np.asarray(out)


def _lags_for(s: Series) -> int:
    """Choose the lag count: two seasons, bounded to keep enough rows.

    Parameters
    ----------
    s : Series
        One benchmark series.

    Returns
    -------
    int
        Between 4 and a third of the training length.
    """
    return int(np.clip(2 * max(s.season, 6), 4, len(s.y_train) // 3))


def lightgbm_lags(s: Series, n_jobs: int = 1) -> Forecast:
    """LightGBM on lagged differences, hyper-parameters chosen by CV.

    Parameters
    ----------
    s : Series
        One benchmark series.
    n_jobs : int, optional
        Parallel fits in the search.

    Returns
    -------
    tuple
        Mean only, then the tuning record.
    """
    import tuning

    estimator = tuning.LightGBMForecaster()
    grid = tuning.lightgbm_grid(s.season, len(s.y_train))
    mean, info = tuning.tune(estimator, grid, s.y_train, s.horizon, n_jobs)
    return mean, None, None, info


# Symbolic regression


#: Seed of every symbolic-regression method, so a rerun finds the same formulas.
#: The three share the operators Eureqa's 2014 setting allowed: arithmetic,
#: sine and cosine for cycles (and the exponential where offered).
SR_SEED = 0


def _scaled_time(s: Series) -> tuple[np.ndarray, np.ndarray]:
    """Centre and scale time on the training part, for the formula search.

    Parameters
    ----------
    s : Series
        One benchmark series.

    Returns
    -------
    numpy.ndarray, numpy.ndarray
        Training and test inputs, shape ``(n, 1)``.
    """
    mean, sd = float(np.mean(s.x_train)), float(np.std(s.x_train)) or 1.0
    return (s.x_train - mean)[:, None] / sd, (s.x_test - mean)[:, None] / sd


def pysr(s: Series) -> Forecast:
    """PySR: multi-population evolution over expression trees, seeded.

    Parameters
    ----------
    s : Series
        One benchmark series.

    Returns
    -------
    tuple
        The formula's values on the tail; no interval.
    """
    from pysr import PySRRegressor

    x_train, x_test = _scaled_time(s)
    # PySR writes its hall of fame to disk; the folder goes once the
    # forecast is read, instead of one leftover per series.
    with osh.temporary_folder(prefix="pysr-") as folder:
        model = PySRRegressor(
            output_directory=folder,
            niterations=60,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["sin", "cos", "exp"],
            maxsize=30,
            random_state=SR_SEED,
            deterministic=True,
            parallelism="serial",
            progress=False,
            verbosity=0,
        )
        model.fit(x_train, s.y_train)
        return (
            np.asarray(model.predict(x_test), float),
            None,
            None,
            {"formula": str(model.sympy())},
        )


def gplearn(s: Series) -> Forecast:
    """gplearn: tree-based genetic programming, seeded.

    Parameters
    ----------
    s : Series
        One benchmark series.

    Returns
    -------
    tuple
        The formula's values on the tail; no interval.
    """
    from gplearn.genetic import SymbolicRegressor

    x_train, x_test = _scaled_time(s)
    model = SymbolicRegressor(
        population_size=2000,
        generations=30,
        function_set=("add", "sub", "mul", "div", "sin", "cos"),
        parsimony_coefficient=0.001,
        random_state=SR_SEED,
    )
    model.fit(x_train, s.y_train)
    return (
        np.asarray(model.predict(x_test), float),
        None,
        None,
        {"formula": str(model._program)},
    )


def operon(s: Series) -> Forecast:
    """Operon: genetic programming with local optimisation of constants, seeded.

    Parameters
    ----------
    s : Series
        One benchmark series.

    Returns
    -------
    tuple
        The formula's values on the tail; no interval.
    """
    from pyoperon.sklearn import SymbolicRegressor

    x_train, x_test = _scaled_time(s)
    model = SymbolicRegressor(
        allowed_symbols="add,sub,mul,div,sin,cos,exp,constant,variable",
        max_length=30,
        generations=200,
        random_state=SR_SEED,
    )
    model.fit(x_train, s.y_train)
    formula = model.get_model_string(model.model_, 4)
    return np.asarray(model.predict(x_test), float), None, None, {"formula": formula}


# Deep learning


def _neuralforecast(model_name: str, n_jobs: int) -> Callable[[Series], Forecast]:
    """Wrap a neuralforecast model, hyper-parameters chosen by CV.

    Parameters
    ----------
    model_name : str
        ``"NHITS"``, ``"NBEATS"`` or ``"PatchTST"``.
    n_jobs : int
        Parallel fits in the search.

    Returns
    -------
    callable
        Method returning the mean forecast and the tuning record.
    """

    def method(s: Series) -> Forecast:
        """Tune on the training part, then forecast the tail.

        Parameters
        ----------
        s : Series
            One benchmark series.

        Returns
        -------
        tuple
            Mean only, then the tuning record.
        """
        import tuning

        estimator = tuning.NeuralForecaster(model_name=model_name, h=s.horizon)
        grid = tuning.neural_grid()
        mean, info = tuning.tune(estimator, grid, s.y_train, s.horizon, n_jobs)
        return mean, None, None, info

    return method


# Foundation models


_CACHE: dict[str, object] = {}


def _chronos(checkpoint: str) -> Callable[[Series], Forecast]:
    """Wrap a Chronos checkpoint, zero-shot.

    Parameters
    ----------
    checkpoint : str
        Hugging Face model id.

    Returns
    -------
    callable
        Method returning the median and the 5 and 95 % quantiles.
    """

    def method(s: Series) -> Forecast:
        """Forecast the tail from the training part.

        Parameters
        ----------
        s : Series
            One benchmark series.

        Returns
        -------
        tuple
            Median, 5 % and 95 % quantiles.
        """
        import torch
        from chronos import BaseChronosPipeline

        if checkpoint not in _CACHE:
            _CACHE[checkpoint] = BaseChronosPipeline.from_pretrained(
                checkpoint, device_map="cpu", torch_dtype=torch.float32
            )
        pipeline = _CACHE[checkpoint]
        quantiles, _ = pipeline.predict_quantiles(
            inputs=[torch.tensor(s.y_train, dtype=torch.float32)],
            prediction_length=s.horizon,
            quantile_levels=[0.05, 0.5, 0.95],
        )
        q = np.asarray(quantiles[0] if isinstance(quantiles, list) else quantiles)
        q = q.reshape(-1, s.horizon, 3)[0]
        return q[:, 1], q[:, 0], q[:, 2]

    return method


def timestral_209m(s: Series) -> Forecast:
    """Mistral's Timestral (209 million parameters), zero-shot.

    The checkpoint is pinned to the Hugging Face revision read on 2026-11-07.
    The package's ``clip_nonnegative`` default is turned off: it clamps the
    forecast at zero whenever the context holds no negative value. A benchmark
    series is not non-negative by construction.

    Parameters
    ----------
    s : Series
        One benchmark series.

    Returns
    -------
    tuple
        Median, 5 % and 95 % quantiles (all three among the model's 21).
    """
    from timestral import TimestralForecaster

    if "timestral" not in _CACHE:
        _CACHE["timestral"] = TimestralForecaster.from_pretrained(
            "mistralai/Timestral-209M",
            device="cpu",
            revision="9874d252ab0aae16f7f7c999f98f98d6ad7d8365",
        )
    model = _CACHE["timestral"]
    forecast = model.forecast(
        np.asarray(s.y_train, float),
        prediction_length=s.horizon,
        clip_nonnegative=False,
    )
    q = forecast.quantiles[0, 0].cpu().numpy()
    levels = list(model.quantile_levels)
    return q[:, levels.index(0.5)], q[:, levels.index(0.05)], q[:, levels.index(0.95)]


def timesfm_2p5(s: Series) -> Forecast:
    """TimesFM 2.5 (200 million parameters), zero-shot.

    Parameters
    ----------
    s : Series
        One benchmark series.

    Returns
    -------
    tuple
        Point forecast, 10 % and 90 % quantiles (the model's outer deciles).
    """
    import timesfm

    if "timesfm" not in _CACHE:
        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            "google/timesfm-2.5-200m-pytorch"
        )
        model.compile(
            timesfm.ForecastConfig(
                max_context=1024,
                max_horizon=256,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                fix_quantile_crossing=True,
            )
        )
        _CACHE["timesfm"] = model
    point, quantiles = _CACHE["timesfm"].forecast(
        horizon=s.horizon, inputs=[s.y_train.astype(np.float32)]
    )
    q = np.asarray(quantiles)[0]
    return np.asarray(point)[0], q[:, 1], q[:, -1]


#: Rows EpICL conditions on. Exact inference is cubic in them: 1,500
#: (origin, horizon) pairs take minutes per series on a laptop's CPU.
EPICL_ROWS = 1500


def epicl_lags(s: Series) -> Forecast:
    """EpICL in context, one direct forecast per horizon, with its posterior.

    EpICL (Braun, Jordan, Bach and Holzmüller, 2026) builds on KumoTabular
    but returns a posterior over the conditional law, not its mean alone.
    Each row of its table is an origin ``o`` and a horizon ``h``: the last
    lagged differences before ``o`` and ``h`` as features, the change
    ``y[o + h] - y[o]`` as target. One fit then forecasts every horizon
    directly, so the 90 % band is EpICL's own, where a recursive forecast
    (``kumo_lags``) has none.

    Parameters
    ----------
    s : Series
        One benchmark series.

    Returns
    -------
    tuple
        Mean, 5 % and 95 % bounds, then what else the posterior gives:
        the epistemic share of the variance per horizon (the part more rows
        would remove) and the widening that turns the band into a simultaneous
        one, which aims to hold 90 % of whole paths.

    Raises
    ------
    ValueError
        When the joint draws have another shape than one value per step, or
        are not finite.
    """
    from epicl import EpICLRegressor

    diff = np.diff(s.y_train)
    lags = _lags_for(s)
    rows = [
        (origin, h)
        for origin in range(lags, len(diff) + 1)
        for h in range(1, s.horizon + 1)
        if origin + h < len(s.y_train)
    ]
    rng = np.random.default_rng(0)
    if len(rows) > EPICL_ROWS:
        rows = [
            rows[i] for i in np.sort(rng.choice(len(rows), EPICL_ROWS, replace=False))
        ]
    x = np.array([np.r_[diff[o - lags : o], h] for o, h in rows])
    y = np.array([s.y_train[o + h] - s.y_train[o] for o, h in rows])
    model = EpICLRegressor(size="small", random_state=0).fit(x, y)
    query = np.array([np.r_[diff[-lags:], h] for h in range(1, s.horizon + 1)])
    level = s.y_train[-1]
    mean = model.predict(query)
    lo, hi = model.predict_interval(query, coverage=0.9)
    epistemic = np.asarray(model.predict_epistemic(query)) ** 2
    aleatoric = np.asarray(model.predict_aleatoric(query)) ** 2
    draws = np.asarray(model.sample_joint(query, n_samples=DRAWS))
    # One factor per series, read off the draws alone.
    factor = simultaneous_factor(draws, (hi + lo) / 2, (hi - lo) / 2)
    extra = {
        "epistemic_share": (epistemic / (epistemic + aleatoric)).round(4).tolist(),
        "simultaneous_factor": factor,
        "rows": len(rows),
        "lags": lags,
    }
    return level + mean, level + lo, level + hi, extra


def kumo_lags(s: Series) -> Forecast:
    """NVIDIA KumoTabular in context on lagged differences, recursively.

    Parameters
    ----------
    s : Series
        One benchmark series.

    Returns
    -------
    tuple
        Median only (recursive quantiles do not compose).
    """
    import sdm
    import torch

    diff = np.diff(s.y_train)
    lags = _lags_for(s)
    x, y = _lag_matrix(diff, lags)
    names = [f"lag{i}" for i in range(lags)]

    def table(values: np.ndarray, columns: list[str]) -> Any:
        """Wrap an array as an ``sdm.TableTensor``.

        Parameters
        ----------
        values : numpy.ndarray
            Rows.
        columns : list of str
            Names.

        Returns
        -------
        sdm.TableTensor
            The table.
        """
        frame = pd.DataFrame(values, columns=columns)
        return sdm.TableTensor.from_pandas(
            df=frame, stypes=sdm.infer_stypes(frame), device="cpu"
        )

    model = sdm.models.KumoTabular(task=sdm.Task.regression, device="cpu", size="small")
    model.fit(
        x=table(x[-2048:], names),
        y=table(y[-2048:, None], ["target"])[:, "target"],
        generator=torch.Generator().manual_seed(0),
    )

    def one(v: np.ndarray) -> float:
        """Predict the next difference.

        Parameters
        ----------
        v : numpy.ndarray
            Lag vector.

        Returns
        -------
        float
            Median.
        """
        return float(
            model.predict(table(v[None, :], names)).to_pandas()["q500"].iloc[0]
        )

    steps = _recursive(one, diff, lags, s.horizon)
    return s.y_train[-1] + np.cumsum(steps), None, None


# Structure search (this repository)


#: Helpers a structure-search row may switch on, by name: the periodogram's
#: three highest peaks as period starts, or a level shift at each of the
#: three strongest dates a changepoint detector finds (the settings of
#: ``doc/research/recovery`` and ``doc/research/changepoints``).
HELPERS = {
    "": {},
    "spectral": {"spectral_starts": 3},
    "breaks": {"break_starts": 3},
}


def _search(
    preset: str, n_jobs: int, max_depth: int, s: Series, helper: str = ""
) -> Any:
    """Search the training part once, keeping the result for every row that reads it.

    The best-model row and the mixture row of a preset read the same search,
    which costs hours on the longer series; it is written to
    ``results/searches/<preset>-depth<max_depth>/<dataset>.json`` and read back on the next
    call, so an interrupted run resumes where it stopped.

    Parameters
    ----------
    preset : str
        ``"abcd_2014"`` or ``"cks_2013"``.
    n_jobs : int
        Worker processes for the search.
    max_depth : int
        Search levels.
    s : Series
        One benchmark series.
    helper : str, optional
        A key of :data:`HELPERS`; its searches are kept apart, in
        ``<preset>-depth<max_depth>-<helper>``.

    Returns
    -------
    autostat.SearchResult
        The search, with the top five models of each level once read back.
    """
    from autostat import Experiment, SearchResult, search

    folder = f"{preset}-depth{max_depth}" + (f"-{helper}" if helper else "")
    path = RESULTS / "searches" / folder / f"{s.name}.json"
    exp = getattr(Experiment, preset)(
        max_depth=max_depth, n_jobs=n_jobs, **HELPERS[helper]
    )
    key = _inputs_key(s, exp)
    if path.exists():
        kept = json.loads(path.read_text()).get("inputs")
        if kept == key:
            return SearchResult.load(path)
        if kept is None:
            # Kept before searches recorded their inputs: reused, said aloud.
            LOGGER.warning("%s: search kept without its inputs' key; reused", path)
            return SearchResult.load(path)
        LOGGER.warning(
            "%s: data or settings changed since it was kept; searching again", path
        )
    result = search(s.x_train, s.y_train, exp)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({**result.to_dict(), "inputs": key}, indent=2, default=float)
    )
    return SearchResult.load(path)


def _inputs_key(s: Series, exp: Any) -> str:
    """SHA-256 of what a search depends on: the training data and its settings.

    The worker count is left out: it changes the time a search takes, not
    what it finds.

    Parameters
    ----------
    s : Series
        The series searched.
    exp : autostat.Experiment
        The settings.

    Returns
    -------
    str
        Hexadecimal digest.
    """
    from dataclasses import asdict

    settings = {k: v for k, v in asdict(exp).items() if k != "n_jobs"}
    digest = hashlib.sha256()
    for part in (s.x_train, s.y_train):
        digest.update(np.ascontiguousarray(part, dtype=np.float64).tobytes())
    digest.update(json.dumps(settings, sort_keys=True, default=str).encode())
    return digest.hexdigest()


def _autostat(
    preset: str, n_jobs: int, max_depth: int, mixture: bool = False, helper: str = ""
) -> Callable[[Series], Forecast]:
    """Wrap this repository's structure search.

    Parameters
    ----------
    preset : str
        ``"abcd_2014"`` or ``"cks_2013"``.
    n_jobs : int
        Worker processes for the search.
    max_depth : int
        Search levels.
    mixture : bool, optional
        Forecast with every scored structure weighted by ``exp(-BIC / 2)``
        (:func:`autostat.mixture_posterior`) instead of the best model only.
    helper : str, optional
        A key of :data:`HELPERS`, switched on in the search.

    Returns
    -------
    callable
        Method returning the posterior mean and a 90 % interval.
    """

    def method(s: Series) -> Forecast:
        """Search on the training part and extrapolate the posterior.

        Parameters
        ----------
        s : Series
            One benchmark series.

        Returns
        -------
        tuple
            Posterior mean and 90 % predictive interval, then the widening
            that makes the interval simultaneous (best model only: the
            mixture's joint law is not Gaussian).
        """
        from autostat import mixture_posterior, posterior

        result = _search(preset, n_jobs, max_depth, s, helper)
        if mixture:
            models = [m for level in result.levels for m in level]
            mean, var = mixture_posterior(
                models, s.x_train, s.y_train, s.x_test, noise=True
            )
            extra = ()
        else:
            mean, cov = posterior(
                result.best, s.x_train, s.y_train, s.x_test, noise=True, full_cov=True
            )
            var = np.clip(np.diag(cov), 0.0, None)
            paths = gaussian_paths(mean, cov)
            factor = simultaneous_factor(paths, mean, 1.645 * np.sqrt(var))
            extra = ({"simultaneous_factor": factor},)
        # A white-noise kernel is part of the covariance, not of the
        # likelihood, so its variance comes from the kernel's own diagonal.
        # The mixture is not Gaussian; its 90 % band is the Gaussian one
        # with the mixture's mean and variance.
        sd = np.sqrt(var)
        return mean, mean - 1.645 * sd, mean + 1.645 * sd, *extra

    return method


@dataclass
class Method:
    """A registered method and its family.

    Parameters
    ----------
    family : str
        One of the families listed in the module docstring.
    run : callable
        Maps a series to a forecast.
    band : float, optional
        Probability the method's lower and upper bounds enclose: 0.90 for
        5 % and 95 % quantiles, the benchmark's band.
    record : str, optional
        Name, in the result file, of what the method returns beside its
        forecast: the record of its cross-validation (``"tuning"``), the
        formula a search found or readings of a posterior.
    """

    family: str
    run: Callable[[Series], Forecast]
    band: float = 0.90
    record: str = "tuning"


def registry(n_jobs: int, max_depth: int) -> dict[str, Method]:
    """Build every method lazily, importing each library only when used.

    Parameters
    ----------
    n_jobs : int
        Workers for the structure search.
    max_depth : int
        Levels for the structure search.

    Returns
    -------
    dict
        Name to method.
    """
    methods: dict[str, Method] = {}
    for name in ("naive", "seasonal_naive", "auto_ets", "auto_arima", "auto_theta"):
        methods[name] = Method("classical", lambda s, n=name: _classical()[n](s))
    methods["lightgbm_lags"] = Method(
        "machine learning", lambda s: lightgbm_lags(s, n_jobs)
    )
    for name in ("NHITS", "NBEATS", "PatchTST"):
        methods[name.lower()] = Method("deep learning", _neuralforecast(name, n_jobs))
    methods["chronos2"] = Method("foundation", _chronos("amazon/chronos-2"))
    methods["chronos_bolt_base"] = Method(
        "foundation", _chronos("amazon/chronos-bolt-base")
    )
    # TimesFM 2.5 returns deciles only: its widest band is 10 % to 90 %.
    methods["timesfm_2p5"] = Method("foundation", timesfm_2p5, band=0.80)
    methods["timestral_209m"] = Method("foundation", timestral_209m)
    methods["epicl_lags"] = Method("foundation", epicl_lags, record="posterior")
    methods["kumo_lags"] = Method("foundation", kumo_lags)
    methods["abcd_2014_port"] = Method(
        "structure search",
        _autostat("abcd_2014", n_jobs, max_depth),
        record="posterior",
    )
    methods["cks_2013_port"] = Method(
        "structure search", _autostat("cks_2013", n_jobs, max_depth), record="posterior"
    )
    methods["abcd_2014_port_mixture"] = Method(
        "structure search", _autostat("abcd_2014", n_jobs, max_depth, mixture=True)
    )
    methods["cks_2013_port_mixture"] = Method(
        "structure search", _autostat("cks_2013", n_jobs, max_depth, mixture=True)
    )
    for helper in ("spectral", "breaks"):
        methods[f"abcd_2014_port_{helper}"] = Method(
            "structure search",
            _autostat("abcd_2014", n_jobs, max_depth, helper=helper),
            record="posterior",
        )
    methods["pysr"] = Method("symbolic regression", pysr, record="formulas")
    methods["gplearn"] = Method("symbolic regression", gplearn, record="formulas")
    methods["operon"] = Method("symbolic regression", operon, record="formulas")
    return methods


def _check_forecast(
    mean: np.ndarray, lo: np.ndarray, hi: np.ndarray, horizon: int
) -> None:
    """Refuse a forecast that stops short or turns non-finite, before any row is kept.

    Parameters
    ----------
    mean, lo, hi : numpy.ndarray
        Point forecast and bounds, already cut to the horizon.
    horizon : int
        Held-out steps.

    Raises
    ------
    ValueError
        With how many steps the forecast has, or how many are finite.
    """
    if min(len(mean), len(lo), len(hi)) < horizon:
        raise ValueError(
            f"forecast has {min(len(mean), len(lo), len(hi))} of {horizon} steps"
        )
    if not np.isfinite(mean).all():
        raise ValueError(
            f"forecast is finite on {int(np.isfinite(mean).sum())} of {horizon} steps"
        )


def run_method(name: str, method: Method, series: list[Series]) -> None:
    """Run one method on every series and write its predictions.

    Parameters
    ----------
    name : str
        Method name.
    method : Method
        The method.
    series : list of Series
        The benchmark.
    """
    rows, failures, tuned = [], {}, {}
    key = method.record
    started = time.perf_counter()
    for s in series:
        tic = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mean, lower, upper, *extra = method.run(s)
            mean = np.asarray(mean, float).ravel()[: s.horizon]
            lo = (
                np.full(s.horizon, np.nan)
                if lower is None
                else np.asarray(lower, float).ravel()[: s.horizon]
            )
            hi = (
                np.full(s.horizon, np.nan)
                if upper is None
                else np.asarray(upper, float).ravel()[: s.horizon]
            )
            _check_forecast(mean, lo, hi, s.horizon)
            if extra:
                tuned[s.name] = extra[0]
            rows.extend(
                {
                    "dataset": s.name,
                    "step": step,
                    "prediction": mean[step],
                    "lower": lo[step],
                    "upper": hi[step],
                }
                for step in range(s.horizon)
            )
            LOGGER.info("%s %s: %.1f s", name, s.name, time.perf_counter() - tic)
        except Exception as error:
            failures[s.name] = f"{type(error).__name__}: {error}"[:300]
            LOGGER.warning("%s %s failed: %s", name, s.name, failures[s.name])
    RESULTS.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(
        rows, columns=["dataset", "step", "prediction", "lower", "upper"]
    )
    # A run on some series (--series) replaces those series only: the rows,
    # records and failures of the others, from an earlier run, are kept.
    ran = {s.name for s in series}
    previous = RESULTS / f"{name}.json"
    if previous.exists() and (RESULTS / f"{name}.parquet").exists():
        old = pd.read_parquet(RESULTS / f"{name}.parquet")
        if not old.empty:
            # Empty parts are left out: pandas deprecates their effect on dtypes.
            parts = [old[~old["dataset"].isin(ran)], table]
            table = pd.concat(
                [part for part in parts if not part.empty] or [table],
                ignore_index=True,
            )
        record = json.loads(previous.read_text())
        failures, tuned = (
            {**{k: v for k, v in before.items() if k not in ran}, **now}
            for before, now in (
                (record.get("failures", {}), failures),
                (record.get(key, {}), tuned),
            )
        )
    table.to_parquet(RESULTS / f"{name}.parquet", index=False)
    meta = {
        "family": method.family,
        "seconds": time.perf_counter() - started,
        "failures": failures,
        "band": method.band,
    }
    if tuned:
        meta[key] = tuned
    (RESULTS / f"{name}.json").write_text(json.dumps(meta, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested methods.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        0 on completion.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--methods", nargs="*")
    parser.add_argument(
        "--n-jobs", type=int, default=-1, help="workers for the search and the CV"
    )
    parser.add_argument(
        "--max-depth", type=int, default=10, help="structure-search levels"
    )
    parser.add_argument(
        "--suite",
        choices=sorted(SUITES),
        default="2014",
        help="the 2014 series, or the recent ones whose tails lie in 2026",
    )
    parser.add_argument(
        "--series",
        nargs="*",
        help="run only these series, in this order (a later full run reads "
        "their kept searches back)",
    )
    args = parser.parse_args(argv)
    # stderr, so stdout stays free for what the script prints.
    osh.init_logging(
        level=logging.INFO,
        stdout=False,
        log_format="%(message)s",
        capture_warnings=False,
    )
    global SUITE, RESULTS
    SUITE, RESULTS = args.suite, HERE / SUITES[args.suite][1]
    series = load_series()
    if args.series:
        by_name = {s.name: s for s in series}
        series = [by_name[name] for name in args.series]
    methods = registry(args.n_jobs, args.max_depth)
    for name in args.methods or list(methods):
        run_method(name, methods[name], series)
    return 0


if __name__ == "__main__":
    sys.exit(main())
