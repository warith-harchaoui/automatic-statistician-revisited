"""Does a Laplace estimate of the evidence choose other structures than BIC? Measured.

What this script does
    BIC prices every parameter the same, ``log n`` each. The Laplace
    approximation of the marginal likelihood prices each by how sharply the
    data pin it: a parameter the likelihood leaves flat costs less than one
    it fixes to a narrow band. For each of the thirteen series this script
    takes the structures the depth-5 search kept, refits each on all the
    data (as ``doc/research/refit`` does, so the Hessian is taken at an
    optimum), then computes

    ``log Z = -nll - d log(sd) - (1/2) log det(H + I / sd^2)``

    with ``H`` the Hessian of the negative log likelihood in the log
    parameters and a Gaussian prior of standard deviation ``sd`` on each,
    centred at the optimum. Three widths are tried, 1, 2 and 5. The structure
    with the largest evidence is compared with the BIC winner on the RMSE and
    the log score of the held-out tail.

Usage
    ``python doc/research/laplace/run.py`` writes ``results.json`` here;
    about as long as ``doc/research/refit``.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed

from autostat import SearchResult, posterior
from autostat import kernels as ff
from autostat.model import GPModel, negative_log_likelihood

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "benchmark"))
sys.path.insert(0, str(ROOT / "doc/research/refit"))

import run as refit_study  # noqa: E402
import run_2026  # noqa: E402

PRIOR_SDS = (1.0, 2.0, 5.0)
#: Step of the central differences that replace an undefined second derivative.
FD_STEP = 1e-4


def hessian_at(model: GPModel, s: run_2026.Series) -> np.ndarray:
    """Hessian of the negative log likelihood at the fitted parameters.

    A length scale driven to zero (``exp(-351)`` on the wages series) makes
    automatic second derivatives ``0 * inf``, while the gradient stays finite.
    Central differences of the gradient then replace them.

    Parameters
    ----------
    model : GPModel
        Fitted on all of the series' training part.
    s : run_2026.Series
        The series.

    Returns
    -------
    numpy.ndarray
        Symmetric ``(d, d)`` matrix; not finite where the gradient is not.
    """
    x = ff.as_input(s.x_train)
    y = torch.as_tensor(np.asarray(s.y_train, float))
    theta = torch.as_tensor(model.theta_vector(), dtype=torch.float64)

    def nll(t: torch.Tensor) -> torch.Tensor:
        """Negative log likelihood of the structure at other parameters.

        Parameters
        ----------
        t : torch.Tensor
            The parameters.

        Returns
        -------
        torch.Tensor
            Scalar.
        """
        return negative_log_likelihood(model, x, y, t)

    def gradient(t: torch.Tensor) -> np.ndarray:
        """Gradient of :func:`nll`, by automatic differentiation.

        Parameters
        ----------
        t : torch.Tensor
            The parameters.

        Returns
        -------
        numpy.ndarray
            One value per parameter.
        """
        at = t.clone().requires_grad_(True)
        return torch.autograd.grad(nll(at), at)[0].numpy()

    hessian = torch.autograd.functional.hessian(nll, theta).numpy()
    if not np.isfinite(hessian).all():
        steps = FD_STEP * torch.eye(len(theta), dtype=torch.float64)
        hessian = np.stack(
            [(gradient(theta + e) - gradient(theta - e)) / (2 * FD_STEP) for e in steps]
        )
    return 0.5 * (hessian + hessian.T)


def log_evidence(model: GPModel, s: run_2026.Series, sd: float) -> float:
    """Laplace estimate of the log marginal likelihood of a fitted structure.

    Parameters
    ----------
    model : GPModel
        Fitted on all of the series' training part.
    s : run_2026.Series
        The series.
    sd : float
        Standard deviation of the Gaussian prior on each log parameter.

    Returns
    -------
    float
        ``log Z``; ``-inf`` when ``H`` is not finite or ``H + I / sd^2`` is
        not positive definite, a direction the likelihood curves downwards
        faster than the prior up.
    """
    hessian = hessian_at(model, s)
    d = len(hessian)
    if not np.isfinite(hessian).all() or not math.isfinite(model.nll):
        return -math.inf
    sign, logdet = np.linalg.slogdet(hessian + np.eye(d) / sd**2)
    if sign <= 0:
        return -math.inf
    return float(-model.nll - d * math.log(sd) - 0.5 * logdet)


def log_score(model: GPModel, s: run_2026.Series) -> float:
    """Joint log density of the held-out tail under the model's forecast.

    Parameters
    ----------
    model : GPModel
        A fitted model.
    s : run_2026.Series
        Its series.

    Returns
    -------
    float
        Mean log density per held-out point, noise included; higher is better.
    """
    mean, cov = posterior(
        model, s.x_train, s.y_train, s.x_test, noise=True, full_cov=True
    )
    resid = s.y_test - mean
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        return -math.inf
    quad = resid @ np.linalg.solve(cov, resid)
    return float(
        -0.5 * (quad + logdet + len(resid) * math.log(2 * math.pi)) / len(resid)
    )


def one(s: run_2026.Series) -> dict:
    """Refit the kept structures of one series and rank them by evidence.

    Parameters
    ----------
    s : run_2026.Series
        One benchmark series.

    Returns
    -------
    dict
        Per structure its BIC and evidences; per prior width the winner, whether
        it differs from the BIC winner, the tail scores of both.

    Raises
    ------
    ValueError
        When no structure has a finite evidence.
    """
    saved = refit_study.distinct(
        SearchResult.load(refit_study.SEARCHES / f"{s.name}.json")
    )
    models = Parallel(n_jobs=4)(delayed(refit_study.refit)(m, s) for m in saved)
    by_bic = min(models, key=lambda m: m.bic)
    row: dict = {
        "dataset": s.name,
        "structures": [m.kernel.structure() for m in models],
        "bic": [m.bic for m in models],
        "bic_winner": by_bic.kernel.structure(),
        "bic_rmse": refit_study.rmse(by_bic, s),
        "bic_log_score": log_score(by_bic, s),
    }
    for sd in PRIOR_SDS:
        evidence = [log_evidence(m, s, sd) for m in models]
        if not any(math.isfinite(e) for e in evidence):
            raise ValueError(f"no structure of {s.name} has an evidence")
        best = models[int(np.argmax(evidence))]
        row[f"sd{sd:g}"] = {
            "log_evidence": [e if math.isfinite(e) else None for e in evidence],
            "undefined": int(sum(not math.isfinite(e) for e in evidence)),
            "winner": best.kernel.structure(),
            "changed": best.kernel.structure() != by_bic.kernel.structure(),
            "rmse": refit_study.rmse(best, s),
            "log_score": log_score(best, s),
        }
    return row


def main() -> None:
    """Score every series and write ``results.json``."""
    rows = []
    for s in run_2026.load_series():
        rows.append(one(s))
        r = rows[-1]
        print(
            s.name,
            {
                k: (r[k]["changed"], round(r[k]["rmse"] / r["bic_rmse"], 3))
                for k in r
                if k.startswith("sd")
            },
            flush=True,
        )
        (HERE / "results.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
