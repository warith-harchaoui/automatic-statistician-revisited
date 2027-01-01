"""Small tensor helpers every kernel module shares.

What this module does
    It turns array-like inputs into the ``(n, D)`` float64 tensor the
    kernels evaluate, selects one input dimension, takes pairwise
    differences, sums in log space and prints parameters the way the 2014
    code printed them.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>. The ported design is (c) 2013-2015
James Robert Lloyd, David Duvenaud and Roger Grosse, MIT licence, reproduced
in ``LICENSE-ORIGINAL``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

Tensor = torch.Tensor


def _log_sum_exp(values: list[float]) -> float:
    """Return ``log(sum(exp(v)))`` without underflow or overflow.

    A variance or an inverse squared lengthscale far from 1 underflows to 0
    under ``exp``, whose log is a domain error: the sum is taken
    relative to its largest term instead.

    Parameters
    ----------
    values : list of float
        Logs of the terms; ``-inf`` stands for a zero term.

    Returns
    -------
    float
        Log of the sum; ``-inf`` when every term is zero.
    """
    top = max(values)
    if not math.isfinite(top):
        return top
    return top + math.log(sum(math.exp(v - top) for v in values))


def _fmt(value: float | None) -> str:
    """Format one parameter as the original pretty-printer did.

    Parameters
    ----------
    value : float or None
        A parameter, unset parameters being ``None``.

    Returns
    -------
    str
        One decimal, or ``"None"``.
    """
    return "None" if value is None else f"{value:1.1f}"


def _column(x: Tensor, dimension: int | None) -> Tensor:
    """Select the input dimension a kernel acts on.

    Parameters
    ----------
    x : torch.Tensor
        Inputs, shape ``(n, D)``.
    dimension : int or None
        Column index; ``None`` means the first column.

    Returns
    -------
    torch.Tensor
        Shape ``(n,)``.
    """
    return x[:, dimension if dimension is not None else 0]


def _difference(x: Tensor, z: Tensor, dimension: int | None) -> Tensor:
    """Compute pairwise signed differences along one input dimension.

    Parameters
    ----------
    x, z : torch.Tensor
        Inputs, shapes ``(n, D)`` and ``(m, D)``.
    dimension : int or None
        Column index.

    Returns
    -------
    torch.Tensor
        Shape ``(n, m)``, entry ``(i, j)`` being ``x_i - z_j``.
    """
    return _column(x, dimension)[:, None] - _column(z, dimension)[None, :]


def as_input(x: Any) -> Tensor:
    """Convert array-like inputs to a float64 tensor of shape ``(n, D)``.

    Parameters
    ----------
    x : array_like
        One-dimensional inputs become a single column.

    Returns
    -------
    torch.Tensor
        Shape ``(n, D)``, dtype float64.
    """
    t = torch.as_tensor(np.asarray(x, float), dtype=torch.float64)
    return t[:, None] if t.ndim == 1 else t
