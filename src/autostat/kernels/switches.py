"""The operators that switch between two kernels: changepoint, change window.

What this module does
    It defines :class:`_Switch`, the shared code of the two switching
    operators, with :class:`ChangePointKernel` (the first kernel before a
    location, the second after) and :class:`ChangeWindowKernel` (the second
    kernel inside a window, the first outside). Known event dates in the
    data's shape seed their locations.

Provenance
    The changepoint operators of ``flexible_function.py`` with the
    sigmoid-weighted covariance functions of GPML the original compiled
    them to.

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

from .core import Kernel
from .helpers import Tensor, _column, _fmt
from .operators import _Operator


def _inside(shape: dict[str, Any], d: int) -> list[float]:
    """Keep the known event dates that fall inside the data.

    Parameters
    ----------
    shape : dict
        Data summary, with the optional ``location_hints``.
    d : int
        Input dimension.

    Returns
    -------
    list of float
        The dates strictly between the first and last input.
    """
    low, high = shape["x_min"][d], shape["x_max"][d]
    return [t for t in shape.get("location_hints") or [] if low < t < high]


class _Switch(_Operator):
    """Shared code for the two operators that switch between two kernels."""

    arity = 2
    is_abelian = False

    @property
    def is_stationary(self) -> bool:
        """Report non-stationarity: the switch depends on absolute position.

        Returns
        -------
        bool
            False.
        """
        return False

    def weight(self, x: Tensor, theta: Tensor) -> Tensor:
        """Return the weight of the second operand at each input.

        Parameters
        ----------
        x : torch.Tensor
            Inputs.
        theta : torch.Tensor
            The operator's own parameters first.

        Returns
        -------
        torch.Tensor
            Values in ``[0, 1]``, shape ``(n,)``.

        Raises
        ------
        NotImplementedError
            Always: the change-point and change-window operators override it.
        """
        raise NotImplementedError

    def cov(self, x: Tensor, z: Tensor, theta: Tensor, same: bool) -> Tensor:
        """Blend: ``(1 - w(x)) k1 (1 - w(z)) + w(x) k2 w(z)``.

        Parameters
        ----------
        x, z : torch.Tensor
            Inputs.
        theta : torch.Tensor
            Own parameters, then the two operands'.
        same : bool
            Passed to the operands.

        Returns
        -------
        torch.Tensor
            Shape ``(n, m)``.
        """
        wx, wz = self.weight(x, theta), self.weight(z, theta)
        (k1, t1), (k2, t2) = self.operand_slices(theta)
        first = (1 - wx)[:, None] * k1.cov(x, z, t1, same) * (1 - wz)[None, :]
        second = wx[:, None] * k2.cov(x, z, t2, same) * wz[None, :]
        return first + second

    def __repr__(self) -> str:
        """Render the original's format.

        Returns
        -------
        str
            Constructor call with own parameters then operands.
        """
        own = ", ".join(f"{n}={getattr(self, n)!r}" for n in self.own_params)
        ops = ", ".join(repr(o) for o in self.operands)
        head = f"{type(self).__name__}(dimension={self.dimension}, {own}"
        return f"{head}, operands=[ {ops} ])"

    def pretty_print(self) -> str:
        """Render own parameters to one decimal, then both operands.

        Returns
        -------
        str
            E.g. ``CP(dim=0, location=1974.1, steepness=3.8, ..., ...)``.
        """
        own = ", ".join(f"{n}={_fmt(getattr(self, n))}" for n in self.own_params)
        a, b = (o.pretty_print() for o in self.operands)
        return f"{self.id}(dim={self.dimension}, {own}, {a}, {b})"

    def structure(self) -> str:
        """Render ``CP(k1, k2)`` or ``CW(k1, k2)``.

        Returns
        -------
        str
            The structure.
        """
        return f"{self.id}({', '.join(o.structure() for o in self.operands)})"

    def structure_key(self) -> str:
        """Render ``CP(k1, k2)`` or ``CW(k1, k2)`` from the operands' keys.

        Returns
        -------
        str
            The operands keep their order: a switch is not commutative.
        """
        return f"{self.id}({', '.join(o.structure_key() for o in self.operands)})"


class ChangePointKernel(_Switch):
    """Changepoint (``CP``, ``covChangePointMultiD``): a sigmoidal switch.

    The weight of the second kernel is
    ``(1 + tanh((x - location) exp(steepness))) / 2``.
    """

    id = "CP"
    own_params = ("location", "steepness")

    def __init__(
        self,
        dimension: int | None = None,
        location: float | None = None,
        steepness: float | None = None,
        operands: list[Kernel] | None = None,
    ) -> None:
        """Create a changepoint between two kernels.

        Parameters
        ----------
        dimension : int, optional
            Input dimension of the switch.
        location : float, optional
            Where the switch is half-way.
        steepness : float, optional
            Log of the switch's inverse width.
        operands : list of Kernel
            Exactly two kernels: before, then after.

        Raises
        ------
        ValueError
            Unless there are exactly two operands.
        """
        self.dimension = dimension
        self.location = location
        self.steepness = steepness
        self.operands = list(operands or [])
        if len(self.operands) != 2:
            raise ValueError("a changepoint switches between exactly two kernels")

    def copy(self) -> Kernel:
        """Return a deep copy.

        Returns
        -------
        Kernel
            Same parameters, copied operands.
        """
        return ChangePointKernel(
            self.dimension,
            self.location,
            self.steepness,
            [o.copy() for o in self.operands],
        )

    @property
    def effective_params(self) -> int:
        """Location and steepness plus the operands'.

        Returns
        -------
        int
            The count BIC uses.
        """
        return 2 + sum(o.effective_params for o in self.operands)

    def weight(self, x: Tensor, theta: Tensor) -> Tensor:
        """Sigmoid rising through ``location``.

        Parameters
        ----------
        x : torch.Tensor
            Inputs.
        theta : torch.Tensor
            ``[location, log steepness, ...]``.

        Returns
        -------
        torch.Tensor
            Shape ``(n,)``.
        """
        u = (_column(x, self.dimension) - theta[0]) * torch.exp(theta[1])
        return 0.5 + 0.5 * torch.tanh(u)

    def initialise_params(
        self, rng: np.random.Generator, sd: float, shape: dict[str, Any]
    ) -> None:
        """Draw a location inside the data and a steepness from its span.

        Parameters
        ----------
        rng : numpy.random.Generator
            Source of randomness.
        sd : float
            Spread on the log scale.
        shape : dict
            Data summary.
        """
        d = self.dimension or 0
        span = shape["x_max"][d] - shape["x_min"][d]
        hints = _inside(shape, d)
        if (
            self.location is None
            and hints
            and rng.random() < shape.get("hint_share", 0.5)
        ):
            # A known event's date, give or take one per cent of the span.
            self.location = rng.normal(hints[rng.integers(len(hints))], 0.01 * span)
        if self.location is None:
            self.location = rng.uniform(shape["x_min"][d], shape["x_max"][d])
        if self.steepness is None:
            self.steepness = rng.normal(3.3 - math.log(span), 1.0)
        super().initialise_params(rng, sd, shape)

    def out_of_bounds(self, shape: dict[str, Any]) -> bool:
        """Reject changepoints outside the data or too gradual to mean anything.

        Parameters
        ----------
        shape : dict
            Data summary.

        Returns
        -------
        bool
            True outside the bounds.
        """
        d = self.dimension or 0
        span = shape["x_max"][d] - shape["x_min"][d]
        return (
            self.location < shape["x_min"][d]
            or self.location > shape["x_max"][d]
            or self.steepness < -math.log(span) + 2.3
            or super().out_of_bounds(shape)
        )


class ChangeWindowKernel(_Switch):
    """Change window (``CW``, ``covChangeWindowMultiD``).

    The second kernel acts inside a window: the product of a rising and a
    falling sigmoid, centred on ``location``, of width ``exp(width)``.
    """

    id = "CW"
    own_params = ("location", "steepness", "width")

    def __init__(
        self,
        dimension: int | None = None,
        location: float | None = None,
        steepness: float | None = None,
        width: float | None = None,
        operands: list[Kernel] | None = None,
    ) -> None:
        """Create a change window between two kernels.

        Parameters
        ----------
        dimension : int, optional
            Input dimension of the window.
        location : float, optional
            Centre of the window.
        steepness : float, optional
            Log of the edges' inverse width.
        width : float, optional
            Log of the window's width.
        operands : list of Kernel
            Exactly two kernels: outside, then inside.

        Raises
        ------
        ValueError
            Unless there are exactly two operands.
        """
        self.dimension = dimension
        self.location = location
        self.steepness = steepness
        self.width = width
        self.operands = list(operands or [])
        if len(self.operands) != 2:
            raise ValueError("a change window switches between exactly two kernels")

    def copy(self) -> Kernel:
        """Return a deep copy.

        Returns
        -------
        Kernel
            Same parameters, copied operands.
        """
        return ChangeWindowKernel(
            self.dimension,
            self.location,
            self.steepness,
            self.width,
            [o.copy() for o in self.operands],
        )

    @property
    def effective_params(self) -> int:
        """Location, steepness and width plus the operands'.

        Returns
        -------
        int
            The count BIC uses.
        """
        return 3 + sum(o.effective_params for o in self.operands)

    def weight(self, x: Tensor, theta: Tensor) -> Tensor:
        """Smooth indicator of the window.

        Parameters
        ----------
        x : torch.Tensor
            Inputs.
        theta : torch.Tensor
            ``[location, log steepness, log width, ...]``.

        Returns
        -------
        torch.Tensor
            Shape ``(n,)``.
        """
        steep = torch.exp(theta[1])
        half = 0.5 * torch.exp(theta[2])
        col = _column(x, self.dimension)
        rise = 0.5 + 0.5 * torch.tanh((col - (theta[0] - half)) * steep)
        fall = 0.5 + 0.5 * torch.tanh(-(col - (theta[0] + half)) * steep)
        return rise * fall

    def initialise_params(
        self, rng: np.random.Generator, sd: float, shape: dict[str, Any]
    ) -> None:
        """Draw a location inside the data, a steepness and a small width.

        Parameters
        ----------
        rng : numpy.random.Generator
            Source of randomness.
        sd : float
            Spread on the log scale.
        shape : dict
            Data summary.
        """
        d = self.dimension or 0
        span = shape["x_max"][d] - shape["x_min"][d]
        hints = sorted(_inside(shape, d))
        if (
            self.location is None
            and len(hints) >= 2
            and rng.random() < shape.get("hint_share", 0.5)
        ):
            # A window opened and closed by two known events.
            i, j = sorted(rng.choice(len(hints), size=2, replace=False))
            if hints[j] > hints[i]:
                self.location = (hints[i] + hints[j]) / 2
                self.width = math.log(hints[j] - hints[i])
        if self.location is None:
            self.location = rng.uniform(shape["x_min"][d], shape["x_max"][d])
        if self.steepness is None:
            self.steepness = rng.normal(3.3 - math.log(span), 1.0)
        if self.width is None:
            self.width = rng.normal(math.log(0.1 * span), 1.0)
        super().initialise_params(rng, sd, shape)

    def out_of_bounds(self, shape: dict[str, Any]) -> bool:
        """Reject windows touching the data's edges, too wide or too gradual.

        Parameters
        ----------
        shape : dict
            Data summary.

        Returns
        -------
        bool
            True outside the bounds.
        """
        d = self.dimension or 0
        lo, hi = shape["x_min"][d], shape["x_max"][d]
        span = hi - lo
        half = math.exp(self.width) / 2
        return (
            self.location - half < lo + 0.05 * span
            or self.location + half > hi - 0.05 * span
            or self.width > math.log(0.25 * span)
            or self.steepness < -math.log(span) + 2.3
            or super().out_of_bounds(shape)
        )
