"""The base kernels: smooth, periodic, linear, constant, noise and the rest.

What this module does
    It defines :class:`_BaseKernel`, the shared code of kernels without
    operands, with the leaves the grammar introduces: squared exponential,
    gamma-exponential, rational quadratic, periodic, linear, constant,
    white noise plus the zero and none kernels the algebra uses. Each
    draws its initial parameters from the data's shape.

Provenance
    The kernels of ``flexible_function.py`` together with the MATLAB
    covariance functions of the GPML toolbox they compiled to, number for
    number: log lengthscales, log scale factors, log periods.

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
from .helpers import Tensor, _column, _difference

#: Above this lengthscale the periodic kernel is evaluated at its limit,
#: ``cos(2 pi r / p)``, as GPML's ``covPeriodicNoDC`` did. The closed form
#: cancels catastrophically there.
PERIODIC_ELL_LIMIT = 1e4


class _BaseKernel(Kernel):
    """Shared constructor, copy and scale handling for base kernels."""

    def __init__(self, dimension: int | None = None, **params: float | None) -> None:
        """Create a base kernel with some or all parameters set.

        Parameters
        ----------
        dimension : int, optional
            Input dimension; ignored by thunks.
        **params : float or None
            Values for names in :attr:`param_names`; missing ones stay unset.

        Raises
        ------
        TypeError
            On an unknown parameter name.
        """
        self.dimension = None if self.is_thunk else dimension
        for name in self.param_names:
            setattr(self, name, params.pop(name, None))
        if params:
            raise TypeError(f"unknown parameters for {self.id}: {sorted(params)}")

    def copy(self) -> Kernel:
        """Return an independent copy with the same parameters.

        Returns
        -------
        Kernel
            Same class, same values.
        """
        params = {name: getattr(self, name) for name in self.param_names}
        return type(self)(dimension=self.dimension, **params)

    @property
    def sf(self) -> float:
        """Stored log scale factor.

        Returns
        -------
        float
            The ``sf`` parameter.
        """
        return self.__dict__["sf"]

    @sf.setter
    def sf(self, value: float) -> None:
        """Store the log scale factor.

        Parameters
        ----------
        value : float
            New log scale factor.
        """
        self.__dict__["sf"] = value

    def multiply_by_const(self, sf: float) -> None:
        """Add ``sf`` to the log scale factor.

        Parameters
        ----------
        sf : float
            Log standard deviation of the absorbed constant.

        Raises
        ------
        RuntimeError
            For a kernel without a scale factor.
        """
        if "sf" not in self.param_names:
            raise RuntimeError(f"{self.id} has no scale factor to absorb a constant")
        self.sf = self.sf + sf


def _output_scale(rng: np.random.Generator, sd: float, shape: dict[str, Any]) -> float:
    """Draw a log scale factor near the data's scale or near one.

    Parameters
    ----------
    rng : numpy.random.Generator
        Source of randomness.
    sd : float
        Spread on the log scale.
    shape : dict
        Data summary.

    Returns
    -------
    float
        A log scale factor.
    """
    return rng.normal(shape["y_sd"] if rng.random() < 0.5 else 0.0, sd)


def _input_lengthscale(
    rng: np.random.Generator, sd: float, shape: dict[str, Any], d: int | None
) -> float:
    """Draw a log lengthscale near the input spread or near twice its range.

    Parameters
    ----------
    rng : numpy.random.Generator
        Source of randomness.
    sd : float
        Spread on the log scale.
    shape : dict
        Data summary.
    d : int or None
        Input dimension.

    Returns
    -------
    float
        A log lengthscale; the long one is close to "no variation".
    """
    d = d or 0
    if rng.random() < 0.5:
        return rng.normal(shape["x_sd"][d], sd)
    return rng.normal(math.log(2 * (shape["x_max"][d] - shape["x_min"][d])), sd)


class ZeroKernel(_BaseKernel):
    """The zero covariance. It appears inside decomposed changepoints."""

    id = "Zero"
    is_thunk = True

    @property
    def sf(self) -> float:
        """Log scale of zero.

        Returns
        -------
        float
            Minus infinity.
        """
        return -math.inf

    def multiply_by_const(self, sf: float) -> None:
        """Leave zero unchanged: a scaled zero is zero.

        Parameters
        ----------
        sf : float
            Ignored.
        """

    def cov(self, x: Tensor, z: Tensor, theta: Tensor, same: bool) -> Tensor:
        """Return zeros.

        Parameters
        ----------
        x, z : torch.Tensor
            Inputs.
        theta : torch.Tensor
            Empty.
        same : bool
            Ignored.

        Returns
        -------
        torch.Tensor
            Zeros of shape ``(n, m)``.
        """
        return torch.zeros(x.shape[0], z.shape[0], dtype=torch.float64)

    def __repr__(self) -> str:
        """Render ``ZeroKernel()``.

        Returns
        -------
        str
            The constructor call.
        """
        return "ZeroKernel()"


class NoneKernel(_BaseKernel):
    """Placeholder the grammar uses to delete a sub-expression."""

    id = "None"
    is_thunk = True

    def multiply_by_const(self, sf: float) -> None:
        """Leave the placeholder unchanged.

        Parameters
        ----------
        sf : float
            Ignored.
        """

    def __repr__(self) -> str:
        """Render ``NoneKernel()``.

        Returns
        -------
        str
            The constructor call.
        """
        return "NoneKernel()"


class NoiseKernel(_BaseKernel):
    """White noise (``WN``): ``sf^2`` on the diagonal of a set with itself."""

    id = "Noise"
    is_thunk = True
    param_names = ("sf",)

    def initialise_params(
        self, rng: np.random.Generator, sd: float, shape: dict[str, Any]
    ) -> None:
        """Draw the noise scale near a tenth of the data's or near one.

        Parameters
        ----------
        rng : numpy.random.Generator
            Source of randomness.
        sd : float
            Spread on the log scale.
        shape : dict
            Data summary.
        """
        if self.sf is None:
            loc = shape["y_sd"] - math.log(10) if rng.random() < 0.5 else 0.0
            self.sf = rng.normal(loc, sd)

    def cov(self, x: Tensor, z: Tensor, theta: Tensor, same: bool) -> Tensor:
        """Return ``sf^2 I`` on a set with itself, zeros otherwise.

        Parameters
        ----------
        x, z : torch.Tensor
            Inputs.
        theta : torch.Tensor
            ``[sf]``.
        same : bool
            Whether ``x`` and ``z`` are the same points.

        Returns
        -------
        torch.Tensor
            Shape ``(n, m)``.
        """
        if not same:
            return torch.zeros(x.shape[0], z.shape[0], dtype=torch.float64)
        return torch.exp(2 * theta[0]) * torch.eye(x.shape[0], dtype=torch.float64)


class ConstKernel(_BaseKernel):
    """Constant covariance ``sf^2`` (``C``): a random offset."""

    id = "Const"
    is_thunk = True
    param_names = ("sf",)

    def initialise_params(
        self, rng: np.random.Generator, sd: float, shape: dict[str, Any]
    ) -> None:
        """Draw the scale near the data's mean, its spread, or one.

        The original drew two independent uniforms here, so its three branches
        have probabilities 1/3, 4/9 and 2/9 instead of thirds. This port keeps
        that behaviour.

        Parameters
        ----------
        rng : numpy.random.Generator
            Source of randomness.
        sd : float
            Spread on the log scale.
        shape : dict
            Data summary.
        """
        if self.sf is not None:
            return
        if rng.random() < 1 / 3:
            loc = math.log(abs(shape["y_mean"]) + 1e-300)
        elif rng.random() < 2 / 3:
            loc = shape["y_sd"]
        else:
            loc = 0.0
        self.sf = rng.normal(loc, sd)

    def cov(self, x: Tensor, z: Tensor, theta: Tensor, same: bool) -> Tensor:
        """Return ``sf^2`` everywhere.

        Parameters
        ----------
        x, z : torch.Tensor
            Inputs.
        theta : torch.Tensor
            ``[sf]``.
        same : bool
            Ignored.

        Returns
        -------
        torch.Tensor
            Shape ``(n, m)``.
        """
        ones = torch.ones(x.shape[0], z.shape[0], dtype=torch.float64)
        return torch.exp(2 * theta[0]) * ones


class SqExpKernel(_BaseKernel):
    """Squared exponential (``SE``, GPML ``covSEiso``): a smooth local function."""

    id = "SE"
    param_names = ("lengthscale", "sf")

    def initialise_params(
        self, rng: np.random.Generator, sd: float, shape: dict[str, Any]
    ) -> None:
        """Draw the lengthscale and scale from the data's summary.

        Parameters
        ----------
        rng : numpy.random.Generator
            Source of randomness.
        sd : float
            Spread on the log scale.
        shape : dict
            Data summary.
        """
        if self.lengthscale is None:
            self.lengthscale = _input_lengthscale(rng, sd, shape, self.dimension)
        if self.sf is None:
            self.sf = _output_scale(rng, sd, shape)

    def cov(self, x: Tensor, z: Tensor, theta: Tensor, same: bool) -> Tensor:
        """Return ``sf^2 exp(-r^2 / 2 l^2)``.

        Parameters
        ----------
        x, z : torch.Tensor
            Inputs.
        theta : torch.Tensor
            ``[log l, log sf]``.
        same : bool
            Ignored.

        Returns
        -------
        torch.Tensor
            Shape ``(n, m)``.
        """
        r = _difference(x, z, self.dimension) / torch.exp(theta[0])
        return torch.exp(2 * theta[1]) * torch.exp(-0.5 * r**2)


class GammaExpKernel(_BaseKernel):
    """Gamma-exponential (``GE``): ``sf^2 exp(-(|r| / l)^gamma)``, from AutoGP.

    With ``gamma = 2`` it is a squared exponential of lengthscale
    ``l / sqrt(2)``. Below 2 its sample paths are continuous but nowhere
    differentiable; ``gamma = 1`` gives the Ornstein-Uhlenbeck kernel. It is
    not in the 2013 or 2014 grammar. :mod:`autostat.smc` uses it and the
    report describes it.
    """

    id = "GE"
    param_names = ("lengthscale", "gamma", "sf")

    def initialise_params(
        self, rng: np.random.Generator, sd: float, shape: dict[str, Any]
    ) -> None:
        """Draw the lengthscale and scale as for ``SE``, the exponent in ``(0, 2]``.

        Parameters
        ----------
        rng : numpy.random.Generator
            Source of randomness.
        sd : float
            Spread on the log scale.
        shape : dict
            Data summary.
        """
        if self.lengthscale is None:
            self.lengthscale = _input_lengthscale(rng, sd, shape, self.dimension)
        if self.gamma is None:
            self.gamma = rng.uniform(0.5, 2.0)
        if self.sf is None:
            self.sf = _output_scale(rng, sd, shape)

    def cov(self, x: Tensor, z: Tensor, theta: Tensor, same: bool) -> Tensor:
        """Return ``sf^2 exp(-(|r| / l)^gamma)``.

        Parameters
        ----------
        x, z : torch.Tensor
            Inputs.
        theta : torch.Tensor
            ``[log l, gamma, log sf]``; the exponent is not on a log scale.
        same : bool
            Ignored.

        Returns
        -------
        torch.Tensor
            Shape ``(n, m)``.
        """
        r = torch.abs(_difference(x, z, self.dimension)) / torch.exp(theta[0])
        return torch.exp(2 * theta[2]) * torch.exp(-(r ** theta[1]))


class RQKernel(_BaseKernel):
    """Rational quadratic (``RQ``, GPML ``covRQiso``): a scale mixture of SEs."""

    id = "RQ"
    param_names = ("lengthscale", "sf", "alpha")

    def initialise_params(
        self, rng: np.random.Generator, sd: float, shape: dict[str, Any]
    ) -> None:
        """Draw lengthscale, scale and shape.

        The original had no data-driven heuristic for ``alpha`` and drew it
        with twice the usual spread.

        Parameters
        ----------
        rng : numpy.random.Generator
            Source of randomness.
        sd : float
            Spread on the log scale.
        shape : dict
            Data summary.
        """
        if self.lengthscale is None:
            self.lengthscale = _input_lengthscale(rng, sd, shape, self.dimension)
        if self.sf is None:
            self.sf = _output_scale(rng, sd, shape)
        if self.alpha is None:
            self.alpha = rng.normal(0.0, 2 * sd)

    def cov(self, x: Tensor, z: Tensor, theta: Tensor, same: bool) -> Tensor:
        """Return ``sf^2 (1 + r^2 / (2 alpha l^2))^(-alpha)``.

        Parameters
        ----------
        x, z : torch.Tensor
            Inputs.
        theta : torch.Tensor
            ``[log l, log sf, log alpha]``.
        same : bool
            Ignored.

        Returns
        -------
        torch.Tensor
            Shape ``(n, m)``.
        """
        alpha = torch.exp(theta[2])
        r2 = (_difference(x, z, self.dimension) / torch.exp(theta[0])) ** 2
        return torch.exp(2 * theta[1]) * (1 + 0.5 * r2 / alpha) ** (-alpha)


class PeriodicKernel(_BaseKernel):
    """Periodic kernel with its constant removed (``Per``, ``covPeriodicNoDC``).

    ``k(r) = sf^2 (exp(cos(2 pi r / p) / l^2) - I0(1/l^2)) /
    (exp(1/l^2) - I0(1/l^2))``. Subtracting the zero-frequency term makes the
    kernel average to zero over a period, so a periodic component does not
    masquerade as an offset. That is why the authors replaced the textbook
    form, which survives in their code as ``PeriodicKernelOLD``.

    The evaluation goes through the exponentially scaled Bessel function
    ``i0e``: the same quotient multiplied above and below by ``exp(-1/l^2)``.
    It stays stable at every lengthscale for which GPML needed two branches.
    """

    id = "Per"
    param_names = ("lengthscale", "period", "sf")

    def initialise_params(
        self, rng: np.random.Generator, sd: float, shape: dict[str, Any]
    ) -> None:
        """Draw the shape, the period and the scale.

        The three period centres (``0``, ``-3.95`` and ``-5.9`` in log input
        units) are the constants the original ran with. Its data-dependent
        versions are commented out in the 2014 source.

        Parameters
        ----------
        rng : numpy.random.Generator
            Source of randomness.
        sd : float
            Spread on the log scale.
        shape : dict
            Data summary.
        """
        if self.lengthscale is None:
            self.lengthscale = rng.normal(0.0, sd)
        hints = shape.get("period_hints") or []
        if (
            self.period is None
            and hints
            and rng.random() < shape.get("hint_share", 0.5)
        ):
            # A period the business expects, a few per cent either way.
            self.period = rng.normal(hints[rng.integers(len(hints))], 0.05)
        if self.period is None:
            if rng.random() < 0.33:
                loc = 0.0
            elif rng.random() < 0.5:
                loc = -3.95
            else:
                loc = -5.9
            self.period = rng.normal(loc, sd)
        if self.sf is None:
            self.sf = _output_scale(rng, sd, shape)

    def cov(self, x: Tensor, z: Tensor, theta: Tensor, same: bool) -> Tensor:
        """Evaluate the zero-mean periodic covariance.

        Parameters
        ----------
        x, z : torch.Tensor
            Inputs.
        theta : torch.Tensor
            ``[log l, log p, log sf]``.
        same : bool
            Ignored.

        Returns
        -------
        torch.Tensor
            Shape ``(n, m)``.
        """
        ell = torch.exp(theta[0])
        distance = torch.abs(_difference(x, z, self.dimension))
        angle = 2 * math.pi * distance / torch.exp(theta[1])
        inverse = 1 / ell**2
        b0 = torch.special.i0e(inverse)
        closed = (torch.exp((torch.cos(angle) - 1) * inverse) - b0) / (1 - b0)
        profile = torch.where(ell > PERIODIC_ELL_LIMIT, torch.cos(angle), closed)
        return torch.exp(2 * theta[2]) * profile

    def out_of_bounds(self, shape: dict[str, Any]) -> bool:
        """Reject periods shorter than the sampling allows or too long to repeat.

        Parameters
        ----------
        shape : dict
            Data summary, with ``min_period`` and ``max_period``.

        Returns
        -------
        bool
            True outside the bounds.
        """
        d = self.dimension or 0
        min_period = shape.get("min_period")
        too_short = min_period is not None and self.period < min_period[d]
        return too_short or self.period > shape["max_period"][d]


class LinearKernel(_BaseKernel):
    """Linear (``Lin``, GPML ``covLinear``): ``sf^2 (x - location)(z - location)``."""

    id = "Lin"
    param_names = ("sf", "location")

    @property
    def is_stationary(self) -> bool:
        """Report non-stationarity.

        Returns
        -------
        bool
            False.
        """
        return False

    def initialise_params(
        self, rng: np.random.Generator, sd: float, shape: dict[str, Any]
    ) -> None:
        """Draw the slope scale and the location.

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
        if self.sf is None:
            draw = rng.random()
            if draw < 1 / 3:
                loc = shape["y_sd"] - shape["x_sd"][d]
            elif draw < 2 / 3:
                loc = math.log(abs((shape["y_max"] - shape["y_min"]) / span))
            else:
                loc = 0.0
            self.sf = rng.normal(loc, sd)
        if self.location is None:
            # Uniform over three times the data range, centred on it.
            lo, hi = shape["x_min"][d], shape["x_max"][d]
            self.location = rng.uniform(2 * lo - hi, 2 * hi - lo)

    def cov(self, x: Tensor, z: Tensor, theta: Tensor, same: bool) -> Tensor:
        """Return ``sf^2 (x - c)(z - c)``.

        Parameters
        ----------
        x, z : torch.Tensor
            Inputs.
        theta : torch.Tensor
            ``[log sf, c]``.
        same : bool
            Ignored.

        Returns
        -------
        torch.Tensor
            Shape ``(n, m)``.
        """
        scale = torch.exp(theta[0])
        xs = (_column(x, self.dimension) - theta[1]) * scale
        zs = (_column(z, self.dimension) - theta[1]) * scale
        return xs[:, None] * zs[None, :]
