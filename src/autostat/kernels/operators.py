"""The operators that combine kernels: their shared code, sum, product.

What this module does
    It defines :class:`_Operator`, the shared code of kernels with
    operands, with :class:`SumKernel` and :class:`ProductKernel`. The two
    switches built on :class:`_Operator` live in
    :mod:`autostat.kernels.switches`.

Provenance
    The operators of ``flexible_function.py`` with GPML's ``covSum`` and
    ``covProd``.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>. The ported design is (c) 2013-2015
James Robert Lloyd, David Duvenaud and Roger Grosse, MIT licence, reproduced
in ``LICENSE-ORIGINAL``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

import numpy as np
import torch

from .core import Kernel
from .helpers import Tensor, _log_sum_exp


class _Operator(Kernel):
    """Shared parameter bookkeeping for kernels built from other kernels."""

    is_operator = True
    arity: ClassVar[int | str] = "n"
    #: Parameters the operator owns, stored before its operands' parameters.
    own_params: ClassVar[tuple[str, ...]] = ()

    @property
    def param_vector(self) -> np.ndarray:
        """Own parameters, then each operand's, in order.

        Returns
        -------
        numpy.ndarray
            The concatenation.
        """
        own = np.array([getattr(self, n) for n in self.own_params], float)
        return np.concatenate([own, *(o.param_vector for o in self.operands)])

    @property
    def num_params(self) -> int:
        """Own parameters plus every operand's.

        Returns
        -------
        int
            The total.
        """
        return len(self.own_params) + sum(o.num_params for o in self.operands)

    def load_param_vector(self, params: Any) -> None:
        """Distribute a flat vector over the operator and its operands.

        Parameters
        ----------
        params : array_like
            Exactly :attr:`num_params` values.
        """
        values = np.asarray(params, float).ravel()
        for i, name in enumerate(self.own_params):
            setattr(self, name, float(values[i]))
        start = len(self.own_params)
        for o in self.operands:
            end = start + o.num_params
            o.load_param_vector(values[start:end])
            start = end

    @property
    def depth(self) -> int:
        """One more than the deepest operand.

        Returns
        -------
        int
            Nesting depth.
        """
        return max(o.depth for o in self.operands) + 1

    def initialise_params(
        self, rng: np.random.Generator, sd: float, shape: dict[str, Any]
    ) -> None:
        """Initialise every operand.

        Parameters
        ----------
        rng : numpy.random.Generator
            Source of randomness.
        sd : float
            Spread on the log scale.
        shape : dict
            Data summary.
        """
        for o in self.operands:
            o.initialise_params(rng, sd, shape)

    def out_of_bounds(self, shape: dict[str, Any]) -> bool:
        """Report whether any operand left its bounds.

        Parameters
        ----------
        shape : dict
            Data summary.

        Returns
        -------
        bool
            True if any operand is out of bounds.
        """
        return any(o.out_of_bounds(shape) for o in self.operands)

    def operand_slices(self, theta: Tensor) -> Iterator[tuple[Kernel, Tensor]]:
        """Pair each operand with its slice of the parameter tensor.

        Parameters
        ----------
        theta : torch.Tensor
            This operator's full parameter tensor.

        Yields
        ------
        tuple of (Kernel, torch.Tensor)
            Operand and its parameters.
        """
        start = len(self.own_params)
        for o in self.operands:
            end = start + o.num_params
            yield o, theta[start:end]
            start = end

    def to_dict(self) -> dict[str, Any]:
        """Describe the operator, its own parameters and its operands.

        Returns
        -------
        dict
            Inverted by :func:`from_dict`.
        """
        out: dict[str, Any] = {"type": type(self).__name__}
        if self.own_params:
            out["dimension"] = self.dimension
        out.update({name: getattr(self, name) for name in self.own_params})
        out["operands"] = [o.to_dict() for o in self.operands]
        return out

    def multiply_by_const(self, sf: float) -> None:
        """Scale every operand.

        Parameters
        ----------
        sf : float
            Log standard deviation of the constant.
        """
        for o in self.operands:
            o.multiply_by_const(sf)


class SumKernel(_Operator):
    """Sum ``k1 + k2 + ...``."""

    id = "Sum"
    is_abelian = True

    def __init__(self, operands: list[Kernel] | None = None) -> None:
        """Create a sum.

        Parameters
        ----------
        operands : list of Kernel, optional
            Summands.
        """
        self.operands = list(operands or [])

    def copy(self) -> Kernel:
        """Return a deep copy.

        Returns
        -------
        Kernel
            New sum of copied operands.
        """
        return SumKernel([o.copy() for o in self.operands])

    @property
    def is_stationary(self) -> bool:
        """Report stationarity when every summand is stationary.

        Returns
        -------
        bool
            The conjunction.
        """
        return all(o.is_stationary for o in self.operands)

    @property
    def sf(self) -> float:
        """Log standard deviation of the sum of stationary summands.

        Returns
        -------
        float
            Half the log of the summed variances.

        Raises
        ------
        RuntimeError
            If a summand is non-stationary.
        """
        if not self.is_stationary:
            raise RuntimeError("non-stationary kernels have no scale factor")
        return 0.5 * _log_sum_exp([2 * o.sf for o in self.operands])

    @property
    def effective_params(self) -> int:
        """Total of the summands' effective parameters.

        Returns
        -------
        int
            The sum.
        """
        return sum(o.effective_params for o in self.operands)

    def cov(self, x: Tensor, z: Tensor, theta: Tensor, same: bool) -> Tensor:
        """Add the operands' covariances.

        Parameters
        ----------
        x, z : torch.Tensor
            Inputs.
        theta : torch.Tensor
            Operands' parameters, concatenated.
        same : bool
            Passed to the operands.

        Returns
        -------
        torch.Tensor
            Shape ``(n, m)``.
        """
        out = torch.zeros(x.shape[0], z.shape[0], dtype=torch.float64)
        for o, t in self.operand_slices(theta):
            out = out + o.cov(x, z, t, same)
        return out

    def __repr__(self) -> str:
        """Render the original's format.

        Returns
        -------
        str
            ``SumKernel(operands=[...])``.
        """
        return f"SumKernel(operands=[{', '.join(repr(o) for o in self.operands)}])"

    def pretty_print(self) -> str:
        """Render the summands joined by ``+``.

        Returns
        -------
        str
            Parenthesised sum.
        """
        return "( " + " + ".join(o.pretty_print() for o in self.operands) + " )"

    def structure(self) -> str:
        """Render the summands' structures joined by ``+``.

        Returns
        -------
        str
            E.g. ``WN + SE``.
        """
        return " + ".join(o.structure() for o in self.operands)

    def structure_key(self) -> str:
        """Render the summands' keys, sorted, joined by ``+``.

        Returns
        -------
        str
            Equal for sums of the same structures in any order.
        """
        return " + ".join(sorted(o.structure_key() for o in self.operands))


class ProductKernel(_Operator):
    """Product ``k1 x k2 x ...``."""

    id = "Product"
    is_abelian = True

    def __init__(self, operands: list[Kernel] | None = None) -> None:
        """Create a product.

        Parameters
        ----------
        operands : list of Kernel, optional
            Factors.
        """
        self.operands = list(operands or [])

    def copy(self) -> Kernel:
        """Return a deep copy.

        Returns
        -------
        Kernel
            New product of copied operands.
        """
        return ProductKernel([o.copy() for o in self.operands])

    @property
    def is_stationary(self) -> bool:
        """Report stationarity when every factor is stationary.

        Returns
        -------
        bool
            The conjunction.
        """
        return all(o.is_stationary for o in self.operands)

    @property
    def sf(self) -> float:
        """Log standard deviation: the factors' log scales add up.

        Returns
        -------
        float
            The sum of log scales.

        Raises
        ------
        RuntimeError
            If a factor is non-stationary.
        """
        if not self.is_stationary:
            raise RuntimeError("non-stationary kernels have no scale factor")
        return sum(o.sf for o in self.operands)

    @property
    def effective_params(self) -> int:
        """Factors' parameters minus the redundant scale of each extra factor.

        Returns
        -------
        int
            The count BIC uses.
        """
        total = sum(o.effective_params for o in self.operands)
        return total - (len(self.operands) - 1)

    def multiply_by_const(self, sf: float) -> None:
        """Scale the first factor only, which scales the product once.

        Parameters
        ----------
        sf : float
            Log standard deviation of the constant.
        """
        self.operands[0].multiply_by_const(sf)

    def cov(self, x: Tensor, z: Tensor, theta: Tensor, same: bool) -> Tensor:
        """Multiply the operands' covariances elementwise.

        Parameters
        ----------
        x, z : torch.Tensor
            Inputs.
        theta : torch.Tensor
            Operands' parameters, concatenated.
        same : bool
            Passed to the operands.

        Returns
        -------
        torch.Tensor
            Shape ``(n, m)``.
        """
        out = torch.ones(x.shape[0], z.shape[0], dtype=torch.float64)
        for o, t in self.operand_slices(theta):
            out = out * o.cov(x, z, t, same)
        return out

    def __repr__(self) -> str:
        """Render the original's format.

        Returns
        -------
        str
            ``ProductKernel(operands=[...])``.
        """
        return f"ProductKernel(operands=[{', '.join(repr(o) for o in self.operands)}])"

    def pretty_print(self) -> str:
        """Render the factors joined by ``x``.

        Returns
        -------
        str
            Parenthesised product.
        """
        return "( " + " x ".join(o.pretty_print() for o in self.operands) + " )"

    def structure(self) -> str:
        """Render the factors' structures joined by ``x``.

        Returns
        -------
        str
            E.g. ``Per x SE``; sums inside are parenthesised.
        """
        parts = [
            f"({o.structure()})" if isinstance(o, SumKernel) else o.structure()
            for o in self.operands
        ]
        return " x ".join(parts)

    def structure_key(self) -> str:
        """Render the factors' keys, sorted, joined by ``x``.

        Returns
        -------
        str
            Equal for products of the same structures in any order.
        """
        parts = [
            f"({o.structure_key()})" if isinstance(o, SumKernel) else o.structure_key()
            for o in self.operands
        ]
        return " x ".join(sorted(parts))
