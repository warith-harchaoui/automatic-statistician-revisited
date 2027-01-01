"""The kernel expression: what every covariance function shares.

What this module does
    It defines :class:`Kernel`, the interface the search, the optimiser
    and the report speak: parameters in GPML order, evaluation as a
    ``torch`` expression, ordering, printing, the JSON round trip, the
    operators ``+`` and ``*`` plus the structural algebra (canonical form,
    simplification, additive form, summands).

Why the imports sit at the bottom
    That algebra builds sums, products and base kernels, whose classes
    subclass :class:`Kernel`. They are imported once :class:`Kernel`
    exists, so :mod:`autostat.kernels` imports this module first.

Provenance
    A port of the kernel half of ``flexible_function.py`` from
    ``github.com/jamesrobertlloyd/gpss-research`` (Lloyd, Duvenaud, Grosse,
    Tenenbaum and Ghahramani, AAAI 2014).

Author
------
Warith Harchaoui <warithmetics@deraison.ai>. The ported design is (c) 2013-2015
James Robert Lloyd, David Duvenaud and Roger Grosse, MIT licence, reproduced
in ``LICENSE-ORIGINAL``.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, ClassVar

import numpy as np
import torch

from .helpers import Tensor, _fmt, _log_sum_exp, as_input


class Kernel:
    """Base class for every covariance function, base or operator.

    Parameters live on the instance as plain floats, ``None`` until
    initialised, under the names listed in :attr:`param_names`. A covariance
    is evaluated by :meth:`cov` from a flat tensor slice, so the optimiser
    owns the numbers while the structure stays a Python object.
    """

    #: Parameter names, in GPML order.
    param_names: ClassVar[tuple[str, ...]] = ()
    #: Identifier used in kernel lists such as ``"SE,Per,Lin"``.
    id: ClassVar[str] = "Kernel"
    #: A thunk takes no input dimension (noise, constant, zero).
    is_thunk: ClassVar[bool] = False
    is_operator: ClassVar[bool] = False
    is_abelian: ClassVar[bool | None] = None
    arity: ClassVar[int | str] = 0

    dimension: int | None = None
    operands: list[Kernel]

    # Parameters

    @property
    def param_vector(self) -> np.ndarray:
        """All parameters in GPML order.

        Returns
        -------
        numpy.ndarray
            Float vector of length :attr:`num_params`.
        """
        return np.array([getattr(self, name) for name in self.param_names], float)

    @property
    def num_params(self) -> int:
        """Length of :attr:`param_vector`.

        Returns
        -------
        int
            Parameter count, operands included.
        """
        return len(self.param_names)

    def load_param_vector(self, params: Any) -> None:
        """Set every parameter from a vector in GPML order.

        Parameters
        ----------
        params : array_like
            Exactly :attr:`num_params` values.

        Raises
        ------
        ValueError
            If the length is wrong.
        """
        values = list(np.asarray(params, float).ravel())
        for name, value in zip(self.param_names, values, strict=True):
            setattr(self, name, float(value))

    @property
    def effective_params(self) -> int:
        """Parameters counted by the information criteria.

        Returns
        -------
        int
            For a base kernel, its parameter count.
        """
        return self.num_params

    @property
    def depth(self) -> int:
        """Nesting depth of the expression.

        Returns
        -------
        int
            Zero for a base kernel.
        """
        return 0

    @property
    def is_stationary(self) -> bool:
        """Whether the covariance depends on inputs only through their difference.

        Returns
        -------
        bool
            True unless overridden.
        """
        return True

    @property
    def sf(self) -> float:
        """Log scale factor, the log of the marginal standard deviation.

        Returns
        -------
        float
            The scale factor.

        Raises
        ------
        RuntimeError
            For kernels without one.
        """
        raise RuntimeError(f"{self.id} has no scale factor")

    def multiply_by_const(self, sf: float) -> None:
        """Absorb a multiplicative constant ``exp(2 sf)`` into the scale.

        Parameters
        ----------
        sf : float
            Log standard deviation of the constant.

        Raises
        ------
        RuntimeError
            For kernels without a scale factor.
        """
        raise RuntimeError(f"{self.id} has no scale factor to absorb a constant")

    def initialise_params(
        self, rng: np.random.Generator, sd: float, shape: dict[str, Any]
    ) -> None:
        """Draw every unset parameter from its data-dependent heuristic.

        Parameters
        ----------
        rng : numpy.random.Generator
            Source of randomness.
        sd : float
            Spread of the random restarts, on the log scale.
        shape : dict
            Data summary built by :func:`autostat.search.data_shape`.
        """

    def out_of_bounds(self, shape: dict[str, Any]) -> bool:
        """Whether optimisation drove the kernel outside its sensible range.

        Parameters
        ----------
        shape : dict
            Data summary built by :func:`autostat.search.data_shape`.

        Returns
        -------
        bool
            False unless a subclass sets bounds.
        """
        return False

    # Evaluation

    def cov(self, x: Tensor, z: Tensor, theta: Tensor, same: bool) -> Tensor:
        """Evaluate the covariance matrix between two sets of inputs.

        Parameters
        ----------
        x, z : torch.Tensor
            Inputs, shapes ``(n, D)`` and ``(m, D)``.
        theta : torch.Tensor
            This kernel's parameters, in :attr:`param_vector` order.
        same : bool
            Whether ``x`` and ``z`` are the same points. Only white noise
            reads it: the noise is the identity on a set with itself and zero
            between distinct sets.

        Returns
        -------
        torch.Tensor
            Shape ``(n, m)``.

        Raises
        ------
        NotImplementedError
            Always: every concrete kernel overrides it.
        """
        raise NotImplementedError

    def __call__(self, x: Any, z: Any = None) -> np.ndarray:
        """Evaluate at the stored parameters, for inspection and plotting.

        Parameters
        ----------
        x : array_like
            Inputs.
        z : array_like, optional
            Second set of inputs; defaults to ``x`` itself.

        Returns
        -------
        numpy.ndarray
            The covariance matrix.
        """
        xt = as_input(x)
        same = z is None
        zt = xt if same else as_input(z)
        theta = torch.as_tensor(self.param_vector, dtype=torch.float64)
        with torch.no_grad():
            return self.cov(xt, zt, theta, same).numpy()

    # Identity and order

    def copy(self) -> Kernel:
        """Return a deep copy.

        Returns
        -------
        Kernel
            Shares no mutable state with ``self``.

        Raises
        ------
        NotImplementedError
            Always: every concrete kernel overrides it.
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        """Render the constructor call that rebuilds this kernel.

        Returns
        -------
        str
            The original's format, e.g. ``SqExpKernel(dimension=0, ...)``.
        """
        parts = [] if self.is_thunk else [f"dimension={self.dimension}"]
        parts += [f"{name}={getattr(self, name)!r}" for name in self.param_names]
        return f"{type(self).__name__}({', '.join(parts)})"

    def __eq__(self, other: object) -> bool:
        """Compare structure and parameters through the representation.

        Parameters
        ----------
        other : object
            Anything.

        Returns
        -------
        bool
            True when both representations agree.
        """
        return isinstance(other, Kernel) and repr(self) == repr(other)

    def __lt__(self, other: Kernel) -> bool:
        """Order kernels by class name, then representation.

        The original relied on Python 2's ``__cmp__``. This total order sorts
        the operands of sums and products into a canonical form.

        Parameters
        ----------
        other : Kernel
            Kernel to compare with.

        Returns
        -------
        bool
            True when ``self`` sorts first.
        """
        mine = (type(self).__name__, repr(self))
        theirs = (type(other).__name__, repr(other))
        return mine < theirs

    def __hash__(self) -> int:
        """Hash consistently with :meth:`__eq__`.

        Returns
        -------
        int
            Hash of the representation.
        """
        return hash(repr(self))

    def pretty_print(self) -> str:
        """Render a short form with parameters to one decimal.

        Returns
        -------
        str
            E.g. ``SE(dim=0, lengthscale=1.2, sf=0.3)``.
        """
        parts = [] if self.is_thunk else [f"dim={self.dimension}"]
        parts += [f"{name}={_fmt(getattr(self, name))}" for name in self.param_names]
        return f"{self.id}({', '.join(parts)})"

    def structure(self) -> str:
        """Render the expression without parameters.

        Returns
        -------
        str
            E.g. ``WN + SE + Per x SE``.
        """
        return {"Noise": "WN", "Const": "C"}.get(self.id, self.id)

    def structure_key(self) -> str:
        """Render the structure with commutative operands sorted by structure.

        :meth:`structure` follows the operand order of :meth:`canonical`,
        which sorts by representation, parameters included: two fits of one
        structure can then print their terms in different orders. This key
        sorts by structure alone, so equal structures give equal strings.

        Returns
        -------
        str
            E.g. ``Per x SE + SE + WN`` for both ``WN + SE + SE x Per`` and
            ``SE + Per x SE + WN``.
        """
        return self.structure()

    def to_dict(self) -> dict[str, Any]:
        """Describe the kernel as JSON-serialisable data.

        Returns
        -------
        dict
            Inverted by :func:`from_dict`.
        """
        out: dict[str, Any] = {"type": type(self).__name__}
        if not self.is_thunk:
            out["dimension"] = self.dimension
        out.update({name: getattr(self, name) for name in self.param_names})
        return out

    # Arithmetic

    def __add__(self, other: Kernel) -> Kernel:
        """Build the sum of two kernels.

        Parameters
        ----------
        other : Kernel
            Second summand.

        Returns
        -------
        Kernel
            A flat :class:`SumKernel` of copies.
        """
        if not isinstance(other, Kernel):
            return NotImplemented
        left = self.operands if isinstance(self, SumKernel) else [self]
        return SumKernel([*(o.copy() for o in left), other.copy()])

    def __mul__(self, other: Kernel) -> Kernel:
        """Build the product of two kernels.

        Parameters
        ----------
        other : Kernel
            Second factor.

        Returns
        -------
        Kernel
            A flat :class:`ProductKernel` of copies.
        """
        if not isinstance(other, Kernel):
            return NotImplemented
        left = self.operands if isinstance(self, ProductKernel) else [self]
        return ProductKernel([*(o.copy() for o in left), other.copy()])

    # Structural algebra

    def canonical(self) -> Kernel:
        """Flatten nested sums and products and sort commutative operands.

        Returns
        -------
        Kernel
            Equal covariance, canonical expression. Deleted sub-expressions
            (:class:`NoneKernel`) disappear.
        """
        if not self.is_operator:
            return self.copy()
        new_ops: list[Kernel] = []
        for op in self.operands:
            op_canon = op.canonical()
            if isinstance(op_canon, type(self)) and self.arity == "n":
                new_ops += op_canon.operands
            elif not isinstance(op_canon, NoneKernel):
                new_ops.append(op_canon)
        if not new_ops:
            return NoneKernel()
        if len(new_ops) == 1:
            return new_ops[0]
        canon = self.copy()
        canon.operands = sorted(new_ops) if self.is_abelian else new_ops
        return canon

    def simplified(self) -> Kernel:
        """Apply the idempotency, identity and zero rules until nothing changes.

        Returns
        -------
        Kernel
            Equal covariance, fewer redundant parameters.
        """
        k = self.copy()
        previous = None
        while previous != k:
            previous = k.copy()
            k = k.collapse_additive_idempotency()
            k = k.collapse_multiplicative_idempotency()
            k = k.collapse_multiplicative_identity()
            k = k.collapse_multiplicative_zero()
            k = k.canonical()
        return k

    def additive_form(self) -> Kernel:
        """Rewrite as a sum of products with changepoints moved to the top.

        Returns
        -------
        Kernel
            Canonical, equal covariance.
        """
        k = self.canonical()
        if not isinstance(k, ProductKernel):
            if k.is_operator:
                rebuilt = k.copy()
                rebuilt.operands = [op.additive_form() for op in k.operands]
                return rebuilt.canonical()
            return k.canonical()

        switching = (ChangePointKernel, ChangeWindowKernel)
        factors = sorted(op.additive_form() for op in k.operands)
        result = factors[0]
        for factor in factors[1:]:
            # Changepoint operators take priority over sums: the product is
            # pushed inside them so that every summand of the final form says
            # where it acts. Sums come next, then plain multiplication.
            if isinstance(result, switching):
                result.operands = [
                    (op * factor.copy()).canonical().additive_form()
                    for op in result.operands
                ]
            elif isinstance(factor, switching):
                inner = result.copy()
                result = factor
                result.operands = [
                    (op * inner.copy()).canonical().additive_form()
                    for op in result.operands
                ]
            elif isinstance(result, SumKernel):
                result.operands = [
                    (op * factor.copy()).canonical().additive_form()
                    for op in result.operands
                ]
            elif isinstance(factor, SumKernel):
                inner = result.copy()
                result = factor
                result.operands = [
                    (op * inner.copy()).canonical().additive_form()
                    for op in result.operands
                ]
            else:
                result = result * factor
            result = result.canonical()
        return result

    def break_into_summands(self) -> list[Kernel]:
        """Distribute every product and list the resulting terms.

        Returns
        -------
        list of Kernel
            Terms whose sum is this kernel.
        """
        distributed = self.copy().distribute_products()
        if isinstance(distributed, SumKernel):
            return list(distributed.operands)
        return [distributed]

    def distribute_products(self) -> Kernel:
        """Expand products over sums, recursively, into a polynomial.

        Returns
        -------
        Kernel
            A :class:`SumKernel` of products, or a base kernel.

        Raises
        ------
        RuntimeError
            For an operator whose arity is neither two nor ``"n"``.
        """
        k = self.copy()
        if isinstance(k, ProductKernel):
            distributed = [op.break_into_summands() for op in k.operands]
            return SumKernel(
                [ProductKernel(list(term)) for term in itertools.product(*distributed)]
            )
        if isinstance(k, SumKernel):
            return SumKernel(
                [sub for op in k.operands for sub in op.break_into_summands()]
            )
        if not k.is_operator:
            return k
        if k.arity != 2:
            raise RuntimeError("cannot distribute products over this operator")
        # A changepoint of two sums is the sum of changepoints that each keep
        # one side and zero the other, so every term acts on one region.
        summands: list[Kernel] = []
        for op in k.operands[0].break_into_summands():
            term = k.copy()
            term.operands = [op, ZeroKernel()]
            summands.append(term)
        for op in k.operands[1].break_into_summands():
            term = k.copy()
            term.operands = [ZeroKernel(), op]
            summands.append(term)
        return SumKernel(summands)

    def collapse_additive_idempotency(self) -> Kernel:
        """Merge ``WN + WN`` into one noise and ``C + C`` into one constant.

        Returns
        -------
        Kernel
            Variances summed.
        """
        k = self.copy().canonical()
        if not k.is_operator:
            return k
        k.operands = [o.collapse_additive_idempotency() for o in k.operands]
        if isinstance(k, SumKernel):
            for cls in (NoiseKernel, ConstKernel):
                matches = [op for op in k.operands if isinstance(op, cls)]
                if matches:
                    variance = _log_sum_exp([2 * op.sf for op in matches])
                    others = [op for op in k.operands if not isinstance(op, cls)]
                    k.operands = [*others, cls(sf=0.5 * variance)]
            return k.canonical()
        return k

    def collapse_multiplicative_idempotency(self) -> Kernel:
        """Merge ``SE x SE``, ``WN x WN`` and ``C x C`` into one factor each.

        Returns
        -------
        Kernel
            Lengthscales combined in quadrature, log scales added.
        """
        k = self.copy().canonical()
        if not k.is_operator:
            return k
        ops = [o.collapse_multiplicative_idempotency() for o in k.operands]
        if not isinstance(k, ProductKernel):
            k.operands = ops
            return k
        lengthscales: dict[int | None, float] = {}
        scales: dict[int | None, float] = {}
        others: list[Kernel] = []
        for op in ops:
            if isinstance(op, SqExpKernel):
                previous = lengthscales.get(op.dimension, math.inf)
                # exp(-r^2/2a^2) exp(-r^2/2b^2) is an SE with 1/l^2 = 1/a^2 + 1/b^2.
                lengthscales[op.dimension] = -0.5 * _log_sum_exp(
                    [-2 * previous, -2 * op.lengthscale]
                )
                scales[op.dimension] = scales.get(op.dimension, 0.0) + op.sf
            else:
                others.append(op)
        ops = others + [
            SqExpKernel(dimension=d, lengthscale=lengthscales[d], sf=scales[d])
            for d in lengthscales
        ]
        for cls in (NoiseKernel, ConstKernel):
            matches = [op for op in ops if isinstance(op, cls)]
            if matches:
                rest = [op for op in ops if not isinstance(op, cls)]
                ops = [*rest, cls(sf=sum(op.sf for op in matches))]
        k.operands = ops
        return k.canonical()

    def collapse_multiplicative_zero(self) -> Kernel:
        """Reduce white noise times anything stationary to white noise.

        Returns
        -------
        Kernel
            Non-stationary factors (such as ``Lin``) survive the product.
        """
        k = self.copy().canonical()
        if not k.is_operator:
            return k
        ops = [o.collapse_multiplicative_zero() for o in k.operands]
        if not isinstance(k, ProductKernel):
            k.operands = ops
            return k
        if any(isinstance(op, NoiseKernel) for op in ops):
            scale = sum(op.sf for op in ops if op.is_stationary)
            kept = [op for op in ops if not op.is_stationary]
            ops = [*kept, NoiseKernel(sf=scale)]
        k.operands = ops
        return k.canonical()

    def collapse_multiplicative_identity(self) -> Kernel:
        """Turn a constant factor into a scale on another factor.

        Returns
        -------
        Kernel
            One parameter fewer per absorbed constant.
        """
        k = self.copy().canonical()
        if not k.is_operator:
            return k
        ops = [o.collapse_multiplicative_identity() for o in k.operands]
        if not isinstance(k, ProductKernel):
            k.operands = ops
            return k
        consts = [op for op in ops if isinstance(op, ConstKernel)]
        if consts:
            ops = [op for op in ops if not isinstance(op, ConstKernel)]
            ops[0].multiply_by_const(sf=sum(op.sf for op in consts))
        k.operands = ops
        return k.canonical()

    def cp_structure(self) -> Kernel:
        """Replace base kernels by unit constants, keeping changepoint masks.

        Returns
        -------
        Kernel
            Its diagonal is the *envelope*: where the component is switched on.
        """
        k = self.copy()
        if isinstance(k, (ZeroKernel, NoneKernel)):
            return k
        if not k.is_operator:
            return ConstKernel(sf=0.0)
        k.operands = [op.cp_structure() for op in k.operands]
        return k


# Subclasses of Kernel, needed by its algebra at call time only.
from .base import (  # noqa: E402
    ConstKernel,
    NoiseKernel,
    NoneKernel,
    SqExpKernel,
    ZeroKernel,
)
from .operators import ProductKernel, SumKernel  # noqa: E402
from .switches import ChangePointKernel, ChangeWindowKernel  # noqa: E402
