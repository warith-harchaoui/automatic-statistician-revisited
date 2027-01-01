"""Compositional covariance functions: the language the structure search speaks.

What this package does
    It defines every covariance function (kernel) the search combines: the
    base kernels (smooth, periodic, linear, constant, white noise, rational
    quadratic) and the operators that combine them (sum, product, changepoint,
    change window). Each kernel object holds its structure as Python objects
    and evaluates its covariance matrix as a ``torch`` expression.

Why it exists as a separate package
    The search, the optimiser and the report all manipulate kernel
    *expressions*: they expand them, simplify them, compare them and split
    them into additive parts. That algebra is independent of how a model is
    fitted, so it lives on its own.

How it is cut
    :mod:`~autostat.kernels.helpers` holds the tensor helpers;
    :mod:`~autostat.kernels.core` the :class:`Kernel` interface with its
    algebra; :mod:`~autostat.kernels.base` the base kernels;
    :mod:`~autostat.kernels.operators` sum and product;
    :mod:`~autostat.kernels.switches` changepoint and change window;
    :mod:`~autostat.kernels.registry` the classes by name with the JSON
    round trip. Every name is re-exported here, so
    ``import autostat.kernels as ff`` then ``ff.SqExpKernel`` works as it
    did when this was one module. :mod:`~autostat.kernels.core` is imported
    first: its algebra imports the subclasses once :class:`Kernel` exists.

What it consumes
    Inputs as ``torch`` tensors of shape ``(n, D)`` and parameter vectors in
    the order the original GPML toolbox used.

What it produces
    Covariance matrices, the structural operations (canonical form,
    simplification, additive form, summands) and a JSON round trip.

Provenance
    A port of the kernel half of ``flexible_function.py`` from
    ``github.com/jamesrobertlloyd/gpss-research`` (Lloyd, Duvenaud, Grosse,
    Tenenbaum and Ghahramani, AAAI 2014) together with the MATLAB covariance
    functions of the GPML (Gaussian Processes for Machine Learning) toolbox
    that the original compiled them to.

    The parameterisation is GPML's, number for number: log lengthscales, log
    scale factors, log periods and raw locations, in GPML order. A kernel
    printed by the 2014 code therefore means the same thing here, which is
    what lets the published results serve as a regression test. Gradients
    come from autograd instead of GPML's hand-written derivatives.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>. The ported design is (c) 2013-2015
James Robert Lloyd, David Duvenaud and Roger Grosse, MIT licence, reproduced
in ``LICENSE-ORIGINAL``.
"""

# Kernel first: the algebra in core imports the subclasses at its end,
# which needs Kernel defined before base, operators or switches load.
from .core import Kernel

# isort: split
from .base import (
    PERIODIC_ELL_LIMIT,
    ConstKernel,
    GammaExpKernel,
    LinearKernel,
    NoiseKernel,
    NoneKernel,
    PeriodicKernel,
    RQKernel,
    SqExpKernel,
    ZeroKernel,
)
from .base import _BaseKernel as _BaseKernel
from .base import _input_lengthscale as _input_lengthscale
from .base import _output_scale as _output_scale
from .helpers import (
    Tensor,
    as_input,
)
from .helpers import _column as _column
from .helpers import _difference as _difference
from .helpers import _fmt as _fmt
from .helpers import _log_sum_exp as _log_sum_exp
from .operators import (
    ProductKernel,
    SumKernel,
)
from .operators import _Operator as _Operator
from .registry import (
    BASE_KERNELS,
    KERNEL_CLASSES,
    base_kernels,
    from_dict,
    remove_duplicates,
)
from .switches import (
    ChangePointKernel,
    ChangeWindowKernel,
)
from .switches import _inside as _inside
from .switches import _Switch as _Switch

__all__ = [
    "BASE_KERNELS",
    "KERNEL_CLASSES",
    "PERIODIC_ELL_LIMIT",
    "ChangePointKernel",
    "ChangeWindowKernel",
    "ConstKernel",
    "GammaExpKernel",
    "Kernel",
    "LinearKernel",
    "NoiseKernel",
    "NoneKernel",
    "PeriodicKernel",
    "ProductKernel",
    "RQKernel",
    "SqExpKernel",
    "SumKernel",
    "Tensor",
    "ZeroKernel",
    "as_input",
    "base_kernels",
    "from_dict",
    "remove_duplicates",
]
