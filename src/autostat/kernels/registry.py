"""Kernel classes by name: the grammar's identifiers and the JSON round trip.

What this module does
    It maps the original's base-kernel identifiers (``SE``, ``Per``,
    ``Lin``...) to classes, yields the base kernels a search starts from,
    rebuilds a kernel from :meth:`Kernel.to_dict` output by class name and
    removes duplicate kernels in first-seen order.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>. The ported design is (c) 2013-2015
James Robert Lloyd, David Duvenaud and Roger Grosse, MIT licence, reproduced
in ``LICENSE-ORIGINAL``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from .base import (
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
from .core import Kernel
from .operators import ProductKernel, SumKernel
from .switches import ChangePointKernel, ChangeWindowKernel

#: Base kernels the grammar introduces, keyed by the identifiers the original
#: used in its ``base_kernels`` strings. ``SP``, ``PerOLD`` and ``LinOLD`` were
#: experimental variants absent from every published configuration.
BASE_KERNELS: dict[str, type[Kernel]] = {
    "SE": SqExpKernel,
    "Const": ConstKernel,
    "Lin": LinearKernel,
    "Per": PeriodicKernel,
    "RQ": RQKernel,
    "Noise": NoiseKernel,
    "GE": GammaExpKernel,
}


KERNEL_CLASSES: dict[str, type[Kernel]] = {
    cls.__name__: cls
    for cls in (
        ZeroKernel,
        NoneKernel,
        NoiseKernel,
        ConstKernel,
        SqExpKernel,
        GammaExpKernel,
        RQKernel,
        PeriodicKernel,
        LinearKernel,
        SumKernel,
        ProductKernel,
        ChangePointKernel,
        ChangeWindowKernel,
    )
}


def base_kernels(dimensions: int, names: str) -> Iterator[Kernel]:
    """Yield every base kernel named in ``names``, once per input dimension.

    Parameters
    ----------
    dimensions : int
        Number of input dimensions.
    names : str
        Comma-separated identifiers, e.g. ``"SE,Per,Lin,Const,Noise"``.

    Yields
    ------
    Kernel
        Unparameterised base kernels.

    Raises
    ------
    ValueError
        On an unknown identifier.
    """
    wanted = [name.strip() for name in names.split(",") if name.strip()]
    unknown = sorted(set(wanted) - set(BASE_KERNELS))
    if unknown:
        known = sorted(BASE_KERNELS)
        raise ValueError(f"unknown base kernels {unknown}; known: {known}")
    for kid, cls in BASE_KERNELS.items():
        if kid not in wanted:
            continue
        if cls.is_thunk:
            yield cls()
        else:
            for d in range(dimensions):
                yield cls(dimension=d)


def from_dict(spec: dict[str, Any]) -> Kernel:
    """Rebuild a kernel from :meth:`Kernel.to_dict` output.

    Parameters
    ----------
    spec : dict
        As produced by ``to_dict``.

    Returns
    -------
    Kernel
        Equal to the serialised kernel.

    Raises
    ------
    ValueError
        On an unknown kernel type.
    """
    spec = dict(spec)
    name = spec.pop("type")
    if name not in KERNEL_CLASSES:
        raise ValueError(f"unknown kernel type {name!r}")
    cls = KERNEL_CLASSES[name]
    if "operands" in spec:
        spec["operands"] = [from_dict(o) for o in spec["operands"]]
    if cls in (SumKernel, ProductKernel):
        return cls(spec["operands"])
    return cls(**spec)


def remove_duplicates(things: list[Any]) -> list[Any]:
    """Keep the first of each group of objects with equal representations.

    The original used ``list(set(things))``, whose order depends on hash
    randomisation. Its searches were therefore not reproducible from one run
    to the next. First-seen order fixes that.

    Parameters
    ----------
    things : list
        Kernels or models.

    Returns
    -------
    list
        Unique by ``repr``, in first-seen order.
    """
    seen: dict[str, Any] = {}
    for thing in things:
        seen.setdefault(repr(thing), thing)
    return list(seen.values())
