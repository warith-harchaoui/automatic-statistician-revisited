"""The rules that write one additive component in English.

What this module does
    It reads the structure of one component (its base kernels, its
    changepoints, its fitted parameters) and writes three texts: a
    one-line summary, a paragraph of description, a sentence about how the
    component extrapolates. Products, periodic factors and switched-off
    regions each get their own rule.

The sentences
    They are the original's. The authors wrote them as a rule system over the
    kernel's structure and fitted parameters; rewording them would make this
    a different tool. Two typos (``conitnue``, ``eigth``) are corrected.

Provenance
    A port of ``translation.py`` (Python 2) from
    ``github.com/jamesrobertlloyd/gpss-research``.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>. The ported design is (c) 2013-2015
James Robert Lloyd, David Duvenaud and Roger Grosse, MIT licence, reproduced
in ``LICENSE-ORIGINAL``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from .. import kernels as ff
from .english import (
    ORDINALS,
    POLY_NAMES,
    _interval,
    _within_period,
    english_length,
    english_point,
)

Description = tuple[str, list[str], list[str]]


def _is_off(k: ff.Kernel) -> bool:
    """Tell whether a changepoint side is switched off.

    Parameters
    ----------
    k : Kernel
        One operand of a changepoint or change window.

    Returns
    -------
    bool
        True for a zero or deleted operand.
    """
    return isinstance(k, (ff.ZeroKernel, ff.NoneKernel))


def region_of_influence(
    k: ff.Kernel, intervals: tuple[tuple[float, float], ...] = ((-math.inf, math.inf),)
) -> tuple[list[tuple[float, float]], ff.Kernel]:
    """Strip changepoint operators and return where the remaining kernel acts.

    Parameters
    ----------
    k : Kernel
        One additive component.
    intervals : tuple of (float, float), optional
        Region already established by enclosing operators.

    Returns
    -------
    intervals : list of (float, float)
        Where the component acts; empty when the operators cancel out.
    base : Kernel
        The component without its changepoints.
    """
    current = list(intervals)
    if isinstance(k, ff.ChangePointKernel):
        if _is_off(k.operands[0]):
            local, base = [(k.location, math.inf)], k.operands[1]
        else:
            local, base = [(-math.inf, k.location)], k.operands[0]
    elif isinstance(k, ff.ChangeWindowKernel):
        half = math.exp(k.width) / 2
        if _is_off(k.operands[0]):
            local, base = [(k.location - half, k.location + half)], k.operands[1]
        else:
            local = [(-math.inf, k.location - half), (k.location + half, math.inf)]
            base = k.operands[0]
    elif isinstance(k, ff.ProductKernel) and any(op.is_operator for op in k.operands):
        # Move the other factors inside the operator, then recurse on it.
        i = next(i for i, op in enumerate(k.operands) if op.is_operator)
        op = k.operands[i].copy()
        others = k.operands[:i] + k.operands[i + 1 :]
        slot = 1 if _is_off(op.operands[0]) else 0
        for other in others:
            op.operands[slot] = op.operands[slot] * other
        op.operands[slot] = op.operands[slot].canonical()
        return region_of_influence(op, tuple(current))
    else:
        return current, k
    merged = [
        (max(a[0], b[0]), min(a[1], b[1]))
        for a in current
        for b in local
        if not (a[1] < b[0] or a[0] > b[1])
    ]
    return region_of_influence(base, tuple(merged))


def _parametric_window(
    x: np.ndarray,
    unit: str,
    lin_count: int,
    lin_location: float | None,
    quantity: str,
    component: str,
    qualifier: str = "",
) -> tuple[str, str, str]:
    """Describe how linear factors scale the amplitude of a component.

    Parameters
    ----------
    x : numpy.ndarray
        Inputs.
    unit : str
        Input unit.
    lin_count : int
        Number of linear factors.
    lin_location : float or None
        Location of the last linear factor.
    quantity : str
        What is scaled, e.g. ``"amplitude"``.
    component : str
        What it belongs to, e.g. ``"function"``.
    qualifier : str, optional
        Adverb inserted by the caller.

    Returns
    -------
    tuple of str
        Summary fragment, description sentence, extrapolation sentence.
    """
    description = f"The {quantity} of the {component} "
    extrap = f"The {quantity} of the {component} is assumed to continue to "
    if lin_count == 1 and lin_location is not None:
        if lin_location < np.min(x):
            return (
                f"with {qualifier}linearly increasing {quantity}",
                description + f"increases {qualifier}linearly",
                extrap + f"increase {qualifier}linearly",
            )
        where = english_point(lin_location, unit, x)
        if lin_location > np.max(x):
            return (
                f"with {qualifier}linearly decreasing {quantity}",
                description + f"decreases {qualifier}linearly",
                extrap + f"decrease {qualifier}linearly until {where} after which the "
                f"{quantity} of the {component} is assumed to start increasing "
                f"{qualifier}linearly",
            )
        return (
            f"with {quantity} increasing {qualifier}linearly away from {where}",
            description + f"increases {qualifier}linearly away from {where}",
            extrap + f"increase {qualifier}linearly",
        )
    if lin_count <= len(POLY_NAMES):
        name = POLY_NAMES[lin_count - 1]
        return (
            f"with {qualifier}{name}ly varying {quantity}",
            description + f"varies {qualifier}{name}ly",
            extrap + f"vary {qualifier}{name}ly",
        )
    return (
        f"with {quantity} given {qualifier}by a polynomial of degree {lin_count}",
        description + f"is given {qualifier}by a polynomial of degree {lin_count}",
        extrap + f"vary according to a polynomial of degree {lin_count}",
    )


@dataclass
class _Census:
    """Counts and summaries of the base kernels in one product."""

    se: int = 0
    lin: int = 0
    per: int = 0
    noise: int = 0
    unknown: int = 0
    ge: int = 0
    gamma: float = 2.0
    lengthscale: float = math.inf
    lin_location: float | None = None
    periodic: list[ff.PeriodicKernel] = field(default_factory=list)


def _census(kernels: list[ff.Kernel]) -> _Census:
    """Count the base kernels of a product and combine their lengthscales.

    Parameters
    ----------
    kernels : list of Kernel
        Factors of one product.

    Returns
    -------
    _Census
        Counts, the combined SE lengthscale (in input units) and the periodic
        factors.
    """
    c = _Census()
    log_ell = math.inf
    for k in kernels:
        if isinstance(k, ff.SqExpKernel):
            c.se += 1
            # On the log scale: two huge lengthscales underflow both
            # exponentials to 0, whose log is a domain error.
            log_ell = -0.5 * float(np.logaddexp(-2 * log_ell, -2 * k.lengthscale))
        elif isinstance(k, ff.GammaExpKernel):
            # Counted as smooth; its correlation falls to exp(-1/2) at
            # l 2**(-1/gamma), where an SE's does at its lengthscale.
            c.se += 1
            c.ge += 1
            c.gamma = min(c.gamma, k.gamma)
            ell = k.lengthscale - math.log(2) / k.gamma
            log_ell = -0.5 * float(np.logaddexp(-2 * log_ell, -2 * ell))
        elif isinstance(k, ff.LinearKernel):
            c.lin += 1
            c.lin_location = k.location
        elif isinstance(k, ff.PeriodicKernel):
            c.per += 1
            c.periodic.append(k)
        elif isinstance(k, ff.NoiseKernel):
            c.noise += 1
        elif not isinstance(k, ff.ConstKernel):
            c.unknown += 1
    c.lengthscale = math.exp(log_ell) if log_ell < 700 else math.inf
    return c


def _describe_smooth(
    c: _Census, domain: float, monotonic: int, unit: str
) -> tuple[str, list[str], list[str]]:
    """Describe a product of SE kernels, possibly scaled by linear factors.

    Parameters
    ----------
    c : _Census
        The product's census.
    domain : float
        Span of the inputs.
    monotonic : int
        -1, 0 or 1, from :func:`component_stats`.
    unit : str
        Input unit.

    Returns
    -------
    tuple
        Summary, description sentences, extrapolation sentences.
    """
    trend = {1: " monotonically increasing", -1: " monotonically decreasing"}
    adjective = trend.get(monotonic, "")
    adjective_and = adjective.replace(" mono", " and mono")
    length = english_length(c.lengthscale, unit)
    if c.lengthscale > 0.5 * domain:
        summary = f"A very smooth{adjective} function"
        desc = [f"This component is a very smooth{adjective_and} function"]
        extrap = [
            "This component is assumed to continue very smoothly but is also "
            "assumed to be stationary so its distribution will eventually return "
            "to the prior"
        ]
    elif c.lengthscale < domain * 0.005:
        summary = "A rapidly varying smooth function"
        desc = [
            "This component is a rapidly varying but smooth function with a "
            f"typical lengthscale of {length}"
        ]
        extrap = [
            "This component is assumed to continue smoothly but its distribution "
            "is assumed to quickly return to the prior"
        ]
    else:
        summary = f"A smooth{adjective} function"
        desc = [
            f"This component is a smooth{adjective_and} function with a typical "
            f"lengthscale of {length}"
        ]
        extrap = [
            "This component is assumed to continue smoothly but is also assumed "
            "to be stationary so its distribution will return to the prior"
        ]
    extrap.append(
        "The prior distribution places mass on smooth functions with a marginal "
        f"mean of zero and a typical lengthscale of {length}"
    )
    return summary, desc, extrap


#: Below this exponent a gamma-exponential factor is described as rough.
ROUGH_GAMMA = 1.95


def translate_product(
    prod: ff.Kernel, x: np.ndarray, monotonic: int, gradient: float, unit: str
) -> Description:
    """Describe one product of base kernels, gamma-exponential factors included.

    A product with a gamma-exponential factor of exponent below
    :data:`ROUGH_GAMMA` is described as the same product with an SE factor,
    with "smooth" turned into "rough" and one sentence on the exponent.

    Parameters
    ----------
    prod : Kernel
        A product of base kernels, or one base kernel.
    x : numpy.ndarray
        Inputs.
    monotonic : int
        -1, 0 or 1.
    gradient : float
        Average slope where the component is active.
    unit : str
        Input unit.

    Returns
    -------
    tuple
        Summary, description sentences, extrapolation sentences.
    """
    summary, desc, extrap = _translate_product(prod, x, monotonic, gradient, unit)
    factors = prod.canonical()
    census = _census(factors.operands if factors.is_operator else [factors])
    if not census.ge or census.gamma >= ROUGH_GAMMA:
        return summary, desc, extrap

    def rough(text: str) -> str:
        """Say "rough" where the sentence said "smooth".

        Parameters
        ----------
        text : str
            One sentence.

        Returns
        -------
        str
            The sentence for a non-differentiable component.
        """
        return text.replace("smoothly", "roughly").replace("smooth", "rough")

    desc = [rough(d) for d in desc]
    desc.append(
        "Its sample paths are continuous but not differentiable "
        f"(gamma-exponential exponent {census.gamma:.2f})"
    )
    return rough(summary), desc, [rough(e) for e in extrap]


def _translate_product(
    prod: ff.Kernel, x: np.ndarray, monotonic: int, gradient: float, unit: str
) -> Description:
    """Describe one product of base kernels, as the 2014 system did.

    Parameters
    ----------
    prod : Kernel
        A product of base kernels, or one base kernel.
    x : numpy.ndarray
        Inputs.
    monotonic : int
        -1, 0 or 1.
    gradient : float
        Average slope where the component is active.
    unit : str
        Input unit.

    Returns
    -------
    tuple
        Summary, description sentences, extrapolation sentences.
    """
    prod = prod.canonical()
    c = _census(prod.operands if prod.is_operator else [prod])
    domain = float(np.ptp(x))
    desc: list[str] = []
    extrap: list[str] = []

    def parametric(quantity: str, component: str = "function") -> str:
        """Append the amplitude sentences and return the summary fragment.

        Parameters
        ----------
        quantity : str
            What the linear factors scale.
        component : str, optional
            What it belongs to.

        Returns
        -------
        str
            Summary fragment.
        """
        s, d, e = _parametric_window(
            x, unit, c.lin, c.lin_location, quantity, component
        )
        desc.append(d)
        extrap.append(e)
        return s

    if c.unknown:
        summary = f"This simple AI is not capable of describing the component {prod.structure()}"
        return summary, [summary], [summary]
    if c.noise:
        summary = "Uncorrelated noise"
        desc.append("This component models uncorrelated noise")
        extrap.append(
            "This component assumes the uncorrelated noise will continue indefinitely"
        )
        if c.lin:
            summary += " " + parametric("standard deviation", "noise")
        return summary, desc, extrap
    if c.se == c.lin == c.per == 0:
        return (
            "A constant",
            ["This component is constant"],
            ["This component is assumed to stay constant"],
        )
    if c.se and not c.per:
        summary, desc, extrap = _describe_smooth(c, domain, monotonic, unit)
        if c.lin:
            summary += " " + parametric("marginal standard deviation")
        return summary, desc, extrap
    if c.lin and not c.se and not c.per:
        if c.lin == 1:
            direction = "increasing" if gradient > 0 else "decreasing"
            verb = "increase" if gradient > 0 else "decrease"
            return (
                f"A linearly {direction} function",
                [f"This component is linearly {direction}"],
                [f"This component is assumed to continue to {verb} linearly"],
            )
        if c.lin <= len(POLY_NAMES):
            name = POLY_NAMES[c.lin - 1]
            return (
                f"A {name} polynomial",
                [f"This component is a {name} polynomial"],
                [f"This component is assumed to continue as a {name} polynomial"],
            )
        return (
            f"A polynomial of degree {c.lin}",
            [f"This component is a polynomial of degree {c.lin}"],
            [
                f"This component is assumed to continue as a polynomial of degree {c.lin}"
            ],
        )
    if c.per == 1:
        return _describe_one_periodic(c, domain, unit, desc, extrap, parametric)
    return _describe_many_periodic(c, unit, desc, extrap, parametric)


def _describe_one_periodic(
    c: _Census,
    domain: float,
    unit: str,
    desc: list[str],
    extrap: list[str],
    parametric: Callable[[str], str],
) -> Description:
    """Describe a product containing exactly one periodic kernel.

    Parameters
    ----------
    c : _Census
        The product's census.
    domain : float
        Span of the inputs.
    unit : str
        Input unit.
    desc, extrap : list of str
        Sentence lists, extended in place.
    parametric : callable
        Adds the amplitude sentences for linear factors.

    Returns
    -------
    tuple
        Summary, description sentences, extrapolation sentences.
    """
    k = c.periodic[0]
    period = english_length(math.exp(k.period), unit)
    if not c.se:
        summary = f"A periodic function with a period of {period}"
        if c.lin:
            desc.append(
                f"This component is periodic with a period of {period} but with "
                "varying amplitude"
            )
            extrap.append(
                "This component is assumed to continue periodically with a period "
                f"of {period} but with varying amplitude"
            )
            summary += " but " + parametric("amplitude")
        else:
            desc.append(f"This component is periodic with a period of {period}")
            extrap.append(
                f"This component is assumed to continue periodically with a period of {period}"
            )
        desc.append(_within_period(k, unit))
        return summary, desc, extrap

    # SE times Per: the shape drifts from one period to the next. When the SE
    # lengthscale is short against the period the upper bound on the period
    # goes negative; the original then calls the component "very approximately"
    # periodic.
    z = stats.norm.isf(0.25)
    upper = 1.0 / (math.exp(-k.period) - z / c.lengthscale)
    length = english_length(c.lengthscale, unit)
    extrap.append("This component is assumed to continue to be approximately periodic")
    if upper < 0:
        summary = f"A very approximately periodic function with a period of {period}"
        tail = " and varying marginal standard deviation" if c.lin else ""
        desc.append(
            f"This component is very approximately periodic with a period of {period}{tail}"
        )
        desc.append(
            "Across periods the shape of this function varies smoothly with a "
            f"typical lengthscale of {length}"
        )
        desc.append(
            "Since this lengthscale is small relative to the period this component "
            "may more closely resemble a non-periodic smooth function"
        )
        extrap.append(
            "The shape of the function is assumed to vary smoothly between periods "
            "but will quickly return to the prior"
        )
        if c.lin:
            summary += " and " + parametric("marginal standard deviation")
    else:
        summary = f"An approximately periodic function with a period of {period}"
        tail = " and varying amplitude" if c.lin else ""
        desc.append(
            f"This component is approximately periodic with a period of {period}{tail}"
        )
        if c.lengthscale > 0.5 * domain:
            desc.append(
                "Across periods the shape of this function varies very smoothly"
            )
            extrap.append(
                "The shape of the function is assumed to vary very smoothly between "
                "periods but will eventually return to the prior"
            )
        else:
            desc.append(
                "Across periods the shape of this function varies smoothly with a "
                f"typical lengthscale of {length}"
            )
            extrap.append(
                "The shape of the function is assumed to vary smoothly between "
                "periods but will return to the prior"
            )
        if c.lin:
            summary += " and " + parametric("amplitude")
        desc.append(_within_period(k, unit))
    extrap.append(
        "The prior is entirely uncertain about the phase of the periodic function"
    )
    extrap.append(
        "Consequently the pointwise posterior will appear to lose its periodicity, "
        "but this merely reflects the uncertainty in the shape and phase of the function"
    )
    return summary, desc, extrap


def _describe_many_periodic(
    c: _Census,
    unit: str,
    desc: list[str],
    extrap: list[str],
    parametric: Callable[[str], str],
) -> Description:
    """Describe a product of several periodic kernels.

    Parameters
    ----------
    c : _Census
        The product's census.
    unit : str
        Input unit.
    desc, extrap : list of str
        Sentence lists, extended in place.
    parametric : callable
        Adds the amplitude sentences for linear factors.

    Returns
    -------
    tuple
        Summary, description sentences, extrapolation sentences.
    """
    lead = "An approximate product of" if c.se else "A product of"
    summary = f"{lead} several periodic functions"
    desc.append("This component is a product of several periodic functions")
    extrap.append(
        "This component is assumed to continue as a product of several periodic functions"
    )
    if c.se:
        desc.append(
            "Across periods the shape of this function varies smoothly with a typical "
            f"lengthscale of {english_length(c.lengthscale, unit)}"
        )
        extrap.append(
            "Across periods the shape of this function is assumed to continue to vary "
            "smoothly but will return to the prior"
        )
        extrap.append(
            "The prior is entirely uncertain about the phase of the periodic functions"
        )
    if c.lin:
        summary += " and " + parametric("amplitude")
    for i, k in enumerate(c.periodic):
        label = ORDINALS[i] if i < len(ORDINALS) else f"{i + 1}th"
        period = english_length(math.exp(k.period), unit)
        desc.append(f"The {label} periodic function has a period of {period}")
        desc.append(_within_period(k, unit))
    return summary, desc, extrap


def translate_component(
    k: ff.Kernel, x: np.ndarray, monotonic: int, gradient: float, unit: str
) -> Description:
    """Describe one additive component, changepoints included.

    Parameters
    ----------
    k : Kernel
        One component.
    x : numpy.ndarray
        Inputs.
    monotonic : int
        -1, 0 or 1.
    gradient : float
        Average slope where active.
    unit : str
        Input unit.

    Returns
    -------
    tuple
        Summary, description sentences, extrapolation sentences.
    """
    intervals, base = region_of_influence(k.canonical())
    summary, desc, extrap = translate_product(base, x, monotonic, gradient, unit)
    intervals = sorted(intervals)
    everywhere = intervals == [(-math.inf, math.inf)]
    if not intervals:
        where = (
            "The combination of changepoint operators is such that this simple AI "
            "cannot describe where this component acts"
        )
        summary += ". " + where
    elif len(intervals) == 1:
        where = f"This component applies {_interval(intervals[0], unit, x)}"
        if not everywhere:
            summary += f". This function applies {_interval(intervals[0], unit, x)}"
    else:
        listed = ", ".join(_interval(i, unit, x) for i in intervals[:-1])
        last = _interval(intervals[-1], unit, x)
        where = f"This component applies {listed} and {last}"
        summary += f". This function applies {listed} and {last}"
    if not any(i[1] == math.inf for i in intervals):
        extrap = [
            "This component is assumed to stop before the end of the data and will "
            "therefore be extrapolated as zero"
        ]
    if not everywhere:
        desc.append(where)
    return summary, desc, extrap
