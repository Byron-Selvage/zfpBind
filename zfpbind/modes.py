"""
zfp compression modes.

zfp offers five compression modes. Exactly one is chosen per
compression call by passing its keyword arguments:

=====================  ==========================================  ====================
Mode                   Keyword arguments                           Meaning
=====================  ==========================================  ====================
``"fixed-rate"``       ``rate``                                    Bits per value
``"fixed-precision"``  ``precision``                               Bit planes kept
``"fixed-accuracy"``   ``tolerance``                               Max absolute error
``"reversible"``       ``reversible=True``                         Lossless
``"expert"``           ``minbits``, ``maxbits``, ``maxprec``,      Raw zfp parameters
                       ``minexp``
=====================  ==========================================  ====================

Parameters are passed to zfp unchanged, so zfp's own rules and limitations
apply. For example, zfp ignores ``tolerance`` for integer data, and fixed-rate
streams round ``rate`` to a whole number of bits per block.
"""

from __future__ import annotations

from zfpbind import _core

#: Names of zfp's compression modes.
MODES = (
    "fixed-rate",
    "fixed-precision",
    "fixed-accuracy",
    "reversible",
    "expert",
)

#: zfp's expert mode parameter defaults (least constrained values).
EXPERT_DEFAULTS = {
    "minbits": _core.MIN_BITS,
    "maxbits": _core.MAX_BITS,
    "maxprec": _core.MAX_PREC,
    "minexp": _core.MIN_EXP,
}


def resolve_mode(
    *,
    rate: float | None = None,
    precision: int | None = None,
    tolerance: float | None = None,
    reversible: bool = False,
    minbits: int | None = None,
    maxbits: int | None = None,
    maxprec: int | None = None,
    minexp: int | None = None,
) -> tuple[str, dict]:
    """
    Pick the zfp compression mode selected by the given keyword arguments.

    Exactly one mode must be selected. Expert mode is selected by any of
    ``minbits``, ``maxbits``, ``maxprec`` or ``minexp``. The ones left out
    take zfp's defaults (:data:`EXPERT_DEFAULTS`).

    :param rate: Fixed-rate mode: compressed bits per value.
    :type rate: float or None
    :param precision: Fixed-precision mode: number of uncompressed bit planes
        to keep, in ``[1, 64]``.
    :type precision: int or None
    :param tolerance: Fixed-accuracy mode: maximum absolute error.
    :type tolerance: float or None
    :param reversible: Reversible (lossless) mode.
    :type reversible: bool
    :param minbits: Expert mode: minimum bits per block.
    :type minbits: int or None
    :param maxbits: Expert mode: maximum bits per block.
    :type maxbits: int or None
    :param maxprec: Expert mode: maximum bit planes per block.
    :type maxprec: int or None
    :param minexp: Expert mode: smallest bit plane exponent to encode.
    :type minexp: int or None
    :returns: The mode name and its parameters.
    :rtype: tuple[str, dict]
    :raises ValueError: If zero or several modes are selected, or a
        parameter is outside the range zfp accepts.
    """
    is_expert = not (
        minbits is None
        and maxbits is None
        and maxprec is None
        and minexp is None
    )
    count = (
        (rate is not None)
        + (precision is not None)
        + (tolerance is not None)
        + bool(reversible)
        + is_expert
    )
    if count != 1:
        chosen = [
            mode
            for mode, on in (
                ("fixed-rate", rate is not None),
                ("fixed-precision", precision is not None),
                ("fixed-accuracy", tolerance is not None),
                ("reversible", bool(reversible)),
                ("expert", is_expert),
            )
            if on
        ]
        raise ValueError(
            "Select exactly one zfp compression mode: rate=, precision=, "
            "tolerance=, reversible=True, or expert parameters "
            f"(minbits=, maxbits=, maxprec=, minexp=). Got {chosen or 'none'}."
        )
    if rate is not None:
        rate = float(rate)
        if not rate > 0:
            raise ValueError(f"rate must be positive, got {rate}.")
        return "fixed-rate", {"rate": rate}
    if precision is not None:
        precision = int(precision)
        if not 1 <= precision <= _core.MAX_PREC:
            raise ValueError(
                f"precision must be in [1, {_core.MAX_PREC}], got {precision}."
            )
        return "fixed-precision", {"precision": precision}
    if tolerance is not None:
        tolerance = float(tolerance)
        if not tolerance >= 0:
            raise ValueError(
                f"tolerance must be non-negative, got {tolerance}."
            )
        return "fixed-accuracy", {"tolerance": tolerance}
    if reversible:
        return "reversible", {}
    expert = {
        "minbits": minbits,
        "maxbits": maxbits,
        "maxprec": maxprec,
        "minexp": minexp,
    }
    params = {
        k: int(EXPERT_DEFAULTS[k] if v is None else v)
        for k, v in expert.items()
    }
    for name in ("minbits", "maxbits", "maxprec"):
        if params[name] < 0:
            raise ValueError(
                f"{name} must be non-negative, got {params[name]}."
            )
    return "expert", params
