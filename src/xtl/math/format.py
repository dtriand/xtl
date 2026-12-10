"""
Numbers formatted for people to read.
"""

import math
from decimal import Decimal
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from xtl.math.uncertainty import ValueSU

__all__ = ['human_readable']

# SI prefixes from quecto (1e-30) to quetta (1e30), in steps of 1000
_SI_PREFIXES = ('q', 'r', 'y', 'z', 'a', 'f', 'p', 'n', 'µ', 'm', '', 'k', 'M', 'G', 'T', 'P', 'E', 'Z', 'Y', 'R', 'Q')
_SI_ZERO = _SI_PREFIXES.index('')  # the index of 10**0
# IEC binary prefixes, in steps of 1024
_BINARY_PREFIXES = ('', 'Ki', 'Mi', 'Gi', 'Ti', 'Pi', 'Ei', 'Zi', 'Yi')

# Powers of ten 10**k as floats, correctly rounded: int -> float and int / int round correctly in CPython, while
# pow() (Python's 10.0**k and numpy's) can differ in the last bit between platforms and between the two
_POW10_MIN, _POW10_MAX = -400, 308  # 10**309 overflows; 10**-324 and below are 0
_POW10 = tuple(float(10**k) if k >= 0 else 1 / 10**-k for k in range(_POW10_MIN, _POW10_MAX + 1))


def _pow10(k: int) -> float:
    """``10**k`` as a float, the same on every platform; for ``-400 <= k <= 308``."""
    return _POW10[k - _POW10_MIN]


# --- prefixes, also used by xtl.math.uncertainty


def _prefixes(binary: bool) -> tuple[str, ...]:
    return _BINARY_PREFIXES if binary else _SI_PREFIXES


def _step(binary: bool) -> int:
    """The factor between neighbouring prefixes."""
    return 1024 if binary else 1000


def _no_prefix(binary: bool) -> int:
    """The index of 'no prefix'."""
    return 0 if binary else _SI_ZERO


def _exponent(x: float) -> int:
    """
    The decimal exponent of ``x``'s first digit, for ``x != 0``. Exact: ``log10()`` is rounded, and so is the ``'e'``
    format (``f'{999999.7:e}'`` is ``'1.000000e+06'``).
    """
    return Decimal(x).adjusted()


def _prefix_index(x: float, binary: bool) -> int:
    """The index of the prefix for ``x > 0``, in :func:`_prefixes`; clamped to the largest and smallest prefix."""
    if binary:
        # frexp() is exact: x = m × 2**e with 0.5 <= m < 1, so ⌊log2 x⌋ = e - 1
        return min(max((math.frexp(x)[1] - 1) // 10, 0), len(_BINARY_PREFIXES) - 1)
    return min(max(_exponent(x) // 3 + _SI_ZERO, 0), len(_SI_PREFIXES) - 1)


def _scale_to_prefix(x: float, index: int, binary: bool) -> float:
    """``x`` in units of the prefix at ``index``."""
    if binary:
        return x / 2.0 ** (10 * index)  # exact
    power = 3 * (index - _SI_ZERO)
    # by a whole power of ten, which is exact up to 1e22 (1e-3 is not), so the result is correctly rounded
    return x / _pow10(power) if power >= 0 else x * _pow10(-power)


def _prefix_text(prefix: str, ascii_only: bool) -> str:
    return 'u' if ascii_only and prefix == 'µ' else prefix


# --- human_readable


def _round(x: float, digits: int) -> tuple[float, int]:
    """
    ``x`` rounded to ``digits`` significant digits, but never in its integer part (1023 stays 1023), and the number of
    decimals to write it with.
    """
    decimals = max(digits - 1 - _exponent(x), 0)
    rounded = float(f'{x:.{decimals}f}')  # rounds correctly
    # rounding can add a digit (9.996 -> 10.00): one decimal less; the second rounding is exact
    return rounded, max(digits - 1 - _exponent(rounded), 0) if rounded else decimals


def human_readable(
    value: 'float | ValueSU', unit: str = '', digits: int = 3, binary: bool = False, ascii_only: bool = False
) -> str:
    """
    Format a number with a unit prefix, rounded to ``digits`` significant digits (but never in its integer part, so
    ``1023 B`` stays as it is) and without trailing zeros. A :class:`~xtl.math.uncertainty.ValueSU` is rounded by its
    s.u. instead, as :meth:`ValueSU.format(unit=..., prefix=...) <xtl.math.uncertainty.ValueSU.format>` does.

    >>> human_readable(0.0123456, 's')
    '12.3 ms'
    >>> human_readable(0.9999996, 's')
    '1 s'
    >>> human_readable(1536, 'B', binary=True)
    '1.5 KiB'
    >>> human_readable(-2.5e-6, 'V', ascii_only=True)
    '-2.5 uV'

    :param value: The number, or a value with its s.u.
    :param unit: The unit after the prefix, e.g. ``'s'`` or ``'B'``
    :param digits: Maximum significant digits; not used for a :class:`~xtl.math.uncertainty.ValueSU`
    :param binary: Use the binary prefixes (Ki = 1024, Mi, ...) and no prefix below 1024, e.g. for bytes
    :param ascii_only: Write micro as ``u`` instead of ``µ``
    :raises ValueError: If ``digits`` is not a positive integer
    """
    from xtl.math.uncertainty import ValueSU  # imports this module

    if isinstance(value, ValueSU):
        return value.format(unit=unit, prefix='binary' if binary else True, ascii_only=ascii_only)

    if not isinstance(digits, int) or digits < 1:
        raise ValueError(f'digits must be a positive integer, not {digits!r}')
    value = float(value)
    if value == 0:
        return f'0 {unit}'.rstrip()  # also for -0.0
    if not math.isfinite(value):
        return f'{value} {unit}'.rstrip()  # nan, inf, -inf

    index = _prefix_index(abs(value), binary)
    rounded, decimals = _round(_scale_to_prefix(value, index, binary), digits)
    # rounding can reach the next prefix (999.9996 ms -> 1000 ms): round again in that one
    if abs(rounded) >= _step(binary) and index < len(_prefixes(binary)) - 1:
        index += 1
        rounded, decimals = _round(_scale_to_prefix(value, index, binary), digits)

    # fixed point, without trailing zeros
    text = f'{rounded:.{decimals}f}'
    if '.' in text:
        text = text.rstrip('0').rstrip('.')
    return f'{text} {_prefix_text(_prefixes(binary)[index], ascii_only)}{unit}'.rstrip()
