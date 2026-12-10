"""
Values with standard uncertainties (s.u.), such as ``78.86015(7)`` for 78.86015 ± 0.00007.

:class:`ValueSU` holds one value and :class:`ValueSUArray` many, with the same methods. See
:doc:`/dev/uncertainty` for the notations, the rounding rules and the accepted inputs.
"""

import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np

__all__ = ['ValueSU', 'ValueSUArray']

Notation = Literal['parentheses', 'plus_minus', 'latex']
ExponentPosition = Literal['before', 'after']

_NOTATIONS = ('parentheses', 'plus_minus', 'latex')
_EXPONENTS = (None, 'before', 'after')
_NULLS = ('.', '?', '')  # Values that should be interpreted as missing (. and ? are used in CIFs)

_NUM = r'[-+]?(?:\d+\.?\d*|\.\d+)'  # a signed decimal number: 1, -1.5, 2., .5
_UNUM = r'(?:\d+\.?\d*|\.\d+)'  # the same, unsigned (for the s.u.)
_EXP = r'[eEdD][-+]?\d+'  # an exponent, also Fortran's D
_PM_SYMBOL = r'(?:±|\+/-|\+-|\\pm)'

# 1.23(4), 1.23e-05(4) (CIF), 1.23(4)e-05, 12.3(1.2); the exponent goes before (e1) or after (e2) the s.u.
_PARENTHESES = re.compile(
    rf'^\s*(?P<m>{_NUM})(?P<e1>{_EXP})?'  # the number, maybe with its exponent
    rf'(?:\((?P<su>\d+(?:\.\d*)?)\)(?P<e2>{_EXP})?)?'  # (s.u.), maybe followed by the exponent
    rf'\s*$'
)

# Two forms, optionally in LaTeX math ($...$):
#   grouped: (1.23 ± 0.04)e-05, (1.23 \pm 0.04) \times 10^{-5}; the exponent applies to both (x1 or x2)
#   plain:   1.23 ± 0.04, 1.2e-5 +/- 4e-7; each number may carry its own exponent
_PLUS_MINUS = re.compile(
    rf'^\s*\$?\s*(?:'
    rf'\(\s*(?P<pm>{_NUM})\s*{_PM_SYMBOL}\s*(?P<ps>{_UNUM})\s*\)'  # grouped: (value ± s.u.)
    rf'\s*(?:[eEdD](?P<x1>[-+]?\d+)|(?:\\times|×|x)\s*10\^\{{?\s*(?P<x2>[-+]?\d+)\s*\}}?)'  # e-05 or × 10^{-5}
    rf'|(?P<m>{_NUM}(?:{_EXP})?)\s*{_PM_SYMBOL}\s*(?P<s>{_UNUM}(?:{_EXP})?)'  # plain: value ± s.u.
    rf')\s*\$?\s*$'
)

# The f-string format spec: [.N][pm|L][e]
_SPEC = re.compile(r'^(?:\.(?P<digits>[1-9]\d*))?(?P<notation>pm|L)?(?P<exponent>e)?$')


###########
# Parsing #
###########
def _float(number: str, shift: int = 0) -> float:
    """``number × 10**shift``, correctly rounded; accepts Fortran ``D`` exponents."""
    number = number.replace('d', 'e').replace('D', 'e')
    # shifting in the text ('7e-5') rather than multiplying (7 * 1e-5 = 7.000000000000001e-05) keeps it exact
    return float(f'{number}e{shift}') if shift else float(number)


def _parse(text: str) -> tuple[float, float | None]:
    """Parse one number with an optional s.u.; ``(nan, None)`` for missing values."""
    if text.strip() in _NULLS:
        return math.nan, None

    # Fast check for numbers without an uncertainty
    if '(' not in text:
        try:
            value = float(text)
        except ValueError:
            pass
        else:
            # float() accepts 'nan', 'inf' and '1_000', which aren't valid here
            if math.isfinite(value) and '_' not in text:
                return value, None

    if m := _PARENTHESES.match(text):
        if m['e1'] and m['e2']:  # an exponent on both sides: 1e-5(4)e-3
            raise ValueError(f'Not a number with an uncertainty: {text!r}')
        exponent = int((m['e1'] or m['e2'] or 'e0')[1:])  # drop the 'e'/'D'
        value = _float(m['m'], exponent)
        su = m['su']
        if su is None:
            return value, None
        if '.' in su:  # an absolute s.u., e.g. 12.3(1.2)
            return value, _float(su, exponent)
        # in units of the number's last digit: 1.23(4) has 2 decimals, so (4) is 4e-2
        places = len(m['m'].partition('.')[2])
        return value, _float(su, exponent - places)

    if m := _PLUS_MINUS.match(text):
        if m['pm'] is not None:  # grouped: the exponent scales both
            exponent = int(m['x1'] or m['x2'])
            return _float(m['pm'], exponent), _float(m['ps'], exponent)
        return _float(m['m']), _float(m['s'])  # plain: absolute numbers

    raise ValueError(f'Not a number with an uncertainty: {text!r}')


############
# Rounding #
############
def _floor_log10(x: float) -> int:
    """⌊log10(x)⌋ for x > 0, exact at powers of ten."""
    e = math.floor(math.log10(x))
    # log10() is rounded, so floor() can be off by one next to a power of ten: correct with the powers themselves
    if e < 308 and 10.0 ** (e + 1) <= x:  # 10.0**309 overflows
        e += 1
    elif 10.0**e > x:
        e -= 1
    return e


def _floor_log10_array(x: np.ndarray) -> np.ndarray:
    """:func:`_floor_log10` for an array; the same results."""
    e = np.floor(np.log10(x)).astype(np.int64)
    with np.errstate(over='ignore'):  # 10.0**309 is inf, which is never <= x
        e += 10.0 ** (e + 1) <= x
    e -= 10.0**e > x
    return e


def _su_decimals(su: float, max_su_digits: int) -> tuple[int, int]:
    """
    The decimal place to round to, and the s.u. in units of that place: 0.0123 with 2 digits gives (3, 12), i.e.
    0.012; the place is negative for tens and more (1234 gives (-2, 12), i.e. 1200).
    """
    # the place of the s.u.'s first significant digit, plus the extra digits
    decimals = max_su_digits - 1 - _floor_log10(su)
    su_int = round(_scale(su, -decimals))
    # rounding up to another digit (0.0996 -> 100) or a trailing zero (0.00007 -> 70): one place less
    while su_int >= 10**max_su_digits or (su_int >= 10 and su_int % 10 == 0):
        decimals -= 1
        su_int = round(_scale(su, -decimals))
    return decimals, su_int


def _su_decimals_array(sus: np.ndarray, max_su_digits: int) -> tuple[np.ndarray, np.ndarray]:
    """:func:`_su_decimals` for an array of positive, finite s.u.; the same results."""
    decimals = max_su_digits - 1 - _floor_log10_array(sus)
    su_int = np.rint(_scale_array(sus, -decimals))  # rounds half to even, as round() does
    # as the scalar's loop, on the elements that still need it
    while True:
        redo = (su_int >= 10**max_su_digits) | ((su_int >= 10) & (su_int % 10 == 0))
        if not redo.any():
            return decimals, su_int.astype(np.int64)
        decimals[redo] -= 1
        su_int[redo] = np.rint(_scale_array(sus[redo], -decimals[redo]))


def _is_valid_su(su: float | None) -> bool:
    return su is not None and math.isfinite(su) and su > 0


##############
# Formatting #
##############
def _check_style(notation: str, max_su_digits: int, exponent: str | None) -> None:
    if notation not in _NOTATIONS:
        raise ValueError(f'Unknown notation {notation!r}; expected one of {", ".join(_NOTATIONS)}')
    if not isinstance(max_su_digits, int) or max_su_digits < 1:
        raise ValueError(f'max_su_digits must be a positive integer, not {max_su_digits!r}')
    if exponent not in _EXPONENTS:
        raise ValueError(f"Unknown exponent {exponent!r}; expected None, 'before' or 'after'")


def _su_text(su_int: int, decimals: int) -> str:
    """The s.u. as an absolute number, from its digits and decimal place (decimals ≥ 0): (7, 5) gives '0.00007'."""
    if decimals == 0:
        return str(su_int)
    # built from the digits, not with f'{su:.5f}', so that it can't round differently from the value
    digits = str(su_int).rjust(decimals + 1, '0')
    return f'{digits[:-decimals]}.{digits[-decimals:]}'


def _with_su(
    mantissa: float, decimals: int, su_int: int, e: int | None, notation: str, symbol: str, exponent: str | None
) -> str:
    """One value with its s.u., already rounded; ``e`` is the exponent of scientific notation, ``None`` for fixed."""
    value = f'{mantissa:.{decimals}f}'
    if notation == 'parentheses':
        if e is None:
            return f'{value}({su_int})'
        if exponent == 'before':
            return f'{value}e{e:+03d}({su_int})'
        return f'{value}({su_int})e{e:+03d}'
    if notation == 'plus_minus':
        text = f'{value} {symbol} {_su_text(su_int, decimals)}'
        return text if e is None else f'({text})e{e:+03d}'
    text = rf'{value} \pm {_su_text(su_int, decimals)}'
    return text if e is None else rf'({text}) \times 10^{{{e}}}'


def _without_su(mantissa: float, e: int | None, notation: str) -> str:
    """One value without a s.u.; ``e`` as in :func:`_with_su`."""
    if e is None:
        return f'{mantissa:g}'
    if notation == 'latex':
        return rf'{mantissa:g} \times 10^{{{e}}}'
    return f'{mantissa:g}e{e:+03d}'


def _exponent_of(value: float, su: float | None) -> int:
    """The exponent of scientific notation, from the larger of the value and its s.u.; 0 if neither has one."""
    ref = abs(value) if value != 0 and math.isfinite(value) else 0.0
    if _is_valid_su(su):
        ref = max(ref, su)
    return _floor_log10(ref) if ref > 0 else 0


def _scale(x: float, e: int) -> float:
    """``x × 10**-e``, in two steps for exponents below -300 (``10.0**324`` overflows)."""
    return x * 10.0**-e if e >= -300 else (x * 1e300) * 10.0 ** (-e - 300)


def _scale_array(x: np.ndarray, e: np.ndarray) -> np.ndarray:
    """:func:`_scale` for arrays; the same results."""
    low = e < -300
    if not low.any():  # the usual case: one step
        return x * 10.0**-e
    # each branch gets exponent 0 where it isn't used, so its unused results stay finite
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):  # np.where computes both branches
        two_steps = (x * 1e300) * 10.0 ** np.where(low, -e - 300, 0)
        one_step = x * 10.0 ** np.where(low, 0, -e)
        return np.where(low, two_steps, one_step)


def _tens(decimals: int, su_int: int) -> tuple[int, int]:
    """For a s.u. of 10 or more (``decimals < 0``): the value to the units, the rounded s.u. in full."""
    return (0, su_int * 10**-decimals) if decimals < 0 else (decimals, su_int)


def _format(
    value: float, su: float | None, notation: str, max_su_digits: int, symbol: str, exponent: str | None
) -> str:
    """Format one value; :meth:`ValueSUArray.format` gives the same strings."""
    valid = _is_valid_su(su)

    # fixed point
    if exponent is None:
        if not valid:
            return _without_su(value, None, notation)
        decimals, su_int = _tens(*_su_decimals(su, max_su_digits))
        return _with_su(value, decimals, su_int, None, notation, symbol, exponent)

    # scientific: mantissa × 10**e
    e = _exponent_of(value, su)
    if not valid:
        return _without_su(_scale(value, e), e, notation)
    # the s.u.'s digits don't depend on the exponent, only their decimal place does; rounding the s.u. unscaled
    # avoids scaling a tiny one to 0
    su_decimals, su_digits = _su_decimals(su, max_su_digits)
    while True:
        mantissa = _scale(value, e)
        decimals, su_int = _tens(su_decimals + e, su_digits)
        # rounding can carry the mantissa to 10 (9.996 -> 10.00): one exponent more
        if not math.isfinite(mantissa) or abs(round(mantissa, decimals)) < 10:
            return _with_su(mantissa, decimals, su_int, e, notation, symbol, exponent)
        e += 1


def _parse_spec(spec: str) -> dict:
    """The keyword arguments of ``format()`` for an f-string format spec."""
    m = _SPEC.match(spec)
    if m is None:
        raise ValueError(f"Invalid format specifier {spec!r}: expected '[.N][pm|L][e]'")
    options = {}
    if m['digits']:
        options['max_su_digits'] = int(m['digits'])
    if m['notation']:
        options['notation'] = 'plus_minus' if m['notation'] == 'pm' else 'latex'
    if m['exponent']:
        options['exponent'] = 'after'
    return options


@dataclass(frozen=True, slots=True)
class ValueSU:
    """
    A value with its standard uncertainty. Immutable; unpacks as ``value, su = x``.

    In f-strings, the format spec ``[.N][pm|L][e]`` sets the maximum s.u. digits, the ± or LaTeX notation and
    scientific notation:

    >>> x = ValueSU.from_str('1330(36)')
    >>> x
    ValueSU(value=1330.0, su=36.0)
    >>> f'{x} {x:.1} {x:pm} {x:e}'
    '1330(36) 1330(40) 1330 ± 36 1.330(36)e+03'
    """

    value: float
    """The value"""
    su: float | None = None
    """Its s.u.; ``None`` if missing"""

    def __post_init__(self):
        # plain floats (not numpy scalars, which are slower to format); a nan s.u. is a missing one
        object.__setattr__(self, 'value', float(self.value))
        su = None if self.su is None else float(self.su)
        object.__setattr__(self, 'su', None if su is None or math.isnan(su) else su)

    @classmethod
    def from_str(cls, text: str) -> 'ValueSU':
        """
        Parse a number with an optional s.u., in any of the notations.

        >>> ValueSU.from_str('78.86015(7)')
        ValueSU(value=78.86015, su=7e-05)
        >>> ValueSU.from_str('2.34 +/- 0.05')
        ValueSU(value=2.34, su=0.05)

        :param text: The number; ``.``, ``?`` or an empty string give ``ValueSU(nan)``
        :raises ValueError: If ``text`` is not a number
        """
        return cls(*_parse(text))

    def __iter__(self) -> Iterator[float | None]:
        yield self.value
        yield self.su

    def __str__(self) -> str:
        return self.format()

    def __format__(self, spec: str) -> str:
        return self.format(**_parse_spec(spec)) if spec else self.format()

    def format(
        self,
        notation: Notation = 'parentheses',
        max_su_digits: int = 2,
        symbol: str = '±',
        exponent: ExponentPosition | None = None,
    ) -> str:
        """
        Format the value with its s.u.; only the value if the s.u. is missing, zero or negative.

        >>> ValueSU(1330.0, 36.47).format()
        '1330(36)'
        >>> ValueSU(1.234e-5, 4.1e-7).format(exponent='after')
        '1.234(41)e-05'
        >>> ValueSU(2.346, 0.012).format('plus_minus', max_su_digits=1, symbol='+/-')
        '2.35 +/- 0.01'

        :param notation: ``'parentheses'`` (``1330(36)``), ``'plus_minus'`` (``1330 ± 36``) or ``'latex'``
            (``1330 \\pm 36``)
        :param max_su_digits: Maximum significant digits of the s.u.
        :param symbol: The ± symbol of ``'plus_minus'``, e.g. ``'+/-'``
        :param exponent: ``None`` for fixed point; for scientific notation, ``'after'`` (``1.23(4)e-05``) or
            ``'before'`` (``1.23e-05(4)``, as in CIF) the s.u.
        """
        _check_style(notation, max_su_digits, exponent)
        return _format(self.value, self.su, notation, max_su_digits, symbol, exponent)

    def round(self, max_su_digits: int = 1) -> 'ValueSU':
        """
        Round the s.u. to ``max_su_digits`` significant digits, and the value to the same decimal place; unchanged if
        the s.u. is missing, zero or negative.

        >>> ValueSU(12.3456, 0.01234).round()
        ValueSU(value=12.35, su=0.01)
        """
        if not _is_valid_su(self.su):
            return self
        decimals, su_int = _su_decimals(self.su, max_su_digits)
        # the s.u. from its digits as text: exact, even for 5e-324
        return ValueSU(round(self.value, decimals), float(f'{su_int}e{-decimals}'))


class ValueSUArray:
    """
    Values with their standard uncertainties, as two arrays, with :class:`ValueSU`'s methods vectorized; they give the
    same results as :class:`ValueSU`'s, element by element. Indexing with an integer gives a :class:`ValueSU`, with a
    slice or a mask a :class:`ValueSUArray`.

    >>> a = ValueSUArray.from_strs(['1.234(12)', '5', '2.5 +/- 0.3'])
    >>> a.sus.tolist()
    [0.012, nan, 0.3]
    >>> a.format()
    ['1.234(12)', '5', '2.5(3)']
    """

    __slots__ = ('sus', 'values')

    def __init__(self, values: Iterable[float] | np.ndarray, sus: Iterable[float | None] | np.ndarray | None = None):
        """
        :param values: The values
        :param sus: Their s.u.; ``None`` or ``nan`` where missing
        :raises ValueError: If the arrays aren't 1-D or differ in length
        """
        values = np.array(values, dtype=float)
        sus = np.full(values.shape, np.nan) if sus is None else np.array(sus, dtype=float)  # None becomes nan
        if values.ndim != 1 or sus.ndim != 1:
            raise ValueError('Values and s.u. must be 1-D')
        if values.shape != sus.shape:
            raise ValueError(f'{len(values)} values but {len(sus)} s.u.')
        self.values: np.ndarray = values
        """The values"""
        self.sus: np.ndarray = sus
        """Their s.u.; ``nan`` where missing"""

    @classmethod
    def from_strs(cls, texts: Iterable[str]) -> 'ValueSUArray':
        """
        Vectorized :meth:`ValueSU.from_str`.

        :param texts: The numbers
        :raises ValueError: If a text is not a number
        """
        parsed = [_parse(t) for t in texts]
        return cls([v for v, _ in parsed], [s for _, s in parsed])

    def __len__(self) -> int:
        return len(self.values)

    def __iter__(self) -> Iterator[ValueSU]:
        for v, s in zip(self.values.tolist(), self.sus.tolist()):
            yield ValueSU(v, s)

    def __getitem__(self, index) -> 'ValueSU | ValueSUArray':
        """A :class:`ValueSU` for an integer, a :class:`ValueSUArray` for a slice, a mask or an index array."""
        if isinstance(index, (int, np.integer)):
            return ValueSU(self.values[index], self.sus[index])
        return ValueSUArray(self.values[index], self.sus[index])

    def __repr__(self) -> str:
        return f'ValueSUArray({self.values!r}, {self.sus!r})'

    def format(
        self,
        notation: Notation = 'parentheses',
        max_su_digits: int = 2,
        symbol: str = '±',
        exponent: ExponentPosition | None = None,
    ) -> list[str]:
        """
        Vectorized :meth:`ValueSU.format`, with the same parameters.
        """
        _check_style(notation, max_su_digits, exponent)
        values, sus = self.values, self.sus
        with np.errstate(invalid='ignore'):
            valid = np.isfinite(sus) & (sus > 0)

        # 1. the mantissas: the values themselves, or scaled for scientific notation
        if exponent is None:
            e = None
            mantissas = values
        else:
            with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                # from the larger of the value and its s.u., as _exponent_of()
                ref = np.where((values != 0) & np.isfinite(values), np.abs(values), 0.0)
                ref = np.where(valid, np.fmax(ref, sus), ref)
                e = np.zeros(len(values), dtype=np.int64)
                e[ref > 0] = _floor_log10_array(ref[ref > 0])
                mantissas = _scale_array(values, e)

        # 2. the s.u.'s digits and decimal place (0 where there's no s.u.)
        decimals = np.zeros(len(values), dtype=np.int64)
        su_ints = np.zeros(len(values), dtype=np.int64)  # below 10**max_su_digits
        decimals[valid], su_ints[valid] = _su_decimals_array(sus[valid], max_su_digits)
        if e is not None:  # the s.u.'s digits don't depend on the exponent, only their decimal place does
            decimals += e

        # 3. tens and more: the value to the units, the rounded s.u. in full, as _tens(); in int64 while it fits
        tens = np.flatnonzero(valid & (decimals < 0))
        shift = -decimals[tens]
        fits = shift <= 18 - max_su_digits  # su_int < 10**max_su_digits, so the product stays below 10**18
        su_ints[tens[fits]] *= 10 ** shift[fits]
        decimals[tens] = 0
        su_list = su_ints.tolist()
        for i, s in zip(tens[~fits].tolist(), shift[~fits].tolist()):
            su_list[i] *= 10**s  # Python ints, exact

        # 4. the strings, from plain Python numbers (numpy scalars are slower to format)
        rows = zip(mantissas.tolist(), decimals.tolist(), su_list, valid.tolist())
        if e is None:
            if notation == 'parentheses':  # the common case, without the calls
                return [f'{m:.{d}f}({s})' if ok else f'{m:g}' for m, d, s, ok in rows]
            return [
                _with_su(m, d, s, None, notation, symbol, None) if ok else _without_su(m, None, notation)
                for m, d, s, ok in rows
            ]

        out = []
        for i, ((m, d, s, ok), ei) in enumerate(zip(rows, e.tolist())):
            if not ok:
                out.append(_without_su(m, ei, notation))
            elif math.isfinite(m) and abs(round(m, d)) >= 10:
                # rounding carries the mantissa to 10 (rare): the scalar code takes the next exponent
                out.append(_format(values[i].item(), sus[i].item(), notation, max_su_digits, symbol, exponent))
            else:
                out.append(_with_su(m, d, s, ei, notation, symbol, exponent))
        return out

    def round(self, max_su_digits: int = 1) -> 'ValueSUArray':
        """Vectorized :meth:`ValueSU.round`."""
        values, sus = self.values.copy(), self.sus.copy()
        with np.errstate(invalid='ignore'):
            valid = np.isfinite(sus) & (sus > 0)
        decimals, su_ints = _su_decimals_array(sus[valid], max_su_digits)
        # per element in Python, as ValueSU.round(): numpy's rounding (scale, rint, unscale) can differ in the last bit
        rows = zip(values[valid].tolist(), decimals.tolist(), su_ints.tolist())
        rounded = [(round(v, d), float(f'{s}e{-d}')) for v, d, s in rows]
        if rounded:
            values[valid], sus[valid] = zip(*rounded)
        return ValueSUArray(values, sus)
