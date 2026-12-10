import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from fractions import Fraction

from xtl.math.format import _POW10_MAX, _POW10_MIN, _pow10, human_readable
from xtl.math.uncertainty import ValueSU


class TestPow10:
    def test_correctly_rounded(self):
        # the nearest float to 10**k, whatever the platform's pow() gives
        for k in range(_POW10_MIN, _POW10_MAX + 1):
            assert _pow10(k) == float(Fraction(10) ** k), k

    def test_exact_powers(self):
        assert [_pow10(k) for k in (0, 1, 5, 22, -1)] == [1.0, 10.0, 1e5, 1e22, 0.1]


class TestHumanReadable:
    @pytest.mark.parametrize(
        'value, unit, expected',
        [
            (0.0123456, 's', '12.3 ms'),
            (1.23456, 's', '1.23 s'),
            (1500, 'm', '1.5 km'),
            (2.5e-6, 'V', '2.5 µV'),
            (1e-9, 's', '1 ns'),
            (123456789, '', '123 M'),
            (42, '', '42'),
            (1e30, 'g', '1 Qg'),
            (1e-30, 'g', '1 qg'),
            (-0.0032, 'V', '-3.2 mV'),
        ],
        ids=['milli', 'units', 'kilo', 'micro', 'nano', 'no-unit', 'no-prefix', 'quetta', 'quecto', 'negative'],
    )
    def test_si(self, value, unit, expected):
        assert human_readable(value, unit) == expected

    @pytest.mark.parametrize(
        'value, expected',
        [
            (0.9999996, '1 s'),
            (999.9996, '1 ks'),
            (0.0009999996, '1 ms'),
            (999.4, '999 s'),
        ],
        ids=['to-units', 'to-kilo', 'to-milli', 'no-carry'],
    )
    def test_rounding_carries_to_next_prefix(self, value, expected):
        assert human_readable(value, 's') == expected

    @pytest.mark.parametrize(
        'value, expected',
        [
            (512, '512 B'),
            (1023, '1023 B'),
            (1024, '1 KiB'),
            (1536, '1.5 KiB'),
            (1024**3 * 2.25, '2.25 GiB'),
            (1024**2 - 1, '1 MiB'),
            (0.5, '0.5 B'),
            (1024**9, '1024 YiB'),
        ],
        ids=['bytes', 'below-kibi', 'kibi', 'fraction', 'gibi', 'carry', 'below-one', 'beyond-yobi'],
    )
    def test_binary(self, value, expected):
        assert human_readable(value, 'B', binary=True) == expected

    @pytest.mark.parametrize(
        'digits, expected', [(1, '1 ms'), (2, '1.2 ms'), (5, '1.2346 ms')], ids=['one', 'two', 'five']
    )
    def test_digits(self, digits, expected):
        assert human_readable(0.00123456, 's', digits=digits) == expected

    def test_integer_part_kept(self):
        assert human_readable(0.0123456, 's', digits=1) == '12 ms'
        assert human_readable(456.7, 's', digits=2) == '457 s'

    def test_no_trailing_zeros(self):
        assert human_readable(1.5, 's', digits=5) == '1.5 s'
        assert human_readable(120, 's') == '120 s'

    def test_ascii(self):
        assert human_readable(2.5e-6, 's', ascii_only=True) == '2.5 us'

    @pytest.mark.parametrize(
        'value, expected',
        [(0, '0 s'), (-0.0, '0 s'), (math.nan, 'nan s'), (math.inf, 'inf s'), (-math.inf, '-inf s')],
        ids=['zero', 'negative-zero', 'nan', 'inf', 'negative-inf'],
    )
    def test_special_values(self, value, expected):
        assert human_readable(value, 's') == expected

    @pytest.mark.parametrize(
        'kwargs, expected',
        [({}, '12.34(41) ms'), ({'digits': 1}, '12.34(41) ms'), ({'ascii_only': True}, '12.34(41) ms')],
        ids=['default', 'digits-ignored', 'ascii'],
    )
    def test_value_su(self, kwargs, expected):
        assert human_readable(ValueSU(0.01234, 0.00041), 's', **kwargs) == expected

    def test_value_su_binary(self):
        assert human_readable(ValueSU(1330, 36), 'B', binary=True) == '1.299(35) KiB'

    def test_value_su_micro(self):
        assert human_readable(ValueSU(2.5e-6, 1e-7), 's', ascii_only=True) == '2.5(1) us'

    def test_exact_exponent(self):
        # the 'e' format rounds 999999.7 to 1.000000e+06 (giving 0.9999997 Mg); the prefix follows the exact value
        assert human_readable(999999.7, 'g', digits=7) == '999.9997 kg'

    def test_without_unit(self):
        assert human_readable(0, '') == '0'

    @pytest.mark.parametrize('digits', [0, -1, 1.5], ids=['zero', 'negative', 'float'])
    def test_rejects_digits(self, digits):
        with pytest.raises(ValueError, match='digits'):
            human_readable(1.0, 's', digits=digits)

    @given(
        st.floats(min_value=1e-29, max_value=1e29) | st.floats(min_value=-1e29, max_value=-1e-29),
        st.integers(min_value=1, max_value=6),
    )
    def test_si_round_trips(self, value, digits):
        # the number and prefix give back the value, to the rounding; the number stays below 1000
        text = human_readable(value, digits=digits)
        number, _, prefix = text.partition(' ')
        assert 1 <= abs(float(number)) < 1000
        scale = 10.0 ** (3 * ('qryzafpnµm kMGTPEZYRQ'.index(prefix or ' ') - 10))
        assert float(number) * scale == pytest.approx(value, rel=10.0 ** (1 - digits))

    @given(st.integers(min_value=1, max_value=2**80), st.integers(min_value=1, max_value=6))
    def test_binary_below_1024(self, value, digits):
        number = float(human_readable(value, 'B', digits=digits, binary=True).split(' ')[0])
        assert number < 1024
