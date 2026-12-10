import dataclasses
import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from xtl.math.uncertainty import ValueSU, ValueSUArray

NOTATIONS = ['parentheses', 'plus_minus', 'latex']
EXPONENTS = [None, 'before', 'after']

values_st = st.floats(min_value=-1e6, max_value=1e6) | st.floats() | st.just(0.0)
sus_st = (
    st.floats(min_value=1e-8, max_value=1e6)
    | st.floats(min_value=5e-324, max_value=1e300)
    | st.none()
    | st.just(0.0)
    | st.just(math.nan)
)
_common = {
    'notation': st.sampled_from(NOTATIONS),
    'max_su_digits': st.integers(min_value=1, max_value=3),
    'unit': st.sampled_from(['', 's', 'B']),
    'ascii_only': st.booleans(),
}
# an exponent or a prefix, not both
style_st = st.fixed_dictionaries({**_common, 'exponent': st.sampled_from(EXPONENTS)}) | st.fixed_dictionaries(
    {**_common, 'prefix': st.sampled_from([True, 'binary'])}
)


class TestValueSU:
    class TestInit:
        def test_floats(self):
            x = ValueSU(np.float32(1.5), np.int64(2))
            assert (x.value, x.su) == (1.5, 2.0)
            assert type(x.value) is float and type(x.su) is float

        @pytest.mark.parametrize('su', [None, math.nan], ids=['none', 'nan'])
        def test_missing_su(self, su):
            assert ValueSU(1.0, su).su is None

        def test_default_su(self):
            assert ValueSU(1.0).su is None

        def test_frozen(self):
            with pytest.raises(dataclasses.FrozenInstanceError):
                ValueSU(1.0).value = 2.0

        def test_unpacks(self):
            value, su = ValueSU(1.0, 0.5)
            assert (value, su) == (1.0, 0.5)

    class TestFromStr:
        @pytest.mark.parametrize(
            'text, value, su',
            [
                ('78.86015(7)', 78.86015, 7e-5),
                ('388(21)', 388.0, 21.0),
                ('5.4(25)', 5.4, 2.5),
                ('-0.0902(14)', -0.0902, 0.0014),
                ('.5(1)', 0.5, 0.1),
                ('1.5e-3(2)', 1.5e-3, 2e-4),
                ('1.5(2)e-3', 1.5e-3, 2e-4),
                ('1.5D-03(2)', 1.5e-3, 2e-4),
                ('12.3(1.2)', 12.3, 1.2),
                ('1.23(0.04)e2', 123.0, 4.0),
                ('1.0', 1.0, None),
                ('  42 ', 42.0, None),
                ('1.5d-3', 1.5e-3, None),
                ('2.34 ± 0.05', 2.34, 0.05),
                ('2.34 +/- 0.05', 2.34, 0.05),
                ('2.34+-0.05', 2.34, 0.05),
                ('2.34 \\pm 0.05', 2.34, 0.05),
                ('$2.34 \\pm 0.05$', 2.34, 0.05),
                ('1.2e-5 ± 4e-7', 1.2e-5, 4e-7),
                ('(1.23 ± 0.04)e-05', 1.23e-5, 4e-7),
                ('(1.23 +/- 0.04)E+3', 1230.0, 40.0),
                ('(1.23 \\pm 0.04) \\times 10^{-5}', 1.23e-5, 4e-7),
                ('(1.23 ± 0.04) × 10^5', 1.23e5, 4e3),
            ],
            ids=[
                'decimals',
                'integer',
                'su-wider',
                'negative',
                'leading-dot',
                'exponent-before',
                'exponent-after',
                'fortran',
                'absolute',
                'absolute-exponent',
                'no-su',
                'whitespace',
                'fortran-no-su',
                'pm',
                'pm-ascii',
                'pm-short',
                'latex',
                'latex-math',
                'pm-exponents',
                'pm-grouped',
                'pm-grouped-upper',
                'latex-grouped',
                'times-grouped',
            ],
        )
        def test_parses(self, text, value, su):
            x = ValueSU.from_str(text)
            assert x.value == pytest.approx(value)
            if su is None:
                assert x.su is None
            else:
                assert x.su == pytest.approx(su)

        def test_su_exact(self):
            assert ValueSU.from_str('78.86015(7)').su == 7e-5
            assert ValueSU.from_str('1.5(2)e-3').su == 2e-4

        @pytest.mark.parametrize('text', ['.', '?', ''], ids=['dot', 'question-mark', 'empty'])
        def test_null_is_nan(self, text):
            x = ValueSU.from_str(text)
            assert math.isnan(x.value)
            assert x.su is None

        @pytest.mark.parametrize(
            'text',
            [
                'abc',
                '1.0(x)',
                '1(2)(3)',
                '1.0 (2)',
                'nan',
                '-inf',
                'infinity',
                '1_000',
                '1e-5(4)e-3',
                '1 ± -2',
                '(1 ± 2)',
                '1 ±',
            ],
            ids=[
                'word',
                'bad-su',
                'two-su',
                'space',
                'nan',
                'inf',
                'infinity',
                'underscore',
                'two-exponents',
                'negative-su',
                'grouped-no-exponent',
                'no-su-after-pm',
            ],
        )
        def test_rejects(self, text):
            with pytest.raises(ValueError, match='Not a number'):
                ValueSU.from_str(text)

    class TestFormat:
        @pytest.mark.parametrize(
            'value, su, expected',
            [
                (1330.0, 36.47, '1330(36)'),
                (78.86015, 7e-5, '78.86015(7)'),
                (5.4, 2.5, '5.4(25)'),
                (5.0, 0.0996, '5.0(1)'),
                (3.0, 1.0, '3(1)'),
                (1.2345, 0.00007, '1.23450(7)'),
                (388.0, 20.0, '388(20)'),
                (388.0, 360.0, '388(360)'),
            ],
            ids=[
                'integer',
                'one-digit',
                'two-digits',
                'rounds-up',
                'trailing-zero',
                'trailing-zero-decimals',
                'tens',
                'hundreds',
            ],
        )
        def test_parentheses(self, value, su, expected):
            assert ValueSU(value, su).format() == expected

        @pytest.mark.parametrize(
            'value, su, expected',
            [
                (1330.0, 36.47, '1330 ± 36'),
                (78.86015, 7e-5, '78.86015 ± 0.00007'),
                (5.4, 2.5, '5.4 ± 2.5'),
                (388.0, 360.0, '388 ± 360'),
            ],
            ids=['integer', 'decimals', 'units', 'hundreds'],
        )
        def test_plus_minus(self, value, su, expected):
            assert ValueSU(value, su).format('plus_minus') == expected

        def test_symbol(self):
            assert ValueSU(5.4, 2.5).format('plus_minus', symbol='+/-') == '5.4 +/- 2.5'

        def test_latex(self):
            assert ValueSU(78.86015, 7e-5).format('latex') == '78.86015 \\pm 0.00007'

        @pytest.mark.parametrize(
            'notation, exponent, expected',
            [
                ('parentheses', 'after', '1.234(41)e-05'),
                ('parentheses', 'before', '1.234e-05(41)'),
                ('plus_minus', 'after', '(1.234 ± 0.041)e-05'),
                ('plus_minus', 'before', '(1.234 ± 0.041)e-05'),
                ('latex', 'after', '(1.234 \\pm 0.041) \\times 10^{-5}'),
            ],
            ids=['parentheses-after', 'parentheses-before', 'pm-after', 'pm-before', 'latex'],
        )
        def test_exponent(self, notation, exponent, expected):
            assert ValueSU(1.234e-5, 4.1e-7).format(notation, exponent=exponent) == expected

        def test_exponent_positive(self):
            assert ValueSU(12345.0, 67.0).format(exponent='after') == '1.2345(67)e+04'

        def test_exponent_carry(self):
            # 9.9996(1) rounds to 10.0: one exponent more
            assert ValueSU(9.9996e-5, 1e-6).format(exponent='after') == '1.00(1)e-04'

        def test_exponent_zero_value(self):
            assert ValueSU(0.0, 0.004).format(exponent='after') == '0(4)e-03'

        def test_exponent_from_su(self):
            # the s.u. is larger than the value: the exponent follows the s.u.
            assert ValueSU(1.2, 36.0).format(exponent='after') == '0.1(36)e+01'

        def test_exponent_subnormal(self):
            assert ValueSU(1.5e-310).format(exponent='after') == '1.5e-310'
            assert ValueSU(5e-324, 1e-8).format(exponent='after') == '0(1)e-08'

        @pytest.mark.parametrize(
            'notation, exponent, expected',
            [('parentheses', None, '2'), ('parentheses', 'after', '2e+00'), ('latex', 'after', '2 \\times 10^{0}')],
            ids=['plain', 'exponent', 'latex-exponent'],
        )
        def test_no_su(self, notation, exponent, expected):
            assert ValueSU(2.0).format(notation, exponent=exponent) == expected

        @pytest.mark.parametrize('su', [0.0, -1.0], ids=['zero', 'negative'])
        def test_invalid_su_writes_value(self, su):
            assert ValueSU(2.0, su).format() == '2'

        def test_one_digit(self):
            assert ValueSU(5.4321, 0.0123).format(max_su_digits=1) == '5.43(1)'

        @pytest.mark.parametrize(
            'kwargs, match',
            [
                ({'notation': 'x'}, 'Unknown notation'),
                ({'max_su_digits': 0}, 'max_su_digits'),
                ({'exponent': 'middle'}, 'Unknown exponent'),
            ],
            ids=['notation', 'digits', 'exponent'],
        )
        def test_rejects(self, kwargs, match):
            with pytest.raises(ValueError, match=match):
                ValueSU(1.0, 0.1).format(**kwargs)

        @pytest.mark.parametrize('notation', NOTATIONS)
        @pytest.mark.parametrize('exponent', EXPONENTS, ids=['fixed', 'before', 'after'])
        def test_round_trip(self, notation, exponent):
            x = ValueSU(1.234e-3, 2.3e-5)
            y = ValueSU.from_str(x.format(notation, exponent=exponent))
            assert (y.value, y.su) == pytest.approx((1.234e-3, 2.3e-5))

    class TestFormatUnits:
        @pytest.mark.parametrize(
            'notation, exponent, expected',
            [
                ('parentheses', None, '1330(36) s'),
                ('plus_minus', None, '(1330 ± 36) s'),
                ('latex', None, '(1330 \\pm 36)\\,\\mathrm{s}'),
                ('parentheses', 'after', '1.330(36)e+03 s'),
                ('plus_minus', 'after', '(1.330 ± 0.036)e+03 s'),
            ],
            ids=['parentheses', 'pm', 'latex', 'parentheses-exponent', 'pm-exponent'],
        )
        def test_unit(self, notation, exponent, expected):
            assert ValueSU(1330.0, 36.47).format(notation, exponent=exponent, unit='s') == expected

        def test_unit_without_su(self):
            assert ValueSU(1330.0).format('plus_minus', unit='s') == '1330 s'

        @pytest.mark.parametrize(
            'notation, expected',
            [
                ('parentheses', '12.34(41) ms'),
                ('plus_minus', '(12.34 ± 0.41) ms'),
                ('latex', '(12.34 \\pm 0.41)\\,\\mathrm{ms}'),
            ],
            ids=['parentheses', 'pm', 'latex'],
        )
        def test_prefix(self, notation, expected):
            assert ValueSU(0.01234, 0.00041).format(notation, unit='s', prefix=True) == expected

        @pytest.mark.parametrize(
            'value, su, expected',
            [
                (2.5e-6, 1e-7, '2.5(1) µs'),
                (1234.5, 6.7, '1.2345(67) km'),
                (0.0, 4e-6, '0(4) µs'),
                (1e-3, 5e-3, '1(5) ms'),
                (5.0, 0.3, '5.0(3) s'),
            ],
            ids=['micro', 'kilo', 'zero-value', 'su-larger', 'no-prefix'],
        )
        def test_prefix_si(self, value, su, expected):
            unit = 'm' if 'km' in expected else 's'
            assert ValueSU(value, su).format(unit=unit, prefix=True) == expected

        def test_prefix_from_rounded_value(self):
            # 999.96(10) µs rounds to 1000.0 µs: the next prefix
            assert ValueSU(9.9996e-4, 1e-6).format(unit='s', prefix=True) == '1.000(1) ms'

        @pytest.mark.parametrize(
            'value, su, expected',
            [(1330, 36, '1.299(35) KiB'), (512, 3, '512(3) B'), (1024**3 * 1.5, 1024**2, '1.50000(98) GiB')],
            ids=['kibi', 'bytes', 'gibi'],
        )
        def test_prefix_binary(self, value, su, expected):
            assert ValueSU(value, su).format(unit='B', prefix='binary') == expected

        def test_prefix_without_su(self):
            assert ValueSU(0.0123).format(unit='s', prefix=True) == '12.3 ms'

        def test_ascii_only(self):
            assert ValueSU(2.5e-6, 1e-7).format(unit='s', prefix=True, ascii_only=True) == '2.5(1) us'

        @pytest.mark.parametrize('unit, expected', [('s', '\\mu\\mathrm{s}'), ('', '\\mu')], ids=['unit', 'none'])
        def test_latex_micro(self, unit, expected):
            assert ValueSU(2.5e-6, 1e-7).format('latex', unit=unit, prefix=True) == f'(2.5 \\pm 0.1)\\,{expected}'

        @pytest.mark.parametrize(
            'kwargs, match',
            [({'prefix': 'x'}, 'Unknown prefix'), ({'prefix': True, 'exponent': 'after'}, 'not both')],
            ids=['unknown', 'with-exponent'],
        )
        def test_rejects(self, kwargs, match):
            with pytest.raises(ValueError, match=match):
                ValueSU(1.0, 0.1).format(**kwargs)

    class TestDunderFormat:
        @pytest.mark.parametrize(
            'spec, expected',
            [
                ('', '1330(36)'),
                ('.1', '1330(40)'),
                ('pm', '1330 ± 36'),
                ('L', '1330 \\pm 36'),
                ('e', '1.330(36)e+03'),
                ('.1pme', '(1.33 ± 0.04)e+03'),
            ],
            ids=['default', 'digits', 'pm', 'latex', 'exponent', 'all'],
        )
        def test_spec(self, spec, expected):
            assert format(ValueSU(1330.0, 36.47), spec) == expected

        def test_str(self):
            assert str(ValueSU(1330.0, 36.47)) == '1330(36)'

        @pytest.mark.parametrize('spec', ['x', '.0', 'epm', '.1.2'], ids=['letter', 'zero', 'order', 'two-digits'])
        def test_rejects(self, spec):
            with pytest.raises(ValueError, match='Invalid format specifier'):
                format(ValueSU(1.0, 0.1), spec)

    class TestRound:
        @pytest.mark.parametrize(
            'value, su, max_su_digits, expected',
            [
                (12.3456, 0.01234, 1, (12.35, 0.01)),
                (12.3456, 1.34, 1, (12.0, 1.0)),
                (1234.5, 16.12, 1, (1230.0, 20.0)),
                (5.04, 0.0996, 1, (5.0, 0.1)),
                (12.3456, 0.01234, 2, (12.346, 0.012)),
                (1234.5, 160.0, 2, (1230.0, 160.0)),
            ],
            ids=['decimals', 'units', 'tens', 'rounds-up', 'two-digits', 'hundreds'],
        )
        def test_rounds(self, value, su, max_su_digits, expected):
            x = ValueSU(value, su).round(max_su_digits)
            assert (x.value, x.su) == pytest.approx(expected)

        def test_su_exact(self):
            assert ValueSU(12.3456, 0.01234).round().su == 0.01

        @pytest.mark.parametrize('su', [None, 0.0, -1.0], ids=['none', 'zero', 'negative'])
        def test_without_su_unchanged(self, su):
            x = ValueSU(1.23456, su)
            assert x.round() is x


class TestValueSUArray:
    class TestInit:
        def test_arrays(self):
            a = ValueSUArray([1, 2], [0.1, None])
            np.testing.assert_array_equal(a.values, [1.0, 2.0])
            np.testing.assert_array_equal(a.sus, [0.1, np.nan])

        def test_no_sus(self):
            assert np.isnan(ValueSUArray([1.0, 2.0]).sus).all()

        def test_copies(self):
            values = np.array([1.0, 2.0])
            a = ValueSUArray(values)
            values[0] = 5.0
            assert a.values[0] == 1.0

        def test_length_mismatch(self):
            with pytest.raises(ValueError, match='2 values but 1 s.u.'):
                ValueSUArray([1.0, 2.0], [0.1])

        def test_not_1d(self):
            with pytest.raises(ValueError, match='1-D'):
                ValueSUArray([[1.0, 2.0]], [[0.1, 0.2]])

    class TestFromStrs:
        def test_parses(self):
            a = ValueSUArray.from_strs(['1.0(2)', '3', '?', '2.5 +/- 0.3'])
            np.testing.assert_allclose(a.values, [1.0, 3.0, np.nan, 2.5])
            np.testing.assert_allclose(a.sus, [0.2, np.nan, np.nan, 0.3])

        def test_empty(self):
            a = ValueSUArray.from_strs([])
            assert a.values.shape == a.sus.shape == (0,)

        def test_rejects(self):
            with pytest.raises(ValueError, match="'x'"):
                ValueSUArray.from_strs(['1.0', 'x'])

    class TestSequence:
        def test_len(self):
            assert len(ValueSUArray([1.0, 2.0, 3.0])) == 3

        def test_iter(self):
            assert list(ValueSUArray([1.0, 2.0], [0.1, np.nan])) == [ValueSU(1.0, 0.1), ValueSU(2.0)]

        def test_getitem_int(self):
            a = ValueSUArray([1.0, 2.0], [0.1, np.nan])
            assert a[0] == ValueSU(1.0, 0.1)
            assert a[np.int64(1)] == ValueSU(2.0)

        @pytest.mark.parametrize('index', [slice(1, 3), np.array([False, True, True])], ids=['slice', 'mask'])
        def test_getitem_array(self, index):
            b = ValueSUArray([1.0, 2.0, 3.0], [0.1, 0.2, 0.3])[index]
            assert isinstance(b, ValueSUArray)
            np.testing.assert_array_equal(b.values, [2.0, 3.0])
            np.testing.assert_array_equal(b.sus, [0.2, 0.3])

        def test_repr(self):
            assert repr(ValueSUArray([1.0], [0.5])) == 'ValueSUArray(array([1.]), array([0.5]))'

    class TestFormat:
        def test_matches_scalar(self):
            values = [1330.0, 78.86015, 5.4, 5.0, 3.0, 1.2345, 388.0, 388.0, 2.0, 2.0, 2.0, 2.0, 9.9996e-5, 0.0]
            sus = [36.47, 7e-5, 2.5, 0.0996, 1.0, 0.00007, 20.0, 360.0, None, math.nan, 0.0, -1.0, 1e-6, 0.004]
            for notation in NOTATIONS:
                for exponent in EXPONENTS:
                    expected = [ValueSU(v, s).format(notation, exponent=exponent) for v, s in zip(values, sus)]
                    assert ValueSUArray(values, sus).format(notation, exponent=exponent) == expected

        @given(st.lists(st.tuples(values_st, sus_st), max_size=30), style_st)
        def test_matches_scalar_property(self, pairs, style):
            expected = [ValueSU(v, s).format(**style) for v, s in pairs]
            assert ValueSUArray([v for v, _ in pairs], [s for _, s in pairs]).format(**style) == expected

        @pytest.mark.parametrize('value', [1e-3, 1000.0, 0.1, 1e-7, 1e5], ids=['milli', 'kilo', 'tenth', 'tiny', 'big'])
        def test_powers_of_ten(self, value):
            assert ValueSUArray([value], [value / 7]).format(exponent='after') == [
                ValueSU(value, value / 7).format(exponent='after')
            ]

        @pytest.mark.parametrize(
            'value, su',
            [(100000.0, 4.032654939444615e-75), (101199.0, 2.225073858507203e-309)],
            ids=['tiny-su', 'subnormal-su'],
        )
        @pytest.mark.parametrize('exponent', EXPONENTS, ids=['fixed', 'before', 'after'])
        def test_matches_scalar_on_every_platform(self, value, su, exponent):
            # found on Linux, where numpy's 10.0**-5 and Python's differed in the last bit
            expected = ValueSU(value, su).format(max_su_digits=1, exponent=exponent)
            assert ValueSUArray([value], [su]).format(max_su_digits=1, exponent=exponent) == [expected]

        def test_huge_su(self):
            assert ValueSUArray([5.0, 1.0], [1e20, 0.1]).format() == ['5(100000000000000000000)', '1.0(1)']

        def test_empty(self):
            assert ValueSUArray([]).format() == []

        def test_rejects(self):
            with pytest.raises(ValueError, match='Unknown notation'):
                ValueSUArray([1.0]).format('x')

    class TestRound:
        def test_rounds(self):
            a = ValueSUArray([12.3456, 1234.5, 7.0], [0.01234, 16.12, np.nan]).round()
            np.testing.assert_allclose(a.values, [12.35, 1230.0, 7.0])
            np.testing.assert_allclose(a.sus, [0.01, 20.0, np.nan])

        def test_leaves_original(self):
            a = ValueSUArray([12.3456], [0.01234])
            a.round()
            assert a.values[0] == 12.3456

        # rounding up next to the largest float overflows, as round() does
        @given(
            st.lists(st.tuples(st.floats(min_value=-1e300, max_value=1e300), sus_st), max_size=30),
            st.integers(min_value=1, max_value=3),
        )
        def test_matches_scalar_property(self, pairs, max_su_digits):
            rounded = ValueSUArray([v for v, _ in pairs], [s for _, s in pairs]).round(max_su_digits)
            expected = [ValueSU(v, s).round(max_su_digits) for v, s in pairs]
            np.testing.assert_equal([tuple(x) for x in rounded], [tuple(x) for x in expected])  # nan == nan
