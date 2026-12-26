from datetime import datetime

import pytest

from xtl.files.logfiles import parse_date, parse_number, parse_numbers


@pytest.mark.parametrize(
    'text, expected',
    [
        ('1.5 -2. .5', [1.5, -2.0, 0.5]),
        ('  0.5-1.0-2.0', [0.5, -1.0, -2.0]),  # no space left for the minus sign
        ('1.0E-01 2.0d+00 3', [0.1, 2.0, 3.0]),
        ('1.0E-01-2.0E-01 3', [0.1, -0.2, 3.0]),
    ],
)
def test_parse_numbers(text, expected):
    assert parse_numbers(text, 3) == expected


@pytest.mark.parametrize('text', ['', None, '1 2', '1 2 3 4', '1 2 ****', '1 2 nan', '1 2 inf', '1 2 1E999', '1 2 3a'])
def test_parse_numbers_invalid(text):
    with pytest.raises(ValueError, match='expected 3 numbers'):
        parse_numbers(text, 3)


def test_parse_number():
    assert parse_number(' 4 as used before', int, exact=False) == 4
    for text in ('4 as used before', '4.0', ''):
        with pytest.raises(ValueError, match='expected 1 integer'):
            parse_number(text, int)


@pytest.mark.parametrize(
    'text, expected',
    [
        ('2 Jan 2020 03:04:05.500', datetime(2020, 1, 2, 3, 4, 5, 500000)),
        ('02-Jan-2020 03:04:05', datetime(2020, 1, 2, 3, 4, 5)),
        ('2020-01-02 03:04:05', datetime(2020, 1, 2, 3, 4, 5)),
        ('2020-01-02T03:04:05.123456789', datetime(2020, 1, 2, 3, 4, 5, 123456)),
        ('2020/Jan/02 03:04:05.5', datetime(2020, 1, 2, 3, 4, 5, 500000)),
        ('Jan  2, 2020', datetime(2020, 1, 2)),
        ('Thu Jan  2 03:04:05 2020', datetime(2020, 1, 2, 3, 4, 5)),
        ('2 December 2020 03:04', datetime(2020, 12, 2, 3, 4)),
    ],
)
def test_parse_date(text, expected):
    assert parse_date(text) == expected


@pytest.mark.parametrize('text', ['', None, '01/02/2020', '2 Foo 2020', '30 Feb 2020', '2020-01-02 25:00:00', 'today'])
def test_parse_date_invalid(text):
    with pytest.raises(ValueError, match='date'):
        parse_date(text)
