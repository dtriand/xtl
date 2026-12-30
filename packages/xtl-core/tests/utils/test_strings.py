from hypothesis import given, strategies as st
import pytest

from xtl_core.utils.strings import change_case, count_noun, format_duration, parse_duration, shorten, split_words


@pytest.mark.parametrize(
    'text, seconds',
    [('90s', 90), ('30min', 1800), ('12h', 43200), (' 1.5 D ', 129600), ('2w', 1209600), ('0d', 0)],
)
def test_parse_duration(text, seconds):
    assert parse_duration(text) == seconds


@pytest.mark.parametrize('text', ['', '7', 'd', '-1d', '1m', '1d 2h', '.5h', '1,5h'])
def test_parse_no_duration(text):
    with pytest.raises(ValueError, match='Not a duration'):
        parse_duration(text)


def test_count_noun():
    assert [count_noun(i, 'run') for i in range(3)] == ['0 runs', '1 run', '2 runs']
    assert [count_noun(i, 'dependency', 'dependencies') for i in (1, 2)] == ['1 dependency', '2 dependencies']


@pytest.mark.parametrize(
    'seconds, expected',
    [
        (0, '0.0 s'),
        (1.46, '1.5 s'),
        (59.97, '1 min 0 s'),
        (1348.2, '22 min 28 s'),
        (3599.9, '1 h 0 min'),
        (97500, '27 h 5 min'),
    ],
)
def test_format_duration(seconds, expected):
    assert format_duration(seconds) == expected


@pytest.mark.parametrize(
    'text, words',
    [
        ('CreateDirectory', ['Create', 'Directory']),
        ('createDirectory', ['create', 'Directory']),
        ('create_directory', ['create', 'directory']),
        ('--create-directory', ['create', 'directory']),
        ('Create a directory.', ['Create', 'a', 'directory']),
        ('SAXSCompare', ['SAXS', 'Compare']),
        ('ProcessWF', ['Process', 'WF']),
        ('Step1Merge', ['Step1', 'Merge']),
        ('_Mixed__Case_', ['Mixed', 'Case']),
        ('Bézier curve', ['Bézier', 'curve']),
        ('A', ['A']),
        ('', []),
        ('_', []),
    ],
)
def test_split_words(text, words):
    assert split_words(text) == words


class TestChangeCase:
    STYLES = {
        'snake': 'saxs_compare_wf',
        'kebab': 'saxs-compare-wf',
        'camel': 'saxsCompareWf',
        'pascal': 'SaxsCompareWf',
    }

    @pytest.mark.parametrize('case', STYLES)
    @pytest.mark.parametrize('text', ['SAXSCompareWF', 'saxs compare wf', *STYLES.values()])
    def test_from_any_style(self, text, case):
        assert change_case(text, case) == self.STYLES[case]

    @pytest.mark.parametrize('case', STYLES)
    def test_no_words(self, case):
        assert change_case('', case) == change_case('_', case) == ''

    def test_unknown_case(self):
        with pytest.raises(ValueError, match="Unknown case: 'title'"):
            change_case('two words', 'title')


class TestShorten:
    @pytest.mark.parametrize('text', ['', 'abc', 'a' * 200], ids=['empty', 'short', 'at-limit'])
    def test_unchanged(self, text):
        assert shorten(text) == text

    def test_cut(self):
        assert shorten('a' * 201) == 'a' * 197 + '...'

    def test_limit(self):
        assert shorten('abcdefgh', 5) == 'ab...'

    @given(text=st.text(), limit=st.integers(3, 50))
    def test_length_and_prefix(self, text, limit):
        result = shorten(text, limit)
        assert len(result) <= limit
        assert result == text or (result.endswith('...') and text.startswith(result[:-3]))
