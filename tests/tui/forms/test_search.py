import pytest

from tests.tui.forms.helpers import TEXT, Outer
from xtl.config.settings import XTLSettings
from xtl.tui.forms.document import OptionsDocument
from xtl.tui.forms.search import MatchKind, find_matches


@pytest.fixture
def document() -> OptionsDocument:
    return OptionsDocument(Outer, TEXT)


def names(document, query):
    return [match.node.name for match in find_matches(document, query)]


@pytest.mark.parametrize(
    'query, name, kind',
    [
        ('count', 'count', MatchKind.KEY),
        (' RAT ', 'inner.ratio', MatchKind.KEY_START),
        ('ode', 'mode', MatchKind.KEY_PART),
        ('inner.r', 'inner.ratio', MatchKind.NAME_PART),
        ('innrat', 'inner.ratio', MatchKind.NAME_WORDS),
        ('in rat', 'inner.ratio', MatchKind.NAME_WORDS),
        ('ison', 'is_on', MatchKind.NAME_WORDS),
        ('0.25', 'inner.ratio', MatchKind.VALUE),
        ('how many', 'count', MatchKind.DESCRIPTION),
        ('many how', 'count', MatchKind.DESCRIPTION),
        ('coun t', 'count', MatchKind.NAME_WORDS),
        ('rtio', 'inner.ratio', MatchKind.KEY_LETTERS),
    ],
)
def test_kinds(document, query, name, kind):
    match = find_matches(document, query)[0]
    assert (match.node.name, match.kind) == (name, kind)


@pytest.mark.parametrize('query', ['', '  ', 'xyz', 'cx', '._'])
def test_nothing(document, query):
    assert find_matches(document, query) == []


def test_best_first(document):
    # Its key, the names of what is in it
    assert names(document, 'inner') == ['inner', 'inner.ratio', 'inner.color']
    # The start of a key, a part of others
    assert names(document, 'co')[:2] == ['count', 'inner.color']


def test_values(document):
    # Before the description of another
    assert names(document, 'y') == ['tags', 'count']
    # Also defaults
    assert 'unit' in names(document, 'c') and 'path' in names(document, 'none')
    document.set(document.find('path'), '/some/where')
    assert names(document, 'where') == ['path']


@pytest.mark.parametrize(
    'query, letters', [('ratio', 'ratio'), ('inrat', 'inrat'), ('er.ra', 'er.ra'), ('rato', 'rato'), ('A ratio', '')]
)
def test_positions(document, query, letters):
    match = find_matches(document, query)[0]
    assert match.node.name == 'inner.ratio'
    assert ''.join('inner.ratio'[i] for i in match.positions) == letters


def test_settings():
    document = OptionsDocument(XTLSettings, '')
    assert names(document, 'dependencies.atsas.path') == ['dependencies.atsas.path']
    assert names(document, 'depatpath')[0] == 'dependencies.atsas.path'
    assert names(document, 'atsas path')[0] == 'dependencies.atsas.path'
    assert names(document, 'temprature') == ['units.temperature']
    assert names(document, 'kelvin') == ['units.temperature']
    assert names(document, 'jobdig') == ['automate.job_digits', 'jobs.job_digits']
