"""
Tests for the script of the HTML report, in the engines of all common browsers: Chromium (also Edge), Firefox and WebKit
(Safari). They need the dependency group ``browser``, and the browsers from ``playwright install``. Without these, Edge
is used if it's there, and the rest is skipped.
"""

from datetime import datetime, timedelta, timezone
import os

import pytest

from xtl.jobs.provenance import Column, Report
from xtl.jobs.provenance.html_report import make_html
from xtl.jobs.provenance.reports import ReportTable
from xtl_core.utils.strings import format_duration

playwright = pytest.importorskip('playwright.sync_api')

CACHE = os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache')
"""Where the browsers are on Linux. Read here, since each test session gets a cache of its own"""


@pytest.fixture(scope='module', params=['chromium', 'firefox', 'webkit'])
def browser(request):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv('XDG_CACHE_HOME', CACHE)
        p = playwright.sync_playwright().start()
    try:
        engine = getattr(p, request.param)
        for channel in (None, 'msedge') if request.param == 'chromium' else (None,):
            try:
                browser = engine.launch(channel=channel)
                break
            except playwright.Error as e:
                error = e
        else:
            # In CI, a browser that is missing is a mistake
            if 'CI' in os.environ:
                raise error
            pytest.skip(f'{request.param} is not installed')
        yield browser
        browser.close()
    finally:
        p.stop()


@pytest.fixture
def page(browser, tmp_path):
    """A report of four runs in two tables. Any error in its script fails the test."""
    start = datetime(2026, 1, 31, tzinfo=timezone.utc)
    columns = [
        Column('directory', 'Run'),
        Column('started', 'Started'),
        Column('duration', 'Duration', format=format_duration),
        Column('cc', 'CC', better='higher'),
        Column('message', 'Message'),
        Column('status', 'Status'),
    ]
    values = [
        ('run1', start + timedelta(hours=2), 90.0, 0.5, None, 'completed'),
        ('run2', start, 3600.0, None, 'b <script>', 'failed'),
        ('run10', start + timedelta(hours=1), 5.0, float('inf'), 'a', 'failed'),
        ('run3', None, 90.0, 0.25, None, 'other'),
    ]
    names = [column.name for column in columns]
    rows = [dict(zip(names, (tmp_path / name, *others))) for name, *others in values]
    letters = ReportTable('Job', 'letters', [columns[0]], [{'directory': tmp_path / name} for name in ('run1', 'run2')])
    path = tmp_path / 'report.html'
    path.write_text(make_html(Report([ReportTable('Job', 'runs', columns, rows), letters])), encoding='utf-8')

    page = browser.new_page()
    errors = []
    page.on('pageerror', errors.append)
    page.goto(path.as_uri())
    yield page
    page.close()
    assert errors == []


def get_runs(page, table: int = 0) -> str:
    """Those that are shown, from top to bottom."""
    return ' '.join(page.locator('main table').nth(table).locator('tbody th:visible').all_inner_texts())


class TestSort:
    ORIGINAL = 'run1 run2 run10 run3'

    @pytest.mark.parametrize(
        'name, first, second',
        [
            ('directory', 'run1 run2 run3 run10', 'run10 run3 run2 run1'),
            ('started', 'run2 run10 run1 run3', 'run1 run10 run2 run3'),
            # Not by its text. Equal ones stay as they were
            ('duration', 'run10 run1 run3 run2', 'run2 run1 run3 run10'),
            # The best ones first, and those without a value always last
            ('cc', 'run10 run1 run3 run2', 'run3 run1 run10 run2'),
            ('message', 'run10 run2 run1 run3', 'run2 run10 run1 run3'),
        ],
    )
    def test_clicks(self, page, name, first, second):
        header = page.locator(f'th[data-name={name}]').first
        for expected in (first, second, self.ORIGINAL):
            header.click()
            assert get_runs(page) == expected

    def test_keyboard(self, page):
        """Each table is sorted on its own, and by one column."""
        page.locator('th[data-name=cc]').click()
        title = page.get_by_role('button', name='Run', exact=True).nth(1)
        for key in ('Enter', 'Space'):
            title.press(key)
        assert get_runs(page, 1) == 'run2 run1'
        assert get_runs(page) == 'run10 run1 run3 run2'
        page.locator('th[data-name=message]').click()
        assert page.locator('table').first.locator('[aria-sort]').all_inner_texts() == ['Message']


class TestMenu:
    EVERY = 'run1 run2 run10 run3'

    @staticmethod
    def pick(page, name: str, *entries: str):
        """Open the menu of a column, and click on some of its entries."""
        page.locator(f'th[data-name={name}]').first.click(button='right')
        for entry in entries:
            page.locator('.menu').get_by_text(entry, exact=True).click()

    @staticmethod
    def get_columns(page) -> str:
        return ' '.join(page.locator('table').first.locator('thead th:visible').all_inner_texts())

    def test_sort(self, page):
        self.pick(page, 'duration', 'Sort', 'Descending')
        assert get_runs(page) == 'run2 run1 run3 run10'
        self.pick(page, 'duration', 'Sort', 'Original order')
        assert get_runs(page) == self.EVERY

    def test_keyboard(self, page):
        button = page.get_by_role('button', name='Options of CC')
        button.press('Enter')
        for key in ('ArrowRight', 'ArrowDown', 'Enter'):
            page.keyboard.press(key)
        assert get_runs(page) == 'run10 run1 run3 run2'
        button.press('Enter')
        for key in ('ArrowRight', 'ArrowLeft', 'Escape'):
            assert page.locator('.menu').count() > 0
            page.keyboard.press(key)
        assert page.locator('.menu').count() == 0
        assert button.evaluate('button => button === document.activeElement')

    def test_choice(self, page):
        """Only in its own table, and together with the filter."""
        self.pick(page, 'message', 'Values', 'All', '(empty)', 'a')
        assert (get_runs(page), get_runs(page, 1)) == ('run1 run10 run3', 'run1 run2')
        assert page.get_by_text('3 of 4 rows').is_visible()
        page.get_by_text('2 failed').click()
        assert get_runs(page) == 'run10'

    @pytest.mark.parametrize(
        'name, values, expected',
        [
            ('cc', {'From': '0.5'}, 'run1 run10'),
            ('cc', {'From': '0.2', 'To': '0.5'}, 'run1 run3'),
            # Of three values. The best ones are the highest
            ('cc', {'Percent': '34'}, 'run1 run10'),
            # As in the cells, or in seconds
            ('duration', {'To': '1 min 30 s'}, 'run1 run10 run3'),
            ('duration', {'From': '91'}, 'run2'),
            # Equal ones are in or out together
            ('duration', {'Percent': '50%'}, 'run1 run2 run3'),
            # Nothing is limited by what isn't a number
            ('cc', {'From': 'x'}, EVERY),
        ],
    )
    def test_range(self, page, name, values, expected):
        self.pick(page, name, 'Values')
        for label, text in values.items():
            page.get_by_label(label, exact=True).fill(text)
        assert get_runs(page) == expected
        page.get_by_text('Clear').last.click()
        assert get_runs(page) == self.EVERY

    def test_range_of_times(self, page):
        """A part of a time is all that starts with it."""
        text = page.locator('tbody tr').nth(2).locator('td').first.inner_text()
        self.pick(page, 'started', 'Values')
        page.get_by_label('From', exact=True).fill(text[:16])
        page.get_by_label('To', exact=True).fill(text[:16])
        assert get_runs(page) == 'run10'
        page.get_by_label('Include missing').check()
        assert get_runs(page) == 'run10 run3'

    def test_columns(self, page):
        """Frozen ones are beside the names of the runs, and everything comes back."""
        self.pick(page, 'cc', 'Freeze')
        self.pick(page, 'message', 'Freeze')
        self.pick(page, 'started', 'Hide')
        assert self.get_columns(page) == 'Run CC Message Duration Status'
        assert page.locator('tbody tr').nth(1).locator('td:visible').all_inner_texts()[:2] == ['', 'b <script>']
        self.pick(page, 'cc', 'Freeze')
        assert self.get_columns(page) == 'Run Message Duration CC Status'
        page.get_by_role('button', name='Columns').click()
        page.locator('.menu').get_by_text('Reset columns').click()
        page.keyboard.press('Escape')  # it stays open, to pick several
        assert self.get_columns(page) == 'Run Message Started Duration CC Status'
        self.pick(page, 'message', 'Values', 'a')
        page.get_by_text('Reset', exact=True).click()
        assert self.get_columns(page) == 'Run Started Duration CC Message Status'
        assert get_runs(page) == self.EVERY


@pytest.mark.parametrize('message, expected', [('Broken', ['Run', 'A', 'Message']), (None, ['Run', 'A'])])
def test_first_columns(browser, tmp_path, message, expected):
    """Only the most important ones, and messages if there are any."""
    columns = [Column('directory', 'Run', is_key=True), Column('a', 'A', is_key=True), Column('b', 'B')]
    row = {'directory': tmp_path, 'a': 1, 'b': 2, 'message': message}
    table = ReportTable('Job', 'runs', [*columns, Column('message', 'Message')], [row])
    page = browser.new_page()
    page.set_content(make_html(Report([table])))
    assert page.locator('thead th:visible').all_inner_texts() == expected
    page.close()


def test_filter(page):
    """By status and by words, in all tables, and together with sorting."""
    buttons = page.locator('.pick')
    assert buttons.all_inner_texts() == ['1 completed', '2 failed', '1 other']
    page.get_by_text('2 failed').click()
    assert (get_runs(page), get_runs(page, 1)) == ('run2 run10', 'run2')
    page.locator('th[data-name=duration]').click()
    assert get_runs(page) == 'run10 run2'
    page.get_by_text('1 other').click()
    assert get_runs(page) == 'run10 run3 run2'

    # All words have to be there, in any column, and spaces before numbers don't matter
    page.get_by_role('textbox').fill('RUN  min30')
    assert get_runs(page) == 'run3'
    assert page.get_by_role('status').inner_text() == '1 of 4 runs'
    page.get_by_text('Clear').click()
    assert get_runs(page) == 'run10 run1 run3 run2'
    assert page.get_by_role('status').inner_text() == ''
    assert page.locator('.pick[aria-pressed=true], .clear:visible').count() == 0


def test_filter_patterns(page):
    every = 'run1 run2 run10 run3'
    expected = {
        'run[13]': 'run1 run10 run3',
        '"run[!2]"': 'run1 run3',
        # Within one cell
        'r?n1*0': 'run10',
        'run*script': '',
        '"run1"': 'run1',
        '!run1': 'run2 run3',
        '!"run1" !script': 'run10 run3',
        # What is special in a regular expression isn't here
        'u.1': '',
        '0.25': 'run3',
        # Not complete yet, or impossible
        '"b <scr': 'run2',
        'run[': every,
        '!': every,
        'run[3-1]': '',
    }
    found = {}
    for text in expected:
        page.get_by_role('textbox').fill(text)
        found[text] = get_runs(page)
    assert found == expected
