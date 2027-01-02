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
    ]
    values = [
        ('run1', start + timedelta(hours=2), 90.0, 0.5, None),
        ('run2', start, 3600.0, None, 'b <script>'),
        ('run10', start + timedelta(hours=1), 5.0, float('inf'), 'a'),
        ('run3', None, 90.0, 0.25, None),
    ]
    names = [column.name for column in columns]
    rows = [dict(zip(names, (tmp_path / name, *others))) for name, *others in values]
    letters = ReportTable('Job', 'letters', [columns[0]], [{'directory': tmp_path / name} for name in 'ab'])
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
    return ' '.join(page.locator('main table').nth(table).locator('tbody th').all_inner_texts())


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
        title = page.get_by_role('button', name='Run').nth(1)
        for key in ('Enter', 'Space'):
            title.press(key)
        assert get_runs(page, 1) == 'b a'
        assert get_runs(page) == 'run10 run1 run3 run2'
        page.locator('th[data-name=message]').click()
        assert page.locator('table').first.locator('[aria-sort]').all_inner_texts() == ['Message']
