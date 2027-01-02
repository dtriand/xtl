from datetime import datetime
from html import escape
from html.parser import HTMLParser
from pathlib import Path
import re

import pytest

from xtl.assets import ASSETS
from xtl.jobs.provenance import Column, Report
from xtl.jobs.provenance.html_report import _FONTS, make_html
from xtl.jobs.provenance.reports import Problem, ReportTable


class Page(HTMLParser):
    """The tags of a page with their attributes, and the text of its cells and of the items in its lists."""

    def __init__(self, text: str):
        super().__init__()
        self.tags: list[str] = []
        self.attributes: list[dict[str, str | None]] = []
        self.texts: list[str] = []
        self._is_inside = False
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attributes.append(dict(attrs))
        if tag in ('td', 'th', 'li'):
            self.texts.append('')
            self._is_inside = True

    def handle_endtag(self, tag):
        if tag in ('td', 'th', 'li'):
            self._is_inside = False

    def handle_data(self, data):
        if self._is_inside:
            self.texts[-1] += data


@pytest.fixture
def report(tmp_path) -> Report:
    columns = [
        Column('directory', 'Run'),
        Column('status', 'Status'),
        Column('started', 'Started'),
        Column('r', 'R', unit='%', format='.1f'),
        Column('message', 'Message'),
    ]
    values = [
        ('a', 'completed', datetime(2026, 1, 31), 1.0, None),
        ('b/c', 'failed', None, None, 'An error'),
    ]
    names = ('status', 'started', 'r', 'message')
    rows = [{'directory': tmp_path / directory, **dict(zip(names, others))} for directory, *others in values]
    return Report([ReportTable('Job', 'runs', columns, rows)])


class TestMakeHtml:
    def test_cells(self, report, tmp_path):
        text = make_html(report)
        assert Page(text).texts == [
            *['Run', 'Status', 'Started', 'R (%)', 'Message'],
            # Relative to the directory in the title
            *['a', 'completed', '2026-01-31 00:00:00', '1.0', ''],
            *[str(Path('b/c')), 'failed', '', '', 'An error'],
        ]
        assert f'<title>2 runs in {tmp_path}</title>' in text
        assert '<td class="number">1.0</td>' in text
        assert '<td class="time">2026' in text
        assert '<span class="status failed">' in text

    def test_text_is_escaped(self, tmp_path):
        """Any text can have HTML in it, and the quotes that end an attribute."""
        # Without a slash, since it's also in the paths
        evil = '"><script>\'&amp; $title'
        run = tmp_path / evil / evil
        columns = [Column('directory', evil), Column('status', evil, unit=evil), Column('message', evil)]
        row = {'directory': run, 'status': evil, 'message': evil}
        table = ReportTable(evil, evil, columns, [row], evil)
        # The job is only above the tables if there are several
        other = ReportTable(f'{evil}2', evil, [], [], evil)
        text = make_html(Report([table, other], [Problem(run, evil)]))
        page = Page(text)
        assert 'script' not in page.tags
        assert page.texts == [f'{run}: {evil}', evil, f'{evil} ({evil})', evil, evil, evil, evil]
        assert {'scope': 'row', 'class': 'path', 'title': str(run)} in page.attributes
        assert {'class': f'status {evil}'} in page.attributes
        base, job = escape(str(run.parent)), escape(evil)
        assert f'<title>1 run in {base}</title>' in text
        assert f'<h1>{job}</h1>' in text
        assert f'<p><strong>{job}, {job}2</strong> · 1 run · <span class="path">{base}</span></p>' in text
        assert f'<h2>{job} <span class="job">{job}</span></h2>' in text

    def test_needs_no_other_files(self, report):
        text = make_html(report)
        assert not re.search(r'\b(src|href)=|@import|url\((?!data:)', text)
        assert text.count('url(data:font/woff2;') == len(_FONTS)

    def test_fonts(self):
        """Each font is there under the name that the styles use, and they use no others."""
        css = (ASSETS / 'web' / 'report.css').read_text(encoding='utf-8')
        assert set(re.findall(r"font-family: '(.+?)'", css)) == {family for family, _, _ in _FONTS}
        assert set(re.findall(r'font-weight: (\d+)', css)) == {str(weight) for _, weight, _ in _FONTS}

    def test_colors(self):
        """Each color that is used has a value, also in the dark."""
        css = (ASSETS / 'web' / 'report.css').read_text(encoding='utf-8')
        light, dark = (re.findall(r'(--\w+):', block) for block in re.findall(r':root \{(.+?)\}', css, re.DOTALL))
        assert light == dark
        assert set(re.findall(r'var\((.+?)\)', css)) == set(light)

    def test_several_tables(self, report):
        """The job is only above the tables if there are several."""
        report.tables.append(ReportTable('Job', 'sweeps', [], []))
        text = make_html(report)
        assert '<strong>Job</strong> · 2 runs' in text
        assert re.findall('<h2>(.+)</h2>', text) == ['runs', 'sweeps']

        report.tables.append(ReportTable('Other', 'runs', [], []))
        text = make_html(report)
        assert '<strong>Job, Other</strong> · 2 runs' in text
        assert re.findall('<h2>(.+)</h2>', text) == [
            f'{name} <span class="job">{job}</span>'
            for name, job in (('runs', 'Job'), ('sweeps', 'Job'), ('runs', 'Other'))
        ]
        assert Page(text).tags.count('table') == 3

    def test_without_runs(self):
        text = make_html(Report())
        assert '<title>0 runs</title>' in text
        assert '<h1>Run report</h1>' in text
        assert '<p>0 runs</p>' in text
        assert not {'table', 'details'} & set(Page(text).tags)
