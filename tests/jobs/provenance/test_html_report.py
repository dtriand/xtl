from html import escape
from html.parser import HTMLParser
from pathlib import Path
import re

import pytest

from xtl.jobs.provenance import Column, Report
from xtl.jobs.provenance.html_report import make_html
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
        Column('r', 'R', unit='%', format='.1f'),
        Column('message', 'Message'),
    ]
    values = [('a', 'completed', 1.0, None), ('b/c', 'failed', None, 'An error')]
    rows = [{'directory': tmp_path / name, 'status': s, 'r': r, 'message': m} for name, s, r, m in values]
    return Report([ReportTable('Job', 'runs', columns, rows)])


class TestMakeHtml:
    def test_cells(self, report, tmp_path):
        text = make_html(report)
        assert Page(text).texts == [
            *['Run', 'Status', 'R (%)', 'Message'],
            # Relative to the directory in the title
            *['a', 'completed', '1.0', ''],
            *[str(Path('b/c')), 'failed', '', 'An error'],
        ]
        assert f'<title>2 runs in {tmp_path}</title>' in text
        assert '<td class="number">1.0</td>' in text
        assert '<span class="status failed">' in text

    def test_text_is_escaped(self, tmp_path):
        """Any text can have HTML in it, and the quotes that end an attribute."""
        # Without a slash, since it's also in the paths
        evil = '"><script>\'&amp; $title'
        run = tmp_path / evil / evil
        columns = [Column('directory', evil), Column('status', evil, unit=evil), Column('message', evil)]
        row = {'directory': run, 'status': evil, 'message': evil}
        table = ReportTable(evil, evil, columns, [row])
        text = make_html(Report([table], [Problem(run, evil)]))
        page = Page(text)
        assert 'script' not in page.tags
        assert page.texts == [f'{run}: {evil}', evil, f'{evil} ({evil})', evil, evil, evil, evil]
        assert {'scope': 'row', 'title': str(run)} in page.attributes
        assert {'class': f'status {evil}'} in page.attributes
        # The title of the page, its heading, and that of the table
        assert text.count(f'1 run in {escape(str(run.parent))}<') == 2
        assert f'<h2>{escape(evil)}: {escape(evil)}</h2>' in text

    def test_needs_no_other_files(self, report):
        assert not re.search(r'\b(src|href)=|@import|url\(|https?://', make_html(report))

    def test_several_tables(self, report):
        report.tables *= 2
        assert Page(make_html(report)).tags.count('table') == 2

    def test_without_runs(self):
        text = make_html(Report())
        assert '<title>0 runs</title>' in text
        assert not {'table', 'details'} & set(Page(text).tags)
