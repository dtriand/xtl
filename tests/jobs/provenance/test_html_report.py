from datetime import datetime
from html import escape
from html.parser import HTMLParser
from pathlib import Path
import re

import pytest

from xtl import __version__
from xtl.assets import ASSETS
from xtl.jobs.provenance import Column, Report
from xtl.jobs.provenance.html_report import _FONTS, _MAX_PROBLEMS, _MAX_TEXT, make_html
from xtl.jobs.provenance.reports import Problem, ReportTable

DOT = '<span class="dot">·</span>'
"""Between the parts of the summary"""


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
        assert '<th scope="col" data-name="r" class="number">' in text

    def test_status(self, report):
        """A square with the word as its tooltip, and its picture once for each theme."""
        report.tables[0].rows[0]['status'] = 'other'
        text = make_html(report)
        assert '<span class="icon square-failed" title="failed"><span class="hidden">failed</span></span>' in text
        assert '<td class="status">other</td>' in text
        assert len(re.findall(r'\.square-failed \{.*url\(data:image/png;', text)) == 2

    def test_best_values(self, report):
        """Three of them, where equal ones count as one, and only if they differ."""
        columns = [Column('directory'), Column('a', better='higher'), Column('b', better='lower'), Column('c')]
        columns.append(Column('same', better='lower'))
        values = [(5, 5, 5), (4, 4, 4), (4, 4, 4), (None, None, None), (2, 2, 2), (1, 1, 1)]
        rows = [{'directory': Path(str(i)), 'a': a, 'b': b, 'c': c, 'same': 1} for i, (a, b, c) in enumerate(values)]
        text = make_html(Report([ReportTable('Job', 'runs', columns, rows)]))
        assert re.findall(r'<td class="number(?: best(\d))?">', text) == [
            *['1', '', '', ''],
            *['2', '3', '', ''] * 2,
            *['', '', '', ''],
            *['3', '2', '', ''],
            *['', '1', '', ''],
        ]

    @pytest.mark.parametrize(
        'names, width',
        [
            ([], 32),
            (['a', 'b'], 32),
            # Up to the first character that is different
            (['x' * 40 + '1', 'y', 'x' * 40 + '2'], 41),
            (['x' * 40, 'x' * 40], 32),
            (['x' * 70 + '1', 'x' * 70 + '2'], 60),
        ],
    )
    def test_width_of_names(self, names, width):
        rows = [{'directory': Path('/runs', name)} for name in names]
        text = make_html(Report([ReportTable('Job', 'runs', [Column('directory')], rows)]))
        assert re.findall(r'<table style="--width: (\d+)ch">', text) == [str(width)]
        # The whole name is there, also if not all of it can be seen
        assert re.findall(r'<span class="long">(.+?)</span>', text) == names

    def test_long_text(self, report):
        css = (ASSETS / 'web' / 'report.css').read_text(encoding='utf-8')
        assert f'--width: {_MAX_TEXT}ch;' in css
        for row, length in zip(report.tables[0].rows, (_MAX_TEXT, _MAX_TEXT + 1)):
            row['message'] = 'x' * length
        text = make_html(report)
        assert f'<td>{"x" * _MAX_TEXT}</td>' in text
        long = 'x' * (_MAX_TEXT + 1)
        assert f'<td><span class="long" title="{long}">{long}</span></td>' in text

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
        assert page.texts == [evil, evil, f'{evil} ({evil})', evil, evil, evil, evil]
        assert {'class': 'path', 'title': str(run)} in page.attributes
        assert f'<h3>{escape(evil)}</h3>' in text
        assert {'scope': 'row', 'class': 'run path', 'title': str(run)} in page.attributes
        assert {'class': 'scroll', 'role': 'region', 'aria-label': evil, 'tabindex': '0'} in page.attributes
        base, job = escape(str(run.parent)), escape(evil)
        assert f'<title>1 run in {base}</title>' in text
        assert f'</span>{job}</h1>' in text
        assert f'<p><strong>{job}, {job}2</strong> {DOT} 1 run {DOT} <span class="path">{base}</span></p>' in text
        assert f'<h2>{job} <span class="job">{job}</span></h2>' in text

    def test_problems(self, report, tmp_path):
        """Each message is there once, with its directories. Only the first few of them aren't folded."""
        many = [Problem(tmp_path / f'run{i}', 'Broken') for i in range(_MAX_PROBLEMS + 2)]
        # Paths in the directory of the runs are short, but not that of the directory itself
        others = [Problem(tmp_path, 'Empty'), Problem(Path('/other'), 'Gone')]
        report.problems = [many[0], *others, *many[1:]]
        text = make_html(report)
        problems, runs = text.split('<h2>')[1:]
        assert (problems.split('<')[0], runs.split('<')[0]) == ('problems', 'runs')
        assert re.findall('<h3>(.+)</h3>', problems) == [
            f'Broken <span class="dim">{len(many)} directories</span>',
            'Empty',
            'Gone',
        ]
        names = [f'run{i}' for i in range(len(many))]
        assert re.findall('<li .+>(.+)</li>', problems) == [*names, str(tmp_path), str(Path('/other'))]
        assert f'<li class="path" title="{tmp_path / "run0"}">run0</li>' in problems
        shown, folded = problems.split('<details>')
        assert shown.count('<li') == _MAX_PROBLEMS
        assert '</span>2 more</summary>' in folded
        assert '<details open>\n<summary><h2>problems' in text

    def test_few_problems(self, report):
        report.problems = [Problem(Path(f'run{i}'), 'Broken') for i in range(_MAX_PROBLEMS)]
        assert '<details>' not in make_html(report)
        report.problems = []
        assert 'details' not in Page(make_html(report)).tags

    def test_icons(self, report):
        """Each icon that the page uses has a picture for both themes."""
        report.problems = [Problem(Path('run'), 'Broken')] * (_MAX_PROBLEMS + 1)
        text = make_html(report)
        names = re.findall(r'class="icon ([\w-]+)"', text)
        assert names == ['xtl', 'arrow', 'arrow', 'square-completed', 'square-failed', 'heart']
        for name in names:
            assert len(re.findall(rf'\.{name} \{{.*url\(data:image/png;', text)) == 2

    def test_footer(self, report):
        footer = make_html(report).split('<footer')[1]
        # The character is there for copying
        assert 'aria-label="love"><span class="hidden">♥</span></span>' in footer
        assert f'<a href="https://github.com/dtriand/xtl">xtl</a> ({escape(str(__version__))})\n' in footer

    def test_needs_no_other_files(self, report):
        """Links are fine, as nothing is loaded from them."""
        text = make_html(report)
        assert not re.search(r'\bsrc=|(?<!<a )\bhref=|@import|url\((?!data:)', text)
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
        # The width is set where it's needed
        assert set(re.findall(r'var\((.+?)\)', css)) - {'--width'} == set(light)

    def test_several_tables(self, report):
        """The job is only above the tables if there are several."""
        report.tables.append(ReportTable('Job', 'sweeps', [], []))
        text = make_html(report)
        assert f'<strong>Job</strong> {DOT} 2 runs' in text
        assert re.findall('<h2>(.+)</h2>', text) == ['runs', 'sweeps']

        report.tables.append(ReportTable('Other', 'runs', [], []))
        text = make_html(report)
        assert f'<strong>Job, Other</strong> {DOT} 2 runs' in text
        assert re.findall('<h2>(.+)</h2>', text) == [
            f'{name} <span class="job">{job}</span>'
            for name, job in (('runs', 'Job'), ('sweeps', 'Job'), ('runs', 'Other'))
        ]
        assert Page(text).tags.count('table') == 3

    def test_without_runs(self):
        text = make_html(Report())
        assert '<title>0 runs</title>' in text
        assert '</span>Run report</h1>' in text
        assert '<p>0 runs</p>' in text
        assert not {'table', 'details'} & set(Page(text).tags)
