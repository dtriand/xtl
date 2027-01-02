from datetime import datetime
from html import escape, unescape
from html.parser import HTMLParser
import json
from pathlib import Path
import re

import pytest

from xtl import __version__
from xtl.assets import ASSETS
from xtl.jobs.provenance import Column, Report
from xtl.jobs.provenance.html_report import _FONTS, _MAX_COMMAND, _MAX_PROBLEMS, _MAX_TEXT, _MAX_VALUES, make_html
from xtl.jobs.provenance.reports import Problem, ReportTable
from xtl_core.system.process import join_command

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
    # Not the command that runs the tests
    return Report([ReportTable('Job', 'runs', columns, rows)], origin={'command': ['xtl.jobs', 'summarize']})


class TestMakeHtml:
    def test_cells(self, report, tmp_path):
        text = make_html(report)
        assert Page(text.split('<h2>setup')[0]).texts == [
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
        columns = [
            Column('directory', evil, description=evil),
            Column('status', evil, unit=evil),
            Column('message', evil),
        ]
        row = {'directory': run, 'status': evil, 'message': evil}
        table = ReportTable(evil, evil, columns, [row], evil)
        # The job is only above the tables if there are several
        other = ReportTable(f'{evil}2', evil, [], [], evil)
        text = make_html(Report([table, other], [Problem(run, evil)]))
        page = Page(text.split('<h2>setup')[0])
        assert 'script' not in page.tags
        assert page.texts == [evil, evil, f'{evil} ({evil})', evil, evil, evil, evil]
        assert {'class': 'path', 'title': str(run)} in page.attributes
        assert {'scope': 'col', 'data-name': 'directory', 'title': evil, 'class': 'run'} in page.attributes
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
        problems, runs, _ = text.split('<h2>')[1:]
        assert (problems.split('<')[0], runs.split('<')[0]) == ('problems', 'runs')
        assert re.findall('<h3>(.+)</h3>', problems) == [
            f'Broken <span class="dim">{len(many)} directories</span>',
            'Empty',
            'Gone',
        ]
        names = [f'run{i}' for i in range(len(many))]
        assert re.findall('<span class="path".+>(.+)</span></li>', problems) == [
            *names,
            str(tmp_path),
            str(Path('/other')),
        ]
        assert f'<li><span class="path" title="{tmp_path / "run0"}">run0</span></li>' in problems
        # The switch is after the whole list
        broken = problems.split('</ul>')[0]
        assert re.findall('<li(?: class="(.+?)")?>', broken) == [*[''] * _MAX_PROBLEMS, 'rest', 'rest', 'more']
        assert '<span class="closed">2 more</span>' in broken
        assert '<details open>\n<summary><h2>problems' in text

    def test_few_problems(self, report):
        report.problems = [Problem(Path(f'run{i}'), 'Broken') for i in range(_MAX_PROBLEMS)]
        assert '<details>' not in make_html(report).split('<h2>')[1]
        report.problems = []
        assert '<h2>problems' not in make_html(report)

    def test_icons(self, report):
        """Each icon that the page uses has a picture for both themes."""
        report.problems = [Problem(Path('run'), 'Broken')] * (_MAX_PROBLEMS + 1)
        text = make_html(report)
        names = re.findall(r'class="icon ([\w-]+)"', text)
        assert names == ['xtl', 'arrow', 'arrow', 'square-completed', 'square-failed', 'arrow', 'heart']
        for name in names:
            assert len(re.findall(rf'\.{name} \{{.*url\(data:image/png;', text)) == 2

    def test_footer(self, report):
        footer = make_html(report).split('<footer')[1]
        # The character is there for copying
        assert 'aria-label="love"><span class="hidden">♥</span></span>' in footer
        assert f'<a href="https://github.com/dtriand/xtl">xtl</a> ({escape(str(__version__))})\n' in footer

    def test_data(self, report):
        """The same as in a JSON file, and no text can end the script that it's in."""
        report.tables[0].rows[1]['message'] = '</script><!-- <script> é'
        data = make_html(report).split('<script type="application/json" id="data">')[1].split('</script>')[0]
        assert '<' not in data
        assert json.loads(data) == report.to_dict()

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
        # Some are set where they are needed, and the arrow comes with the icons
        others = {'--width', '--frame', '--status', '--arrow'}
        assert set(re.findall(r'var\((.+?)\)', css)) - others == set(light)

    def test_several_tables(self, report):
        """The job is only above the tables if there are several."""
        report.tables.append(ReportTable('Job', 'sweeps', [], []))
        text = make_html(report)
        assert f'<strong>Job</strong> {DOT} 2 runs' in text
        assert re.findall('<section>\n<h2>(.+)</h2>', text) == ['runs', 'sweeps']

        report.tables.append(ReportTable('Other', 'runs', [], []))
        text = make_html(report)
        assert f'<strong>Job, Other</strong> {DOT} 2 runs' in text
        assert re.findall('<section>\n<h2>(.+)</h2>', text) == [
            f'{name} <span class="job">{job}</span>'
            for name, job in (('runs', 'Job'), ('sweeps', 'Job'), ('runs', 'Other'))
        ]
        assert Page(text).tags.count('table') == 3

    def test_without_runs(self):
        text = make_html(Report())
        assert '<title>0 runs</title>' in text
        assert '</span>Run report</h1>' in text
        assert '<p>0 runs</p>' in text
        assert 'table' not in Page(text).tags


class TestSetup:
    """The section about how the report and its runs were started."""

    @staticmethod
    def read(text: str) -> dict[str, list[str]]:
        """The values by their labels, without tags."""
        setup = text.split('<h2>setup')[1].split('</dl>')[0].replace('<div class="places">', ' | ')
        return {
            label: [unescape(re.sub('<.+?>', '', item)) for item in re.findall('<li.*?>(.+?)</li>', values)]
            for label, values in re.findall('<dt>(.+?)</dt>\n(.+?)</dd>', setup, re.DOTALL)
        }

    def test_values(self, report, tmp_path):
        report.origin = {'command': ['xtl.jobs', 'summarize'], 'cwd': '/data', 'host': 'pc<3', 'user': 'anna'}
        first, second = (row['directory'] for row in report.tables[0].rows)
        report.environments = {
            first: {'command': ('xtl.copy', 'a b'), 'cwd': '/data', 'host': 'node01', 'platform': 'Linux'},
            second: {'host': 'node02', 'platform': 'Linux', 'python': '3.11.1'},
        }
        text = make_html(report)
        assert self.read(text) == {
            'Report': ['xtl.jobs summarize | in /data by anna on pc<3'],
            'Runs': ['2026-01-31 00:00'],
            'Command': [
                f'{join_command(["xtl.copy", "a b"])} 1 run | in /data on node01',
                'no command 1 run | on node02',
            ],
            'System': ['Linux'],
            # Not all runs have one
            'Python': ['3.11.1 1 run'],
        }
        # Folded, and below the tables
        assert '<details>\n<summary><h2>setup' in text
        assert text.index('</table>') < text.index('<h2>setup') < text.index('</main>')

    def test_nothing_known(self):
        """A notebook has no command, and there may be no user or directory."""
        report = Report(origin=dict.fromkeys(['command', 'cwd', 'host', 'user']) | {'host': 'pc3'})
        assert self.read(make_html(report)) == {'Report': ['no command | on pc3']}

    def test_many_values(self):
        """Those after the first few are hidden, in a list and in the line below a command."""
        rows = [{'directory': Path(f'{i}')} for i in range(_MAX_VALUES + 2)]
        environments = {row['directory']: {'host': f'node{i}', 'python': f'3.{i}'} for i, row in enumerate(rows)}
        text = make_html(Report([ReportTable('Job', 'runs', [], rows)], environments=environments))
        versions = text.split('<dt>Python</dt>')[1].split('</dd>')[0]
        assert re.findall('<li(?: class="(.+?)")?>', versions) == [*[''] * _MAX_VALUES, 'rest', 'rest', 'more']
        hosts = text.split('<dt>Command</dt>')[1].split('</dd>')[0]
        assert '<span class="dim">on</span> node0, node1, node2<span class="rest">, node3, node4</span>' in hosts
        for part in (versions, hosts):
            assert '<span class="closed">2 more</span><span class="opened">less</span></summary></details>' in part

    def test_long_command(self):
        """All of it is there, but folded."""
        report = Report(origin={'command': ['run', *['file'] * _MAX_COMMAND]})
        command = ' '.join(report.origin['command'])
        start, rest = make_html(report).split('<dt>Report</dt>')[1].split('</summary>')[:2]
        start, rest = (re.sub('<.+?>', '', text) for text in (start, rest.split('</details>')[0]))
        assert start.split('\n')[-1].strip() == f'{command[:_MAX_COMMAND].rstrip()}… {_MAX_COMMAND} arguments'
        assert rest == command

    def test_notes(self):
        """A dot is between them, if there are several."""
        rows = [{'directory': Path('a')}, {'directory': Path('b')}]
        words = ('run', *['file'] * _MAX_COMMAND)
        text = make_html(Report([ReportTable('Job', 'runs', [], rows)], environments={Path('a'): {'command': words}}))
        assert f'<span class="dim note">{_MAX_COMMAND} arguments {DOT} 1 run</span></summary>' in text

    @pytest.mark.parametrize(
        'words, expected',
        [
            (['xtl.jobs', 'summarize', 'runs'], [('program', 'xtl.jobs'), ('command', 'summarize')]),
            # Neither a path nor the argument of another program is a command
            (['xtl.jobs', './runs'], [('program', 'xtl.jobs')]),
            (['run.py', 'runs'], [('program', 'run.py')]),
            (
                ['run.py', '-o', 'a', '--size=5', '-5', '-', '-.5'],
                [('program', 'run.py'), ('flag', '-o'), ('flag', '--size')],
            ),
        ],
    )
    def test_colors_of_a_command(self, words, expected):
        text = make_html(Report(origin={'command': words})).split('<dt>Report</dt>')[1].split('</li>')[0]
        assert re.findall('<span class="(program|command|flag)">(.+?)</span>', text) == expected
        assert re.sub('<.+?>', '', text).strip() == ' '.join(words)

    def test_value_in_quotes(self):
        text = unescape(make_html(Report(origin={'command': ['run.py', '--cell=78 90']})))
        assert re.search('<span class="flag">--cell</span>=["\']78 90["\']', text)

    @pytest.mark.parametrize(
        'end, expected',
        [
            (datetime(2026, 1, 31, 14, 2, 50), '2026-01-31 14:02'),
            (datetime(2026, 1, 31, 18, 40), '2026-01-31 14:02 to 18:40'),
            (datetime(2026, 2, 1, 1, 5), '2026-01-31 14:02 to 2026-02-01 01:05'),
        ],
    )
    def test_period(self, end, expected):
        start = datetime(2026, 1, 31, 14, 2)
        rows = [{'directory': Path('a'), 'started': start, 'duration': (end - start).total_seconds()}]
        assert self.read(make_html(Report([ReportTable('Job', 'runs', [], rows)])))['Runs'] == [expected]

    def test_text_is_escaped(self):
        evil = '"><script>\'&amp; $title'
        report = Report([ReportTable('Job', 'runs', [], [{'directory': Path('a')}])])
        report.origin = {'command': [evil], 'cwd': evil, 'host': evil, 'user': evil}
        names = ('cwd', 'host', 'user', 'platform', 'python', 'versions')
        report.environments = {Path('a'): dict.fromkeys(names, evil) | {'command': (evil,)}}
        text = make_html(report)
        # Only its own: that with the data, and the one that uses it
        assert Page(text).tags.count('script') == 2
        assert self.read(text)['Command'][0].endswith(f' | in {evil} by {evil} on {evil}')
        assert self.read(text)['System'] == [evil]
