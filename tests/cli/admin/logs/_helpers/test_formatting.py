import pytest
from rich.console import Console
from rich.style import Style
from rich.text import Text

from tests.cli.admin.logs.conftest import STARTED, TIME, styles, write
from xtl.cli.admin.logs._helpers.formatting import LEVEL_STYLES, Part, format_command, format_entry, format_header
from xtl.shared.cli import Caller
from xtl.shared.cli.log_files import Level, LogFile
from xtl.shared.cli.logging import CommandLog


class TestFormatCommand:
    def test_colors(self):
        text = format_command(write('xtl.test fit a.dat -b --no-x=c -5 a-b'))
        assert text.plain == 'xtl.test fit a.dat -b --no-x=c -5 a-b'
        assert styles(text) == {'xtl.test fit': 'bold magenta', '-b': 'bold green', '--no-x': 'bold cyan'}

    def test_quotes(self):
        with CommandLog(Caller('xtl.test'), ['a --b -c', '--d'], STARTED) as log:
            pass
        assert styles(format_command(LogFile(log.path))) == {'xtl.test': 'bold magenta', '--d': 'bold cyan'}

    def test_header(self):
        with CommandLog(Caller('xtl.test', ('fit',)), ['fit', 'a\n\nb', '--c'], STARTED) as log:
            pass
        log = LogFile(log.path)
        lines = format_header(log)
        assert [line.plain for line in lines] == log.lines[: log.header_size]
        assert styles(lines[0]) == {'$ ': 'bold magenta', 'xtl.test fit': 'bold magenta'}
        assert styles(lines[1]) == {'>': 'bold magenta'}
        assert styles(lines[2]) == {'> ': 'bold magenta', '--c': 'bold cyan'}
        assert {str(line.style) for line in lines[3:]} == {'dim'}


class TestFormatEntry:
    IN_COMMAND = f'{TIME}00,123 {{:8}} [AsyncPool#Xa3f9.Outer|1.Pool#Yb.Fit|2] a'
    IN_JOB = '[2026-01-31 15:45:00] {} AsyncPool#Xa3f9.Outer|1.Pool#Yb.Fit|2: a'

    @staticmethod
    def format(tmp_path, line: str, *hide: Part) -> list[Text]:
        path = tmp_path / 'a.log'
        path.write_text(line, encoding='utf-8')
        (entry,) = LogFile(path).entries
        return format_entry(entry, line.split('\n'), hide)

    @pytest.mark.parametrize('line', [IN_COMMAND, IN_JOB])
    @pytest.mark.parametrize(
        'level, color',
        [
            ('DEBUG', 'green'),
            ('INFO', 'blue'),
            ('WARNING', 'yellow'),
            ('ERROR', 'bold red'),
            ('CRITICAL', 'bold reverse red'),
        ],
    )
    def test_colors(self, tmp_path, line, level, color):
        """The pools and the level are in color, or the message instead of the level."""
        (text,) = self.format(tmp_path, line.format(level))
        assert text.plain == line.format(level)
        found = styles(text)
        assert found.pop(f'{level:8}' if line is self.IN_COMMAND else level) == color
        assert found.pop('AsyncPool#Xa3f9') == found.pop('Pool#Yb') == 'magenta'
        assert set(found.values()) == {'dim'} and 'a' not in found

        (text,) = self.format(tmp_path, line.format(level), Part.LEVEL)
        assert level not in text.plain and styles(text)['a'] == color

    @pytest.mark.parametrize('level', Level)
    def test_colors_of_live_displays(self, level):
        assert Style.parse(LEVEL_STYLES[level]) == Console().get_style(f'logging.level.{level.value}')

    @pytest.mark.parametrize(
        'hide, expected',
        [
            ([Part.DATE], '[15:45:00] INFO AsyncPool#Xa3f9.Outer|1.Pool#Yb.Fit|2: a'),
            ([Part.TIME, Part.POOL], 'INFO Outer|1>Fit|2: a'),
            ([Part.TIME, Part.JOB], 'INFO AsyncPool#Xa3f9.Pool#Yb: a'),
            ([Part.TIME, Part.JOB, Part.POOL], 'INFO a'),
        ],
    )
    def test_hide_in_job_log(self, tmp_path, hide, expected):
        assert self.format(tmp_path, self.IN_JOB.format('INFO'), *hide)[0].plain == expected

    def test_message_of_a_pool(self, tmp_path):
        line = '[2026-01-31 15:45:00] INFO AsyncPool#Xa3f9: a'
        assert self.format(tmp_path, line, Part.TIME, Part.POOL)[0].plain == 'INFO AsyncPool: a'

    def test_known_problem(self, tmp_path):
        """Without a level that could be in color, all of it is."""
        lines = self.format(tmp_path, 'Missing dependencies:\n- a')
        assert [styles(line) for line in lines] == [{'Missing dependencies:': 'bold red'}, {'- a': 'bold red'}]

    def test_other_lines(self, tmp_path):
        lines = self.format(tmp_path, self.IN_JOB.format('INFO') + '\nb', Part.LEVEL)
        assert styles(lines[1]) == {'b': 'blue'}
        assert styles(self.format(tmp_path, self.IN_JOB.format('INFO') + '\nb')[1]) == {}

    def test_printed(self, tmp_path):
        assert styles(self.format(tmp_path, 'a')[0]) == {}
        assert styles(self.format(tmp_path, 'Error: a')[0]) == {'Error:': 'bold red'}
        assert styles(self.format(tmp_path, 'Warning: a', Part.LEVEL)[0]) == {'Warning: a': 'yellow'}
