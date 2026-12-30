import pytest
from rich.console import Console
from rich.style import Style
from rich.text import Text

from tests.cli.admin.logs.conftest import TIME, styles
from xtl.cli.admin.logs._helpers.formatting import LEVEL_STYLES, Part, format_entry
from xtl.shared.cli.log_files import Level, LogFile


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
