"""
Tests for the live display that is written over itself, on a made-up terminal that shows what would be on the screen.
"""

import io
import re

import pytest
from rich.console import Console
from rich.text import Text

from xtl.tui.live import SteadyLive

BEGIN, END = '\x1b[?2026h', '\x1b[?2026l'


class Terminal(io.StringIO):
    """
    Understands the few control codes that are used here. A line that is full keeps the cursor on its last character
    until more is written, as real terminals do.
    """

    def __init__(self, width: int = 20, height: int = 10):
        super().__init__()
        self.width, self.height = width, height
        self.scrolled: list[str] = []
        self.lines = [[' '] * width]
        self.row = self.column = 0
        self.erased = 0
        """How many lines were erased that had something"""
        self.updates: list[str] = []

    def isatty(self) -> bool:
        return True

    def write(self, text: str) -> int:
        if text:
            self.updates.append(text)
        for code, char in re.findall(r'(\x1b\[[?\d;]*[A-Za-z])|(.)', text, flags=re.DOTALL):
            if code:
                self._control(code)
            elif char == '\r':
                self.column = 0
            elif char == '\n':
                self._new_line()
            else:
                if self.column == self.width:
                    self._new_line()
                self.lines[self.row][self.column] = char
                self.column += 1
        return len(text)

    def _new_line(self) -> None:
        self.column = 0
        self.row += 1
        if self.row == len(self.lines):
            self.lines.append([' '] * self.width)
        if len(self.lines) > self.height:
            self.scrolled.append(''.join(self.lines.pop(0)).rstrip())
            self.row -= 1

    def _control(self, code: str) -> None:
        if match := re.fullmatch(r'\x1b\[(\d*)A', code):
            self.row = max(0, self.row - int(match[1] or 1))
        elif match := re.fullmatch(r'\x1b\[(\d*)K', code):
            line = self.lines[self.row]
            start = 0 if match[1] == '2' else min(self.column, self.width - 1)
            self.erased += start == 0 and any(char != ' ' for char in line)
            line[start:] = [' '] * (self.width - start)
        else:
            # Colors, the cursor, and the start and end of an update don't change what is there
            assert code.endswith('m') or code in (BEGIN, END, '\x1b[?25l', '\x1b[?25h'), repr(code)

    @property
    def screen(self) -> list[str]:
        lines = [''.join(line).rstrip() for line in self.lines]
        while lines and not lines[-1]:
            lines.pop()
        return lines


def start(terminal: Terminal, *lines: str) -> tuple[Console, SteadyLive]:
    console = Console(
        file=terminal, force_terminal=True, legacy_windows=False, width=terminal.width, height=terminal.height
    )
    live = SteadyLive(Text('\n'.join(lines)), console=console, auto_refresh=False, transient=True)
    live.start(refresh=True)
    return console, live


@pytest.mark.parametrize(
    'lines',
    [
        pytest.param(['ONE', 'TWO', 'THREE'], id='same height'),
        pytest.param(['1', '2', '3'], id='shorter lines'),
        pytest.param(['one', '#' * 20, 'three'], id='full line'),
        pytest.param(['one', 'two', 'three', 'four', 'five'], id='taller'),
        pytest.param(['one'], id='less tall'),
    ],
)
def test_written_over_itself(lines):
    terminal = Terminal()
    console, live = start(terminal, '=' * 20, '=' * 20, '=' * 20)
    for _ in range(2):
        live.update(Text('\n'.join(lines)), refresh=True)
        assert terminal.screen == lines
    # Never empty in between
    assert terminal.erased <= max(0, 3 - len(lines))
    live.update(Text('back\nagain'), refresh=True)
    assert terminal.screen == ['back', 'again']
    live.stop()
    assert terminal.screen == terminal.scrolled == []


def test_same_frame_is_not_written_again():
    terminal = Terminal()
    console, live = start(terminal, 'one', 'two')
    before = len(terminal.updates)
    live.refresh()
    live.update(Text('one\ntwo'), refresh=True)
    assert len(terminal.updates) == before
    live.stop()


def test_each_frame_is_one_update():
    terminal = Terminal()
    console, live = start(terminal, 'one', 'two')
    live.update(Text('three'), refresh=True)
    console.print('printed')
    for update in terminal.updates[-2:]:
        assert update.startswith(BEGIN) and update.endswith(END)
        assert update.count(BEGIN) == update.count(END) == 1
    live.stop()


def test_print_above_the_display():
    terminal = Terminal()
    console, live = start(terminal, '=' * 20, '=' * 20)
    console.print('short', style='red')
    assert terminal.screen == ['short', '=' * 20, '=' * 20]
    # The display got the color too, but not for long
    before = len(terminal.updates)
    live.refresh()
    assert len(terminal.updates) == before + 1
    assert '\x1b[31m' not in terminal.updates[-1]
    live.update(Text('one'), refresh=True)
    live.stop()
    assert terminal.screen == ['short']


def test_never_as_tall_as_the_terminal():
    terminal = Terminal(height=5)
    lines = [str(i) for i in range(30)]
    console, live = start(terminal, *lines)
    assert terminal.screen == lines[-4:]
    live.update(Text('\n'.join(lines[:20])), refresh=True)
    assert terminal.screen == lines[16:20]
    live.stop()
    assert terminal.screen == terminal.scrolled == []


def test_resized_terminal():
    terminal = Terminal()
    console, live = start(terminal, 'one', 'two', 'three', 'four')
    console.size = (20, 3)
    live.refresh()
    # Written again, although nothing else changed
    assert terminal.screen == ['three', 'four']
    live.stop()


def test_without_a_terminal():
    file = io.StringIO()
    console = Console(file=file, width=20)
    with SteadyLive(Text('one'), console=console, auto_refresh=False, transient=True) as live:
        live.refresh()
        console.print('printed')
    assert file.getvalue() == 'printed\n'
