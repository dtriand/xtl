import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from tests.cli.config.conftest import INVALID, VALID
from xtl.cli.config import edit
from xtl.shared.cli import ExitCode
from xtl.tui.console import ConsoleIO

NEW = VALID.replace('"K"', '"F"')

# Writes the next of the prepared texts to the file, or leaves it alone if there are none
EDITOR = """
from pathlib import Path
import sys
texts = sorted(Path(__file__).parent.glob('*.txt'))
if texts:
    Path(sys.argv[-1]).write_bytes(texts[0].read_bytes())
    texts[0].unlink()
"""


@pytest.fixture
def session(cli, tmp_path_factory, monkeypatch):
    """
    Run ``xtl.config edit --editor`` with what the user saves in the editor each time, and what they answer to the questions.
    """
    folder = tmp_path_factory.mktemp('with space')
    temp = tmp_path_factory.mktemp('temp')
    script = folder / 'editor.py'
    script.write_text(EDITOR)
    monkeypatch.setenv('XTL_TEMP_DIR', str(temp))
    monkeypatch.setenv('VISUAL', f'"{sys.executable}" "{script}"')
    terminal = SimpleNamespace(isatty=lambda: True)
    monkeypatch.setattr(edit, 'sys', SimpleNamespace(stdin=terminal, stdout=terminal))

    def run(*args, saves=(), answers=(), flags=('--editor',), **kwargs):
        for i, text in enumerate(saves):
            (folder / f'{i}.txt').write_bytes(text if isinstance(text, bytes) else text.encode())
        answers = list(answers)
        monkeypatch.setattr(ConsoleIO, 'confirm', lambda self, question, **kwargs: answers.pop(0))
        result = cli('edit', *flags, *args, **kwargs)
        assert not answers, 'Not all questions were asked'
        return result

    run.drafts = lambda: list(temp.rglob('xtl.toml'))
    return run


def test_save(session, locs):
    locs.write(locs.local, VALID)
    result = session(saves=[NEW], answers=[True], writes=True)
    assert result.exit_code == 0, result.output
    assert locs.local.read_text() == NEW
    assert locs.local.with_name('xtl.toml.bak').read_text() == VALID
    assert '-temperature = "K"' in result.stdout and '+temperature = "F"' in result.stdout
    assert session.drafts() == []


def test_location(session, locs):
    locs.write(locs.local, VALID)
    locs.write(locs.user, VALID)
    result = session('--user', saves=[NEW], answers=[True], writes=True)
    assert result.exit_code == 0, result.output
    assert (locs.local.read_text(), locs.user.read_text()) == (VALID, NEW)


def test_fix_errors(session, locs):
    locs.write(locs.local, VALID)
    result = session(saves=[INVALID, '[units', b'\xff', NEW], answers=[True, True, True, True], writes=True)
    assert result.exit_code == 0, result.output
    assert 'Error: units.temperature: ' in result.stderr
    assert locs.local.read_text() == NEW


@pytest.mark.parametrize('text', [INVALID, NEW], ids=['invalid', 'valid'])
def test_discard(session, locs, text):
    # The fixture checks that no file has been changed or added
    locs.write(locs.local, VALID)
    assert session(saves=[text], answers=[False]).exit_code == ExitCode.STOPPED
    assert locs.local.read_text() == VALID and session.drafts() == []


def test_no_changes(session, locs):
    locs.write(locs.local, VALID)
    result = session()
    assert result.exit_code == 0 and 'Nothing was changed' in result.stdout
    assert session.drafts() == []


def test_repair_an_invalid_file(session, locs):
    locs.write(locs.local, INVALID)
    result = session(saves=[NEW], answers=[True], writes=True)
    assert result.exit_code == 0, result.output
    assert locs.local.read_text() == NEW


def test_older_file_is_upgraded(session, locs):
    locs.write(locs.local, f'version = "0.1.0"\n{VALID}')
    result = session(answers=[True], writes=True)
    assert result.exit_code == 0, result.output
    assert 'older version' in result.stdout and '-version = "0.1.0"' in result.stdout
    assert '0.1.0' not in locs.local.read_text()


def test_mark_at_the_start(session, locs):
    locs.write(locs.local, VALID)
    result = session(saves=[b'\xef\xbb\xbf' + NEW.encode()], answers=[True], writes=True)
    assert result.exit_code == 0, result.output
    assert locs.local.read_bytes() == NEW.encode()


def test_changes_are_kept_if_not_saved(session, locs, monkeypatch):
    locs.write(locs.local, VALID)

    def fails(self, text):
        raise PermissionError('denied')

    monkeypatch.setattr('xtl.config.editing.ConfigFile.save', fails)
    result = session(saves=[NEW], answers=[True])
    assert result.exit_code == ExitCode.OUTPUT and 'denied' in result.stderr
    (draft,) = session.drafts()
    assert draft.read_text() == NEW and f'Your changes are in: {draft}' in result.stderr


@pytest.fixture
def form(session, monkeypatch):
    """
    Run ``xtl.config edit`` with the keys that are pressed in the form.
    """
    from xtl.tui.forms.app import FormApp

    def run(*args, keys=(), **kwargs):
        async def press(app):
            async with app.run_test() as pilot:
                for key in keys:
                    await pilot.press(key)
                    await pilot.pause()

        def run_app(app):
            asyncio.run(press(app))
            return app.return_value

        monkeypatch.setattr(FormApp, 'run', run_app)
        return session(*args, flags=(), **kwargs)

    return run


class TestForm:
    # Unfold the first section, `units`, and go to its only setting
    TEMPERATURE = ('right', 'right')

    def test_save(self, form, locs):
        locs.write(locs.local, VALID)
        # From K to F, the next choice
        result = form(keys=(*self.TEMPERATURE, 'enter', 'down', 'enter', 'ctrl+s', 'enter', 'ctrl+q'), writes=True)
        assert result.exit_code == 0, result.output
        backup = locs.local.with_name('xtl.toml.bak')
        assert (locs.local.read_text(), backup.read_text()) == (NEW, VALID)
        assert f'Saved: {locs.local}' in result.stdout and f'Backup: {backup}' in result.stdout

    def test_no_changes(self, form, locs):
        locs.write(locs.local, VALID)
        result = form(keys=['ctrl+q'])
        assert result.exit_code == 0 and 'Nothing was changed' in result.stdout

    def test_discard(self, form, locs):
        locs.write(locs.local, VALID)
        result = form(keys=[*self.TEMPERATURE, 'ctrl+r', 'ctrl+q', 'down', 'enter'])
        assert result.exit_code == ExitCode.STOPPED and 'The changes were discarded' in result.stdout
        assert locs.local.read_text() == VALID

    def test_repair_an_invalid_value(self, form, locs):
        locs.write(locs.local, INVALID)
        # It is selected already
        result = form(keys=['delete', 'ctrl+s', 'enter', 'ctrl+q'], writes=True)
        assert result.exit_code == 0, result.output
        assert 'temperature' not in locs.local.read_text()

    def test_older_file_is_upgraded(self, form, locs):
        locs.write(locs.local, f'version = "0.1.0"\n{VALID}')
        # Only looking at it doesn't write that
        assert form(keys=['ctrl+q']).exit_code == 0
        result = form(keys=['ctrl+s', 'enter', 'ctrl+q'], writes=True)
        assert result.exit_code == 0 and '0.1.0' not in locs.local.read_text()

    def test_invalid_toml_opens_the_editor(self, form, locs):
        locs.write(locs.local, '[units')
        result = form(saves=[NEW], answers=[True], writes=True)
        assert result.exit_code == 0, result.output
        assert 'not valid TOML' in result.stderr and locs.local.read_text() == NEW

    def test_crash(self, form, locs, monkeypatch):
        locs.write(locs.local, VALID)
        monkeypatch.setattr('xtl.tui.forms.app.FormApp.exit', lambda self, result: None)
        result = form(keys=['ctrl+q'])
        assert result.exit_code == ExitCode.ERROR and 'ended unexpectedly' in str(result.exception)


def test_editor_fails(session, locs, monkeypatch):
    locs.write(locs.local, VALID)
    monkeypatch.setenv('VISUAL', 'xtl-no-such-editor')
    result = session()
    assert result.exit_code == ExitCode.REQUIREMENTS
    assert 'xtl-no-such-editor' in result.stderr and 'EDITOR' in result.stderr
    assert session.drafts() == []


@pytest.mark.parametrize(
    'args, message',
    [
        ((), 'xtl.config create'),
        (('--user',), 'xtl.config create --user'),
        (('--env',), 'XTL_CONFIG is not set'),
        (('--user', '--local'), 'Use only one of'),
    ],
    ids=['none', 'user', 'env', 'two'],
)
def test_no_file(session, args, message):
    result = session(*args)
    assert result.exit_code == ExitCode.USAGE and message in result.output


def test_not_a_terminal(cli, locs):
    locs.write(locs.local, VALID)
    result = cli('edit')
    assert result.exit_code == ExitCode.USAGE and 'Not an interactive terminal' in result.stderr


@pytest.mark.parametrize(
    'variables, is_windows, installed, editor',
    [
        ({'VISUAL': 'code --wait', 'EDITOR': 'vi'}, False, [], 'code --wait'),
        ({'EDITOR': 'emacs'}, True, [], 'emacs'),
        ({}, True, ['vim'], 'notepad'),
        ({}, False, ['vim', 'nano'], 'nano'),
        ({}, False, [], 'vi'),
    ],
    ids=['visual', 'editor', 'windows', 'nano', 'vi'],
)
def test_find_editor(monkeypatch, variables, is_windows, installed, editor):
    for name in ('VISUAL', 'EDITOR'):
        monkeypatch.delenv(name, raising=False)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(edit, 'OS_WINDOWS', is_windows)
    monkeypatch.setattr('shutil.which', lambda name: Path(name) if name in installed else None)
    assert edit._find_editor() == editor


@pytest.mark.parametrize(
    'command, is_windows, program, arguments',
    [
        (r'C:\Links\edit.exe', True, r'C:\Links\edit.exe', []),
        (r'C:\My Programs\edit.exe', True, r'C:\My Programs\edit.exe', []),
        (r'"C:\My Programs\edit.exe" --wait', True, r'C:\My Programs\edit.exe', ['--wait']),
        (r'C:\Links\edit.exe --wait', True, r'C:\Links\edit.exe', ['--wait']),
        ('code --wait', True, 'code', ['--wait']),
        ("'/opt/my editor' -n", False, '/opt/my editor', ['-n']),
    ],
    ids=['path', 'space', 'quotes', 'argument', 'name', 'posix'],
)
def test_split_command(monkeypatch, command, is_windows, program, arguments):
    monkeypatch.setattr(edit, 'OS_WINDOWS', is_windows)
    monkeypatch.setattr('shutil.which', lambda name: f'{name} (found)' if name == program else None)
    assert edit._split_command(command) == [f'{program} (found)', *arguments]


@pytest.mark.parametrize('command', ['xtl-no-such-editor --wait', '"xtl-no-such-editor', ' '])
def test_split_command_fails(command):
    with pytest.raises(ValueError):
        edit._split_command(command)
