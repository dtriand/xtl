from pathlib import Path

import pytest

from tests.cli.config.conftest import VALID
from xtl.shared.cli import ExitCode
from xtl.tui.console import ConsoleIO

FLAGS = {'env': '--env', 'local': '--local', 'user': '--user', 'global_': '--global'}


@pytest.fixture
def files(locs) -> dict[str, Path]:
    """A config file in each location, by its attribute of ``locs``."""
    locs.set_env()
    return {name: locs.write(getattr(locs, name), VALID) for name in FLAGS}


@pytest.mark.parametrize('name', FLAGS)
def test_only_the_given_location(cli, locs, files, name):
    before = locs.files()
    result = cli('delete', FLAGS[name], '--yes', writes=True)
    assert result.exit_code == 0, result.output
    path = files[name].relative_to(locs.root)
    backup = path.with_name(f'{path.name}.bak')
    assert locs.files() == before - {path} | {backup}
    assert (locs.root / backup).read_text(encoding='utf-8') == VALID


def test_several_without_a_backup(cli, locs, files):
    before = locs.files()
    result = cli('delete', '--user', '--global', '--no-backup', '--yes', writes=True)
    assert result.exit_code == 0, result.output
    assert locs.files() == before - {files[name].relative_to(locs.root) for name in ('user', 'global_')}


def test_all(cli, locs, files):
    before = locs.files()
    result = cli('delete', '--all', '--yes', writes=True)
    assert result.exit_code == 0, result.output
    assert locs.files() == {path.with_name(f'{path.name}.bak') for path in before}


def test_all_skips_what_is_missing(cli, locs):
    # Also XTL_CONFIG, which is not set
    locs.write(locs.user, VALID)
    result = cli('delete', '--all', '--yes', writes=True)
    assert result.exit_code == 0, result.output
    assert 'There is no' not in result.output
    assert locs.files() == {Path('user/xtl.toml.bak')}
    assert 'Nothing to delete' in cli('delete', '--all', '--yes').stdout


def test_older_backups_stay(cli, locs):
    for i in range(3):
        locs.write(locs.user, str(i))
        assert cli('delete', '--user', '--yes', writes=True).exit_code == 0
    backups = {path.name: path.read_text() for path in locs.user.parent.iterdir()}
    assert backups == {'xtl.toml.bak': '0', 'xtl.toml.bak.1': '1', 'xtl.toml.bak.2': '2'}


def test_says_what_is_active(cli, locs):
    locs.write(locs.local, VALID)
    locs.write(locs.user, VALID)
    output = cli('delete', '--local', '--yes', writes=True).stdout
    assert f'local: {locs.local} (active)' in output
    assert f'The active config is the user one: {locs.user}' in output
    # And doesn't create a new one itself
    assert 'No config file is left' in cli('delete', '--user', '--yes', writes=True).stdout
    assert not locs.user.exists()


def test_same_file_twice(cli, locs):
    locs.set_env(locs.write(locs.user, VALID))
    result = cli('delete', '--env', '--user', '--yes', writes=True)
    assert result.exit_code == 0 and 'Error' not in result.output
    assert locs.files() == {Path('user/xtl.toml.bak')}


def test_missing_file(cli):
    result = cli('delete', '--user', '--yes')
    assert result.exit_code == 0
    assert 'There is no user config' in result.stdout and 'Nothing to delete' in result.stdout


@pytest.mark.parametrize('is_directory', [False, True])
def test_env_without_a_file(cli, locs, is_directory):
    if is_directory:
        locs.set_env(locs.root)
    result = cli('delete', '--env', '--yes')
    assert result.exit_code == ExitCode.USAGE
    assert ('points to a directory' if is_directory else 'is not set') in result.output


def test_needs_a_location(cli, files):
    result = cli('delete', '--yes')
    assert result.exit_code == ExitCode.USAGE
    assert 'Which config file?' in result.output


def test_asks_first(cli, files, monkeypatch):
    # The fixture checks that nothing was deleted
    assert cli('delete', '--user').exit_code == ExitCode.USAGE  # not a terminal

    questions = []
    monkeypatch.setattr(ConsoleIO, 'confirm', lambda self, question, **kwargs: questions.append(question))
    monkeypatch.setattr(ConsoleIO, 'confirm_or_exit', _confirm_in_a_terminal(ConsoleIO.confirm_or_exit))
    assert cli('delete', '--user').exit_code == ExitCode.STOPPED
    assert cli('delete', '--user', '--global', '--no-backup').exit_code == ExitCode.STOPPED
    assert questions == ['Delete 1 config file?', 'Delete 2 config files without a backup?']


def _confirm_in_a_terminal(confirm_or_exit):
    def wrapper(self, *args, **kwargs):
        # The runner replaces stdin
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr('sys.stdin.isatty', lambda: True)
            return confirm_or_exit(self, *args, **kwargs)

    return wrapper


def test_carries_on_after_a_failure(cli, locs, files, monkeypatch):
    rename = Path.rename

    def fails(self, target):
        if self == files['user']:
            raise PermissionError('denied')
        return rename(self, target)

    monkeypatch.setattr(Path, 'rename', fails)
    result = cli('delete', '--user', '--global', '--yes', writes=True)
    assert result.exit_code == ExitCode.OUTPUT
    assert 'Could not delete the user config: denied' in result.stderr
    assert files['user'].is_file() and not files['global_'].exists()
