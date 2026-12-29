from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import tempfile
import time

import pytest

from tests.cli.helpers import invoke
from xtl.cli.admin import app
from xtl.cli.admin.clean import _forget_last_log
from xtl.shared.cli import Caller, ExitCode
from xtl.shared.cli.logging import CommandLog
from xtl.shared.directories import XTL_CACHE_DIR, XTL_STATE_DIR, XTL_TEMP_DIR, create_temp_dir
from xtl_core.system.compatibility import OS_POSIX

HOUR, DAY = 3600, 86400
JOB = f'xtl_test_fit_{"0a" * 16}'
LOG = 'xtl.saxs_compare_20260131-154500.log'


@pytest.fixture(autouse=True)
def directories(locs, monkeypatch) -> Path:
    """All directories in the one of the test, with the settings, the state and the cache in one, as on Windows."""
    user = locs.user.parent
    monkeypatch.setattr('platformdirs.user_state_dir', lambda *args, **kwargs: str(user))
    monkeypatch.setattr('platformdirs.user_cache_dir', lambda *args, **kwargs: str(user / 'Cache'))
    monkeypatch.setenv('XTL_TEMP_DIR', str(locs.root / 'temp'))
    return locs.root


def make(path: Path, age: float = 0, size: int = 1024) -> Path:
    """A file that was changed some time ago, as were the directories that it's in."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'a' * size)
    for changed in (path, path.parent):
        set_age(changed, age)
    return path


def set_age(path: Path, age: float) -> None:
    os.utime(path, (time.time() - age,) * 2)


@pytest.fixture
def files() -> dict[str, Path]:
    return {
        'cached': make(XTL_CACHE_DIR.subdir('deep', 'file')),
        'job': make(XTL_TEMP_DIR.subdir(JOB, 'out.dat'), 2 * DAY),
        'new_job': make(XTL_TEMP_DIR.subdir('xtl-check-abc.sh'), HOUR),
        'other': make(XTL_TEMP_DIR.subdir('mine', 'notes.txt'), 9 * DAY),
        'result': make(XTL_STATE_DIR.subdir('xtl.saxs', LOG.replace('.log', '_table.csv')), 9 * DAY),
        'log': make(XTL_STATE_DIR.subdir('xtl.saxs', LOG), 2 * DAY),
        'new_log': make(XTL_STATE_DIR.subdir('xtl.saxs', LOG.replace('-1545', '-1645')), HOUR),
        'settings': make(XTL_STATE_DIR.subdir('xtl.toml'), 9 * DAY, size=0),
    }


def clean(*args) -> str:
    run = invoke(app, 'clean', *args)
    assert run.exit_code == 0, run.output
    return run.output


def left(files: dict[str, Path]) -> set[str]:
    return {name for name, path in files.items() if path.exists()}


def test_only_shows(files):
    lines = [' '.join(line.split()) for line in clean().splitlines()]
    assert lines == [
        'Name Older than Number Size Directory',
        f'cache any age 1 1.0 KB {XTL_CACHE_DIR.path}',
        f'temp 1d 1 1.0 KB {XTL_TEMP_DIR.path}',
        f'logs 1d 1 1.0 KB {XTL_STATE_DIR.path}',
        'To delete: xtl.admin clean cache temp logs',
    ]
    assert clean('--older-than', '30 min').endswith('To delete: xtl.admin clean temp logs --older-than 30min\n')
    assert clean('--all').endswith('To delete: xtl.admin clean cache temp logs --all\n')
    assert left(files) == set(files)


@pytest.mark.parametrize(
    'args, deleted',
    [
        (['cache'], {'cached'}),
        (['temp'], {'job'}),
        (['logs'], {'log'}),
        (['logs', 'cache', 'temp', 'logs'], {'cached', 'job', 'log'}),
        (['cache', 'temp', 'logs', '--older-than', '3d'], set()),
        (['cache', 'temp', 'logs', '--older-than', '30min'], {'job', 'new_job', 'log', 'new_log'}),
        (['temp', '--all'], {'job', 'new_job'}),
        (['temp', '--older-than', '0s'], {'job', 'new_job'}),
        (['logs', '--all'], {'log', 'new_log'}),
    ],
)
def test_delete(files, args, deleted):
    output = clean(*args, '--yes')
    assert left(files) == set(files) - deleted
    if deleted:
        count = f'{len(deleted)} item{"s" if len(deleted) > 1 else ""}'
        assert f'Deleted {count} ({len(deleted)}.0 KB)' in output
    else:
        assert output.endswith('Nothing to delete\n')


def test_directory_goes_too(files):
    clean('temp', '--yes')
    assert not files['job'].parent.exists() and XTL_TEMP_DIR.path.exists()


def test_as_new_as_the_newest_in_it(files):
    set_age(make(files['job'].parent / 'deep' / 'new', HOUR).parent, 2 * DAY)
    set_age(files['job'].parent, 2 * DAY)
    clean('temp', '--yes')
    assert files['job'].exists()


def test_all_from_the_future(files):
    set_age(files['new_job'], -HOUR)
    clean('temp', '--all', '--yes')
    assert not files['new_job'].exists()


def test_verbose(files):
    assert clean('-v').splitlines()[4:7] == [
        str(path) for path in (files['cached'].parent, files['job'].parent, files['log'])
    ]


def test_asks(files):
    # The input of the test isn't a terminal
    run = invoke(app, 'clean', 'logs')
    assert run.exit_code == ExitCode.USAGE and 'Not an interactive terminal' in run.output
    assert left(files) == set(files)


@pytest.mark.parametrize(
    'args, message',
    [
        (['--yes'], 'What should be deleted?'),
        (['--yes', '--all'], 'What should be deleted?'),
        (['temp', '--all', '--older-than', '1d'], 'Use only one of --all and --older-than'),
        (['temp', '--older-than', 'week'], "Not a duration: 'week'"),
        (['settings'], "'settings' is not one of"),
    ],
)
def test_wrong_arguments(files, args, message):
    run = invoke(app, 'clean', *args)
    assert run.exit_code == 2 and message in run.output
    assert left(files) == set(files)


def test_nothing_there(directories):
    assert clean().endswith('Nothing to delete\n')
    assert not XTL_CACHE_DIR.path.exists() and not XTL_TEMP_DIR.path.exists()


def test_not_the_log_of_the_running_command():
    with CommandLog(Caller('xtl.admin', ('clean',)), ['clean'], datetime.now(timezone.utc)) as log:
        clean('logs', '--older-than', '0s', '--yes')
        assert log.path.exists()


def test_last_log(files):
    last = make(XTL_STATE_DIR.subdir('last'))
    last.write_text(f'{files["log"]}\n', encoding='utf-8')
    _forget_last_log()
    assert last.exists()
    clean('logs', '--yes')
    assert not last.exists()


def test_what_cannot_be_deleted(files, monkeypatch):
    """The others are still deleted."""

    def refuse(path):
        raise PermissionError('in use')

    monkeypatch.setattr(shutil, 'rmtree', refuse)
    run = invoke(app, 'clean', 'temp', 'logs', '--yes')
    assert run.exit_code == ExitCode.OUTPUT
    assert f'Error: Could not delete {files["job"].parent}: in use' in run.output
    assert 'Deleted 1 item (1.0 KB)' in run.output
    assert left(files) == set(files) - {'log'}


def test_of_another_user(files, monkeypatch):
    monkeypatch.setattr('xtl.cli.admin.clean.is_owned_by_user', lambda path: False)
    clean('temp', '--yes')
    assert left(files) == set(files)


def test_own_temporary_directory(directories, monkeypatch):
    """Everything in it is xtl's, whatever its name, but only if the directory is the user's."""
    monkeypatch.delenv('XTL_TEMP_DIR')
    monkeypatch.setattr(tempfile, 'tempdir', str(directories / 'system'))
    file = make(create_temp_dir() / 'any' / 'file', 2 * DAY)

    def refuse(path):
        raise PermissionError('belongs to another user')

    with monkeypatch.context() as patch:
        patch.setattr('xtl.shared.directories.create_private_directory', refuse)
        run = invoke(app, 'clean', 'temp', '--yes')
        assert run.exit_code == ExitCode.OUTPUT and 'Error: belongs to another user' in run.output
        assert file.exists()
    clean('temp', '--yes')
    assert not file.exists()


def test_cache_in_the_same_place_as_the_state(files, monkeypatch):
    """E.g. if XDG_CACHE_HOME and XDG_STATE_HOME are the same."""
    monkeypatch.setattr('platformdirs.user_cache_dir', lambda *args, **kwargs: str(XTL_STATE_DIR.path))
    run = invoke(app, 'clean', 'cache', '--yes')
    assert run.exit_code == ExitCode.OUTPUT and 'also has the settings or logs' in run.output
    assert left(files) == set(files)


def test_state_in_the_cache(directories, monkeypatch):
    cache = directories / 'all'
    monkeypatch.setattr('platformdirs.user_cache_dir', lambda *args, **kwargs: str(cache))
    monkeypatch.setattr('platformdirs.user_state_dir', lambda *args, **kwargs: str(cache / 'deep' / 'state'))
    cached, log = make(cache / 'file'), make(cache / 'deep' / 'state' / 'xtl.saxs' / LOG)
    clean('cache', '--yes')
    assert log.exists() and not cached.exists()


@pytest.mark.skipif(not OS_POSIX, reason='Links need special rights on Windows')
def test_links(directories):
    """Only the link is deleted."""
    file = make(directories / 'precious' / 'file')
    XTL_CACHE_DIR.path.mkdir(parents=True)
    links = [XTL_CACHE_DIR.subdir('directory'), XTL_CACHE_DIR.subdir('file')]
    links[0].symlink_to(file.parent)
    links[1].symlink_to(file)
    clean('cache', '--yes')
    assert file.exists() and not any(link.is_symlink() for link in links)
