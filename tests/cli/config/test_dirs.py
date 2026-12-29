import json
import tempfile

import pytest

from xtl.shared.directories import create_temp_dir


@pytest.fixture
def one_directory(locs, monkeypatch):
    """The settings, the state and the cache in one directory, as on Windows, and a shared temporary directory."""
    user, temp = locs.user.parent, locs.root / 'temp'
    monkeypatch.setattr('platformdirs.user_state_dir', lambda *args, **kwargs: str(user))
    monkeypatch.setattr('platformdirs.user_cache_dir', lambda *args, **kwargs: str(user / 'Cache'))
    monkeypatch.setenv('XTL_TEMP_DIR', str(temp))
    return user, temp


def sizes(cli) -> dict[str, int]:
    result = cli('dirs', '--json')
    assert result.exit_code == 0, result.output
    return {row['name']: row['size'] for row in json.loads(result.stdout)}


def test_each_file_is_counted_once(cli, locs, one_directory):
    user, temp = one_directory
    locs.write(user / 'xtl.toml', 'a' * 1)
    locs.write(user / 'xtl.toml.bak', 'a' * 2)
    locs.write(user / 'last', 'a' * 10)
    locs.write(user / 'xtl.saxs' / 'run.log', 'a' * 20)
    locs.write(user / 'Cache' / 'deep' / 'file', 'a' * 100)
    locs.write(temp / f'xtl_saxs_compare_{"0a" * 16}' / 'out.dat', 'a' * 1000)
    locs.write(temp / 'xtl-check-abc.sh', 'a' * 2000)
    # Not xtl's
    locs.write(temp / 'xtl_notes' / 'mine.txt', 'a' * 5000)
    locs.write(temp / f'other_{"0a" * 16}' / 'file', 'a' * 5000)
    assert sizes(cli) == {'config': 3, 'state': 30, 'cache': 100, 'temp': 3000}


def test_own_temporary_directory(cli, locs, one_directory, monkeypatch):
    # Everything in it is xtl's, whatever its name
    monkeypatch.delenv('XTL_TEMP_DIR')
    monkeypatch.setattr(tempfile, 'tempdir', str(locs.root))
    locs.write(create_temp_dir() / f'other_{"0a" * 16}' / 'file', 'a' * 5000)
    assert sizes(cli)['temp'] == 5000


def test_missing_directories(cli, one_directory):
    user, temp = one_directory
    rows = json.loads(cli('dirs', '--json').stdout)
    assert [(row['path'], row['exists'], row['size']) for row in rows] == [
        (str(user), False, 0),
        (str(user), False, 0),
        (str(user / 'Cache'), False, 0),
        (str(temp), False, 0),
    ]
    # Showing them creates none
    assert not user.exists() and not temp.exists()


def test_table(cli, locs, one_directory):
    user, temp = one_directory
    locs.write(user / 'xtl.saxs' / 'run.log', 'a' * 2048)
    output = cli('dirs').stdout
    assert str(user / 'Cache') in output and str(temp) in output
    assert '2.0 KB' in output and 'missing' in output
    assert 'Set XTL_TEMP_DIR to use another directory for temp' in output
