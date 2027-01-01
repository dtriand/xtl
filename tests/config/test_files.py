import subprocess
import sys

import pytest

from xtl.config.files import get_active, get_choice, get_flag, get_locations, read_active_values, read_values
from xtl.config.settings import XTLSettings


def cmd_logs(settings: XTLSettings) -> bool:
    return settings.cli.cmd_logs


def test_same_lookup_as_the_settings(locs):
    locs.set_env()
    locs.write(locs.user)
    assert get_locations() == XTLSettings.locations()
    assert get_active() == XTLSettings.active()
    assert get_active([]) is None


@pytest.mark.parametrize(
    'text, expected',
    [
        ('', True),
        ('[cli]\ncmd_logs = true', True),
        ('[cli]\ncmd_logs = false  # off', False),
        ('[cli]\njob_logs = false', True),
        ('cli.cmd_logs = false', False),
        ('cli = {cmd_logs = false}', False),
        ('[units]\ncmd_logs = false', True),
    ],
)
def test_same_value_as_the_settings(locs, text, expected):
    locs.write(locs.user, text)
    assert get_flag(read_values(locs.user), cmd_logs, default=True) is expected
    assert cmd_logs(XTLSettings.initialize()) is expected


@pytest.mark.parametrize('values', [{'cli': 1}, {'cli': {'cmd_logs': 'no'}}, {'cli': {'cmd_logs': 0}}])
def test_other_values(values):
    assert get_flag(values, cmd_logs, default=True) is True
    assert get_flag(values, cmd_logs, default=False) is False


@pytest.mark.parametrize(
    'values, expected',
    [
        ({}, 'default'),
        ({'cli': {'terminal': {'style': 'xtl'}}}, 'xtl'),
        ({'cli': {'terminal': {'style': 'other'}}}, 'default'),
        ({'cli': {'terminal': {'style': ['xtl']}}}, 'default'),
        ({'cli': {'terminal': 'xtl'}}, 'default'),
    ],
)
def test_choices(values, expected):
    choices = ('default', 'xtl')
    assert get_choice(values, lambda settings: settings.cli.terminal.style, choices, default='default') == expected


def test_unreadable_files(tmp_path):
    file = tmp_path / 'xtl.toml'
    with pytest.raises(OSError):
        read_values(file)
    file.write_text('[cli')
    with pytest.raises(ValueError):
        read_values(file)
    file.write_bytes(b'a = "\xff"')
    with pytest.raises(ValueError):
        read_values(file)


def test_values_of_the_active_file(locs):
    assert read_active_values() == {}
    locs.write(locs.user, 'a = [1]')
    values = read_active_values()
    assert values == {'a': [1]}
    # What is kept doesn't change with it
    values['a'].append(2)
    assert read_active_values() == {'a': [1]}
    locs.write(locs.user, 'a = 3')
    assert read_active_values() == {'a': 3}
    locs.write(locs.user, 'a = ')
    assert read_active_values() == {}


def test_does_not_load_the_settings():
    code = (
        'import sys; from xtl.config.files import get_active, read_values; read_values(get_active().path)\n'
        'print([m for m in ("xtl.config.settings", "pydantic") if m in sys.modules])'
    )
    run = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert run.stdout.strip() == '[]', run.stderr
