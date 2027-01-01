import sys
from types import SimpleNamespace

import pytest
from rich.console import Console

from xtl.config.settings import CLITerminalSettings
from xtl.tui.styles import TERMINAL, XTL
from xtl.tui.terminal import STYLES, THEMES, Look, get_background, get_look, has_braille
from xtl_core.options.exceptions import OptionsValidationError


@pytest.fixture(autouse=True)
def no_variables(monkeypatch):
    for name in ('COLORFGBG', 'XTL_CLI_THEME'):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    'value, expected',
    [
        ('15;0', 'dark'),
        ('12;8', 'dark'),
        ('0;15', 'light'),
        ('0;7', 'light'),
        ('0;default;15', 'light'),
        ('default;default', None),
        ('', None),
    ],
)
def test_background(monkeypatch, value, expected):
    monkeypatch.setenv('COLORFGBG', value)
    assert get_background() == expected


@pytest.mark.parametrize(
    'build, legacy, variable, expected',
    [
        (26300, False, None, True),
        (22000, False, None, True),
        (19045, False, None, False),
        (19045, False, 'WT_SESSION', True),
        (26300, True, None, False),
    ],
)
def test_braille_on_windows(monkeypatch, build, legacy, variable, expected):
    for name in ('WT_SESSION', 'TERM_PROGRAM', 'ConEmuANSI', 'TERM'):
        monkeypatch.delenv(name, raising=False)
    if variable:
        monkeypatch.setenv(variable, '1')
    console = Console(legacy_windows=legacy)
    monkeypatch.setattr(sys, 'platform', 'win32')
    monkeypatch.setattr(sys, 'getwindowsversion', lambda: SimpleNamespace(build=build), raising=False)
    assert has_braille(console) == expected


@pytest.mark.parametrize('platform', ['linux', 'darwin'])
def test_braille_elsewhere(monkeypatch, platform):
    console = Console(legacy_windows=False)
    monkeypatch.setattr(sys, 'platform', platform)
    for term, expected in (('linux', False), ('xterm-256color', True)):
        monkeypatch.setenv('TERM', term)
        assert has_braille(console) == expected


@pytest.mark.parametrize('name, choices', [('style', STYLES), ('theme', THEMES)])
def test_same_choices_as_the_settings(name, choices):
    for choice in choices:
        assert getattr(CLITerminalSettings(**{name: choice}), name) == choice
    with pytest.raises(OptionsValidationError):
        CLITerminalSettings(**{name: 'other'})
    assert getattr(CLITerminalSettings(), name) == getattr(Look(), name)


def test_look(tmp_path, monkeypatch):
    config = tmp_path / 'xtl.toml'
    monkeypatch.setenv('XTL_CONFIG', str(config))
    config.write_text('[cli.terminal]\ntheme = "light"\nstyle = "xtl"\n')
    assert get_look() == Look('xtl', 'light')
    monkeypatch.setenv('XTL_CLI_THEME', 'dark')
    assert get_look() == Look('xtl', 'dark')
    monkeypatch.setenv('XTL_CLI_THEME', 'other')
    assert get_look() == Look('xtl', 'light')
    config.write_text('[cli.terminal]\ntheme = "other"\nstyle = 3\n')
    assert get_look() == Look()
    assert get_look({}) == Look()


def test_styles(monkeypatch):
    # The default doesn't depend on the theme
    assert Look().styles is Look(theme='light').styles is TERMINAL
    assert Look('xtl').styles is XTL['dark']
    monkeypatch.setenv('COLORFGBG', '0;15')
    assert Look('xtl').styles is XTL['light']
    assert Look('xtl', 'dark').styles is XTL['dark']
