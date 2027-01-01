import io

import pytest
from rich.console import Console
from rich.default_styles import DEFAULT_STYLES
from rich.style import Style

from xtl.tui.console import ConsoleIO
from xtl.tui.styles import TERMINAL, XTL, Styles

NAMES = list(TERMINAL.by_name())


def get_contrast(one: str, other: str) -> float:
    """The contrast of two colors, as in WCAG."""

    def get_luminance(color: str) -> float:
        parts = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = (part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4 for part in parts)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    low, high = sorted((get_luminance(one), get_luminance(other)))
    return (high + 0.05) / (low + 0.05)


BACKGROUNDS = {
    # VS Code, Dracula, Solarized and Nord
    'dark': ['#000000', '#1e1e1e', '#282a36', '#002b36', '#2e3440'],
    # Solarized and GitHub
    'light': ['#ffffff', '#fdf6e3', '#f6f8fa'],
}


@pytest.mark.parametrize('theme', XTL)
def test_colors_are_easy_to_see(theme):
    # What the waves in progress bars fade to is like the background
    styles = {name: style for name, style in XTL[theme].by_name().items() if name != 'status.fade'}
    assert {
        (name, background)
        for name, style in styles.items()
        for background in BACKGROUNDS[theme]
        # Text needs more contrast than bars
        if get_contrast(Style.parse(style).color.name, background) < (3 if name.startswith('status.') else 4.5)
    } == set()


def make_console(styles: Styles = XTL['dark'], **kwargs) -> ConsoleIO:
    kwargs = {'color_system': 'truecolor', 'force_terminal': True, 'legacy_windows': False, **kwargs}
    return ConsoleIO(file=io.StringIO(), styles=styles, **kwargs)


@pytest.mark.parametrize('styles', [TERMINAL, *XTL.values()])
@pytest.mark.parametrize('name', NAMES)
def test_styles_by_name(styles, name):
    expected = Console(file=io.StringIO(), color_system='truecolor', force_terminal=True, legacy_windows=False)
    expected.print('text', style=styles.by_name()[name])
    expected.print('text', style=styles.by_name()[name])
    console = make_console(styles)
    console.print(f'[{name}]text[/]')
    console.print_plain('text', style=name)
    assert '\x1b[' in console.file.getvalue()
    assert console.file.getvalue() == expected.file.getvalue()


def test_names_are_not_used_by_rich():
    assert DEFAULT_STYLES.keys() & set(NAMES) == set()


def test_default_changes_nothing_else():
    console = make_console(TERMINAL)
    assert {name: console.get_style(name) for name in DEFAULT_STYLES} == DEFAULT_STYLES


COLORS = {'red', 'green', 'yellow', 'blue', 'magenta', 'cyan'}


def test_styles_of_rich_match():
    """No color of the terminal is left in what rich prints by itself, also not in newer versions of rich."""
    console = make_console()
    styles = {name: console.get_style(name) for name in DEFAULT_STYLES if '.' in name}
    assert {
        name
        for name, style in styles.items()
        if style.dim or style.color and style.color.name.removeprefix('bright_') in COLORS
    } == set()
    # Only the colors are ours
    assert styles['repr.number'].color.name == XTL['dark'].primary
    assert styles['repr.number'].bold and DEFAULT_STYLES['repr.number'].bold
    assert styles['json.key'].color.name == XTL['dark'].info
    assert styles['repr.path'].color.name == XTL['dark'].link
    assert styles['table.caption'].color.name == XTL['dark'].muted
    assert styles['table.caption'].italic
    assert styles['bar.complete'].color.name == XTL['dark'].primary


@pytest.mark.parametrize('theme', XTL)
def test_rest_of_a_progress_bar_is_close_to_the_background(theme):
    console = make_console(XTL[theme])
    rest, bar = (console.get_style(name).color.name for name in ('bar.back', 'bar.complete'))
    for background in BACKGROUNDS[theme]:
        assert get_contrast(rest, background) < 2 < get_contrast(rest, bar)


def test_waves_fade_to_the_rest_of_the_bar_on_a_light_background():
    assert make_console(XTL['light']).get_style('bar.back').color.name == XTL['light'].status.fade


@pytest.mark.parametrize('name', sorted(COLORS | {'dim', 'bold red'}))
def test_colors_by_name_stay_those_of_the_terminal(name):
    assert make_console().get_style(name) == Style.parse(name)


def test_stderr_has_the_same_styles():
    assert make_console()._stderr_console.get_style('error').color.name == XTL['dark'].error


@pytest.mark.parametrize('color_system, styles', [(None, TERMINAL), ('standard', TERMINAL), ('256', XTL['dark'])])
def test_terminals_with_few_colors_keep_their_own(color_system, styles):
    assert make_console(color_system=color_system).get_style('error') == Style.parse(styles.error)


def get_distance(one: str, other: str) -> float:
    """How different two colors look: their distance in Lab. Below about 20, they are easy to mix up."""

    def get_lab(color: str) -> tuple[float, float, float]:
        parts = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = (part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4 for part in parts)
        xyz = (
            (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047,
            0.2126 * r + 0.7152 * g + 0.0722 * b,
            (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883,
        )
        x, y, z = (part ** (1 / 3) if part > 0.008856 else 7.787 * part + 16 / 116 for part in xyz)
        return 116 * y - 16, 500 * (x - y), 200 * (y - z)

    return sum((a - b) ** 2 for a, b in zip(get_lab(one), get_lab(other))) ** 0.5


@pytest.mark.parametrize('theme', XTL)
def test_muted_colors_differ_from_the_levels_of_messages(theme):
    """The names of jobs and pools have them, next to the levels."""
    console = make_console(XTL[theme])
    levels = {
        name: console.get_style(f'logging.level.{name}').color.name for name in ('info', 'warning', 'error', 'debug')
    }
    primary, secondary = XTL[theme].primary_muted, XTL[theme].secondary_muted
    assert {
        name for name, level in levels.items() if min(get_distance(level, primary), get_distance(level, secondary)) < 25
    } == set()
    assert get_distance(primary, secondary) > 50
