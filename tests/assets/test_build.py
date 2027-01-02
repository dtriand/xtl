"""
Tests for the build of the icons, which isn't in the package.
"""

import importlib.util
import json
from pathlib import Path
import re

from PIL import Image
import pytest

from xtl.assets import ASSETS

SOURCE = Path(__file__).parents[2] / 'assets'
spec = importlib.util.spec_from_file_location('assets_build', SOURCE / 'build.py')
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)

COLOR = {'light': '#804020', 'dark': '#C0A080'}
FIELDS = {'label': 'an icon', 'size': 24, 'use': 'Here'}
TINT = {'mode': 'tint', 'color': 'acc', **FIELDS}
SWAP = {'mode': 'swap', 'colors': {'#000000': 'ink', '#FF0000': 'acc'}, **FIELDS}


class Art:
    """Drawings of 12 by 12 dots with a few pixels, and their list."""

    def __init__(self, directory: Path):
        self.directory, self.output = directory / 'art', directory / 'output'
        (self.directory / 'icons').mkdir(parents=True)
        colors = {
            'bg': {'light': '#FFFFFF', 'dark': '#000000'},
            'ink': {'light': '#111111', 'dark': '#EEEEEE'},
            'dim': {'light': '#555555', 'dark': '#AAAAAA'},
            'acc': COLOR,
        }
        (self.directory / 'colors.json').write_text(json.dumps(colors), encoding='utf-8')

    def draw(self, name: str, *pixels: tuple[int, ...], size=(12, 12)) -> None:
        """The pixels go in the first row."""
        image = Image.new('RGBA', size)
        for x, pixel in enumerate(pixels):
            image.putpixel((x, 0), pixel)
        image.save(self.directory / 'icons' / f'{name}.png')

    def build(self, icons: dict, *args: str) -> None:
        (self.directory / 'icons/icons.json').write_text(json.dumps(icons), encoding='utf-8')
        build.main(list(args), self.directory, self.output)

    def read(self, name: str, count: int = 1) -> list[tuple[int, ...]]:
        image = Image.open(self.output / f'{name}.png').convert('RGBA')
        return [image.getpixel((x, 0)) for x in range(count)]


@pytest.fixture
def art(tmp_path) -> Art:
    return Art(tmp_path)


class TestFiles:
    """The icons of xtl."""

    def test_up_to_date(self):
        build.main(['--check'])

    def test_colors_of_web_pages(self):
        """Those that the styles have too are the same."""
        css = (ASSETS / 'web/report.css').read_text(encoding='utf-8')
        light, dark = (
            dict(re.findall(r'--(\w+): (#\w+);', block)) for block in re.findall(r':root \{(.+?)\}', css, re.DOTALL)
        )
        colors = json.loads((SOURCE / 'colors.json').read_text(encoding='utf-8'))
        shared = set(light) & set(colors)
        assert {'bg', 'ink', 'acc'} <= shared
        for name in shared:
            assert (light[name], dark[name]) == (colors[name]['light'], colors[name]['dark'])


class TestBuild:
    def test_tint(self, art):
        art.draw('a', (128, 128, 128, 255), (64, 64, 64, 255), (255, 255, 255, 255), (0, 0, 0, 0))
        art.build({'a': TINT})
        assert art.read('a.light', 4) == [(128, 64, 32, 255), (64, 32, 16, 255), (255, 255, 255, 255), (0, 0, 0, 0)]
        assert art.read('a.dark') == [(192, 160, 128, 255)]

    def test_swap(self, art):
        art.draw('a', (0, 0, 0, 255), (255, 0, 0, 255))
        art.build({'a': SWAP})
        assert art.read('a.light', 2) == [(17, 17, 17, 255), (128, 64, 32, 255)]
        assert art.read('a.dark', 2) == [(238, 238, 238, 255), (192, 160, 128, 255)]

    def test_own_drawing_for_a_theme(self, art):
        art.draw('a', (1, 2, 3, 255))
        art.draw('a.dark', (4, 5, 6, 255))
        art.build({'a': {'mode': 'copy', **FIELDS}})
        assert (art.read('a.light'), art.read('a.dark')) == ([(1, 2, 3, 255)], [(4, 5, 6, 255)])

    def test_list(self, art):
        art.draw('a', size=(6, 4))
        art.build({'a': TINT | {'grid': [6, 4]}})
        listed = json.loads((art.output / 'icons.json').read_text(encoding='utf-8'))
        assert listed == {'a': {'label': 'an icon', 'width': 24, 'height': 16}}

    def test_check(self, art):
        art.draw('a', (128, 128, 128, 255))
        with pytest.raises(build.IconError, match=r'Out of date.*a\.light\.png, a\.dark\.png, icons\.json'):
            art.build({'a': TINT}, '--check')
        assert not art.output.exists()
        art.build({'a': TINT})
        art.build({'a': TINT}, '--check')

        art.draw('a', (64, 64, 64, 255))
        with pytest.raises(build.IconError, match=r'a\.light\.png, a\.dark\.png$'):
            art.build({'a': TINT}, '--check')

    def test_deleted_icon(self, art):
        for name in 'ab':
            art.draw(name)
        art.build({'a': TINT, 'b': TINT})
        (art.directory / 'icons/b.png').unlink()
        art.build({'a': TINT})
        assert sorted(path.name for path in art.output.iterdir()) == ['a.dark.png', 'a.light.png', 'icons.json']


class TestProblems:
    @pytest.mark.parametrize(
        'icon, pixel, message',
        [
            (TINT, (200, 10, 10, 255), r'a\.png: pixel 0,0 \(#C80A0A\) is not gray'),
            (SWAP, (1, 0, 0, 255), r'pixel 0,0 \(#010000\) is not one of the colors'),
            (TINT, (128, 128, 128, 90), 'is partly transparent'),
            (TINT | {'grid': [6, 4]}, (0, 0, 0, 0), 'is 12 by 12 pixels, not 6 by 4'),
        ],
    )
    def test_drawing(self, art, icon, pixel, message):
        art.draw('a', pixel)
        with pytest.raises(build.IconError, match=message):
            art.build({'a': icon})
        assert not art.output.exists()

    def test_list(self, art):
        """All are reported at once."""
        for name in ('a', 'b', 'c', 'd', 'e', 'Bad_Name', 'unlisted'):
            art.draw(name)
        icons = {
            'a': TINT | {'mode': 'paint'},
            'b': {name: value for name, value in TINT.items() if name != 'use'} | {'usage': 'Here'},
            'c': TINT | {'size': 30},
            'd': TINT | {'color': 'pink'},
            'e': SWAP | {'colors': {'#00FF00': 'ink'}},
            'Bad_Name': TINT,
            'missing': TINT,
        }
        with pytest.raises(build.IconError) as error:
            art.build(icons)
        assert str(error.value).splitlines() == [
            "a: unknown mode 'paint'",
            'b: missing or unknown fields: usage, use',
            'c: size 30 is not a multiple of 12',
            "d: 'pink' is not in colors.json",
            f'e: colors can only be {build.SWAPS}',
            'Bad_Name: names have only lowercase letters, numbers and hyphens',
            'missing: no drawing for the light theme',
            'missing: no drawing for the dark theme',
            'unlisted: not in icons.json',
        ]
