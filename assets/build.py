"""
Color the icons for the light and dark themes, and put them in the package. See README.md.

    python assets/build.py           write the icons and the preview
    python assets/build.py --check   only check that the icons are up to date
"""

import argparse
import json
from pathlib import Path
import re
import sys

from PIL import Image, ImageDraw, ImageFont

SOURCE = Path(__file__).parent
OUTPUT = SOURCE.parent / 'src/xtl/assets/web/icons'

THEMES = ('light', 'dark')
GRID = [12, 12]
SWAPS = {'#000000': 'ink', '#FF0000': 'acc'}
FIELDS = {'tint': {'color'}, 'swap': {'colors'}, 'copy': set()}
"""What the icons of each mode need, besides the fields that all have"""


class IconError(Exception):
    """Something is wrong with the drawings or their list."""


def main(args: list[str] | None = None, source: Path = SOURCE, output: Path = OUTPUT) -> None:
    parser = argparse.ArgumentParser(description='Color the icons for the light and dark themes')
    parser.add_argument('--check', action='store_true', help='only check that the icons are up to date')
    is_check = parser.parse_args(args).check

    colors = json.loads((source / 'colors.json').read_text(encoding='utf-8'))
    icons = json.loads((source / 'icons/icons.json').read_text(encoding='utf-8'))
    images = make_icons(icons, colors, source / 'icons')
    files = {output / f'{name}.{theme}.png': image for (name, theme), image in images.items()}
    changed = [path for path, image in files.items() if not is_same(path, image)]
    extra = sorted(set(output.glob('*.png')) - set(files))
    # What the package needs to show them
    listed = {
        name: {'label': icon['label'], 'width': icon['size'], 'height': get_height(icon)}
        for name, icon in icons.items()
    }
    list_path, list_text = output / 'icons.json', json.dumps(listed, indent=2) + '\n'
    is_list_same = list_path.exists() and list_path.read_text(encoding='utf-8') == list_text

    if is_check:
        outdated = changed + extra + ([] if is_list_same else [list_path])
        if outdated:
            raise IconError('Out of date, run `just assets`: ' + ', '.join(path.name for path in outdated))
        print(f'{len(icons)} icons are up to date')
        return
    output.mkdir(parents=True, exist_ok=True)
    for path in changed:
        files[path].save(path)
    for path in extra:
        path.unlink()
    if not is_list_same:
        list_path.write_text(list_text, encoding='utf-8', newline='\n')
    make_preview(icons, images, colors).save(source / 'preview.png')
    print(f'{len(icons)} icons: {len(changed)} files written, {len(extra)} deleted')


def make_icons(icons: dict, colors: dict, directory: Path) -> dict[tuple[str, str], Image.Image]:
    """The finished icons, by name and theme. Reports everything that is wrong at once."""
    problems = find_problems(icons, colors, directory)
    images = {}
    if not problems:
        for name, icon in icons.items():
            for theme in THEMES:
                try:
                    images[name, theme] = make_icon(find_drawing(name, theme, directory), icon, theme, colors)
                except IconError as e:
                    problems.append(str(e))
    if problems:
        raise IconError('\n'.join(dict.fromkeys(problems)))
    return images


def find_problems(icons: dict, colors: dict, directory: Path) -> list[str]:
    """What is wrong in ``icons.json``."""
    problems = []
    for name, icon in icons.items():
        mode = icon.get('mode')
        if mode not in FIELDS:
            problems.append(f'{name}: unknown mode {mode!r}')
            continue
        fields = set(icon) - {'grid'}
        if wrong := fields ^ ({'mode', 'label', 'size', 'use'} | FIELDS[mode]):
            problems.append(f'{name}: missing or unknown fields: {", ".join(sorted(wrong))}')
            continue
        if not re.fullmatch('[a-z0-9]+(-[a-z0-9]+)*', name):
            problems.append(f'{name}: names have only lowercase letters, numbers and hyphens')
        width = icon.get('grid', GRID)[0]
        if icon['size'] % width:
            problems.append(f'{name}: size {icon["size"]} is not a multiple of {width}')
        if mode == 'swap' and not icon['colors'].items() <= SWAPS.items():
            problems.append(f'{name}: colors can only be {SWAPS}')
        if mode == 'tint' and icon['color'] not in colors:
            problems.append(f'{name}: {icon["color"]!r} is not in colors.json')
        for theme in THEMES:
            if not find_drawing(name, theme, directory).exists():
                problems.append(f'{name}: no drawing for the {theme} theme')
    drawn = {path.name.split('.')[0] for path in directory.glob('*.png')}
    return problems + [f'{name}: not in icons.json' for name in sorted(drawn - set(icons))]


def find_drawing(name: str, theme: str, directory: Path) -> Path:
    """The drawing for a theme, if there is one, or that for both."""
    path = directory / f'{name}.{theme}.png'
    return path if path.exists() else directory / f'{name}.png'


def make_icon(path: Path, icon: dict, theme: str, colors: dict) -> Image.Image:
    """A drawing in the colors of a theme."""
    image = Image.open(path).convert('RGBA')
    width, height = icon.get('grid', GRID)
    if image.size != (width, height):
        raise IconError(f'{path.name}: is {image.width} by {image.height} pixels, not {width} by {height}')
    if icon['mode'] == 'tint':
        color = to_rgb(colors[icon['color']][theme])
    elif icon['mode'] == 'swap':
        swaps = {to_rgb(old): to_rgb(colors[new][theme]) for old, new in icon['colors'].items()}
    for y in range(height):
        for x in range(width):
            *pixel, alpha = image.getpixel((x, y))
            pixel = tuple(pixel)
            where = f'{path.name}: pixel {x},{y} (#{bytes(pixel).hex().upper()})'
            if alpha not in (0, 255):
                raise IconError(f'{where} is partly transparent')
            if not alpha or icon['mode'] == 'copy':
                continue
            if icon['mode'] == 'tint':
                if len(set(pixel)) > 1:
                    raise IconError(f'{where} is not gray')
                pixel = tint(pixel[0], color)
            else:
                if pixel not in swaps:
                    raise IconError(f'{where} is not one of the colors in icons.json')
                pixel = swaps[pixel]
            image.putpixel((x, y), (*pixel, alpha))
    return image


def to_rgb(color: str) -> tuple[int, ...]:
    return tuple(bytes.fromhex(color.removeprefix('#')))


def tint(gray: int, color: tuple[int, ...]) -> tuple[int, ...]:
    """Middle gray becomes the color, darker grays go towards black and lighter ones towards white."""
    if gray <= 128:
        return tuple(round(c * gray / 128) for c in color)
    return tuple(round(c + (255 - c) * (gray - 128) / 127) for c in color)


def get_height(icon: dict) -> int:
    """Its height on the page."""
    width, height = icon.get('grid', GRID)
    return icon['size'] // width * height


def is_same(path: Path, image: Image.Image) -> bool:
    """Compares the pixels, since versions of Pillow can write the same ones to different files."""
    if not path.exists():
        return False
    old = Image.open(path).convert('RGBA')
    return old.size == image.size and old.tobytes() == image.tobytes()


def make_preview(icons: dict, images: dict[tuple[str, str], Image.Image], colors: dict) -> Image.Image:
    """All icons on the backgrounds of both themes, enlarged and as they are on a page."""
    row, half = 76, 420
    sheet = Image.new('RGB', (half * len(THEMES), row * len(icons)))
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(14)
    for i, theme in enumerate(THEMES):
        x = i * half
        bg, ink, dim = (colors[name][theme] for name in ('bg', 'ink', 'dim'))
        draw.rectangle((x, 0, x + half, sheet.height), fill=bg)
        for j, (name, icon) in enumerate(icons.items()):
            image, y = images[name, theme], j * row
            scale = 60 // max(image.size)
            for left, size in (
                (16, (image.width * scale, image.height * scale)),
                (92, (icon['size'], get_height(icon))),
            ):
                shown = image.resize(size, Image.Resampling.NEAREST)
                sheet.paste(shown, (x + left, y + (row - size[1]) // 2), shown)
            used = icon.get('color') or ', '.join(icon.get('colors', {}).values())
            draw.text((x + 150, y + 19), name, fill=ink, font=font)
            draw.text((x + 150, y + 39), f'{icon["mode"]} {used}', fill=dim, font=font)
    return sheet


if __name__ == '__main__':
    try:
        main()
    except IconError as error:
        sys.exit(str(error))
