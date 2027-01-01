"""
Show pictures in the terminal, *e.g.* while drawing a new one: ``python -m xtl.cli.utilities.art --help``.
"""

from argparse import ArgumentParser
from random import randrange

from rich.console import Console

from xtl.cli.utilities.art import draw, get_names, to_text
from xtl.tui.terminal import get_look
from xtl_core.utils.encoding import replace_missing_characters


def main() -> None:
    parser = ArgumentParser(prog='python -m xtl.cli.utilities.art', description='Show pictures in the terminal')
    parser.add_argument('names', nargs='*', metavar='NAME', help=f'{", ".join(get_names())} (default: all)')
    parser.add_argument('--seed', help='any text, which always gives the same pictures (default: random)')
    parser.add_argument('--background', choices=('dark', 'light'), help='of the terminal (default: as in xtl.toml)')
    args = parser.parse_args()

    replace_missing_characters()
    console = Console(highlight=False)
    background = args.background or get_look().background
    for name in args.names or get_names():
        try:
            drawing = draw(name, args.seed or str(randrange(100_000)), background)
        except ValueError as e:
            parser.error(str(e))
        console.print(f'[bold]{name}[/]')
        for line in to_text(drawing, background):
            console.print(line, no_wrap=True)
        if drawing.caption:
            console.print(drawing.caption, markup=False)
        if drawing.seed:
            console.print(f'(seed {drawing.seed})', markup=False)
        console.print()


if __name__ == '__main__':
    main()
