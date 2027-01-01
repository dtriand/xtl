"""
Show pictures side by side: one of each, or all variants of some, *e.g.* the electron density of all amino acids.

    python -m xtl.cli.utilities.art.tools.gallery
    python -m xtl.cli.utilities.art.tools.gallery --today            # what is in the help now
    python -m xtl.cli.utilities.art.tools.gallery density
    python -m xtl.cli.utilities.art.tools.gallery density Phe Tyr --seed 42
    python -m xtl.cli.utilities.art.tools.gallery --all              # all variants of all pictures
"""

from argparse import ArgumentParser
from collections.abc import Callable, Iterable
from random import randrange
from typing import Any

from rich.columns import Columns
from rich.console import Console
from rich.text import Text

from xtl.cli.utilities.art import draw, get_names, get_seed, get_today, to_text
from xtl.cli.utilities.art.physics import BRAVAIS, FOLDS, ORBITALS, SHAPES, get_amino_acids
from xtl.cli.utilities.art.proteins import get_proteins
from xtl.cli.utilities.art.special import STATES
from xtl.tui.terminal import get_look
from xtl_core.utils.encoding import replace_missing_characters

VARIANTS: dict[str, tuple[str, Callable[[], Iterable[str | int]]]] = {
    'cake': ('age', lambda: range(1, 12)),
    'cat': ('state', lambda: STATES),
    'cell': ('bravais', lambda: BRAVAIS),
    'clusters': ('fold', lambda: FOLDS),
    'crystal': ('bravais', lambda: BRAVAIS),
    'density': ('residue', get_amino_acids),
    'orbital': ('orbital', lambda: ORBITALS),
    'powder': ('bravais', lambda: BRAVAIS),
    'protein': ('pdb_id', get_proteins),
    'saxs': ('shape', lambda: SHAPES),
}
"""For pictures with variants, the argument of their function that chooses one, and what it can be"""


def main() -> None:
    parser = ArgumentParser(
        prog='python -m xtl.cli.utilities.art.tools.gallery',
        description='Show pictures side by side: one of each, or all variants of one',
    )
    parser.add_argument('name', nargs='?', metavar='NAME', help=f'{", ".join(get_names())} (default: one of each)')
    parser.add_argument('variants', nargs='*', metavar='VARIANT', help='only these, e.g. Phe Tyr (default: all)')
    parser.add_argument('--all', action='store_true', help='all variants of all pictures')
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument('--seed', help='any text, which always gives the same pictures (default: random)')
    seeds.add_argument('--today', action='store_true', help='with the seed that the help has now')
    parser.add_argument('--background', choices=('dark', 'light'), help='of the terminal (default: as in xtl.toml)')
    args = parser.parse_args()

    if args.name and args.all:
        parser.error('--all is for all pictures, without a name')
    if args.name and args.name not in get_names():
        parser.error(f'no picture {args.name}, only {", ".join(get_names())}')
    choices = {str(variant).lower(): variant for variant in get_variants(args.name)}
    if unknown := [variant for variant in args.variants if variant.lower() not in choices]:
        parser.error(f'no {", ".join(unknown)}, only {", ".join(map(str, choices.values())) or "one variant"}')

    replace_missing_characters()
    console = Console(highlight=False)
    background = args.background or get_look().background
    seed = get_seed(get_today()) if args.today else args.seed or str(randrange(100_000))

    def make_picture(title: str, name: str, **options: Any) -> Text:
        drawing = draw(name, seed, background, **options)
        if options and drawing == draw(name, seed, background):
            title += ' *'
        return Text('\n').join([Text(title, 'bold'), Text(drawing.caption), *to_text(drawing, background), Text()])

    def make_variants(name: str, variants: Iterable[str | int]) -> list[Text]:
        return [make_picture(str(variant), name, **{VARIANTS[name][0]: variant}) for variant in variants]

    if args.name in VARIANTS:
        variants = [choices[variant.lower()] for variant in args.variants] or choices.values()
        pictures = {'': make_variants(args.name, variants)}
    elif args.name:
        pictures = {'': [make_picture(args.name, args.name)]}
    elif args.all:
        pictures = {name: make_variants(name, get_variants(name)) for name in VARIANTS}
        pictures['others'] = [make_picture(name, name) for name in get_names() if name not in VARIANTS]
    else:
        pictures = {'': [make_picture(name, name) for name in get_names()]}

    for title, group in pictures.items():
        if title:
            console.rule(title)
        console.print(Columns(group, padding=(0, 3)))
    if args.all or args.name in VARIANTS:
        console.print('* what this seed chooses')
    console.print(f'(seed {seed})', markup=False)


def get_variants(name: str | None) -> list[str | int]:
    """
    The variants of a picture. Empty if it has none.
    """
    return [*VARIANTS[name][1]()] if name in VARIANTS else []


if __name__ == '__main__':
    main()
