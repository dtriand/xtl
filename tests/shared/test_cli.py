from typing import Annotated

import pytest

from xtl.shared.cli import CLIFlags, get_cli_flags
from xtl_core.options import Option, Options, OptionsValidationError


class Settings(Options):
    size: Annotated[int | None, CLIFlags('-s', '--size', group='Sizes')] = Option(default=None, gt=0, desc='The size')
    names: Annotated[list[str], CLIFlags('--name')] = Option(default_factory=list)
    plain: int = Option(default=2)


class Child(Settings):
    pass


@pytest.mark.parametrize('cls', [Settings, Child])
def test_flags_of_a_field(cls):
    size, names, plain = (get_cli_flags(field) for field in cls.model_fields.values())
    assert (size.flags, size.group) == (('-s', '--size'), 'Sizes')
    assert (names.flags, names.group) == (('--name',), None)
    assert plain is None


def test_no_part_in_the_option():
    assert Settings.model_fields['size'].description == 'The size'
    assert Settings().to_dict() == {'size': None, 'names': [], 'plain': 2}
    assert '--size' not in str(Settings.model_json_schema())
    with pytest.raises(OptionsValidationError):
        Settings(size=0)


def test_around_a_part_of_the_type():
    class Misplaced(Options):
        size: Annotated[int, CLIFlags('--size')] | None = Option(default=None)
        items: list[Annotated[int, CLIFlags('--item')]] = Option(default_factory=list)

    for field in Misplaced.model_fields.values():
        with pytest.raises(TypeError, match='must be around the whole type'):
            get_cli_flags(field)


@pytest.mark.parametrize('flags', [['size'], ['-s', '--size/no-size'], ['']])
def test_not_a_flag(flags):
    with pytest.raises(ValueError, match='Not a flag'):
        CLIFlags(*flags)


def test_no_flags():
    with pytest.raises(ValueError, match='at least one flag'):
        CLIFlags(group='Sizes')
