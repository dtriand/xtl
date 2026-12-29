from enum import Enum
from pathlib import Path
from typing import Literal, Optional

from pydantic import model_validator

from xtl_core.options import Option, Options, VersionedOptions


class Color(Enum):
    RED = 'red'
    BLUE = 'blue'


class Inner(Options):
    """
    From its docstring, with :mod:`xtl.jobs`

    Not this.
    """

    ratio: float = Option(default=0.5, desc='A ``ratio``')
    color: Optional[Color] = Option(default=None, desc='A color')


class Outer(Options):
    count: int = Option(default=3, gt=1, lt=10, desc='How many')
    title: str = Option(default='None', desc='A title', alias='name')
    unit: str = Option(default='C', choices=('C', 'K'), desc='A unit')
    is_on: bool = Option(default=False, desc='A switch')
    mode: Literal['a', 'b'] = Option(default='a', desc='A mode')
    path: Optional[Path] = Option(default=None, desc='A path')
    tags: list[str] = Option(default_factory=list, desc='Some tags')
    sizes: list[int] = Option(default_factory=lambda: [1, 2], desc='Some sizes')
    table: dict[str, int] = Option(default_factory=dict, desc='A table')
    inner: Inner = Option(default=Inner())

    @model_validator(mode='after')
    def _path_or_tags(self):
        if self.path and self.tags:
            raise ValueError('Not both')
        return self


class Versioned(VersionedOptions):
    _version_path = 'version'
    _current_version = '1.2.0'

    version: str = Option(default='1.2.0')
    count: int = Option(default=1)
    name: str = Option(default='a')


TEXT = """\
# Mine
count = 4  # four
tags = ["x", "y"]

[inner]
# Half
ratio = 0.25
"""
