"""
The archive items a model's fields are written to, e.g. ``_diffrn_source.type`` in PDBx/mmCIF.

A field declares them with :func:`ModelOption`, one keyword per archive format; a target's writer reads them with
:func:`field_items` and :func:`item_values`, and handles what isn't a field-to-item match (keys between categories,
loops, derived values) itself. An item's category is its prefix (``_diffrn_source``), so a writer can group a
model's fields into rows without more annotation.
"""

import re
from collections.abc import Callable, Iterable
from enum import Enum
from typing import Any

from annotated_types import SupportsGe, SupportsGt, SupportsLe, SupportsLt
from pydantic import AfterValidator, BeforeValidator
from pydantic.fields import Deprecated, FieldInfo
from pydantic_core import PydanticUndefined

from xtl_core.options import Option, Options
from xtl_core.system.compatibility.py314 import sentinel

__all__ = ['ARCHIVES', 'ModelOption', 'category', 'field_items', 'item_values']

ARCHIVES: tuple[str, ...] = ('mmcif',)
"""The archive formats a field can name its item in, by the keyword of :func:`ModelOption`"""

_ITEMS = 'archive_items'
"""Key of the items in a field's ``json_schema_extra``"""

_PATTERNS = {'mmcif': re.compile(r'_[A-Za-z0-9_]+\.[A-Za-z0-9_\-\[\]]+')}
"""What an item looks like in each archive format"""

_UNSET: Any = sentinel('_UNSET')
"""An argument of :func:`ModelOption` that wasn't given, and so isn't passed on to ``Option()``"""

_Validator = AfterValidator | BeforeValidator


def ModelOption(
    default: Any = PydanticUndefined,
    *,
    # Archive items
    mmcif: str | None = None,
    # As in Option()
    default_factory: Callable[[], Any] | Callable[[dict[str, Any]], Any] | None = _UNSET,
    name: str | None = _UNSET,
    desc: str | None = _UNSET,
    examples: list[Any] | None = _UNSET,
    alias: str | None = _UNSET,
    exclude: bool | None = _UNSET,
    repr: bool = _UNSET,
    deprecated: Deprecated | str | bool | None = _UNSET,
    validate_default: bool | None = _UNSET,
    choices: Iterable[Any] | None = _UNSET,
    gt: SupportsGt | None = _UNSET,
    ge: SupportsGe | None = _UNSET,
    lt: SupportsLt | None = _UNSET,
    le: SupportsLe | None = _UNSET,
    multiple_of: float | None = _UNSET,
    allow_inf_nan: bool | None = _UNSET,
    max_digits: int | None = _UNSET,
    decimal_places: int | None = _UNSET,
    length: int | None = _UNSET,
    min_length: int | None = _UNSET,
    max_length: int | None = _UNSET,
    regex: str | re.Pattern[str] | None = _UNSET,
    path_exists: bool | None = _UNSET,
    path_is_file: bool | None = _UNSET,
    path_is_dir: bool | None = _UNSET,
    path_is_absolute: bool | None = _UNSET,
    cast_as: type | Callable[..., Any] | None = _UNSET,
    validator: _Validator | Iterable[_Validator] | None = _UNSET,
    strict: bool | None = _UNSET,
    formatter: Callable[..., Any] | None = _UNSET,
    extra: dict[str, Any] | None = None,
) -> Any:  # a `FieldInfo`, typed as the field's value, as `Option()`
    """
    An :func:`~xtl_core.options.Option` for a field of a domain model, with the archive items it's written to. The
    other arguments are those of :func:`~xtl_core.options.Option`, passed on only when given.

    :param default: the default value; none makes the field required, as for ``Option()``
    :param mmcif: the PDBx/mmCIF item, e.g. ``_diffrn_source.type``
    :param extra: further entries for the field's ``json_schema_extra``; a dict only, since the items are added to it
    :raises ValueError: if an item isn't of the form ``_category.item``
    """
    items = {'mmcif': mmcif}
    for archive, item in items.items():
        if item is not None and not _PATTERNS[archive].fullmatch(item):
            raise ValueError(f'{archive} item {item!r} is not of the form _category.item')
    meta: dict[str, Any] = dict(extra or {})
    if given_items := {archive: item for archive, item in items.items() if item is not None}:
        meta[_ITEMS] = given_items
    given: dict[str, Any] = {
        'default_factory': default_factory,
        'name': name,
        'desc': desc,
        'examples': examples,
        'alias': alias,
        'exclude': exclude,
        'repr': repr,
        'deprecated': deprecated,
        'validate_default': validate_default,
        'choices': choices,
        'gt': gt,
        'ge': ge,
        'lt': lt,
        'le': le,
        'multiple_of': multiple_of,
        'allow_inf_nan': allow_inf_nan,
        'max_digits': max_digits,
        'decimal_places': decimal_places,
        'length': length,
        'min_length': min_length,
        'max_length': max_length,
        'regex': regex,
        'path_exists': path_exists,
        'path_is_file': path_is_file,
        'path_is_dir': path_is_dir,
        'path_is_absolute': path_is_absolute,
        'cast_as': cast_as,
        'validator': validator,
        'strict': strict,
        'formatter': formatter,
    }
    return Option(default, extra=meta, **{key: value for key, value in given.items() if value is not _UNSET})


def _items_of(info: FieldInfo) -> dict[str, str]:
    extra = info.json_schema_extra
    items = extra.get(_ITEMS) if isinstance(extra, dict) else None
    return {str(k): str(v) for k, v in items.items()} if isinstance(items, dict) else {}


def _check_archive(archive: str) -> None:
    if archive not in ARCHIVES:
        raise ValueError(f'no archive format {archive!r}; the formats are: {", ".join(ARCHIVES)}')


def field_items(model: type[Options], archive: str) -> dict[str, str]:
    """
    The items a model's fields are written to in an archive format, by field name, in field order; fields without an
    item are left out.

    :param archive: one of :data:`ARCHIVES`, e.g. ``mmcif``
    :raises ValueError: for an unknown archive format
    """
    _check_archive(archive)
    return {name: items[archive] for name, info in model.model_fields.items() if archive in (items := _items_of(info))}


def item_values(instance: Options, archive: str) -> dict[str, Any]:
    """
    The values of an instance's fields by the items they're written to, for the fields that have one and a value;
    enums as their values.

    :param archive: one of :data:`ARCHIVES`, e.g. ``mmcif``
    :raises ValueError: for an unknown archive format
    """
    values = {}
    for name, item in field_items(type(instance), archive).items():
        value = getattr(instance, name)
        if value is not None:
            values[item] = value.value if isinstance(value, Enum) else value
    return values


def category(item: str) -> str:
    """The category of an item, e.g. ``_diffrn_source`` for ``_diffrn_source.type``."""
    return item.partition('.')[0]
