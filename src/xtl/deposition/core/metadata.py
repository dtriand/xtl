"""
A target's metadata: which fields each step needs, the values a source extracts for them, and the ``[target]`` table
that ``init`` writes.

A target declares the fields of its :class:`~.tables.TargetMetadata` with :func:`MetadataOption`, an
:func:`~xtl_core.options.Option` that also takes the first step that needs the field, and the domain concept a source
can fill it from::

    class Diffraction(Options):
        beamline: str | None = MetadataOption(
            desc='Beamline', needed_for=Step.BUILD, concept='datasets[{key}].source.beamline'
        )

    class Metadata(TargetMetadata):
        title: str | None = MetadataOption(desc='Title of the entry', needed_for=Step.BUILD)
        diffraction: dict[str, Diffraction] = Option(default={}, desc='Per dataset, by name')

``{key}`` in a concept stands for the key of the innermost table the field is in, so one annotation covers every
dataset. A source gives :class:`Hint` values keyed by concept, e.g. ``datasets[native].source.beamline``, and never
needs to know the target's fields.

Every field of a metadata model has a default, ``None`` for those the user fills in: the TOML is filled in over
several runs, and a half-filled one has to load so that :func:`missing` can say what is left.
"""

import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from types import NoneType, UnionType
from typing import Any, TypeVar, Union, get_args, get_origin

import tomlkit
from annotated_types import SupportsGe, SupportsGt, SupportsLe, SupportsLt
from pydantic import AfterValidator, BeforeValidator, ConfigDict
from pydantic.fields import Deprecated, FieldInfo
from tomlkit.items import Table

from xtl.deposition.core.findings import Finding, Severity
from xtl.deposition.core.manifest import Step
from xtl_core.options import Option, Options
from xtl_core.options.toml import comment_text, toml_item, with_comment
from xtl_core.system.compatibility.py314 import sentinel

__all__ = ['Hint', 'MetadataField', 'MetadataOption', 'apply_hints', 'missing', 'render_table', 'walk']

_NEEDED_FOR = 'needed_for'
_CONCEPT = 'concept'
_KEY = '{key}'

_O = TypeVar('_O', bound=Options)

_UNSET: Any = sentinel('_UNSET')
"""An argument of :func:`MetadataOption` that wasn't given, and so isn't passed on to ``Option()``"""

_Validator = AfterValidator | BeforeValidator


class Hint(Options):
    """
    A value a source extracted for the target's metadata, e.g.
    ``Hint(value='I04', origin='image header', reliable=False)``.
    """

    model_config = ConfigDict(extra='forbid', frozen=True)

    value: Any = Option(desc="The value, before the target's field validates it")
    origin: str = Option(min_length=1, desc='Where it came from, for a person to read, e.g. "image header"')
    reliable: bool = Option(
        default=True,
        desc='Whether it can be used as it is. An unreliable hint is only a suggestion: init writes it commented out, '
        'and it never fills or overrides a field',
    )


def MetadataOption(
    default: Any = None,
    *,
    # Metadata annotations
    needed_for: Step | str | None = None,
    concept: str | None = None,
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
    An :func:`~xtl_core.options.Option` for a field of a target's metadata, with the annotations that :func:`missing`,
    :func:`apply_hints` and :func:`render_table` read. The default is ``None``, so that a TOML without the field still
    loads. The other arguments are those of :func:`~xtl_core.options.Option`, passed on only when given.

    :param default: the default value
    :param needed_for: the first step that needs a value, e.g. ``build``; ``None`` for a field that may stay empty
    :param concept: the domain concept a :class:`Hint` for it is keyed by, e.g. ``datasets[{key}].source.beamline``,
        where ``{key}`` is the key of the innermost table the field is in
    :param extra: further entries for the field's ``json_schema_extra``; a dict only, since the annotations are added
        to it
    :raises ValueError: if ``needed_for`` isn't a step
    """
    meta: dict[str, Any] = dict(extra or {})
    if needed_for is not None:
        meta[_NEEDED_FOR] = str(Step(needed_for))
    if concept is not None:
        meta[_CONCEPT] = concept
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


class MetadataField(Options):
    """
    A field of a metadata instance, as :func:`walk` yields it. The instance and the field are kept as references, so
    that the field can be read and set, and are left out when it's serialized.
    """

    # Steps as Step rather than their values, as callers compare them
    model_config = ConfigDict(extra='forbid', frozen=True, use_enum_values=False)

    path: str = Option(desc='Location in the table, by TOML keys, e.g. "diffraction.native.beamline"')
    owner: Options = Option(exclude=True, repr=False, desc='The model instance that has the field')
    name: str = Option(desc='Name of the field in the instance')
    info: FieldInfo = Option(exclude=True, repr=False, desc='The field')
    needed_for: Step | None = Option(default=None, desc='The first step that needs a value')
    concept: str | None = Option(
        default=None,
        desc='The concept a hint for it is keyed by, with {key} filled in, e.g. "datasets[native].source.beamline"',
    )

    @property
    def value(self) -> Any:
        return getattr(self.owner, self.name)

    @property
    def is_empty(self) -> bool:
        """Whether the field has no value yet: ``None`` or an empty string."""
        return self.value is None or self.value == ''

    @property
    def description(self) -> str | None:
        return self.info.description


def _extra(info: FieldInfo) -> dict[str, Any]:
    extra = info.json_schema_extra
    return extra if isinstance(extra, dict) else {}


def _toml_key(name: str, info: FieldInfo) -> str:
    return info.serialization_alias or name


def _without_none(annotation: Any) -> Any:
    """``X`` for ``X | None``; anything else as it is."""
    if get_origin(annotation) in (Union, UnionType):
        args = [a for a in get_args(annotation) if a is not NoneType]
        if len(args) == 1:
            return args[0]
    return annotation


def _model(annotation: Any) -> type[Options] | None:
    """The model of a nested table, ``M`` or ``M | None``."""
    annotation = _without_none(annotation)
    return annotation if isinstance(annotation, type) and issubclass(annotation, Options) else None


def _keyed_model(annotation: Any) -> type[Options] | None:
    """The model of a table keyed by name, ``dict[str, M]`` or ``dict[str, M] | None``."""
    annotation = _without_none(annotation)
    if get_origin(annotation) is dict and len(args := get_args(annotation)) == 2:
        return _model(args[1])
    return None


def _fields(model: type[Options]) -> Iterator[tuple[str, str, FieldInfo]]:
    """The serialized fields of a model: name, TOML key and field."""
    for name, info in model.model_fields.items():
        if not info.exclude:
            yield name, _toml_key(name, info), info


def walk(metadata: Options) -> Iterator[MetadataField]:
    """
    Every field of a metadata instance, through nested tables and tables keyed by name; the tables themselves are not
    yielded, only their fields.

    :raises ValueError: for a concept with ``{key}`` on a field that isn't in a keyed table
    """
    yield from _walk(metadata, '', None)


def _walk(options: Options, prefix: str, key: str | None) -> Iterator[MetadataField]:
    for name, toml_key, info in _fields(type(options)):
        path = f'{prefix}{toml_key}'
        value = getattr(options, name)
        if isinstance(value, Options):
            yield from _walk(value, f'{path}.', key)
            continue
        if isinstance(value, dict) and _keyed_model(info.annotation) is not None:
            for k, sub in value.items():
                yield from _walk(sub, f'{path}.{k}.', str(k))
            continue
        extra = _extra(info)
        concept = extra.get(_CONCEPT)
        if concept is not None and _KEY in concept:
            if key is None:
                raise ValueError(f'{path}: concept {concept!r} has {_KEY}, but the field is not in a keyed table')
            concept = concept.replace(_KEY, key)
        needed_for = extra.get(_NEEDED_FOR)
        yield MetadataField(
            path=path,
            owner=options,
            name=name,
            info=info,
            needed_for=None if needed_for is None else Step(needed_for),
            concept=concept,
        )


def missing(metadata: Options, step: Step | str) -> list[MetadataField]:
    """The empty fields that ``step`` or an earlier step needs, e.g. for ``build`` those needed by ``check`` too."""
    rank = list(Step).index(Step(step))
    return [
        f for f in walk(metadata) if f.needed_for is not None and list(Step).index(f.needed_for) <= rank and f.is_empty
    ]


def apply_hints(
    metadata: _O, hints: Mapping[str, Hint], *, keys: Mapping[str, Iterable[str]] | None = None
) -> tuple[_O, list[Finding]]:
    """
    The metadata with the reliable hints applied, and findings about them.

    A reliable hint fills an empty field, and replaces a value that differs from it: the values from the files win
    over typed ones, with a ``metadata.conflict`` warning naming both. Values are compared after the field validates
    them, so ``295`` and ``295.0`` agree. Unreliable hints change nothing.

    Findings:

    * ``metadata.conflict`` (warning): a typed value that a hint replaced
    * ``metadata.invalid_hint`` (warning): a hint the field doesn't accept; the field is left as it was
    * ``metadata.unknown_key`` (warning): a key in a keyed table that neither ``keys`` nor the hints know, e.g. a
      dataset the source didn't read; only for tables some keys of which are known

    :param keys: the keys of the bundle's collections, by name, e.g. ``{'datasets': ['native', 'peak']}``: the keyed
        tables whose concepts start with ``datasets[{key}]`` know these keys, also those the hints say nothing about
    :return: a copy of the metadata, and the findings
    """
    metadata, _, findings = _apply(metadata, hints, keys or {})
    return metadata, findings


def _apply(
    metadata: _O, hints: Mapping[str, Hint], keys: Mapping[str, Iterable[str]]
) -> tuple[_O, dict[str, Hint], list[Finding]]:
    """As :func:`apply_hints`, and also the hints used, by field path."""
    metadata = metadata.model_copy(deep=True)
    used: dict[str, Hint] = {}
    findings: list[Finding] = []
    for f in list(walk(metadata)):
        hint = hints.get(f.concept) if f.concept is not None else None
        if hint is None or not hint.reliable or hint.value is None:
            continue
        old, was_empty = f.value, f.is_empty
        try:
            setattr(f.owner, f.name, hint.value)  # validated on assignment, and left as it was on failure
        except ValueError as e:
            findings.append(
                Finding(
                    Severity.WARNING,
                    'metadata.invalid_hint',
                    f'{hint.origin} gives {hint.value!r}, which is not a valid value: {e}',
                    where=f.path,
                )
            )
            continue
        used[f.path] = hint
        if not was_empty and old != f.value:
            findings.append(
                Finding(
                    Severity.WARNING,
                    'metadata.conflict',
                    f'the TOML has {old!r}, but {hint.origin} gives {f.value!r}; using {f.value!r}',
                    where=f.path,
                )
            )
    findings.extend(_unknown_keys(metadata, hints, keys, ''))
    return metadata, used, findings


def _concepts(model: type[Options]) -> Iterator[str]:
    """The concepts of a model's fields with ``{key}``, through nested tables but not keyed ones."""
    for _, _, info in _fields(model):
        if (nested := _model(info.annotation)) is not None:
            yield from _concepts(nested)
        elif (concept := _extra(info).get(_CONCEPT)) is not None and _KEY in concept:
            yield concept


def _known_keys(model: type[Options], hints: Mapping[str, Hint], keys: Mapping[str, Iterable[str]]) -> list[str]:
    """
    The keys of a keyed table of ``model``: those of the bundle's collection its concepts are in, e.g. the dataset
    ids for ``datasets[{key}]...``, then any more that the hints know, in the order first found.
    """
    known: dict[str, None] = {}
    concepts = list(_concepts(model))
    for concept in concepts:
        collection, bracket, _ = concept.partition('[')
        if bracket and concept.startswith(f'{collection}[{_KEY}]') and collection in keys:
            known.update(dict.fromkeys(str(k) for k in keys[collection]))
    patterns = [
        re.compile('(?P<key>[^.\\[\\]]+)'.join(re.escape(part) for part in concept.split(_KEY))) for concept in concepts
    ]
    for path in hints:
        for pattern in patterns:
            if (m := pattern.fullmatch(path)) is not None:
                known.setdefault(m['key'])
    return list(known)


def _unknown_keys(
    options: Options, hints: Mapping[str, Hint], keys: Mapping[str, Iterable[str]], prefix: str
) -> Iterator[Finding]:
    for name, toml_key, info in _fields(type(options)):
        path = f'{prefix}{toml_key}'
        value = getattr(options, name)
        if isinstance(value, Options):
            yield from _unknown_keys(value, hints, keys, f'{path}.')
        elif isinstance(value, dict) and (model := _keyed_model(info.annotation)) is not None:
            known = _known_keys(model, hints, keys)
            for k, sub in value.items():
                if known and str(k) not in known:
                    yield Finding(
                        Severity.WARNING,
                        'metadata.unknown_key',
                        f'{k!r} is not one of the keys the source knows: {", ".join(known)}',
                        where=f'{path}.{k}',
                    )
                yield from _unknown_keys(sub, hints, keys, f'{path}.{k}.')


def _with_keys(
    model: type[Options], hints: Mapping[str, Hint], keys: Mapping[str, Iterable[str]], data: dict[str, Any]
) -> dict[str, Any]:
    """``data`` with an entry for each nested table, and one for each known key in keyed tables."""
    for name, toml_key, info in _fields(model):
        key = toml_key if toml_key in data else name
        if (nested := _model(info.annotation)) is not None:
            data[key] = _with_keys(nested, hints, keys, data.get(key) or {})
        elif (keyed := _keyed_model(info.annotation)) is not None:
            table = data.get(key) or {}
            for k in _known_keys(keyed, hints, keys):
                table.setdefault(k, {})
            data[key] = {k: _with_keys(keyed, hints, keys, sub) for k, sub in table.items()}
    return data


def render_table(
    metadata: Options | type[Options],
    hints: Mapping[str, Hint] | None = None,
    *,
    keys: Mapping[str, Iterable[str]] | None = None,
    comment: str | None = None,
) -> Table:
    """
    A table of ``deposition.toml`` as ``init`` writes it, for a person to fill in.

    * every field with its description as a comment
    * reliable hints as values, with the hint's origin in the comment
    * unreliable hints commented out, as suggestions to confirm
    * empty fields commented out, with the step that needs them
    * nested tables as sub-tables, and in a keyed table one sub-table per known key, e.g.
      ``[target.datasets.native]`` for every dataset the source read, whether or not it has hints for it

    :param metadata: the model, or an instance whose values are kept (unless a reliable hint replaces them)
    :param hints: values from the source, by concept
    :param keys: the keys of the bundle's collections, by name, e.g. ``{'datasets': ['native', 'peak']}`` (see
        :func:`apply_hints`)
    :param comment: the comment on the table's header line
    """
    hints, keys = hints or {}, keys or {}
    model = metadata if isinstance(metadata, type) else type(metadata)
    data = {} if isinstance(metadata, type) else metadata.to_dict()
    instance, used, _ = _apply(model.from_dict(_with_keys(model, hints, keys, data)), hints, keys)
    fields = {f.path: f for f in walk(instance)}
    return _commented(_render(instance, '', fields, used, hints), comment)


def _render(
    options: Options,
    prefix: str,
    fields: Mapping[str, MetadataField],
    used: Mapping[str, Hint],
    hints: Mapping[str, Hint],
) -> Table:
    table = tomlkit.table()
    tables: list[tuple[str, Table]] = []
    for name, toml_key, info in _fields(type(options)):
        path = f'{prefix}{toml_key}'
        value = getattr(options, name)
        description = comment_text(info.description) if info.description else ''
        # Sub-tables go after the values, so that no value ends up under a sub-table's header
        if isinstance(value, Options):
            tables.append((toml_key, _commented(_render(value, f'{path}.', fields, used, hints), description)))
            continue
        if isinstance(value, dict) and _keyed_model(info.annotation) is not None:
            keyed = tomlkit.table(is_super_table=not description)
            for k, sub in value.items():
                keyed.add(str(k), _render(sub, f'{path}.{k}.', fields, used, hints))
            tables.append((toml_key, _commented(keyed, description)))
            continue
        f = fields[path]
        if (hint := used.get(path)) is not None:
            table.add(toml_key, toml_item(value, _join(description, f'from {hint.origin}')))
        elif not f.is_empty:
            table.add(toml_key, toml_item(value, description))
        elif f.concept is not None and (hint := hints.get(f.concept)) is not None and hint.value is not None:
            suggestion = toml_item(hint.value).as_string()
            table.add(
                tomlkit.comment(
                    f'{toml_key} = {suggestion}  # {_join(description, f"suggested by {hint.origin}, to confirm")}'
                )
            )
        else:
            needed = f'needed for {f.needed_for}' if f.needed_for is not None else ''
            note = _join(description, needed)
            table.add(tomlkit.comment(f'{toml_key} = ...' + (f'  # {note}' if note else '')))
    for toml_key, sub in tables:
        table.add(toml_key, sub)
    return table


def _commented(table: Table, comment: str | None) -> Table:
    """The table, with a comment on its header line if there is any text."""
    with_comment(table, comment)
    return table


def _join(*parts: str) -> str:
    return '; '.join(p for p in parts if p)
