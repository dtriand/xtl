"""
Options of the Global Phasing programs, which read them from macro files: lines of
``keyword=value``, where ``#`` starts a comment.
"""

from collections.abc import Callable, Iterable, Mapping
from operator import attrgetter
from pathlib import Path
import re
import shlex
from typing import Any, ClassVar, get_args, get_origin

from pydantic import AfterValidator, ConfigDict, field_validator, model_validator
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from xtl_core.options import Option, Options
from xtl_core.system.compatibility.py310 import Self

MacroValue = str | int | float | bool
"""What a keyword can be set to."""

# Keys in the `extra` of an option, for what `GPhLOption()` and `GPhLArgument()` are given
ALIAS_TAG = '__xtl_gphl_alias__'
GROUP_TAG = '__xtl_gphl_group__'
ARGUMENT_TAG = '__xtl_gphl_argument__'
FORMATTER_TAG = '__xtl_gphl_formatter__'
PARSER_TAG = '__xtl_gphl_parser__'


def GPhLOption(
    default: Any = PydanticUndefined,
    *,
    alias: str | Iterable[str],
    group: str,
    formatter: Callable[[Any], str] | None = None,
    parser: Callable[[Any], Any] | None = None,
    **kwargs: Any,
) -> Any:  # typed as the field's value, as `Option()`
    """
    An :func:`~xtl_core.options.Option` that is written to a macro file. What it adds is
    stored in the ``extra`` of the option, so unlike the ``alias`` and ``formatter`` of
    :func:`~xtl_core.options.Option`, these have no part in ``to_dict()`` and the like.

    :param default: Default value for the option.
    :param alias: The keyword of the program, or several that are all set to the value of
        the option. Options with the same alias share it: their values are written one
        after the other, once all of them are given.
    :param group: The group of the macro file that the option belongs to, a key of
        :attr:`GPhLOptions.groups`.
    :param formatter: Formats the value for the macro file (default: :func:`format_value`).
    :param parser: Turns the value of the keyword into one that the option takes, where the
        program means something else by it. Not for options that share an alias.
    :param kwargs: The other arguments of :func:`~xtl_core.options.Option`.
    """

    def check_can_be_written(value: Any) -> Any:
        if value is not None:
            quote((formatter or format_value)(value))
        return value

    tags: dict[str, Any] = {ALIAS_TAG: [alias] if isinstance(alias, str) else list(alias), GROUP_TAG: group}
    if parser is not None:
        tags[PARSER_TAG] = parser
    return _option(default, tags, formatter, check_can_be_written, kwargs)


def GPhLArgument(
    default: Any = PydanticUndefined,
    *,
    flag: str,
    formatter: Callable[[Any], str] | None = None,
    **kwargs: Any,
) -> Any:
    """
    An :func:`~xtl_core.options.Option` that is given to the program as an argument, in the
    ``__args`` of the macro file: the flag and the value, for each item if it is a list.

    :param default: Default value for the option.
    :param flag: The flag of the program, *e.g.* ``-M``. Several options can have the same.
    :param formatter: Formats the value, or each item of a list (default:
        :func:`format_value`).
    :param kwargs: The other arguments of :func:`~xtl_core.options.Option`.
    """

    def check_can_be_written(value: Any) -> Any:
        for text in _argument_values(value, formatter):
            # NB: They are written within the quotes of `__args='...'`
            if not text.strip() or text.startswith('-') or any(char in text for char in '\'"\n'):
                raise ValueError(f'Not a value that can be given to the program with `{flag}`: {text!r}')
        return value

    return _option(default, {ARGUMENT_TAG: flag}, formatter, check_can_be_written, kwargs)


def _option(
    default: Any,
    tags: dict[str, Any],
    formatter: Callable[[Any], str] | None,
    check: Callable[[Any], Any],
    kwargs: dict[str, Any],
) -> Any:
    """An option with the tags in its ``extra``, and the check after its own validators."""
    # Part of the option, so that it also applies to nested options that are set later
    validators = kwargs.pop('validator', None) or []
    validators = list(validators) if isinstance(validators, Iterable) else [validators]
    kwargs['validator'] = [*validators, AfterValidator(check)]

    extra = {**(kwargs.pop('extra', None) or {}), **tags}
    if formatter is not None:
        extra[FORMATTER_TAG] = formatter
    if 'default_factory' not in kwargs:
        kwargs['default'] = default
    return Option(extra=extra, **kwargs)


def _argument_values(value: Any, formatter: Callable[[Any], str] | None) -> list[str]:
    """The value of an argument as text, or those of a list. Empty if there is none."""
    if value is None:
        return []
    return [(formatter or format_value)(item) for item in (value if isinstance(value, list) else [value])]


def format_value(value: Any) -> str:
    """
    A value as text for a macro file, without quotes: ``yes`` or ``no`` for a boolean, and
    the items of a list with spaces between them.
    """
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, Path):
        return value.as_posix()  # the programs don't run on Windows
    if isinstance(value, list | tuple):
        return ' '.join(format_value(item) for item in value)
    return str(value)


def quote(text: str, *, always: bool = False) -> str:
    """
    Put double quotes around a text that needs them (or ``always``). Variables in it, such
    as ``$autoPROC_home``, are still replaced by the program.
    """
    if '"' in text or '\n' in text:
        raise ValueError(f'a macro value cannot contain double quotes or line breaks: {text!r}')
    if always or not re.fullmatch(r'[\w.,:/+-]+', text, flags=re.ASCII):
        return f'"{text}"'
    return text


def read_macro(text: str) -> dict[str, str]:
    """
    The keywords of a macro file and their values as text, without quotes. The last value
    counts if a keyword is given more than once.
    """
    values = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        keyword, separator, value = line.strip().partition('=')
        try:
            words = shlex.split(value, comments=True)
        except ValueError as e:  # a quote that isn't closed
            raise ValueError(f'Line {number} of the macro cannot be read ({e}): {line!r}') from e
        if not separator or not re.fullmatch(r'\S+', keyword) or len(words) > 1:
            raise ValueError(f'Line {number} of the macro is not `keyword=value`: {line!r}')
        values[keyword] = words[0] if words else ''
    return values


def _is_list(annotation: Any) -> bool:
    return any(get_origin(item) is list for item in (annotation, *get_args(annotation)))


def _get(data: dict[str, Any], name: str) -> Any:
    """The value of an option, or of a nested one (``nested.name``)."""
    parent, _, child = name.rpartition('.')
    options = data.get(parent) if parent else data
    return options.get(child) if isinstance(options, dict) else getattr(options, child, None)


def _set(data: dict[str, Any], name: str, value: Any) -> None:
    """
    Set the value of an option, or of a nested one (``nested.name``). The nested options are
    replaced, not changed, since they belong to the caller.
    """
    parent, _, child = name.rpartition('.')
    if not parent:
        data[child] = value
        return
    options = data.get(parent, {})
    if isinstance(options, Options):
        given = {key: getattr(options, key) for key in options.model_fields_set}
        data[parent] = type(options)(**{**given, child: value})
    elif isinstance(options, dict):  # otherwise not valid, which pydantic reports
        data[parent] = {**options, child: value}


def _is_option(keywords: tuple[str, ...], extra_params: dict[str, MacroValue]) -> bool:
    """
    Whether the extra parameters do what the option of these keywords does: set all of them
    to the same value.
    """
    values = [extra_params[keyword] for keyword in keywords if keyword in extra_params]
    return len(values) == len(keywords) and all(value == values[0] for value in values)


def _has_option(keyword: str, fields: Iterable[str]) -> str:
    names = ', '.join(f'`{name}`' for name in fields)
    return f'`{keyword}` in `extra_params` has an option, set that instead: {names}'


def _read_keyword(keyword: str, fields: dict[str, FieldInfo], value: MacroValue) -> dict[str, Any]:
    """The values of the options behind a keyword, still to be validated."""
    if len(fields) > 1:
        parts = str(value).split()
        if len(parts) != len(fields):
            raise ValueError(f'`{keyword}` takes {len(fields)} values, not {len(parts)}: {value!r}')
        return dict(zip(fields, parts))
    ((name, field),) = fields.items()
    extra: Any = field.json_schema_extra
    if PARSER_TAG in extra:
        return {name: extra[PARSER_TAG](value)}
    return {name: value.split() if isinstance(value, str) and _is_list(field.annotation) else value}


class GPhLOptions(Options):
    """
    Base class for the options of a Global Phasing program. Options that are declared with
    :func:`GPhLOption` are written to the macro file as keywords, and so is what is in
    :attr:`extra_params`, for which there is no option. Those that are declared with
    :func:`GPhLArgument` are arguments of the program, which the macro file has too. They can
    be nested, one level deep, in fields that are :class:`~xtl_core.options.Options` themselves.

    A keyword in :attr:`extra_params` that does have an option sets that option when the
    options are created, so it is validated like any other value. Giving both is an error,
    and so is adding such a keyword later.
    """

    model_config = ConfigDict(extra='forbid')

    groups: ClassVar[dict[str, str]] = {}
    """The groups of the macro file, in order, and their headings."""

    extra_params: dict[str, MacroValue] = Option(
        default_factory=dict, desc='Any other parameters of the program and their values'
    )

    @classmethod
    def _fields(cls) -> dict[str, FieldInfo]:
        """The fields by name, with those of nested options as ``nested.name``."""
        fields = {}
        for name, field in cls.model_fields.items():
            if isinstance(field.annotation, type) and issubclass(field.annotation, Options):
                fields.update({f'{name}.{key}': value for key, value in field.annotation.model_fields.items()})
            else:
                fields[name] = field
        return fields

    @classmethod
    def _keywords(cls) -> dict[tuple[str, ...], dict[str, FieldInfo]]:
        """The options behind each keyword, or set of keywords."""
        keywords: dict[tuple[str, ...], dict[str, FieldInfo]] = {}
        for name, field in cls._fields().items():
            extra = field.json_schema_extra
            if isinstance(extra, dict) and ALIAS_TAG in extra:
                keywords.setdefault(tuple(extra[ALIAS_TAG]), {})[name] = field
        return keywords

    @classmethod
    def flat_names(cls) -> dict[str, str]:
        """
        The names of all options without nesting, and where they are: ``xds_njobs`` is
        ``xds.njobs``. The columns of CSV files and the like use these names.
        """
        return {name.replace('.', '_'): name for name in cls._fields()}

    @classmethod
    def flat_fields(cls) -> dict[str, FieldInfo]:
        """The fields of all options, by their names without nesting, see :meth:`flat_names`."""
        return {name.replace('.', '_'): field for name, field in cls._fields().items()}

    @classmethod
    def from_flat(cls, options: Mapping[str, Any]) -> Self:
        """
        Create the options from their names without nesting.

        :param options: The values by name, see :meth:`flat_names`.
        """
        names = cls.flat_names()
        unknown = [name for name in options if name not in names]
        if unknown:
            raise ValueError(f'unknown options: {", ".join(unknown)}')
        data: dict[str, Any] = {}
        for name, value in options.items():
            _set(data, names[name], value)
        return cls(**data)

    @model_validator(mode='before')
    @classmethod
    def _set_options_from_keywords(cls, data: Any) -> Any:
        if not isinstance(data, dict) or not isinstance(data.get('extra_params'), dict):
            return data
        data = {**data, 'extra_params': dict(data['extra_params'])}
        for keywords, fields in cls._keywords().items():
            given = [keyword for keyword in keywords if keyword in data['extra_params']]
            if not given:
                continue
            for name in fields:
                if _get(data, name) not in (None, []):
                    raise ValueError(f'`{name}` is given twice: also as `{given[0]}` in `extra_params`')
            if not _is_option(keywords, data['extra_params']):
                continue
            for name, value in _read_keyword(given[0], fields, data['extra_params'][given[0]]).items():
                _set(data, name, value)
            for keyword in given:
                del data['extra_params'][keyword]
        return data

    @field_validator('extra_params')
    @classmethod
    def _check_keywords(cls, extra_params: dict[str, MacroValue]) -> dict[str, MacroValue]:
        for keyword in extra_params:
            if not re.fullmatch(r'[^\s=\'"#]+', keyword):
                raise ValueError(f'not a keyword: {keyword!r}')
            if keyword == '__args':
                raise ValueError('`__args` is written by xtl; use the options for its contents')
        # NB: Only when assigned later, since they are taken out when the options are created
        for keywords, fields in cls._keywords().items():
            if _is_option(keywords, extra_params):
                raise ValueError(_has_option(keywords[0], fields))
        return extra_params

    @model_validator(mode='after')
    def _check_can_be_written(self) -> Self:
        self.assignments()
        return self

    def assignments(self) -> dict[str, dict[str, str]]:
        """
        The keywords and their values as in the macro file, by group. Options without a
        value are left out, and so are groups without any.
        """
        groups: dict[str, dict[str, str]] = {group: {} for group in self.groups}
        for keywords, fields in self._keywords().items():
            values = [attrgetter(name)(self) for name in fields]
            if any(value is None or value == [] for value in values):
                continue
            extras: list[Any] = [field.json_schema_extra for field in fields.values()]
            text = ' '.join(extra.get(FORMATTER_TAG, format_value)(value) for extra, value in zip(extras, values))
            for keyword in keywords:
                if keyword in self.extra_params:  # added to the dictionary, or the option was set later
                    raise ValueError(_has_option(keyword, fields))
                groups[extras[0][GROUP_TAG]][keyword] = quote(text, always=isinstance(values[0], Path))
        groups['extra_params'] = {keyword: quote(format_value(value)) for keyword, value in self.extra_params.items()}
        return {group: values for group, values in groups.items() if values}

    def args(self) -> list[str]:
        """The arguments of the program, in the order of the options."""
        args = []
        for name, field in self._fields().items():
            extra: Any = field.json_schema_extra
            if isinstance(extra, dict) and ARGUMENT_TAG in extra:
                for text in _argument_values(attrgetter(name)(self), extra.get(FORMATTER_TAG)):
                    args += [extra[ARGUMENT_TAG], text]
        return args

    def to_macro(self, args: Iterable[str] = ()) -> str:
        """
        The options as the contents of a macro file.

        :param args: Other arguments for the program, such as its sweeps, that go before
            those of :meth:`args`.
        """
        blocks = []
        words = [*args, *self.args()]
        if any("'" in word for word in words):
            raise ValueError(f'An argument of the program cannot contain single quotes: {words}')
        if words:
            line = ' '.join(quote(word) for word in words)
            blocks.append(f"### CLI arguments (including dataset definitions and macros)\n__args='{line}'\n")
        headings = {**self.groups, 'extra_params': 'Extra parameters'}
        for group, values in self.assignments().items():
            lines = [f'### {headings[group]}', *(f'{keyword}={value}' for keyword, value in values.items()), '']
            blocks.append('\n'.join(lines))
        return '\n'.join(blocks)

    @classmethod
    def from_macro(cls, macro: str | Path) -> Self:
        """
        The options in a macro file. Keywords without an option become
        :attr:`extra_params`, as text.

        :param macro: The path to the file as a :class:`~pathlib.Path`, or its contents as
            a string.
        """
        values = read_macro(macro.read_text(encoding='utf-8') if isinstance(macro, Path) else macro)
        args = shlex.split(values.pop('__args', ''))
        return cls(**cls._read_args(args), extra_params=values)

    @classmethod
    def _read_args(cls, args: list[str]) -> dict[str, Any]:
        """The options in the ``__args`` of a macro file."""
        return {}
