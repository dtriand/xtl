"""
The sources and targets that are installed, found through entry points.

A package registers its plugins in its ``pyproject.toml``, by name, under the entry-point groups ``xtl.deposition.sources``
and ``xtl.deposition.targets``::

    [project.entry-points."xtl.deposition.targets"]
    "pdb.mx" = "my_package.targets.pdb:PDBMXTarget"

A target's name is its archive and its method, joined by a dot (e.g. ``pdb.mx``); the targets of one archive form a
family. A plugin is imported when it's first used, so one that fails to import only fails what uses it.
"""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points
from typing import Any, cast

from xtl.deposition.core.inputs import ROLE, InputRole, flag
from xtl.deposition.core.protocols import Source, Target
from xtl.deposition.core.tables import SourceOptions, TargetMetadata

__all__ = [
    'SOURCES_GROUP',
    'TARGETS_GROUP',
    'PluginError',
    'Registry',
    'UnknownPluginError',
    'family',
    'missing_models',
]

SOURCES_GROUP = 'xtl.deposition.sources'
"""Entry-point group of the sources"""
TARGETS_GROUP = 'xtl.deposition.targets'
"""Entry-point group of the targets"""

_NAME = re.compile(r'[a-z][a-z0-9_-]*(\.[a-z][a-z0-9_-]*)*')


class PluginError(Exception):
    """A plugin that can't be imported, is registered twice, or doesn't implement its protocol."""


class UnknownPluginError(LookupError):
    """No plugin is registered by that name."""


def family(name: str) -> str:
    """The family of a target, the part of its name before the first dot, e.g. ``pdb`` for ``pdb.mx``."""
    return name.partition('.')[0]


def missing_models(source: type[Source], target: type[Target]) -> frozenset[str]:
    """The domain models the target requires and the source doesn't provide; empty if the pair fits."""
    return target.requires - source.provides


@dataclass(frozen=True)
class _Kind:
    """What a plugin of one kind has to have."""

    label: str
    """``source`` or ``target``, for messages"""
    group: str
    models: str
    """Name of the class attribute with the domain models, ``provides`` or ``requires``"""
    table: str
    """Name of the nested model of its TOML table, ``Options`` or ``Metadata``"""
    table_base: type
    methods: tuple[str, ...]


_SOURCE = _Kind('source', SOURCES_GROUP, 'provides', 'Options', SourceOptions, ('identify', 'read', 'check', 'hints'))
_TARGET = _Kind(
    'target',
    TARGETS_GROUP,
    'requires',
    'Metadata',
    TargetMetadata,
    ('validators', 'default_waivers', 'check', 'build', 'bundle'),
)


def _problems(cls: Any, name: str, kind: _Kind) -> list[str]:
    """What keeps a class from being the plugin registered as ``name``; empty if nothing."""
    if not isinstance(cls, type):
        return [f'is not a class, but {type(cls).__name__}']
    problems = []
    if getattr(cls, 'name', None) != name:
        problems.append(f'has name {getattr(cls, "name", None)!r}, not the name it is registered by')
    models = getattr(cls, kind.models, None)
    if not (isinstance(models, frozenset) and all(isinstance(m, str) for m in models)):
        problems.append(f'has no `{kind.models}` frozenset of model names')
    table = getattr(cls, kind.table, None)
    if not (isinstance(table, type) and issubclass(table, kind.table_base)):
        problems.append(f'has no `{kind.table}` model subclassing {kind.table_base.__name__}')
    problems.extend(f'has no `{m}()` method' for m in kind.methods if not callable(getattr(cls, m, None)))
    if kind is _SOURCE:
        problems.extend(_input_problems(cls, table if isinstance(table, type) else None))
    return problems


_INIT_FLAGS = {'output', 'force', 'help'}
"""Names of ``init``'s own options, which an input role can't take"""


def _input_problems(cls: type, options: type | None) -> list[str]:
    """What's wrong with a source's input roles, which become flags of ``init`` next to its own and the options'."""
    inputs = getattr(cls, 'inputs', None)
    if not (isinstance(inputs, dict) and inputs and all(isinstance(r, InputRole) for r in inputs.values())):
        return ['has no `inputs` dict of InputRole by role']
    problems = [
        f'has input role {r!r}, not a valid name (lowercase, digits and _)' for r in inputs if not ROLE.fullmatch(r)
    ]
    taken = _INIT_FLAGS | (set(getattr(options, 'model_fields', {})) if options is not None else set())
    problems += [f'has input role {r!r}, whose flag {flag(r)} is taken' for r in inputs if r in taken]
    return problems


class Registry:
    """
    The sources and targets by name. Each is imported, and checked against its protocol, when first looked up.

    Plugins are usually found with :meth:`from_entry_points`; giving them directly is for tests and for use from
    Python.
    """

    def __init__(
        self,
        sources: Mapping[str, EntryPoint | type] | None = None,
        targets: Mapping[str, EntryPoint | type] | None = None,
    ):
        self._entries: dict[_Kind, dict[str, EntryPoint | type | PluginError]] = {
            _SOURCE: dict(sources or {}),
            _TARGET: dict(targets or {}),
        }
        self._loaded: dict[tuple[_Kind, str], type | PluginError] = {}

    @classmethod
    def from_entry_points(cls) -> 'Registry':
        """The plugins of the installed packages. A name registered by more than one package fails when used."""
        registry = cls()
        for kind in (_SOURCE, _TARGET):
            found: dict[str, list[EntryPoint]] = {}
            for ep in entry_points(group=kind.group):
                found.setdefault(ep.name, []).append(ep)
            for name, eps in found.items():
                if len(eps) == 1:
                    registry._entries[kind][name] = eps[0]
                    continue
                by = ', '.join(ep.value for ep in eps)
                registry._entries[kind][name] = PluginError(
                    f'{kind.label} {name!r} is registered more than once, by {by}'
                )
        return registry

    @property
    def source_names(self) -> list[str]:
        """Names of the registered sources, sorted; including those that fail to load."""
        return sorted(self._entries[_SOURCE])

    @property
    def target_names(self) -> list[str]:
        """Names of the registered targets, sorted; including those that fail to load."""
        return sorted(self._entries[_TARGET])

    def source(self, name: str) -> type[Source]:
        """
        The source registered as ``name``.

        :raises UnknownPluginError: if there is none, with the names there are
        :raises PluginError: if it fails to import, is registered twice, or doesn't implement :class:`.Source`
        """
        return cast('type[Source]', self._load(_SOURCE, name))

    def target(self, name: str) -> type[Target]:
        """
        The target registered as ``name``, e.g. ``pdb.mx``.

        :raises UnknownPluginError: if there is none, with the names there are
        :raises PluginError: if it fails to import, is registered twice, or doesn't implement :class:`.Target`
        """
        return cast('type[Target]', self._load(_TARGET, name))

    def sources(self) -> tuple[dict[str, type[Source]], dict[str, PluginError]]:
        """All the sources that load, and the errors of those that don't, by name."""
        return self._load_all(_SOURCE, self.source)

    def targets(self) -> tuple[dict[str, type[Target]], dict[str, PluginError]]:
        """All the targets that load, and the errors of those that don't, by name."""
        return self._load_all(_TARGET, self.target)

    def _load_all(self, kind: _Kind, load: Callable[[str], Any]) -> tuple[dict[str, Any], dict[str, PluginError]]:
        loaded, errors = {}, {}
        for name in sorted(self._entries[kind]):
            try:
                loaded[name] = load(name)
            except PluginError as e:
                errors[name] = e
        return loaded, errors

    def _load(self, kind: _Kind, name: str) -> type:
        # A failure is kept too, so that it isn't imported again
        if (kind, name) not in self._loaded:
            self._loaded[kind, name] = self._import(kind, name)
        result = self._loaded[kind, name]
        if isinstance(result, PluginError):
            raise result
        return result

    def _import(self, kind: _Kind, name: str) -> type | PluginError:
        entries = self._entries[kind]
        if name not in entries:
            known = ', '.join(sorted(entries)) or 'none'
            raise UnknownPluginError(f'no {kind.label} {name!r}; the {kind.label}s are: {known}')
        entry = entries[name]
        if isinstance(entry, PluginError):
            return entry
        if not _NAME.fullmatch(name):
            return PluginError(f'{kind.label} {name!r}: not a valid name (lowercase, with dots between parts)')
        if isinstance(entry, EntryPoint):
            try:
                cls = entry.load()
            except Exception as e:  # anything a plugin's import raises
                error = PluginError(f'{kind.label} {name!r} ({entry.value}) failed to import: {type(e).__name__}: {e}')
                error.__cause__ = e
                return error
            where = f' ({entry.value})'
        else:
            cls, where = entry, ''
        if problems := _problems(cls, name, kind):
            return PluginError(f'{kind.label} {name!r}{where} ' + '; '.join(problems))
        return cls
