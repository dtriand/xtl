"""
Base models for the tables of ``deposition.toml`` that sources and targets define.

A source's ``[source]`` table and a target's ``[target]`` table each carry a ``format``: the layout version of that
table, set by the plugin that owns it. When a plugin changes its table, it raises ``_current_version`` and registers
an upgrade step, so that a table in an older layout is upgraded when it's loaded::

    class Metadata(TargetMetadata):
        _current_version = '2.0.0'
        title: str | None = Option(default=None)

    @Metadata.upgrade_step(to='2.0.0')
    def _rename(data):  # 2.0.0 renamed `name` to `title`
        data['title'] = data.pop('name', None)
        return data

See :class:`~xtl_core.options.VersionedOptions` for the upgrade machinery.
"""

from typing import Any, ClassVar

from pydantic import ConfigDict, model_validator

from xtl_core.options import Option, VersionedOptions
from xtl_core.version_info import VersionInfo

__all__ = ['SourceOptions', 'TargetMetadata', 'VersionedTable']


class VersionedTable(VersionedOptions):
    """
    A table of ``deposition.toml`` with a ``format`` of its own.

    A table without a ``format`` is taken to be in the current layout. Unknown keys are errors.
    """

    model_config = ConfigDict(extra='forbid')  # a misspelt key is an error, not a silent no-op

    _version_path: ClassVar[str | None] = 'format'
    # A new plugin starts here; a subclass can raise it, never lower it
    _current_version: ClassVar[VersionInfo | str | None] = '1.0.0'

    format: str = Option(desc='Layout of this table; xtl upgrades older layouts when it loads them')

    # The default follows the subclass's current version, which a plain field default can't do
    @model_validator(mode='before')
    @classmethod
    def _default_format(cls, data: Any) -> Any:
        if isinstance(data, dict) and 'format' not in data and cls._current is not None:
            return {**data, 'format': cls._current.pep440}
        return data


class SourceOptions(VersionedTable):
    """Base of a source's options, the ``[source]`` table; a source subclasses it as its nested ``Options``."""


class TargetMetadata(VersionedTable):
    """Base of a target's metadata, the ``[target]`` table; a target subclasses it as its nested ``Metadata``."""
