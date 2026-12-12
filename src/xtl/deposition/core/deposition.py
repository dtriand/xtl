"""
The deposition directory: one deposition, from ``init`` to ``bundle``.

::

    my-deposition/
        deposition.toml   [deposition] target, source and inputs; [source]; [target]; [[waive]]
        out/              the files built by the target
        report.txt        the findings of the last step, for people
        report.json       the same, for programs
        manifest.json     what was built from what, and how each step went

The target and the source are chosen at ``init`` and recorded in the TOML, so every later step takes only the
directory. :class:`DepositionConfig` is the model of the TOML, and :class:`DepositionDir` gives access to the rest.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, TypeVar

import tomlkit
from pydantic import ConfigDict
from tomlkit.items import Table

from xtl import version as xtl_version
from xtl.deposition.core.artifacts import Artifact
from xtl.deposition.core.findings import Report, Waiver
from xtl.deposition.core.manifest import (
    ArtifactRecord,
    FileRecord,
    Manifest,
    ResourceRecord,
    Step,
    plugin_version,
    portable_path,
)
from xtl.deposition.core.metadata import render_table
from xtl.deposition.core.tables import SourceOptions, TargetMetadata
from xtl_core.options import Option, Options, VersionedOptions
from xtl_core.options.toml import with_comment
from xtl_core.version_info import VersionInfo

__all__ = ['FORMAT', 'DepositionConfig', 'DepositionDir', 'DepositionInfo', 'StaleDepositionError']

FORMAT = VersionInfo.from_str('1.0.0')
"""Layout version of the ``deposition.toml`` this xtl writes; raised only when the layout changes, with an upgrade
step for files in the older layout"""

_S = TypeVar('_S', bound=SourceOptions)
_T = TypeVar('_T', bound=TargetMetadata)


class StaleDepositionError(Exception):
    """The built files no longer match their inputs, or weren't built; ``build`` has to run again."""


class DepositionInfo(Options):
    """The ``[deposition]`` table: what is deposited where, from which files."""

    model_config = ConfigDict(extra='forbid')  # a misspelt key is an error, not a silent no-op

    format: str = Option(
        default=FORMAT.pep440, desc='Layout of this file; xtl upgrades older layouts when it loads them'
    )
    target: str = Option(min_length=1, desc='Archive to deposit to, e.g. "pdb"')
    source: str = Option(min_length=1, desc='Program the data come from, e.g. "phenix"')
    inputs: dict[str, str] = Option(
        default={}, desc="The source's input files by role; relative to this file if inside its directory"
    )


class DepositionConfig(VersionedOptions):
    """
    The deposition's TOML, ``deposition.toml``.

    The file's layout has a version of its own, ``deposition.format``, so that an older layout is upgraded when
    loaded. ``[source]`` and ``[target]`` are kept as plain tables here: their models belong to the source and the
    target named in ``[deposition]``, and carry a ``format`` of their own (see :mod:`.tables`).
    """

    model_config = ConfigDict(extra='forbid')  # a misspelt table is an error, not a silent no-op

    _version_path: ClassVar[str | None] = 'deposition.format'
    _current_version: ClassVar[VersionInfo | str | None] = FORMAT

    deposition: DepositionInfo = Option(desc='What is deposited where, from which files')
    source: dict[str, Any] = Option(default={}, desc="The source's options, checked by the source")
    target: dict[str, Any] = Option(default={}, desc="The target's metadata, checked by the target")
    # None rather than [] when there are none: TOML would write `waive = []`, and a [[waive]] added later would then
    #  be a duplicate key
    waive: list[Waiver] | None = Option(default=None, desc='Findings to accept, each with a reason')

    @property
    def waivers(self) -> list[Waiver]:
        """The ``[[waive]]`` tables; empty if there are none."""
        return self.waive or []

    def source_options(self, model: type[_S]) -> _S:
        """
        The ``[source]`` table, validated as the source's model; a table in an older format is upgraded first.

        :param model: the source's :attr:`~.protocols.Source.Options`
        """
        return model.from_dict(self.source)

    def target_metadata(self, model: type[_T]) -> _T:
        """
        The ``[target]`` table, validated as the target's model; a table in an older format is upgraded first.

        :param model: the target's :attr:`~.protocols.Target.Metadata`
        """
        return model.from_dict(self.target)


class DepositionDir:
    """A deposition directory; see the module's description for its layout. Creating one doesn't touch the disk."""

    # Names of the files and directories inside a deposition
    TOML = 'deposition.toml'
    OUT = 'out'
    MANIFEST = 'manifest.json'
    REPORT_TEXT = 'report.txt'
    REPORT_JSON = 'report.json'

    def __init__(self, path: str | Path):
        self.path = Path(path)
        """The deposition directory"""

    def __repr__(self) -> str:
        return f'{type(self).__name__}({str(self.path)!r})'

    @property
    def toml_path(self) -> Path:
        """The deposition's TOML."""
        return self.path / self.TOML

    @property
    def out_dir(self) -> Path:
        """Where the target writes the files it builds."""
        return self.path / self.OUT

    @property
    def manifest_path(self) -> Path:
        """The manifest, written by :meth:`record_build` and :meth:`record_step`."""
        return self.path / self.MANIFEST

    @classmethod
    def create(
        cls,
        path: str | Path,
        *,
        target: str,
        source: str,
        inputs: Mapping[str, str | Path],
        source_options: SourceOptions | Table | None = None,
        target_metadata: TargetMetadata | Table | None = None,
        exist_ok: bool = False,
    ) -> 'DepositionDir':
        """
        Create a deposition directory and write its TOML, with the fields' descriptions as comments; as ``init`` does.

        :param path: the directory; it and its parents are created if missing
        :param target: name of the target, e.g. ``pdb``
        :param source: name of the source, e.g. ``phenix``
        :param inputs: the source's input files, by role; written relative to the directory if inside it
        :param source_options: the ``[source]`` table to write, with its ``format``, as an instance or as rendered by
            :func:`~.metadata.render_table`; empty if not given
        :param target_metadata: the ``[target]`` table to write, likewise; ``init`` renders it with the source's hints
        :param exist_ok: whether to overwrite the TOML of an existing deposition
        :raises FileExistsError: if the directory already has a TOML and ``exist_ok`` is false
        """
        dep = cls(path)
        if dep.toml_path.exists() and not exist_ok:
            raise FileExistsError(f'{dep.toml_path} already exists')
        info = DepositionInfo(
            target=target, source=source, inputs={role: portable_path(p, dep.path) for role, p in inputs.items()}
        )
        doc = tomlkit.parse(DepositionConfig(deposition=info).to_toml(comments=True))
        # The plugins' tables are rendered on their own, since the config has them as plain dicts, without the
        #  descriptions of their fields
        for key, table in (('source', source_options), ('target', target_metadata)):
            if table is None:
                continue
            if not isinstance(table, Table):
                table = render_table(table)
            doc[key] = with_comment(table, DepositionConfig.model_fields[key].description)
        dep.path.mkdir(parents=True, exist_ok=True)
        dep.toml_path.write_text(tomlkit.dumps(doc), encoding='utf-8', newline='\n')
        return dep

    def load_config(self) -> DepositionConfig:
        """
        The TOML, validated; a file in an older layout is upgraded in memory, not on disk.

        :raises OptionsValidationError: if the TOML doesn't match :class:`DepositionConfig`
        """
        return DepositionConfig.from_toml(self.toml_path)

    def inputs(self, config: DepositionConfig | None = None) -> dict[str, Path]:
        """
        The source's input files by role, with relative paths resolved against the directory.

        :param config: the loaded TOML, to save reading it again
        """
        config = config or self.load_config()
        return {role: self.path / p for role, p in config.deposition.inputs.items()}

    def load_manifest(self) -> Manifest:
        """The manifest; an empty one before the first ``build``."""
        return Manifest.load(self.manifest_path)

    def save_manifest(self, manifest: Manifest) -> None:
        manifest.save(self.manifest_path)

    def record_build(self, artifacts: list[Artifact], *, passed: bool, source_cls: type, target_cls: type) -> Manifest:
        """
        Record a ``build`` in the manifest: the checksums of the inputs and the TOML as they are now, the built files
        and the versions of the software. The records of later steps are dropped.

        :param artifacts: the files the target built
        :param passed: whether the build passed
        :param source_cls: the source's class, for its version
        :param target_cls: the target's class, for its version
        :return: the manifest as written
        """
        config = self.load_config()
        manifest = self.load_manifest()
        manifest.inputs = {role: FileRecord.from_file(p, self.path) for role, p in self.inputs(config).items()}
        manifest.toml = FileRecord.from_file(self.toml_path, self.path)
        manifest.artifacts = [ArtifactRecord.from_artifact(a, self.path) for a in artifacts]
        manifest.versions = {
            'xtl': xtl_version.pep440,
            f'source:{config.deposition.source}': plugin_version(source_cls),
            f'target:{config.deposition.target}': plugin_version(target_cls),
        }
        manifest.record(Step.BUILD, passed)
        self.save_manifest(manifest)
        return manifest

    def record_step(self, step: Step, *, passed: bool, resources: dict[str, ResourceRecord] | None = None) -> Manifest:
        """
        Record that a step other than ``build`` ran; the records of later steps are dropped, except after ``check``.

        :param resources: the resources it used, e.g. the dictionary of ``validate``
        :return: the manifest as written
        :raises ValueError: for ``build``, which :meth:`record_build` records
        """
        if step is Step.BUILD:
            raise ValueError('use record_build() for the build step')
        manifest = self.load_manifest()
        manifest.record(step, passed, resources)
        self.save_manifest(manifest)
        return manifest

    def require_fresh_build(self) -> Manifest:
        """
        The manifest, if ``build`` passed and nothing changed since; ``validate`` and ``bundle`` call it first, and
        no waiver can override it.

        :raises StaleDepositionError: if ``build`` hasn't passed, or an input, the TOML or a built file changed
        """
        manifest = self.load_manifest()
        if not manifest.passed(Step.BUILD):
            raise StaleDepositionError(f'{self.path}: nothing built yet, or the last build failed; run build first')
        if changes := manifest.stale(self.path):
            listed = '\n'.join(f'  - {c}' for c in changes)
            raise StaleDepositionError(f'{self.path}: changed since the last build:\n{listed}\nrun build again')
        return manifest

    def write_report(self, report: Report) -> None:
        """Write the report to ``report.txt`` and ``report.json``, replacing the previous step's."""
        (self.path / self.REPORT_TEXT).write_text(report.to_text() + '\n', encoding='utf-8')
        (self.path / self.REPORT_JSON).write_text(report.to_json() + '\n', encoding='utf-8')
