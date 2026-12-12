"""
The manifest of a deposition: what each step was run on and how it went.

``build`` records the checksums of the inputs and of the deposition's TOML, the files it built and the versions of
the software. The later steps compare these with the files as they are now, so that nothing is validated or bundled
that no longer matches its inputs.

Paths are stored as :func:`portable_path` writes them: relative to the deposition directory if inside it, so that the
directory can be moved, and absolute otherwise, e.g. for a refinement's files. The manifest's layout has a version of
its own, ``format``, so that a manifest written by an older xtl is upgraded when loaded.
"""

import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, packages_distributions, version
from pathlib import Path
from typing import ClassVar

from pydantic import ConfigDict

from xtl_core.options import Option, Options, VersionedOptions
from xtl_core.system.compatibility.py310 import StrEnum
from xtl_core.version_info import VersionInfo

from xtl.deposition.core.artifacts import Artifact, sha256_file

__all__ = [
    'MANIFEST_FORMAT',
    'ArtifactRecord',
    'FileRecord',
    'Manifest',
    'ResourceRecord',
    'Step',
    'StepRecord',
    'portable_path',
    'plugin_version',
]

MANIFEST_FORMAT = VersionInfo.from_str('1.0.0')
"""Layout version of the manifest this xtl writes; raised only when the layout changes, with an upgrade step for
manifests in the older layout"""


class Step(StrEnum):
    """The steps of the workflow after ``init``, in the order they run."""

    CHECK = 'check'
    BUILD = 'build'
    VALIDATE = 'validate'
    BUNDLE = 'bundle'


def portable_path(path: str | Path, root: str | Path) -> str:
    """``path`` relative to ``root`` if it's inside it, else absolute; with forward slashes either way."""
    path, root = Path(path).absolute(), Path(root).absolute()
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def plugin_version(cls: type) -> str | None:
    """
    The version of the installed package that provides a class, e.g. a source or target; ``None`` if unknown.

    Tried in order: the distribution that ships the class's top-level package; a distribution of the same name as
    that package, since editable installs aren't mapped to theirs; the package's ``__version__``.
    """
    top = cls.__module__.partition('.')[0]
    for dist in [*packages_distributions().get(top, []), top]:
        try:
            return version(dist)
        except PackageNotFoundError:
            continue
    module = sys.modules.get(top)
    v = getattr(module, '__version__', None)
    return v if isinstance(v, str) else None


class FileRecord(Options):
    """A file and its checksum when it was recorded."""

    model_config = ConfigDict(extra='forbid')

    path: str = Option(desc='Relative to the deposition if inside it, else absolute; with forward slashes')
    sha256: str = Option(desc='SHA-256 of the file when it was recorded')

    @classmethod
    def from_file(cls, path: str | Path, root: str | Path) -> 'FileRecord':
        """
        A record of the file as it is now.

        :param root: the deposition directory
        """
        return cls(path=portable_path(path, root), sha256=sha256_file(path))

    def resolve(self, root: str | Path) -> Path:
        """The file's path, with a relative one resolved against ``root``."""
        return Path(root) / self.path

    def is_unchanged(self, root: str | Path) -> bool:
        """Whether the file still exists, with the same contents."""
        path = self.resolve(root)
        return path.is_file() and sha256_file(path) == self.sha256


class ArtifactRecord(FileRecord):
    """A file built by the target, as recorded in the manifest."""

    kind: str = Option(desc='What the file is, e.g. "model" or "structure-factors"')

    @classmethod
    def from_artifact(cls, artifact: Artifact, root: str | Path) -> 'ArtifactRecord':
        """
        A record of an artifact, with the checksum it was built with.

        :param root: the deposition directory
        """
        return cls(path=portable_path(artifact.path, root), sha256=artifact.sha256, kind=artifact.kind)

    def to_artifact(self, root: str | Path) -> Artifact:
        """The artifact, with a relative path resolved against ``root``."""
        return Artifact(path=self.resolve(root), kind=self.kind, sha256=self.sha256)


class ResourceRecord(Options):
    """A resource a step used, e.g. the dictionary ``validate`` checked against."""

    model_config = ConfigDict(extra='forbid')

    version: str | None = Option(default=None, desc='Its version, if it says')
    sha256: str = Option(desc='SHA-256 of the file used')
    origin: str = Option(desc='The URL it was downloaded from, or "local file"')
    path: str = Option(desc='The file used, with forward slashes')


class StepRecord(Options):
    """How a step went the last time it ran."""

    model_config = ConfigDict(extra='forbid')

    passed: bool = Option(desc='Whether it passed: no unwaived errors, or with `strict` no unwaived warnings either')
    time: str = Option(desc='When it finished, in ISO 8601 (UTC)')
    resources: dict[str, ResourceRecord] = Option(default={}, desc='The resources it used, by name')


class Manifest(VersionedOptions):
    """What ``build`` was run on and what it built, and how each step went; saved as ``manifest.json``."""

    model_config = ConfigDict(extra='forbid')

    _version_path: ClassVar[str | None] = 'format'
    _current_version: ClassVar[VersionInfo | str | None] = MANIFEST_FORMAT

    format: str = Option(default=MANIFEST_FORMAT.pep440, desc='Layout of this manifest')
    versions: dict[str, str | None] = Option(
        default={}, desc="Versions of the software at build, e.g. {'xtl': ..., 'source:phenix': ..., 'target:pdb': ...}"
    )
    inputs: dict[str, FileRecord] = Option(default={}, desc="The source's input files at build, by role")
    toml: FileRecord | None = Option(default=None, desc="The deposition's TOML at build")
    artifacts: list[ArtifactRecord] = Option(default=[], desc='The files build wrote')
    steps: dict[Step, StepRecord] = Option(
        default={}, desc="The last run of each step; a step that hasn't run since the steps before it is missing"
    )

    def record(self, step: Step, passed: bool, resources: dict[str, ResourceRecord] | None = None) -> None:
        """
        Record that a step ran, with the current time and the resources it used. The records of the steps after it
        are dropped, since they ran on what it replaced; except after ``check``, which replaces nothing (changed
        inputs show up in :meth:`stale` instead).
        """
        if step is not Step.CHECK:
            order = list(Step)
            for later in order[order.index(step) + 1 :]:
                self.steps.pop(later, None)
        self.steps[step] = StepRecord(
            passed=passed, time=datetime.now(timezone.utc).isoformat(timespec='seconds'), resources=resources or {}
        )

    def passed(self, step: Step) -> bool:
        """Whether the step's last run passed."""
        record = self.steps.get(step)
        return record is not None and record.passed

    def built(self, root: str | Path) -> list[Artifact]:
        """
        The files ``build`` wrote, as artifacts.

        :param root: the deposition directory
        """
        return [a.to_artifact(root) for a in self.artifacts]

    def stale(self, root: str | Path) -> list[str]:
        """
        What changed since ``build``: inputs, the TOML or built files that differ or are gone, one line each; empty if
        nothing did, or if nothing was built yet.

        :param root: the deposition directory
        """
        changes = [f'input {role!r} ({r.path})' for role, r in self.inputs.items() if not r.is_unchanged(root)]
        if self.toml is not None and not self.toml.is_unchanged(root):
            changes.append(f'the TOML ({self.toml.path})')
        changes += [f'built file {a.path}' for a in self.artifacts if not a.is_unchanged(root)]
        return changes

    def save(self, path: str | Path) -> None:
        """Write the manifest as JSON to ``path``, replacing it."""
        self.to_json(path, overwrite=True, keep_file_ext=True, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> 'Manifest':
        """
        The manifest at ``path``; an empty one if there is none yet. A manifest in an older layout is upgraded.

        :raises OptionsValidationError: if the file doesn't match the model
        """
        path = Path(path)
        return cls.from_json(path) if path.is_file() else cls()
