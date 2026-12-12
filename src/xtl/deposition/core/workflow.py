"""
The steps of a deposition, as functions over its directory: ``init``, then ``check``, ``build``, ``validate`` and
``bundle``. The command line is a thin layer over them.

Each step after ``init`` reads the inputs again, applies the source's hints to the ``[target]`` table, and writes its
findings to the report, with the TOML's waivers applied. A step fails on an unwaived error, or with ``strict`` on an
unwaived warning too.

Metadata that a step needs and is still empty is an error from that step on, and is reported for information before
it: ``check`` and ``build`` fail on fields ``build`` needs, and only mention those for ``validate`` and ``bundle``.
"""

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from xtl.deposition.core.artifacts import Artifact
from xtl.deposition.core.deposition import DepositionDir, StaleDepositionError
from xtl.deposition.core.findings import Finding, Report, Severity
from xtl.deposition.core.inputs import map_inputs
from xtl.deposition.core.manifest import ResourceRecord, Step
from xtl.deposition.core.metadata import apply_hints, missing, render_table
from xtl.deposition.core.protocols import Bundle, Source, Target, Validator, metadata_model, options_model
from xtl.deposition.core.registry import PluginError, Registry, missing_models
from xtl.deposition.core.resources import ResourceError, ResourceFile, fetch, local
from xtl.deposition.core.tables import SourceOptions
from xtl.deposition.models.bundle import check_bundle

__all__ = ['IncompatiblePairError', 'build', 'bundle', 'check', 'init', 'require_compatible', 'validate']

_ORIGIN = 'deposition'
"""Origin of the findings of the workflow itself, e.g. missing metadata"""


class IncompatiblePairError(Exception):
    """The target requires domain models that the source doesn't provide."""


def require_compatible(source: type[Source], target: type[Target]) -> None:
    """
    :raises IncompatiblePairError: if the target requires models that the source doesn't provide, naming them
    """
    if lacking := missing_models(source, target):
        raise IncompatiblePairError(
            f'target {target.name!r} requires {", ".join(sorted(lacking))}, which source {source.name!r} '
            f'does not provide (it provides {", ".join(sorted(source.provides)) or "nothing"})'
        )


def _read(source: Source, source_cls: type[Source], inputs: Mapping[str, Path]) -> Bundle:
    """
    The source's bundle, checked against what it provides.

    :raises PluginError: if the bundle isn't what the source promised
    """
    bundle = source.read(inputs)
    if problems := check_bundle(bundle, source_cls.provides):
        raise PluginError(f'source {source_cls.name!r} read a bundle unlike what it provides: ' + '; '.join(problems))
    return bundle


def _keys(bundle: Bundle) -> dict[str, list[str]]:
    """The keys of the bundle's collections, e.g. the dataset ids, for the keyed tables of ``[target]``."""
    return {name: [str(k) for k in value] for name, value in bundle.items() if isinstance(value, Mapping)}


def _with_origin(findings: Iterable[Finding], origin: str) -> list[Finding]:
    """The findings, with ``origin`` for those that have none."""
    return [f if f.origin is not None else dataclasses.replace(f, origin=origin) for f in findings]


def init(
    directory: str | Path,
    *,
    target: str,
    source: str,
    files: Sequence[str | Path] = (),
    given: Mapping[str, str | Path] | None = None,
    options: SourceOptions | Mapping[str, Any] | None = None,
    registry: Registry | None = None,
    exist_ok: bool = False,
) -> DepositionDir:
    """
    Start a deposition: find the source's input files, read them, and write the TOML, with the ``[target]`` table
    filled in from what the files say, and a sub-table for each dataset (or other keyed item) the source read.

    :param directory: the deposition directory to create
    :param target: name of the target, e.g. ``pdb.mx``
    :param source: name of the source, e.g. ``phenix``
    :param files: input files, whose roles the source recognises (see :func:`.inputs.map_inputs`)
    :param given: input files by role, e.g. from flags
    :param options: the source's options, as its ``Options`` model or as a dict; the defaults if not given
    :param registry: the plugins; those of the installed packages if not given
    :param exist_ok: whether to overwrite the TOML of an existing deposition
    :raises UnknownPluginError: if there's no such source or target
    :raises PluginError: if one of them fails to load, or the source reads a bundle unlike what it provides
    :raises IncompatiblePairError: if the target requires models that the source doesn't provide
    :raises SourceError: if the input files can't be mapped to the source's roles, or the source can't read them
    :raises FileExistsError: if the directory already has a TOML and ``exist_ok`` is false
    """
    registry = registry or Registry.from_entry_points()
    source_cls, target_cls = registry.source(source), registry.target(target)
    require_compatible(source_cls, target_cls)
    if not isinstance(options, SourceOptions):
        options = options_model(source_cls).from_dict(dict(options or {}))
    inputs = map_inputs(source_cls, files, given)
    plugin = source_cls(options)
    bundle = _read(plugin, source_cls, inputs)
    return DepositionDir.create(
        directory,
        target=target,
        source=source,
        inputs=inputs,
        source_options=options,
        target_metadata=render_table(metadata_model(target_cls), plugin.hints(bundle), keys=_keys(bundle)),
        exist_ok=exist_ok,
    )


class _Session:
    """A deposition opened for a step: its plugins, its inputs read, and its metadata with the hints applied."""

    def __init__(self, dep: DepositionDir, registry: Registry | None):
        registry = registry or Registry.from_entry_points()
        self.dep = dep
        self.config = dep.load_config()
        self.source_cls = registry.source(self.config.deposition.source)
        self.target_cls = registry.target(self.config.deposition.target)
        require_compatible(self.source_cls, self.target_cls)
        self.source = self.source_cls(self.config.source_options(options_model(self.source_cls)))
        self.findings: list[Finding] = []
        self.bundle: Bundle | None = None

        inputs = dep.inputs(self.config)
        absent = {role: p for role, p in inputs.items() if not p.exists()}
        self.findings.extend(
            Finding(
                Severity.ERROR, 'deposition.input_missing', f'input file not found: {p}', where=role, origin=_ORIGIN
            )
            for role, p in absent.items()
        )
        metadata = self.config.target_metadata(metadata_model(self.target_cls))
        if not absent:
            self.bundle = _read(self.source, self.source_cls, inputs)
            metadata, hint_findings = apply_hints(metadata, self.source.hints(self.bundle), keys=_keys(self.bundle))
            self.findings.extend(self._in_table(_with_origin(hint_findings, _ORIGIN)))
        self.metadata = metadata
        self.target = self.target_cls(metadata)

    @staticmethod
    def _in_table(findings: Iterable[Finding]) -> list[Finding]:
        """Findings about metadata fields, located by their key in the TOML."""
        return [dataclasses.replace(f, where=f'target.{f.where}') if f.where else f for f in findings]

    def check(self, step: Step) -> list[Finding]:
        """
        Everything known to be wrong before ``step``: the findings so far, the source's and the target's checks, and
        the empty metadata, as errors for ``step`` and earlier steps, and for information after it.
        """
        findings = list(self.findings)
        if self.bundle is not None:
            findings.extend(_with_origin(self.source.check(self.bundle), f'source:{self.source_cls.name}'))
            findings.extend(_with_origin(self.target.check(self.bundle), f'target:{self.target_cls.name}'))
        steps = list(Step)
        for f in missing(self.metadata, Step.BUNDLE):
            assert f.needed_for is not None  # missing() only lists fields that some step needs
            error = steps.index(f.needed_for) <= steps.index(step)
            findings.append(
                Finding(
                    Severity.ERROR if error else Severity.INFO,
                    'metadata.missing',
                    f'{f.description or f.name} is empty; needed for {f.needed_for}',
                    where=f'target.{f.path}',
                    origin=_ORIGIN,
                )
            )
        return findings

    def report(self, findings: list[Finding]) -> Report:
        """The report of the findings, with the TOML's waivers and the target's defaults, written to the deposition."""
        report = Report(findings, self.config.waivers, default_waivers=list(self.target.default_waivers()))
        self.dep.write_report(report)
        return report


def check(dep: DepositionDir, *, strict: bool = False, registry: Registry | None = None) -> Report:
    """
    Check a deposition before building it: the inputs, the source's and the target's checks, and the metadata
    ``build`` needs.

    :param strict: whether unwaived warnings fail the step too
    :param registry: the plugins; those of the installed packages if not given
    """
    session = _Session(dep, registry)
    report = session.report(session.check(Step.BUILD))
    dep.record_step(Step.CHECK, passed=not report.failed(strict))
    return report


def build(dep: DepositionDir, *, strict: bool = False, registry: Registry | None = None) -> Report:
    """
    Check the deposition and, if that passes, build the target's files into ``out/``. Either way, the build is
    recorded in the manifest, so ``validate`` and ``bundle`` refuse until a build passes.

    :param strict: whether unwaived warnings fail the step too
    :param registry: the plugins; those of the installed packages if not given
    """
    session = _Session(dep, registry)
    report = session.report(session.check(Step.BUILD))
    artifacts: list[Artifact] = []
    passed = not report.failed(strict)
    if passed and session.bundle is not None:
        dep.out_dir.mkdir(exist_ok=True)
        artifacts = session.target.build(session.bundle, dep.out_dir)
    dep.record_build(artifacts, passed=passed, source_cls=session.source_cls, target_cls=session.target_cls)
    return report


def validate(
    dep: DepositionDir,
    *,
    strict: bool = False,
    schema: str | Path | None = None,
    registry: Registry | None = None,
) -> Report:
    """
    Run the target's validators on the built files, with the metadata ``validate`` needs.

    The resources the validators need, e.g. a dictionary, are downloaded into the cache the first time, or taken from
    ``schema``; each is reported, with its version, and recorded in the manifest.

    :param strict: whether unwaived warnings fail the step too
    :param schema: a local file standing in for the validators' schema or dictionary
    :param registry: the plugins; those of the installed packages if not given
    :raises StaleDepositionError: if no build passed, or something changed since
    :raises ResourceError: if a resource can't be had, or ``schema`` doesn't fit what the validators need
    """
    manifest = dep.require_fresh_build()
    session = _Session(dep, registry)
    findings = session.check(Step.VALIDATE)
    artifacts = manifest.built(dep.path)
    validators = session.target.validators()
    files = _resource_files(validators, schema)
    for f in files.values():
        findings.append(
            Finding(Severity.INFO, 'deposition.schema', f.describe(), where=f.resource.name, origin=_ORIGIN)
        )
        if f.note:
            findings.append(
                Finding(Severity.WARNING, 'deposition.schema_stale', f.note, where=f.resource.name, origin=_ORIGIN)
            )
    for validator in validators:
        needed = {r.name: files[r.name] for r in validator.resources}
        findings.extend(_with_origin(validator(artifacts, needed), f'validator:{validator.name}'))
    report = session.report(findings)
    records = {
        name: ResourceRecord(version=f.version, sha256=f.sha256, origin=f.origin, path=f.path.as_posix())
        for name, f in files.items()
    }
    dep.record_step(Step.VALIDATE, passed=not report.failed(strict), resources=records)
    return report


def _resource_files(validators: Sequence[Validator], schema: str | Path | None) -> dict[str, ResourceFile]:
    """
    The files of the resources the validators need, by name: downloaded or from the cache, or ``schema`` for the one
    resource they need.

    :raises ResourceError: if one can't be had, or ``schema`` is given for none or several resources
    """
    needed = {r.name: r for v in validators for r in v.resources}
    if schema is None:
        return {name: fetch(r) for name, r in needed.items()}
    if len(needed) != 1:
        listed = ', '.join(needed) or 'none'
        raise ResourceError(f'--schema stands in for one schema, but the validators need {len(needed)}: {listed}')
    (resource,) = needed.values()
    return {resource.name: local(resource, schema)}


def bundle(
    dep: DepositionDir, *, strict: bool = False, registry: Registry | None = None
) -> tuple[Report, Artifact | None]:
    """
    Package the built files for upload, with the metadata ``bundle`` needs. Never submits them.

    :param strict: whether unwaived warnings fail the step too
    :param registry: the plugins; those of the installed packages if not given
    :return: the report, and the package; ``None`` if the step failed
    :raises StaleDepositionError: if no build passed, something changed since, or ``validate`` hasn't passed since
        the last build
    """
    manifest = dep.require_fresh_build()
    if not manifest.passed(Step.VALIDATE):
        raise StaleDepositionError(f"{dep.path}: validate hasn't passed since the last build; run validate first")
    session = _Session(dep, registry)
    report = session.report(session.check(Step.BUNDLE))
    package = None
    if not report.failed(strict):
        package = session.target.bundle(manifest.built(dep.path), dep.out_dir)
    dep.record_step(Step.BUNDLE, passed=package is not None)
    return report, package
