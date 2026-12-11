"""
The deposition workflow, independent of any source or target.

* :mod:`.protocols`: what sources, targets and validators implement
* :mod:`.findings`: findings, the waivers that accept them, and the report
* :mod:`.artifacts`: built files and their checksums
* :mod:`.manifest`: what each step ran on and how it went
* :mod:`.deposition`: the deposition directory and its TOML
* :mod:`.tables`: base models of the sources' and targets' tables in the TOML
* :mod:`.inputs`: a source's input files by role, and how ``init`` maps files to them
* :mod:`.registry`: the installed sources and targets, found through entry points
* :mod:`.workflow`: the steps, ``init`` to ``bundle``, as functions over a deposition directory
* :mod:`.metadata`: what each step needs of a target's metadata, the source's hints for it, and the table ``init``
  writes
"""

from xtl.deposition.core.artifacts import Artifact, sha256_file
from xtl.deposition.core.deposition import FORMAT, DepositionConfig, DepositionDir, DepositionInfo, StaleDepositionError
from xtl.deposition.core.findings import Finding, Report, Severity, Waiver
from xtl.deposition.core.manifest import (
    MANIFEST_FORMAT,
    ArtifactRecord,
    FileRecord,
    Manifest,
    Step,
    StepRecord,
    plugin_version,
    portable_path,
)
from xtl.deposition.core.metadata import Hint, MetadataField, MetadataOption, apply_hints, missing, render_table, walk
from xtl.deposition.core.inputs import InputRole, SourceError, map_inputs
from xtl.deposition.core.registry import (
    SOURCES_GROUP,
    TARGETS_GROUP,
    PluginError,
    Registry,
    UnknownPluginError,
    family,
    missing_models,
)
from xtl.deposition.core.protocols import Bundle, Source, Target, Validator, metadata_model, options_model
from xtl.deposition.core.workflow import (
    IncompatiblePairError,
    build,
    bundle,
    check,
    init,
    require_compatible,
    validate,
)
from xtl.deposition.core.tables import SourceOptions, TargetMetadata, VersionedTable

__all__ = [
    'FORMAT',
    'MANIFEST_FORMAT',
    'SOURCES_GROUP',
    'TARGETS_GROUP',
    'Artifact',
    'ArtifactRecord',
    'Bundle',
    'DepositionConfig',
    'DepositionDir',
    'DepositionInfo',
    'FileRecord',
    'Finding',
    'Hint',
    'IncompatiblePairError',
    'InputRole',
    'Manifest',
    'MetadataField',
    'MetadataOption',
    'PluginError',
    'Registry',
    'Report',
    'Severity',
    'Source',
    'SourceError',
    'SourceOptions',
    'StaleDepositionError',
    'Step',
    'StepRecord',
    'Target',
    'TargetMetadata',
    'UnknownPluginError',
    'Validator',
    'VersionedTable',
    'Waiver',
    'apply_hints',
    'build',
    'bundle',
    'check',
    'family',
    'init',
    'map_inputs',
    'metadata_model',
    'missing',
    'missing_models',
    'options_model',
    'plugin_version',
    'portable_path',
    'render_table',
    'require_compatible',
    'sha256_file',
    'validate',
    'walk',
]
