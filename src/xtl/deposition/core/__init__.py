"""
The deposition workflow, independent of any source or target.

* :mod:`.protocols`: what sources, targets and validators implement
* :mod:`.findings`: findings, the waivers that accept them, and the report
* :mod:`.artifacts`: built files and their checksums
* :mod:`.manifest`: what each step ran on and how it went
* :mod:`.deposition`: the deposition directory and its TOML
* :mod:`.tables`: base models of the sources' and targets' tables in the TOML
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
from xtl.deposition.core.protocols import Bundle, Source, Target, Validator
from xtl.deposition.core.tables import SourceOptions, TargetMetadata, VersionedTable

__all__ = [
    'FORMAT',
    'MANIFEST_FORMAT',
    'Artifact',
    'ArtifactRecord',
    'Bundle',
    'DepositionConfig',
    'DepositionDir',
    'DepositionInfo',
    'FileRecord',
    'Finding',
    'Manifest',
    'Report',
    'Severity',
    'Source',
    'SourceOptions',
    'StaleDepositionError',
    'Step',
    'StepRecord',
    'Target',
    'TargetMetadata',
    'Validator',
    'VersionedTable',
    'Waiver',
    'plugin_version',
    'portable_path',
    'sha256_file',
]
