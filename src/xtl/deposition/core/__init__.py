"""
The deposition workflow, independent of any source or target.

* :mod:`.protocols` -- what sources, targets and validators implement
* :mod:`.findings` -- findings, the waivers that accept them, and the report
* :mod:`.artifacts` -- built files and their checksums
"""

from xtl.deposition.core.artifacts import Artifact, sha256_file
from xtl.deposition.core.findings import Finding, Report, Severity, Waiver
from xtl.deposition.core.protocols import Bundle, Source, Target, Validator

__all__ = [
    'Artifact',
    'Bundle',
    'Finding',
    'Report',
    'Severity',
    'Source',
    'Target',
    'Validator',
    'Waiver',
    'sha256_file',
]
