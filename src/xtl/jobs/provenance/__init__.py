"""
Provenance of job runs. A job whose class sets ``Job._provenance = True`` writes a record of each run,
``xtl-run.json``, in its job directory: what ran (the job's class and config), where and when, how it went, the files
it read and wrote, and its metrics. Records link up into a provenance graph: a run started by another (a step of a
:class:`~xtl.jobs.jobs.stepped.SteppedJob`, or a job that a job runs in its own pool) names it as its parent, and a file
that a run reads names the run that wrote it, if that run was recorded in the same process, or its record was loaded
with :func:`~xtl.jobs.provenance.artifacts.load_producers` (otherwise its SHA-256 still ties it to the record of the run
that wrote it).

Records follow the run record of the proposal for xtl projects, as far as it goes without projects: no named roots
(paths are absolute), no registrations, sweeps or shards.
"""

__all__ = [
    'RECORD_NAME',
    'ArtifactRef',
    'Column',
    'ErrorInfo',
    'JobRun',
    'JobSummary',
    'Outcome',
    'Report',
    'RunRecord',
    'artifact',
    'load_producers',
    'read_record',
]

from .artifacts import ArtifactRef, artifact, load_producers
from .records import RECORD_NAME, ErrorInfo, RunRecord, read_record
from .reports import Column, Report
from .runs import JobRun, JobSummary, Outcome
