"""
Provenance of job runs. A job whose class sets ``Job._provenance = True`` writes a record of each run,
``xtl-run.json``, in its job directory: what ran (the job's class and config), where and when, how it went, the files
it read and wrote, and its metrics. Records link up into a provenance graph: a run started by another (a step of a
:class:`~xtl.jobs.jobs.SteppedJob`, or a job that a job runs in its own pool) names it as its parent, and a file that
a run reads names the run that wrote it, if that run was recorded in the same process, or its record was loaded with
:func:`load_producers` (otherwise its SHA-256 still ties it to the record of the run that wrote it).

Records follow the run record of the proposal for xtl projects, as far as it goes without projects: no named roots
(paths are absolute), no registrations, sweeps or shards.
"""

from __future__ import annotations

from contextvars import ContextVar
from datetime import datetime, timezone
from enum import Enum
import getpass
import hashlib
import json
import os
from pathlib import Path
import platform
import secrets
import threading
from typing import Any, Iterable, Literal, Optional

from xtl_core.options import Option, Options

__all__ = ['RECORD_NAME', 'ArtifactRef', 'ErrorInfo', 'RunRecord', 'artifact', 'load_producers', 'read_record']

RECORD_NAME = 'xtl-run.json'
"""File name of a run's record, in its job directory."""

HASH_LIMIT = 256 * 2**20  # 256 MiB or 268 MB
"""Files larger than this (in bytes) are recorded by size and modification time only, without a SHA-256."""

SCHEMA_VERSION = 1


class ArtifactRef(Options):
    """A file that a run read or wrote."""

    role: str = Option(..., desc="What the file is to the run, e.g. 'profile', 'batch', 'stdout'")
    path: Path = Option(..., desc='Absolute path of the file')
    sha256: Optional[str] = Option(default=None, desc='SHA-256 of its contents; None for directories and large files')
    size: Optional[int] = Option(default=None, desc='Size in bytes; None for directories')
    mtime: Optional[datetime] = Option(default=None, desc='Last modification time (UTC)')
    produced_by: Optional[str] = Option(default=None, desc='Run ID of the run that wrote it, if known')
    meta: dict[str, Any] = Option(default_factory=dict, desc='Small curated metadata')


class ErrorInfo(Options):
    """Why a run failed."""

    type: str = Option(..., desc='Import path of the exception class')
    message: str = Option(..., desc='The exception message')

    @classmethod
    def from_exception(cls, error: BaseException) -> ErrorInfo:
        error_cls = type(error)
        return cls(type=f'{error_cls.__module__}.{error_cls.__qualname__}', message=str(error))


class RunRecord(Options):
    """The record of one run of a job."""

    schema_version: int = Option(default=SCHEMA_VERSION, desc='Version of the record schema')
    run_id: str = Option(..., desc='Unique ID of the run: UTC timestamp and a random suffix')
    parent_id: Optional[str] = Option(default=None, desc='Run ID of the run that started this one')
    kind: Literal['run', 'step'] = Option(default='run', desc="'step' for a step of a SteppedJob")
    slug: str = Option(..., desc='Short name of the run: its job class')
    status: Literal['running', 'succeeded', 'failed', 'cancelled'] = Option(..., desc='How the run went')
    started: datetime = Option(..., desc='When the run started (UTC)')
    finished: Optional[datetime] = Option(default=None, desc='When the run finished (UTC)')
    job: Optional[dict[str, Any]] = Option(
        default=None, desc='The job as it ran (JobData: class, ID and config), for Job.deserialize()'
    )
    env: dict[str, Any] = Option(default_factory=dict, desc='Host, user, platform, Python and xtl versions')
    inputs: list[ArtifactRef] = Option(default_factory=list, desc='Files the run read')
    outputs: list[ArtifactRef] = Option(default_factory=list, desc='Files the run wrote')
    metrics: dict[str, Any] = Option(default_factory=dict, desc='Scalars, by flat dotted keys')
    error: Optional[ErrorInfo] = Option(default=None, desc='Why the run failed')


current_run: ContextVar[Optional[str]] = ContextVar('xtl_current_run', default=None)
"""Run ID of the recorded run whose code is running: the parent of the runs it starts in the same process."""

_lock = threading.Lock()
_hashes: dict[tuple[Path, int, int], str] = {}
"""SHA-256 of files, by path, size and modification time, so that a file read by several runs is hashed once."""

_producers: dict[Path, tuple[str, Optional[str]]] = {}
"""The run that wrote a file, and the file's SHA-256 then, by path."""


def now() -> datetime:
    return datetime.now(timezone.utc)


def new_run_id() -> str:
    """A unique run ID: the UTC time to the second and 6 random hex digits, e.g. ``20261203T141502-a3f9c2``."""
    return f'{now():%Y%m%dT%H%M%S}-{secrets.token_hex(3)}'


def environment() -> dict[str, Any]:
    """Where a run happens: host, user, platform, process ID, Python and xtl versions."""
    from xtl import __version__

    try:
        user = getpass.getuser()
    except Exception:
        user = None
    return {
        'host': platform.node(),
        'user': user,
        'platform': platform.platform(),
        'pid': os.getpid(),
        'python': platform.python_version(),
        'xtl': __version__,
    }


def _sha256(path: Path, size: int, mtime_ns: int) -> str:
    key = (path, size, mtime_ns)
    with _lock:
        if key in _hashes:
            return _hashes[key]
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            digest.update(chunk)
    value = digest.hexdigest()
    with _lock:
        _hashes[key] = value
    return value


def artifact(path: Path | str, role: str, *, meta: dict[str, Any] | None = None) -> ArtifactRef:
    """
    A reference to a file for a record: its absolute path, size, modification time and SHA-256 (not for directories
    and files larger than :data:`HASH_LIMIT`), and the run that wrote it, if it was recorded in this process and the
    file hasn't changed since. A file that doesn't exist is referenced by its path only.

    :param path: The file.
    :param role: What the file is to the run.
    :param meta: Small curated metadata.
    """
    path = Path(path).resolve()
    ref = {'role': role, 'path': path, 'meta': meta or {}}
    try:
        stat = path.stat()
    except OSError:
        return ArtifactRef(**ref)
    ref['mtime'] = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
    if path.is_file():
        ref['size'] = stat.st_size
        if stat.st_size <= HASH_LIMIT:
            ref['sha256'] = _sha256(path, stat.st_size, stat.st_mtime_ns)
    with _lock:
        producer = _producers.get(path)
    if producer is not None and producer[1] == ref.get('sha256'):
        ref['produced_by'] = producer[0]
    return ArtifactRef(**ref)


def register_outputs(record: RunRecord) -> None:
    """
    Remember the run that wrote each output of a record, for the records of the runs that read them. An output that
    already names its producer (a run inside this one wrote it, e.g. a step) keeps it: a file names the run that
    wrote it, and that run's record names its parent.
    """
    with _lock:
        for output in record.outputs:
            if output.produced_by is None:
                _producers[output.path] = (record.run_id, output.sha256)


def load_producers(records: Iterable[RunRecord]) -> int:
    """
    Remember the runs that wrote the outputs of earlier records, e.g. of another command or process, so that the
    records of the runs that read those files name them (``produced_by``). An output names the run that wrote it: the
    one it names itself (a run inside the recorded one, e.g. a step), or else the recorded run. Outputs without a
    SHA-256 (directories, large files) aren't loaded, and neither are files whose producer is known already in this
    process. A file that has changed since its record names no producer, as with runs of this process.

    :param records: Records read with :func:`read_record`.
    :return: How many files got a producer.
    """
    loaded = 0
    with _lock:
        for record in records:
            for output in record.outputs:
                if output.sha256 is None or output.path in _producers:
                    continue
                _producers[output.path] = (output.produced_by or record.run_id, output.sha256)
                loaded += 1
    return loaded


def _jsonable(value: Any) -> Any:
    """What ``json`` can't write: paths and enums as strings, datetimes in ISO 8601, arrays and sets as lists."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    if hasattr(value, 'tolist'):  # numpy arrays and scalars
        return value.tolist()
    return str(value)


def write_record(record: RunRecord, directory: Path) -> Path:
    """
    Write a record to ``directory / xtl-run.json``, atomically (a temporary file, then renamed over it).

    :return: The record's path.
    """
    path = directory / RECORD_NAME
    temporary = directory / f'.{RECORD_NAME}.{secrets.token_hex(4)}.tmp'
    text = json.dumps(record.model_dump(mode='python'), indent=2, default=_jsonable, ensure_ascii=False)
    temporary.write_text(text + '\n', encoding='utf-8')
    os.replace(temporary, path)
    return path


def read_record(path: Path) -> RunRecord:
    """
    Read a record: an ``xtl-run.json`` file, or a directory that holds one.

    :raises FileNotFoundError: If there is no record.
    """
    path = Path(path)
    if path.is_dir():
        path = path / RECORD_NAME
    return RunRecord.from_dict(json.loads(path.read_text(encoding='utf-8')))
