"""
The record of a run, and the file that holds it.
"""

from __future__ import annotations

from contextvars import ContextVar
from datetime import datetime, timezone
from enum import Enum
import json
import os
from pathlib import Path
import platform
import secrets
from typing import Any, Literal, Optional

from xtl_core.options import Option, Options
from xtl_core.system.os import get_hostname, get_username
from xtl_core.system.process import get_command, get_current_directory

from .artifacts import ArtifactRef

__all__ = ['RECORD_NAME', 'ErrorInfo', 'RunRecord', 'read_record']

RECORD_NAME = 'xtl-run.json'
"""File name of a run's record, in its job directory."""

SCHEMA_VERSION = 1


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
    directory: Optional[Path] = Option(
        default=None, desc='Job directory where the run happened, absolute and without symbolic links'
    )
    job: Optional[dict[str, Any]] = Option(
        default=None, desc='The job as it ran (JobData: class, ID and config), for Job.deserialize()'
    )
    env: dict[str, Any] = Option(
        default_factory=dict, desc='Command, directory, host, user, platform; Python, xtl and program versions'
    )
    inputs: list[ArtifactRef] = Option(default_factory=list, desc='Files the run read')
    outputs: list[ArtifactRef] = Option(default_factory=list, desc='Files the run wrote')
    metrics: dict[str, Any] = Option(default_factory=dict, desc='Scalars, by flat dotted keys')
    error: Optional[ErrorInfo] = Option(default=None, desc='Why the run failed')


current_run: ContextVar[Optional[str]] = ContextVar('xtl_current_run', default=None)
"""Run ID of the recorded run whose code is running: the parent of the runs it starts in the same process."""


def now() -> datetime:
    return datetime.now(timezone.utc)


def new_run_id() -> str:
    """A unique run ID: the UTC time to the second and 6 random hex digits, e.g. ``20261203T141502-a3f9c2``."""
    return f'{now():%Y%m%dT%H%M%S}-{secrets.token_hex(3)}'


def environment() -> dict[str, Any]:
    """Where a run happens: command, directory, host, user, platform, process ID, Python and xtl versions."""
    from xtl import __version__

    directory = get_current_directory()
    return {
        'command': get_command(),
        'cwd': str(directory) if directory is not None else None,
        'host': get_hostname(),
        'user': get_username(),
        'platform': platform.platform(),
        'pid': os.getpid(),
        'python': platform.python_version(),
        'xtl': __version__,
    }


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
