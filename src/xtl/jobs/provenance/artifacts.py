"""
The files that runs read and wrote, and the runs that wrote them.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Any, Iterable, Optional

from xtl_core.options import Option, Options

if TYPE_CHECKING:
    from .records import RunRecord

__all__ = ['ArtifactRef', 'artifact', 'load_producers']

HASH_LIMIT = 256 * 2**20  # 256 MiB or 268 MB
"""Files larger than this (in bytes) are recorded by size and modification time only, without a SHA-256."""


class ArtifactRef(Options):
    """A file that a run read or wrote."""

    role: str = Option(..., desc="What the file is to the run, e.g. 'profile', 'batch', 'stdout'")
    path: Path = Option(..., desc='Absolute path of the file')
    sha256: Optional[str] = Option(default=None, desc='SHA-256 of its contents; None for directories and large files')
    size: Optional[int] = Option(default=None, desc='Size in bytes; None for directories')
    mtime: Optional[datetime] = Option(default=None, desc='Last modification time (UTC)')
    produced_by: Optional[str] = Option(default=None, desc='Run ID of the run that wrote it, if known')
    meta: dict[str, Any] = Option(default_factory=dict, desc='Small curated metadata')


_lock = threading.Lock()
_hashes: dict[tuple[Path, int, int], str] = {}
"""SHA-256 of files, by path, size and modification time, so that a file read by several runs is hashed once."""

_producers: dict[Path, tuple[str, Optional[str]]] = {}
"""The run that wrote a file, and the file's SHA-256 then, by path."""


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

    :param records: Records read with :func:`~xtl.jobs.provenance.records.read_record`.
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
