"""
Files built by targets, with checksums to tell whether they changed since.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ['Artifact', 'sha256_file']


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """The SHA-256 of a file in hex, read in chunks of ``chunk_size`` bytes."""
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Artifact:
    """A file built by a target, e.g. a model or structure-factor file."""

    path: Path
    """The file"""
    kind: str
    """What it is, e.g. ``model`` or ``structure-factors``"""
    sha256: str
    """Its SHA-256 when it was built"""

    @classmethod
    def from_file(cls, path: str | Path, kind: str) -> 'Artifact':
        """An artifact for an existing file, with the file's current checksum."""
        path = Path(path)
        return cls(path=path, kind=kind, sha256=sha256_file(path))

    def is_unchanged(self) -> bool:
        """Whether the file still exists, with the same contents."""
        return self.path.is_file() and sha256_file(self.path) == self.sha256

    def to_dict(self, relative_to: str | Path | None = None) -> dict[str, Any]:
        """
        :param relative_to: a directory to write the path relative to, e.g. the deposition's
        """
        path = self.path if relative_to is None else self.path.relative_to(relative_to)
        return {'path': path.as_posix(), 'kind': self.kind, 'sha256': self.sha256}
