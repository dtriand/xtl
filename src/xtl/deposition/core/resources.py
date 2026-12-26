"""
Files that validators need, such as a dictionary: downloaded once into the user cache directory and used from there,
or given as a local file instead (``validate --schema``).

A :class:`Resource` says where a file comes from; :func:`fetch` and :func:`local` give a :class:`ResourceFile`, the
file as used, with its version and checksum, which ``validate`` reports and records in the manifest.

A downloaded file is used for :attr:`Resource.max_age`, then downloaded again; if that fails, e.g. offline, the cached
copy is used, with a note saying so.
"""

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import platformdirs

from xtl.deposition.core.artifacts import sha256_file
from xtl.shared.dependencies import requires_extra

__all__ = ['Resource', 'ResourceError', 'ResourceFile', 'cache_dir', 'cif_dictionary_version', 'fetch', 'local']

_TIMEOUT = (10, 300)
"""Seconds to connect, and to wait for data, when downloading"""

# The version of a CIF dictionary, near its top: `_dictionary.version  5.420`
_DICTIONARY_VERSION = re.compile(r'^_dictionary\.version\s+[\'"]?([^\s\'"]+)', re.MULTILINE)
_VERSION_BYTES = 256 * 1024


class ResourceError(Exception):
    """A resource can't be had: no local file, and neither a download nor a cached copy."""


def cif_dictionary_version(path: Path) -> str | None:
    """The ``_dictionary.version`` of a CIF dictionary; ``None`` if it has none near its top."""
    with open(path, encoding='utf-8', errors='replace') as f:
        m = _DICTIONARY_VERSION.search(f.read(_VERSION_BYTES))
    return m[1] if m else None


@dataclass(frozen=True)
class Resource:
    """A file a validator needs, and where to get it."""

    name: str
    """Short name, e.g. ``mmcif_pdbx_v50``; the key in the manifest"""
    description: str
    """What it is, for people, e.g. ``PDBx/mmCIF dictionary``"""
    url: str
    """Where it is downloaded from"""
    filename: str
    """Its name in the cache"""
    version: Callable[[Path], str | None] = field(default=lambda path: None, compare=False)
    """How to read its version from the file"""
    max_age: timedelta = timedelta(days=30)
    """How long a downloaded copy is used before it's downloaded again"""


@dataclass(frozen=True)
class ResourceFile:
    """A resource as used: the file, its version and checksum, and where it came from."""

    resource: Resource
    path: Path
    version: str | None
    sha256: str
    origin: str
    """The URL it was downloaded from, or ``local file``"""
    fetched: datetime | None = None
    """When it was downloaded; ``None`` for a local file"""
    note: str | None = None
    """Something to know about it, e.g. that a cached copy is used because the download failed"""

    def describe(self) -> str:
        """One line for the report, e.g. ``PDBx/mmCIF dictionary mmcif_pdbx_v50 5.420, downloaded from … on …``."""
        version = f' {self.version}' if self.version else ', version unknown'
        if self.fetched is None:
            where = f'local file {self.path}'
        else:
            where = f'downloaded from {self.origin} on {self.fetched:%Y-%m-%d}, cached at {self.path}'
        return f'{self.resource.description} {self.resource.name}{version}, {where}'


def cache_dir() -> Path:
    """Where downloaded resources are kept: ``deposition`` in xtl's user cache directory."""
    return Path(platformdirs.user_cache_dir('xtl', appauthor=False)) / 'deposition'


def _download(url: str, path: Path) -> None:
    with requires_extra('extra'):
        import requests

    with requests.get(url, timeout=_TIMEOUT, stream=True) as response:
        response.raise_for_status()
        with open(path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=1 << 20):
                f.write(chunk)


def fetch(
    resource: Resource,
    *,
    cache: Path | None = None,
    download: Callable[[str, Path], None] = _download,
    now: datetime | None = None,
) -> ResourceFile:
    """
    The resource from the cache, downloaded first if it isn't there or is older than :attr:`Resource.max_age`.

    :param cache: the cache directory; :func:`cache_dir` if not given
    :param download: writes the file at a URL to a path; for tests
    :param now: the current time; for tests
    :raises ResourceError: if the download fails and there is no cached copy
    """
    cache = cache or cache_dir()
    now = now or datetime.now(timezone.utc)
    path = cache / resource.filename
    record_path = path.with_name(path.name + '.json')
    fetched = _fetched(record_path) if path.is_file() else None
    note = None
    if fetched is None or now - fetched > resource.max_age:
        cache.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + '.part')
        try:
            download(resource.url, partial)
            os.replace(partial, path)
        except Exception as e:  # requests' errors, OSError, …: all mean the cached copy, if any, has to do
            partial.unlink(missing_ok=True)
            if fetched is None:
                raise ResourceError(
                    f'cannot download the {resource.description} from {resource.url}: {e}; give a local copy with '
                    f'--schema'
                ) from e
            note = f'download failed ({e}); using the copy cached on {fetched:%Y-%m-%d}'
        else:
            fetched = now
            record_path.write_text(json.dumps({'url': resource.url, 'fetched': now.isoformat()}), encoding='utf-8')
    return ResourceFile(
        resource=resource,
        path=path,
        version=resource.version(path),
        sha256=sha256_file(path),
        origin=resource.url,
        fetched=fetched,
        note=note,
    )


def local(resource: Resource, path: str | Path) -> ResourceFile:
    """
    A local file standing in for the resource, e.g. from ``validate --schema``.

    :raises ResourceError: if there is no such file
    """
    path = Path(path)
    if not path.is_file():
        raise ResourceError(f'no {resource.description} at {path}')
    return ResourceFile(
        resource=resource, path=path, version=resource.version(path), sha256=sha256_file(path), origin='local file'
    )


def _fetched(record_path: Path) -> datetime | None:
    """When the cached copy was downloaded; ``None`` if that isn't recorded, so it's downloaded again."""
    try:
        return datetime.fromisoformat(json.loads(record_path.read_text(encoding='utf-8'))['fetched'])
    except (OSError, ValueError, KeyError, TypeError):
        return None
