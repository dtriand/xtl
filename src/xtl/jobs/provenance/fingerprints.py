"""
Fingerprints, which recognise files that are too large to be read whole.
"""

from __future__ import annotations

import abc
import hashlib
import os
from pathlib import Path
from typing import Any, ClassVar

from xtl_core.options import Option, Options

__all__ = ['Fingerprint', 'FingerprintMethod', 'SampledSHA256']


class Fingerprint(Options):
    """
    What a file looked like to a method that doesn't read all of it. Two fingerprints can be compared only if their
    method and parameters are the same.
    """

    method: str = Option(..., desc="Name of the method, e.g. 'sampled-sha256'")
    value: str = Option(..., desc='What the method gave for the file')
    params: dict[str, Any] = Option(
        default_factory=dict, desc='All parameters of the method, which are enough to compute the value again'
    )

    def matches(self, path: Path | str) -> bool | None:
        """
        Compute the fingerprint of a file again, and compare it with this one.

        :param path: The file.
        :return: Whether they are the same; None if that can't be told, since this version of xtl doesn't know the
            method or its parameters.
        :raises OSError: If the file can't be read.
        """
        method_cls = _METHODS.get(self.method)
        if method_cls is None:
            return None
        try:
            method = method_cls(**self.params)
        except (ValueError, TypeError):
            return None
        if method.to_dict() != self.params:
            # NB: E.g. one that was added later, or that the record lacks
            return None
        return method.compute(Path(path)) == self.value


class FingerprintMethod(Options, abc.ABC):
    """
    A way to compute fingerprints. Its options are its parameters, which are recorded with each fingerprint. So they
    hold no absolute paths, and if the method changes, it gets a new name.
    """

    name: ClassVar[str]
    """Name of the method in records"""

    @abc.abstractmethod
    def compute(self, path: Path) -> str:
        """
        Compute the value for a file.

        :param path: The file.
        :raises OSError: If it can't be read.
        """

    def fingerprint(self, path: Path | str) -> Fingerprint:
        """
        The fingerprint of a file.

        :param path: The file.
        :raises OSError: If it can't be read.
        """
        return Fingerprint(method=self.name, value=self.compute(Path(path)), params=self.to_dict())


class SampledSHA256(FingerprintMethod):
    """
    SHA-256 of the size of a file (8 bytes, big-endian) and of blocks of it, spread evenly from its start to its end;
    of all its contents, if it isn't larger than the blocks together.

    It tells files apart, and notices one that was cut short, but probably not one in which only a few bytes changed.
    """

    name: ClassVar[str] = 'sampled-sha256'

    blocks: int = Option(default=64, ge=2, desc='Number of blocks')
    block_size: int = Option(default=64 * 2**10, ge=1, desc='Size of a block in bytes')

    def compute(self, path: Path) -> str:
        with path.open('rb') as f:
            size = os.fstat(f.fileno()).st_size
            digest = hashlib.sha256(size.to_bytes(8, 'big'))
            if size <= self.blocks * self.block_size:
                digest.update(f.read())
            else:
                last = size - self.block_size
                for i in range(self.blocks):
                    f.seek(last * i // (self.blocks - 1))
                    digest.update(f.read(self.block_size))
        return digest.hexdigest()


_METHODS: dict[str, type[FingerprintMethod]] = {method.name: method for method in (SampledSHA256,)}
