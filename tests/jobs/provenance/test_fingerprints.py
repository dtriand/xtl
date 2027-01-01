"""
Tests for the fingerprints of files that are too large to be read whole.
"""

import hashlib
from pathlib import Path

import pytest

from xtl.jobs.provenance.fingerprints import Fingerprint, SampledSHA256
from xtl_core.options import OptionsValidationError

METHOD = SampledSHA256(blocks=3, block_size=2)


@pytest.fixture
def file(tmp_path) -> Path:
    path = tmp_path / 'file.bin'
    path.write_bytes(b'0123456789')
    return path


def expected(size: int, contents: bytes) -> str:
    return hashlib.sha256(size.to_bytes(8, 'big') + contents).hexdigest()


class TestSampledSHA256:
    def test_fingerprint(self, file):
        # The parameters are recorded also if they are the defaults
        fingerprint = SampledSHA256().fingerprint(file)
        assert fingerprint.method == 'sampled-sha256'
        assert fingerprint.params == {'blocks': 64, 'block_size': 65536}
        assert fingerprint.value == expected(10, b'0123456789')

    @pytest.mark.parametrize(
        'contents, read',
        [
            (b'', b''),
            (b'0', b'0'),
            (b'012345', b'012345'),
            # Just larger than the blocks: the first, one in the middle, and the last
            (b'0123456', b'012356'),
            (b'0123456789', b'014589'),
        ],
    )
    def test_blocks(self, file, contents, read):
        file.write_bytes(contents)
        assert METHOD.compute(file) == expected(len(contents), read)

    def test_changes(self, file):
        before = METHOD.fingerprint(file)
        assert before.matches(file) is True
        for contents in (b'01234567', b'X123456789', b'012345678X', b'01234567890'):
            file.write_bytes(contents)
            assert before.matches(file) is False
        # Between the blocks
        file.write_bytes(b'01X3456789')
        assert before.matches(file) is True

    @pytest.mark.parametrize('params', [{'blocks': 1}, {'block_size': 0}])
    def test_invalid_params(self, params):
        with pytest.raises(OptionsValidationError):
            SampledSHA256(**params)


class TestFingerprint:
    def test_round_trip(self, file):
        fingerprint = METHOD.fingerprint(file)
        restored = Fingerprint.from_json(fingerprint.to_json())
        assert restored == fingerprint
        assert restored.matches(str(file)) is True

    @pytest.mark.parametrize(
        'method, params',
        [
            ('unknown', {}),
            ('sampled-sha256', {}),
            ('sampled-sha256', {'blocks': 0, 'block_size': 2}),
            ('sampled-sha256', {'blocks': 3, 'block_size': 2, 'offset': 1}),
        ],
        ids=['method', 'missing', 'invalid', 'added later'],
    )
    def test_cannot_tell(self, file, method, params):
        fingerprint = Fingerprint(method=method, value=METHOD.compute(file), params=params)
        assert fingerprint.matches(file) is None

    def test_missing_file(self, file):
        fingerprint = METHOD.fingerprint(file)
        file.unlink()
        with pytest.raises(FileNotFoundError):
            fingerprint.matches(file)
