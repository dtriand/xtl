import hashlib

import pytest

from xtl.deposition.core.artifacts import Artifact, sha256_file


@pytest.fixture
def model(tmp_path):
    path = tmp_path / 'out' / 'model.cif'
    path.parent.mkdir()
    path.write_bytes(b'data_model\n')
    return path


class TestSha256File:
    def test_digest(self, model):
        assert sha256_file(model) == hashlib.sha256(b'data_model\n').hexdigest()

    def test_chunks(self, model):
        assert sha256_file(model, chunk_size=3) == sha256_file(model)

    def test_empty(self, tmp_path):
        path = tmp_path / 'empty'
        path.write_bytes(b'')
        assert sha256_file(path) == hashlib.sha256(b'').hexdigest()


class TestArtifact:
    def test_from_file(self, model):
        artifact = Artifact.from_file(model, 'model')
        assert (artifact.path, artifact.kind, artifact.sha256) == (model, 'model', sha256_file(model))

    def test_unchanged(self, model):
        assert Artifact.from_file(model, 'model').is_unchanged()

    def test_changed(self, model):
        artifact = Artifact.from_file(model, 'model')
        model.write_bytes(b'data_other\n')
        assert not artifact.is_unchanged()

    def test_deleted(self, model):
        artifact = Artifact.from_file(model, 'model')
        model.unlink()
        assert not artifact.is_unchanged()

    def test_to_dict(self, model, tmp_path):
        d = Artifact.from_file(model, 'model').to_dict(relative_to=tmp_path)
        assert d == {'path': 'out/model.cif', 'kind': 'model', 'sha256': sha256_file(model)}
