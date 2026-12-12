from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from xtl.deposition.core.artifacts import sha256_file
from xtl.deposition.core.resources import (
    Resource,
    ResourceError,
    cache_dir,
    cif_dictionary_version,
    fetch,
    local,
)

DICTIONARY = 'data_test.dic\n_dictionary.title test.dic\n_dictionary.version   5.420\n'
RESOURCE = Resource(
    name='test_dic',
    description='test dictionary',
    url='https://example.org/test.dic',
    filename='test.dic',
    version=cif_dictionary_version,
)
NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


class Downloads:
    """A stand-in for the download, writing ``text`` and counting the calls; failing if ``error`` is set."""

    def __init__(self, text: str = DICTIONARY):
        self.text = text
        self.calls: list[str] = []
        self.error: Exception | None = None

    def __call__(self, url: str, path: Path) -> None:
        self.calls.append(url)
        if self.error is not None:
            raise self.error
        path.write_text(self.text, encoding='utf-8')


class TestVersion:
    @pytest.mark.parametrize('line', ['_dictionary.version   5.420', "_dictionary.version '5.420'"])
    def test_version(self, tmp_path, line):
        path = tmp_path / 'a.dic'
        path.write_text(f'data_a\n{line}\n', encoding='utf-8')
        assert cif_dictionary_version(path) == '5.420'

    def test_none(self, tmp_path):
        path = tmp_path / 'a.dic'
        path.write_text('data_a\n_dictionary.title a\n', encoding='utf-8')
        assert cif_dictionary_version(path) is None


class TestFetch:
    def test_download(self, tmp_path):
        download = Downloads()
        f = fetch(RESOURCE, cache=tmp_path, download=download, now=NOW)
        assert download.calls == [RESOURCE.url]
        assert (f.path, f.version, f.fetched, f.note) == (tmp_path / 'test.dic', '5.420', NOW, None)
        assert f.sha256 == sha256_file(f.path) and f.origin == RESOURCE.url

    def test_cached(self, tmp_path):
        download = Downloads()
        fetch(RESOURCE, cache=tmp_path, download=download, now=NOW)
        f = fetch(RESOURCE, cache=tmp_path, download=download, now=NOW + timedelta(days=1))
        assert len(download.calls) == 1 and f.fetched == NOW

    def test_refreshed(self, tmp_path):
        download = Downloads()
        fetch(RESOURCE, cache=tmp_path, download=download, now=NOW)
        download.text = DICTIONARY.replace('5.420', '5.421')
        f = fetch(RESOURCE, cache=tmp_path, download=download, now=NOW + RESOURCE.max_age + timedelta(days=1))
        assert len(download.calls) == 2 and f.version == '5.421'

    def test_offline_with_cache(self, tmp_path):
        download = Downloads()
        fetch(RESOURCE, cache=tmp_path, download=download, now=NOW)
        download.error = OSError('no network')
        f = fetch(RESOURCE, cache=tmp_path, download=download, now=NOW + RESOURCE.max_age + timedelta(days=1))
        assert f.version == '5.420' and f.fetched == NOW
        assert f.note is not None and 'no network' in f.note and '2026-12-12' in f.note

    def test_offline_without_cache(self, tmp_path):
        download = Downloads()
        download.error = OSError('no network')
        with pytest.raises(ResourceError, match='cannot download the test dictionary .*--schema'):
            fetch(RESOURCE, cache=tmp_path, download=download, now=NOW)
        assert list(tmp_path.iterdir()) == []  # no partial file left

    def test_describe(self, tmp_path):
        f = fetch(RESOURCE, cache=tmp_path, download=Downloads(), now=NOW)
        assert f.describe() == (
            f'test dictionary test_dic 5.420, downloaded from {RESOURCE.url} on 2026-12-12, cached at {f.path}'
        )

    def test_cache_dir(self):
        assert cache_dir().parts[-1] == 'deposition'


class TestLocal:
    def test_file(self, tmp_path):
        path = tmp_path / 'mine.dic'
        path.write_text(DICTIONARY, encoding='utf-8')
        f = local(RESOURCE, path)
        assert (f.version, f.origin, f.fetched) == ('5.420', 'local file', None)
        assert f.describe() == f'test dictionary test_dic 5.420, local file {path}'

    def test_missing(self, tmp_path):
        with pytest.raises(ResourceError, match='no test dictionary at'):
            local(RESOURCE, tmp_path / 'nothing.dic')

    def test_no_version(self, tmp_path):
        path = tmp_path / 'mine.dic'
        path.write_text('data_x\n', encoding='utf-8')
        assert 'version unknown' in local(RESOURCE, path).describe()
