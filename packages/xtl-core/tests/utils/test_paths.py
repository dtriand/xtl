import os
from pathlib import Path

import pytest

from xtl_core.system.compatibility import OS_WINDOWS
from xtl_core.utils.paths import (
    absolute_path,
    directory_size,
    expand_path,
    has_extension,
    keep_latest,
    last_changed,
    shorten_path,
)


@pytest.mark.parametrize(
    'path, extensions, expected',
    [
        ('a/b_00001.cbf.gz', ['.cbf.gz'], True),
        (Path('a/b_00001.CBF.gz'), ['.cbf.GZ'], True),
        ('b.cbf.gz', ['.gz'], True),
        ('b.cbf.gz', ['cbf.gz'], True),
        ('b.v2.cbf', ['.cbf.gz', '.cbf'], True),
        ('csv', ['.csv'], False),
        ('b.cbf.gz', ['.cbf'], False),
        ('b.gz', ['.cbf.gz'], False),
        ('bcbf.gz', ['cbf.gz'], False),
        ('.cbf.gz', ['.cbf.gz'], False),
        ('b.cbf.gz/c', ['.cbf.gz'], False),
        ('b.cbf', [], False),
    ],
)
def test_has_extension(path, extensions, expected):
    assert has_extension(path, *extensions) is expected


def test_keep_latest(tmp_path):
    paths = [tmp_path / name for name in 'cab']
    for i, path in enumerate(paths):
        path.touch()
        os.utime(path, (i, i))
    keep_latest([*paths, tmp_path / 'gone'], 3)
    assert all(path.exists() for path in paths)
    keep_latest([*paths, tmp_path / 'gone'], 2)
    assert [path.exists() for path in paths] == [False, True, True]
    # What can't be deleted is skipped
    (tmp_path / 'directory').mkdir()
    keep_latest([tmp_path / 'directory', paths[1]], 0)
    assert [path.name for path in sorted(tmp_path.iterdir())] == ['b', 'directory']


def test_expand_path(tmp_path, monkeypatch):
    monkeypatch.setenv('XTL_TEST_DIR', str(tmp_path))
    monkeypatch.delenv('XTL_TEST_UNSET', raising=False)
    assert expand_path('$XTL_TEST_DIR/xtl.toml') == tmp_path / 'xtl.toml'
    assert expand_path(Path('$XTL_TEST_DIR/xtl.toml')) == tmp_path / 'xtl.toml'
    assert expand_path('~/xtl.toml') == Path.home() / 'xtl.toml'
    assert expand_path('$XTL_TEST_UNSET/a') == Path('$XTL_TEST_UNSET/a')


def test_shorten_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert shorten_path(tmp_path / 'a' / 'b') == Path('a/b')
    assert shorten_path(tmp_path) == Path()
    assert shorten_path(tmp_path.parent / 'c') == tmp_path.parent / 'c'
    assert shorten_path('a/b') == Path('a/b')
    assert shorten_path(tmp_path / 'a' / 'b', tmp_path / 'a') == Path('b')


def test_last_changed(tmp_path):
    (tmp_path / 'a' / 'b').mkdir(parents=True)
    file = tmp_path / 'a' / 'b' / 'x'
    file.touch()
    for path, changed in ((file, 30), (tmp_path / 'a' / 'b', 20), (tmp_path / 'a', 10)):
        os.utime(path, (changed, changed))
    assert last_changed(file) == last_changed(tmp_path / 'a') == 30
    # Also a directory in it, e.g. if something was deleted there
    os.utime(tmp_path / 'a' / 'b', (40, 40))
    assert last_changed(tmp_path / 'a') == 40
    with pytest.raises(OSError):
        last_changed(tmp_path / 'missing')


def test_directory_size(tmp_path):
    (tmp_path / 'a' / 'b').mkdir(parents=True)
    (tmp_path / 'x').write_bytes(b'123')
    (tmp_path / 'a' / 'b' / 'y').write_bytes(b'12345')
    assert directory_size(tmp_path) == 8
    assert directory_size(tmp_path / 'missing') == 0


class TestAbsolutePath:
    @pytest.mark.parametrize('keep_posix', [False, True])
    def test_relative(self, tmp_path, monkeypatch, keep_posix):
        monkeypatch.chdir(tmp_path)
        for path in ('a/b.txt', Path('a/b.txt'), './c/../a/b.txt'):
            assert absolute_path(path, keep_posix=keep_posix) == tmp_path / 'a' / 'b.txt'

    @pytest.mark.parametrize('keep_posix', [False, True])
    def test_absolute(self, tmp_path, keep_posix):
        assert absolute_path(tmp_path, keep_posix=keep_posix) == tmp_path
        assert absolute_path(tmp_path / 'a' / '..' / 'b', keep_posix=keep_posix) == tmp_path / 'b'

    def test_posix_path(self):
        assert absolute_path('/raw/a', keep_posix=True) == Path('/raw/a')
        # On Windows, it's on the current drive
        assert (absolute_path('/raw/a') == Path('/raw/a')) is not OS_WINDOWS
        assert absolute_path('/raw/a').is_absolute()

    def test_keeps_symbolic_links(self, tmp_path):
        (tmp_path / 'target').mkdir()
        link = tmp_path / 'link'
        try:
            link.symlink_to(tmp_path / 'target', target_is_directory=True)
        except OSError:
            pytest.skip('Not allowed to create symbolic links')
        assert absolute_path(link) == link
