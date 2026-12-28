from pathlib import Path

import pytest

from xtl_core.system.compatibility import OS_WINDOWS
from xtl_core.utils.paths import absolute_path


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
