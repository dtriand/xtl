import getpass
import importlib
import os
import platform
import re
import stat
import sys
import types

import pytest

from xtl_core.system import os as xtl_os
from xtl_core.system.compatibility import OS_POSIX, OS_WINDOWS
from xtl_core.system.os import (
    CPU_CORES,
    create_private_directory,
    get_hostname,
    get_os_info,
    get_user_id,
    get_username,
    is_owned_by_user,
)

posix_only = pytest.mark.skipif(not OS_POSIX, reason='Windows has no such permissions')
windows_only = pytest.mark.skipif(not OS_WINDOWS, reason='Only for Windows')


class TestCpuCores:
    def test_count(self):
        assert CPU_CORES == os.cpu_count()

    def test_one_when_unknown(self, monkeypatch):
        monkeypatch.setattr(os, 'cpu_count', lambda: None)
        try:
            assert importlib.reload(xtl_os).CPU_CORES == 1
        finally:
            monkeypatch.undo()
            importlib.reload(xtl_os)


@pytest.fixture
def run_on(monkeypatch):
    """Pretend that the tests run on another system, by the name of its constant."""

    def _run_on(system: str | None) -> None:
        for name in ('OS_WINDOWS', 'OS_LINUX', 'OS_MACOS'):
            monkeypatch.setattr(xtl_os, name, name == system)

    return _run_on


@pytest.fixture
def as_another_user(monkeypatch):
    """What the tests create belongs to someone else."""

    def _as_another_user(owner: str = 'S-1-5-21-1-2-3-1001') -> None:
        if OS_WINDOWS:
            from xtl_core.system.compatibility import _windows

            monkeypatch.setattr(_windows, 'get_owner', lambda path: owner)
            monkeypatch.setattr(_windows, 'get_user_sids', lambda: frozenset({'S-1-5-21-1-2-3-1002'}))
        else:
            user = os.getuid() + 1
            monkeypatch.setattr(os, 'getuid', lambda: user)

    return _as_another_user


class TestGetOsInfo:
    @pytest.mark.parametrize(
        'name, version, expected, text',
        [
            ('Ubuntu', '24.04', ('Ubuntu', '24.04'), 'Ubuntu 24.04'),
            # Without versions
            ('Arch Linux', '', ('Arch Linux', ''), 'Arch Linux'),
            # Unknown
            ('', '', ('Linux', ''), 'Linux'),
        ],
    )
    def test_linux(self, monkeypatch, run_on, name, version, expected, text):
        run_on('OS_LINUX')
        distro = types.SimpleNamespace(name=lambda: name, version=lambda: version)
        monkeypatch.setitem(sys.modules, 'distro', distro)
        assert get_os_info() == expected
        assert str(get_os_info()) == f'{get_os_info()}' == text

    def test_macos(self, monkeypatch, run_on):
        run_on('OS_MACOS')
        monkeypatch.setattr(platform, 'mac_ver', lambda: ('26.1', ('', '', ''), 'arm64'))
        assert get_os_info() == ('macOS', '26.1')

    def test_others(self, monkeypatch, run_on):
        run_on(None)
        monkeypatch.setattr(platform, 'system', lambda: 'FreeBSD')
        monkeypatch.setattr(platform, 'release', lambda: '15.0-RELEASE')
        assert get_os_info() == ('FreeBSD', '15.0-RELEASE')

    @windows_only
    def test_windows(self):
        name, version = get_os_info()
        assert name == 'Windows' and re.fullmatch(r'\d+\.\d+\.\d+', version)

    def test_this_system(self):
        assert get_os_info().name


class TestHostname:
    def test_name(self):
        assert get_hostname() == platform.node()


class TestUser:
    def test_name(self, monkeypatch):
        monkeypatch.setattr(getpass, 'getuser', lambda: 'someone')
        assert get_username() == 'someone'

    @pytest.mark.parametrize('error', [OSError, KeyError, ImportError])
    def test_without_a_name(self, monkeypatch, error):
        # As for a user that the system doesn't know, e.g. in a container
        def getuser():
            raise error('no name')

        monkeypatch.setattr(getpass, 'getuser', getuser)
        assert get_username() is None

    def test_id(self):
        assert get_user_id() == (os.getuid() if OS_POSIX else None)

    def test_owner(self, as_another_user, tmp_path):
        file = tmp_path / 'file'
        file.touch()
        assert is_owned_by_user(file) and is_owned_by_user(str(tmp_path))
        assert not is_owned_by_user(tmp_path / 'missing')
        as_another_user()
        assert not is_owned_by_user(file)

    @windows_only
    def test_owner_on_windows(self):
        from xtl_core.system.compatibility import _windows

        # Belongs to the installer of Windows, whoever runs the tests
        assert not is_owned_by_user(os.environ['SYSTEMROOT'])
        assert all(re.fullmatch(r'S-1-\d+(-\d+)+', sid) for sid in _windows.get_user_sids())
        with pytest.raises(FileNotFoundError):
            _windows.get_owner('missing')


class TestCreatePrivateDirectory:
    def test_new_and_existing(self, tmp_path):
        path = tmp_path / 'a' / 'b'
        assert create_private_directory(str(path)) == path and path.is_dir()
        assert create_private_directory(path) == path

    @posix_only
    def test_permissions(self, tmp_path):
        path = create_private_directory(tmp_path / 'a')
        assert stat.S_IMODE(path.stat().st_mode) == 0o700
        # Others may read it, if the user wants that
        path.chmod(0o755)
        create_private_directory(path)
        for mode in (0o770, 0o707):
            path.chmod(mode)
            with pytest.raises(PermissionError, match='other users can write to it'):
                create_private_directory(path)

    @posix_only
    def test_link(self, tmp_path):
        link = tmp_path / 'link'
        link.symlink_to(create_private_directory(tmp_path / 'a'))
        with pytest.raises(PermissionError, match='it is a link'):
            create_private_directory(link)

    @windows_only
    def test_junction(self, tmp_path):
        import _winapi

        _winapi.CreateJunction(str(create_private_directory(tmp_path / 'a')), str(tmp_path / 'link'))
        with pytest.raises(PermissionError, match='it is a link'):
            create_private_directory(tmp_path / 'link')

    def test_of_another_user(self, tmp_path, as_another_user):
        path = create_private_directory(tmp_path / 'a')
        as_another_user()
        with pytest.raises(PermissionError, match='belongs to another user'):
            create_private_directory(path)

    @windows_only
    def test_of_administrators(self, tmp_path, as_another_user):
        # Made while the program ran as administrator, and used without these rights
        as_another_user(owner='S-1-5-32-544')
        assert not is_owned_by_user(tmp_path)
        assert create_private_directory(tmp_path / 'a') == tmp_path / 'a'

    def test_file(self, tmp_path):
        (tmp_path / 'a').touch()
        with pytest.raises(FileExistsError):
            create_private_directory(tmp_path / 'a')


def test_exports():
    for name in xtl_os.__all__:
        assert hasattr(xtl_os, name)
