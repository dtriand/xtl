import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import pytest

from tests.jobs.helpers import FailsAfterClaim
import xtl
from xtl import settings
from xtl.jobs.config import JobConfig
from xtl.jobs.shells import DefaultShell
from xtl.jobs.sites import LocalSite
from xtl.shared.directories import (
    XTL_CACHE_DIR,
    XTL_CONFIG_DIR,
    XTL_STATE_DIR,
    XTL_TEMP_DIR,
    AppDir,
    create_temp_dir,
)
from xtl_core.system.compatibility import OS_POSIX, OS_WINDOWS


class TestAppDir:
    def test_paths(self, tmp_path):
        app_dir = AppDir('TEST_DIR', locate=lambda: tmp_path / 'app', desc='')
        assert app_dir.path == tmp_path / 'app'
        assert app_dir.subdir('xtl.test') == tmp_path / 'app' / 'xtl.test'
        assert app_dir.subdir('xtl.test', 'more') == tmp_path / 'app' / 'xtl.test' / 'more'
        # Nothing is created
        assert list(tmp_path.iterdir()) == []

    def test_located_on_every_access(self):
        paths = iter([Path('a'), Path('b')])
        app_dir = AppDir('TEST_DIR', locate=lambda: next(paths), desc='')
        assert [app_dir.path, app_dir.path] == [Path('a'), Path('b')]


class TestDirectories:
    @pytest.mark.parametrize(
        'app_dir, function',
        [
            (XTL_CONFIG_DIR, 'user_config_dir'),
            (XTL_STATE_DIR, 'user_state_dir'),
            (XTL_CACHE_DIR, 'user_cache_dir'),
        ],
        ids=['config', 'state', 'cache'],
    )
    def test_user_directories(self, app_dir, function, monkeypatch):
        # appauthor=False, otherwise Windows gives ...\xtl\xtl
        calls = []
        monkeypatch.setattr(f'platformdirs.{function}', lambda *args, **kwargs: calls.append((args, kwargs)) or 'dir')
        assert app_dir.path == Path('dir')
        assert calls == [(('xtl',), {'appauthor': False})]

    def test_temporary(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
        # One for each user, unless the system has that already
        assert XTL_TEMP_DIR.path == tmp_path / (f'xtl-{os.getuid()}' if OS_POSIX else 'xtl')
        assert list(tmp_path.iterdir()) == []
        assert create_temp_dir() == create_temp_dir() == XTL_TEMP_DIR.path
        assert list(tmp_path.iterdir()) == [XTL_TEMP_DIR.path]

    def test_temporary_of_another_user(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
        # What this test creates belongs to the real user
        if OS_WINDOWS:
            monkeypatch.setattr('xtl_core.system.compatibility._windows.get_user_sids', lambda: frozenset())
            monkeypatch.setattr('xtl_core.system.compatibility._windows.ADMINISTRATORS', frozenset())
        else:
            user = os.getuid() + 1
            monkeypatch.setattr(os, 'getuid', lambda: user)
        with pytest.raises(PermissionError, match='belongs to another user. Set XTL_TEMP_DIR to use another'):
            create_temp_dir()
        # One that the user chose isn't checked
        monkeypatch.setenv('XTL_TEMP_DIR', str(tmp_path / 'moved'))
        assert create_temp_dir() == tmp_path / 'moved'

    def test_check_in_a_directory_that_cannot_be_used(self, monkeypatch):
        def refuse():
            raise PermissionError('not safe to use')

        monkeypatch.setattr('xtl.jobs.sites.create_temp_dir', refuse)
        settings.dependencies.get('atsas').clear_checks()
        (check,) = LocalSite().check_dependencies(['atsas'], shell=DefaultShell())
        settings.dependencies.get('atsas').clear_checks()
        assert not check.found and check.error == 'not safe to use'

    def test_temporary_from_the_environment(self, tmp_path, monkeypatch):
        monkeypatch.setenv('XTL_TEMP_DIR', str(tmp_path / 'moved'))
        assert XTL_TEMP_DIR.path == tmp_path / 'moved'
        assert list(tmp_path.iterdir()) == []
        # Used as it is, without another directory in it
        assert create_temp_dir() == tmp_path / 'moved'
        # A relative path isn't one for the programs that run elsewhere
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('XTL_TEMP_DIR', 'scratch')
        assert XTL_TEMP_DIR.path == tmp_path / 'scratch'

    @pytest.mark.asyncio
    async def test_jobs_run_in_it(self, tmp_path, monkeypatch):
        monkeypatch.setenv('XTL_TEMP_DIR', str(tmp_path / 'moved'))
        results = await FailsAfterClaim(JobConfig()).run()
        assert results.job_directory.parent == tmp_path / 'moved'
        assert (results.job_directory / 'output.txt').is_file()

    def test_dependency_checks_run_in_it(self, tmp_path, monkeypatch):
        monkeypatch.setenv('XTL_TEMP_DIR', str(tmp_path / 'moved'))
        assert LocalSite()._run_script('echo found', DefaultShell()).stdout.strip().endswith('found')
        # Created for the script, which is deleted after it ran
        assert list((tmp_path / 'moved').iterdir()) == []

    def test_only_place_that_uses_platformdirs(self):
        root = Path(xtl.__file__).parent
        pattern = re.compile(r'^\s*(import|from) platformdirs\b', re.MULTILINE)
        files = [f.relative_to(root) for f in root.rglob('*.py') if pattern.search(f.read_text(encoding='utf-8'))]
        assert files == [Path('shared', 'directories.py')]

    def test_light_to_import(self):
        # Every command needs it as it starts
        code = (
            'import sys, xtl.shared.directories\n'
            'print([m for m in ("xtl.config.settings", "pydantic", "platformdirs") if m in sys.modules])'
        )
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout
        assert out.strip() == '[]'
