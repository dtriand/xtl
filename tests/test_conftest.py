from pathlib import Path
import tempfile

import pytest

from xtl.shared.directories import XTL_CACHE_DIR, XTL_CONFIG_DIR, XTL_STATE_DIR


class TestTempDirs:
    def test_tempfile_in_session_directory(self):
        assert Path(tempfile.gettempdir()).name.startswith('xtl-tests-')

    def test_pytest_directories_outside(self, tmp_path):
        # Removed with the session's directory otherwise, failed tests' too
        assert Path(tempfile.gettempdir()) not in tmp_path.parents

    @pytest.mark.parametrize('directory', [XTL_CONFIG_DIR, XTL_STATE_DIR, XTL_CACHE_DIR], ids=lambda d: d.name)
    def test_user_directories_in_session_directory(self, directory):
        assert Path(tempfile.gettempdir()) in directory.path.parents
