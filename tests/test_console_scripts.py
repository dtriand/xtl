import os
from pathlib import Path
import subprocess
import sysconfig
from importlib.metadata import distribution
from importlib.util import find_spec

import pytest

from xtl_core.system.compatibility import OS_WINDOWS


CONSOLE_SCRIPTS = sorted(ep.name for ep in distribution('xtl').entry_points if ep.group == 'console_scripts')
SCRIPTS_DIR = Path(sysconfig.get_path('scripts'))
ALL_INSTALLED = find_spec('pyFAI') is not None  # whether xtl was installed as xtl[all]


def test_console_scripts_are_installed():
    assert CONSOLE_SCRIPTS, 'No console scripts found for the installed xtl distribution'


@pytest.mark.parametrize('name', CONSOLE_SCRIPTS)
def test_console_script_help(name):
    script = SCRIPTS_DIR / (f'{name}.exe' if OS_WINDOWS else name)
    assert script.exists(), f'Console script not found: {script}'

    # Help texts contain non-ASCII characters (e.g. 2θ), which can't be encoded on
    # Windows when stdout is redirected and the console encoding is not UTF-8
    env = os.environ | {'PYTHONUTF8': '1'}
    result = subprocess.run([script, '--help'], capture_output=True, text=True, encoding='utf-8', env=env, timeout=120)
    if not ALL_INSTALLED and result.returncode == 1 and 'pip install "xtl[' in result.stderr:
        # The command can't start without its extra, and says so
        assert result.stderr.startswith(f'{name} needs ')
        assert 'Traceback' not in result.stderr
        return
    assert result.returncode == 0, f'{name} --help failed:\n{result.stderr}'
    assert 'usage' in result.stdout.lower()  # as `xtl.python` has it, whose help is Python's
