import json
import os
import subprocess
import sys

import pytest

from xtl_core.system.compatibility import OS_WINDOWS

# As the installed program does
PROGRAM = [sys.executable, '-c', 'import sys; from xtl.cli.python import run_python; sys.exit(run_python())']


def run(*args, program=PROGRAM, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run([*program, *args], capture_output=True, text=True, timeout=120, **kwargs)


def test_arguments(tmp_path):
    script = tmp_path / 'my script.py'
    script.write_text('import json, sys; print(json.dumps(sys.argv[1:]))')
    args = ['a b', '', '"quoted"', "it's", 'back\\slash\\', '*', '%PATH%', '$HOME', '--help', '--debug']
    result = run(str(script), *args)
    assert json.loads(result.stdout) == args, result.stderr


@pytest.mark.parametrize(
    'args', [('--help',), ('-V',), ('-c', 'import sys; print(sys.executable, sys.prefix, sys.path)')]
)
def test_same_as_python(args):
    result = run(*args)
    assert result.returncode == 0 and result.stdout
    assert result.stdout == run(*args, program=[sys.executable]).stdout


def test_stdin():
    assert run('-', input='import xtl; print(xtl.__name__)').stdout == 'xtl\n'


@pytest.mark.parametrize('code', [0, 3])
def test_exit_code(code):
    assert run('-c', f'raise SystemExit({code})').returncode == code


def test_crash():
    result = run('-c', 'import os; os.abort()')
    expected = run('-c', 'import os; os.abort()', program=[sys.executable])
    assert result.returncode == expected.returncode != 0


@pytest.mark.skipif(not OS_WINDOWS, reason='Only for Windows')
def test_large_exit_code():
    # As when Windows ends a program, e.g. for an access violation
    assert run('-c', 'import os; os._exit(0xC0000005 - 2**32)').returncode == 0xC0000005


@pytest.mark.skipif(OS_WINDOWS, reason='Windows cannot replace a process')
def test_same_process():
    process = subprocess.Popen([*PROGRAM, '-c', 'import os; print(os.getpid())'], stdout=subprocess.PIPE, text=True)
    assert int(process.communicate(timeout=120)[0]) == process.pid


@pytest.mark.skipif(OS_WINDOWS, reason='Windows has no such lines')
def test_shebang(tmp_path):
    program = tmp_path / 'xtl-python'
    program.write_text(
        f'#!{sys.executable}\nimport sys\nfrom xtl.cli.python import run_python\nsys.exit(run_python())\n'
    )
    script = tmp_path / 'script'
    script.write_text('#!/usr/bin/env xtl-python\nimport sys, xtl\nprint(sys.argv[1:])\n')
    program.chmod(0o755)
    script.chmod(0o755)
    env = os.environ | {'PATH': f'{tmp_path}{os.pathsep}{os.environ["PATH"]}'}
    result = run('a b', program=[str(script)], env=env)
    assert result.stdout == "['a b']\n", result.stderr
