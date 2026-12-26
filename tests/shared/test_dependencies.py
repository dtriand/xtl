import ast
from pathlib import Path
import pickle
import re
import subprocess
import sys

import pytest
import tomlkit

from xtl.shared.dependencies import MissingDependencyError, requires_extra


ROOT = Path(__file__).parents[2]

# Import names that differ from the name of the package on PyPI
DISTRIBUTIONS = {'dateutil': 'python-dateutil', 'mpl_toolkits': 'matplotlib'}


@pytest.fixture(scope='module')
def modules() -> dict[str, Path]:
    """The modules of xtl by name, without those that git ignores."""
    try:
        result = subprocess.run(
            ['git', 'ls-files', 'src/xtl/*.py'], cwd=ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        pytest.skip('Not in a git repository')
    names = {}
    for file in result.stdout.splitlines():
        parts = Path(file).relative_to('src').with_suffix('').parts
        names['.'.join(parts[:-1] if parts[-1] == '__init__' else parts)] = ROOT / file
    if not names:
        pytest.skip('Not in the git repository of xtl')
    return names


class TestRequiresExtra:
    @pytest.mark.parametrize('extra', ['extra', 'all'])
    def test_missing_package(self, extra):
        with pytest.raises(MissingDependencyError) as exc_info:
            with requires_extra(extra):
                import xtl_test_no_such_package  # noqa: F401
        error = exc_info.value
        assert error.name == 'xtl_test_no_such_package'
        assert error.extra == extra
        assert str(error) == (
            f'{__name__} needs xtl_test_no_such_package, which is not installed.\n'
            f'Install it with: pip install "xtl[{extra}]"'
        )

    def test_is_an_import_error(self):
        # Code that tries an import and catches ImportError keeps working
        with pytest.raises(ImportError):
            with requires_extra('extra'):
                import xtl_test_no_such_package  # noqa: F401

    def test_installed_package(self):
        with requires_extra('extra'):
            import json
        assert json.loads('1') == 1

    def test_missing_submodule(self):
        # The package is installed, so installing the extra wouldn't help
        with pytest.raises(ModuleNotFoundError) as exc_info:
            with requires_extra('extra'):
                import json.no_such_module  # noqa: F401
        assert not isinstance(exc_info.value, MissingDependencyError)

    def test_other_errors(self):
        with pytest.raises(ZeroDivisionError):
            with requires_extra('extra'):
                1 / 0

    def test_nested(self):
        # The innermost block knows best what its module needs
        with pytest.raises(MissingDependencyError) as exc_info:
            with requires_extra('extra'):
                with requires_extra('all'):
                    import xtl_test_no_such_package  # noqa: F401
        assert exc_info.value.extra == 'all'


def test_error_can_be_pickled():
    # Exceptions of jobs come back from worker processes pickled
    error = pickle.loads(pickle.dumps(MissingDependencyError('message', name='pandas', extra='extra')))
    assert (str(error), error.name, error.extra) == ('message', 'pandas', 'extra')


def optional_packages() -> dict[str, str]:
    """The packages of the extras in ``pyproject.toml``, each with the smallest extra that installs it."""
    project = tomlkit.parse((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    packages = {}
    for extra in ('all', 'extra'):  # `all` includes `extra`, whose packages overwrite it here
        for requirement in project['optional-dependencies'][extra]:
            packages[re.match(r'[\w.-]+', requirement)[0].lower()] = extra
    del packages['xtl']  # `xtl[extra]` in `all`
    return packages


def requires_extra_blocks(source: str) -> list[tuple[str, set[str]]]:
    """The extra that each ``with requires_extra(...)`` block of a module names, and the packages it imports."""
    blocks = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.With):
            continue
        call = node.items[0].context_expr
        if not (isinstance(call, ast.Call) and getattr(call.func, 'id', None) == 'requires_extra'):
            continue
        packages = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Import):
                packages |= {alias.name.split('.')[0] for alias in child.names}
            elif isinstance(child, ast.ImportFrom):
                packages.add('xtl' if child.level else child.module.split('.')[0])
        blocks.append((call.args[0].value, {DISTRIBUTIONS.get(name, name).lower() for name in packages}))
    return blocks


def test_blocks_match_pyproject(modules):
    """
    The ``requires_extra(...)`` blocks only import packages of the extras in ``pyproject.toml``, and name the smallest
    extra that installs all those of the module.
    """
    optional = optional_packages()
    problems = []
    found = False
    for module, file in modules.items():
        blocks = requires_extra_blocks(file.read_text(encoding='utf-8'))
        found = found or bool(blocks)
        packages = set().union(*(names for _, names in blocks))
        for name in sorted(packages - optional.keys()):
            problems.append(f'{module}: {name} is not in an extra')
        needed = 'all' if any(optional.get(name) == 'all' for name in packages) else 'extra'
        for extra, names in blocks:
            if extra != needed:
                problems.append(f'{module}: {sorted(names)} asks for xtl[{extra}], but the module needs xtl[{needed}]')
    assert found, 'No requires_extra(...) blocks found'
    assert not problems, '\n'.join(problems)


def test_modules_say_what_they_need(modules):
    """Every module either imports or raises a MissingDependencyError, whichever extras are installed."""
    # The commands report missing packages themselves, and the nanoBragg script runs in the Python of cctbx
    names = [name for name in modules if not name.startswith(('xtl.cli', 'xtl.nanobragg.jobs.scripts.'))]
    code = """
import importlib, sys
from xtl.shared.dependencies import MissingDependencyError
for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
    except MissingDependencyError:
        pass
    except Exception as e:
        print(f'{name}: {e!r}')
"""
    result = subprocess.run(
        [sys.executable, '-c', code, *names], capture_output=True, text=True, encoding='utf-8', timeout=240
    )
    assert result.returncode == 0, result.stderr
    assert not result.stdout, f'Import optional packages in a `requires_extra(...)` block:\n{result.stdout}'
