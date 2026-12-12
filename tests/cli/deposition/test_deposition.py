import re
from pathlib import Path
from typing import NamedTuple

import pytest
import tomlkit
from typer.testing import CliRunner

from tests.deposition.plugins import ENTRY_POINTS, install
from xtl.cli.deposition import app

# Typer colours its help whenever GITHUB_ACTIONS is set, deciding once on import, so the tests strip the colours
_ANSI = re.compile(r'\x1b\[[0-9;]*m')


class Run(NamedTuple):
    """What a run of the command line gives, with the output's colours stripped."""

    exit_code: int
    output: str


@pytest.fixture
def cli(tmp_path, monkeypatch):
    """Run ``xtl.deposition`` with the dummy plugins installed."""
    site = tmp_path / 'site'
    site.mkdir()
    monkeypatch.syspath_prepend(str(site))
    install(site, 'xtl-deposit-dummy', ENTRY_POINTS)
    runner = CliRunner()

    def run(*args: str) -> Run:
        # Wide enough that help and messages aren't wrapped
        result = runner.invoke(app, [str(a) for a in args], env={'COLUMNS': '300'})
        return Run(result.exit_code, _ANSI.sub('', result.output))

    return run


def files(refinement: Path) -> tuple[Path, Path]:
    """The dummy source's input files in a refinement's output directory."""
    return refinement / 'model.cif', refinement / 'data.mtz'


@pytest.fixture
def refinement(tmp_path):
    """A refinement's output directory, as the dummy source reads it."""
    path = tmp_path / 'refinement'
    path.mkdir()
    (path / 'model.cif').write_text('data_model\n', encoding='utf-8')
    (path / 'data.mtz').write_text('MTZ\n', encoding='utf-8')
    return path


@pytest.fixture
def dep(cli, tmp_path, refinement):
    """A deposition, as ``init`` creates it."""
    result = cli('init', 'dummy.mx', 'dummy', *files(refinement), '-o', tmp_path / 'dep')
    assert result.exit_code == 0, result.output
    return tmp_path / 'dep'


def edit(dep, **values) -> None:
    """Set values in the ``[target]`` table, as a user would."""
    path = dep / 'deposition.toml'
    doc = tomlkit.parse(path.read_text(encoding='utf-8'))
    for key, value in values.items():
        doc['target'][key] = value  # pyright: ignore[reportIndexIssue]
    path.write_text(tomlkit.dumps(doc), encoding='utf-8')


class TestApp:
    def test_commands(self, cli):
        result = cli('--help')
        assert result.exit_code == 0
        for command in ('targets', 'init', 'check', 'build', 'validate', 'bundle'):
            assert command in result.output

    def test_examples(self, cli):
        output = cli('--help').output
        assert 'USAGE' in output
        assert '> xtl.deposition init pdb.mx phenix ./refine -o dep' in output
        assert 'Fill in [target] in dep/deposition.toml' in output


class TestTargets:
    def test_targets(self, cli):
        result = cli('targets')
        assert result.exit_code == 0
        assert 'dummy.mx  requires data, model; from dummy, tuned' in result.output
        assert 'dummy.em  requires map, model; from no installed source' in result.output

    def test_sources(self, cli):
        assert 'dummy  provides data, model' in cli('targets').output

    def test_not_loaded(self, cli):
        # Listed with the reason, without failing the listing
        result = cli('targets')
        assert result.exit_code == 0
        assert "source 'broken'" in result.output and 'failed to import' in result.output
        assert "source 'incomplete'" in result.output


class TestInitHelp:
    def test_targets(self, cli):
        # Only targets that an installed source fits
        result = cli('init', '--help')
        assert result.exit_code == 0
        assert 'dummy.mx' in result.output
        assert 'dummy.em' not in result.output

    def test_sources(self, cli):
        result = cli('init', 'dummy.mx', '--help')
        assert result.exit_code == 0
        assert 'dummy' in result.output and 'tuned' in result.output
        assert 'broken' not in result.output

    def test_pair(self, cli):
        result = cli('init', 'dummy.mx', 'dummy', '--help')
        assert result.exit_code == 0
        assert '--output' in result.output
        assert '--scale' in result.output and 'Scale of the intensities [default: 1.0]' in result.output

    def test_generated_options(self, cli):
        output = cli('init', 'dummy.mx', 'tuned', '--help').output
        for option in ('--scale', '--mode', '--anisotropic', '--no-anisotropic', '--units', '--log-file'):
            assert option in output
        assert '[default: A]' in output
        # A list is set in the TOML only
        assert '--resolutions' not in output


class TestInit:
    def test_creates(self, dep):
        text = (dep / 'deposition.toml').read_text(encoding='utf-8')
        assert 'target = "dummy.mx"' in text
        assert 'wavelength = 0.9792' in text

    def test_next_steps(self, cli, tmp_path, refinement):
        result = cli('init', 'dummy.mx', 'dummy', *files(refinement), '-o', tmp_path / 'dep')
        assert 'Created a dummy.mx deposition from dummy' in result.output
        assert 'xtl.deposition check' in result.output

    def test_options(self, cli, tmp_path, refinement):
        args = ('--scale', '2', '--mode', 'slow', '--anisotropic', '--units', 'nm')
        result = cli('init', 'dummy.mx', 'tuned', *files(refinement), '-o', tmp_path / 'dep', *args)
        assert result.exit_code == 0, result.output
        source = tomlkit.parse((tmp_path / 'dep' / 'deposition.toml').read_text(encoding='utf-8'))['source']
        assert {k: source[k] for k in ('scale', 'mode', 'anisotropic', 'units')} == {
            'scale': 2.0,
            'mode': 'slow',
            'anisotropic': True,
            'units': 'nm',
        }

    def test_defaults_left_to_model(self, cli, tmp_path, refinement):
        cli('init', 'dummy.mx', 'tuned', *files(refinement), '-o', tmp_path / 'dep')
        source = tomlkit.parse((tmp_path / 'dep' / 'deposition.toml').read_text(encoding='utf-8'))['source']
        assert (source['scale'], source['anisotropic']) == (1.0, False)

    def test_invalid_choice(self, cli, tmp_path, refinement):
        result = cli('init', 'dummy.mx', 'tuned', *files(refinement), '-o', tmp_path / 'dep', '--mode', 'quick')
        assert result.exit_code == 2

    def test_incompatible(self, cli, tmp_path, refinement):
        result = cli('init', 'dummy.em', 'dummy', *files(refinement), '-o', tmp_path / 'dep')
        assert result.exit_code == 1
        assert "target 'dummy.em' requires map, which source 'dummy' does not provide" in result.output
        assert not (tmp_path / 'dep').exists()

    def test_unknown_target(self, cli, refinement):
        result = cli('init', 'cxidb', 'dummy', *files(refinement))
        assert result.exit_code == 1
        assert "no target 'cxidb'; the targets are: dummy.em, dummy.mx, pdb.mx" in result.output

    def test_unknown_source(self, cli, refinement):
        result = cli('init', 'dummy.mx', 'phenix', *files(refinement))
        assert result.exit_code == 1
        assert "no source 'phenix'" in result.output

    def test_broken_source(self, cli, refinement):
        result = cli('init', 'dummy.mx', 'broken', *files(refinement))
        assert result.exit_code == 1
        assert 'failed to import' in result.output

    def test_exists(self, cli, dep, refinement):
        result = cli('init', 'dummy.mx', 'dummy', *files(refinement), '-o', dep)
        assert result.exit_code == 1
        assert 'already exists' in result.output

    def test_force(self, cli, dep, refinement):
        assert cli('init', 'dummy.mx', 'dummy', *files(refinement), '-o', dep, '--force').exit_code == 0

    def test_flags(self, cli, tmp_path, refinement):
        model, mtz = files(refinement)
        result = cli('init', 'dummy.mx', 'dummy', '--model', model, '--reflections', mtz, '-o', tmp_path / 'dep')
        assert result.exit_code == 0, result.output

    def test_files_and_flags(self, cli, tmp_path, refinement):
        model, mtz = files(refinement)
        result = cli('init', 'dummy.mx', 'dummy', model, '--reflections', mtz, '-o', tmp_path / 'dep')
        assert result.exit_code == 0, result.output

    def test_missing_input(self, cli, tmp_path, refinement):
        model, _ = files(refinement)
        result = cli('init', 'dummy.mx', 'dummy', model, '-o', tmp_path / 'dep')
        assert result.exit_code == 1
        assert 'missing input(s)' in result.output and 'name it with --reflections' in result.output
        assert not (tmp_path / 'dep').exists()

    def test_unrecognised_file(self, cli, tmp_path, refinement):
        (refinement / 'notes.txt').write_text('', encoding='utf-8')
        result = cli('init', 'dummy.mx', 'dummy', *files(refinement), refinement / 'notes.txt', '-o', tmp_path / 'dep')
        assert result.exit_code == 1
        assert "isn't an input of source 'dummy'" in result.output

    def test_input_flags_in_help(self, cli):
        output = cli('init', 'dummy.mx', 'dummy', '--help').output
        assert '--model' in output and '--reflections' in output
        assert 'The reflections, an MTZ file' in output

    def test_path_missing(self, cli, tmp_path):
        result = cli('init', 'dummy.mx', 'dummy', tmp_path / 'nothing', '-o', tmp_path / 'dep')
        assert result.exit_code == 2


class TestSteps:
    def test_check_fails(self, cli, dep):
        result = cli('check', dep)
        assert result.exit_code == 1
        assert 'ERROR   metadata.missing (target.title)' in result.output
        assert 'check failed' in result.output

    def test_check_passes(self, cli, dep):
        edit(dep, title='T')
        result = cli('check', dep)
        assert result.exit_code == 0
        assert 'INFO    metadata.missing (target.email)' in result.output
        assert 'check passed' in result.output

    def test_strict(self, cli, tmp_path, refinement):
        cli('init', 'dummy.mx', 'dummy', *files(refinement), '-o', tmp_path / 'dep', '--scale', '2')
        edit(tmp_path / 'dep', title='T')
        assert cli('check', tmp_path / 'dep').exit_code == 0
        result = cli('check', tmp_path / 'dep', '--strict')
        assert result.exit_code == 1
        assert 'WARNING dummy.scaled' in result.output

    def test_round_trip(self, cli, dep):
        edit(dep, title='T', email='me@example.org')
        for step in ('build', 'validate'):
            result = cli(step, dep)
            assert result.exit_code == 0, result.output
            assert f'{step} passed' in result.output
        result = cli('bundle', dep)
        assert result.exit_code == 0, result.output
        assert 'Package:' in result.output and 'upload.txt' in result.output

    def test_schema_option(self, cli):
        output = cli('validate', '--help').output
        assert '--schema' in output and 'instead of the one downloaded into the cache' in output

    def test_schema_not_needed(self, cli, dep, tmp_path):
        # The dummy target's validator needs no schema, so one given is an error, not ignored
        edit(dep, title='T')
        cli('build', dep)
        schema = tmp_path / 'mine.dic'
        schema.write_text('data_mine\n', encoding='utf-8')
        result = cli('validate', dep, '--schema', schema)
        assert result.exit_code == 1
        assert 'Error:' in result.output and '--schema stands in for one schema' in result.output

    def test_schema_missing(self, cli, dep, tmp_path):
        assert cli('validate', dep, '--schema', tmp_path / 'nothing.dic').exit_code == 2

    def test_validate_before_build(self, cli, dep):
        result = cli('validate', dep)
        assert result.exit_code == 1
        assert 'Error:' in result.output and 'run build first' in result.output

    def test_bundle_before_validate(self, cli, dep):
        edit(dep, title='T')
        cli('build', dep)
        result = cli('bundle', dep)
        assert result.exit_code == 1
        assert 'run validate first' in result.output

    def test_not_a_deposition(self, cli, tmp_path):
        result = cli('check', tmp_path)
        assert result.exit_code == 1
        assert 'Error:' in result.output

    def test_invalid_toml(self, cli, dep):
        (dep / 'deposition.toml').write_text('[deposition]\ntarget = "dummy.mx"\n', encoding='utf-8')
        result = cli('check', dep)
        assert result.exit_code == 1
        assert 'Error:' in result.output
