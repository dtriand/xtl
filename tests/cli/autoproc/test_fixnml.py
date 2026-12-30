from pathlib import Path
import tempfile

from hypothesis import given, strategies as st
import pytest
from typer.testing import CliRunner

f90nml = pytest.importorskip('f90nml')
autoproc_cli = pytest.importorskip('xtl.cli.autoproc')
fixnml = pytest.importorskip('xtl.cli.autoproc.fixnml')


def _write_nml(path: Path, templates: list[str]) -> Path:
    blocks = [f"&SIMCAL_SWEEP_LIST\n    NAME_TEMPLATE = '{template}'\n/\n" for template in templates]
    path.write_text(''.join(blocks), encoding='utf-8')
    return path


def _invoke_fixnml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *args: str):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    return runner.invoke(autoproc_cli.app, ['fixnml', *args], env={'COLUMNS': '500'})


class TestFixnmlCheck:
    def test_check_fails_when_directory_exists_but_no_matching_files(self, tmp_path, monkeypatch):
        """Regression test for issue #1: existing target directory without matching images must fail --check."""
        processed_dir = tmp_path / 'processed' / 'data' / 'dataset1'
        processed_dir.mkdir(parents=True)
        (processed_dir / 'unrelated.log').write_text('not an image', encoding='utf-8')

        out_dir = tmp_path / 'out'
        out_dir.mkdir()
        nml_file = _write_nml(
            tmp_path / 'stratcal_gen.nml',
            [
                '/mnt/beegfs7/RAW_DATA/dataset1/img1_????.cbf',
                '/mnt/beegfs7/RAW_DATA/dataset1/img2_????.cbf',
            ],
        )

        result = _invoke_fixnml(
            tmp_path,
            monkeypatch,
            str(nml_file),
            '--from=/mnt/beegfs7/RAW_DATA',
            f'--to={(tmp_path / "processed" / "data").as_posix()}',
            f'--out_dir={out_dir}',
            '--check',
            '--overwrite',
        )

        assert result.exit_code != 0
        assert 'Failed to update all sweeps' in result.stdout
        assert not (out_dir / 'stratcal_gen_updated.nml').exists()
        assert list(tmp_path.glob('updated_nml_*.csv')) == []

    def test_check_passes_when_matching_images_exist(self, tmp_path, monkeypatch):
        raw_dir = tmp_path / 'raw' / 'data' / 'dataset1'
        raw_dir.mkdir(parents=True)
        (raw_dir / 'img1_0001.cbf.gz').write_bytes(b'')
        (raw_dir / 'img2_0001.cbf.gz').write_bytes(b'')

        out_dir = tmp_path / 'out'
        out_dir.mkdir()
        nml_file = _write_nml(
            tmp_path / 'stratcal_gen.nml',
            [
                '/mnt/beegfs7/RAW_DATA/dataset1/img1_????.cbf.gz',
                '/mnt/beegfs7/RAW_DATA/dataset1/img2_????.cbf.gz',
            ],
        )
        new_root = (tmp_path / 'raw' / 'data').as_posix()

        result = _invoke_fixnml(
            tmp_path,
            monkeypatch,
            str(nml_file),
            '--from=/mnt/beegfs7/RAW_DATA',
            f'--to={new_root}',
            f'--out_dir={out_dir}',
            '--check',
            '--overwrite',
        )

        assert result.exit_code == 0, result.stdout
        updated_nml = out_dir / 'stratcal_gen_updated.nml'
        assert updated_nml.exists()
        parsed = f90nml.read(updated_nml)
        templates = [sweep['name_template'] for sweep in parsed['simcal_sweep_list']]
        assert templates == [
            f'{new_root}/dataset1/img1_????.cbf.gz',
            f'{new_root}/dataset1/img2_????.cbf.gz',
        ]
        csv_files = list(tmp_path.glob('updated_nml_*.csv'))
        assert len(csv_files) == 1
        assert str(updated_nml.resolve()) in csv_files[0].read_text(encoding='utf-8')

    def test_check_fails_when_only_some_sweeps_match(self, tmp_path, monkeypatch):
        raw_dir = tmp_path / 'raw' / 'dataset1'
        raw_dir.mkdir(parents=True)
        (raw_dir / 'sweep1_0001.cbf').write_bytes(b'')

        out_dir = tmp_path / 'out'
        out_dir.mkdir()
        nml_file = _write_nml(
            tmp_path / 'stratcal_gen.nml',
            [
                '/old/dataset1/sweep1_????.cbf',
                '/old/dataset1/sweep2_????.cbf',
            ],
        )

        result = _invoke_fixnml(
            tmp_path,
            monkeypatch,
            str(nml_file),
            '--from=/old',
            f'--to={(tmp_path / "raw").as_posix()}',
            f'--out_dir={out_dir}',
            '--check',
        )

        assert result.exit_code != 0
        assert 'Failed to update all sweeps' in result.stdout
        assert not (out_dir / 'stratcal_gen_updated.nml').exists()
        assert list(tmp_path.glob('updated_nml_*.csv')) == []

    def test_check_fails_when_directory_does_not_exist(self, tmp_path, monkeypatch):
        out_dir = tmp_path / 'out'
        out_dir.mkdir()
        nml_file = _write_nml(tmp_path / 'stratcal_gen.nml', ['/old/missing/img_????.cbf'])

        result = _invoke_fixnml(
            tmp_path,
            monkeypatch,
            str(nml_file),
            '--from=/old',
            f'--to={(tmp_path / "new").as_posix()}',
            f'--out_dir={out_dir}',
            '--check',
        )

        assert result.exit_code != 0
        assert 'Directory does not exist' in result.stdout
        assert not (out_dir / 'stratcal_gen_updated.nml').exists()

    def test_check_fails_when_parent_path_is_a_file(self, tmp_path, monkeypatch):
        not_a_dir = tmp_path / 'not_a_dir'
        not_a_dir.write_text('file', encoding='utf-8')
        out_dir = tmp_path / 'out'
        out_dir.mkdir()
        nml_file = _write_nml(tmp_path / 'stratcal_gen.nml', ['/old/img_????.cbf'])

        result = _invoke_fixnml(
            tmp_path,
            monkeypatch,
            str(nml_file),
            '--from=/old',
            f'--to={not_a_dir.as_posix()}',
            f'--out_dir={out_dir}',
            '--check',
        )

        assert result.exit_code != 0
        assert 'Directory does not exist' in result.stdout
        assert not (out_dir / 'stratcal_gen_updated.nml').exists()

    def test_check_ignores_matching_subdirectory(self, tmp_path, monkeypatch):
        raw_dir = tmp_path / 'raw'
        (raw_dir / 'dataset1_0001.cbf').mkdir(parents=True)
        out_dir = tmp_path / 'out'
        out_dir.mkdir()
        nml_file = _write_nml(tmp_path / 'stratcal_gen.nml', ['/old/dataset1_????.cbf'])

        result = _invoke_fixnml(
            tmp_path,
            monkeypatch,
            str(nml_file),
            '--from=/old',
            f'--to={raw_dir.as_posix()}',
            f'--out_dir={out_dir}',
            '--check',
        )

        assert result.exit_code != 0
        assert not (out_dir / 'stratcal_gen_updated.nml').exists()

    def test_check_handles_symlinks(self, tmp_path, monkeypatch):
        raw_dir = tmp_path / 'raw'
        raw_dir.mkdir()
        out_dir = tmp_path / 'out'
        out_dir.mkdir()

        broken_link = raw_dir / 'img_0001.cbf'
        try:
            broken_link.symlink_to(tmp_path / 'nonexistent_target.cbf')
        except OSError:
            pytest.skip('Symlinks are not supported in this environment')

        nml_file = _write_nml(tmp_path / 'stratcal_gen.nml', ['/old/img_????.cbf'])
        result_broken = _invoke_fixnml(
            tmp_path,
            monkeypatch,
            str(nml_file),
            '--from=/old',
            f'--to={raw_dir.as_posix()}',
            f'--out_dir={out_dir}',
            '--check',
        )
        assert result_broken.exit_code != 0

        real_target = tmp_path / 'real_target.cbf'
        real_target.write_bytes(b'')
        broken_link.unlink()
        broken_link.symlink_to(real_target)

        result_valid = _invoke_fixnml(
            tmp_path,
            monkeypatch,
            str(nml_file),
            '--from=/old',
            f'--to={raw_dir.as_posix()}',
            f'--out_dir={out_dir}',
            '--check',
        )
        assert result_valid.exit_code == 0, result_valid.stdout

    @pytest.mark.parametrize(
        'template_name, actual_file',
        [
            ('dataset1_####.cbf.gz', 'dataset1_0001.cbf.gz'),
            ('dataset1_master.h5', 'dataset1_master.h5'),
            ('sample_[1]_????.cbf', 'sample_[1]_0001.cbf'),
        ],
        ids=['hash-placeholders', 'exact-h5-filename', 'literal-brackets'],
    )
    def test_check_single_sweep_and_template_variants(self, tmp_path, monkeypatch, template_name, actual_file):
        raw_dir = tmp_path / 'raw'
        raw_dir.mkdir()
        (raw_dir / actual_file).write_bytes(b'')

        out_dir = tmp_path / 'out'
        out_dir.mkdir()
        nml_file = _write_nml(tmp_path / 'stratcal_gen.nml', [f'/old/{template_name}'])

        result = _invoke_fixnml(
            tmp_path,
            monkeypatch,
            str(nml_file),
            '--from=/old',
            f'--to={raw_dir.as_posix()}',
            f'--out_dir={out_dir}',
            '--check',
        )

        assert result.exit_code == 0, result.stdout
        parsed = f90nml.read(out_dir / 'stratcal_gen_updated.nml')
        assert parsed['simcal_sweep_list']['name_template'] == f'{raw_dir.as_posix()}/{template_name}'

    def test_literal_brackets_do_not_act_as_glob_character_class(self, tmp_path, monkeypatch):
        raw_dir = tmp_path / 'raw'
        raw_dir.mkdir()
        (raw_dir / 'sample_1_0001.cbf').write_bytes(b'')

        out_dir = tmp_path / 'out'
        out_dir.mkdir()
        nml_file = _write_nml(tmp_path / 'stratcal_gen.nml', ['/old/sample_[1]_????.cbf'])

        result = _invoke_fixnml(
            tmp_path,
            monkeypatch,
            str(nml_file),
            '--from=/old',
            f'--to={raw_dir.as_posix()}',
            f'--out_dir={out_dir}',
            '--check',
        )

        assert result.exit_code != 0

    def test_without_check_updates_even_if_target_missing(self, tmp_path, monkeypatch):
        out_dir = tmp_path / 'out'
        out_dir.mkdir()
        nml_file = _write_nml(tmp_path / 'stratcal_gen.nml', ['/old/dataset/img_????.cbf'])

        result = _invoke_fixnml(
            tmp_path,
            monkeypatch,
            str(nml_file),
            '--from=/old',
            '--to=/nonexistent/new',
            f'--out_dir={out_dir}',
        )

        assert result.exit_code == 0, result.stdout
        parsed = f90nml.read(out_dir / 'stratcal_gen_updated.nml')
        assert parsed['simcal_sweep_list']['name_template'] == '/nonexistent/new/dataset/img_????.cbf'

    def test_overwrite_flag(self, tmp_path, monkeypatch):
        out_dir = tmp_path / 'out'
        out_dir.mkdir()
        existing = out_dir / 'stratcal_gen_updated.nml'
        existing.write_text('existing', encoding='utf-8')
        nml_file = _write_nml(tmp_path / 'stratcal_gen.nml', ['/old/img_????.cbf'])

        fail_res = _invoke_fixnml(
            tmp_path, monkeypatch, str(nml_file), '--from=/old', '--to=/new', f'--out_dir={out_dir}'
        )
        assert fail_res.exit_code != 0

        ok_res = _invoke_fixnml(
            tmp_path, monkeypatch, str(nml_file), '--from=/old', '--to=/new', f'--out_dir={out_dir}', '--overwrite'
        )
        assert ok_res.exit_code == 0, ok_res.stdout


class TestTemplateMatchingHelpers:
    @pytest.mark.parametrize('path', [Path('/'), Path(''), Path('.'), Path('..')])
    def test_empty_or_special_template_name_returns_false(self, path):
        assert fixnml._has_matching_files(path) is False

    @given(
        prefix=st.text(alphabet='abcdefghijklmnopqrstuvwxyz0123456789_-[]', min_size=1, max_size=12),
        placeholder_char=st.sampled_from(['?', '#']),
        placeholder_len=st.integers(min_value=1, max_value=6),
        frame_digits=st.text(alphabet='0123456789', min_size=1, max_size=6),
        suffix=st.sampled_from(['.cbf', '.cbf.gz', '.h5', '.img']),
    )
    def test_property_placeholder_template_matches_only_when_file_exists(
        self, prefix, placeholder_char, placeholder_len, frame_digits, suffix
    ):
        template_name = f'{prefix}_{placeholder_char * placeholder_len}{suffix}'
        concrete_name = f'{prefix}_{frame_digits}{suffix}'

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            template = root / template_name

            # Empty directory never matches
            assert fixnml._has_matching_files(template) is False

            # A matching subdirectory alone must not satisfy the file check
            (root / concrete_name).mkdir()
            assert fixnml._has_matching_files(template) is False
            (root / concrete_name).rmdir()

            # A matching regular file always satisfies the check
            (root / concrete_name).write_bytes(b'')
            assert fixnml._has_matching_files(template) is True

    @given(
        stem_a=st.text(alphabet='abcdefghijklmnopqrstuvwxyz0123456789_-[]', min_size=1, max_size=10),
        stem_b=st.text(alphabet='abcdefghijklmnopqrstuvwxyz0123456789_-[]', min_size=1, max_size=10),
    )
    def test_property_literal_template_matches_exact_file_only(self, stem_a, stem_b):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            file_a = f'{stem_a}.h5'
            file_b = f'{stem_b}.h5'
            (root / file_a).write_bytes(b'')

            assert fixnml._has_matching_files(root / file_a) is True
            if stem_a.lower() != stem_b.lower():
                assert fixnml._has_matching_files(root / file_b) is False
