import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.conftest import skipif_not_linux
from xtl import settings
from xtl.jobs import directories
from xtl.jobs.directories import RunDirectory
from xtl_core.system.os.permissions import FilePermissions


def claim(run_directory: RunDirectory) -> Path:
    """Claim in a worker process (a function that can be pickled)."""
    return run_directory.claim()


class TestRunDirectory:
    def test_nothing_on_disk_before_the_claim(self, tmp_path):
        run_directory = RunDirectory(parent=tmp_path / 'processed', job='test')
        run_directory.to_dict(), run_directory.to_json(), repr(run_directory)
        assert list(tmp_path.iterdir()) == []

    def test_is_not_a_path(self, tmp_path):
        run_directory = RunDirectory(parent=tmp_path, job='test')
        with pytest.raises(TypeError, match="Cannot join 'file.txt' to a RunDirectory: it has no path until"):
            run_directory / 'file.txt'
        with pytest.raises(TypeError):
            Path(run_directory)

    @pytest.mark.parametrize('label', ['p21', 'P212121', '1.8A', 'low-res_2', '_'])
    def test_labels(self, tmp_path, label):
        assert RunDirectory(parent=tmp_path, job='test', label=label).claim().name == f'xtl_test_run01_{label}'

    @pytest.mark.parametrize(
        'name',
        ['', 'a b', 'a/b', 'a\\b', '..', 'a.', 'a\n', 'é', 'a:b', '*'],
        ids=[
            'empty',
            'space',
            'slash',
            'backslash',
            'parent',
            'dot-at-end',
            'newline',
            'non-ascii',
            'colon',
            'asterisk',
        ],
    )
    def test_bad_names(self, tmp_path, name):
        with pytest.raises(ValueError):
            RunDirectory(parent=tmp_path, job='test', label=name)
        with pytest.raises(ValueError):
            RunDirectory(parent=tmp_path, job=name)

    @pytest.mark.parametrize('label', [None, 'p21'])
    def test_round_trip(self, tmp_path, label):
        run_directory = RunDirectory(parent=tmp_path, job='test', label=label)
        assert RunDirectory.from_dict(run_directory.to_dict()) == run_directory
        assert RunDirectory.from_json(run_directory.to_json()) == run_directory


class TestClaim:
    def test_creates_the_directory(self, tmp_path):
        directory = RunDirectory(parent=tmp_path / 'a' / 'b', job='test').claim()
        assert directory == tmp_path / 'a' / 'b' / 'xtl_test_run01'
        assert directory.is_dir()

    def test_each_claim_is_a_new_run(self, tmp_path):
        run_directory = RunDirectory(parent=tmp_path, job='test')
        assert [run_directory.claim().name for _ in range(3)] == ['xtl_test_run01', 'xtl_test_run02', 'xtl_test_run03']

    @pytest.mark.parametrize(
        'existing, expected',
        [
            (['xtl_test_run01', 'xtl_test_run04'], 'xtl_test_run05_new'),
            (['xtl_test_run01_a', 'xtl_test_run02_b'], 'xtl_test_run03_new'),
            (['xtl_test_run02_7'], 'xtl_test_run03_new'),
            (['xtl_test_run99'], 'xtl_test_run100_new'),
            (['xtl_test_run99', 'xtl_test_run100'], 'xtl_test_run101_new'),
            (['xtl_other_run07', 'xtl_test_wf_run08', 'my_xtl_test_run09', 'test_run10'], 'xtl_test_run01_new'),
            (['xtl_test_run', 'xtl_test_runs05', 'xtl_test_run06b'], 'xtl_test_run01_new'),
        ],
        ids=['gap', 'labels', 'numeric-label', 'past-99', 'past-100', 'other-jobs', 'not-runs'],
    )
    def test_number(self, tmp_path, existing, expected):
        for name in existing:
            (tmp_path / name).mkdir()
        assert RunDirectory(parent=tmp_path, job='test', label='new').claim().name == expected

    def test_job_name_is_not_a_pattern(self, tmp_path):
        (tmp_path / 'xtl_aXb_run05').mkdir()
        assert RunDirectory(parent=tmp_path, job='a.b').claim().name == 'xtl_a.b_run01'

    def test_file_with_the_name_of_a_run(self, tmp_path):
        (tmp_path / 'xtl_test_run01').touch()
        assert RunDirectory(parent=tmp_path, job='test').claim().name == 'xtl_test_run02'

    def test_parent_is_a_file(self, tmp_path):
        (tmp_path / 'file').touch()
        with pytest.raises(OSError):
            RunDirectory(parent=tmp_path / 'file', job='test').claim()

    def test_name_taken_but_not_listed(self, tmp_path, monkeypatch):
        # Another run made its directory after the listing, or a network disk doesn't show it yet
        (tmp_path / 'xtl_test_run01').mkdir()
        (tmp_path / 'xtl_test_run02').mkdir()
        monkeypatch.setattr(directories.os, 'listdir', lambda path: [])
        assert RunDirectory(parent=tmp_path, job='test').claim().name == 'xtl_test_run03'

    def test_gives_way_to_the_same_number(self, tmp_path, monkeypatch):
        # Another label gets number 1 between the listing and the claim
        listdir, calls = os.listdir, []

        def listdir_with_other(path):
            names = listdir(path)
            if not calls:
                (tmp_path / 'xtl_test_run01_other').mkdir()
            calls.append(names)
            return names

        monkeypatch.setattr(directories.os, 'listdir', listdir_with_other)
        directory = RunDirectory(parent=tmp_path, job='test', label='mine').claim()
        assert directory.name == 'xtl_test_run02_mine'
        assert sorted(listdir(tmp_path)) == ['xtl_test_run01_other', 'xtl_test_run02_mine']

    def test_gives_up(self, tmp_path, monkeypatch):
        # The listing always shows another run with the number just claimed
        monkeypatch.setattr(directories.time, 'sleep', lambda seconds: None)
        monkeypatch.setattr(RunDirectory, '_runs', lambda self: {'other': len(os.listdir(self.parent))})
        with pytest.raises(FileExistsError, match='Could not claim'):
            RunDirectory(parent=tmp_path, job='test').claim()
        assert list(tmp_path.iterdir()) == []

    @pytest.fixture
    def chmods(self, monkeypatch):
        """The ``chmod()`` calls on paths, with permission updates on, as on POSIX."""
        calls = []
        monkeypatch.setattr(directories, 'OS_POSIX', True)
        monkeypatch.setattr(settings.jobs.permissions, 'update', True)
        monkeypatch.setattr(directories.Path, 'chmod', lambda path, mode, **kwargs: calls.append((path, mode)))
        return calls

    def test_permissions(self, tmp_path, chmods):
        run_directory = RunDirectory(parent=tmp_path / 'a' / 'b', job='test')
        mode = settings.jobs.permissions.directories.decimal
        first = run_directory.claim()
        # Deepest first, so that permissions without `x` don't lock the job out of the rest
        assert chmods == [(first, mode), (tmp_path / 'a' / 'b', mode), (tmp_path / 'a', mode)]
        # The parents exist by now, and keep their own
        chmods.clear()
        second = run_directory.claim()
        assert chmods == [(second, mode)]

    def test_permissions_not_updated(self, tmp_path, chmods, monkeypatch):
        monkeypatch.setattr(settings.jobs.permissions, 'update', False)
        assert RunDirectory(parent=tmp_path / 'a', job='test').claim().is_dir()
        assert chmods == []

    def test_permissions_that_cannot_be_set(self, tmp_path, chmods, monkeypatch):
        def fails(path, mode, **kwargs):
            raise PermissionError('not allowed')

        monkeypatch.setattr(directories.Path, 'chmod', fails)
        messages = []
        monkeypatch.setattr(directories.logger, 'warning', lambda msg, *args: messages.append(msg % args))
        directory = RunDirectory(parent=tmp_path, job='test').claim()
        assert directory.is_dir()
        assert messages == [f'Failed to set the permissions of {directory}: not allowed']

    @skipif_not_linux
    def test_permissions_on_disk(self, tmp_path, monkeypatch):
        monkeypatch.setattr(settings.jobs.permissions, 'update', True)
        # Wider than what the usual umask (022) lets through
        monkeypatch.setattr(settings.jobs.permissions, 'directories', FilePermissions(0o770))
        directory = RunDirectory(parent=tmp_path / 'a', job='test').claim()
        for path in (directory, tmp_path / 'a'):
            assert path.stat().st_mode & 0o777 == 0o770

    @pytest.mark.parametrize('executor', [ThreadPoolExecutor, ProcessPoolExecutor], ids=['threads', 'processes'])
    @pytest.mark.parametrize('labelled', [False, True], ids=['no-labels', 'labels'])
    def test_many_at_once(self, tmp_path, executor, labelled):
        runs = [RunDirectory(parent=tmp_path, job='test', label=f'l{i}' if labelled else None) for i in range(24)]
        with executor(max_workers=8) as pool:
            claimed = list(pool.map(claim, runs))
        # No two runs share a directory, or a number; those that gave way left nothing
        assert sorted(claimed) == sorted(tmp_path.iterdir())
        numbers = {directory.name.split('_')[2] for directory in claimed}
        assert len(numbers) == len(runs)
