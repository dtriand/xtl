"""
Made-up runs, and the lists of them that commands write.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tests.jobs.provenance.test_runs import job_data, write_run

STARTED = datetime(2026, 1, 31, 15, 45, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def state_dir(locs, monkeypatch) -> Path:
    """An empty state directory, and no config file."""
    monkeypatch.setattr('platformdirs.user_state_dir', lambda *args, **kwargs: str(locs.root / 'state'))
    return locs.root / 'state'


@pytest.fixture
def write_list(state_dir):
    """Writes a list of runs, as a command does."""

    def write(name: str, *directories: Path | str, header: str = 'job_dir') -> Path:
        file = state_dir / name.partition('_')[0] / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text('\n'.join([header, *map(str, directories)]) + '\n', encoding='utf-8')
        return file

    return write


@pytest.fixture
def runs(locs) -> Path:
    """A directory with three runs of two types of jobs, of which one has failed."""
    directory = locs.root / 'cwd' / 'processed'
    values = [
        ('run1', 'x.FitJob', 'succeeded', {'chi2': 1.23456789, 'outcome': 'complete'}),
        ('run2', 'x.FitJob', 'failed', {}),
        ('run10', 'x.CopyJob', 'succeeded', {'size': 5}),
    ]
    for i, (name, job_cls, status, metrics) in enumerate(values):
        started = STARTED - timedelta(hours=i)
        write_run(
            directory / name,
            **{'job': job_data(job_cls), 'slug': job_cls[2:], 'status': status, 'metrics': metrics},
            **{'started': started, 'finished': started + timedelta(seconds=90)},
            error={'type': 'ValueError', 'message': 'No [data]\nin it'} if status == 'failed' else None,
        )
    return directory
