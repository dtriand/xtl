from datetime import datetime, timedelta, timezone
import os
import re
import stat

import pytest

import xtl
from xtl.config.settings import XTLSettings
from xtl.shared import environment
from xtl.shared.cli import Caller
from xtl.shared.cli.logging import CommandLog, current_log, get_run_name
from xtl.tui.console import ConsoleIO
from xtl_core.system.compatibility import OS_POSIX

CALLER = Caller('xtl.test', ('plot', '2d'))
STARTED = datetime(2026, 1, 31, 15, 45, tzinfo=timezone(timedelta(hours=1)))


@pytest.fixture(autouse=True)
def state_dir(locs, monkeypatch):
    """An empty state directory, and no config file."""
    directory = locs.root / 'state'
    monkeypatch.setattr('platformdirs.user_state_dir', lambda *args, **kwargs: str(directory))
    monkeypatch.delitem(vars(xtl), 'settings', raising=False)
    for name in environment.LOGGED_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return directory


def make_log(*args, caller=CALLER) -> CommandLog:
    return CommandLog(caller, args, STARTED)


def run(*args, error=None, exit_code=0, text='') -> str:
    """The content of the log of a command."""
    log = make_log(*args)
    try:
        with log:
            log.write(text) if text else None
            log.exit_code = exit_code
            if error is not None:
                raise error
    except BaseException as e:
        assert e is error
    return log.path.read_text(encoding='utf-8')


class TestContent:
    def test_all(self, locs, monkeypatch):
        monkeypatch.setenv('SLURM_JOB_ID', '123')
        monkeypatch.setenv('XTL_TEMP_DIR', 'tmp')
        monkeypatch.setenv('SECRET_TOKEN', 'hidden')
        lines = run('plot', '2d', 'a b.dat', '--csv', text='Some output').splitlines()
        assert re.fullmatch(r'# xtl\.test plot 2d ["\']a b\.dat["\'] --csv', lines[0])
        assert lines[1] == '#'
        assert lines[2] == '# Started:     2026-01-31 15:45:00 +01:00'
        assert lines[3] == f'# Directory:   {locs.local.parent}'
        assert re.fullmatch(rf'# Host:        .+ \(.+\), process {os.getpid()}', lines[4])
        assert lines[5].startswith(f'# xtl:         {xtl.__version__}, Python 3.')
        assert lines[6] == '# Config:      none, default settings used'
        assert lines[7:9] == ['# Environment: XTL_TEMP_DIR=tmp', '#              SLURM_JOB_ID=123']
        assert lines[9:12] == ['', 'Some output', '']
        assert re.fullmatch(r'# Finished:    \d{4}-\d\d-\d\d \d\d:\d\d:\d\d \(.+\), exit code 0', lines[12])
        assert len(lines) == 13

    def test_config(self, locs):
        locs.write(locs.user)
        assert f'# Config:      {locs.user} (user)\n' in run()
        locs.write(locs.local, '[cli')
        text = run()
        assert f'# Config:      {locs.local} (local) could not be read, default settings used\n#              ' in text
        # Nobody loaded the settings
        assert '# Settings:' not in text

    def test_problems_of_the_settings(self, locs, monkeypatch):
        locs.write(locs.user, '[cli]\ncolour = 1')
        monkeypatch.setitem(vars(xtl), 'settings', XTLSettings.initialize())
        assert '# Settings:    Found and ignored unknown keys in the config file: cli.colour\n# Finished' in run()

        locs.write(locs.user, '[units]\ntemperature = "X"')
        monkeypatch.setitem(vars(xtl), 'settings', XTLSettings.initialize())
        text = run()
        assert f'# Settings:    default ones used, since {locs.user} is not valid\n#              units.temp' in text

    @pytest.mark.parametrize(
        'error, exit_code',
        [
            (SystemExit(), 0),
            (SystemExit(2), 2),
            (SystemExit('message'), 1),
            (KeyboardInterrupt(), 130),
            (ValueError('broken'), 1),
        ],
    )
    def test_errors(self, error, exit_code):
        text = run(error=error)
        assert text.endswith(f', exit code {exit_code}\n')
        assert ('Traceback' in text) is not isinstance(error, SystemExit)
        if isinstance(error, ValueError):
            assert 'ValueError: broken\n\n# Finished' in text

    def test_exit_code(self):
        assert run(exit_code=3).endswith(', exit code 3\n')

    def test_arguments_that_are_not_text(self):
        assert '\\udcff' in run('\udcff')


class TestFiles:
    def test_path(self, state_dir):
        with make_log() as log:
            assert log.path == state_dir / 'xtl.test' / 'xtl.test_plot_2d_20260131-154500.log'
            # Written as it goes
            assert log.path.read_text(encoding='utf-8').startswith('# xtl.test')
            assert current_log() is log
        assert current_log() is None
        if OS_POSIX:
            assert stat.S_IMODE(log.path.stat().st_mode) == 0o600

    def test_same_second(self):
        with make_log() as first:
            pass
        with make_log() as second:
            console = ConsoleIO(caller=CALLER)
            assert console.get_log_file() == second.path
            assert console.get_state_file('a.csv').name == 'xtl.test_plot_2d_20260131-154500_2_a.csv'
            # The console of another command has nothing to do with this log
            assert console.get_log_file() != ConsoleIO(caller=Caller('xtl.other')).get_log_file()
        assert first.path.stem == get_run_name(CALLER, STARTED)
        assert second.path.stem == f'{first.path.stem}_2'

    def test_last(self, state_dir):
        for caller in (CALLER, Caller('xtl.other')):
            with make_log(caller=caller) as log:
                # Already while the command runs
                assert (state_dir / 'last').read_text(encoding='utf-8') == f'{log.path}\n'
        assert sorted(path.name for path in state_dir.iterdir()) == ['last', 'xtl.other', 'xtl.test']

    def test_not_the_last(self, state_dir):
        with make_log() as log:
            pass
        with CommandLog(Caller('xtl.other'), [], STARTED, becomes_last=False) as other:
            assert other.path.is_file()
        assert (state_dir / 'last').read_text(encoding='utf-8') == f'{log.path}\n'

    def test_only_the_latest_are_kept(self, state_dir, monkeypatch):
        monkeypatch.setattr('xtl.shared.cli.logging.MAX_LOGS', 2)
        directory = state_dir / 'xtl.test'
        directory.mkdir(parents=True)
        others = [
            'xtl.test_plot_2d_wf_20250101-000000.log',
            'xtl.test_plot_20250101-000000.log',
            'xtl.test_plot_2d_20250101-000000_results.csv',
            'xtl.test_plot_2d_20250101-000000_results.log',
        ]
        old = ['xtl.test_plot_2d_20250101-000000.log', 'xtl.test_plot_2d_20250101-000000_2.log']
        for i, name in enumerate([*others, *old]):
            (directory / name).touch()
            os.utime(directory / name, (i, i))
        with make_log() as log:
            pass
        assert {path.name for path in directory.iterdir()} == {*others, old[1], log.path.name}

    def test_switched_off(self, locs, state_dir):
        locs.write(locs.user, '[cli]\ncmd_logs = false')
        with make_log() as log:
            log.write('nothing happens')
            assert log.path is None and current_log() is None
        assert not state_dir.exists()

    def test_never_stops_the_command(self, state_dir, capsys):
        # A file where the directory should be
        state_dir.write_text('')
        with make_log() as log:
            log.write('nothing happens')
        assert log.path is None and current_log() is None
        errors = capsys.readouterr().err
        assert errors.count('Could not write the log of this command: ') == 1
        assert 'cmd_logs = false' in errors

    def test_no_config_file_is_created(self, locs):
        run()
        assert not any(location.exists for location in XTLSettings.locations())
