import pytest

from xtl.cli.utilities.console import attach_console
from xtl.cli.utilities.exit_codes import exit_codes, get_exit_codes
from xtl.shared.cli import ExitCode


@pytest.mark.parametrize('is_outside', [True, False])
def test_codes_of_a_command(is_outside):
    own = exit_codes({ExitCode.OUTPUT: ['Too large', 'Too small'], ExitCode.USAGE: 'Not found'})
    console = attach_console(yes=True)

    def command(*, console):
        pass

    command = own(console(command)) if is_outside else console(own(command))
    codes = get_exit_codes(command)
    assert list(codes) == [ExitCode.USAGE, ExitCode.OUTPUT, ExitCode.STOPPED]
    assert codes[ExitCode.OUTPUT] == ('Too large', 'Too small')
    # The command's own reasons are the first, then those of the console
    first, second = codes[ExitCode.USAGE]
    assert first == 'Not found' and '--yes' in second


def test_codes_from_the_console():
    def command(*, console):
        pass

    assert get_exit_codes(command) == get_exit_codes(attach_console()(command)) == {}
    codes = get_exit_codes(attach_console(requires=['atsas'], systems=['linux', 'macos'])(command))
    assert list(codes) == [ExitCode.REQUIREMENTS]
    system, program = codes[ExitCode.REQUIREMENTS]
    assert 'only runs on Linux and macOS' in system
    assert ':ext:`atsas`' in program
    # The docs have what is the same for all commands with jobs in one place
    with_jobs = attach_console(jobs=True, requires=['atsas'], systems=['linux'])(command)
    assert with_jobs.has_jobs and get_exit_codes(with_jobs) == {}


@pytest.mark.parametrize(
    'codes',
    [
        {},
        {3: 'A plain number'},
        {ExitCode.SUCCESS: 'It worked'},
        {ExitCode.ERROR: 'A bug'},
        {ExitCode.INPUT: []},
        {ExitCode.INPUT: ''},
    ],
)
def test_invalid_codes(codes):
    with pytest.raises(ValueError, match='Expected at least one `ExitCode`'):
        exit_codes(codes)
