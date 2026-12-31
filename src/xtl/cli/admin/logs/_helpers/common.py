"""
What the commands of ``xtl.admin logs`` share.
"""

from collections.abc import Iterator, Sequence

from xtl.shared.cli.log_files import LogFile, Outcome, find_logs
from xtl.shared.cli.logging import current_log

OUTCOME_STYLES = {
    Outcome.COMPLETED: 'success',
    Outcome.FAILED: 'error',
    Outcome.STOPPED: 'warning',
    Outcome.UNFINISHED: 'warning',
}


def iter_logs(words: Sequence[str], own_program: str) -> Iterator[tuple[int | None, LogFile]]:
    """
    The logs of commands, the newest first, each with its number. The number counts all logs, not only those asked for,
    so that it means the same in every list.

    :param words: The program and the command, as they are typed, *e.g.* ``['xtl.saxs', 'compare']`` (default: all).
    :param own_program: The program that asks. Its own logs are only found if it is the program asked for, and have no
        number, or else looking at the logs would change their numbers.
    """
    running = current_log()
    is_own = bool(words) and words[0] == own_program
    logs = [
        log
        for log in find_logs()
        if (log.path.parent.name == own_program) is is_own and (running is None or log.path != running.path)
    ]
    for number, log in enumerate(logs, start=1):
        try:
            # The directory first, since that doesn't read the file
            if not words or log.path.parent.name == words[0] and log.is_of(*words):
                yield None if is_own else number, log
        except OSError:
            continue  # e.g. deleted in the meantime
