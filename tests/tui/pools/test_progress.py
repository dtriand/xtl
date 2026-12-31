"""
Tests for the progress of pools: what it says about the jobs, and how it looks.
"""

import io
import math
import re

import pytest
from rich.default_styles import DEFAULT_STYLES
from rich.style import Style
from rich.theme import Theme

from xtl.jobs.pools import AsyncPool
from xtl.jobs.results import JobStatus
from xtl.tui.console import ConsoleIO
from xtl.tui.pools import progress
from xtl.tui.pools.progress import PoolCounts, PoolProgress, PoolState
from xtl.tui.styles import XTL

GREEN, RED, PINK, BACK = '32', '31', '38;2;249;38;114', '38;5;237'
D, F, R, Q, C = JobStatus.DONE, JobStatus.FAILED, JobStatus.RUNNING, JobStatus.QUEUED, JobStatus.CANCELLED


@pytest.fixture
def clock(monkeypatch) -> list[float]:
    """The time, which only the test changes."""
    now = [100.0]
    monkeypatch.setattr(progress.time, 'monotonic', lambda: now[0])
    return now


def console(**kwargs) -> ConsoleIO:
    kwargs = {'force_terminal': True, 'color_system': 'truecolor', 'legacy_windows': False, 'width': 100, **kwargs}
    # New styles: rich's own keep the code of the color system that they were first used with, maybe by another test
    theme = Theme({name: Style(color=DEFAULT_STYLES[name].color) for name in ('bar.back', 'bar.complete')})
    return ConsoleIO(file=io.StringIO(), theme=theme, **kwargs)


def make(*jobs: JobStatus, max_jobs: int = 10, **kwargs) -> PoolProgress:
    """The progress of a pool with a job for each status."""
    pool = AsyncPool(max_jobs=max_jobs)
    set_jobs(pool, *jobs)
    return PoolProgress(console=console(**kwargs), pool=pool)


def set_jobs(pool: AsyncPool, *jobs: JobStatus) -> None:
    for i, status in enumerate(jobs):
        pool._set_status(str(i), status)


def render(*bars: tuple[str, PoolProgress]) -> list[str]:
    c = bars[0][1]._console
    with c.capture() as capture:
        c.print(PoolProgress.make_table(bars))
    return capture.get().splitlines()


def plain(line: str) -> str:
    return re.sub(r'\x1b\[[\d;]*m', '', line)


def parts(line: str) -> dict[str, int]:
    """How many cells of the bar have each color; `pulse` for those with a color that changes."""
    cells: dict[str, int] = {}
    for style, text in re.findall(r'\x1b\[([\d;]+)m([━╸╺]+)', line):
        style = style if style in (GREEN, RED, PINK, BACK, '38;2;70;70;70') else 'pulse'
        cells[style] = cells.get(style, 0) + len(text)
    return cells


class TestCounts:
    def test_cancelled_jobs_count_as_failed(self):
        assert make(D, D, F, C, R, Q).counts() == PoolCounts(done=2, failed=2, running=1, total=6)

    def test_but_not_those_that_are_being_cancelled(self):
        progress = make(D, C, R, R, Q)
        progress.cancel()
        set_jobs(progress._pool, D, C, C, R, C)
        # Called again when the pool exits
        progress.cancel()
        assert progress.counts() == PoolCounts(done=1, failed=1, running=1, total=5)

    @pytest.mark.parametrize(
        'jobs, state',
        [
            ((), PoolState.STARTING),
            ((Q, Q), PoolState.STARTING),
            ((R, Q), PoolState.RUNNING),
            ((D, R), PoolState.RUNNING),
            ((D, Q), PoolState.WAITING),
            ((F,), PoolState.WAITING),
        ],
    )
    def test_state(self, jobs, state):
        progress = make(*jobs)
        assert progress.state == state
        progress.cancel()
        assert progress.state == PoolState.CANCELLING
        progress.start()
        assert progress.state == state


class TestTable:
    def test_columns_are_aligned_and_stay_where_they_are(self):
        bars = [
            ('Plotting', make(R, R, D, D, verbose=1)),
            ('Merging', make(*[D] * 100, *[Q] * 20, verbose=1)),
            ('[b]', make(*[R] * 10, D, verbose=1)),
        ]
        lines = [plain(line) for line in render(*bars)]
        assert [line[2:].partition(' ━')[0] for line in lines] == [
            'Plotting |  2 running',
            'Merging  |    waiting',
            '[b]      | 10 running',
        ]
        assert [line.split()[-3:] for line in lines] == [
            ['50%', '2/4', '0:00:00'],
            ['83%', '100/120', '0:00:00'],
            ['9%', '1/11', '0:00:00'],
        ]
        for text in ('|', '━', '%', '0:00:00'):
            assert len({line.index(text) for line in lines}) == 1
        assert {len(line) for line in lines} == {100}

        # The bar of a pool doesn't move when its last job stops running
        set_jobs(bars[0][1]._pool, D, D)
        assert plain(render(*bars)[0]).index('━') == lines[0].index('━')

    @pytest.mark.parametrize('verbose, start', [(0, 'Plotting '), (1, 'Plotting |  2 running ')])
    def test_state_in_words(self, verbose, start):
        (line,) = render(('Plotting', make(R, R, D, verbose=verbose)))
        assert plain(line)[2:].partition('━')[0] == start

    @pytest.mark.parametrize(
        'jobs, text, colors',
        [
            ((Q,) * 3, '0/3', [('0', '2')]),
            ((D, D, Q), '2/3', [('2', '32')]),
            ((D, F, Q), '1+1/3', [('1', '32'), ('+', '2'), ('1', '31')]),
            ((F, Q, Q), '0+1/3', [('0', '2'), ('+', '2'), ('1', '31')]),
        ],
    )
    def test_counts(self, jobs, text, colors):
        (line,) = render(('Merging', make(*jobs)))
        assert plain(line).split()[-2] == text
        expected = [*colors, ('/3', '2')]
        assert ''.join(f'\x1b[{color}m{part}\x1b[0m' for part, color in expected) in line

    def test_only_all_jobs_are_100_percent(self):
        assert ' 99% ' in plain(render(('Merging', make(*[D] * 399, R)))[0])
        assert '100% ' in plain(render(('Merging', make(*[D] * 400)))[0])

    def test_time(self, clock):
        progress = make(Q)
        clock[0] += 5
        progress.start()
        clock[0] += 65
        progress.start()
        assert plain(render(('Merging', progress))[0]).endswith('0:01:05')


class TestBar:
    def test_fancy(self, clock):
        progress = make(D, D, F, R, R, R, Q, Q, Q, Q, width=130)
        before = render(('Merging', progress))[0]
        cells = parts(before)
        width = sum(cells.values())
        for color, fraction in ((GREEN, 0.2), (RED, 0.1), ('pulse', 0.3), (BACK, 0.4)):
            assert cells[color] == pytest.approx(width * fraction, abs=1)
        clock[0] += 0.3
        after = render(('Merging', progress))[0]
        assert after != before and parts(after) == cells

        # It moves there within a moment
        set_jobs(progress._pool, D, D, F, D, D, D)
        clock[0] += 0.1
        assert cells[GREEN] < parts(render(('Merging', progress))[0])[GREEN] < width // 2
        clock[0] += 5
        assert parts(render(('Merging', progress))[0])[GREEN] == pytest.approx(width / 2, abs=1)

    @pytest.mark.parametrize('styles', XTL.values())
    @pytest.mark.parametrize('is_cancelling, name', [(False, 'status.primary'), (True, 'status.warning')])
    def test_pulses_in_the_color_of_the_style(self, clock, styles, is_cancelling, name):
        progress = make(R, styles=styles)
        if is_cancelling:
            progress.cancel()
        # The wave is at its color, neither brighter nor darker, where the sine is 0.6
        clock[0] = -1.5 * math.asin(0.6) / (2 * math.pi)
        color = progress._console.get_style(name).color.triplet
        assert f'\x1b[38;2;{color.red};{color.green};{color.blue}m━' in render(('Merging', progress))[0]

    def test_simple(self, clock):
        progress = make(D, F, R, Q, fancy_progress=False)
        line = render(('Merging', progress))[0]
        cells = parts(line)
        assert set(cells) == {PINK, BACK}
        assert cells[PINK] == pytest.approx(sum(cells.values()) / 2, abs=1)
        clock[0] += 0.3
        assert parts(render(('Merging', progress))[0]) == cells

        # It pulses while nothing runs
        set_jobs(progress._pool, D, F, D)
        assert 'pulse' in parts(render(('Merging', progress))[0])

    def test_simple_gets_shorter_while_cancelling(self, clock):
        progress = make(D, D, D, D, R, R, R, R, fancy_progress=False)
        width = sum(parts(render(('Merging', progress))[0]).values())
        progress.cancel()
        lengths = []
        for i in range(5):
            set_jobs(progress._pool, D, D, D, D, *[C] * i)
            clock[0] += 5
            line = render(('Merging', progress))[0]
            lengths.append(width - parts(line)[BACK])
            # The counts stay
            assert ' 50% ' in plain(line) and ' 4/8 ' in plain(line)
        assert lengths == pytest.approx([width * n / 8 for n in (4, 3, 2, 1, 0)], abs=1)

    @pytest.mark.parametrize(
        'kwargs', [{'color_system': None}, {'no_color': True}, {'color_system': None, 'force_terminal': False}]
    )
    def test_simple_without_colors(self, clock, kwargs):
        progress = make(D, F, R, Q, **kwargs)

        def length() -> int:
            return len(re.findall('[━╸]', plain(render(('Merging', progress))[0])))

        # The rest of the bar is empty, since it would look the same
        half = length()
        assert 30 < half < 40
        progress.cancel()
        clock[0] += 5
        assert length() == pytest.approx(half, abs=1)
        set_jobs(progress._pool, D, F, C)
        clock[0] += 5
        assert length() == 0
