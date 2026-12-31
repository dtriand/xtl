"""
The progress of the jobs in pools, one line for each pool (see :class:`~xtl.tui.pools.display.PoolDisplay`).
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import timedelta
import math
import time
from typing import TYPE_CHECKING

from rich.color import Color, blend_rgb
from rich.color_triplet import ColorTriplet
from rich.console import Console, ConsoleOptions, RenderableType, RenderResult
from rich.measure import Measurement
from rich.progress_bar import ProgressBar
from rich.segment import Segment
from rich.spinner import Spinner
from rich.style import Style
from rich.table import Column, Table
from rich.text import Text

from xtl.jobs.results import JobStatus
from xtl_core.system.compatibility.py310 import StrEnum

if TYPE_CHECKING:
    from xtl.jobs.pools import BasePool
    from xtl.tui.console import ConsoleIO


class PoolState(StrEnum):
    """
    What a pool does now.
    """

    STARTING = 'starting'
    """None of its jobs has started yet"""
    RUNNING = 'running'
    """At least one job is running"""
    WAITING = 'waiting'
    """Jobs have finished, but none is running, *e.g.* until more are submitted"""
    CANCELLING = 'cancelling'
    """It stops its running jobs"""


# The spinner of each state, and the style of the spinner and the description
_SPINNERS = {
    PoolState.STARTING: ('bounce', 'muted'),
    PoolState.RUNNING: ('dots', 'primary'),
    PoolState.WAITING: ('dots10', 'primary'),
    PoolState.CANCELLING: ('star2', 'warning'),
}

# The parts that pulse need a color that can be made brighter and darker. These are for styles that have one of the
#  terminal's own, which can't
_RUNNING = ColorTriplet(50, 110, 220)
_CANCELLING = ColorTriplet(220, 170, 40)


@dataclass(frozen=True)
class PoolCounts:
    """
    The jobs of a pool, as its progress shows them.
    """

    done: int
    failed: int
    """Those that were cancelled count too, unless the whole pool is being cancelled"""
    running: int
    total: int

    @property
    def finished(self) -> int:
        """How many jobs are done or have failed."""
        return self.done + self.failed


class _Glide:
    """
    Moves towards new values within about half a second, instead of jumping there.
    """

    def __init__(self) -> None:
        self._time: float | None = None
        self._values: tuple[float, ...] = ()

    def move(self, targets: tuple[float, ...]) -> tuple[float, ...]:
        """
        Where the values are now.

        :param targets: Where they should go. The first time, they are there at once.
        """
        now = time.monotonic()
        if self._time is None:
            self._values = targets
        else:
            step = 1 - math.exp(-max(0.0, now - self._time) / 0.2)
            self._values = tuple(old + (new - old) * step for old, new in zip(self._values, targets))
        self._time = now
        return self._values


class _Bar:
    """
    A bar with parts of different lengths, from the left. One without a style of its own pulses.
    """

    def __init__(self, parts: Iterable[tuple[float, str | ColorTriplet]]) -> None:
        """
        :param parts: Where each part ends, from 0 to 1, and its style, or the color it pulses in.
        """
        self._parts = tuple(parts)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        width = options.max_width
        char = '-' if options.legacy_windows or options.ascii_only else '━'
        fade, peak = (console.get_style(name).color.get_truecolor() for name in ('status.fade', 'status.peak'))
        start = 0
        for fraction, style in self._parts:
            end = max(start, min(width, round(width * fraction)))
            if isinstance(style, str):
                yield Segment(char * (end - start), console.get_style(style))
            else:
                yield from self._pulse(char, end - start, style, fade, peak)
            start = end
        # Without colors, the rest would look like the bar
        has_colors = console.color_system is not None and not console.no_color
        yield Segment((char if has_colors else ' ') * (width - start), console.get_style('bar.back'))

    @staticmethod
    def _pulse(
        char: str, length: int, color: ColorTriplet, fade: ColorTriplet, peak: ColorTriplet
    ) -> Iterable[Segment]:
        """
        Waves that move to the right, between a color close to the background and one far from it.
        """
        now = time.monotonic()
        for i in range(length):
            wave = 0.5 * math.sin(2 * math.pi * (i / 20 - now / 1.5)) - 0.3
            blended = blend_rgb(color, peak if wave > 0 else fade, abs(wave))
            yield Segment(char, Style(color=Color.from_triplet(blended)))

    def __rich_measure__(self, console: Console, options: ConsoleOptions) -> Measurement:
        return Measurement(4, options.max_width)


class PoolProgress:
    def __init__(self, *, console: 'ConsoleIO', pool: 'BasePool') -> None:
        """
        The progress of a pool's jobs, read from the pool each time it is drawn.

        With the console's ``fancy_progress``, the bar has a part for the jobs that are done, that have failed and that
        are running, and the last one pulses. Otherwise, or if the console has no colors, it only shows how many have
        finished. It pulses while none is running, and while they are being cancelled, it gets shorter with each that
        has stopped.

        :param console: The console to draw it in. With ``verbose``, the state of the pool is also written out.
        :param pool: The pool whose jobs to show.
        """
        self._console = console
        self._pool = pool
        self._started: float | None = None
        # The cancelled jobs, the running and the finished ones when the pool was told to stop
        self._before_cancel: tuple[int, int, float] | None = None
        self._spinners: dict[PoolState, Spinner] = {}
        self._glide = _Glide()

    def start(self) -> None:
        """
        Start the clock, if it isn't running. Jobs are launched now, so a cancellation before is over.
        """
        if self._started is None:
            self._started = time.monotonic()
        self._before_cancel = None

    def cancel(self) -> None:
        """
        Show from now on that the pool stops its jobs. Call it before the pool does.
        """
        if self._before_cancel is None:
            counts = self.counts()
            fraction = counts.finished / counts.total if counts.total else 0.0
            cancelled = self._pool.counts()[JobStatus.CANCELLED]
            self._before_cancel = (cancelled, len(self._pool.active_jobs()), fraction)

    def counts(self) -> PoolCounts:
        """
        How many jobs there are now.
        """
        counts = self._pool.counts()
        cancelled, running = counts[JobStatus.CANCELLED], counts[JobStatus.RUNNING]
        if self._before_cancel is not None:
            # Those that are cancelled now have not failed, and workers can go on for a while with theirs
            cancelled, running = self._before_cancel[0], len(self._pool.active_jobs())
        return PoolCounts(
            done=counts[JobStatus.DONE],
            failed=counts[JobStatus.FAILED] + cancelled,
            running=running,
            total=sum(counts.values()),
        )

    @property
    def state(self) -> PoolState:
        """What the pool does now."""
        return self._get_state(self.counts())

    def _get_state(self, counts: PoolCounts) -> PoolState:
        if self._before_cancel is not None:
            return PoolState.CANCELLING
        if counts.running:
            return PoolState.RUNNING
        return PoolState.WAITING if counts.finished else PoolState.STARTING

    @staticmethod
    def make_table(bars: Sequence[tuple[str, 'PoolProgress']]) -> Table:
        """
        The progress of pools below each other, with aligned columns.

        :param bars: The progress of each pool, after its label.
        """
        verbose = any(bar._console.verbose for _, bar in bars)
        columns = [Column(no_wrap=True), Column(no_wrap=True)]
        if verbose:
            # As wide as it can get, so that the bar next to it doesn't move
            width = max(
                len(text) for _, bar in bars for text in (bar._describe_running(bar._pool.max_jobs), *PoolState)
            )
            columns += [Column(no_wrap=True), Column(no_wrap=True, justify='right', min_width=width)]
        columns.append(Column(ratio=1))
        columns += [Column(no_wrap=True, justify='right') for _ in range(3)]

        table = Table.grid(*columns, padding=(0, 1), expand=True)
        for label, bar in bars:
            counts = bar.counts()
            state = bar._get_state(counts)
            cells: list[RenderableType] = [bar._make_spinner(state), Text(label)]
            if verbose:
                text = bar._describe_running(counts.running) if state is PoolState.RUNNING else state.value
                cells += ['|', Text(text, _SPINNERS[state][1])]
            table.add_row(
                *cells,
                bar._make_bar(counts, state),
                bar._make_percentage(counts),
                bar._make_counts(counts),
                bar._elapsed,
            )
        return table

    @staticmethod
    def _describe_running(count: int) -> str:
        return f'{count:,} running'

    def _make_spinner(self, state: PoolState) -> Spinner:
        # Always the same one for a state, since it knows when it has started to spin
        if state not in self._spinners:
            name, style = _SPINNERS[state]
            self._spinners[state] = Spinner(name, style=style)
        return self._spinners[state]

    def _get_color(self, style: str, default: ColorTriplet) -> ColorTriplet:
        color = self._console.get_style(style).color
        # Colors of the terminal have none
        return color.triplet or default if color is not None else default

    @property
    def _running(self) -> ColorTriplet:
        return self._get_color('status.primary', _RUNNING)

    @property
    def _cancelling(self) -> ColorTriplet:
        return self._get_color('status.warning', _CANCELLING)

    def _make_bar(self, counts: PoolCounts, state: PoolState) -> RenderableType:
        total = max(1, counts.total)
        console = self._console
        if console.fancy_progress and console.color_system is not None and not console.no_color:
            ends = (counts.done / total, counts.finished / total, (counts.finished + counts.running) / total)
            color = self._cancelling if state is PoolState.CANCELLING else self._running
            return _Bar(zip(self._glide.move(ends), ('status.success', 'status.error', color)))

        if self._before_cancel is not None:
            _, running, fraction = self._before_cancel
            left = min(1.0, counts.running / running) if running else 0.0
            # A color that pulses is drawn as it is on a console without colors
            return _Bar(zip(self._glide.move((fraction * left,)), (self._cancelling,)))
        self._glide.move((counts.finished / total,))
        return ProgressBar(total=total, completed=counts.finished, pulse=state is not PoolState.RUNNING)

    @staticmethod
    def _make_percentage(counts: PoolCounts) -> str:
        # Rounded down: 100% is only for all jobs
        return f'{100 * counts.finished // max(1, counts.total):>3}%'

    @staticmethod
    def _make_counts(counts: PoolCounts) -> Text:
        """
        ``<done>+<failed>/<total>``, or ``<done>/<total>`` if none has failed.
        """
        text = Text().append(f'{counts.done:,}', 'success' if counts.done else 'muted')
        if counts.failed:
            text.append('+', 'muted').append(f'{counts.failed:,}', 'error')
        return text.append(f'/{counts.total:,}', 'muted')

    @property
    def _elapsed(self) -> Text:
        seconds = 0 if self._started is None else int(time.monotonic() - self._started)
        return Text(str(timedelta(seconds=seconds)), 'progress.elapsed')
