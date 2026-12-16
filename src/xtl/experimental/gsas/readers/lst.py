"""
Reader for the listing (``.LST``) that GSAS (GSAS/EXPGUI) appends to on every program run.

:func:`read_lst` splits the listing into the runs of each program, in file order. Runs of GENLES and POWPREF are
parsed further, on first access, for what the deposition needs: refinement statistics per least-squares cycle, and
the raw data file of each histogram. Every other run keeps only its banner and lines.

The layout of the listing is inferred from a few examples; parsing is tolerant, so what isn't found is ``None`` or
empty rather than an error.
"""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Generic, TypeVar, overload

__all__ = [
    'GENLESCycle',
    'GENLESHistogram',
    'GENLESParameter',
    'GENLESRestraint',
    'GENLESRun',
    'GSASListing',
    'GSASRun',
    'GSASRuns',
    'POWPREFRun',
    'read_lst',
    'read_lst_string',
]

# A number as Fortran writes it, with an optional E or D exponent
_NUMBER = r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?'

# The banner that opens every program run, e.g. `|            Program GENLES Version Win32            |`
_BANNER = re.compile(r'\|\s*Program\s+(?P<program>\w+)\s+Version\s+(?P<version>\S+)\s*\|')
_DISTRIBUTED = re.compile(r'Distributed on\s+(?P<date>.+?)\s*\|')

# The date in a page header, e.g. `Jul 29 12:10:28 2021`, with or without the weekday before it
_PAGE_DATE = re.compile(
    r'(?P<month>[A-Z][a-z]{2})\s+(?P<day>\d{1,2})\s+(?P<time>\d{1,2}:\d{2}:\d{2})\s+(?P<year>\d{4})'
)

# GENLES
_BANDWIDTH = re.compile(r'LS Matrix bandwidth is\s*(?P<n>\d+)')
_CYCLE = re.compile(r'Cycle\s*(?P<cycle>\d+)\s+There were\s+(?P<n>\d+)\s+observations')
_REDUCED_CHI2 = re.compile(rf'Reduced CHI\*\*2 =\s*(?P<chi2>{_NUMBER})\s+for\s+(?P<n>\d+)\s+variables')
_MARQUARDT = re.compile(rf'Marquardt factor for this cycle =\s*(?P<f>{_NUMBER})')
_FINAL_SHIFT = re.compile(rf'Final variable sum\(\(shift/esd\)\*\*2\) for cycle\s*\d+:\s*(?P<sum>{_NUMBER})')
_REFLN_STATS = re.compile(
    rf'Histogram\s+(?P<hist>\d+)\s+Type\s+(?P<type>\S+)\s+Nobs\s*=\s*(?P<n>\d+)\s+R\(F\*\*2\)\s*=\s*(?P<r>{_NUMBER})'
)
_RESTRAINT_TITLE = re.compile(r'^\s*Title:\s*(?P<title>.*?)\s*$')
_RESTRAINT_CHI2 = re.compile(rf'^\s*(?P<label>.+?)\s+CHI\*\*2 contribution\s*:\s*(?P<chi2>{_NUMBER})\s*/\s*(?P<n>\d+)')
_PROFILE_TITLE = re.compile(
    r'Profile coefficients for histogram no\.\s*(?P<hist>\d+)\s+and for phase no\.\s*(?P<phase>\d+)'
)
# A row of a coefficient table, e.g. ` Value    :  9.659E+01 -4.907E+00`
_COEFF_ROW = re.compile(r'^\s*(?P<label>Coeff\.|Value|Sigmas|Shift/esd)\s*:(?P<rest>.*)$')

# POWPREF
_RAW_FILE = re.compile(r'Data for bank\s+\d+\s+read from file\s+(?P<file>.+?)\s*$')
_HISTOGRAM_NO = re.compile(r'Histogram no\.\s*(?P<hist>\d+)\s+on file')

# GSAS programs that write to the listing; each is an attribute of GSASListing, e.g. `lst.genles`
_PROGRAMS = (
    'BIJCALC',
    'DISAGL',
    'EXPEDT',
    'FORPLOT',
    'FORSRH',
    'FOURIER',
    'GENLES',
    'GSAS2CIF',
    'GSAS2PDB',
    'HSTDMP',
    'POWPLOT',
    'POWPREF',
    'RAWPLOT',
    'REFLIST',
)


def _float(text: str) -> float:
    return float(text.replace('D', 'E').replace('d', 'e'))


def _float_or_none(text: str) -> float | None:
    """A number, or ``None`` if it isn't one (e.g. a field overflow, ``********``)."""
    try:
        return _float(text)
    except ValueError:
        return None


def _page_date(line: str) -> datetime | None:
    m = _PAGE_DATE.search(line)
    if m is None:
        return None
    try:
        return datetime.strptime(f'{m["month"]} {m["day"]} {m["time"]} {m["year"]}', '%b %d %H:%M:%S %Y')
    except ValueError:
        return None


@dataclass
class GSASRun:
    """One run of a GSAS program, from its banner to the next program's."""

    program: str
    """Program name, e.g. ``GENLES``"""
    version: str
    """Version in the banner, e.g. ``Win32``"""
    start_line: int
    """Line number in the listing where the run starts, from 1"""
    lines: list[str] = field(repr=False)
    """The run's lines"""

    @cached_property
    def distributed(self) -> str | None:
        """Release date of the GSAS build, from the banner, e.g. ``Fri Apr 18 10:12:00 2014``."""
        for line in self.lines[:10]:
            if m := _DISTRIBUTED.search(line):
                return m['date']
        return None

    @cached_property
    def timestamp(self) -> datetime | None:
        """When the run started, from its first page header."""
        for line in self.lines[:10]:
            if line.startswith('1') and (date := _page_date(line)) is not None:
                return date
        return None


@dataclass
class GENLESHistogram:
    """A histogram's statistics in a GENLES cycle, from the powder and reflection data tables."""

    index: int
    """Histogram number in GSAS"""
    type: str
    """Histogram type, e.g. ``PXC`` (powder, X-ray, constant wavelength)"""
    n_data: int | None = None
    """Number of profile points fitted"""
    sum_wd2: float | None = None
    """Σw(y_obs - y_calc)²"""
    wRp: float | None = None
    Rp: float | None = None
    wRp_bknd: float | None = None
    """wRp with the background subtracted"""
    Rp_bknd: float | None = None
    """Rp with the background subtracted"""
    n_reflections: int | None = None
    """Number of reflections, from the reflection data table"""
    R_Fsqd: float | None = None
    """R(F²), from the reflection data table"""


@dataclass
class GENLESRestraint:
    """A restraint type's contribution to χ² in a GENLES cycle."""

    label: str
    """Label in the listing, e.g. ``Bond restraint``"""
    title: str | None
    """Title of its table, e.g. ``Bond distance restraints``"""
    chi2: float
    """Contribution to χ²"""
    number: int
    """Number of restraints"""


@dataclass
class GENLESParameter:
    """A coefficient in a GENLES cycle, e.g. a profile coefficient."""

    name: str
    """Name in the listing, e.g. ``GU`` or ``D1``"""
    value: float | None
    """Value after the cycle; ``None`` if it overflowed its field"""
    su: float | None = None
    """s.u.; ``None`` if it wasn't refined"""
    shift_su: float | None = None
    """The cycle's shift over the s.u.; ``None`` if it wasn't refined"""

    @property
    def refined(self) -> bool:
        return self.su is not None


@dataclass
class GENLESCycle:
    """A least-squares cycle of GENLES, from its ``Cycle N There were …`` line to the next cycle's."""

    number: int
    """Cycle number, counted over all runs of the experiment"""
    n_observations: int
    """Number of observations, restraints included"""
    lines: list[str] = field(repr=False)
    """The cycle's lines"""

    def _last(self, pattern: re.Pattern) -> re.Match | None:
        m = None
        for line in self.lines:
            m = pattern.search(line) or m
        return m

    @property
    def complete(self) -> bool:
        """Whether the cycle ran to its end (its final sum of (shift/esd)² is listed)."""
        return self.sum_shift_esd2 is not None

    @cached_property
    def reduced_chi2(self) -> float | None:
        m = self._last(_REDUCED_CHI2)
        return None if m is None else _float(m['chi2'])

    @cached_property
    def n_parameters(self) -> int | None:
        """Number of refined variables."""
        m = self._last(_REDUCED_CHI2)
        return None if m is None else int(m['n'])

    @cached_property
    def marquardt_factor(self) -> float | None:
        m = self._last(_MARQUARDT)
        return None if m is None else _float(m['f'])

    @cached_property
    def sum_shift_esd2(self) -> float | None:
        """Σ(shift/esd)² of the cycle; ``None`` if the cycle didn't finish."""
        m = self._last(_FINAL_SHIFT)
        return None if m is None else _float(m['sum'])

    @cached_property
    def histograms(self) -> dict[int, GENLESHistogram]:
        """Per-histogram statistics, keyed by GSAS histogram number."""
        histograms: dict[int, GENLESHistogram] = {}

        def get(index: int, type_: str) -> GENLESHistogram:
            return histograms.setdefault(index, GENLESHistogram(index, type_))

        for line in self.lines:
            words = line.split()
            # Powder data row: Hstgm n type bank Ndata Sum(w*d**2) wRp Rp wRp(-bknd) Rp(-bknd) ...
            if len(words) >= 10 and words[0] == 'Hstgm':
                try:
                    index, n_data = int(words[1]), int(words[4])
                    values = [_float(w) for w in words[5:10]]
                except ValueError:
                    continue
                h = get(index, words[2])
                h.n_data = n_data
                h.sum_wd2, h.wRp, h.Rp, h.wRp_bknd, h.Rp_bknd = values
            elif m := _REFLN_STATS.search(line):
                h = get(int(m['hist']), m['type'])
                h.n_reflections, h.R_Fsqd = int(m['n']), _float(m['r'])
        return histograms

    @cached_property
    def totals(self) -> GENLESHistogram | None:
        """The ``Powder totals`` row, over all histograms, with index 0 and type ``''``."""
        totals = None
        for line in self.lines:
            words = line.split()
            # Powder totals Ndata Sum(w*d**2) wRp Rp wRp(-bknd) Rp(-bknd) ...
            if len(words) >= 8 and words[:2] == ['Powder', 'totals']:
                try:
                    totals = GENLESHistogram(0, '', int(words[2]), *(_float(w) for w in words[3:8]))
                except ValueError:
                    continue
        return totals

    @cached_property
    def restraints(self) -> dict[str, GENLESRestraint]:
        """χ² contributions per restraint type, keyed by label; the total is :attr:`restraints_total`."""
        restraints, title = {}, None
        for line in self.lines:
            if m := _RESTRAINT_TITLE.match(line):
                title = m['title']
            elif (m := _RESTRAINT_CHI2.match(line)) and not m['label'].startswith('Total'):
                restraints[m['label']] = GENLESRestraint(m['label'], title, _float(m['chi2']), int(m['n']))
                title = None
        return restraints

    @cached_property
    def restraints_total(self) -> GENLESRestraint | None:
        """The total χ² contribution of the restraints, and their number."""
        total = None
        for line in self.lines:
            if (m := _RESTRAINT_CHI2.match(line)) and m['label'].startswith('Total'):
                total = GENLESRestraint(m['label'], None, _float(m['chi2']), int(m['n']))
        return total

    @cached_property
    def profile_coefficients(self) -> dict[tuple[int, int], dict[str, GENLESParameter]]:
        """
        The profile coefficients of each histogram and phase, keyed by ``(histogram, phase)`` and then by name, e.g.
        ``GU`` or the strain terms ``D1`` to ``D6``.

        Each table is printed as groups of ``Coeff.``, ``Value``, ``Sigmas`` and ``Shift/esd`` rows; the last two are
        blank under coefficients that weren't refined, so their values are matched to a column by where they end.
        """
        tables: dict[tuple[int, int], dict[str, GENLESParameter]] = {}
        table: dict[str, GENLESParameter] | None = None
        names: list[str] = []
        columns: list[tuple[int, GENLESParameter]] = []
        for line in self.lines:
            if m := _PROFILE_TITLE.search(line):
                table, names, columns = tables.setdefault((int(m['hist']), int(m['phase'])), {}), [], []
                continue
            if table is None:
                continue
            m = _COEFF_ROW.match(line)
            if m is None:
                # The table ends at the first line that isn't one of its rows
                if line.strip():
                    table = None
                continue
            label, rest = m['label'], m['rest']
            if label == 'Coeff.':
                names, columns = rest.split(), []
            elif label == 'Value':
                values = [(v.end(), v.group()) for v in re.finditer(r'\S+', rest)]
                columns = [(end, GENLESParameter(name, _float_or_none(v))) for name, (end, v) in zip(names, values)]
                table.update({p.name: p for _, p in columns})
            elif columns:
                for v in re.finditer(r'\S+', rest):
                    _, p = min(columns, key=lambda c: abs(c[0] - v.end()))
                    if label == 'Sigmas':
                        p.su = _float_or_none(v.group())
                    else:
                        p.shift_su = _float_or_none(v.group())
        return tables


@dataclass
class GENLESRun(GSASRun):
    """A run of GENLES, the least-squares refinement, split into its cycles."""

    @cached_property
    def cycles(self) -> list[GENLESCycle]:
        """The run's cycles in order; the last one may be incomplete if the run was interrupted."""
        starts = [(i, m) for i, line in enumerate(self.lines) if (m := _CYCLE.search(line))]
        ends = [i for i, _ in starts[1:]] + [len(self.lines)]
        return [GENLESCycle(int(m['cycle']), int(m['n']), self.lines[i:end]) for (i, m), end in zip(starts, ends)]

    @property
    def last_cycle(self) -> GENLESCycle | None:
        return self.cycles[-1] if self.cycles else None

    @cached_property
    def matrix_band_width(self) -> int | None:
        """Band width of the least-squares matrix."""
        n = None
        for line in self.lines:
            if m := _BANDWIDTH.search(line):
                n = int(m['n'])
        return n


@dataclass
class POWPREFRun(GSASRun):
    """A run of POWPREF, the powder data preparation."""

    @cached_property
    def raw_files(self) -> dict[int, str]:
        """Raw data file of each histogram, keyed by GSAS histogram number."""
        files, pending = {}, None
        for line in self.lines:
            if m := _RAW_FILE.search(line):
                pending = m['file']
            elif (m := _HISTOGRAM_NO.search(line)) and pending is not None:
                files[int(m['hist'])] = pending
                pending = None
        return files


_RUN_TYPES: dict[str, type[GSASRun]] = {'GENLES': GENLESRun, 'POWPREF': POWPREFRun}

R = TypeVar('R', bound=GSASRun)


class GSASRuns(Sequence[R], Generic[R]):
    """The runs of one program, in file order."""

    def __init__(self, runs: list[R]):
        self._runs = runs

    @overload
    def __getitem__(self, index: int) -> R: ...
    @overload
    def __getitem__(self, index: slice) -> list[R]: ...
    def __getitem__(self, index):
        return self._runs[index]

    def __len__(self) -> int:
        return len(self._runs)

    def __iter__(self) -> Iterator[R]:
        return iter(self._runs)

    def __repr__(self) -> str:
        return f'<GSASRuns of {len(self)}>'

    @property
    def first(self) -> R | None:
        return self._runs[0] if self._runs else None

    @property
    def last(self) -> R | None:
        return self._runs[-1] if self._runs else None


class GSASListing:
    """
    A GSAS listing, as the runs of the programs that wrote to it.

    Runs of a program are an attribute named after it, e.g. ``lst.genles.last``, or an item for any name,
    e.g. ``lst['GENLES']``.
    """

    def __init__(self, runs: list[GSASRun], source: str = ''):
        self.runs = runs
        """All runs, in file order"""
        self.source = source
        """The file it was read from"""

    def __repr__(self) -> str:
        return f'<GSASListing {self.source!r} with {len(self.runs)} runs>'

    @property
    def programs(self) -> list[str]:
        """The programs that ran, in order of their first run."""
        return list(dict.fromkeys(run.program for run in self.runs))

    def __getitem__(self, program: str) -> GSASRuns:
        return GSASRuns([run for run in self.runs if run.program == program.upper()])

    def __getattr__(self, name: str) -> GSASRuns:
        if name.upper() in _PROGRAMS and name.islower():
            return self[name]
        raise AttributeError(f'{type(self).__name__!r} has no attribute {name!r}')

    # Typed for the parsed programs
    @property
    def genles(self) -> GSASRuns[GENLESRun]:
        return self['GENLES']

    @property
    def powpref(self) -> GSASRuns[POWPREFRun]:
        return self['POWPREF']


def _split_runs(lines: list[str]) -> list[GSASRun]:
    banners = [(i, m) for i, line in enumerate(lines) if (m := _BANNER.search(line))]
    starts, previous = [], 0
    for i, m in banners:
        # The run starts at its page header (Fortran's `1` for a new page), a few lines above the banner
        start = next((k for k in range(i - 1, max(previous, i - 6) - 1, -1) if lines[k].startswith('1')), i)
        starts.append((start, m))
        previous = i + 1
    runs = []
    for k, (start, m) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        cls = _RUN_TYPES.get(m['program'], GSASRun)
        runs.append(cls(m['program'], m['version'], start + 1, lines[start:end]))
    return runs


def read_lst_string(text: str) -> GSASListing:
    """Read a GSAS listing from a string."""
    return GSASListing(_split_runs(text.splitlines()))


def read_lst(path: str | Path) -> GSASListing:
    """Read a GSAS listing (``.LST``); GSAS writes latin-1."""
    lst = read_lst_string(Path(path).read_text(encoding='latin-1'))
    lst.source = str(path)
    return lst
