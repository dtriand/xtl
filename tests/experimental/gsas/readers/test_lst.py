from datetime import datetime

import pytest

from xtl.experimental.gsas.readers.lst import (
    GENLESCycle,
    GENLESHistogram,
    GENLESParameter,
    GENLESRestraint,
    GENLESRun,
    GSASListing,
    GSASRun,
    GSASRuns,
    POWPREFRun,
    _float,
    _page_date,
    _split_runs,
    read_lst,
    read_lst_string,
)


def banner(program: str, date: str = 'Jul 29 12:10:28 2021') -> str:
    """A page header and the banner GSAS writes at the start of each program run."""
    return (
        f'1synthetic                                                         Version        {date} Page   1\n'
        '             |----------------------------------------------------|\n'
        f'             |            Program {program:<6} Version Win32            |\n'
        '             |      Distributed on Fri Apr 18 10:12:00 2014       |\n'
        '             |----------------------------------------------------|\n'
    )


EXPEDT = banner('EXPEDT') + ' Experiment edited\n'

POWPREF = banner('POWPREF', 'Jul 29 12:11:00 2021') + (
    ' Data for bank  1 read from file sync.gsa\n'
    ' Histogram no.  1 on file\n'
    ' Data for bank  1 read from file cu.xye\n'
    ' Histogram no.  3 on file\n'
)

# One cycle with the statistics tables, as the prototype's fixture had them; histogram 3's R factors are those of the
# synthetic pdCIF's histogram 3
CYCLE = """\
 Cycle{n} There were  40795 observations.
 Reduced CHI**2 =  {chi2}     for  124 variables
 Powder data statistics                Fitted         -Bknd          pFree                  Average
              Bank Ndata Sum(w*d**2)  wRp     Rp    wRp     Rp    wRp     Rp  Npfree  DWd  Integral
 Hstgm  1 PXC   1  7875  30433.     0.1105 0.0768 0.2115 0.1417 0.0000 0.0000     0   0.884   0.952
 Hstgm  3 PXC   1  5000  1.2D+04    0.0700 0.0500 0.1800 0.1200 0.0000 0.0000     0   0.910   0.990
 Powder totals    12875 4.24330E+04 0.0698 0.0417 0.1514 0.0825 0.0000 0.0000     0   0.903
 Reflection data statistics
 Histogram  1  Type PXC   Nobs = 3855 R(F**2) =  0.4169
 Histogram  3  Type PXC   Nobs = 1200 R(F**2) =  0.3000
 Marquardt factor for this cycle =   7.80
 Restraint data statistics:
 Title:  Bond distance restraints
   No.     I     J Name1 Res    Name2 Res        Dcnst     Dcalc   Delta D    Weight   del/sig
     1     3     5 C    GLY   1 N    ILE   2    1.3290    1.3331   -0.0041 40000.000     0.813
 Bond restraint CHI**2 contribution         : 4.1059E+03/    1 =    7.99 each
 Title:  Bond angle restraints
 Angle restraint CHI**2 contribution        : 2.0000E+03/    2 =    1.00 each
 Total restraint CHI**2 contribution        : 6.1059E+03/    3 =   40.12 each
 Final variable sum((shift/esd)**2) for cycle{n}:       {shift} Time:   32.75 sec
"""


def cycle(n: int, chi2: str = '4.485', shift: str = '0.60') -> str:
    return CYCLE.format(n=n, chi2=chi2, shift=shift)


GENLES_1 = banner('GENLES', 'Jul 29 12:20:00 2021') + ' LS Matrix bandwidth is    40\n' + cycle(10, '9.000')
GENLES_2 = (
    banner('GENLES', 'Jul 29 13:00:00 2021')
    + ' LS Matrix bandwidth is    50\n'
    + cycle(11, '5.000', '3.10')
    + cycle(12)
)
# Interrupted during its second cycle: no tables and no final shift line
GENLES_INTERRUPTED = banner('GENLES') + cycle(13) + ' Cycle  14 There were  40795 observations.\n'

LST = EXPEDT + POWPREF + GENLES_1 + EXPEDT + GENLES_2


@pytest.fixture
def lst() -> GSASListing:
    return read_lst_string(LST)


@pytest.fixture
def last_cycle(lst) -> GENLESCycle:
    return lst.genles.last.cycles[-1]


class TestReadLstString:
    def test_runs(self, lst):
        assert [run.program for run in lst.runs] == ['EXPEDT', 'POWPREF', 'GENLES', 'EXPEDT', 'GENLES']

    def test_typed_runs(self, lst):
        assert [type(run) for run in lst.runs] == [GSASRun, POWPREFRun, GENLESRun, GSASRun, GENLESRun]

    def test_empty(self):
        assert read_lst_string('').runs == []


class TestReadLst:
    def test_source(self, tmp_path):
        path = tmp_path / 'synthetic.LST'
        path.write_text(LST, encoding='latin-1')
        lst = read_lst(path)
        assert lst.source == str(path)
        assert len(lst.runs) == 5

    def test_latin1(self, tmp_path):
        path = tmp_path / 'latin1.LST'
        path.write_bytes(LST.replace('cu.xye', 'cu_\xe9.xye').encode('latin-1'))
        assert read_lst(path).powpref.last.raw_files[3] == 'cu_\xe9.xye'


class TestSplitRuns:
    def test_start_at_page_header(self):
        runs = _split_runs((EXPEDT + POWPREF).splitlines())
        assert [run.start_line for run in runs] == [1, len(EXPEDT.splitlines()) + 1]
        assert runs[1].lines[0].startswith('1synthetic')

    def test_without_page_header(self):
        text = '\n'.join(line for line in (EXPEDT + POWPREF).splitlines() if not line.startswith('1'))
        runs = _split_runs(text.splitlines())
        assert [run.program for run in runs] == ['EXPEDT', 'POWPREF']
        assert runs[1].lines[0].strip().startswith('|')

    def test_text_before_first_run(self):
        runs = _split_runs(['some preamble', *EXPEDT.splitlines()])
        assert runs[0].start_line == 2

    def test_version(self):
        assert _split_runs(EXPEDT.splitlines())[0].version == 'Win32'


class TestGSASRun:
    def test_distributed(self, lst):
        assert lst.runs[0].distributed == 'Fri Apr 18 10:12:00 2014'

    def test_timestamp(self, lst):
        assert lst.genles.last.timestamp == datetime(2021, 7, 29, 13, 0, 0)

    def test_no_header(self):
        run = GSASRun('EXPEDT', 'Win32', 1, [])
        assert (run.distributed, run.timestamp) == (None, None)


class TestPageDate:
    @pytest.mark.parametrize(
        'line, expected',
        [
            ('1t   Version        Jul 29 12:10:28 2021 Page   1', datetime(2021, 7, 29, 12, 10, 28)),
            ('1t   Version Thu Jul  1 02:03:04 2021 Page   1', datetime(2021, 7, 1, 2, 3, 4)),
            ('1t   Version Page   1', None),
            ('1t   Xyz 29 12:10:28 2021', None),
        ],
        ids=['plain', 'weekday', 'none', 'bad-month'],
    )
    def test_dates(self, line, expected):
        assert _page_date(line) == expected


class TestFloat:
    @pytest.mark.parametrize('text, expected', [('30433.', 30433.0), ('1.2D+04', 12000.0), ('-.5e-1', -0.05)])
    def test_values(self, text, expected):
        assert _float(text) == expected


class TestGSASRuns:
    def test_last(self, lst):
        assert lst.genles.last.start_line == lst.runs[4].start_line

    def test_first(self, lst):
        assert lst.genles.first is lst.runs[2]

    def test_sequence(self, lst):
        runs = lst.genles
        assert len(runs) == 2
        assert list(runs) == [lst.runs[2], lst.runs[4]]
        assert runs[-1] is runs.last
        assert runs[:1] == [lst.runs[2]]

    def test_empty(self):
        runs = GSASRuns([])
        assert (runs.first, runs.last, len(runs)) == (None, None, 0)


class TestGSASListing:
    def test_programs(self, lst):
        assert lst.programs == ['EXPEDT', 'POWPREF', 'GENLES']

    def test_attribute(self, lst):
        assert len(lst.expedt) == 2
        assert len(lst.disagl) == 0

    def test_item(self, lst):
        assert len(lst['genles']) == 2
        assert len(lst['NOTAPROG']) == 0

    def test_unknown_attribute(self, lst):
        with pytest.raises(AttributeError, match='genels'):
            lst.genels

    def test_uppercase_attribute(self, lst):
        with pytest.raises(AttributeError):
            lst.GENLES


class TestGENLESRun:
    def test_cycles(self, lst):
        assert [c.number for c in lst.genles.last.cycles] == [11, 12]
        assert [c.number for c in lst.genles.first.cycles] == [10]

    def test_cycle_lines(self, lst):
        first, second = lst.genles.last.cycles
        assert first.lines[0].strip().startswith('Cycle11')
        assert second.lines[-1].strip().startswith('Final variable sum')

    def test_matrix_band_width(self, lst):
        assert (lst.genles.first.matrix_band_width, lst.genles.last.matrix_band_width) == (40, 50)

    def test_no_cycles(self):
        run = read_lst_string(banner('GENLES')).genles.last
        assert (run.cycles, run.last_cycle, run.matrix_band_width) == ([], None, None)

    def test_interrupted(self):
        run = read_lst_string(GENLES_INTERRUPTED).genles.last
        assert [c.complete for c in run.cycles] == [True, False]
        assert run.last_cycle.number == 14


class TestGENLESCycle:
    def test_counts(self, last_cycle):
        assert (last_cycle.n_observations, last_cycle.n_parameters) == (40795, 124)

    def test_statistics(self, last_cycle):
        assert last_cycle.reduced_chi2 == 4.485
        assert last_cycle.marquardt_factor == 7.8
        assert last_cycle.sum_shift_esd2 == 0.6
        assert last_cycle.complete

    def test_per_cycle(self, lst):
        first, second = lst.genles.last.cycles
        assert (first.reduced_chi2, first.sum_shift_esd2) == (5.0, 3.1)
        assert (second.reduced_chi2, second.sum_shift_esd2) == (4.485, 0.6)

    def test_incomplete(self):
        c = GENLESCycle(1, 100, [' Cycle   1 There were    100 observations.'])
        assert not c.complete
        assert (c.reduced_chi2, c.n_parameters, c.marquardt_factor) == (None, None, None)
        assert (c.histograms, c.totals, c.restraints, c.restraints_total) == ({}, None, {}, None)


class TestGENLESCycleHistograms:
    def test_keys(self, last_cycle):
        # GSAS histogram numbers, with a gap where histogram 2 isn't refined
        assert list(last_cycle.histograms) == [1, 3]

    def test_powder_row(self, last_cycle):
        assert last_cycle.histograms[1] == GENLESHistogram(
            1, 'PXC', 7875, 30433.0, 0.1105, 0.0768, 0.2115, 0.1417, n_reflections=3855, R_Fsqd=0.4169
        )

    def test_fortran_exponent(self, last_cycle):
        assert last_cycle.histograms[3].sum_wd2 == 12000.0

    def test_reflections_only(self):
        c = GENLESCycle(1, 1, [' Histogram  2  Type PNC   Nobs = 10 R(F**2) =  0.5'])
        assert c.histograms == {2: GENLESHistogram(2, 'PNC', n_reflections=10, R_Fsqd=0.5)}

    def test_reflections_before_powder(self):
        c = GENLESCycle(
            1,
            1,
            [
                ' Histogram  1  Type PXC   Nobs = 10 R(F**2) =  0.5',
                ' Hstgm  1 PXC   1  7875  30433.     0.1105 0.0768 0.2115 0.1417',
            ],
        )
        assert (c.histograms[1].n_data, c.histograms[1].n_reflections) == (7875, 10)

    def test_malformed_row(self):
        c = GENLESCycle(1, 1, [' Hstgm  x PXC   1  7875  30433.     0.1105 0.0768 0.2115 0.1417'])
        assert c.histograms == {}


class TestGENLESCycleTotals:
    def test_totals(self, last_cycle):
        assert last_cycle.totals == GENLESHistogram(0, '', 12875, 42433.0, 0.0698, 0.0417, 0.1514, 0.0825)

    def test_malformed(self):
        assert GENLESCycle(1, 1, [' Powder totals    x 4.2E+04 0.0698 0.0417 0.1514 0.0825']).totals is None


class TestGENLESCycleRestraints:
    def test_types(self, last_cycle):
        assert last_cycle.restraints == {
            'Bond restraint': GENLESRestraint('Bond restraint', 'Bond distance restraints', 4105.9, 1),
            'Angle restraint': GENLESRestraint('Angle restraint', 'Bond angle restraints', 2000.0, 2),
        }

    def test_total(self, last_cycle):
        assert last_cycle.restraints_total == GENLESRestraint('Total restraint', None, 6105.9, 3)

    def test_without_title(self):
        c = GENLESCycle(1, 1, [' Chiral restraint CHI**2 contribution : 1.0E+01/    4 =    2.50 each'])
        assert c.restraints['Chiral restraint'].title is None


def coeff_rows(label: str, fields: list[str]) -> str:
    """A row of a coefficient table: a label, then fields 11 wide, blank for ``''``."""
    return f' {label:<9}:' + ''.join(f'{f:>11}' for f in fields) + '\n'


# The profile coefficients of a histogram, as GENLES prints them after a cycle: GU, GW, LY and S/L refined in the
# first group, stec, ptec and D1 in the second
PROFILE = (
    ' Profile coefficients for histogram no.  3 and for phase no.  1:\n'
    + ' Coeff.   :     GU         GV         GW         GP         LX         LY        S/L        H/L\n'
    + coeff_rows(
        'Value',
        ['1.000E+02', '-5.000E+00', '8.000E-02', '0.000E+00', '0.000E+00', '4.000E+00', '5.000E-04', '5.000E-04'],
    )
    + coeff_rows('Sigmas', ['3.000E+01', '', '2.000E-02', '', '', '4.000E+00', '8.000E-04', ''])
    + coeff_rows('Shift/esd', ['0.00', '', '0.00', '', '', '0.00', '0.00', ''])
    + ' Coeff.   :    stec       ptec       sfec        D1         D2         D3         D4         D5         D6\n'
    + coeff_rows(
        'Value',
        [
            '1.000E+01',
            '0.000E+00',
            '0.000E+00',
            '-2.500E-03',
            '0.000E+00',
            '0.000E+00',
            '0.000E+00',
            '0.000E+00',
            '0.000E+00',
        ],
    )
    + coeff_rows('Sigmas', ['9.000E+00', '2.000E-01', '', '1.000E-04', '', '', '', '', ''])
    + coeff_rows('Shift/esd', ['0.00', '-0.02', '', '0.10', '', '', '', '', ''])
    + ' Lattice constants are\n'
)


class TestGENLESCycleProfileCoefficients:
    @pytest.fixture
    def table(self):
        return GENLESCycle(1, 1, PROFILE.splitlines()).profile_coefficients[3, 1]

    def test_names(self, table):
        assert list(table) == [
            'GU',
            'GV',
            'GW',
            'GP',
            'LX',
            'LY',
            'S/L',
            'H/L',
            'stec',
            'ptec',
            'sfec',
            'D1',
            'D2',
            'D3',
            'D4',
            'D5',
            'D6',
        ]

    def test_refined(self, table):
        assert table['D1'] == GENLESParameter('D1', -2.5e-3, 1e-4, 0.1)
        assert table['GU'] == GENLESParameter('GU', 100.0, 30.0, 0.0)
        assert table['ptec'] == GENLESParameter('ptec', 0.0, 0.2, -0.02)

    def test_not_refined(self, table):
        assert table['GV'] == GENLESParameter('GV', -5.0)
        assert not table['D2'].refined and table['D1'].refined

    def test_table_ends(self):
        lines = (PROFILE + coeff_rows('Value', ['9.0'])).splitlines()
        assert GENLESCycle(1, 1, lines).profile_coefficients[3, 1]['GU'].value == 100.0

    def test_overflow(self):
        lines = PROFILE.replace('-2.500E-03', '**********').splitlines()
        assert GENLESCycle(1, 1, lines).profile_coefficients[3, 1]['D1'].value is None

    def test_per_histogram(self):
        lines = (PROFILE + PROFILE.replace('histogram no.  3', 'histogram no.  1')).splitlines()
        assert set(GENLESCycle(1, 1, lines).profile_coefficients) == {(1, 1), (3, 1)}

    def test_in_a_cycle(self):
        lst = read_lst_string(banner('GENLES') + cycle(1).replace(' Final variable', PROFILE + ' Final variable'))
        assert lst.genles.last.last_cycle.profile_coefficients[3, 1]['D1'].su == 1e-4

    def test_none(self, last_cycle):
        assert last_cycle.profile_coefficients == {}


class TestPOWPREFRun:
    def test_raw_files(self, lst):
        assert lst.powpref.last.raw_files == {1: 'sync.gsa', 3: 'cu.xye'}

    def test_histogram_without_file(self):
        run = read_lst_string(banner('POWPREF') + ' Histogram no.  1 on file\n').powpref.last
        assert run.raw_files == {}
