import math
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from tests.experimental.gsas.readers.test_lst import GENLES_INTERRUPTED, LST, coeff_rows
from tests.experimental.gsas.readers.test_pdcif import HIST1, HIST2, OVERALL, PHASE, PUBL, pdcif_text
from xtl.deposition.core.artifacts import Artifact
from xtl.deposition.core.findings import Finding, Severity, Waiver
from xtl.deposition.core.inputs import SourceError, map_inputs
from xtl.deposition.core.protocols import Bundle, Validator
from xtl.deposition.core.registry import Registry
from xtl.deposition.core.tables import TargetMetadata
from xtl.deposition.core.workflow import init
from xtl.deposition.models.bundle import check_bundle
from xtl.deposition.models.powder import PowderDiffractionSet, PowderFit
from xtl.deposition.models.structure import AtomKey
from xtl.deposition.sources.gsas import GSASSource
from xtl.diffraction.powder.cell import CENTIDEGREES

CELL = 78.86015
# The pdCIF's Uiso of 0.05 Å² as a B
B = round(8 * np.pi**2 * 0.05, 2)


def _atom(record: str, serial: int, name: str, resn: str, chain: str, seq: str, xyz, element: str, occ=1.0, b=B):
    """An ATOM/HETATM/SIGATM record in the PDB's fixed columns."""
    name_field = name.ljust(4) if len(element) == 2 else f' {name}'.ljust(4)
    num, icode = (seq[:-1], seq[-1]) if seq[-1].isalpha() else (seq, ' ')
    x, y, z = xyz
    return (
        f'{record:<6}{serial:>5} {name_field} {resn:>3} {chain}{num:>4}{icode}   '
        f'{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{b:6.2f}          {element:>2}'
    )


def _orth(fract) -> tuple[float, float, float]:
    return tuple(CELL * f for f in fract)


# The pdCIF's three atoms (cubic cell), with SIGATM for the nitrogen and the zinc, and the restraint table
def ent_text(shift: float = 0.0, extra: str = '', cell: float = CELL, water: bool = True) -> str:
    n, zn, o = _orth((0.1, 0.2, 0.3)), _orth((0.5, 0.5, 0.5)), _orth((0.25, 0.0, -0.25))
    n = (n[0] + shift, n[1], n[2])
    lines = [
        'REMARK 250',
        'REMARK 250 REFINEMENT.',
        'REMARK 250   PROGRAM     : GSAS',
        'REMARK 250   RESTRAINTS RMS DEVIATIONS (NUMBER)',
        'REMARK 250   INTERATOMIC DISTANCES              (A) :0.014   506',
        'REMARK 250   BOND ANGLES                      (DEG) : 1.07   702',
        f'CRYST1{cell:9.3f}{cell:9.3f}{cell:9.3f}  90.00  90.00  90.00 I 21 3      24',
        'SEQRES   1 A    2  GLY ALA',
        _atom('ATOM', 1, 'N', 'GLY', 'A', '1', n, 'N'),
        _atom('SIGATM', 1, 'N', 'GLY', 'A', '1', (0.014, 0.010, 0.007), 'N'),
        _atom('HETATM', 2, 'ZN', 'ZN', 'B', '501', zn, 'ZN', 0.5),
        _atom('SIGATM', 2, 'ZN', 'ZN', 'B', '501', (0.002, 0.002, 0.002), 'ZN'),
    ]
    if water:
        lines.append(_atom('HETATM', 3, 'O', 'HOH', 'C', '12A', o, 'O'))
    return '\n'.join(lines) + '\n' + extra + 'END\n'


def write_inputs(path: Path, pdcif: str | None = None, lst: str = LST, ent: str | None = None) -> dict[str, Path]:
    files = {'pdcif': path / 'refine.cif', 'lst': path / 'REFINE.LST', 'ent': path / 'refine.ent'}
    files['pdcif'].write_text(pdcif or pdcif_text(), encoding='latin-1')
    files['lst'].write_text(lst, encoding='latin-1')
    files['ent'].write_text(ent or ent_text(), encoding='latin-1')
    return files


@pytest.fixture
def inputs(tmp_path) -> dict[str, Path]:
    return write_inputs(tmp_path)


def read(inputs, **options) -> tuple[GSASSource, Bundle]:
    source = GSASSource(GSASSource.Options.from_dict(options))
    return source, source.read(inputs)


def codes(findings: list[Finding]) -> list[str]:
    return [f.code for f in findings]


class TestIdentify:
    def test_roles(self, inputs):
        assert {role: GSASSource.identify(path) for role, path in inputs.items()} == {
            'pdcif': 'pdcif',
            'lst': 'lst',
            'ent': 'ent',
        }

    def test_other_files(self, tmp_path):
        plain_pdb = tmp_path / 'model.pdb'
        plain_pdb.write_text('CRYST1   10.000   10.000   10.000  90.00  90.00  90.00 P 1\nEND\n', encoding='utf-8')
        notes = tmp_path / 'notes.txt'
        notes.write_text('a refinement\n', encoding='utf-8')
        assert (GSASSource.identify(plain_pdb), GSASSource.identify(notes)) == (None, None)

    def test_automapping(self, inputs):
        # init pdb.mx gsas refine.cif REFINE.LST refine.ent, in any order
        assert map_inputs(GSASSource, [inputs['ent'], inputs['pdcif'], inputs['lst']]) == inputs


class TestRead:
    def test_bundle(self, inputs):
        _, bundle = read(inputs)
        assert check_bundle(bundle, GSASSource.provides) == []

    def test_structure(self, inputs):
        # The PDB file's atoms, as written there
        _, bundle = read(inputs)
        st = bundle['structure']
        assert st.keys() == [AtomKey('A', 1, '', 'N'), AtomKey('B', 501, '', 'ZN'), AtomKey('C', 12, 'A', 'O')]
        assert st.space_group.hm == 'I 21 3'
        atom = st.atoms[0]['A'][0][0]
        assert (atom.pos.x, atom.occ, atom.b_iso) == pytest.approx((0.1 * CELL, 1.0, B), abs=1e-3)
        assert st.atoms[0]['B'][0][0].occ == pytest.approx(0.5)

    def test_cell_from_pdcif(self, inputs):
        # CRYST1 rounds the cell to 3 decimals; the pdCIF's is the refined one, as in the structure factors
        _, bundle = read(inputs)
        assert bundle['structure'].atoms.cell.a == pytest.approx(CELL)

    def test_hetero_residues(self, inputs):
        _, bundle = read(inputs)
        flags = [res.het_flag for ch in bundle['structure'].atoms[0] for res in ch]
        assert flags == ['A', 'H', 'H']

    def test_sequence_from_seqres(self, inputs):
        _, bundle = read(inputs)
        st = bundle['structure'].atoms
        assert list(st.get_entity_of(st[0]['A'].get_polymer()).full_sequence) == ['GLY', 'ALA']

    def test_esds(self, inputs):
        _, bundle = read(inputs)
        esds = bundle['structure'].esds
        assert set(esds) == {AtomKey('A', 1, '', 'N'), AtomKey('B', 501, '', 'ZN')}
        assert esds[AtomKey('A', 1, '', 'N')].xyz == pytest.approx((0.014, 0.010, 0.007))

    def test_datasets(self, inputs):
        _, bundle = read(inputs)
        datasets = bundle['datasets']
        # By GSAS's numbers for the histograms
        assert list(datasets) == ['1', '3']
        assert all(isinstance(ds, PowderDiffractionSet) for ds in datasets.values())
        synchrotron, lab = datasets['1'], datasets['3']
        assert (synchrotron.source.primary.value, synchrotron.source.polarisation) == (0.80, 0.95)
        assert [w.weight for w in lab.source.wavelengths] == [1.0, 0.5]
        assert lab.reflections.wavelength_id.tolist() == ['1', '2']
        assert lab.profile.is_counts and not synchrotron.profile.is_counts

    def test_grids(self, inputs):
        # Histogram 1 has a processed grid, corrected for the zero shift; histogram 3 only the measured one
        _, bundle = read(inputs)
        corrected, plain = bundle['datasets']['1'].profile, bundle['datasets']['3'].profile
        assert corrected.two_theta[0] == pytest.approx(1.002)
        assert corrected.two_theta_meas is not None and corrected.two_theta_meas[0] != corrected.two_theta[0]
        assert plain.two_theta_meas is None

    def test_sigma_sqrt(self, inputs):
        _, bundle = read(inputs, sigma='sqrt')
        reflections = bundle['datasets']['1'].reflections
        assert reflections.sigma_method == 'sqrt'
        assert reflections.columns['F_squared_sigma'][:2] == pytest.approx(np.sqrt([100.5, 40.25]))

    def test_sigma_profile(self, inputs):
        _, bundle = read(inputs, sigma='profile')
        reflections = bundle['datasets']['1'].reflections
        assert reflections.sigma_method == 'profile'
        assert reflections.columns['F_squared_sigma'].shape == (3,)

    def test_sigma_default(self, inputs):
        # From the profile, unless the TOML says sqrt
        assert GSASSource.Options().sigma == 'profile'
        _, bundle = read(inputs)
        assert bundle['datasets']['1'].reflections.sigma_method == 'profile'

    def test_refinement(self, inputs):
        _, bundle = read(inputs)
        refinement = bundle['refinement']
        assert refinement.software[0].name == 'GSAS'
        assert refinement.software[0].version == 'Fri Apr 18 10:12:00 2014'
        assert (refinement.overall.n_parameters, refinement.overall.n_observations) == (124, 40795)
        assert refinement.overall.goodness_of_fit == 2.118

    def test_fit(self, inputs):
        _, bundle = read(inputs)
        fit = bundle['refinement'].datasets['1']
        assert isinstance(fit, PowderFit)
        assert (fit.R_profile, fit.wR_profile, fit.R_F_squared) == (0.0768, 0.1105, 0.4169)
        # The points fitted from the listing, the measured ones and the reflections from the pdCIF
        assert (fit.n_points, fit.n_points_measured, fit.n_reflections) == (7875, 5, 3)
        assert (fit.d_res_high, fit.d_res_low) == pytest.approx((27.88, 55.76))
        assert fit.goodness_of_fit is not None and fit.goodness_of_fit > 0

    def test_fit_without_listing_values(self, tmp_path):
        # Histogram 3 isn't in the listing's tables: the fitted points from the pdCIF's weights, d from the reflections
        lst = ''.join(line for line in LST.splitlines(keepends=True) if 'Hstgm  3' not in line)
        _, bundle = read(write_inputs(tmp_path, lst=lst))
        fit = bundle['refinement'].datasets['3']
        assert (fit.n_points, fit.n_points_measured) == (4, 4)
        assert fit.d_res_high == pytest.approx(55.76)

    def test_overall_fit(self, inputs):
        # The pdCIF's overall R factors; the counts summed over the histograms (histogram 3's reflections from the
        # listing, as the pdCIF doesn't count them)
        _, bundle = read(inputs)
        refinement = bundle['refinement']
        overall = refinement.overall_fit
        assert (overall.R_profile, overall.wR_profile) == (0.0417, 0.0698)
        assert (overall.n_points_measured, overall.n_reflections) == (9, 3 + 1200)
        assert refinement.overall.wR_all == 0.0698

    def test_listing_disagrees(self, tmp_path):
        # Rp of histogram 1 in the listing, against the pdCIF's 0.0768
        lst = LST.replace('0.1105 0.0768 0.2115', '0.1105 0.0800 0.2115')
        source, bundle = read(write_inputs(tmp_path, lst=lst))
        finding = next(f for f in source.check(bundle) if f.code == 'gsas.lst.statistics')
        assert finding.severity is Severity.WARNING and 'Rp 0.0768 against 0.08' in finding.message
        assert bundle['refinement'].datasets['1'].R_profile == 0.0768  # the pdCIF's

    def test_remark(self, inputs):
        # REMARK 250 of the PDB file, as written
        _, bundle = read(inputs)
        remark = bundle['refinement'].remark
        assert remark[:3] == ('', ' REFINEMENT.', '   PROGRAM     : GSAS')
        assert remark[-1] == '   BOND ANGLES                      (DEG) : 1.07   702'

    def test_restraints(self, inputs):
        source, bundle = read(inputs)
        restraints = bundle['refinement'].restraints
        assert restraints['INTERATOMIC DISTANCES'].rms == 0.014
        assert restraints['Bond restraint'].chi2 == pytest.approx(4105.9)
        assert 'gsas.restraint_labels' in codes(source.check(bundle))


class TestErrors:
    def test_time_of_flight(self, tmp_path):
        tof = HIST1.replace('_pd_meas_number_of_points', '_pd_meas_time_of_flight_inc  5.0\n_pd_meas_number_of_points')
        inputs = write_inputs(tmp_path, pdcif=pdcif_text(PUBL, OVERALL, PHASE, tof, HIST2))
        with pytest.raises(SourceError, match='time-of-flight data, which is not supported'):
            read(inputs)

    def test_unreadable_pdcif(self, tmp_path):
        inputs = write_inputs(tmp_path, pdcif=pdcif_text(PUBL, OVERALL, HIST1))
        with pytest.raises(SourceError, match='cannot read the pdCIF'):
            read(inputs)


def strain_table(hist: int, terms: dict[str, str]) -> str:
    """The profile coefficients of a histogram, as GENLES lists them: a few others, then the strain terms."""
    names = ['GU', 'GW', *terms]
    return (
        f' Profile coefficients for histogram no.{hist:>3} and for phase no.  1:\n'
        + coeff_rows('Coeff.', names)
        + coeff_rows('Value', ['1.000E+02', '8.000E-02', *terms.values()])
        + coeff_rows('Sigmas', ['3.000E+01', '', *(['1.000E-04'] * len(terms))])
    )


# Histogram 3 strained against histogram 1, in the cubic phase: D11 in centidegrees
D11 = -2.5e-3
# GSAS moves reflections by -ΔT: a negative D11 shrinks the cell
STRAINED_A = CELL / math.sqrt(1 - CENTIDEGREES * D11 * CELL**2)


def strained_inputs(
    tmp_path: Path, terms: dict[str, str] | None = None, hist1: bool = True, strained: int = 3
) -> dict[str, Path]:
    """
    Inputs whose listing strains histogram 3, the pdCIF's second, by GSAS's number; its d spacings in the pdCIF are
    the phase cell's, as GSAS2CIF writes them.
    """
    tables = (strain_table(1, {'D1': '0.000E+00'}) if hist1 else '') + strain_table(
        strained, terms or {'D1': f'{D11:.3E}'}
    )
    return write_inputs(tmp_path, lst=LST + tables)


class TestStrain:
    def test_cells(self, tmp_path):
        _, bundle = read(strained_inputs(tmp_path))
        first, third = (bundle['datasets'][i].reflections.unit_cell for i in ('1', '3'))
        assert first.parameters == pytest.approx((78.86015,) * 3 + (90.0,) * 3)
        assert third.parameters == pytest.approx((STRAINED_A,) * 3 + (90.0,) * 3)
        assert STRAINED_A < CELL

    def test_d_spacings(self, tmp_path):
        # The pdCIF's (the phase cell's) for histogram 1; those of its own cell for histogram 3, as many decimals
        _, bundle = read(strained_inputs(tmp_path))
        first, third = (bundle['datasets'][i].reflections.columns['d_spacing'] for i in ('1', '3'))
        np.testing.assert_array_equal(first, [55.76, 39.43, 27.88])
        np.testing.assert_array_equal(third, [round(STRAINED_A / math.sqrt(2), 2)] * 2)
        assert third[0] != 55.76

    def test_by_gsas_number(self, tmp_path):
        # The strain of GSAS's histogram 2, which the pdCIF doesn't have, goes to no dataset, though the pdCIF's
        # second histogram is GSAS's 3
        source, bundle = read(strained_inputs(tmp_path, strained=2))
        assert bundle['datasets']['3'].reflections.unit_cell.a == pytest.approx(78.86015)
        finding = next(f for f in source.check(bundle) if f.code == 'gsas.lst.no_profile')
        assert 'histogram(s) 3:' in finding.message

    def test_cell_su(self, tmp_path):
        # The phase cell's s.u. for the model; propagated with D11's, without covariance, for the strained histogram
        _, bundle = read(strained_inputs(tmp_path))
        assert bundle['structure'].unit_cell_su == pytest.approx((7e-5,) * 3 + (None,) * 3)
        su = bundle['datasets']['3'].reflections.unit_cell_su
        expected = math.hypot((STRAINED_A / 78.86015) ** 3 * 7e-5, CENTIDEGREES * STRAINED_A**3 / 2 * 1e-4)
        assert su[:3] == pytest.approx((expected,) * 3, rel=1e-6)
        assert su[3:] == (None, None, None)

    def test_cell_su_unstrained(self, inputs):
        # No profile coefficients in the listing: every histogram has the phase cell's s.u.
        _, bundle = read(inputs)
        for ds in bundle['datasets'].values():
            assert ds.reflections.unit_cell_su == pytest.approx((7e-5,) * 3 + (None,) * 3)

    def test_model_keeps_phase_cell(self, tmp_path):
        _, bundle = read(strained_inputs(tmp_path))
        assert bundle['structure'].unit_cell.a == pytest.approx(CELL, abs=1e-3)

    def test_findings(self, tmp_path):
        source, bundle = read(strained_inputs(tmp_path))
        found = source.check(bundle)
        strain = next(f for f in found if f.code == 'gsas.strain')
        assert (strain.severity, strain.where) == (Severity.INFO, 'datasets.3')
        assert strain.message.startswith('histogram 3 is strained (D11 -0.0025): its cell is 78.7534 78.7534')
        assert not {'gsas.pdcif.d_spacing', 'gsas.lst.no_profile'} & set(codes(found))

    def test_d_spacing_of_strained_cell(self, tmp_path):
        # The pdCIF's d spacings are checked against the phase cell, which GSAS2CIF writes them from
        inputs = strained_inputs(tmp_path)
        hist3 = HIST2.replace('55.76', f'{STRAINED_A / math.sqrt(2):.4f}')
        inputs['pdcif'].write_text(pdcif_text(PUBL, OVERALL, PHASE, HIST1, hist3), encoding='latin-1')
        source, bundle = read(inputs)
        finding = next(f for f in source.check(bundle) if f.code == 'gsas.pdcif.d_spacing')
        assert 'histogram 3: 2 of 2 reflection(s)' in finding.message and 'the phase cell' in finding.message

    def test_wrong_terms(self, tmp_path):
        with pytest.raises(SourceError, match=r'histogram 3: the strain terms are D1, D2, but Laue class m-3'):
            read(strained_inputs(tmp_path, {'D1': '1.000E-03', 'D2': '0.000E+00'}))

    def test_unread_term(self, tmp_path):
        with pytest.raises(SourceError, match=r'histogram 3: cannot read the strain term\(s\) D1'):
            read(strained_inputs(tmp_path, {'D1': '**********'}))

    def test_no_profile(self, tmp_path):
        source, bundle = read(strained_inputs(tmp_path, hist1=False))
        finding = next(f for f in source.check(bundle) if f.code == 'gsas.lst.no_profile')
        assert 'histogram(s) 1:' in finding.message


class TestCheck:
    def test_findings(self, inputs):
        source, bundle = read(inputs)
        found = codes(source.check(bundle))
        assert 'gsas.ent.other_state' not in found
        assert all(f.origin == 'source:gsas' for f in source.check(bundle))

    def test_ent_other_state(self, tmp_path):
        source, bundle = read(write_inputs(tmp_path, ent=ent_text(shift=0.5)))
        finding = next(f for f in source.check(bundle) if f.code == 'gsas.ent.other_state')
        assert finding.severity is Severity.WARNING
        assert '0.50 Å' in finding.message

    def test_atom_only_in_pdcif(self, tmp_path):
        # The model is the PDB file's, without the water; the difference is reported
        source, bundle = read(write_inputs(tmp_path, ent=ent_text(water=False)))
        assert AtomKey('C', 12, 'A', 'O') not in bundle['structure'].keys()
        finding = next(f for f in source.check(bundle) if f.code == 'gsas.ent.other_state')
        assert 'it has 2 atoms, the pdCIF 3 (2 in common)' in finding.message

    def test_atom_only_in_ent(self, tmp_path):
        extra = _atom('HETATM', 4, 'O', 'HOH', 'C', '13', _orth((0.3, 0.3, 0.3)), 'O') + '\n'
        source, bundle = read(write_inputs(tmp_path, ent=ent_text(extra=extra)))
        assert AtomKey('C', 13, '', 'O') in bundle['structure'].keys()
        finding = next(f for f in source.check(bundle) if f.code == 'gsas.ent.other_state')
        assert 'it has 4 atoms, the pdCIF 3 (3 in common)' in finding.message

    def test_other_cell(self, tmp_path):
        source, bundle = read(write_inputs(tmp_path, ent=ent_text(cell=79.0)))
        finding = next(f for f in source.check(bundle) if f.code == 'gsas.ent.other_state')
        assert 'its cell is 79 79 79 90 90 90' in finding.message

    def test_cell_rounded_by_cryst1(self, inputs):
        # 78.860 against 78.86015: the same cell
        source, bundle = read(inputs)
        assert 'gsas.ent.other_state' not in codes(source.check(bundle))

    def test_esds_dropped(self, tmp_path):
        extra = _atom('SIGATM', 9, 'CA', 'GLY', 'A', '1', (0.02, 0.02, 0.02), 'C') + '\n'
        source, bundle = read(write_inputs(tmp_path, ent=ent_text(extra=extra)))
        assert 'gsas.ent.esds_dropped' in codes(source.check(bundle))
        assert AtomKey('A', 1, '', 'CA') not in bundle['structure'].esds

    def test_interrupted(self, tmp_path):
        source, bundle = read(write_inputs(tmp_path, lst=LST + GENLES_INTERRUPTED))
        assert 'gsas.lst.interrupted' in codes(source.check(bundle))

    def test_histogram_count(self, tmp_path):
        source, bundle = read(
            write_inputs(
                tmp_path,
                pdcif=pdcif_text(PUBL, OVERALL.replace('  2026-01-01T00:00|HIST2|Synthetic||Cu\n', ''), PHASE, HIST1),
            )
        )
        assert 'gsas.lst.histograms' in codes(source.check(bundle))

    def test_other_histograms(self, tmp_path):
        # As many histograms in both, but the listing's are GSAS's 1 and 2, the pdCIF's 1 and 3
        lst = LST.replace('Hstgm  3', 'Hstgm  2').replace('Histogram  3', 'Histogram  2')
        source, bundle = read(write_inputs(tmp_path, lst=lst))
        finding = next(f for f in source.check(bundle) if f.code == 'gsas.lst.histograms')
        assert finding.severity is Severity.ERROR
        assert finding.message == 'the listing refines histogram(s) 1, 2, the pdCIF has 1, 3'

    def test_unnumbered_histogram(self, tmp_path):
        hist3 = HIST2.replace('data_SYN_X_p_03', 'data_HIST2')
        with pytest.raises(SourceError, match=r'block\(s\) HIST2: no GSAS histogram number'):
            read(write_inputs(tmp_path, pdcif=pdcif_text(PUBL, OVERALL, PHASE, HIST1, hist3)))

    def test_same_histogram_number(self, tmp_path):
        hist3 = HIST2.replace('data_SYN_X_p_03', 'data_SYN_Y_p_01')
        with pytest.raises(SourceError, match=r'histogram blocks with the same GSAS number \(1, 1\)'):
            read(write_inputs(tmp_path, pdcif=pdcif_text(PUBL, OVERALL, PHASE, HIST1, hist3)))

    def test_overflow(self, tmp_path):
        hist1 = HIST1.replace('98.2  0.0', '98.2  ******')
        source, bundle = read(write_inputs(tmp_path, pdcif=pdcif_text(PUBL, OVERALL, PHASE, hist1, HIST2)))
        assert np.isnan(bundle['datasets']['1'].reflections.columns['phase_calc'][0])
        finding = next(f for f in source.check(bundle) if f.code == 'gsas.pdcif.overflow')
        assert (finding.severity, finding.where) == (Severity.WARNING, 'datasets.1')
        assert finding.message.endswith(': 1 phase_calc')

    def test_d_spacing_from_cell(self, inputs):
        source, bundle = read(inputs)
        assert 'gsas.pdcif.d_spacing' not in codes(source.check(bundle))

    def test_d_spacing_not_from_cell(self, tmp_path):
        hist1 = HIST1.replace('0.0  55.76', '0.0  55.70')
        source, bundle = read(write_inputs(tmp_path, pdcif=pdcif_text(PUBL, OVERALL, PHASE, hist1, HIST2)))
        finding = next(f for f in source.check(bundle) if f.code == 'gsas.pdcif.d_spacing')
        assert (finding.severity, finding.where) == (Severity.WARNING, 'datasets.1')
        assert 'histogram 1: 1 of 3 reflection(s)' in finding.message

    def test_split_label(self, tmp_path):
        # GSAS2CIF writes the zinc's label with its residue name's padding; it still pairs with the PDB file's zinc
        phase = PHASE.replace('ZN_ZN_501_B', 'ZN_ ZN_501_B')
        source, bundle = read(write_inputs(tmp_path, pdcif=pdcif_text(PUBL, OVERALL, phase, HIST1, HIST2)))
        assert 'gsas.ent.other_state' not in codes(source.check(bundle))

    def test_altlocs_from_ent(self, tmp_path):
        # The PDB file's own alternate locations; the pdCIF's two OG sites pair with them in order
        phase = PHASE + '  OG_SER_3_A  O  0.11  0.21  0.31  0.6  0.05\n  OG_SER_3_A  O  0.12  0.22  0.32  0.4  0.05\n'
        ent_extra = (
            _atom('ATOM', 4, 'OG', 'SER', 'A', '3', _orth((0.11, 0.21, 0.31)), 'O', 0.6).replace(' SER', 'ASER', 1)
            + '\n'
            + _atom('ATOM', 5, 'OG', 'SER', 'A', '3', _orth((0.12, 0.22, 0.32)), 'O', 0.4).replace(' SER', 'BSER', 1)
            + '\n'
        )
        source, bundle = read(
            write_inputs(tmp_path, pdcif=pdcif_text(PUBL, OVERALL, phase, HIST1, HIST2), ent=ent_text(extra=ent_extra))
        )
        keys = bundle['structure'].keys()
        assert AtomKey('A', 3, '', 'OG', 'A') in keys and AtomKey('A', 3, '', 'OG', 'B') in keys
        assert 'gsas.ent.other_state' not in codes(source.check(bundle))

    def test_skipped_records(self, tmp_path):
        # An empty DBREF, as GSAS2PDB writes, and an END in the header: the atoms after them are still read
        ent = ent_text().replace('CRYST1', 'DBREF\nEND OF HEADER\nCRYST1')
        source, bundle = read(write_inputs(tmp_path, ent=ent))
        assert len(bundle['structure'].keys()) == 3
        finding = next(f for f in source.check(bundle) if f.code == 'gsas.ent.skipped')
        assert finding.severity is Severity.INFO
        assert "'DBREF' (line 7), 'END OF HEADER' (line 8)" in finding.message

    def test_seqres_trimmed(self, tmp_path):
        # A water of chain A that GSAS2PDB lists in its SEQRES: left out of the sequence, kept as an atom
        water = _atom('HETATM', 5, 'O', 'HOH', 'A', '201', _orth((0.3, 0.3, 0.3)), 'O') + '\n'
        ent = ent_text(extra=water).replace('SEQRES   1 A    2  GLY ALA', 'SEQRES   1 A    3  GLY ALA HOH')
        source, bundle = read(write_inputs(tmp_path, ent=ent))
        st = bundle['structure'].atoms
        assert st.get_entity_of(st[0]['A'].get_polymer()).full_sequence == ['GLY', 'ALA']
        assert AtomKey('A', 201, '', 'O') in bundle['structure'].keys()
        finding = next(f for f in source.check(bundle) if f.code == 'gsas.ent.seqres')
        assert finding.severity is Severity.INFO and finding.message.endswith('chain A: HOH ×1')

    def test_no_atoms(self, tmp_path):
        ent = 'REMARK 250\nCRYST1   78.860   78.860   78.860  90.00  90.00  90.00 I 21 3\nEND\n'
        with pytest.raises(SourceError, match='the PDB file has no atoms'):
            read(write_inputs(tmp_path, ent=ent))


class TestHints:
    def test_hints(self, inputs):
        source, bundle = read(inputs)
        hints = source.hints(bundle)
        assert hints['datasets[1].source.synchrotron_beamline'].value == 'ID31'
        assert not hints['datasets[1].source.synchrotron_beamline'].reliable
        assert hints['datasets[1].source.source_class'].value == 'SYNCHROTRON'
        assert hints['datasets[3].source.target'].value == 'Cu'
        assert hints['datasets[3].source.target'].reliable
        assert hints['datasets[3].source.source_class'].value == 'SEALED TUBE'


class PowderTarget:
    """A target for powder refinements, for an end-to-end init."""

    name: ClassVar[str] = 'powder.test'
    requires: ClassVar[frozenset[str]] = frozenset({'structure', 'datasets', 'refinement'})

    class Metadata(TargetMetadata):
        pass

    def __init__(self, metadata: TargetMetadata):
        self.metadata = metadata

    def validators(self) -> Sequence[Validator]:
        return []

    def default_waivers(self) -> Sequence[Waiver]:
        return []

    def check(self, bundle: Bundle) -> list[Finding]:
        return []

    def build(self, bundle: Bundle, out_dir: Path) -> list[Artifact]:
        return []

    def bundle(self, artifacts: Sequence[Artifact], out_dir: Path) -> Artifact:
        raise NotImplementedError


class TestInit:
    def test_files(self, tmp_path, inputs):
        registry = Registry(sources={'gsas': GSASSource}, targets={'powder.test': PowderTarget})
        files = [inputs['lst'], inputs['ent'], inputs['pdcif']]
        dep = init(
            tmp_path / 'dep',
            target='powder.test',
            source='gsas',
            files=files,
            options={'sigma': 'profile'},
            registry=registry,
        )
        config = dep.load_config()
        assert config.source == {'format': '1.0.0', 'sigma': 'profile'}
        assert set(config.deposition.inputs) == {'pdcif', 'lst', 'ent'}

    def test_registered(self):
        assert Registry.from_entry_points().source('gsas') is GSASSource
