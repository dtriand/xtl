import math

import gemmi
import numpy as np
import pytest

from xtl.experimental.gsas.readers.pdcif import (
    GSASAtom,
    GSASHistogram,
    _fill_constrained_su,
    make_pdcif_from_document,
    read_pdcif,
    read_pdcif_document,
)

# A synthetic pdCIF laid out as GSAS2CIF writes one: publication, overall, phase and two histogram blocks, named
# after the experiment `SYN_X` and GSAS's numbers for the histograms, 1 and 3 (histogram 2 isn't refined).
# Histogram 1 is synchrotron intensities at one wavelength; histogram 3 is lab Cu Kα1/Kα2 counts.
PUBL = """\
data_global
_audit_creation_method  'created in GSAS2CIF'
_audit_creation_date  2026-01-01T00:00
"""

OVERALL = """\
data_OVERALL
_refine_ls_number_parameters  124
_refine_ls_number_restraints  1956
_refine_ls_goodness_of_fit_all  2.118
_pd_proc_ls_prof_R_factor  0.0417
_pd_proc_ls_prof_wR_factor  0.0698
loop_
_pd_phase_block_id
  2026-01-01T00:00|PHASE1|Synthetic||
loop_
_pd_block_diffractogram_id
  2026-01-01T00:00|HIST1|Synthetic||ID31
  2026-01-01T00:00|HIST2|Synthetic||Cu
"""

PHASE = """\
data_PHASE1
_pd_block_id  2026-01-01T00:00|PHASE1|Synthetic||
_pd_phase_name  'Synthetic phase'
_cell_length_a  78.86015(7)
_cell_length_b  78.86015
_cell_length_c  78.86015
_cell_angle_alpha  90.0
_cell_angle_beta  90.0
_cell_angle_gamma  90.0
_cell_volume  490425.4(13)
_symmetry_space_group_name_H-M  'I 21 3'
_cell_formula_units_Z  24
loop_
_atom_type_symbol
_atom_type_scat_dispersion_real
  N  0.023
  ________    0.000
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
  N_GLY_1_A  N  0.1000(2)  0.2000  0.3000  1.0  0.0500
  ZN_ZN_501_B  ZN  0.5  0.5  0.5  0.5  0.0200
  O_HOH_12A_C  O  0.25  0.0  -0.25  1.0  0.1
"""

HIST1 = """\
data_SYN_X_p_01
_pd_block_id  2026-01-01T00:00|HIST1|Synthetic||ID31
_diffrn_radiation_wavelength  0.80
_diffrn_radiation_probe  x-ray
_diffrn_radiation_polarisn_ratio  0.95
_pd_meas_number_of_points  5
_pd_meas_2theta_range_min  1.0
_pd_meas_2theta_range_max  1.04
_pd_meas_2theta_range_inc  0.01
_pd_proc_2theta_range_min  1.002
_pd_proc_2theta_range_max  1.042
_pd_proc_2theta_range_inc  0.01
_pd_proc_ls_prof_R_factor  0.0768
_pd_proc_ls_prof_wR_factor  0.1105
_pd_proc_ls_prof_wR_expected  0.0500
_refine_ls_R_Fsqd_factor  0.4169
_reflns_number_total  3
_reflns_limit_h_min  0
_reflns_limit_h_max  2
_reflns_limit_k_min  0
_reflns_limit_k_max  1
_reflns_limit_l_min  0
_reflns_limit_l_max  1
_reflns_d_resolution_high  27.88
_reflns_d_resolution_low  55.76
_pd_proc_info_datetime  2026-01-01T00:00
loop_
_pd_meas_intensity_total
_pd_proc_ls_weight
_pd_proc_intensity_bkg_calc
_pd_calc_intensity_total
  100.0(10)  0.01  90.0  95.0
  120.0(11)  0.0083  90.0  118.0
  400.0(20)  0.0025  91.0  410.0
  130.0(11)  .  91.0  125.0
  95.0(10)  0.0105  92.0  96.0
loop_
_refln.index_h
_refln.index_k
_refln.index_l
_refln.status
_refln.F_squared_meas
_refln.F_squared_sigma
_refln.F_squared_calc
_refln.phase_calc
_pd_refln.d_spacing
  1  1  0  o  100.5  .  98.2  0.0  55.76
  2  0  0  o  40.25  .  41.0  180.0  39.43
  2  1  1  o  ?  .  12.0  90.0  27.88
"""

HIST2 = """\
data_SYN_X_p_03
_pd_block_id  2026-01-01T00:00|HIST2|Synthetic||Cu
loop_
_diffrn_radiation_wavelength_id
_diffrn_radiation_wavelength
_diffrn_radiation_wavelength_wt
_diffrn_radiation_type
  1  1.540593  1.0  'Cu K\\a~1~'
  2  1.544427  0.5  'Cu K\\a~2~'
_diffrn_radiation_probe  x-ray
_pd_meas_number_of_points  4
_pd_meas_2theta_range_min  2.0
_pd_meas_2theta_range_max  2.06
_pd_meas_2theta_range_inc  0.02
_pd_proc_ls_prof_R_factor  0.0500
_pd_proc_ls_prof_wR_factor  0.0700
loop_
_pd_meas_counts_total
_pd_proc_ls_weight
_pd_proc_intensity_bkg_calc
_pd_calc_intensity_total
  0  1.0  0.5  0.6
  4  0.25  1.0  3.5
  100  0.01  2.0  98.0
  9  0.11  2.0  10.0
loop_
_refln.index_h
_refln.index_k
_refln.index_l
_pd_refln.wavelength_id
_refln.status
_refln.F_squared_meas
_refln.F_squared_sigma
_refln.F_squared_calc
_refln.phase_calc
_pd_refln.d_spacing
  1  1  0  1  o  100.5  .  98.2  0.0  55.76
  1  1  0  2  o  100.1  .  98.2  0.0  55.76
"""


def pdcif_text(*blocks: str) -> str:
    return '\n'.join(blocks or (PUBL, OVERALL, PHASE, HIST1, HIST2))


def document(text: str) -> gemmi.cif.Document:
    return gemmi.cif.read_string(text)


@pytest.fixture
def pdcif_file(tmp_path):
    path = tmp_path / 'synthetic.cif'
    path.write_text(pdcif_text(), encoding='latin-1')
    return path


@pytest.fixture
def pdcif(pdcif_file):
    return read_pdcif(pdcif_file)


class TestReadPdcifDocument:
    def test_quotes_blank_slots(self, pdcif_file):
        doc = read_pdcif_document(pdcif_file)
        assert list(doc['PHASE1'].find_loop('_atom_type_symbol')) == ['N', "'________'"]

    def test_bare_slots_are_misread(self, pdcif_file):
        # without the quotes, the slot is read as a tag and its row drops out of the loop
        doc = gemmi.cif.read_string(pdcif_file.read_text(encoding='latin-1'))
        assert list(doc['PHASE1'].find_loop('_atom_type_symbol')) == ['N']

    def test_leaves_tags_alone(self, pdcif_file):
        doc = read_pdcif_document(pdcif_file)
        assert doc['PHASE1'].find_value('_cell_length_a') == '78.86015(7)'

    def test_source(self, pdcif_file):
        assert read_pdcif_document(pdcif_file).source == str(pdcif_file)

    # The atom loop as GSAS2CIF lays it out, with each type symbol on a line of its own; the residue names of the
    # zinc and the potassium are padded to three characters, which splits their labels
    SPLIT_LABELS = """\
data_PHASE1
loop_
      _atom_site_type_symbol
      _atom_site_label
      _atom_site_fract_x
      _atom_site_occupancy
O
O_HOH_171_A      0.63648      1.0
Zn
ZN_ ZN_301_B     0.29788      1.0
K
K_  K_401_B      0.1          0.5
C
C1'_RCO_313B_B   0.35077      1.0
"""

    def test_joins_split_labels(self, tmp_path):
        path = tmp_path / 'split.cif'
        path.write_text(self.SPLIT_LABELS, encoding='latin-1')
        doc = read_pdcif_document(path)
        assert list(doc[0].find_values('_atom_site_label')) == [
            'O_HOH_171_A',
            'ZN_ZN_301_B',
            'K_K_401_B',
            "C1'_RCO_313B_B",
        ]
        assert list(doc[0].find_values('_atom_site_type_symbol')) == ['O', 'Zn', 'K', 'C']

    def test_split_labels_are_misread(self):
        with pytest.raises(ValueError, match='Wrong number of values in loop'):
            gemmi.cif.read_string(self.SPLIT_LABELS)

    @pytest.mark.parametrize(
        'values',
        [["'ZN_ ZN_301_B'"], ['GLY_', 'ABC_12_C'], ['X_', 'Y_ZZ'], ['ZN_', 'ZN_301_B_']],
        ids=['quoted', 'three-letter-residue', 'not-a-label', 'longer'],
    )
    def test_leaves_other_values_alone(self, tmp_path, values):
        path = tmp_path / 'other.cif'
        path.write_text(f'data_x\nloop_\n_a\n{" ".join(values)}\n', encoding='latin-1')
        assert list(read_pdcif_document(path)[0].find_values('_a')) == values

    def test_latin1(self, tmp_path):
        path = tmp_path / 'latin1.cif'
        path.write_bytes(pdcif_text().replace("'Synthetic phase'", "'Phase \xe9'").encode('latin-1'))
        doc = read_pdcif_document(path)
        assert gemmi.cif.as_string(doc['PHASE1'].find_value('_pd_phase_name')) == 'Phase \xe9'


class TestReadPdcif:
    def test_blocks(self, pdcif):
        assert pdcif.publ.name == 'global'
        assert pdcif.overall.name == 'OVERALL'
        assert pdcif.phase.block.name == 'PHASE1'
        assert [h.block.name for h in pdcif.histograms] == ['SYN_X_p_01', 'SYN_X_p_03']
        assert [h.index for h in pdcif.histograms] == [1, 2]
        assert [h.number for h in pdcif.histograms] == [1, 3]

    def test_overall_statistics(self, pdcif):
        assert (pdcif.n_parameters, pdcif.n_restraints) == (124, 1956)
        assert pdcif.goodness_of_fit == pytest.approx(2.118)
        assert (pdcif.Rp, pdcif.wRp) == (pytest.approx(0.0417), pytest.approx(0.0698))

    def test_source(self, pdcif, pdcif_file):
        assert pdcif.source == str(pdcif_file)


class TestMakePdcifFromDocument:
    def test_without_publ_block(self):
        pdcif = make_pdcif_from_document(document(pdcif_text(OVERALL, PHASE, HIST1, HIST2)))
        assert pdcif.publ is None

    def test_histograms_in_diffractogram_order(self):
        line1 = '  2026-01-01T00:00|HIST1|Synthetic||ID31\n'
        line2 = '  2026-01-01T00:00|HIST2|Synthetic||Cu\n'
        overall = OVERALL.replace(line1 + line2, line2 + line1)
        pdcif = make_pdcif_from_document(document(pdcif_text(PUBL, overall, PHASE, HIST1, HIST2)))
        assert [h.number for h in pdcif.histograms] == [3, 1]

    def test_histograms_in_file_order_if_ids_differ(self):
        overall = OVERALL.replace('|HIST2|', '|OTHER|')
        pdcif = make_pdcif_from_document(document(pdcif_text(PUBL, overall, PHASE, HIST2, HIST1)))
        assert [h.number for h in pdcif.histograms] == [3, 1]

    def test_no_phase(self):
        with pytest.raises(ValueError, match='no phase block'):
            make_pdcif_from_document(document(pdcif_text(PUBL, OVERALL, HIST1)))

    def test_two_phases(self):
        phase2 = PHASE.replace('data_PHASE1', 'data_PHASE2')
        with pytest.raises(NotImplementedError, match='found 2 \\(PHASE1, PHASE2\\)'):
            make_pdcif_from_document(document(pdcif_text(PUBL, OVERALL, PHASE, phase2, HIST1)))

    def test_no_overall(self):
        with pytest.raises(ValueError, match='no overall block'):
            make_pdcif_from_document(document(pdcif_text(PUBL, PHASE, HIST1)))

    def test_no_histogram(self):
        with pytest.raises(ValueError, match='no histogram block'):
            make_pdcif_from_document(document(pdcif_text(PUBL, OVERALL, PHASE)))

    def test_overall_ids_as_pairs(self):
        overall = OVERALL.replace('loop_\n_pd_phase_block_id\n ', '_pd_phase_block_id')
        pdcif = make_pdcif_from_document(document(pdcif_text(PUBL, overall, PHASE, HIST1, HIST2)))
        assert pdcif.overall.name == 'OVERALL'


class TestGSASPhase:
    def test_cell(self, pdcif):
        phase = pdcif.phase
        assert phase.cell.parameters == pytest.approx((78.86015,) * 3 + (90.0,) * 3)
        assert phase.cell_su[:3] == pytest.approx((7e-5,) * 3)
        assert phase.cell_su[3:] == (None, None, None)
        assert (phase.volume, phase.volume_su) == (pytest.approx(490425.4), pytest.approx(1.3))
        assert phase.formula_units_z == 24
        assert phase.name == 'Synthetic phase'

    def test_spacegroup(self, pdcif):
        assert pdcif.phase.spacegroup.number == 199
        assert pdcif.phase.spacegroup_hm == 'I 21 3'

    def test_sites(self, pdcif):
        sites = pdcif.phase.sites
        assert [s.label for s in sites] == ['N_GLY_1_A', 'ZN_ZN_501_B', 'O_HOH_12A_C']
        n = sites[0]
        assert (n.name, n.res_name, n.seqid.num, n.chain, n.type_symbol) == ('N', 'GLY', 1, 'A', 'N')
        assert (n.fract.x, n.fract.y, n.fract.z) == pytest.approx((0.1, 0.2, 0.3))
        assert (n.occ, n.u_iso) == (pytest.approx(1.0), pytest.approx(0.05))
        assert sites[2].seqid.icode == 'A'

    def test_unknown_label(self):
        phase = PHASE.replace('N_GLY_1_A', 'N1')
        with pytest.raises(ValueError, match="'N1'"):
            make_pdcif_from_document(document(pdcif_text(PUBL, OVERALL, phase, HIST1)))

    def test_unknown_spacegroup(self):
        phase = PHASE.replace("'I 21 3'", "'Q 99'")
        with pytest.raises(ValueError, match='unknown space group'):
            make_pdcif_from_document(document(pdcif_text(PUBL, OVERALL, phase, HIST1)))

    def test_missing_cell_parameter(self):
        phase = PHASE.replace('_cell_length_c  78.86015\n', '')
        with pytest.raises(ValueError, match='no _cell_length_c'):
            make_pdcif_from_document(document(pdcif_text(PUBL, OVERALL, phase, HIST1)))

    def test_volume_from_cell_if_missing(self):
        phase = PHASE.replace('_cell_volume  490425.4(13)\n', '')
        pdcif = make_pdcif_from_document(document(pdcif_text(PUBL, OVERALL, phase, HIST1)))
        assert pdcif.phase.volume == pytest.approx(78.86015**3)
        assert pdcif.phase.volume_su is None


class TestFillConstrainedSu:
    @pytest.mark.parametrize(
        'hm, given, expected',
        [
            ('I 21 3', [1, None, None, None, None, None], [1, 1, 1, None, None, None]),
            ('P 43 21 2', [1, None, 2, None, None, None], [1, 1, 2, None, None, None]),
            ('P 61 2 2', [1, None, 2, None, None, None], [1, 1, 2, None, None, None]),
            ('R 3 :H', [1, None, 2, None, None, None], [1, 1, 2, None, None, None]),
            ('R 3 :R', [1, None, None, 3, None, None], [1, 1, 1, 3, 3, 3]),
            ('P 21 21 21', [1, 2, 3, None, None, None], [1, 2, 3, None, None, None]),
            ('P 1 21 1', [1, 2, 3, None, 4, None], [1, 2, 3, None, 4, None]),
            ('P 1', [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6]),
        ],
        ids=[
            'cubic',
            'tetragonal',
            'hexagonal',
            'trigonal-hexagonal',
            'rhombohedral',
            'orthorhombic',
            'monoclinic',
            'triclinic',
        ],
    )
    def test_fills(self, hm, given, expected):
        assert _fill_constrained_su(given, gemmi.SpaceGroup(hm)) == expected

    def test_keeps_given_su(self):
        assert _fill_constrained_su([1, 2, 3, None, None, None], gemmi.SpaceGroup('I 21 3'))[:3] == [1, 2, 3]


class TestGSASAtom:
    @staticmethod
    def atom(**kwargs) -> GSASAtom:
        values = dict(
            label='ZN_ZN_501_B',
            type_symbol='ZN',
            fract=gemmi.Fractional(0.5, 0.25, 0.0),
            occ=0.5,
            u_iso=0.02,
            name='ZN',
            res_name='ZN',
            seqid=gemmi.SeqId(501, ' '),
            chain='B',
        )
        return GSASAtom(**(values | kwargs))

    @pytest.mark.parametrize(
        'type_symbol, element',
        [('ZN', 'Zn'), ('Zn+2', 'Zn'), ('O', 'O'), ('', 'X')],
        ids=['upper', 'ion', 'one', 'empty'],
    )
    def test_element(self, type_symbol, element):
        assert self.atom(type_symbol=type_symbol).element.name == element

    def test_b_iso(self):
        assert self.atom().b_iso == pytest.approx(8 * math.pi**2 * 0.02)

    def test_key(self):
        assert self.atom().key == ('B', 501, '', 'ZN')
        assert self.atom(seqid=gemmi.SeqId(12, 'A')).key == ('B', 12, 'A', 'ZN')

    def test_orth(self):
        pos = self.atom().orth(gemmi.UnitCell(10, 20, 30, 90, 90, 90))
        assert (pos.x, pos.y, pos.z) == pytest.approx((5.0, 5.0, 0.0))


class TestGSASHistogram:
    @pytest.fixture
    def hist1(self, pdcif) -> GSASHistogram:
        return pdcif.histograms[0]

    @pytest.fixture
    def hist2(self, pdcif) -> GSASHistogram:
        return pdcif.histograms[1]

    class TestInit:
        def test_no_profile(self):
            hist = HIST1.replace('_pd_meas_intensity_total', '_pd_meas_other')
            with pytest.raises(ValueError, match='no _pd_meas_intensity_total loop'):
                GSASHistogram(document(hist)[0], 1)

        def test_grid_mismatch(self):
            hist = HIST1.replace('_pd_meas_2theta_range_max  1.04', '_pd_meas_2theta_range_max  1.05')
            with pytest.raises(ValueError, match='ends at 1.040000'):
                GSASHistogram(document(hist)[0], 1)

        def test_grid_with_rounded_step(self):
            # The step is written rounded: the grid ends a fraction of a step off the maximum
            hist = HIST1.replace('_pd_meas_2theta_range_max  1.04', '_pd_meas_2theta_range_max  1.040003')
            np.testing.assert_allclose(GSASHistogram(document(hist)[0], 1).make_2theta_array()[-1], 1.04)

        def test_grid_one_point_off(self):
            hist = HIST1.replace('_pd_meas_2theta_range_max  1.04', '_pd_meas_2theta_range_max  1.03')
            with pytest.raises(ValueError, match='ends at 1.040000'):
                GSASHistogram(document(hist)[0], 1)

        def test_no_wavelength(self):
            hist = HIST1.replace('_diffrn_radiation_wavelength  0.80\n', '')
            with pytest.raises(ValueError, match='no _diffrn_radiation_wavelength'):
                GSASHistogram(document(hist)[0], 1)

        def test_without_reflections(self):
            hist = GSASHistogram(document(HIST1.partition('loop_\n_refln.index_h')[0])[0], 1)
            assert len(hist) == 0
            assert hist.column_labels() == []
            assert hist.make_miller_array().shape == (0, 3)

    class TestBlock:
        def test_ids(self, hist1):
            assert hist1.entry_id == 'SYN_X_p_01'
            assert hist1.block_id == '2026-01-01T00:00|HIST1|Synthetic||ID31'
            assert hist1.instrument_hint == 'ID31'

        @pytest.mark.parametrize(
            'name, number',
            [('SYN_X_p_04', 4), ('A_p_B_p_12', 12), ('my-exp.v2_p_7', 7), ('SYN_X_p_04x', None), ('HIST1', None)],
            ids=['plain', 'p-in-name', 'special-characters', 'trailing', 'other'],
        )
        def test_number(self, name, number):
            hist = HIST1.replace('data_SYN_X_p_01', f'data_{name}')
            assert GSASHistogram(document(hist)[0], 1).number == number

        @pytest.mark.parametrize(
            'block_id, hint',
            [('a|b||', None), ('nobars', None), ('a|b|| Cu ', 'Cu')],
            ids=['empty', 'no-bars', 'spaces'],
        )
        def test_instrument_hint(self, block_id, hint):
            hist = HIST1.replace('2026-01-01T00:00|HIST1|Synthetic||ID31', f"'{block_id}'")
            assert GSASHistogram(document(hist)[0], 1).instrument_hint == hint

        def test_radiation(self, hist1):
            assert hist1.probe == 'x-ray'
            assert hist1.polarisn_ratio == pytest.approx(0.95)

        def test_repr(self, hist1):
            assert repr(hist1) == "<GSASHistogram 1 'SYN_X_p_01': 5 points, 3 reflections>"

    class TestWavelengths:
        def test_single(self, hist1):
            assert [(w.value, w.weight, w.id) for w in hist1.wavelengths] == [(0.8, 1.0, '1')]
            assert hist1.wavelength == pytest.approx(0.8)

        def test_doublet(self, hist2):
            assert [(w.value, w.weight, w.id) for w in hist2.wavelengths] == [
                (pytest.approx(1.540593), 1.0, '1'),
                (pytest.approx(1.544427), 0.5, '2'),
            ]
            assert hist2.wavelengths[0].type == 'Cu K\\a~1~'
            assert hist2.primary_wavelength.id == '1'
            assert hist2.wavelength == pytest.approx(1.540593)

    class TestStatistics:
        def test_values(self, hist1):
            assert (hist1.Rp, hist1.wRp, hist1.wRp_expected) == pytest.approx((0.0768, 0.1105, 0.05))
            assert hist1.R_Fsqd == pytest.approx(0.4169)
            assert hist1.n_reflections == 3
            assert hist1.hkl_limits == ((0, 2), (0, 1), (0, 1))
            assert (hist1.resolution_high(), hist1.resolution_low()) == pytest.approx((27.88, 55.76))
            assert hist1.datetime == '2026-01-01T00:00'

        def test_missing(self, hist2):
            assert hist2.R_Fsqd is None
            assert hist2.hkl_limits == ((None, None),) * 3
            assert hist2.resolution_high() is None

    class TestProfile:
        def test_two_theta(self, hist1):
            np.testing.assert_allclose(hist1.make_2theta_array(), [1.0, 1.01, 1.02, 1.03, 1.04])
            np.testing.assert_allclose(hist1.make_2theta_array(processed=True), [1.002, 1.012, 1.022, 1.032, 1.042])

        def test_processed_falls_back_to_measured(self, hist2):
            np.testing.assert_allclose(hist2.make_2theta_array(processed=True), [2.0, 2.02, 2.04, 2.06])

        def test_two_theta_scan(self):
            profile = (
                'loop_\n_pd_meas_2theta_scan\n_pd_meas_intensity_total\n'
                '  1.0  100\n  1.1  120\n  1.3  400\n  1.6  130\n  2.0  95\n'
            )
            hist = '\n'.join(
                line
                for line in HIST1.partition('loop_\n_pd_meas_intensity_total')[0].splitlines()
                if not line.startswith('_pd_meas_2theta_range')
            )
            h = GSASHistogram(document(hist + '\n' + profile)[0], 1)
            np.testing.assert_allclose(h.make_2theta_array(), [1.0, 1.1, 1.3, 1.6, 2.0])
            np.testing.assert_allclose(h.make_2theta_array(processed=True), [1.002, 1.012, 1.022, 1.032, 1.042])

        def test_intensities(self, hist1):
            assert not hist1.is_counts
            assert hist1.n_points == 5
            np.testing.assert_allclose(hist1.make_intensity_array(), [100, 120, 400, 130, 95])
            np.testing.assert_allclose(hist1.make_intensity_su_array(), [1.0, 1.1, 2.0, 1.1, 1.0])

        def test_counts(self, hist2):
            assert hist2.is_counts
            np.testing.assert_allclose(hist2.make_intensity_array(), [0, 4, 100, 9])
            np.testing.assert_allclose(hist2.make_intensity_su_array(), [1, 2, 10, 3])

        def test_weights(self, hist1):
            np.testing.assert_allclose(hist1.make_weight_array(), [0.01, 0.0083, 0.0025, 0.0, 0.0105])

        def test_background_and_calc(self, hist1):
            np.testing.assert_allclose(hist1.make_background_array(), [90, 90, 91, 91, 92])
            np.testing.assert_allclose(hist1.make_calc_array(), [95, 118, 410, 125, 96])

        def test_labels(self, hist2):
            assert hist2.profile_labels()[0] == '_pd_meas_counts_total'

        def test_missing_column(self):
            hist = HIST1.replace('_pd_proc_intensity_bkg_calc', '_pd_proc_other')
            with pytest.raises(KeyError, match='_pd_proc_intensity_bkg_calc'):
                GSASHistogram(document(hist)[0], 1).make_background_array()

    class TestReflections:
        def test_column_labels(self, hist1):
            assert hist1.column_labels() == [
                'index_h',
                'index_k',
                'index_l',
                'status',
                'F_squared_meas',
                'F_squared_sigma',
                'F_squared_calc',
                'phase_calc',
                'd_spacing',
            ]

        def test_miller(self, hist1):
            np.testing.assert_array_equal(hist1.make_miller_array(), [[1, 1, 0], [2, 0, 0], [2, 1, 1]])

        def test_float(self, hist1):
            np.testing.assert_allclose(hist1.make_float_array('F_squared_meas'), [100.5, 40.25, np.nan])
            np.testing.assert_allclose(hist1.make_float_array('F_squared_meas', null=0.0), [100.5, 40.25, 0.0])

        def test_overflow(self):
            # Fortran writes a number too wide for its field as asterisks
            hist = GSASHistogram(document(HIST1.replace('98.2  0.0', '98.2  ******'))[0], 1)
            np.testing.assert_allclose(hist.make_float_array('phase_calc'), [np.nan, 180.0, 90.0])
            assert (hist.count_overflows('phase_calc'), hist.count_overflows('F_squared_meas')) == (1, 0)

        def test_int(self, hist1):
            np.testing.assert_array_equal(hist1.make_int_array('index_h'), [1, 2, 2])

        def test_str(self, hist1):
            assert hist1.make_str_array('F_squared_meas') == ['100.5', '40.25', '?']
            assert hist1.make_str_array('status') == ['o', 'o', 'o']

        def test_case_insensitive(self, hist1):
            np.testing.assert_allclose(hist1.make_float_array('f_squared_calc'), [98.2, 41.0, 12.0])

        def test_d(self, hist1):
            np.testing.assert_allclose(hist1.make_d_array(), [55.76, 39.43, 27.88])

        def test_wavelength_ids(self, hist1, hist2):
            assert hist1.make_wavelength_id_array() == ['1', '1', '1']
            assert hist2.make_wavelength_id_array() == ['1', '2']

        def test_ddl1_tags(self):
            hist = HIST1.replace('_refln.', '_refln_').replace('_pd_refln.', '_pd_refln_')
            h = GSASHistogram(document(hist)[0], 1)
            assert h.column_labels()[0] == 'index_h'
            np.testing.assert_allclose(h.make_d_array(), [55.76, 39.43, 27.88])

        def test_unknown_column(self, hist1):
            with pytest.raises(KeyError, match="'F_meas_au'"):
                hist1.make_float_array('F_meas_au')
