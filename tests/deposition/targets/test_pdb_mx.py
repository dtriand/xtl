import math
import re
import zipfile
from typing import Any, ClassVar

import gemmi
import numpy as np
import pytest
import tomlkit

from tests.deposition.models.test_powder import dataset as powder_dataset
from tests.deposition.sources.test_gsas import CELL, STRAINED_A, _atom, ent_text, strained_inputs, write_inputs
from tests.experimental.gsas.readers.test_pdcif import HIST1, HIST2, OVERALL, PHASE, PUBL, pdcif_text
from xtl.deposition.core import workflow
from xtl.deposition.core.findings import Finding, Report, Severity
from xtl.deposition.core.registry import Registry
from xtl.deposition.core.resources import cif_dictionary_version, fetch
from xtl.deposition.core.workflow import build, check, init
from xtl.deposition.models.diffraction import DiffractionSetBase
from xtl.deposition.models.structure import Structure
from xtl.deposition.sources.gsas import GSASSource
from xtl.deposition.targets.pdb.base import (
    PDBX_DICTIONARY,
    _asym_id,
    cell_items,
    cif_value,
    model_document,
    remark_text,
    significant_digits,
)
from xtl.deposition.targets.pdb.mx import _REFINE_ITEMS, PDBMXTarget
from xtl.deposition.validators.ddl2 import DDL2Validator
from xtl.experimental.gsas.readers.ent import read_ent_string
from xtl_core.options import OptionsValidationError

# What the files don't say about the synthetic refinement: a synchrotron histogram and a lab one
DATASETS = {
    '1': {
        'source_class': 'SYNCHROTRON',
        'type': 'ESRF BEAMLINE ID31',
        'synchrotron_site': 'ESRF',
        'synchrotron_beamline': 'ID31',
        'ambient_temp': 295.0,
    },
    '3': {'source_class': 'SEALED TUBE', 'type': 'PANALYTICAL EMPYREAN', 'target': 'Cu', 'ambient_temp': 293.0},
}


@pytest.fixture
def bundle(tmp_path):
    # σ(F²) = √F², which the tests can work out
    source = GSASSource(GSASSource.Options(sigma='sqrt'))
    return source.read(write_inputs(tmp_path))


def target(**fields: Any) -> PDBMXTarget:
    return PDBMXTarget(PDBMXTarget.Metadata.from_dict({'datasets': DATASETS} | fields))


@pytest.fixture
def built(tmp_path, bundle) -> dict[str, gemmi.cif.Document]:
    # With the profiles, which the default leaves out
    out = tmp_path / 'out'
    out.mkdir()
    artifacts = target(dictionary_only=False).build(bundle, out)
    return {a.kind: gemmi.cif.read(str(a.path)) for a in artifacts}


def table(block: gemmi.cif.Block, category: str) -> list[dict[str, str]]:
    t = block.find_mmcif_category(f'{category}.')
    tags = [tag.removeprefix(f'{category}.') for tag in t.tags]
    # Values without quotes; the null markers ? and . as they are
    return [{tag: _plain(row[i]) for i, tag in enumerate(tags)} for row in t]


def _plain(value: str) -> str:
    return value if value in ('?', '.') else gemmi.cif.as_string(value)


class TestCheck:
    def test_passes(self, bundle):
        assert target().check(bundle) == []

    def test_no_table(self, bundle):
        # Everything in a dataset's table is optional, so the table is too
        assert target(datasets={'1': DATASETS['1']}).check(bundle) == []

    def test_synchrotron(self, bundle):
        # Only for information: OneDep asks for it
        synchrotron = {k: v for k, v in DATASETS['1'].items() if k != 'synchrotron_site'}
        findings = target(datasets={'1': synchrotron, '3': DATASETS['3']}).check(bundle)
        assert [(f.code, f.where) for f in findings] == [('pdb.mx.synchrotron', 'target.datasets.1.synchrotron_site')]
        assert findings[0].severity is Severity.INFO

    def test_all_optional(self, tmp_path, bundle):
        # Without anything in [target], the files alone build
        t = target(datasets={})
        assert t.check(bundle) == []
        out = tmp_path / 'out'
        out.mkdir()
        t.build(bundle, out)
        block = gemmi.cif.read(str(out / 'model.cif')).sole_block()
        # Left out, for OneDep to ask
        assert [r['ambient_temp'] for r in table(block, '_diffrn')] == ['?', '?']
        sources = table(block, '_diffrn_source')
        assert not any('source' in r for r in sources)
        assert [r['pdbx_wavelength_list'] for r in sources] == ['0.8', '1.540593, 1.544427']

    def test_unsupported_kind(self, bundle):
        class Serial(DiffractionSetBase):
            kind: ClassVar[str] = 'serial'

        ds = powder_dataset()
        bundle['datasets']['3'] = Serial(id='3', source=ds.source, reflections=ds.reflections)
        findings = target().check(bundle)
        assert [(f.code, f.where) for f in findings] == [('pdb.mx.unsupported_kind', 'datasets.3')]


class TestModel:
    def test_cell(self, built):
        # The refined cell and its esds, each beside its parameter, where gemmi wrote the category
        block = built['model'].sole_block()
        tags = [item.pair[0] for item in block if item.pair and item.pair[0].startswith('_cell.')]
        assert tags == [
            '_cell.entry_id',
            '_cell.length_a',
            '_cell.length_a_esd',
            '_cell.length_b',
            '_cell.length_b_esd',
            '_cell.length_c',
            '_cell.length_c_esd',
            '_cell.angle_alpha',
            '_cell.angle_beta',
            '_cell.angle_gamma',
            '_cell.volume',
            '_cell.volume_esd',
            '_cell.Z_PDB',
        ]
        cell = table(block, '_cell')[0]
        assert (cell['length_a'], cell['length_a_esd']) == ('78.86015', '0.00007')
        # V = a³ and σ(V) = 3a²σ(a) for the cubic cell
        assert (cell['volume'], cell['volume_esd']) == (f'{78.86015**3:.1f}', '1.3')

    def test_atoms_and_esds(self, built):
        rows = table(built['model'].sole_block(), '_atom_site')
        assert [r['label_atom_id'] for r in rows] == ['N', 'ZN', 'O']
        assert [(r['Cartn_x_esd'], r['Cartn_y_esd']) for r in rows] == [
            ('0.014', '0.010'),
            ('0.002', '0.002'),
            ('?', '?'),
        ]

    def test_pdb_ids(self, built):
        # Entities 1, 2, 3 and subchains A, B, C rather than gemmi's names
        block = built['model'].sole_block()
        assert [r['id'] for r in table(block, '_entity')] == ['1', '2', '3']
        assert [(r['label_asym_id'], r['label_entity_id']) for r in table(block, '_atom_site')] == [
            ('A', '1'),
            ('B', '2'),
            ('C', '3'),
        ]

    def test_nonpoly(self, built):
        # The component of each non-polymer entity, and a row per molecule with the author's chain and number
        block = built['model'].sole_block()
        assert [(r['entity_id'], r['name'], r['comp_id']) for r in table(block, '_pdbx_entity_nonpoly')] == [
            ('2', '?', 'ZN'),
            ('3', 'water', 'HOH'),
        ]
        scheme = table(block, '_pdbx_nonpoly_scheme')
        assert [(r['asym_id'], r['entity_id'], r['mon_id'], r['ndb_seq_num'], r['auth_seq_num']) for r in scheme] == [
            ('B', '2', 'ZN', '1', '501'),
            ('C', '3', 'HOH', '1', '12'),
        ]
        assert [(r['pdb_strand_id'], r['pdb_ins_code']) for r in scheme] == [('B', '?'), ('C', 'A')]

    def test_poly_seq_scheme(self, built):
        # A row per position of the sequence (GLY ALA): the glycine with its author's number, the alanine not modelled
        rows = table(built['model'].sole_block(), '_pdbx_poly_seq_scheme')
        assert [
            (
                r['asym_id'],
                r['entity_id'],
                r['seq_id'],
                r['mon_id'],
                r['pdb_seq_num'],
                r['pdb_mon_id'],
                r['pdb_strand_id'],
            )
            for r in rows
        ] == [('A', '1', '1', 'GLY', '1', 'GLY', 'A'), ('A', '1', '2', 'ALA', '?', '?', 'A')]

    def test_auth_names(self, built):
        # The author's residue and atom names in _atom_site, which the schemes refer to
        rows = table(built['model'].sole_block(), '_atom_site')
        assert [(r['auth_comp_id'], r['auth_atom_id']) for r in rows] == [('GLY', 'N'), ('ZN', 'ZN'), ('HOH', 'O')]

    def test_header(self):
        # The HEADER's classification as keywords, and its id code not taken for the entry's
        header = 'HEADER    INSULIN, POWDER DIFFRACTION             01-JAN-26   1ABC\n'
        block = model_document(Structure(atoms=read_ent_string(header + ent_text()).structure), 'xxxx').sole_block()
        assert table(block, '_struct_keywords') == [{'entry_id': 'xxxx', 'text': 'INSULIN, POWDER DIFFRACTION'}]
        assert block.find_value('_entry.id') == 'xxxx'

    def test_water_last(self):
        # A chloride after the water in the file: entities and asyms of polymers, then ligands, then water
        chloride = _atom('HETATM', 4, 'CL', 'CL', 'D', '601', (1.0, 2.0, 3.0), 'CL') + '\n'
        st = read_ent_string(ent_text(extra=chloride)).structure
        block = model_document(Structure(atoms=st)).sole_block()
        assert [(r['id'], r['type']) for r in table(block, '_entity')] == [
            ('1', 'polymer'),
            ('2', 'non-polymer'),
            ('3', 'non-polymer'),
            ('4', 'water'),
        ]
        assert [(r['label_comp_id'], r['label_asym_id'], r['label_entity_id']) for r in table(block, '_atom_site')] == [
            ('GLY', 'A', '1'),
            ('ZN', 'B', '2'),
            ('HOH', 'D', '4'),
            ('CL', 'C', '3'),
        ]

    def test_label_seq_id(self, built):
        # The glycine is residue 1 of its entity's sequence (GLY ALA); the zinc and the water are outside polymers
        rows = table(built['model'].sole_block(), '_atom_site')
        assert [r['label_seq_id'] for r in rows] == ['1', '.', '.']

    def test_single_row_as_pairs(self, built):
        assert built['model'].sole_block().find_pair('_exptl.method') is not None

    def test_method(self, built):
        assert table(built['model'].sole_block(), '_exptl')[0]['method'] == 'POWDER DIFFRACTION'

    def test_experiment(self, built):
        block = built['model'].sole_block()
        assert [(r['id'], r['ambient_temp']) for r in table(block, '_diffrn')] == [('1', '295'), ('3', '293')]
        sources = table(block, '_diffrn_source')
        assert [r['source'] for r in sources] == ['SYNCHROTRON', 'SEALED TUBE']
        assert (sources[0]['pdbx_synchrotron_beamline'], sources[1]['target']) == ('ID31', 'Cu')
        radiation = table(block, '_diffrn_radiation')
        assert [(r['wavelength_id'], r['probe']) for r in radiation] == [('1', 'x-ray'), ('2', 'x-ray')]

    def test_wavelengths_numbered_through(self, built):
        # _diffrn_radiation_wavelength is keyed by its id alone: histogram 3's Kα1/Kα2 are 2 and 3
        rows = table(built['model'].sole_block(), '_diffrn_radiation_wavelength')
        assert [(r['id'], r['wavelength'], r['wt']) for r in rows] == [
            ('1', '0.8', '1'),
            ('2', '1.540593', '1'),
            ('3', '1.544427', '0.5'),
        ]

    def test_refine_per_dataset(self, built):
        assert target().metadata.refine_rows == 'per_dataset'
        rows = table(built['model'].sole_block(), '_refine')
        assert [(r['pdbx_diffrn_id'], r['pdbx_refine_id']) for r in rows] == [
            ('1', 'POWDER DIFFRACTION'),
            ('3', 'POWDER DIFFRACTION'),
        ]
        assert rows[0]['ls_R_Fsqd_factor_obs'] == '0.4169'
        assert rows[0]['ls_number_parameters'] == '124'
        # Histogram 3's from the listing, as the pdCIF doesn't count them
        assert (rows[0]['ls_number_reflns_obs'], rows[1]['ls_number_reflns_obs']) == ('3', '1200')

    def test_refine_items(self, built):
        # The items of a powder entry, grouped: the identifiers, then the ls_ items, then the pdbx_pd_ items
        tags = [t.removeprefix('_refine.') for t in built['model'].sole_block().find_mmcif_category('_refine.').tags]
        assert tags == list(_REFINE_ITEMS)
        groups = ['pd' if t.startswith('pdbx_pd_') else 'ls' if t.startswith('ls_') else 'id' for t in tags]
        assert groups == sorted(groups, key=['id', 'ls', 'pd'].index)

    def test_refine_per_dataset_values(self, built):
        first, second = table(built['model'].sole_block(), '_refine')
        # The whole refinement's: the same in every row
        for row in (first, second):
            assert (row['ls_goodness_of_fit_all'], row['ls_wR_factor_all']) == ('2.118', '0.0698')
            assert (row['ls_number_parameters'], row['ls_number_restraints']) == ('124', '1956')
            assert row['pdbx_pd_number_of_powder_patterns'] == '2'
            assert (row['pdbx_ls_cross_valid_method'], row['pdbx_method_to_determine_struct']) == ('NONE', '?')
        # Each histogram's
        assert (first['pdbx_pd_proc_ls_prof_R_factor'], first['pdbx_pd_proc_ls_prof_wR_factor']) == ('0.0768', '0.1105')
        assert first['pdbx_pd_Fsqrd_R_factor'] == first['ls_R_Fsqd_factor_obs'] == '0.4169'
        assert (first['ls_d_res_high'], first['ls_d_res_low']) == ('27.88', '55.76')
        assert (first['pdbx_pd_meas_number_of_points'], first['pdbx_pd_number_of_points']) == ('5', '7875')
        # (110) and (200) measured of (110), (200), (211) and (220); histogram 3 has (110) only, at both wavelengths
        assert (first['ls_percent_reflns_obs'], second['ls_percent_reflns_obs']) == ('50', '100')

    def test_refine_metadata(self, tmp_path, bundle):
        out = tmp_path / 'out'
        out.mkdir()
        target(method_to_determine_struct='MOLECULAR REPLACEMENT', cross_valid_method='THROUGHOUT').build(bundle, out)
        row = table(gemmi.cif.read(str(out / 'model.cif')).sole_block(), '_refine')[0]
        assert row['pdbx_method_to_determine_struct'] == 'MOLECULAR REPLACEMENT'
        assert row['pdbx_ls_cross_valid_method'] == 'THROUGHOUT'

    def test_refine_overall(self, tmp_path, bundle):
        out = tmp_path / 'overall'
        out.mkdir()
        target(refine_rows='overall').build(bundle, out)
        rows = table(gemmi.cif.read(str(out / 'model.cif')).sole_block(), '_refine')
        assert len(rows) == 1 and rows[0]['ls_number_reflns_obs'] == '1203'
        (row,) = rows
        assert 'pdbx_diffrn_id' not in row
        # The overall profile R factors; the points summed, the d range over all the histograms
        assert (row['pdbx_pd_proc_ls_prof_R_factor'], row['pdbx_pd_proc_ls_prof_wR_factor']) == ('0.0417', '0.0698')
        assert (row['pdbx_pd_meas_number_of_points'], row['ls_d_res_high']) == ('9', '27.88')
        # No overall R(F²) in the files: neither item
        assert 'pdbx_pd_Fsqrd_R_factor' not in row and 'ls_R_Fsqd_factor_obs' not in row

    def test_refine_rows_old_name(self):
        with pytest.raises(OptionsValidationError):
            target(refine_rows='per_histogram')

    def test_restraints(self, built):
        rows = table(built['model'].sole_block(), '_refine_ls_restr')
        # The PDB file's rows only, with their types mapped
        assert [(r['type'], r['dev_ideal'], r['number']) for r in rows] == [
            ('bond_d', '0.014', '506'),
            ('angle_d', '1.07', '702'),
        ]

    def test_remark(self, built):
        # REMARK 250 of the PDB file, as PDB records behind the text field's `;`
        (row,) = table(built['model'].sole_block(), '_pdbx_database_remark')
        assert row['id'] == '1'
        lines = row['text'].split('\n')
        assert lines[1] == '   ' + 'REMARK 250 REFINEMENT.'.ljust(80)
        assert lines[0] == '  ' + 'REMARK 250'.ljust(80)
        assert len(lines) == 6  # the six REMARK 250 records of the synthetic PDB file

    def test_remark_in_file(self, tmp_path, bundle):
        out = tmp_path / 'out'
        out.mkdir()
        target().build(bundle, out)
        text = (out / 'model.cif').read_text(encoding='utf-8')
        assert '\n;  REMARK 250' in text and '\n   REMARK 250   PROGRAM     : GSAS' in text

    def test_no_remark(self, tmp_path, bundle):
        bundle['refinement'] = bundle['refinement'].model_copy(update={'remark': ()})
        out = tmp_path / 'out'
        out.mkdir()
        target().build(bundle, out)
        assert '_pdbx_database_remark' not in (out / 'model.cif').read_text(encoding='utf-8')

    def test_software(self, built):
        rows = table(built['model'].sole_block(), '_software')
        assert [(r['name'], r['classification'], r['pdbx_ordinal']) for r in rows] == [('GSAS', 'refinement', '1')]


class TestEntryId:
    def test_default(self, built):
        assert target().metadata.entry_id == 'xxxx'
        assert built['model'].sole_block().name == 'xxxx'

    def test_given(self, tmp_path, bundle):
        # The data blocks, every entry_id item and the zip are named after it
        out = tmp_path / 'out'
        out.mkdir()
        t = target(entry_id='9abc')
        artifacts = t.build(bundle, out)
        model = gemmi.cif.read(str(out / 'model.cif')).sole_block()
        assert model.name == '9abc'
        assert {table(model, c)[0]['entry_id'] for c in ('_exptl', '_refine', '_cell')} == {'9abc'}
        sf = gemmi.cif.read(str(out / 'sf.cif'))
        assert [b.name for b in sf] == ['r9abc_h1sf', 'r9abc_h3sf']
        assert {table(b, '_entry')[0]['id'] for b in sf} == {'9abc'}
        assert t.bundle(artifacts, out).path.name == '9abc_pdb_mx.zip'

    @pytest.mark.parametrize('value', ['', '9 abc', 'data_9abc#'])
    def test_not_a_block_name(self, value):
        with pytest.raises(OptionsValidationError):
            target(entry_id=value)


class TestStructureFactors:
    def test_blocks(self, built):
        # Named by GSAS's numbers for the histograms
        assert [b.name for b in built['structure_factors']] == ['rxxxx_h1sf', 'rxxxx_h3sf']

    def test_reflections(self, built):
        lab = built['structure_factors'][1]
        rows = table(lab, '_refln')
        assert [(r['index_h'], r['index_k'], r['index_l'], r['wavelength_id']) for r in rows] == [
            ('1', '1', '0', '2'),
            ('1', '1', '0', '3'),
        ]
        assert {'F_squared_meas', 'F_squared_sigma', 'F_squared_calc', 'phase_calc', 'd_spacing'} <= set(rows[0])

    def test_unobserved(self, built):
        # Histogram 1's third reflection has no F² measured
        rows = table(built['structure_factors'][0], '_refln')
        assert [(r['status'], r['F_squared_meas']) for r in rows][2] == ('x', '?')

    def test_profile(self, built, bundle):
        # Histogram 1's grid was corrected for the zero shift: both, the measured one as measured
        rows = table(built['structure_factors'][0], '_pdbx_powder_data')
        profile = bundle['datasets']['1'].profile
        assert len(rows) == 5
        assert rows[0]['pd_meas_2theta_scan'] == f'{profile.two_theta_meas[0]:.5f}'
        assert rows[0]['pd_proc_2theta_corrected'] == '1.00200'

    def test_intensity_su(self, built, bundle):
        # Histogram 3 is counts without s.u.s: √counts
        for i, key in enumerate(('1', '3')):
            rows = table(built['structure_factors'][i], '_pdbx_powder_data')
            su = bundle['datasets'][key].profile.intensity_meas_su
            assert [float(r['pd_meas_intensity_esd']) for r in rows] == pytest.approx(su.tolist(), rel=1e-9)

    def test_profile_measured_only(self, built):
        rows = table(built['structure_factors'][1], '_pdbx_powder_data')
        assert 'pd_meas_2theta_scan' in rows[0] and 'pd_proc_2theta_corrected' not in rows[0]

    def test_dictionary_only(self, tmp_path, bundle):
        # The default: no categories that OneDep would refuse
        out = tmp_path / 'strict'
        out.mkdir()
        target().build(bundle, out)
        for block in gemmi.cif.read(str(out / 'sf.cif')):
            assert block.find_mmcif_category('_pdbx_powder_data.').width() == 0
            assert len(block.find_mmcif_category('_refln.')) > 0

    @pytest.mark.parametrize('strained, a3', [(True, STRAINED_A), (False, CELL)], ids=['own', 'model'])
    def test_strained_cells(self, tmp_path, strained, a3):
        # Histogram 3 is strained: its block has its own cell, or the model's with strained_cells = false
        bundle = GSASSource(GSASSource.Options(sigma='sqrt')).read(strained_inputs(tmp_path))
        out = tmp_path / 'out'
        out.mkdir()
        target(strained_cells=strained).build(bundle, out)
        first, third = (float(table(b, '_cell')[0]['length_a']) for b in gemmi.cif.read(str(out / 'sf.cif')))
        assert (first, third) == (pytest.approx(CELL, abs=1e-3), pytest.approx(a3, abs=1e-3))

    @pytest.mark.parametrize('strained', [True, False], ids=['own', 'model'])
    def test_strained_d_spacings(self, tmp_path, strained):
        # Histogram 3's d spacings are those of the cell its block has, with the pdCIF's decimals
        bundle = GSASSource(GSASSource.Options(sigma='sqrt')).read(strained_inputs(tmp_path))
        out = tmp_path / 'out'
        out.mkdir()
        target(strained_cells=strained).build(bundle, out)
        block = gemmi.cif.read(str(out / 'sf.cif'))[1]
        a = float(table(block, '_cell')[0]['length_a'])
        assert [r['d_spacing'] for r in table(block, '_refln')] == [f'{a / math.sqrt(2):.2f}'] * 2

    @pytest.mark.parametrize('strained, esd', [(True, '0.0043'), (False, '0.00007')], ids=['own', 'model'])
    def test_cell_esds(self, tmp_path, strained, esd):
        # Histogram 3's cell s.u. as propagated from its strain, or the model's with strained_cells = false
        bundle = GSASSource(GSASSource.Options(sigma='sqrt')).read(strained_inputs(tmp_path))
        out = tmp_path / 'out'
        out.mkdir()
        target(strained_cells=strained).build(bundle, out)
        cell = table(gemmi.cif.read(str(out / 'sf.cif'))[1], '_cell')[0]
        assert (cell['length_a_esd'], cell['length_c_esd']) == (esd, esd)
        assert 'angle_alpha_esd' not in cell

    def test_parents_of_refln(self, built):
        # _refln.crystal_id and scale_group_code point at rows of the block
        for block, key in zip(built['structure_factors'], ('1', '3'), strict=True):
            assert table(block, '_exptl_crystal')[0]['id'] == key
            assert table(block, '_reflns_scale')[0]['group_code'] == '1'
            assert {r['crystal_id'] for r in table(block, '_refln')} == {key}

    def test_symmetry(self, built):
        assert table(built['structure_factors'][0], '_symmetry')[0]['space_group_name_H-M'] == 'I 21 3'


class TestCellItems:
    def test_items(self):
        # Each parameter and the volume followed by its esd, to two significant digits; none for the fixed angles
        cell = gemmi.UnitCell(78.967412, 78.967412, 90.5, 90, 90, 120)
        items = cell_items(cell, (0.00431, 0.00431, 0.12, None, None, None), 72.3)
        assert items == {
            'length_a': '78.9674',
            'length_a_esd': '0.0043',
            'length_b': '78.9674',
            'length_b_esd': '0.0043',
            'length_c': '90.5',
            'length_c_esd': '0.12',
            'angle_alpha': '90',
            'angle_beta': '90',
            'angle_gamma': '120',
            'volume': f'{round(cell.volume):.0f}',
            'volume_esd': '72',
        }

    def test_as_read(self):
        # An s.u. of one digit keeps the value's digits
        assert (
            cell_items(gemmi.UnitCell(78.86015, 78.86015, 78.86015, 90, 90, 90), (7e-5,) * 3 + (None,) * 3)['length_a']
            == '78.86015'
        )

    def test_without_su(self):
        items = cell_items(gemmi.UnitCell(10, 20, 30, 90, 100, 90))
        assert items == {
            'length_a': '10',
            'length_b': '20',
            'length_c': '30',
            'angle_alpha': '90',
            'angle_beta': '100',
            'angle_gamma': '90',
            # Without an esd, to one decimal
            'volume': f'{round(gemmi.UnitCell(10, 20, 30, 90, 100, 90).volume, 1)}',
        }


class TestBundle:
    def test_zip(self, tmp_path, bundle):
        out = tmp_path / 'out'
        out.mkdir()
        t = target()
        package = t.bundle(t.build(bundle, out), out)
        with zipfile.ZipFile(package.path) as z:
            assert sorted(z.namelist()) == ['model.cif', 'sf.cif']


class TestWorkflow:
    def test_init_check_build(self, tmp_path):
        inputs = write_inputs(tmp_path)
        registry = Registry(sources={'gsas': GSASSource}, targets={'pdb.mx': PDBMXTarget})
        dep = init(tmp_path / 'dep', target='pdb.mx', source='gsas', files=list(inputs.values()), registry=registry)

        # init made a table per histogram, with the hints; nothing in them is needed, so check passes as it is
        doc = tomlkit.parse(dep.toml_path.read_text(encoding='utf-8'))
        assert set(doc['target']['datasets']) == {'1', '3'}  # pyright: ignore[reportIndexIssue,reportArgumentType]
        assert doc['target']['datasets']['3']['target'] == 'Cu'  # pyright: ignore[reportIndexIssue]
        report = check(dep, registry=registry)
        assert not report.failed(), report.to_text()

        # The user fills in the rest
        for key, values in DATASETS.items():
            for name, value in values.items():
                doc['target']['datasets'][key][name] = value  # pyright: ignore[reportIndexIssue]
        dep.toml_path.write_text(tomlkit.dumps(doc), encoding='utf-8')
        report = build(dep, registry=registry)
        assert not report.failed(), report.to_text()
        assert {p.name for p in dep.out_dir.iterdir()} == {'model.cif', 'sf.cif'}

    def test_tables_without_hints(self, tmp_path, monkeypatch):
        # A table for every histogram the source read, not only for those it has hints for
        monkeypatch.setattr(GSASSource, 'hints', lambda self, bundle: {})
        inputs = write_inputs(tmp_path)
        registry = Registry(sources={'gsas': GSASSource}, targets={'pdb.mx': PDBMXTarget})
        dep = init(tmp_path / 'dep', target='pdb.mx', source='gsas', files=list(inputs.values()), registry=registry)
        text = dep.toml_path.read_text(encoding='utf-8')
        assert '[target.datasets.1]' in text and '[target.datasets.3]' in text
        report = check(dep, registry=registry)
        assert not report.failed(), report.to_text()
        assert 'metadata.unknown_key' not in report.to_text()

    def test_registered(self):
        assert Registry.from_entry_points().target('pdb.mx') is PDBMXTarget


class TestCifValue:
    @pytest.mark.parametrize(
        'value, text',
        [
            (1772725.5, '1772725.5'),
            (234888.83, '234888.83'),
            (39.43008, '39.43008'),
            (-180.0, '-180'),
            (12345678.91, '12345678.91'),
            (1.2e-7, '0.00000012'),
            (np.sqrt(178704.02), '422.7339825'),
            (np.float32(0.1), '0.1'),
            (float('nan'), None),
            (np.float64('nan'), None),
            (None, None),
            (124, '124'),
        ],
    )
    def test_numbers(self, value, text):
        assert cif_value(value) == text


class TestLargeValues:
    def test_reflections(self, tmp_path):
        # F² as GSAS writes them for a protein: no rounding to 6 digits, no exponents
        hist1 = HIST1.replace(
            '1  1  0  o  100.5  .  98.2  0.0  55.76', '1  1  0  o  1772725.5  .  1283697.3  -90.00  24.93777'
        )
        inputs = write_inputs(tmp_path, pdcif=pdcif_text(PUBL, OVERALL, PHASE, hist1, HIST2))
        out = tmp_path / 'out'
        out.mkdir()
        target().build(GSASSource(GSASSource.Options(sigma='sqrt')).read(inputs), out)
        row = table(gemmi.cif.read(str(out / 'sf.cif'))[0], '_refln')[0]
        assert (row['F_squared_meas'], row['F_squared_calc']) == ('1772725.5', '1283697.3')
        assert (row['phase_calc'], row['d_spacing']) == ('-90', '24.93777')
        # σ = √F², estimated: to the 8 significant digits of its F²
        assert row['F_squared_sigma'] == '1331.4374'
        assert float(row['F_squared_sigma']) == pytest.approx(np.sqrt(1772725.5), rel=1e-7)

    def test_sigma_digits_follow_f2(self, built):
        # 100.5 and 40.25: 4 significant digits each
        rows = table(built['structure_factors'][0], '_refln')
        assert [r['F_squared_sigma'] for r in rows[:2]] == [cif_value(np.sqrt(100.5), 4), cif_value(np.sqrt(40.25), 4)]
        assert [r['F_squared_sigma'] for r in rows[:2]] == ['10.02', '6.344']


class TestSignificantDigits:
    @pytest.mark.parametrize(
        'text, digits', [('234888.83', 8), ('1772725.5', 8), ('-0.0125', 3), ('100.5', 4), ('180', 3), ('0', 1)]
    )
    def test_digits(self, text, digits):
        assert significant_digits(text) == digits


class TestValidators:
    def test_dictionary(self):
        (validator,) = target().validators()
        assert isinstance(validator, DDL2Validator)
        assert validator.resources == (PDBX_DICTIONARY,) and validator.deposition_checks
        assert validator.extra_categories == set()

    def test_profiles_on_request(self):
        (validator,) = target(dictionary_only=False).validators()
        assert isinstance(validator, DDL2Validator) and validator.extra_categories == {'_pdbx_powder_data'}

    @pytest.mark.parametrize(
        'code, where',
        [
            ('ddl2.duplicate_key', 'model.cif:_refine'),
            ('ddl2.duplicate_key', 'sf.cif:_refln'),
        ],
    )
    def test_default_waivers(self, code, where):
        report = Report(
            [Finding(Severity.WARNING, code, 'expected', where=where)], default_waivers=list(target().default_waivers())
        )
        assert report.unwaived == []

    @pytest.mark.parametrize(
        'code, where',
        [
            # A duplicated key elsewhere
            ('ddl2.duplicate_key', 'model.cif:_entity'),
            # The validator leaves out the atoms that need no parent: any missing parent left is a real one
            ('ddl2.missing_parent', 'model.cif:_atom_site'),
        ],
    )
    def test_not_waived(self, code, where):
        finding = Finding(Severity.WARNING, code, 'x', where=where)
        assert Report([finding], default_waivers=list(target().default_waivers())).unwaived == [finding]


@pytest.fixture(scope='session')
def dictionary_cache(tmp_path_factory):
    """A cache of its own for the tests that download the dictionary, so that they download it once."""
    return tmp_path_factory.mktemp('dictionary')


@pytest.mark.requires_network
class TestDictionary:
    def test_validate(self, tmp_path, monkeypatch, dictionary_cache):
        # The synthetic refinement, end to end against the current PDBx dictionary: only OneDep's lists and ranges
        # are left, which ID31 and a three-reflection refinement don't fit
        monkeypatch.setattr(workflow, 'fetch', lambda r: fetch(r, cache=dictionary_cache))
        inputs = write_inputs(tmp_path)
        registry = Registry(sources={'gsas': GSASSource}, targets={'pdb.mx': PDBMXTarget})
        dep = init(tmp_path / 'dep', target='pdb.mx', source='gsas', files=list(inputs.values()), registry=registry)
        doc = tomlkit.parse(dep.toml_path.read_text(encoding='utf-8'))
        for key, values in DATASETS.items():
            for name, value in values.items():
                doc['target']['datasets'][key][name] = value  # pyright: ignore[reportIndexIssue]
        dep.toml_path.write_text(tomlkit.dumps(doc), encoding='utf-8')
        build(dep, registry=registry)

        report = workflow.validate(dep, registry=registry)
        assert not report.failed(), report.to_text()
        (schema,) = [f for f in report.findings if f.code == 'deposition.schema']
        assert schema.message.startswith('PDBx/mmCIF dictionary mmcif_pdbx_v50 5.')
        assert {f.code for f in report.unwaived if f.severity is Severity.WARNING} <= {
            'ddl2.deposition_vocabulary',
            'ddl2.deposition_range',
        }

    def test_reachable(self, tmp_path):
        # The start of the dictionary at its URL: a DDL2 dictionary with a version, without downloading all ~6 MB
        import requests

        with requests.get(PDBX_DICTIONARY.url, timeout=(10, 60), stream=True) as response:
            assert response.status_code == 200, f'{PDBX_DICTIONARY.url}: HTTP {response.status_code}'
            head = next(response.iter_content(chunk_size=64 * 1024))
        start = tmp_path / 'head.dic'
        start.write_bytes(head)
        assert b'_dictionary.title' in head and b'mmcif_pdbx' in head
        version = cif_dictionary_version(start)
        assert version is not None and re.fullmatch(r'\d+\.\d+', version), version


class TestRemarkText:
    def test_records(self):
        assert remark_text(250, ['', ' REFINEMENT.']).split('\n') == [
            '  ' + 'REMARK 250'.ljust(80),
            '   ' + 'REMARK 250 REFINEMENT.'.ljust(80),
        ]

    def test_number(self):
        assert remark_text(3, ['  PROGRAM']).strip() == 'REMARK   3  PROGRAM'


class TestAsymId:
    @pytest.mark.parametrize('n, letters', [(0, 'A'), (25, 'Z'), (26, 'AA'), (27, 'AB'), (701, 'ZZ'), (702, 'AAA')])
    def test_letters(self, n, letters):
        assert _asym_id(n) == letters


class TestLayout:
    def test_pdb_style(self, tmp_path, bundle):
        out = tmp_path / 'out'
        out.mkdir()
        target().build(bundle, out)
        for name in ('model.cif', 'sf.cif'):
            # LF line ends on every platform: a CR would end up inside multi-line values
            assert b'\r' not in (out / name).read_bytes(), name
            lines = (out / name).read_text(encoding='utf-8').splitlines()
            # A # line before each category after the first, and never two in a row (no empty categories)
            assert lines.count('#') >= 5
            assert not any(a == b == '#' for a, b in zip(lines, lines[1:])), name
        model = (out / 'model.cif').read_text(encoding='utf-8').splitlines()
        # Pair values in one column
        method = next(line for line in model if line.startswith('_exptl.method'))
        assert method.index("'POWDER") == 41
        # Loop columns aligned: the wavelengths line up
        rows = [line for line in model if line.startswith(('1 0.8 ', '2 1.54', '3 1.54'))]
        starts = {tuple(m.start() for m in re.finditer(r'\S+', line)) for line in rows}
        assert len(rows) == 3 and len(starts) == 1
