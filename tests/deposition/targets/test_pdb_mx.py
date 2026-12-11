import re
import zipfile
from typing import Any, ClassVar

import gemmi
import pytest
import tomlkit

from tests.deposition.models.test_powder import dataset as powder_dataset
from tests.deposition.sources.test_gsas import write_inputs
from xtl.deposition.core.findings import Severity
from xtl.deposition.core.registry import Registry
from xtl.deposition.core.workflow import build, check, init
from xtl.deposition.models.diffraction import DiffractionSetBase
from xtl.deposition.sources.gsas import GSASSource
from xtl.deposition.targets.pdb.base import _asym_id
from xtl.deposition.targets.pdb.mx import PDBMXTarget

# What the files don't say about the synthetic refinement: a synchrotron histogram and a lab one
DATASETS = {
    '1': {
        'source_class': 'SYNCHROTRON',
        'type': 'ESRF BEAMLINE ID31',
        'synchrotron_site': 'ESRF',
        'synchrotron_beamline': 'ID31',
        'ambient_temp': 295.0,
    },
    '2': {'source_class': 'SEALED TUBE', 'type': 'PANALYTICAL EMPYREAN', 'target': 'Cu', 'ambient_temp': 293.0},
}


@pytest.fixture
def bundle(tmp_path):
    source = GSASSource(GSASSource.Options())
    return source.read(write_inputs(tmp_path))


def target(**fields: Any) -> PDBMXTarget:
    return PDBMXTarget(PDBMXTarget.Metadata.from_dict({'datasets': DATASETS} | fields))


@pytest.fixture
def built(tmp_path, bundle) -> dict[str, gemmi.cif.Document]:
    out = tmp_path / 'out'
    out.mkdir()
    artifacts = target().build(bundle, out)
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
        findings = target(datasets={'1': DATASETS['1']}).check(bundle)
        assert [(f.code, f.where) for f in findings] == [('pdb.mx.no_dataset_metadata', 'target.datasets.2')]
        assert findings[0].severity is Severity.ERROR

    def test_synchrotron(self, bundle):
        synchrotron = {k: v for k, v in DATASETS['1'].items() if k != 'synchrotron_site'}
        findings = target(datasets={'1': synchrotron, '2': DATASETS['2']}).check(bundle)
        assert [(f.code, f.where) for f in findings] == [('pdb.mx.synchrotron', 'target.datasets.1.synchrotron_site')]

    def test_unsupported_kind(self, bundle):
        class Serial(DiffractionSetBase):
            kind: ClassVar[str] = 'serial'

        ds = powder_dataset()
        bundle['datasets']['2'] = Serial(id='2', source=ds.source, reflections=ds.reflections)
        findings = target().check(bundle)
        assert [(f.code, f.where) for f in findings] == [('pdb.mx.unsupported_kind', 'datasets.2')]


class TestModel:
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

    def test_single_row_as_pairs(self, built):
        assert built['model'].sole_block().find_pair('_exptl.method') is not None

    def test_method(self, built):
        assert table(built['model'].sole_block(), '_exptl')[0]['method'] == 'POWDER DIFFRACTION'

    def test_experiment(self, built):
        block = built['model'].sole_block()
        assert [(r['id'], r['ambient_temp']) for r in table(block, '_diffrn')] == [('1', '295'), ('2', '293')]
        sources = table(block, '_diffrn_source')
        assert [r['source'] for r in sources] == ['SYNCHROTRON', 'SEALED TUBE']
        assert (sources[0]['pdbx_synchrotron_beamline'], sources[1]['target']) == ('ID31', 'Cu')
        radiation = table(block, '_diffrn_radiation')
        assert [(r['wavelength_id'], r['probe']) for r in radiation] == [('1', 'x-ray'), ('2', 'x-ray')]

    def test_wavelengths_numbered_through(self, built):
        # _diffrn_radiation_wavelength is keyed by its id alone: histogram 2's Kα1/Kα2 are 2 and 3
        rows = table(built['model'].sole_block(), '_diffrn_radiation_wavelength')
        assert [(r['id'], r['wavelength'], r['wt']) for r in rows] == [
            ('1', '0.8', '1'),
            ('2', '1.54059', '1'),
            ('3', '1.54443', '0.5'),
        ]

    def test_refine_per_histogram(self, built):
        rows = table(built['model'].sole_block(), '_refine')
        assert [(r['pdbx_diffrn_id'], r['pdbx_refine_id']) for r in rows] == [
            ('1', 'POWDER DIFFRACTION'),
            ('2', 'POWDER DIFFRACTION'),
        ]
        assert rows[0]['ls_R_Fsqd_factor_obs'] == '0.4169'
        assert rows[0]['ls_number_parameters'] == '124'
        assert (rows[0]['ls_number_reflns_obs'], rows[1]['ls_number_reflns_obs']) == ('3', '2')

    def test_refine_overall(self, tmp_path, bundle):
        out = tmp_path / 'overall'
        out.mkdir()
        target(refine_rows='overall').build(bundle, out)
        rows = table(gemmi.cif.read(str(out / 'model.cif')).sole_block(), '_refine')
        assert len(rows) == 1 and rows[0]['ls_number_reflns_obs'] == '5'

    def test_restraints(self, built):
        rows = table(built['model'].sole_block(), '_refine_ls_restr')
        # The PDB file's rows only, with their types mapped
        assert [(r['type'], r['dev_ideal'], r['number']) for r in rows] == [
            ('bond_d', '0.014', '506'),
            ('angle_d', '1.07', '702'),
        ]

    def test_software(self, built):
        rows = table(built['model'].sole_block(), '_software')
        assert [(r['name'], r['classification'], r['pdbx_ordinal']) for r in rows] == [('GSAS', 'refinement', '1')]


class TestStructureFactors:
    def test_blocks(self, built):
        assert [b.name for b in built['structure_factors']] == ['rxxxx_h1sf', 'rxxxx_h2sf']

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

    def test_profile_measured_only(self, built):
        rows = table(built['structure_factors'][1], '_pdbx_powder_data')
        assert 'pd_meas_2theta_scan' in rows[0] and 'pd_proc_2theta_corrected' not in rows[0]

    def test_dictionary_only(self, tmp_path, bundle):
        out = tmp_path / 'strict'
        out.mkdir()
        target(dictionary_only=True).build(bundle, out)
        for block in gemmi.cif.read(str(out / 'sf.cif')):
            assert block.find_mmcif_category('_pdbx_powder_data.').width() == 0
            assert len(block.find_mmcif_category('_refln.')) > 0

    def test_symmetry(self, built):
        assert table(built['structure_factors'][0], '_symmetry')[0]['space_group_name_H-M'] == 'I 21 3'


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

        # init made a table per histogram from the hints; the user fills in the rest
        doc = tomlkit.parse(dep.toml_path.read_text(encoding='utf-8'))
        assert set(doc['target']['datasets']) == {'1', '2'}  # pyright: ignore[reportIndexIssue,reportArgumentType]
        assert doc['target']['datasets']['2']['target'] == 'Cu'  # pyright: ignore[reportIndexIssue]
        assert check(dep, registry=registry).failed()

        for key, values in DATASETS.items():
            for name, value in values.items():
                doc['target']['datasets'][key][name] = value  # pyright: ignore[reportIndexIssue]
        dep.toml_path.write_text(tomlkit.dumps(doc), encoding='utf-8')
        report = build(dep, registry=registry)
        assert not report.failed(), report.to_text()
        assert {p.name for p in dep.out_dir.iterdir()} == {'model.cif', 'sf.cif'}

    def test_registered(self):
        assert Registry.from_entry_points().target('pdb.mx') is PDBMXTarget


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
