"""
The ``pdb.mx`` target: a crystallographic entry for the PDB, as a PDBx/mmCIF model file (``model.cif``) and a
structure-factor file (``sf.cif``) with a data block per dataset.

Powder datasets so far: each is a specimen with its own source, written as a row of ``_exptl_crystal``, ``_diffrn``,
``_diffrn_source`` and ``_diffrn_radiation``, and by default a row of ``_refine``, as in the wwPDB powder template. A
dataset's reflections and profile go to its block of the structure-factor file; the profile in ``_pdbx_powder_data``,
which the PDBx dictionary doesn't define (``dictionary_only`` leaves it out). Each block has its dataset's own cell,
which may differ from the model's, e.g. by thermal expansion (``strained_cells = false`` gives every block the
model's).

Values from the files win; ``[target]`` holds what they can't give, by dataset: the source and the temperature, all
optional, for OneDep to ask what's left empty.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

import gemmi
import numpy as np

from xtl.deposition.core.artifacts import Artifact
from xtl.deposition.core.findings import Finding, Severity, Waiver
from xtl.deposition.core.metadata import MetadataOption
from xtl.deposition.core.protocols import Bundle, Validator
from xtl.deposition.core.tables import TargetMetadata
from xtl.deposition.models.diffraction import CellSU, DiffractionSet, RadiationSource, Reflections, SourceClass
from xtl.deposition.models.powder import PowderDiffractionSet, PowderFit, PowderProfile
from xtl.deposition.models.refinement import Refinement
from xtl.deposition.models.structure import Structure
from xtl.deposition.targets.pdb.base import (
    ENTRY_ID,
    PDBX_DICTIONARY,
    bundle_zip,
    cell_items,
    cif_value,
    items_by_category,
    model_document,
    percent_observed,
    remark_text,
    set_rows,
    significant_digits,
    software_rows,
    write_cif,
)
from xtl.deposition.validators.ddl2 import DDL2Validator
from xtl_core.options import Option, Options

__all__ = ['PDBMXTarget']

NON_DICTIONARY_CATEGORIES = ('_pdbx_powder_data',)
"""Categories it writes that the PDBx dictionary doesn't define, unless ``dictionary_only``"""

_ORIGIN = 'target:pdb.mx'

POWDER_METHOD = 'POWDER DIFFRACTION'
"""``_exptl.method`` and ``_refine.pdbx_refine_id`` of powder datasets"""

DEFAULT_RESTRAINT_TYPES = {
    'INTERATOMIC DISTANCES': 'bond_d',
    'BOND ANGLES': 'angle_d',
    'CHIRAL VOLUMES': 'chiral',
    'TORSION ANGLE RESTRAINTS': 'singtor',
    'DISTANCES FROM RESTRAINT PLANES': 'planar_d',
    'TORSION PSEUDOPOTENTIAL RESTRAINTS': 'multtor',
    'ANTI-BUMPING DISTANCE RESTRAINTS': 'nbd',
    'HYDROGEN BOND DISTANCE RESTRAINTS': 'hydrog_d',
}
"""GSAS's restraint labels, as in the PDB file's REMARK 250, by their ``_refine_ls_restr.type``"""

_REFINE_ITEMS = (
    # Which refinement, of which dataset, and how
    'entry_id',
    'pdbx_refine_id',
    'pdbx_diffrn_id',
    'pdbx_method_to_determine_struct',
    'pdbx_ls_cross_valid_method',
    # The least squares: data, parameters and agreement
    'ls_d_res_high',
    'ls_d_res_low',
    'ls_number_reflns_obs',
    'ls_percent_reflns_obs',
    'ls_number_parameters',
    'ls_number_restraints',
    'ls_goodness_of_fit_all',
    'ls_wR_factor_all',
    'ls_R_Fsqd_factor_obs',
    # The powder patterns: points and profile agreement
    'pdbx_pd_number_of_powder_patterns',
    'pdbx_pd_meas_number_of_points',
    'pdbx_pd_number_of_points',
    'pdbx_pd_proc_ls_prof_R_factor',
    'pdbx_pd_proc_ls_prof_wR_factor',
    'pdbx_pd_Fsqrd_R_factor',
)
"""The items of a powder entry's ``_refine`` rows, in order: grouped as the identifiers, the least-squares items
(``ls_*``) and the powder items (``pdbx_pd_*``)"""

# The fields of the source that [target] fills where the files give none
_SOURCE_FIELDS = ('source_class', 'type', 'synchrotron_site', 'synchrotron_beamline', 'target')


class DatasetMetadata(Options):
    """
    What the files don't say about a dataset: where it was measured, and at what temperature. All optional: what's
    left empty is given in OneDep instead.
    """

    source_class: SourceClass | None = MetadataOption(
        desc='Class of the source: SYNCHROTRON, SEALED TUBE, ROTATING ANODE, …',
        concept='datasets[{key}].source.source_class',
    )
    type: str | None = MetadataOption(
        desc='Make, model or name of the source, e.g. "ESRF BEAMLINE ID31" or "RIGAKU MICROMAX-007"',
        concept='datasets[{key}].source.type',
    )
    synchrotron_site: str | None = MetadataOption(
        desc='Synchrotron site, e.g. "ESRF"; needed for a synchrotron',
        concept='datasets[{key}].source.synchrotron_site',
    )
    synchrotron_beamline: str | None = MetadataOption(
        desc='Synchrotron beamline, e.g. "ID31"; needed for a synchrotron',
        concept='datasets[{key}].source.synchrotron_beamline',
    )
    target: str | None = MetadataOption(
        desc='Anode element of a lab source, e.g. "Cu"', concept='datasets[{key}].source.target'
    )
    ambient_temp: float | None = MetadataOption(
        desc='Temperature during data collection, in K', gt=0, concept='datasets[{key}].ambient_temp'
    )


class PDBMXTarget:
    """A crystallographic PDB entry: a PDBx/mmCIF model file and a structure-factor file, zipped for OneDep."""

    name: ClassVar[str] = 'pdb.mx'
    requires: ClassVar[frozenset[str]] = frozenset({'structure', 'datasets', 'refinement'})

    class Metadata(TargetMetadata):
        entry_id: str = Option(
            default=ENTRY_ID,
            regex=r'^[A-Za-z0-9_-]+$',
            desc='Id of the entry: the data block names and _entry.id of the files; OneDep replaces it with the '
            'real one',
        )
        refine_rows: Literal['per_dataset', 'overall'] = Option(
            default='per_dataset',
            desc='One _refine row per dataset, as the wwPDB powder template has it, or one for the whole refinement',
        )
        cross_valid_method: Literal['NONE', 'FREE R-VALUE', 'THROUGHOUT'] = Option(
            default='NONE', desc='_refine.pdbx_ls_cross_valid_method; NONE, as GSAS keeps no free set'
        )
        method_to_determine_struct: str | None = Option(
            default=None,
            desc='How the structure was solved, _refine.pdbx_method_to_determine_struct, e.g. "MOLECULAR REPLACEMENT"',
        )
        restraint_types: dict[str, str] = Option(
            default=DEFAULT_RESTRAINT_TYPES, desc='The _refine_ls_restr.type of each restraint type of the program'
        )
        datasets: dict[str, DatasetMetadata] = Option(default={}, desc="What the files don't say, by dataset")
        dictionary_only: bool = Option(
            default=True,
            desc="Leave out the categories the PDBx dictionary doesn't define",
        )
        strained_cells: bool = Option(
            default=True,
            desc="Give each dataset's reflections the cell of its own lattice, e.g. strained by thermal expansion, "
            "rather than the model's",
        )

    def __init__(self, metadata: 'PDBMXTarget.Metadata'):
        self.metadata = metadata

    def validators(self) -> Sequence[Validator]:
        """The PDBx/mmCIF dictionary, with OneDep's vocabularies and ranges."""
        extra = () if self.metadata.dictionary_only else NON_DICTIONARY_CATEGORIES
        return [DDL2Validator(PDBX_DICTIONARY, deposition_checks=True, extra_categories=extra)]

    def default_waivers(self) -> Sequence[Waiver]:
        """What the files repeat on purpose."""
        return [
            Waiver(
                code='ddl2.duplicate_key',
                where='model.cif:_refine',
                reason='one _refine row per dataset, as in the wwPDB powder template (refine_rows)',
            ),
            Waiver(
                code='ddl2.duplicate_key',
                where='sf.cif:_refln',
                reason='the reflections of a wavelength doublet, told apart by _refln.wavelength_id',
            ),
            Waiver(
                code='ddl2.missing_parent',
                where='model.cif:_atom_site',
                reason="ions, ligands and waters have no _entity_poly_seq row: their label_seq_id is '.'",
            ),
        ]

    # --- check

    def check(self, bundle: Bundle) -> list[Finding]:
        """Kinds of dataset it can't write, and a synchrotron without its site or beamline."""
        findings = []
        for key, ds in bundle['datasets'].items():
            if not isinstance(ds, PowderDiffractionSet):
                findings.append(
                    _error('pdb.mx.unsupported_kind', f'{ds.kind} data are not supported yet', f'datasets.{key}')
                )
                continue
            source = self._source(key, ds)
            if source.source_class is SourceClass.SYNCHROTRON:
                for name in ('synchrotron_site', 'synchrotron_beamline'):
                    if getattr(source, name) is None:
                        message = f'{name} is empty; OneDep asks for it for a synchrotron source'
                        findings.append(
                            Finding(
                                Severity.INFO,
                                'pdb.mx.synchrotron',
                                message,
                                where=f'target.datasets.{key}.{name}',
                                origin=_ORIGIN,
                            )
                        )
        return findings

    # --- build

    def build(self, bundle: Bundle, out_dir: Path) -> list[Artifact]:
        structure: Structure = bundle['structure']
        datasets: dict[str, DiffractionSet] = bundle['datasets']
        refinement: Refinement = bundle['refinement']
        wavelength_ids = _wavelength_ids(datasets)

        model = model_document(structure, self.metadata.entry_id)
        self._write_experiment(model.sole_block(), datasets, wavelength_ids)
        self._write_refinement(model.sole_block(), datasets, refinement)
        model_path = out_dir / 'model.cif'
        write_cif(model, model_path)

        sf = gemmi.cif.Document()
        for key, ds in datasets.items():
            assert isinstance(ds, PowderDiffractionSet)  # check() refuses the others
            r = ds.reflections
            if self.metadata.strained_cells:
                cell = r.unit_cell, r.unit_cell_su, r.unit_cell_volume_su
            else:
                cell = structure.unit_cell, structure.unit_cell_su, structure.unit_cell_volume_su
            self._write_structure_factors(
                sf.add_new_block(f'r{self.metadata.entry_id}_h{key}sf'), key, ds, cell, wavelength_ids
            )
        sf_path = out_dir / 'sf.cif'
        write_cif(sf, sf_path)
        return [Artifact.from_file(model_path, 'model'), Artifact.from_file(sf_path, 'structure_factors')]

    def _source(self, key: str, ds: DiffractionSet) -> RadiationSource:
        """The dataset's source, its empty fields filled from ``[target]``."""
        meta = self.metadata.datasets.get(key)
        if meta is None:
            return ds.source
        update = {
            name: getattr(meta, name)
            for name in _SOURCE_FIELDS
            if getattr(ds.source, name) is None and getattr(meta, name) is not None
        }
        if isinstance(update.get('source_class'), str):
            update['source_class'] = SourceClass(update['source_class'])
        return ds.source.model_copy(update=update)

    def _ambient_temp(self, key: str, ds: DiffractionSet) -> float | None:
        meta = self.metadata.datasets.get(key)
        return ds.ambient_temp if ds.ambient_temp is not None else (meta.ambient_temp if meta else None)

    def _write_experiment(
        self, block: gemmi.cif.Block, datasets: dict[str, DiffractionSet], wavelength_ids: dict[tuple[str, str], str]
    ) -> None:
        entry_id = self.metadata.entry_id
        set_rows(block, '_exptl', [{'entry_id': entry_id, 'method': POWDER_METHOD, 'crystals_number': len(datasets)}])
        set_rows(block, '_exptl_crystal', [{'id': key} for key in datasets])
        set_rows(
            block,
            '_diffrn',
            [
                {'id': key, 'crystal_id': key, 'ambient_temp': self._ambient_temp(key, ds)}
                for key, ds in datasets.items()
            ],
        )
        sources, radiations, wavelengths = [], [], []
        for key, ds in datasets.items():
            source = self._source(key, ds)
            items = items_by_category(source)
            sources.append(
                {
                    'diffrn_id': key,
                    **items.get('_diffrn_source', {}),
                    'pdbx_wavelength_list': ', '.join(_text(w.value) for w in source.wavelengths),
                }
            )
            radiations.append(
                {
                    'diffrn_id': key,
                    'wavelength_id': wavelength_ids[key, source.primary.id],
                    'pdbx_diffrn_protocol': 'SINGLE WAVELENGTH',
                    **items.get('_diffrn_radiation', {}),
                }
            )
            wavelengths += [
                {**items_by_category(w)['_diffrn_radiation_wavelength'], 'id': wavelength_ids[key, w.id]}
                for w in source.wavelengths
            ]
        set_rows(block, '_diffrn_source', sources)
        set_rows(block, '_diffrn_radiation', radiations)
        set_rows(block, '_diffrn_radiation_wavelength', wavelengths)

    def _write_refinement(
        self, block: gemmi.cif.Block, datasets: dict[str, DiffractionSet], refinement: Refinement
    ) -> None:
        if self.metadata.refine_rows == 'per_dataset':
            rows = [
                self._refine_row(key, refinement.datasets.get(key), [ds], refinement, len(datasets))
                for key, ds in datasets.items()
            ]
        else:
            rows = [self._refine_row(None, refinement.overall_fit, list(datasets.values()), refinement, len(datasets))]
        set_rows(block, '_refine', rows)

        restraints = [
            {
                'pdbx_refine_id': POWDER_METHOD,
                'type': self.metadata.restraint_types.get(label, label),
                **items_by_category(r)['_refine_ls_restr'],
            }
            for label, r in refinement.restraints.items()
            if r.rms is not None  # the PDB file's rows; the listing's give only a χ²
        ]
        set_rows(block, '_refine_ls_restr', restraints)
        set_rows(block, '_software', software_rows(refinement.software))
        if refinement.remark:
            # The program's summary of the refinement, as REMARK 250 ("refinement" for methods other than X-ray
            #  diffraction from a single crystal) of the PDB format
            set_rows(block, '_pdbx_database_remark', [{'id': 1, 'text': remark_text(250, refinement.remark)}])

    def _refine_row(
        self,
        diffrn_id: str | None,
        fit: object,
        datasets: Sequence[DiffractionSet],
        refinement: Refinement,
        n_patterns: int,
    ) -> dict[str, Any]:
        """
        A row of ``_refine``: of one dataset (``diffrn_id``), or of the whole refinement. The ``_all`` items and the
        least-squares counts describe the whole refinement, so every row has the same; the profile R factors, points
        and reflections are the dataset's, or the overall ones.
        """
        powder = fit if isinstance(fit, PowderFit) else None
        reflections = [ds.reflections for ds in datasets if ds.reflections.no_reflections]
        d_high = powder.d_res_high if powder and powder.d_res_high else _extreme(min, reflections, 'resolution_high')
        d_low = powder.d_res_low if powder and powder.d_res_low else _extreme(max, reflections, 'resolution_low')
        n_reflections = powder.n_reflections if powder and powder.n_reflections is not None else None
        values: dict[str, Any] = {
            'entry_id': self.metadata.entry_id,
            'pdbx_refine_id': POWDER_METHOD,
            'pdbx_diffrn_id': diffrn_id,
            'ls_d_res_high': d_high,
            'ls_d_res_low': d_low,
            **items_by_category(refinement.overall).get('_refine', {}),
            'pdbx_ls_cross_valid_method': self.metadata.cross_valid_method,
            'pdbx_method_to_determine_struct': self.metadata.method_to_determine_struct,
            'pdbx_pd_number_of_powder_patterns': n_patterns,
            **(items_by_category(powder).get('_refine', {}) if powder else {}),
            'ls_number_reflns_obs': n_reflections
            if n_reflections is not None
            else sum(r.no_reflections for r in reflections),
            'ls_percent_reflns_obs': percent_observed(reflections),
        }
        if 'ls_R_Fsqd_factor_obs' in values:  # the same R(F²) under both items
            values['pdbx_pd_Fsqrd_R_factor'] = values['ls_R_Fsqd_factor_obs']
        if diffrn_id is None:
            del values['pdbx_diffrn_id']
        # In the order of _REFINE_ITEMS, then whatever else there is
        ordered = {k: values[k] for k in _REFINE_ITEMS if k in values}
        return ordered | {k: v for k, v in values.items() if k not in ordered}

    def _write_structure_factors(
        self,
        block: gemmi.cif.Block,
        key: str,
        ds: PowderDiffractionSet,
        cell_with_su: tuple[gemmi.UnitCell, CellSU | None, float | None],
        wavelength_ids: dict[tuple[str, str], str],
    ) -> None:
        """
        :param cell_with_su: The cell the block gives its reflections, with the s.u.s of its parameters and volume
        """
        cell = cell_with_su[0]
        group = ds.reflections.space_group
        entry_id = self.metadata.entry_id
        set_rows(block, '_entry', [{'id': entry_id}])
        # What _refln.crystal_id and _refln.scale_group_code refer to
        set_rows(block, '_exptl_crystal', [{'id': key}])
        set_rows(block, '_reflns_scale', [{'group_code': '1'}])
        set_rows(block, '_cell', [{'entry_id': entry_id, **cell_items(*cell_with_su)}])
        set_rows(
            block,
            '_symmetry',
            [{'entry_id': entry_id, 'space_group_name_H-M': group.hm, 'Int_Tables_number': group.number}],
        )
        set_rows(
            block,
            '_diffrn_radiation_wavelength',
            [
                {**items_by_category(w)['_diffrn_radiation_wavelength'], 'id': wavelength_ids[key, w.id]}
                for w in ds.source.wavelengths
            ],
        )

        r = ds.reflections
        n = r.no_reflections
        columns: dict[str, list[str]] = {
            'crystal_id': [key] * n,
            'wavelength_id': [wavelength_ids[key, w] for w in r.wavelength_id.tolist()],
            'scale_group_code': ['1'] * n,
            'index_h': [str(v) for v in r.hkls[:, 0]],
            'index_k': [str(v) for v in r.hkls[:, 1]],
            'index_l': [str(v) for v in r.hkls[:, 2]],
            'status': ['o' if np.isfinite(v) else 'x' for v in r.columns['F_squared_meas']],
        }
        for name in ('F_squared_meas', 'F_squared_sigma', 'F_squared_calc', 'phase_calc', 'd_spacing'):
            if name in r.columns:
                columns[name] = [_text(v) for v in r.columns[name]]
        if 'd_spacing' in columns and cell.parameters != r.unit_cell.parameters:
            # The d spacings of the cell written (the model's, for strained_cells = false), as precisely as given
            columns['d_spacing'] = _d_spacings(cell, r.hkls, columns['d_spacing'])
        if r.sigma_method is not None and 'F_squared_sigma' in columns:
            # An estimated σ is no more precise than its F²
            columns['F_squared_sigma'] = [
                _text(sigma, significant_digits(f2)) if f2 != '?' else _text(sigma)
                for sigma, f2 in zip(r.columns['F_squared_sigma'], columns['F_squared_meas'], strict=True)
            ]
        _loop(block, '_refln', columns)

        if not self.metadata.dictionary_only:
            _loop(block, '_pdbx_powder_data', _profile_columns(ds.profile))

    def bundle(self, artifacts: Sequence[Artifact], out_dir: Path) -> Artifact:
        """The model and structure-factor files in a zip, for upload to OneDep."""
        return bundle_zip(artifacts, out_dir / f'{self.metadata.entry_id}_pdb_mx.zip')


def _wavelength_ids(datasets: dict[str, DiffractionSet]) -> dict[tuple[str, str], str]:
    """
    An id for each wavelength of each dataset: ``_diffrn_radiation_wavelength`` is keyed by its id alone, so the
    datasets' own ids (each starting at ``1``) are numbered through.
    """
    ids, n = {}, 0
    for key, ds in datasets.items():
        for w in ds.source.wavelengths:
            n += 1
            ids[key, w.id] = str(n)
    return ids


def _profile_columns(p: PowderProfile) -> dict[str, list[str]]:
    """
    The columns of ``_pdbx_powder_data``, named after the pdCIF items: 2θ as measured, and as corrected if it was.
    """
    measured = p.two_theta if p.two_theta_meas is None else p.two_theta_meas
    columns = {'pd_meas_2theta_scan': [f'{v:.5f}' for v in measured]}
    if p.two_theta_meas is not None:
        columns['pd_proc_2theta_corrected'] = [f'{v:.5f}' for v in p.two_theta]
    return columns | {
        'pd_meas_intensity_total': [_text(v) for v in p.intensity_meas],
        'pd_meas_intensity_esd': [_text(v) for v in p.intensity_meas_su],
        'pd_proc_ls_weight': [_text(v) for v in p.weight],
        'pd_proc_intensity_bkg_calc': [_text(v) for v in p.intensity_bkg],
        'pd_calc_intensity_total': [_text(v) for v in p.intensity_calc],
    }


def _extreme(pick: Any, reflections: Sequence[Reflections], attribute: str) -> float | None:
    """The smallest or largest resolution limit of the reflection sets."""
    values = [getattr(r, attribute) for r in reflections]
    return pick(values) if values else None


def _d_spacings(cell: gemmi.UnitCell, hkls: np.ndarray, given: Sequence[str]) -> list[str]:
    """The d spacings of a cell, each with the decimals of the one given; with the most decimals where none is."""
    decimals = [len(t.partition('.')[2]) if t != '?' else None for t in given]
    most = max((n for n in decimals if n is not None), default=4)
    d = cell.calculate_d_array(hkls)
    return [_text(round(float(v), most if n is None else n)) for v, n in zip(d, decimals, strict=True)]


def _text(value: Any, digits: int | None = None) -> str:
    text = cif_value(float(value)) if digits is None else cif_value(float(value), digits)
    return '?' if text is None else text


def _loop(block: gemmi.cif.Block, name: str, columns: dict[str, list[str]]) -> None:
    loop = block.init_loop(f'{name}.', list(columns))
    loop.set_all_values(list(columns.values()))


def _error(code: str, message: str, where: str) -> Finding:
    return Finding(Severity.ERROR, code, message, where=where, origin=_ORIGIN)
