"""
The ``gsas`` source: a GSAS/EXPGUI macromolecular powder refinement, from the pdCIF written by GSAS2CIF, the listing
(``EXPNAM.LST``) and the PDB file written by GSAS2PDB.

The pdCIF is the model: its last refinement state gives the atoms, the histograms and their statistics. The PDB file
adds what the pdCIF lacks: the sequences (``SEQRES``), the alternate locations, the coordinate esds (``SIGATM``) and
the restraint table of ``REMARK 250``. It may come from another refinement state, which :meth:`GSASSource.check`
reports. The listing adds the χ² of the restraints and the number of observations, and is checked against the pdCIF.
"""

import math
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import ClassVar, Literal, TypeVar, cast

import gemmi
import numpy as np

from xtl.deposition.core.findings import Finding, Severity
from xtl.deposition.core.inputs import InputRole, SourceError
from xtl.deposition.core.metadata import Hint
from xtl.deposition.core.protocols import Bundle
from xtl.deposition.core.tables import SourceOptions
from xtl.deposition.models.diffraction import Probe, RadiationSource, Reflections, SourceClass, Wavelength
from xtl.deposition.models.powder import PowderDiffractionSet, PowderFit, PowderProfile
from xtl.deposition.models.refinement import LeastSquares, Refinement, RestraintStatistics, Software
from xtl.deposition.models.structure import AtomESD, AtomKey, Structure
from xtl.diffraction.powder.sigma import sigma_profile, sigma_sqrt
from xtl.experimental.gsas.readers.ent import GSASEnt, read_ent
from xtl.experimental.gsas.readers.lst import GENLESCycle, GSASListing, read_lst
from xtl.experimental.gsas.readers.pdcif import (
    GSASAtom,
    GSASHistogram,
    GSASPdCIF,
    make_pdcif_from_document,
    read_pdcif_document,
)
from xtl_core.options import Option

__all__ = ['GSASSource']

_S = TypeVar('_S')
_T = TypeVar('_T')

_ORIGIN = 'source:gsas'

# A quick look at the start of a file is enough to tell the three apart
_SNIFF_BYTES = 64 * 1024
_PDCIF = re.compile(r'^\s*(_pd_block_id|_pd_phase_name|_pd_meas_number_of_points)\b', re.MULTILINE)
_LST = re.compile(r'\|\s+Program\s+[A-Z0-9]+\s+Version\b')
_ENT = re.compile(r'^(SIGATM|REMARK 250)', re.MULTILINE)
_PDB_RECORD = re.compile(r'^(ATOM  |HETATM|CRYST1)', re.MULTILINE)

# The anode of a lab source, from a wavelength's type, e.g. `Cu K\a~1~`
_ANODE = re.compile(r'^\s*([A-Z][a-z]?)\s+K')

# A shift of the 2θ grid, or a coordinate difference, below which two values count as the same
_GRID_TOLERANCE = 1e-4
_COORD_TOLERANCE = 0.01


class GSASSource:
    """A GSAS/EXPGUI macromolecular powder refinement: the pdCIF, the listing and the PDB file."""

    name: ClassVar[str] = 'gsas'
    provides: ClassVar[frozenset[str]] = frozenset({'structure', 'datasets', 'refinement'})
    inputs: ClassVar[dict[str, InputRole]] = {
        'pdcif': InputRole(description='The pdCIF written by GSAS2CIF'),
        'lst': InputRole(description='The listing of the experiment, EXPNAM.LST'),
        'ent': InputRole(description='The PDB file written by GSAS2PDB'),
    }

    class Options(SourceOptions):
        sigma: Literal['sqrt', 'profile'] = Option(
            default='sqrt',
            desc='How to estimate σ(F²): sqrt(F²), or from the profile esds scaled by the goodness of fit',
        )

    def __init__(self, options: 'GSASSource.Options'):
        self.options = options
        self._findings: list[Finding] = []
        self._hints: dict[str, Hint] = {}

    @classmethod
    def identify(cls, path: Path) -> str | None:
        """The pdCIF by its powder items, the listing by a program banner, the PDB file by its GSAS records."""
        try:
            with open(path, encoding='latin-1') as f:
                text = f.read(_SNIFF_BYTES)
        except OSError:
            return None
        if _PDCIF.search(text):
            return 'pdcif'
        if _LST.search(text):
            return 'lst'
        if _PDB_RECORD.search(text) and _ENT.search(text):
            return 'ent'
        return None

    # --- read

    def read(self, inputs: Mapping[str, Path]) -> Bundle:
        self._findings, self._hints = [], {}
        document = _read(read_pdcif_document, inputs['pdcif'], 'pdCIF')
        _require_constant_wavelength(document)
        pdcif = _read(make_pdcif_from_document, document, 'pdCIF')
        lst = _read(read_lst, inputs['lst'], 'listing')
        ent = _read(read_ent, inputs['ent'], 'PDB file')
        _check_listing(pdcif, lst, self._findings)
        return {
            'structure': self._structure(pdcif, ent),
            'datasets': {str(h.index): self._dataset(pdcif, h) for h in pdcif.histograms},
            'refinement': self._refinement(pdcif, lst, ent),
        }

    def _structure(self, pdcif: GSASPdCIF, ent: GSASEnt) -> Structure:
        atoms, altlocs_by_order = _model_from_pdcif(pdcif, ent)
        if altlocs_by_order:
            self._findings.append(
                Finding(
                    Severity.WARNING,
                    'gsas.altloc_by_order',
                    f'alternate locations of {altlocs_by_order} atom(s) taken from the PDB file by their order within '
                    f'the residue, as the pdCIF labels have none',
                    where='pdcif',
                    origin=_ORIGIN,
                )
            )
        known = {AtomKey.of(ch, res, at) for ch in atoms[0] for res in ch for at in res}
        esds, dropped = {}, []
        for key, pos in ent.sigatm.items():
            if pos.x == 0 and pos.y == 0 and pos.z == 0:
                continue  # not refined in that run
            atom_key = AtomKey(*key)
            if atom_key in known:
                esds[atom_key] = AtomESD(xyz=(pos.x, pos.y, pos.z))
            else:
                dropped.append(atom_key)
        if dropped:
            self._findings.append(
                Finding(
                    Severity.WARNING,
                    'gsas.ent.esds_dropped',
                    f'{len(dropped)} coordinate esd(s) of the PDB file are for atoms the pdCIF has not, e.g. '
                    f'{_atom_name(dropped[0])}; it may be from another refinement state',
                    where='ent',
                    origin=_ORIGIN,
                )
            )
        if not esds:
            self._findings.append(
                Finding(
                    Severity.INFO,
                    'gsas.no_esds',
                    'no coordinate esds: the last refinement run refined no atom positions',
                    where='ent',
                    origin=_ORIGIN,
                )
            )
        self._findings += _compare_states(atoms, ent)
        return Structure(atoms=atoms, esds=esds)

    def _dataset(self, pdcif: GSASPdCIF, h: GSASHistogram) -> PowderDiffractionSet:
        hid = str(h.index)
        wavelengths = tuple(Wavelength(id=w.id, value=w.value, weight=w.weight, label=w.type) for w in h.wavelengths)
        try:
            probe = Probe(h.probe or 'x-ray')
        except ValueError:
            raise SourceError(f'pdCIF histogram {hid}: unknown radiation probe {h.probe!r}') from None
        source = RadiationSource(probe=probe, wavelengths=wavelengths, polarisation=h.polarisn_ratio)
        profile = PowderProfile(
            two_theta=h.make_2theta_array(processed=True),
            intensity_meas=h.make_intensity_array(),
            intensity_meas_su=h.make_intensity_su_array(),
            intensity_calc=h.make_calc_array(),
            intensity_bkg=h.make_background_array(),
            weight=h.make_weight_array(),
            is_counts=h.is_counts,
        )
        measured = h.make_2theta_array(processed=False)
        if len(measured) == profile.no_points and not np.allclose(measured, profile.two_theta, atol=_GRID_TOLERANCE):
            shift = float(np.mean(profile.two_theta - measured))
            self._findings.append(
                Finding(
                    Severity.INFO,
                    'gsas.pdcif.grids_differ',
                    f'the processed 2θ grid is shifted from the measured one by {shift:.4f}° on average; the '
                    f'processed one is used',
                    where=f'datasets.{hid}',
                    origin=_ORIGIN,
                )
            )

        hkls = h.make_miller_array()
        wavelength_id = h.make_wavelength_id_array()
        columns = {
            name: h.make_float_array(name)
            for name in ('F_squared_meas', 'F_squared_calc', 'phase_calc', 'd_spacing')
            if name.lower() in {c.lower() for c in h.column_labels()}
        }
        if 'F_squared_meas' not in columns or 'F_squared_calc' not in columns:
            raise SourceError(f'pdCIF histogram {hid}: no F_squared_meas or F_squared_calc reflection column')
        columns['F_squared_sigma'] = self._sigma(hid, h, profile, columns, wavelength_id, source)

        self._hints |= _source_hints(hid, h, source)
        return PowderDiffractionSet(
            id=hid,
            source=source,
            reflections=Reflections(
                hkls=hkls,
                wavelength_id=np.array(wavelength_id),
                columns=columns,
                unit_cell=pdcif.phase.cell,
                space_group=pdcif.phase.spacegroup,
                sigma_method=self.options.sigma,
            ),
            profile=profile,
        )

    def _sigma(
        self,
        hid: str,
        h: GSASHistogram,
        profile: PowderProfile,
        columns: dict[str, np.ndarray],
        wavelength_id: list[str],
        source: RadiationSource,
    ) -> np.ndarray:
        f2_meas, f2_calc = columns['F_squared_meas'], columns['F_squared_calc']
        if self.options.sigma == 'sqrt':
            return sigma_sqrt(f2_meas)
        d = columns.get('d_spacing')
        if d is None:
            raise SourceError(f'pdCIF histogram {hid}: no d_spacing reflection column, which sigma = profile needs')
        lam = np.array([source.wavelength(w).value for w in wavelength_id])
        refl_two_theta = np.degrees(2 * np.arcsin(np.clip(lam / (2 * d), -1.0, 1.0)))
        gof = _goodness_of_fit(profile)
        result = sigma_profile(
            ttheta=profile.two_theta,
            y_obs=profile.intensity_meas,
            y_sigma=profile.intensity_meas_su,
            y_bkg=profile.intensity_bkg,
            y_calc=profile.intensity_calc,
            refl_ttheta=refl_two_theta,
            f2_meas=np.nan_to_num(f2_meas, nan=0.0),
            f2_calc=f2_calc,
            weights=profile.weight,
            gof=1.0 if gof is None else gof,
        )
        if result.n_outside:
            self._findings.append(
                Finding(
                    Severity.INFO,
                    'gsas.sigma.outside',
                    f'{result.n_outside} reflection(s) lie outside the fitted profile; their σ(F²) comes from the '
                    f'nearest peak group',
                    where=f'datasets.{hid}',
                    origin=_ORIGIN,
                )
            )
        return result.sigma

    def _refinement(self, pdcif: GSASPdCIF, lst: GSASListing, ent: GSASEnt) -> Refinement:
        genles = lst.genles.last
        cycle = _last_complete_cycle(lst)
        software = (Software(name='GSAS', version=genles.distributed if genles else None, classification='refinement'),)
        overall = LeastSquares(
            n_parameters=pdcif.n_parameters if pdcif.n_parameters is not None else (cycle and cycle.n_parameters),
            n_restraints=pdcif.n_restraints,
            n_observations=cycle.n_observations if cycle else None,
            goodness_of_fit=pdcif.goodness_of_fit,
        )
        datasets = {}
        for h in pdcif.histograms:
            profile_weight = h.make_weight_array()
            datasets[str(h.index)] = PowderFit(
                R_profile=h.Rp,
                wR_profile=h.wRp,
                wR_expected=h.wRp_expected,
                R_F_squared=h.R_Fsqd,
                goodness_of_fit=_goodness_of_fit_arrays(h.make_intensity_array(), h.make_calc_array(), profile_weight),
                n_points=int(np.count_nonzero(profile_weight > 0)),
                n_reflections=len(h),
            )
        restraints = {r.label: RestraintStatistics(number=r.number, rms=r.rms, unit=r.unit) for r in ent.restraints}
        if cycle is not None:
            for label, r in cycle.restraints.items():
                if label in restraints:
                    restraints[label] = restraints[label].model_copy(update={'chi2': r.chi2})
                else:
                    restraints[label] = RestraintStatistics(number=r.number, chi2=r.chi2)
            ent_only, lst_only = (
                set(r.label for r in ent.restraints) - set(cycle.restraints),
                set(cycle.restraints) - set(r.label for r in ent.restraints),
            )
            if ent_only and lst_only:
                self._findings.append(
                    Finding(
                        Severity.INFO,
                        'gsas.restraint_labels',
                        f'the PDB file and the listing name the restraint types differently, so both are kept: '
                        f'{", ".join(sorted(ent_only))} (PDB file); {", ".join(sorted(lst_only))} (listing)',
                        where='refinement.restraints',
                        origin=_ORIGIN,
                    )
                )
        return Refinement(software=software, overall=overall, datasets=datasets, restraints=restraints)

    # --- check and hints

    def check(self, bundle: Bundle) -> list[Finding]:
        """What reading found: an ENT from another state, an interrupted refinement, grids that differ, …"""
        return list(self._findings)

    def hints(self, bundle: Bundle) -> dict[str, Hint]:
        """The beamline and the class of the source, both to confirm, and the anode of a lab source."""
        return dict(self._hints)


def _read(reader: Callable[[_S], _T], what: _S, label: str) -> _T:
    """A file read, or a document interpreted, with a failure as a :class:`SourceError`."""
    try:
        return reader(what)
    except (ValueError, NotImplementedError, KeyError, OSError) as e:
        where = what.source if isinstance(what, gemmi.cif.Document) else what
        raise SourceError(f'cannot read the {label} {where}: {e}') from e


def _require_constant_wavelength(document: gemmi.cif.Document) -> None:
    """Time-of-flight histograms have no 2θ grid, which the powder model needs."""
    for block in document:
        # gemmi types a pair as an object; it's a (tag, value) tuple
        tags = [cast('tuple[str, str]', item.pair)[0] for item in block if item.pair]
        tags += [t for item in block if item.loop for t in item.loop.tags]
        if any('time_of_flight' in t.lower() for t in tags):
            raise SourceError(
                f'pdCIF block {block.name} holds time-of-flight data, which is not supported (constant wavelength only)'
            )


def _last_complete_cycle(lst: GSASListing) -> GENLESCycle | None:
    genles = lst.genles.last
    if genles is None:
        return None
    complete = [c for c in genles.cycles if c.complete]
    return complete[-1] if complete else None


def _check_listing(pdcif: GSASPdCIF, lst: GSASListing, findings: list[Finding]) -> None:
    """Whether the listing's last refinement is the one the pdCIF holds."""
    genles = lst.genles.last
    if genles is None:
        findings.append(
            Finding(
                Severity.ERROR, 'gsas.lst.no_refinement', 'the listing has no GENLES run', where='lst', origin=_ORIGIN
            )
        )
        return
    if genles.last_cycle is not None and not genles.last_cycle.complete:
        findings.append(
            Finding(
                Severity.WARNING,
                'gsas.lst.interrupted',
                f'the last GENLES run stopped during cycle {genles.last_cycle.number}; its last complete cycle is used',
                where='lst',
                origin=_ORIGIN,
            )
        )
    cycle = _last_complete_cycle(lst)
    if cycle is None:
        return
    if len(cycle.histograms) != len(pdcif.histograms):
        findings.append(
            Finding(
                Severity.ERROR,
                'gsas.lst.histograms',
                f'the listing refines {len(cycle.histograms)} histogram(s), the pdCIF has {len(pdcif.histograms)}',
                where='lst',
                origin=_ORIGIN,
            )
        )
    if pdcif.n_parameters is not None and cycle.n_parameters is not None and pdcif.n_parameters != cycle.n_parameters:
        findings.append(
            Finding(
                Severity.WARNING,
                'gsas.lst.parameters',
                f'the listing refines {cycle.n_parameters} parameters, the pdCIF {pdcif.n_parameters}: they may '
                f'come from different runs',
                where='lst',
                origin=_ORIGIN,
            )
        )


def _goodness_of_fit_arrays(y_obs: np.ndarray, y_calc: np.ndarray, weight: np.ndarray) -> float | None:
    """√(Σw(y_obs − y_calc)² / N) over the points with weight > 0; ``None`` if there are none."""
    fitted = (weight > 0) & np.isfinite(y_obs) & np.isfinite(y_calc)
    n = int(np.count_nonzero(fitted))
    if n == 0:
        return None
    return math.sqrt(float(np.sum(weight[fitted] * (y_obs[fitted] - y_calc[fitted]) ** 2)) / n)


def _goodness_of_fit(profile: PowderProfile) -> float | None:
    return _goodness_of_fit_arrays(profile.intensity_meas, profile.intensity_calc, profile.weight)


def _source_hints(hid: str, h: GSASHistogram, source: RadiationSource) -> dict[str, Hint]:
    """What the histogram suggests about its source; only the anode is certain."""
    hints = {}
    prefix = f'datasets[{hid}].source'
    if h.instrument_hint:
        hints[f'{prefix}.synchrotron_beamline'] = Hint(
            value=h.instrument_hint, origin=f'GSAS instrument name of histogram {hid}', reliable=False
        )
    if len(source.wavelengths) > 1:
        label = source.primary.label or ''
        if m := _ANODE.match(label):
            hints[f'{prefix}.target'] = Hint(value=m[1], origin=f'wavelength type of histogram {hid}')
        hints[f'{prefix}.source_class'] = Hint(
            value=SourceClass.SEALED_TUBE.value, origin=f'Kα doublet of histogram {hid}', reliable=False
        )
    elif source.primary.value < 1.0:
        hints[f'{prefix}.source_class'] = Hint(
            value=SourceClass.SYNCHROTRON.value, origin=f'wavelength of histogram {hid}', reliable=False
        )
    return hints


# --- the model


def _model_from_pdcif(pdcif: GSASPdCIF, ent: GSASEnt) -> tuple[gemmi.Structure, int]:
    """
    The structure of the pdCIF's atoms, with the sequences and the alternate locations of the PDB file.

    :return: the structure, and the number of atoms whose alternate location came from the PDB file by order
    """
    st = gemmi.Structure()
    st.cell = pdcif.phase.cell
    st.spacegroup_hm = pdcif.phase.spacegroup.hm
    # Sites grouped by chain and residue, in the order they first appear. Each residue and chain is built whole
    #  before it is added to its container: adding to a gemmi container may move what it holds, so references into
    #  it must not be kept across additions
    grouped: dict[str, dict[tuple[int | None, str, str], list[GSASAtom]]] = {}
    for site in pdcif.phase.sites:
        key = (site.seqid.num, site.seqid.icode, site.res_name)
        grouped.setdefault(site.chain, {}).setdefault(key, []).append(site)
    model = gemmi.Model(1)
    for chain_name, residues in grouped.items():
        chain = gemmi.Chain(chain_name)
        for sites in residues.values():
            residue = gemmi.Residue()
            residue.name, residue.seqid = sites[0].res_name, sites[0].seqid
            info = gemmi.find_tabulated_residue(residue.name)
            residue.het_flag = 'A' if info is not None and (info.is_amino_acid() or info.is_nucleic_acid()) else 'H'
            for site in sites:
                atom = gemmi.Atom()
                atom.name, atom.element = site.name, site.element
                atom.pos = st.cell.orthogonalize(site.fract)
                atom.occ, atom.b_iso = site.occ, site.b_iso
                residue.add_atom(atom)
            chain.add_residue(residue)
        model.add_chain(chain)
    st.add_model(model)
    by_order = _altlocs_from_ent(st, ent)
    st.setup_entities()
    _sequences_from_ent(st, ent)
    return st, by_order


def _altlocs_from_ent(st: gemmi.Structure, ent: GSASEnt) -> int:
    """Alternate locations for atoms whose name repeats in a residue, in the PDB file's order; the count set."""
    ent_model = ent.structure[0] if len(ent.structure) else None
    count = 0
    for chain in st[0]:
        for residue in chain:
            names = [a.name for a in residue]
            repeated = {n for n in names if names.count(n) > 1}
            if not repeated:
                continue
            ent_residue = _find_residue(ent_model, chain.name, residue.seqid) if ent_model is not None else None
            for name in repeated:
                ent_altlocs = (
                    [a.altloc for a in ent_residue if a.name == name and a.has_altloc()] if ent_residue else []
                )
                atoms = [a for a in residue if a.name == name]
                for i, atom in enumerate(atoms):
                    atom.altloc = ent_altlocs[i] if i < len(ent_altlocs) else chr(ord('A') + i)
                    count += 1
    return count


def _find_residue(model: gemmi.Model, chain: str, seqid: gemmi.SeqId) -> gemmi.Residue | None:
    for ch in model:
        if ch.name == chain:
            for residue in ch:
                if residue.seqid == seqid:
                    return residue
    return None


def _sequences_from_ent(st: gemmi.Structure, ent: GSASEnt) -> None:
    """The full sequences of the polymer entities, from the PDB file's ``SEQRES``."""
    ent_model = ent.structure[0] if len(ent.structure) else None
    if ent_model is None:
        return
    ent_chains = {ch.name: ch for ch in ent_model}
    for chain in st[0]:
        polymer = chain.get_polymer()
        if not len(polymer) or chain.name not in ent_chains:
            continue
        ent_polymer = ent_chains[chain.name].get_polymer()
        source = ent.structure.get_entity_of(ent_polymer) if len(ent_polymer) else None
        entity = st.get_entity_of(polymer)
        if source is not None and entity is not None and len(source.full_sequence):
            entity.full_sequence = list(source.full_sequence)


def _compare_states(st: gemmi.Structure, ent: GSASEnt) -> list[Finding]:
    """Whether the PDB file holds the same atoms at the same places as the pdCIF."""
    if not len(ent.structure):
        return []
    ours = {AtomKey.of(ch, res, at): at.pos for ch in st[0] for res in ch for at in res}
    theirs = {AtomKey.of(ch, res, at): at.pos for ch in ent.structure[0] for res in ch for at in res}
    common = ours.keys() & theirs.keys()
    largest = max((ours[k].dist(theirs[k]) for k in common), default=0.0)
    problems = []
    if len(ours) != len(theirs) or len(common) != len(ours):
        problems.append(f'it has {len(theirs)} atoms, the pdCIF {len(ours)} ({len(common)} in common)')
    if largest > _COORD_TOLERANCE:
        problems.append(f'atoms differ by up to {largest:.2f} Å')
    if not problems:
        return []
    return [
        Finding(
            Severity.WARNING,
            'gsas.ent.other_state',
            'the PDB file seems to come from another refinement state: '
            + '; '.join(problems)
            + '; the pdCIF is used for the model',
            where='ent',
            origin=_ORIGIN,
        )
    ]


def _atom_name(key: AtomKey) -> str:
    return f'{key.chain}/{key.seq_num}{key.icode}/{key.name}' + (f'.{key.altloc}' if key.altloc else '')
