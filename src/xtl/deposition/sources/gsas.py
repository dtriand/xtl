"""
The ``gsas`` source: a GSAS/EXPGUI macromolecular powder refinement, from the pdCIF written by GSAS2CIF, the listing
(``EXPNAM.LST``) and the PDB file written by GSAS2PDB.

The PDB file is the model: its atoms with their alternate locations, the sequences (``SEQRES``), the coordinate esds
(``SIGATM``) and the restraint table of ``REMARK 250``. The pdCIF gives the histograms and their statistics, and the
cell; its atoms are compared with the PDB file's, which may come from another refinement state (reported by
:meth:`GSASSource.check`). The listing adds the χ² of the restraints, the number of observations and the strain of
each histogram, and is checked against the pdCIF.

Histograms of a phase can have their own lattice: in GSAS's CW profile function 5, the strain terms ``D1`` to ``Dn``
shift each histogram's reflections from the phase's (see :mod:`xtl.diffraction.powder.cell`). Each histogram's
reflections then refer to its own cell, while the model keeps the phase's.
"""

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import ClassVar, Literal, TypeVar, cast

import numpy as np

from xtl.deposition.core.findings import Finding, Severity
from xtl.deposition.core.inputs import InputRole, SourceError
from xtl.deposition.core.metadata import Hint
from xtl.deposition.core.protocols import Bundle
from xtl.deposition.core.tables import SourceOptions
from xtl.deposition.models.diffraction import CellSU, Probe, RadiationSource, Reflections, SourceClass, Wavelength
from xtl.deposition.models.powder import PowderDiffractionSet, PowderFit, PowderProfile
from xtl.deposition.models.refinement import LeastSquares, Refinement, RestraintStatistics, Software
from xtl.deposition.models.structure import AtomESD, AtomKey, Structure
from xtl.diffraction.powder.cell import Dij, cell_volume_su, independent_terms, strained_cell, strained_cell_su
from xtl.diffraction.powder.sigma import sigma_profile, sigma_sqrt
from xtl.experimental.gsas.readers.ent import GSASEnt, read_ent
from xtl.experimental.gsas.readers.lst import GENLESCycle, GENLESHistogram, GENLESParameter, GSASListing, read_lst
from xtl.experimental.gsas.readers.pdcif import (
    GSASHistogram,
    GSASPdCIF,
    make_pdcif_from_document,
    read_pdcif_document,
)
from xtl.shared.dependencies import requires_extra
from xtl_core.options import Option

with requires_extra('extra'):
    import gemmi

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

# Differences below which two values count as the same: coordinates (Å), and the cell as CRYST1 rounds it (Å, °)
_COORD_TOLERANCE = 0.01
# R factors as the pdCIF and the listing round them
_R_TOLERANCE = 0.0006
_CELL_TOLERANCE = (0.0015, 0.0015, 0.0015, 0.015, 0.015, 0.015)
# A d spacing from the cell, relative to the pdCIF's, on top of the pdCIF's rounding
_D_TOLERANCE = 1e-5

# A strain term of a profile function, as GSAS lists it: `D1` to `D6`
_STRAIN_TERM = re.compile(r'^D\d$')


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
        sigma: Literal['profile', 'sqrt'] = Option(
            default='profile',
            desc='How to estimate σ(F²): from the profile esds scaled by the goodness of fit, or sqrt(F²)',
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
        _require_histogram_numbers(pdcif)
        _check_listing(pdcif, lst, self._findings)
        return {
            'structure': self._structure(pdcif, ent),
            'datasets': self._datasets(pdcif, _last_complete_cycle(lst)),
            'refinement': self._refinement(pdcif, lst, ent),
        }

    def _structure(self, pdcif: GSASPdCIF, ent: GSASEnt) -> Structure:
        if not len(ent.structure) or not ent.structure[0].count_atom_sites():
            raise SourceError('the PDB file has no atoms')
        atoms = _model_from_ent(pdcif, ent)
        if ent.skipped:
            listed = ', '.join(f'{record!r} (line {n})' for n, record in ent.skipped[:3])
            self._findings.append(
                Finding(
                    Severity.INFO,
                    'gsas.ent.skipped',
                    f'{len(ent.skipped)} record(s) of the PDB file skipped, after which gemmi would read no atoms: '
                    f'{listed}' + (', …' if len(ent.skipped) > 3 else ''),
                    where='ent',
                    origin=_ORIGIN,
                )
            )
        if ent.seqres_dropped:
            listed = '; '.join(
                f'chain {chain}: ' + ', '.join(f'{name} ×{n}' for name, n in Counter(names).items())
                for chain, names in ent.seqres_dropped.items()
            )
            self._findings.append(
                Finding(
                    Severity.INFO,
                    'gsas.ent.seqres',
                    f'waters and ligands left out of the sequences, which the PDB file lists in SEQRES: {listed}',
                    where='ent',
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
                    f'{len(dropped)} coordinate esd(s) of the PDB file are for atoms it has no ATOM or HETATM record '
                    f'for, e.g. {_atom_name(dropped[0])}',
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
        self._findings += _compare_states(pdcif, ent)
        phase = pdcif.phase
        return Structure(
            atoms=atoms,
            esds=esds,
            unit_cell_su=cast(CellSU, phase.cell_su),
            unit_cell_volume_su=cell_volume_su(phase.cell, cast(CellSU, phase.cell_su), phase.spacegroup),
        )

    def _datasets(self, pdcif: GSASPdCIF, cycle: GENLESCycle | None) -> dict[str, PowderDiffractionSet]:
        tables = cycle.profile_coefficients if cycle else {}
        if tables and (missing := [_hid(h) for h in pdcif.histograms if (h.number, 1) not in tables]):
            self._findings.append(
                Finding(
                    Severity.WARNING,
                    'gsas.lst.no_profile',
                    f'the listing has no profile coefficients for histogram(s) {", ".join(missing)}: their '
                    f'reflections refer to the phase cell, without any strain',
                    where='lst',
                    origin=_ORIGIN,
                )
            )
        datasets = {}
        phase = pdcif.phase
        for h in pdcif.histograms:
            hid = _hid(h)
            group = phase.spacegroup
            strain = _strain_terms(hid, tables.get((h.number, 1), {}), group)
            values = {term: cast(float, p.value) for term, p in strain.items()}
            dij = Dij.from_terms(group, values) if strain else Dij()
            phase_su = cast(CellSU, phase.cell_su)
            cell, cell_su = strained_cell(phase.cell, dij), phase_su
            volume_su = cell_volume_su(phase.cell, phase_su, group)
            if strain and (not dij.is_zero or any(p.refined for p in strain.values())):
                sus = {term: p.su for term, p in strain.items()}
                cell_su = strained_cell_su(phase.cell, phase_su, group, values, sus)
                volume_su = cell_volume_su(phase.cell, phase_su, group, values, sus)
            if not dij.is_zero:
                terms = ', '.join(
                    f'{name} {value:g}' for name, value in dij.as_dict().items() if name in independent_terms(group)
                )
                self._findings.append(
                    Finding(
                        Severity.INFO,
                        'gsas.strain',
                        f"histogram {hid} is strained ({terms}): its cell is {_cell_text(cell)}, the phase's "
                        f'{_cell_text(pdcif.phase.cell)}',
                        where=f'datasets.{hid}',
                        origin=_ORIGIN,
                    )
                )
            # GSAS2CIF writes the d spacings of the phase cell, also for a strained histogram
            self._findings += _check_d_spacing(hid, h, phase.cell)
            datasets[hid] = self._dataset(pdcif, h, cell, cell_su, volume_su)
        return datasets

    def _dataset(
        self,
        pdcif: GSASPdCIF,
        h: GSASHistogram,
        cell: gemmi.UnitCell,
        cell_su: CellSU,
        volume_su: float | None,
    ) -> PowderDiffractionSet:
        hid = _hid(h)
        wavelengths = tuple(Wavelength(id=w.id, value=w.value, weight=w.weight, label=w.type) for w in h.wavelengths)
        try:
            probe = Probe(h.probe or 'x-ray')
        except ValueError:
            raise SourceError(f'pdCIF histogram {hid}: unknown radiation probe {h.probe!r}') from None
        source = RadiationSource(probe=probe, wavelengths=wavelengths, polarisation=h.polarisn_ratio)
        # The processed grid is the measured one corrected for the zero shift; GSAS refines against it
        processed, measured = h.make_2theta_array(processed=True), h.make_2theta_array(processed=False)
        profile = PowderProfile(
            two_theta=processed,
            two_theta_meas=None if np.array_equal(processed, measured) else measured,
            intensity_meas=h.make_intensity_array(),
            intensity_meas_su=h.make_intensity_su_array(),
            intensity_calc=h.make_calc_array(),
            intensity_bkg=h.make_background_array(),
            weight=h.make_weight_array(),
            is_counts=h.is_counts,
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
        overflows = {name: n for name in columns if (n := h.count_overflows(name))}
        if 'd_spacing' in columns and cell.parameters != pdcif.phase.cell.parameters:
            # The pdCIF's are the phase cell's: those of the histogram's own cell, written as precisely
            d, decimals = cell.calculate_d_array(hkls), _decimals(h)
            # A reflection without a d spacing in the pdCIF (`?`) gets as many decimals as the most precise
            columns['d_spacing'] = np.array(
                [round(float(v), n or max(decimals)) for v, n in zip(d, decimals, strict=True)]
            )
        if overflows:
            listed = ', '.join(f'{n} {name}' for name, n in overflows.items())
            self._findings.append(
                Finding(
                    Severity.WARNING,
                    'gsas.pdcif.overflow',
                    f'pdCIF histogram {hid}: value(s) too wide for their field, written as ******, are left unknown: '
                    f'{listed}',
                    where=f'datasets.{hid}',
                    origin=_ORIGIN,
                )
            )
        columns['F_squared_sigma'] = self._sigma(hid, h, profile, columns, wavelength_id, source)

        self._hints |= _source_hints(hid, h, source)
        return PowderDiffractionSet(
            id=hid,
            source=source,
            reflections=Reflections(
                hkls=hkls,
                wavelength_id=np.array(wavelength_id),
                columns=columns,
                unit_cell=cell,
                unit_cell_su=cell_su,
                unit_cell_volume_su=volume_su,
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
            n_parameters=_first(pdcif.n_parameters, cycle and cycle.n_parameters),
            n_restraints=_first(pdcif.n_restraints, cycle and cycle.restraints_total and cycle.restraints_total.number),
            n_observations=cycle.n_observations if cycle else None,
            goodness_of_fit=_first(
                pdcif.goodness_of_fit,
                math.sqrt(cycle.reduced_chi2) if cycle and cycle.reduced_chi2 is not None else None,
            ),
            wR_all=_first(pdcif.wRp, cycle and cycle.totals and cycle.totals.wRp),
        )
        # The pdCIF's values first, which is the refinement deposited; the listing's where it has none
        listed = cycle.histograms if cycle else {}
        datasets = {}
        for h in pdcif.histograms:
            profile_weight = h.make_weight_array()
            lst_h = listed.get(h.number)
            d = h.make_d_array() if len(h) else np.array([])
            d = d[np.isfinite(d)]
            datasets[_hid(h)] = PowderFit(
                R_profile=_first(h.Rp, lst_h and lst_h.Rp),
                wR_profile=_first(h.wRp, lst_h and lst_h.wRp),
                wR_expected=h.wRp_expected,
                R_F_squared=_first(h.R_Fsqd, lst_h and lst_h.R_Fsqd),
                goodness_of_fit=_goodness_of_fit_arrays(h.make_intensity_array(), h.make_calc_array(), profile_weight),
                n_points=_first(lst_h and lst_h.n_data, int(np.count_nonzero(profile_weight > 0))),
                n_points_measured=h.n_points,
                n_reflections=_first(h.n_reflections, lst_h and lst_h.n_reflections, len(h)),
                d_res_high=_first(h.resolution_high(), float(d.min()) if d.size else None),
                d_res_low=_first(h.resolution_low(), float(d.max()) if d.size else None),
            )
            if lst_h is not None:
                self._findings += _compare_statistics(h, lst_h)
        fits = list(datasets.values())
        overall_fit = PowderFit(
            R_profile=_first(pdcif.Rp, cycle and cycle.totals and cycle.totals.Rp),
            wR_profile=_first(pdcif.wRp, cycle and cycle.totals and cycle.totals.wRp),
            n_points=_sum(f.n_points for f in fits),
            n_points_measured=_sum(f.n_points_measured for f in fits),
            n_reflections=_sum(f.n_reflections for f in fits),
            d_res_high=_extreme(min, (f.d_res_high for f in fits)),
            d_res_low=_extreme(max, (f.d_res_low for f in fits)),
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
        return Refinement(
            software=software,
            overall=overall,
            datasets=datasets,
            overall_fit=overall_fit,
            restraints=restraints,
            remark=tuple(ent.remark250_text),
        )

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


def _require_histogram_numbers(pdcif: GSASPdCIF) -> None:
    """Every histogram has GSAS's number in its block's name, which the listing and the datasets go by."""
    if unnumbered := [h.block.name for h in pdcif.histograms if h.number is None]:
        raise SourceError(
            f'pdCIF histogram block(s) {", ".join(unnumbered)}: no GSAS histogram number at the end of the name '
            f'(EXPNAM_p_NN)'
        )
    numbers = [h.number for h in pdcif.histograms]
    if len(set(numbers)) != len(numbers):
        raise SourceError(f'pdCIF: histogram blocks with the same GSAS number ({", ".join(map(str, numbers))})')


def _hid(h: GSASHistogram) -> str:
    """The dataset's key: GSAS's number for the histogram."""
    return str(h.number)


def _last_complete_cycle(lst: GSASListing) -> GENLESCycle | None:
    genles = lst.genles.last
    if genles is None:
        return None
    complete = [c for c in genles.cycles if c.complete]
    return complete[-1] if complete else None


def _strain_terms(
    hid: str, coefficients: Mapping[str, GENLESParameter], group: gemmi.SpaceGroup
) -> dict[str, GENLESParameter]:
    """
    The strain terms of a histogram from its profile coefficients, by the name of the term (``D11``); empty if it has
    none. GSAS lists the independent terms of the Laue class as ``D1`` to ``Dn``, in the order of the triclinic form
    (``D11, D22, D33, D12, D13, D23``); anything else is an error.
    """
    listed = [p for name, p in coefficients.items() if _STRAIN_TERM.match(name)]
    if not listed:
        return {}
    expected = independent_terms(group)
    names = [p.name for p in listed]
    if names != [f'D{i}' for i in range(1, len(expected) + 1)]:
        raise SourceError(
            f'listing, histogram {hid}: the strain terms are {", ".join(names)}, but Laue class {group.laue_str()} '
            f'({group.hm}) has {len(expected)} ({", ".join(expected)}), listed as D1 to D{len(expected)}'
        )
    if unread := [p.name for p in listed if p.value is None]:
        raise SourceError(f'listing, histogram {hid}: cannot read the strain term(s) {", ".join(unread)}')
    return dict(zip(expected, listed, strict=True))


def _decimals(h: GSASHistogram) -> list[int]:
    """The decimals of each d spacing as the pdCIF writes it."""
    return [len(m[1]) if (m := re.search(r'\.(\d+)', t)) else 0 for t in h.make_str_array('d_spacing')]


def _check_d_spacing(hid: str, h: GSASHistogram, cell: gemmi.UnitCell) -> list[Finding]:
    """The pdCIF's d spacings of a histogram that the phase cell doesn't give, beyond their rounding."""
    if not len(h) or 'd_spacing' not in {c.lower() for c in h.column_labels()}:
        return []
    d = h.make_d_array()
    decimals = np.array(_decimals(h))
    off = np.abs(cell.calculate_d_array(h.make_miller_array()) - d)
    wrong = np.isfinite(d) & (off > 0.5 * 10.0**-decimals + _D_TOLERANCE * d)
    if not wrong.any():
        return []
    return [
        Finding(
            Severity.WARNING,
            'gsas.pdcif.d_spacing',
            f'histogram {hid}: {np.count_nonzero(wrong)} of {len(d)} reflection(s) have a d spacing in the pdCIF '
            f"that the phase cell ({_cell_text(cell)}) doesn't give, by up to {off[wrong].max():.4g} Å",
            where=f'datasets.{hid}',
            origin=_ORIGIN,
        )
    ]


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
    listed, ours = sorted(cycle.histograms), sorted(cast(int, h.number) for h in pdcif.histograms)
    if listed != ours:
        findings.append(
            Finding(
                Severity.ERROR,
                'gsas.lst.histograms',
                f'the listing refines histogram(s) {", ".join(map(str, listed)) or "none"}, the pdCIF has '
                f'{", ".join(map(str, ours))}',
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


def _first(*values: _T | None) -> _T | None:
    """The first value that isn't ``None``, e.g. the pdCIF's, then the listing's."""
    return next((v for v in values if v is not None), None)


def _sum(values: Iterable[int | None]) -> int | None:
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def _extreme(pick: Callable[[list[float]], float], values: Iterable[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return pick(known) if known else None


def _compare_statistics(h: GSASHistogram, lst_h: GENLESHistogram) -> list[Finding]:
    """
    The pdCIF's R factors of a histogram that the listing's last cycle gives otherwise, beyond rounding. The numbers
    of reflections aren't compared: the listing counts the reflections observed, the pdCIF all of them.
    """
    differ = []
    for label, ours, theirs in (('Rp', h.Rp, lst_h.Rp), ('wRp', h.wRp, lst_h.wRp), ('R(F²)', h.R_Fsqd, lst_h.R_Fsqd)):
        if ours is not None and theirs is not None and abs(ours - theirs) > _R_TOLERANCE:
            differ.append(f'{label} {ours:g} against {theirs:g}')
    if not differ:
        return []
    return [
        Finding(
            Severity.WARNING,
            'gsas.lst.statistics',
            f'histogram {h.number}: the pdCIF and the listing disagree: {", ".join(differ)}; the pdCIF is used',
            where='lst',
            origin=_ORIGIN,
        )
    ]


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


def _model_from_ent(pdcif: GSASPdCIF, ent: GSASEnt) -> gemmi.Structure:
    """
    The structure of the PDB file, with its entities and full sequences from ``SEQRES``, and its alternate locations;
    in the pdCIF's cell, which ``CRYST1`` rounds, and space group.
    """
    st = ent.structure.clone()
    st.cell = pdcif.phase.cell
    st.spacegroup_hm = pdcif.phase.spacegroup.hm
    return st


def _compare_states(pdcif: GSASPdCIF, ent: GSASEnt) -> list[Finding]:
    """
    Whether the PDB file holds the atoms of the pdCIF at the same places, in the same cell and space group.

    The pdCIF's labels have no alternate locations, so atoms are paired by chain, residue and name, in file order.
    """
    theirs: dict[tuple[str, int | None, str, str], list[gemmi.Position]] = {}
    for site in pdcif.phase.sites:
        key = (site.chain, site.seqid.num, site.seqid.icode.strip(), site.name)
        theirs.setdefault(key, []).append(pdcif.phase.cell.orthogonalize(site.fract))
    ours: dict[tuple[str, int | None, str, str], list[gemmi.Position]] = {}
    for ch in ent.structure[0]:
        for res in ch:
            for at in res:
                ours.setdefault((ch.name, res.seqid.num, res.seqid.icode.strip(), at.name), []).append(at.pos)

    n_ours, n_theirs = sum(map(len, ours.values())), sum(map(len, theirs.values()))
    pairs = [(a, b) for key in ours.keys() & theirs.keys() for a, b in zip(ours[key], theirs[key], strict=False)]
    largest = max((a.dist(b) for a, b in pairs), default=0.0)
    problems = []
    if n_ours != n_theirs or len(pairs) != n_ours:
        problems.append(f'it has {n_ours} atoms, the pdCIF {n_theirs} ({len(pairs)} in common)')
    if largest > _COORD_TOLERANCE:
        problems.append(f'atoms differ by up to {largest:.2f} Å')
    ent_cell, cell = ent.structure.cell, pdcif.phase.cell
    if any(abs(a - b) > tol for a, b, tol in zip(ent_cell.parameters, cell.parameters, _CELL_TOLERANCE, strict=True)):
        problems.append(f'its cell is {_cell_text(ent_cell)}, the pdCIF {_cell_text(cell)}')
    ent_group = gemmi.find_spacegroup_by_name(ent.structure.spacegroup_hm) if ent.structure.spacegroup_hm else None
    if ent_group is not None and ent_group.number != pdcif.phase.spacegroup.number:
        problems.append(f'its space group is {ent_group.hm}, the pdCIF {pdcif.phase.spacegroup.hm}')
    if not problems:
        return []
    return [
        Finding(
            Severity.WARNING,
            'gsas.ent.other_state',
            'the PDB file seems to come from another refinement state than the pdCIF: '
            + '; '.join(problems)
            + '; the model is the PDB file, the statistics come from the pdCIF and the listing',
            where='ent',
            origin=_ORIGIN,
        )
    ]


def _cell_text(cell: gemmi.UnitCell) -> str:
    return ' '.join(f'{p:g}' for p in cell.parameters)


def _atom_name(key: AtomKey) -> str:
    return f'{key.chain}/{key.seq_num}{key.icode}/{key.name}' + (f'.{key.altloc}' if key.altloc else '')
