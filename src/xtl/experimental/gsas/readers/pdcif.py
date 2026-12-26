"""
Reader for the pdCIF files written by GSAS2CIF (GSAS/EXPGUI), for refinements with one phase.

The API follows gemmi's: :func:`read_pdcif` is like :func:`gemmi.read_small_structure`, :class:`GSASPhase` like
:class:`gemmi.SmallStructure`, :class:`GSASAtom` like its ``Site``, and :class:`GSASHistogram` like
:class:`gemmi.ReflnBlock`.
"""

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from xtl.math.uncertainty import ValueSU, ValueSUArray
from xtl.shared.dependencies import requires_extra

with requires_extra('extra'):
    import gemmi

__all__ = [
    'GSASAtom',
    'GSASHistogram',
    'GSASPdCIF',
    'GSASPhase',
    'GSASWavelength',
    'make_pdcif_from_document',
    'read_pdcif',
    'read_pdcif_document',
]

# GSAS2CIF writes the unused slots of the atom-type table as a bare `________`, which is not a valid CIF value: gemmi
# reads it as a tag, so rows drop out of the loop silently, or fails on the duplicate tag
_BLANK_SLOT = re.compile(r'(?<!\S)_{3,}(?!\S)')

# GSAS builds atom labels from the PDB's right-aligned residue names, so the label of a one- or two-letter residue
# keeps the padding (`ZN_ ZN_301_B`, `K_  K_401_B`) and splits into two CIF values
_SPLIT_LABEL = re.compile(
    r"(?<!\S)(?P<name>[A-Z0-9'*\"]+_)(?: (?=[A-Z0-9]{2}_)|  (?=[A-Z0-9]_))"
    r'(?P<rest>[A-Z0-9]{1,2}_-?\d+[A-Z]?_[A-Za-z0-9])(?!\S)'
)

# GSAS labels macromolecular atoms as ATOM_RES_NUM[ICODE]_CHAIN, e.g. `CA_GLY_12_A` or `O5'_HOH_101B_C`
_ATOM_LABEL = re.compile(
    r"^(?P<name>[A-Z0-9'*\"]+)_(?P<res>[A-Z0-9]{1,3})_(?P<num>-?\d+)(?P<icode>[A-Z]?)_(?P<chain>[A-Za-z0-9])$"
)

# The end of a histogram block's name, `EXPNAM_p_NN`, with GSAS's number for the histogram; the experiment name may
# have underscores of its own
_HISTOGRAM_BLOCK = re.compile(r'_p_(\d+)$')

# Prefixes stripped from the reflection loop's tags, as gemmi's ReflnBlock strips `_refln.`
_REFLN_PREFIXES = ('_refln.', '_refln_', '_pd_refln.', '_pd_refln_')

_CELL_TAGS = ('length_a', 'length_b', 'length_c', 'angle_alpha', 'angle_beta', 'angle_gamma')


def _value(block: gemmi.cif.Block, tag: str) -> str | None:
    """A pair's value without quotes; ``None`` if the tag is absent or null."""
    v = block.find_value(tag)
    if v is None or gemmi.cif.is_null(v):
        return None
    return gemmi.cif.as_string(v)


def _number(block: gemmi.cif.Block, tag: str) -> float | None:
    """A pair's number without its uncertainty; ``None`` if the tag is absent or null."""
    v = _value(block, tag)
    return None if v is None else ValueSU.from_str(v).value


def _int(block: gemmi.cif.Block, tag: str) -> int | None:
    v = _number(block, tag)
    return None if v is None else int(v)


def _find_loop(block: gemmi.cif.Block, *tags: str) -> gemmi.cif.Loop | None:
    """The first loop that holds one of the tags (case-insensitive, as CIF tags are)."""
    wanted = {t.lower() for t in tags}
    for item in block:
        if item.loop is not None and wanted & {t.lower() for t in item.loop.tags}:
            return item.loop
    return None


def _values(block: gemmi.cif.Block, tag: str) -> list[str]:
    """A tag's values without quotes, whether it's a pair or in a loop; ``[]`` if it's absent."""
    return [gemmi.cif.as_string(v) for v in block.find_values(tag)]


def _is_overflow(value: str) -> bool:
    """Whether a value is all asterisks, as Fortran writes a number too wide for its field."""
    return bool(value) and set(value) == {'*'}


def _column(loop: gemmi.cif.Loop, index: int) -> list[str]:
    """The raw values of one column of a loop."""
    return list(loop.values)[index :: loop.width()]


@dataclass
class GSASAtom:
    """An atom, with the residue identity from its GSAS label (``ATOM_RES_NUM[ICODE]_CHAIN``)."""

    label: str
    """The GSAS label, e.g. ``CA_GLY_12_A``"""
    type_symbol: str
    """Atom type, e.g. ``ZN``"""
    fract: gemmi.Fractional
    """Fractional coordinates"""
    occ: float
    """Occupancy"""
    u_iso: float
    """U_iso in Å²"""
    name: str
    """Atom name, e.g. ``CA``"""
    res_name: str
    """Residue name, e.g. ``GLY``"""
    seqid: gemmi.SeqId
    """Residue number and insertion code"""
    chain: str
    """Chain name"""

    @property
    def element(self) -> gemmi.Element:
        """The element, without a charge (``Zn+2`` gives Zn)."""
        m = re.match(r'[A-Za-z]+', self.type_symbol)
        return gemmi.Element(m.group(0) if m else 'X')

    @property
    def b_iso(self) -> float:
        """B_iso in Å² (8π² U_iso)."""
        return 8 * math.pi**2 * self.u_iso

    @property
    def key(self) -> tuple[str, int, str, str]:
        """``(chain, residue number, insertion code, atom name)``, with ``''`` for no insertion code."""
        return self.chain, self.seqid.num, self.seqid.icode.strip(), self.name

    def orth(self, cell: gemmi.UnitCell) -> gemmi.Position:
        """Orthogonal coordinates in Å."""
        return cell.orthogonalize(self.fract)


@dataclass
class GSASPhase:
    """The phase: unit cell, space group and atoms."""

    block: gemmi.cif.Block
    """The data block"""
    name: str | None
    """``_pd_phase_name``"""
    cell: gemmi.UnitCell
    """Unit cell"""
    cell_su: tuple[float | None, ...]
    """s.u. of a, b, c, α, β, γ; ``None`` if fixed by symmetry or not refined"""
    volume: float
    """Cell volume in Å³"""
    volume_su: float | None
    """s.u. of the cell volume"""
    spacegroup: gemmi.SpaceGroup
    """Space group"""
    formula_units_z: int | None
    """``_cell_formula_units_Z``"""
    sites: list[GSASAtom] = field(default_factory=list)
    """The atoms"""

    @property
    def spacegroup_hm(self) -> str:
        """The space group's Hermann–Mauguin symbol."""
        return self.spacegroup.hm


@dataclass
class GSASWavelength:
    """One wavelength of a histogram; a Kα1/Kα2 doublet has two."""

    value: float
    """Wavelength in Å"""
    weight: float = 1.0
    """Relative weight"""
    type: str | None = None
    """``_diffrn_radiation_type``, e.g. ``Cu K\\a~1~``"""
    id: str = '1'
    """The id used by ``_pd_refln.wavelength_id``"""


class GSASHistogram:
    """
    One histogram: profile and reflections, read from the block on demand. Reflection columns are named without
    their category (``index_h``, ``F_squared_meas``, ``d_spacing``).
    """

    def __init__(self, block: gemmi.cif.Block, index: int):
        """
        :param block: The data block
        :param index: The histogram's position in the pdCIF, from 1
        :raises ValueError: If the block has no profile, or its 2θ grid doesn't fit the number of points
        """
        self.block = block
        """The data block"""
        self.index = index
        """The histogram's position in the pdCIF, from 1; GSAS's own number is :attr:`number`"""
        self.wavelengths = _read_wavelengths(block)
        """The wavelengths"""

        self.is_counts = _find_loop(block, '_pd_meas_counts_total') is not None
        """Whether the profile holds raw counts rather than intensities"""
        self._y_tag = '_pd_meas_counts_total' if self.is_counts else '_pd_meas_intensity_total'
        self._profile = _find_loop(block, self._y_tag)
        if self._profile is None:
            raise ValueError(f'Histogram {index} ({block.name}): no {self._y_tag} loop')
        self._refln = _find_loop(block, '_refln.index_h', '_refln_index_h')
        self._refln_columns = {}
        if self._refln is not None:
            for i, tag in enumerate(self._refln.tags):
                bare = next((tag[len(p) :] for p in _REFLN_PREFIXES if tag.lower().startswith(p.lower())), tag)
                self._refln_columns[bare.lower()] = (bare, i)
        self._check_grid()

    def __repr__(self) -> str:
        return f'<GSASHistogram {self.index} {self.block.name!r}: {self.n_points} points, {len(self)} reflections>'

    def __len__(self) -> int:
        """The number of reflections."""
        return 0 if self._refln is None else self._refln.length()

    # --- block

    @property
    def entry_id(self) -> str:
        """The data block's name."""
        return self.block.name

    @property
    def number(self) -> int | None:
        """
        GSAS's number for the histogram, from the end of the block's name (``EXPNAM_p_04`` is histogram 4); ``None``
        if the name doesn't end that way. GSAS numbers can have gaps, unlike :attr:`index`.
        """
        m = _HISTOGRAM_BLOCK.search(self.block.name)
        return None if m is None else int(m[1])

    @property
    def block_id(self) -> str | None:
        """``_pd_block_id`` (``date|name||instrument``)."""
        return _value(self.block, '_pd_block_id')

    @property
    def instrument_hint(self) -> str | None:
        """The instrument name from :attr:`block_id`, e.g. ``ID31``; unreliable, GSAS may copy the wrong one."""
        parts = (self.block_id or '').split('|')
        if len(parts) < 2:
            return None
        return parts[-1].strip() or None

    @property
    def wavelength(self) -> float:
        """The main wavelength in Å (Kα1 for a doublet)."""
        return self.primary_wavelength.value

    @property
    def primary_wavelength(self) -> GSASWavelength:
        """The wavelength with the largest weight (Kα1 for a doublet)."""
        return max(self.wavelengths, key=lambda w: w.weight)

    @property
    def probe(self) -> str | None:
        """``_diffrn_radiation_probe``, e.g. ``x-ray``."""
        return _value(self.block, '_diffrn_radiation_probe')

    @property
    def polarisn_ratio(self) -> float | None:
        """``_diffrn_radiation_polarisn_ratio``."""
        return _number(self.block, '_diffrn_radiation_polarisn_ratio')

    # --- statistics

    @property
    def Rp(self) -> float | None:
        """Profile R factor."""
        return _number(self.block, '_pd_proc_ls_prof_R_factor')

    @property
    def wRp(self) -> float | None:
        """Weighted profile R factor."""
        return _number(self.block, '_pd_proc_ls_prof_wR_factor')

    @property
    def wRp_expected(self) -> float | None:
        """Expected weighted profile R factor."""
        return _number(self.block, '_pd_proc_ls_prof_wR_expected')

    @property
    def R_Fsqd(self) -> float | None:
        """R factor on F²."""
        return _number(self.block, '_refine_ls_R_Fsqd_factor')

    @property
    def n_reflections(self) -> int | None:
        """``_reflns_number_total``."""
        return _int(self.block, '_reflns_number_total')

    @property
    def hkl_limits(self) -> tuple[tuple[int | None, int | None], ...]:
        """``(min, max)`` of h, k and l."""
        return tuple(
            (_int(self.block, f'_reflns_limit_{a}_min'), _int(self.block, f'_reflns_limit_{a}_max')) for a in 'hkl'
        )

    @property
    def datetime(self) -> str | None:
        """``_pd_proc_info_datetime``, as written."""
        return _value(self.block, '_pd_proc_info_datetime')

    def resolution_high(self) -> float | None:
        """The smallest d spacing in Å."""
        return _number(self.block, '_reflns_d_resolution_high')

    def resolution_low(self) -> float | None:
        """The largest d spacing in Å."""
        return _number(self.block, '_reflns_d_resolution_low')

    # --- profile

    @property
    def n_points(self) -> int:
        """The number of profile points."""
        return self._profile.length()

    def profile_labels(self) -> list[str]:
        """The tags of the profile loop."""
        return list(self._profile.tags)

    def make_2theta_array(self, processed: bool = False) -> np.ndarray:
        """
        2θ of each profile point, in degrees.

        :param processed: Use the processed grid (corrected for the zero shift), if there is one
        """
        if processed and _value(self.block, '_pd_proc_2theta_range_min') is not None:
            return self._grid('_pd_proc_2theta_range')
        if (i := self._profile_index('_pd_meas_2theta_scan')) is not None:
            return ValueSUArray.from_strs(_column(self._profile, i)).values
        return self._grid('_pd_meas_2theta_range')

    def make_intensity_array(self) -> np.ndarray:
        """The observed profile (see :attr:`is_counts`)."""
        return self._profile_array(self._y_tag).values

    def make_intensity_su_array(self) -> np.ndarray:
        """s.u. of the observed profile; √max(counts, 1) for raw counts without them."""
        profile = self._profile_array(self._y_tag)
        y, su = profile.values, profile.sus
        if self.is_counts and np.all(np.isnan(su)):
            su = np.sqrt(np.clip(y, 1.0, None))
        return su

    def make_weight_array(self) -> np.ndarray:
        """Least-squares weights; 0 for excluded points."""
        return np.nan_to_num(self._profile_array('_pd_proc_ls_weight').values, nan=0.0)

    def make_background_array(self) -> np.ndarray:
        """Calculated background."""
        return self._profile_array('_pd_proc_intensity_bkg_calc').values

    def make_calc_array(self) -> np.ndarray:
        """Calculated profile, background included."""
        return self._profile_array('_pd_calc_intensity_total').values

    # --- reflections

    def column_labels(self) -> list[str]:
        """The reflection columns."""
        return [bare for bare, _ in self._refln_columns.values()]

    def make_str_array(self, tag: str) -> list[str]:
        """
        A reflection column as written.

        :param tag: The column, e.g. ``F_squared_meas``
        :raises KeyError: If there is no such column
        """
        return _column(self._refln, self._refln_index(tag))

    def make_float_array(self, tag: str, null: float = math.nan) -> np.ndarray:
        """
        A reflection column as floats, without s.u. Values that overflowed their field (``******``) are null.

        :param tag: The column, e.g. ``F_squared_meas``
        :param null: The value for null entries
        :raises KeyError: If there is no such column
        """
        strs = ['?' if _is_overflow(v) else v for v in self.make_str_array(tag)]
        values = ValueSUArray.from_strs(strs).values
        return np.where(np.isnan(values), null, values)

    def count_overflows(self, tag: str) -> int:
        """
        The number of values in a reflection column that overflowed their field (``******``).

        :param tag: The column, e.g. ``phase_calc``
        :raises KeyError: If there is no such column
        """
        return sum(map(_is_overflow, self.make_str_array(tag)))

    def make_int_array(self, tag: str, null: int = -1) -> np.ndarray:
        """
        A reflection column as integers.

        :param tag: The column, e.g. ``index_h``
        :param null: The value for null entries
        :raises KeyError: If there is no such column
        """
        values = self.make_float_array(tag, null=float(null))
        return values.astype(int)

    def make_miller_array(self) -> np.ndarray:
        """Miller indices, as an (N, 3) array."""
        if self._refln is None:
            return np.zeros((0, 3), dtype=int)
        return np.column_stack([self.make_int_array(f'index_{a}') for a in 'hkl'])

    def make_d_array(self) -> np.ndarray:
        """d spacings in Å."""
        return self.make_float_array('d_spacing')

    def make_wavelength_id_array(self) -> list[str]:
        """Each reflection's wavelength id; ``'1'`` for all if there is no column."""
        if 'wavelength_id' not in self._refln_columns:
            return ['1'] * len(self)
        return self.make_str_array('wavelength_id')

    # --- internals

    def _grid(self, prefix: str) -> np.ndarray:
        low, inc = _number(self.block, f'{prefix}_min'), _number(self.block, f'{prefix}_inc')
        if low is None or inc is None:
            raise ValueError(f'Histogram {self.index} ({self.block.name}): no {prefix}_min/_inc')
        return low + inc * np.arange(self.n_points)

    def _check_grid(self) -> None:
        if self._profile_index('_pd_meas_2theta_scan') is not None:
            return
        two_theta = self._grid('_pd_meas_2theta_range')
        high = _number(self.block, '_pd_meas_2theta_range_max')
        inc = _number(self.block, '_pd_meas_2theta_range_inc')
        # The step is written rounded, so over many points the grid drifts from the maximum by a fraction of a step;
        # a wrong number of points is off by at least a whole step
        if high is not None and len(two_theta) and abs(two_theta[-1] - high) > abs(inc) / 2:
            raise ValueError(
                f'Histogram {self.index} ({self.block.name}): the 2theta grid of {self.n_points} points ends at '
                f'{two_theta[-1]:.6f}, not at _pd_meas_2theta_range_max ({high})'
            )

    def _profile_index(self, tag: str) -> int | None:
        tags = [t.lower() for t in self._profile.tags]
        return tags.index(tag.lower()) if tag.lower() in tags else None

    def _profile_array(self, tag: str) -> ValueSUArray:
        i = self._profile_index(tag)
        if i is None:
            raise KeyError(f'Histogram {self.index} ({self.block.name}): no {tag} in the profile loop')
        return ValueSUArray.from_strs(_column(self._profile, i))

    def _refln_index(self, tag: str) -> int:
        if tag.lower() not in self._refln_columns:
            raise KeyError(f'Histogram {self.index} ({self.block.name}): no reflection column {tag!r}')
        return self._refln_columns[tag.lower()][1]


@dataclass
class GSASPdCIF:
    """A pdCIF written by GSAS2CIF: the overall refinement, one phase and its histograms."""

    document: gemmi.cif.Document
    """The parsed document"""
    publ: gemmi.cif.Block | None
    """The publication block, if there is one"""
    overall: gemmi.cif.Block
    """The overall refinement block"""
    phase: GSASPhase
    """The phase"""
    histograms: list[GSASHistogram]
    """The histograms, in the overall block's order"""

    @property
    def source(self) -> str:
        """The file the document was read from."""
        return self.document.source

    @property
    def n_parameters(self) -> int | None:
        """``_refine_ls_number_parameters``."""
        return _int(self.overall, '_refine_ls_number_parameters')

    @property
    def n_restraints(self) -> int | None:
        """``_refine_ls_number_restraints``."""
        return _int(self.overall, '_refine_ls_number_restraints')

    @property
    def goodness_of_fit(self) -> float | None:
        """``_refine_ls_goodness_of_fit_all``."""
        return _number(self.overall, '_refine_ls_goodness_of_fit_all')

    @property
    def Rp(self) -> float | None:
        """Overall profile R factor."""
        return _number(self.overall, '_pd_proc_ls_prof_R_factor')

    @property
    def wRp(self) -> float | None:
        """Overall weighted profile R factor."""
        return _number(self.overall, '_pd_proc_ls_prof_wR_factor')


def _read_wavelengths(block: gemmi.cif.Block) -> list[GSASWavelength]:
    loop = _find_loop(block, '_diffrn_radiation_wavelength')
    if loop is None:  # a single wavelength, as a pair
        value = _number(block, '_diffrn_radiation_wavelength')
        if value is None:
            raise ValueError(f'Histogram block {block.name}: no _diffrn_radiation_wavelength')
        return [GSASWavelength(value=value, type=_value(block, '_diffrn_radiation_type'))]

    tags = [t.lower() for t in loop.tags]

    def column(tag: str) -> list[str] | None:
        return _column(loop, tags.index(tag)) if tag in tags else None

    values = column('_diffrn_radiation_wavelength')
    weights = column('_diffrn_radiation_wavelength_wt')
    types = column('_diffrn_radiation_type')
    ids = column('_diffrn_radiation_wavelength_id')
    out = []
    for i, value in enumerate(values):
        weight = ValueSU.from_str(weights[i]).value if weights else math.nan
        kind = types[i] if types else None
        out.append(
            GSASWavelength(
                value=ValueSU.from_str(value).value,
                weight=1.0 if math.isnan(weight) else weight,
                type=None if kind is None or gemmi.cif.is_null(kind) else gemmi.cif.as_string(kind),
                id=gemmi.cif.as_string(ids[i]) if ids else str(i + 1),
            )
        )
    return out


def _fill_constrained_su(su: list[float | None], spacegroup: gemmi.SpaceGroup) -> list[float | None]:
    """Copy the s.u. that GSAS2CIF writes only on the first of the cell parameters that symmetry makes equal."""
    a, b, c, alpha, beta, gamma = su
    system = spacegroup.crystal_system_str()
    rhombohedral = system == 'trigonal' and spacegroup.ext == 'R'
    if system == 'cubic' or rhombohedral:
        b = a if b is None else b
        c = a if c is None else c
    elif system in ('tetragonal', 'trigonal', 'hexagonal'):
        b = a if b is None else b
    if rhombohedral:
        beta = alpha if beta is None else beta
        gamma = alpha if gamma is None else gamma
    return [a, b, c, alpha, beta, gamma]


def _parse_atom(label: str, type_symbol: str, x: str, y: str, z: str, occ: str, u_iso: str) -> GSASAtom:
    m = _ATOM_LABEL.match(label)
    if m is None:
        raise ValueError(
            f'Cannot read the GSAS atom label {label!r}: expected ATOM_RES_NUM[ICODE]_CHAIN, e.g. CA_GLY_12_A'
        )
    return GSASAtom(
        label=label,
        type_symbol=type_symbol,
        fract=gemmi.Fractional(*(ValueSU.from_str(v).value for v in (x, y, z))),
        occ=ValueSU.from_str(occ).value,
        u_iso=ValueSU.from_str(u_iso).value,
        name=m['name'],
        res_name=m['res'],
        seqid=gemmi.SeqId(int(m['num']), m['icode'] or ' '),
        chain=m['chain'],
    )


def _parse_phase(block: gemmi.cif.Block) -> GSASPhase:
    values, sus = [], []
    for tag in _CELL_TAGS:
        raw = _value(block, f'_cell_{tag}')
        if raw is None:
            raise ValueError(f'Phase block {block.name}: no _cell_{tag}')
        value, su = ValueSU.from_str(raw)
        values.append(value)
        sus.append(su)

    hm = _value(block, '_symmetry_space_group_name_H-M') or _value(block, '_space_group_name_H-M_alt')
    spacegroup = gemmi.find_spacegroup_by_name(hm) if hm else None
    if spacegroup is None:
        raise ValueError(f'Phase block {block.name}: unknown space group {hm!r}')

    volume, volume_su = ValueSU.from_str(_value(block, '_cell_volume') or '?')
    if math.isnan(volume):
        volume = gemmi.UnitCell(*values).volume

    table = block.find(
        '_atom_site_', ['label', 'type_symbol', 'fract_x', 'fract_y', 'fract_z', 'occupancy', 'U_iso_or_equiv']
    )
    sites = [_parse_atom(*(gemmi.cif.as_string(row[i]) for i in range(7))) for row in table]

    return GSASPhase(
        block=block,
        name=_value(block, '_pd_phase_name'),
        cell=gemmi.UnitCell(*values),
        cell_su=tuple(_fill_constrained_su(sus, spacegroup)),
        volume=volume,
        volume_su=volume_su,
        spacegroup=spacegroup,
        formula_units_z=_int(block, '_cell_formula_units_Z'),
        sites=sites,
    )


def _order_histograms(overall: gemmi.cif.Block, blocks: list[gemmi.cif.Block]) -> list[gemmi.cif.Block]:
    """Histogram blocks in the order of the overall block's ``_pd_block_diffractogram_id`` list, if all are in it."""
    order = _values(overall, '_pd_block_diffractogram_id')
    by_id = {_value(b, '_pd_block_id'): b for b in blocks}
    if set(by_id) != set(order) or len(by_id) != len(blocks):
        return blocks
    return [by_id[i] for i in order]


def read_pdcif_document(path: str | Path) -> gemmi.cif.Document:
    """
    Read a pdCIF as a CIF document, after mending known GSAS2CIF bugs that invalidate the CIF file. The file is read as
    Latin-1.

    :param path: The pdCIF file
    """
    text = Path(path).read_text(encoding='latin-1')
    # In the `_atom_type_*` loop, the unused slots are a bare `________`, which reads as a tag, so it is quoted
    text = _BLANK_SLOT.sub(r"'\g<0>'", text)
    # In the `_atom_site_*` loop, an `_atom_site_label` split by a padded residue name (`ZN_ ZN_301_B`) reads as two
    # values, so the row has one too many items
    text = _SPLIT_LABEL.sub(r'\g<name>\g<rest>', text)
    document = gemmi.cif.read_string(text)
    document.source = str(path)
    return document


def make_pdcif_from_document(document: gemmi.cif.Document) -> GSASPdCIF:
    """
    Interpret a pdCIF document.

    :param document: The document, e.g. from :func:`read_pdcif_document`
    :raises ValueError: If there is no overall block, no phase block or no histogram block
    :raises NotImplementedError: If there is more than one phase
    """
    publ = next((b for b in document if _value(b, '_audit_creation_method')), None)

    phases = [b for b in document if _values(b, '_atom_site_label')]
    if not phases:
        raise ValueError(f'{document.source}: no phase block (with _atom_site_label)')
    if len(phases) > 1:
        names = ', '.join(b.name for b in phases)
        raise NotImplementedError(f'{document.source}: only one phase is supported, found {len(phases)} ({names})')

    overall = next(
        (
            b
            for b in document
            if _values(b, '_pd_phase_block_id')
            and _values(b, '_pd_block_diffractogram_id')
            and not _values(b, '_atom_site_label')
        ),
        None,
    )
    if overall is None:
        raise ValueError(
            f'{document.source}: no overall block (with _pd_phase_block_id and _pd_block_diffractogram_id)'
        )

    blocks = [b for b in document if _value(b, '_pd_meas_number_of_points') is not None]
    if not blocks:
        raise ValueError(f'{document.source}: no histogram block (with _pd_meas_number_of_points)')

    return GSASPdCIF(
        document=document,
        publ=publ,
        overall=overall,
        phase=_parse_phase(phases[0]),
        histograms=[GSASHistogram(b, i + 1) for i, b in enumerate(_order_histograms(overall, blocks))],
    )


def read_pdcif(path: str | Path) -> GSASPdCIF:
    """
    Read a pdCIF written by GSAS2CIF.

    :param path: The pdCIF file
    :raises ValueError: If a block is missing or can't be read
    :raises NotImplementedError: If the refinement has more than one phase
    """
    return make_pdcif_from_document(read_pdcif_document(path))
