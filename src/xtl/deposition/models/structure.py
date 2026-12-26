"""
The ``structure`` model: the atomic model, with the coordinate esds a refinement program writes beside it.
"""

from typing import NamedTuple

from pydantic import ConfigDict, field_validator, model_validator

from xtl.deposition.models.diffraction import CellSU
from xtl.deposition.models.fields import ModelOption
from xtl.shared.dependencies import requires_extra
from xtl_core.options import Option, Options

with requires_extra('extra'):
    import gemmi

__all__ = ['AtomESD', 'AtomKey', 'Structure']


class AtomKey(NamedTuple):
    """An atom of a structure, as esds are keyed."""

    chain: str
    seq_num: int
    icode: str
    """Insertion code; ``''`` for none"""
    name: str
    altloc: str = ''
    """Alternate location; ``''`` for none"""

    @classmethod
    def of(cls, chain: gemmi.Chain, residue: gemmi.Residue, atom: gemmi.Atom) -> 'AtomKey':
        """
        The key of an atom of a :class:`gemmi.Structure`.

        :raises ValueError: if the residue has no sequence number, e.g. ``?`` in an mmCIF file
        """
        if (num := residue.seqid.num) is None:
            raise ValueError(f'residue {residue.name} in chain {chain.name} has no sequence number')
        # gemmi gives ' ' for no insertion code and '\0' for no altloc
        altloc = atom.altloc if atom.has_altloc() else ''
        return cls(chain.name, num, residue.seqid.icode.strip(), atom.name, altloc)


class AtomESD(Options):
    """The esds of an atom, as :mmcif:`_atom_site.Cartn_x_esd` and the like take them."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    xyz: tuple[float, float, float] = Option(desc='Esds of the Cartesian coordinates, in Å')
    b_iso: float | None = ModelOption(
        None, ge=0, desc='Esd of B_iso, in Å²; None if not refined', mmcif='_atom_site.B_iso_or_equiv_esd'
    )
    occupancy: float | None = ModelOption(
        None, ge=0, desc='Esd of the occupancy; None if not refined', mmcif='_atom_site.occupancy_esd'
    )

    @field_validator('xyz')
    @classmethod
    def _non_negative(cls, xyz: tuple[float, float, float]) -> tuple[float, float, float]:
        if any(v < 0 for v in xyz):
            raise ValueError(f'esds must not be negative, got {xyz}')
        return xyz


class Structure(Options):
    """
    The atomic model, with the esds that gemmi has no place for.

    Atoms, B values, occupancies, the cell, the space group, entities and sequences are all in :attr:`atoms`. The
    gemmi structure isn't copied: treat it as read-only, and copy it before changing it, e.g. to renumber.
    """

    model_config = ConfigDict(extra='forbid', frozen=True)

    # TODO: an AtomsCollection (xtl.structure.atoms, which will wrap gemmi.Structure) once the `diffraction` branch
    #  is merged; the name stays
    atoms: gemmi.Structure = Option(desc='The atomic model, with entities set up')
    esds: dict[AtomKey, AtomESD] = Option(
        default={}, desc='Esds by atom of the first model; empty if the refinement gave none'
    )
    unit_cell_su: CellSU | None = Option(
        default=None, desc="s.u.s of the unit cell's a, b, c, α, β, γ; None if there are none"
    )
    unit_cell_volume_su: float | None = Option(default=None, ge=0, desc="s.u. of the unit cell's volume, in Å³")

    @model_validator(mode='after')
    def _esds_of_atoms(self) -> 'Structure':
        if not self.esds:
            return self
        if len(self.atoms) == 0:
            raise ValueError('esds given for a structure without a model')
        known = set(self.keys())
        if unknown := [k for k in self.esds if k not in known]:
            listed = ', '.join(_format_key(k) for k in unknown[:5]) + (' …' if len(unknown) > 5 else '')
            raise ValueError(f'esds for {len(unknown)} atom(s) not in the structure: {listed}')
        return self

    @property
    def unit_cell(self) -> gemmi.UnitCell:
        """The unit cell, as ``ReflectionsCollection.unit_cell`` gives it."""
        return self.atoms.cell

    @property
    def space_group(self) -> gemmi.SpaceGroup | None:
        """The space group, as ``ReflectionsCollection.space_group`` gives it; ``None`` if gemmi doesn't know it."""
        return self.atoms.find_spacegroup()

    def keys(self) -> list[AtomKey]:
        """The keys of the atoms of the first model, in file order."""
        if len(self.atoms) == 0:
            return []
        return [AtomKey.of(ch, res, at) for ch in self.atoms[0] for res in ch for at in res]

    def esd(self, key: AtomKey) -> AtomESD | None:
        """An atom's esds; ``None`` if the refinement gave none for it."""
        return self.esds.get(key)


def _format_key(key: AtomKey) -> str:
    """``A/12B/CA.A``: chain, residue number and insertion code, atom name and altloc."""
    return f'{key.chain}/{key.seq_num}{key.icode}/{key.name}' + (f'.{key.altloc}' if key.altloc else '')
