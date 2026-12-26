"""
Reader for the PDB files (``.ENT``) written by GSAS2PDB (GSAS/EXPGUI).

They are valid PDB files, so :func:`gemmi.read_pdb` reads coordinates, ``SEQRES`` and the remarks. This module adds
what gemmi drops or leaves as text: the coordinate esds of the ``SIGATM`` records and the statistics of
``REMARK 250``.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from xtl.shared.dependencies import requires_extra

with requires_extra('extra'):
    import gemmi

__all__ = ['AtomKey', 'GSASEnt', 'GSASRestraintRMS', 'atom_key', 'read_ent', 'read_ent_string']

# A restraint row of REMARK 250: label, unit, RMS deviation and number of restraints, e.g.
# `INTERATOMIC DISTANCES              (A) :0.014   506`
_RESTRAINT_ROW = re.compile(r'^\s*(?P<label>.+?)\s+\((?P<unit>[^)]+)\)\s*:\s*(?P<rms>[-+]?\d*\.\d+)\s+(?P<n>\d+)\s*$')

# Any other `KEY : value` row of REMARK 250, with an optional unit after the key, e.g.
# `NUMBER OF LEAST-SQUARES PARAMETERS      : 424`
_VALUE_ROW = re.compile(r'^\s*(?P<key>.+?)\s*(?:\([^)]+\))?\s*:\s*(?P<value>.*?)\s*$')

AtomKey = tuple[str, int, str, str, str]
"""``(chain, residue number, insertion code, atom name, altloc)``, with ``''`` for no insertion code or altloc"""


@dataclass
class GSASRestraintRMS:
    """A row of the restraint table in ``REMARK 250``."""

    label: str
    """Restraint type, e.g. ``INTERATOMIC DISTANCES``"""
    unit: str
    """Unit of the deviation, e.g. ``A`` or ``DEG``"""
    rms: float
    """RMS deviation from the target values"""
    number: int
    """Number of restraints"""


@dataclass
class GSASEnt:
    """A GSAS ``.ENT`` file: the structure as gemmi reads it, plus ``SIGATM`` esds and ``REMARK 250``."""

    structure: gemmi.Structure
    """The structure, with entities set up from ``SEQRES``"""
    sigatm: dict[AtomKey, gemmi.Position] = field(default_factory=dict)
    """Cartesian coordinate esds in Å from the ``SIGATM`` records"""
    restraints: list[GSASRestraintRMS] = field(default_factory=list)
    """The restraint table of ``REMARK 250``"""
    remark250: dict[str, str] = field(default_factory=dict)
    """The other ``KEY : value`` rows of ``REMARK 250``, keys without their unit"""
    remark250_text: list[str] = field(default_factory=list)
    """``REMARK 250`` as written, a line per record: what follows ``REMARK 250``, trailing spaces stripped"""
    skipped: list[tuple[int, str]] = field(default_factory=list)
    """Records left out because gemmi would read no atoms after them, as (line number, record): ``END`` records
    before the last atom record (e.g. ``END OF HEADER``), and empty ``DBREF`` records"""
    seqres_dropped: dict[str, list[str]] = field(default_factory=dict)
    """Residues dropped from the ``SEQRES`` of each chain, by chain name: the waters and ligands GSAS2PDB lists there
    with the polymer's residues"""

    def coordinate_esd(self, key: AtomKey) -> gemmi.Position | None:
        """
        An atom's coordinate esds.

        :param key: ``(chain, residue number, insertion code, atom name, altloc)``, as :func:`atom_key` gives it
        :return: ``None`` if the atom has no ``SIGATM`` record or only zeros, as GSAS writes for atoms not refined
            in that run
        """
        esd = self.sigatm.get(key)
        if esd is None or (esd.x == 0 and esd.y == 0 and esd.z == 0):
            return None
        return esd


def atom_key(chain: gemmi.Chain, residue: gemmi.Residue, atom: gemmi.Atom) -> AtomKey:
    """
    The key of an atom of a :class:`gemmi.Structure`, as the ``SIGATM`` esds are keyed.

    :raises ValueError: if the residue has no sequence number
    """
    if (num := residue.seqid.num) is None:
        raise ValueError(f'residue {residue.name} in chain {chain.name} has no sequence number')
    # gemmi gives '\0' for no altloc
    altloc = atom.altloc if atom.has_altloc() else ''
    return chain.name, num, residue.seqid.icode.strip(), atom.name, altloc


def _read_sigatm(text: str) -> dict[AtomKey, gemmi.Position]:
    sigatm = {}
    for line in text.splitlines():
        if line.startswith('SIGATM'):
            # Columns as in ATOM records: name 13-16, altloc 17, chain 22, residue number 23-26, insertion code 27
            key = line[21:22].strip(), int(line[22:26]), line[26:27].strip(), line[12:16].strip(), line[16:17].strip()
            sigatm[key] = gemmi.Position(float(line[30:38]), float(line[38:46]), float(line[46:54]))
    return sigatm


def _read_remark250(remarks: Sequence[str]) -> tuple[list[GSASRestraintRMS], dict[str, str]]:
    restraints, values = [], {}
    for line in remarks:
        if not line.startswith('REMARK 250'):
            continue
        text = line[10:]
        if m := _RESTRAINT_ROW.match(text):
            restraints.append(GSASRestraintRMS(m['label'], m['unit'], float(m['rms']), int(m['n'])))
        elif m := _VALUE_ROW.match(text):
            values[m['key']] = m['value']
    return restraints, values


def _atom_records(lines: Sequence[str]) -> list[int]:
    """The indices of the ``ATOM``/``HETATM`` records, indented ones too."""
    return [i for i, line in enumerate(lines) if re.match(r'\s*(ATOM  |HETATM)', line)]


def _is_end(line: str) -> bool:
    """Whether gemmi takes the line for an ``END`` record: the word ``END`` first, in any case."""
    return (line[:4].upper() + '    ')[:4] == 'END '


def _is_empty_dbref(line: str) -> bool:
    """A ``DBREF``, ``DBREF1`` or ``DBREF2`` record with nothing after the record name, which GSAS2PDB can write."""
    return re.fullmatch(r'DBREF[12]?\s*', line) is not None


def _check_atoms(lines: Sequence[str], structure: gemmi.Structure) -> None:
    """
    That gemmi read an atom for every ``ATOM``/``HETATM`` record: it skips indented records without a word.

    :raises ValueError: naming what is in the way, if it read fewer
    """
    at = _atom_records(lines)
    n_read = sum(model.count_atom_sites() for model in structure)
    if n_read == len(at):
        return
    problems = []
    if indented := sum(1 for i in at if lines[i][:1].isspace()):
        problems.append(f"{indented} ATOM/HETATM record(s) don't start in column 1")
    raise ValueError(
        f'{len(at)} ATOM/HETATM record(s), but gemmi read {n_read} atom(s)'
        + (f': {"; ".join(problems)}' if problems else '')
    )


def _trim_seqres(structure: gemmi.Structure) -> dict[str, list[str]]:
    """
    Drop from each polymer's sequence the waters, and the residues that are only in the chain's non-polymer part
    (ligands, ions), which GSAS2PDB lists in ``SEQRES`` too; the atoms stay as they are. Entities whose polymers are
    then the same are merged.

    :return: The residues dropped, by chain name
    """
    if not len(structure):
        return {}
    model = structure[0]
    chain_of = {res.subchain: chain.name for chain in model for res in chain}
    residues_of: dict[str, set[str]] = {}
    for chain in model:
        for res in chain:
            residues_of.setdefault(res.subchain, set()).add(res.name)
    other = {
        name
        for e in structure.entities
        if e.entity_type != gemmi.EntityType.Polymer
        for s in e.subchains
        for name in residues_of.get(s, ())
    }
    dropped: dict[str, list[str]] = {}
    for entity in structure.entities:
        if entity.entity_type != gemmi.EntityType.Polymer or not entity.full_sequence:
            continue
        polymer = {name for s in entity.subchains for name in residues_of.get(s, ())}
        drop = [name for name in entity.full_sequence if _is_water(name) or (name in other and name not in polymer)]
        if not drop:
            continue
        entity.full_sequence = [name for name in entity.full_sequence if name not in set(drop)]
        for chain in dict.fromkeys(chain_of[s] for s in entity.subchains if s in chain_of):
            dropped[chain] = drop
    if dropped:
        structure.deduplicate_entities()
    return dropped


def _is_water(name: str) -> bool:
    info = gemmi.find_tabulated_residue(name)
    return info is not None and info.is_water()


def read_ent_string(text: str) -> GSASEnt:
    """
    Read a GSAS ``.ENT`` file from a string, as :func:`gemmi.read_pdb_string`.

    Records after which gemmi would read no atoms, without an error, are left out (see :attr:`GSASEnt.skipped`):
    ``END`` records before the last atom record, e.g. ``END OF HEADER``, since gemmi stops at the first ``END``; and
    empty ``DBREF`` records (gemmi 0.7.5). Waters and ligands that GSAS2PDB lists in ``SEQRES`` are dropped from the
    sequences (see :attr:`GSASEnt.seqres_dropped`).

    :raises ValueError: if gemmi can't read the file, or doesn't read every ``ATOM``/``HETATM`` record
    """
    lines = text.splitlines()
    at = _atom_records(lines)
    last = at[-1] if at else 0
    skip = {i for i, line in enumerate(lines) if (i < last and _is_end(line)) or _is_empty_dbref(line)}
    skipped = [(i + 1, lines[i].rstrip()) for i in sorted(skip)]
    lines = [line for i, line in enumerate(lines) if i not in skip]
    try:
        structure = gemmi.read_pdb_string('\n'.join(lines) + '\n')
    except RuntimeError as e:  # gemmi's error for a malformed record
        raise ValueError(str(e)) from e
    _check_atoms(lines, structure)
    structure.setup_entities()
    seqres_dropped = _trim_seqres(structure)
    remarks = list(structure.raw_remarks)
    restraints, remark250 = _read_remark250(remarks)
    return GSASEnt(
        structure=structure,
        sigatm=_read_sigatm(text),
        restraints=restraints,
        remark250=remark250,
        remark250_text=[line[10:].rstrip() for line in remarks if line.startswith('REMARK 250')],
        skipped=skipped,
        seqres_dropped=seqres_dropped,
    )


def read_ent(path: str | Path) -> GSASEnt:
    """Read a GSAS ``.ENT`` file, as :func:`gemmi.read_pdb`; GSAS writes latin-1."""
    path = Path(path)
    ent = read_ent_string(path.read_text(encoding='latin-1'))
    ent.structure.name = path.stem
    return ent
