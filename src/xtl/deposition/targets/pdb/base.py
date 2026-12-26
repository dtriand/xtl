"""
What the PDB's targets share: the PDBx/mmCIF model file of a structure, categories written from the models' item
annotations, and the bundle for upload to OneDep.
"""

import math
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from xtl.deposition.core.artifacts import Artifact
from xtl.deposition.core.resources import Resource, cif_dictionary_version
from xtl.deposition.models.fields import category, item_values
from xtl.deposition.models.diffraction import CellSU, Reflections
from xtl.deposition.models.refinement import Software
from xtl.deposition.models.structure import AtomKey, Structure
from xtl.shared.dependencies import requires_extra
from xtl_core.options import Options

with requires_extra('extra'):
    import gemmi

__all__ = [
    'ENTRY_ID',
    'PDBX_DICTIONARY',
    'bundle_zip',
    'cell_items',
    'cif_value',
    'items_by_category',
    'model_document',
    'percent_observed',
    'remark_text',
    'set_rows',
    'significant_digits',
    'software_rows',
    'write_cif',
]

ENTRY_ID = 'xxxx'
"""The default entry id in the files, until OneDep gives the real one"""

PDBX_DICTIONARY = Resource(
    name='mmcif_pdbx_v50',
    description='PDBx/mmCIF dictionary',
    url='https://mmcif.wwpdb.org/dictionaries/ascii/mmcif_pdbx_v50.dic',
    filename='mmcif_pdbx_v50.dic',
    version=cif_dictionary_version,
)
"""The PDBx/mmCIF dictionary, as wwPDB currently releases it"""

# Pair values start in this column, and loop columns are aligned up to this width, as in PDB files
_PAIR_COLUMN = 40
_LOOP_COLUMN_WIDTH = 40

# Enough for the values of any file read, e.g. an F² of 12345678.91, while values computed from them, e.g. σ = √F²,
# don't get all 17 digits of a double
_SIGNIFICANT_DIGITS = 10

_CELL_ITEMS = ('length_a', 'length_b', 'length_c', 'angle_alpha', 'angle_beta', 'angle_gamma')


def cif_value(value: Any, digits: int = _SIGNIFICANT_DIGITS) -> str | None:
    """
    A value as mmCIF text; ``None`` (written ``?``) for a missing or NaN value.

    Numbers are written without an exponent, in the fewest digits that give the value back, up to ``digits``
    significant ones: a value read from a file is written as it was there, e.g. ``1772725.5``.
    """
    if value is None or (isinstance(value, (float, np.floating)) and math.isnan(value)):
        return None
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, (float, np.floating)):
        return np.format_float_positional(value, precision=digits, unique=True, fractional=False, trim='-')
    return str(value)


def significant_digits(text: str) -> int:
    """The significant digits of a number as written, e.g. 8 for ``234888.83`` and 3 for ``-0.0125``."""
    digits = text.lstrip('+-').replace('.', '').lstrip('0')
    return max(len(digits), 1)


def cell_items(cell: gemmi.UnitCell, su: CellSU | None = None, volume_su: float | None = None) -> dict[str, str]:
    """
    The :mmcif-category:`cell` items of a unit cell: its parameters and :mmcif:`_cell.volume`, each followed by its
    esd (e.g. :mmcif:`_cell.length_a_esd`) where it has one. The esd is rounded to two significant digits, and the
    value to as many decimals; one without an esd (a parameter fixed by symmetry, or not refined) has no esd item, and
    the volume then has one decimal.
    """
    items = {}
    values = (*zip(_CELL_ITEMS, cell.parameters, su or (None,) * 6), ('volume', cell.volume, volume_su))
    for name, value, esd in values:
        if not esd:
            items[name] = cast(str, cif_value(round(float(value), 1) if name == 'volume' else float(value)))
            continue
        decimals = max(0, 1 - math.floor(math.log10(esd)))
        items[name] = cast(str, cif_value(round(float(value), decimals)))
        items[f'{name}_esd'] = cast(str, cif_value(round(float(esd), decimals)))
    return items


def items_by_category(instance: Options) -> dict[str, dict[str, Any]]:
    """An instance's annotated mmCIF items, by category and then by item name without the category."""
    rows: dict[str, dict[str, Any]] = {}
    for item, value in item_values(instance, 'mmcif').items():
        rows.setdefault(category(item), {})[item.partition('.')[2]] = value
    return rows


def set_rows(block: gemmi.cif.Block, name: str, rows: Sequence[Mapping[str, Any]]) -> None:
    """
    Write a category as rows, e.g. ``_diffrn`` with one row per dataset; replaces the category if it's there.

    :param name: the category, e.g. ``_diffrn``
    :param rows: items by name without the category; an item missing from a row is written ``?``
    """
    if not rows:
        return
    if len(rows) == 1:  # as pairs, not a loop of one row
        block.set_pairs(f'{name}.', {key: cif_value(value) for key, value in rows[0].items()})
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    block.set_mmcif_category(f'{name}.', {c: [cif_value(row.get(c)) for row in rows] for c in columns})


def model_document(structure: Structure, entry_id: str = ENTRY_ID) -> gemmi.cif.Document:
    """
    The model file of a structure, as gemmi writes it, with the coordinate esds gemmi has no place for.

    The structure isn't changed: gemmi writes from a copy named ``entry_id``.

    :param entry_id: the name of the data block, and the :mmcif:`_entry.id`
    """
    st = structure.atoms.clone()
    st.name = entry_id
    st.info['_entry.id'] = entry_id
    # The HEADER's classification is free text: keywords, rather than one of the terms of pdbx_keywords
    if '_struct_keywords.pdbx_keywords' in st.info:
        st.info['_struct_keywords.text'] = st.info['_struct_keywords.pdbx_keywords']
        del st.info['_struct_keywords.pdbx_keywords']
    _order_entities(st)
    _pdb_ids(st)
    # The residues numbered along their entity's sequence, which _atom_site.label_seq_id refers to
    st.assign_label_seq_id()
    # With the author's residue and atom names in _atom_site too, as the PDB has them
    groups = gemmi.MmcifOutputGroups(True)
    groups.auth_all = True
    document = st.make_mmcif_document(groups)
    _add_schemes(document.sole_block(), st)
    # The cell as refined, with its esds, rather than as gemmi rounds it
    _replace_cell(
        document.sole_block(),
        cell_items(structure.unit_cell, structure.unit_cell_su, structure.unit_cell_volume_su),
    )
    if structure.esds:
        _add_esds(document.sole_block(), structure)
    return document


def _replace_cell(block: gemmi.cif.Block, items: Mapping[str, str]) -> None:
    """
    gemmi's :mmcif-category:`cell` pairs with ``items`` in place of its parameters: ``entry_id``, the items, then the
    rest gemmi wrote (``Z_PDB``), where the category was. New pairs would go after the category's last one otherwise.
    """
    written = block.get_mmcif_category('_cell.', raw=True)
    position = block.get_index('_cell.entry_id')
    block.find_mmcif_category('_cell.').erase()
    entry_id = {'entry_id': written['entry_id'][0]} if 'entry_id' in written else {}
    rest = {name: values[0] for name, values in written.items() if name != 'entry_id' and name not in items}
    for i, (name, value) in enumerate((entry_id | dict(items) | rest).items()):
        block.set_pair(f'_cell.{name}', value)
        if position >= 0:
            block.move_item(sum(1 for _ in block) - 1, position + i)


def _type_rank(entity_type: gemmi.EntityType) -> int:
    """Polymers first, then branched entities, then non-polymers (ligands, ions), and water last."""
    return {gemmi.EntityType.Polymer: 0, gemmi.EntityType.Branched: 1, gemmi.EntityType.Water: 3}.get(entity_type, 2)


def _order_entities(st: gemmi.Structure) -> None:
    """The entities as the PDB orders them: polymers, branched, non-polymers, water; in their order within a type."""
    snapshot = st.clone()  # gemmi copies an entity into the list, from one that stays alive meanwhile
    ordered = sorted(snapshot.entities, key=lambda e: _type_rank(e.entity_type))
    st.entities.clear()
    for entity in ordered:
        st.entities.append(entity)


def _pdb_ids(st: gemmi.Structure) -> None:
    """
    Entities numbered 1, 2, 3… in their order, and subchains named A, B, C…: those of polymers, then of non-polymers,
    then of waters, each in the order they first appear, as the PDB has them; instead of the names gemmi gives
    (``ZN!``, ``water``, ``Axp``). Values are changed in place, nothing is added.
    """
    entities = {entity.name: str(i) for i, entity in enumerate(st.entities, 1)}
    rank = {s: _type_rank(entity.entity_type) for entity in st.entities for s in entity.subchains}
    first_seen = list(dict.fromkeys(residue.subchain for chain in st[0] for residue in chain))
    ordered = sorted(first_seen, key=lambda s: rank.get(s, 2))
    subchains = {s: _asym_id(i) for i, s in enumerate(ordered)}
    for entity in st.entities:
        entity.name = entities[entity.name]
        entity.subchains = [subchains.get(s, s) for s in entity.subchains]
    for model in st:
        for chain in model:
            for residue in chain:
                residue.subchain = subchains.get(residue.subchain, residue.subchain)
                residue.entity_id = entities.get(residue.entity_id, residue.entity_id)


def _add_schemes(block: gemmi.cif.Block, st: gemmi.Structure) -> None:
    """
    What gemmi doesn't write about the entities, after the entity categories: :mmcif-category:`pdbx_entity_nonpoly`,
    the chemical component of each non-polymer and water entity (named ``water`` for water, and left for OneDep for
    the others); :mmcif-category:`pdbx_poly_seq_scheme`, a row per position of each polymer's sequence with the
    author's chain and number of the residue there (``?`` for one not in the model); and
    :mmcif-category:`pdbx_nonpoly_scheme`, a row per molecule with its author's chain and number.
    """
    if not len(st):
        return
    entity_rows, nonpoly_rows = _nonpoly_rows(st)
    position = 1 + max(i for i, item in enumerate(block) if _item_category(item) in _ENTITY_CATEGORIES)
    for name, rows in (
        ('_pdbx_entity_nonpoly', entity_rows),
        ('_pdbx_poly_seq_scheme', _poly_seq_rows(st)),
        ('_pdbx_nonpoly_scheme', nonpoly_rows),
    ):
        if not rows:
            continue
        set_rows(block, name, rows)
        # set_rows adds the category at the end of the block: move it to its place
        for i in [i for i, item in enumerate(block) if _item_category(item) == name]:
            block.move_item(i, position)
            position += 1


def _poly_seq_rows(st: gemmi.Structure) -> list[dict[str, Any]]:
    """The rows of :mmcif-category:`pdbx_poly_seq_scheme`, by asym and position in the sequence."""
    rows = []
    chains = {residue.subchain: chain.name for chain in st[0] for residue in chain}
    for entity in st.entities:
        if entity.entity_type != gemmi.EntityType.Polymer or not entity.full_sequence:
            continue
        for asym in sorted(entity.subchains, key=_asym_order):
            observed = {
                residue.label_seq: residue
                for chain in st[0]
                for residue in chain
                if residue.subchain == asym and residue.label_seq is not None
            }
            for num, names in enumerate(entity.full_sequence, 1):
                mon_id = names.split(',')[0]  # the first of a microheterogeneity
                residue = observed.get(num)
                rows.append(
                    {
                        'asym_id': asym,
                        'entity_id': entity.name,
                        'seq_id': num,
                        'mon_id': mon_id,
                        'ndb_seq_num': num,
                        'pdb_seq_num': residue.seqid.num if residue else None,
                        'auth_seq_num': residue.seqid.num if residue else None,
                        'pdb_mon_id': residue.name if residue else None,
                        'auth_mon_id': residue.name if residue else None,
                        'pdb_strand_id': chains.get(asym),
                        # As gemmi writes _atom_site.pdbx_PDB_ins_code, which this refers to: ? for none
                        'pdb_ins_code': (residue.seqid.icode.strip() or None) if residue else None,
                        'hetero': 'n',
                    }
                )
    return rows


def _nonpoly_rows(st: gemmi.Structure) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The rows of :mmcif-category:`pdbx_entity_nonpoly` and :mmcif-category:`pdbx_nonpoly_scheme`."""
    nonpoly = {
        entity.name: entity
        for entity in st.entities
        if entity.entity_type in (gemmi.EntityType.NonPolymer, gemmi.EntityType.Water)
    }
    # A residue's entity, by its subchain: residues read from a PDB file have no entity id of their own
    entity_of = {s: name for name, entity in nonpoly.items() for s in entity.subchains}
    residues = [(chain, residue) for chain in st[0] for residue in chain if residue.subchain in entity_of]
    comp_ids: dict[str, list[str]] = {}
    for _, residue in residues:
        names = comp_ids.setdefault(entity_of[residue.subchain], [])
        if residue.name not in names:
            names.append(residue.name)
    entity_rows = [
        {
            'entity_id': name,
            'name': 'water' if entity.entity_type == gemmi.EntityType.Water else None,
            'comp_id': comp_ids[name][0],
        }
        for name, entity in nonpoly.items()
        if len(comp_ids.get(name, [])) == 1  # a non-polymer entity is one component; gemmi makes them so
    ]
    # Molecules numbered from 1 within each asym, as the PDB has them (its waters share an asym)
    numbers: dict[str, int] = {}
    scheme_rows = []
    for chain, residue in sorted(residues, key=lambda cr: _asym_order(cr[1].subchain)):
        numbers[residue.subchain] = numbers.get(residue.subchain, 0) + 1
        scheme_rows.append(
            {
                'asym_id': residue.subchain,
                'entity_id': entity_of[residue.subchain],
                'mon_id': residue.name,
                'ndb_seq_num': numbers[residue.subchain],
                'pdb_seq_num': residue.seqid.num,
                'auth_seq_num': residue.seqid.num,
                'pdb_mon_id': residue.name,
                'auth_mon_id': residue.name,
                'pdb_strand_id': chain.name,
                # As gemmi writes _atom_site.pdbx_PDB_ins_code, which this refers to: ? for none
                'pdb_ins_code': residue.seqid.icode.strip() or None,
            }
        )
    return entity_rows, scheme_rows


# The categories gemmi writes about entities, which those of the non-polymer entities go after
_ENTITY_CATEGORIES = ('_entity', '_entity_poly', '_entity_poly_seq')


def _asym_order(asym_id: str) -> tuple[int, str]:
    """A, B, …, Z, AA, … in that order."""
    return len(asym_id), asym_id


def _item_category(item: gemmi.cif.Item) -> str | None:
    tag = item.pair[0] if item.pair else item.loop.tags[0] if item.loop else None
    return None if tag is None else tag.partition('.')[0]


def _asym_id(n: int) -> str:
    """A, B, …, Z, AA, AB, … for 0, 1, …"""
    letters = ''
    n += 1
    while n:
        n, rest = divmod(n - 1, 26)
        letters = chr(ord('A') + rest) + letters
    return letters


def _add_esds(block: gemmi.cif.Block, structure: Structure) -> None:
    """``_atom_site.Cartn_x_esd`` and the like, matched to the rows by atom."""
    table = block.find_mmcif_category('_atom_site.')
    tags = [t.removeprefix('_atom_site.') for t in table.tags]
    columns = [list(table.column(i)) for i in range(table.width())]
    at = {name: tags.index(name) for name in ('auth_asym_id', 'auth_seq_id', 'pdbx_PDB_ins_code')}
    # gemmi writes the atom name once, as label_atom_id, unless the author's differs
    at['auth_atom_id'] = tags.index('auth_atom_id' if 'auth_atom_id' in tags else 'label_atom_id')
    altloc = tags.index('label_alt_id') if 'label_alt_id' in tags else None

    def plain(value: str) -> str:
        return '' if value in ('?', '.') else gemmi.cif.as_string(value)

    esd_columns: list[list[str]] = [[], [], []]
    for row in range(len(table)):
        key = AtomKey(
            plain(columns[at['auth_asym_id']][row]),
            int(columns[at['auth_seq_id']][row]),
            plain(columns[at['pdbx_PDB_ins_code']][row]),
            plain(columns[at['auth_atom_id']][row]),
            plain(columns[altloc][row]) if altloc is not None else '',
        )
        esd = structure.esd(key)
        for axis in range(3):
            esd_columns[axis].append('?' if esd is None else f'{esd.xyz[axis]:.3f}')
    loop = table.loop
    assert loop is not None  # _atom_site is always a loop
    loop.add_columns([f'_atom_site.Cartn_{axis}_esd' for axis in 'xyz'], '?')
    loop.set_all_values(columns + esd_columns)


def percent_observed(reflection_sets: Sequence[Reflections]) -> float | None:
    """
    The unique reflections with a measured F², as a percentage of those the space group allows in the d range of the
    reflections, as :mmcif:`_refine.ls_percent_reflns_obs` has it; over several sets of one crystal form, those
    measured in any; to one decimal. ``None`` without reflections.

    The range comes from the d spacings of the reflections' indices in the cell, not from rounded limits, so that the
    reflections at its ends count.

    :param reflection_sets: the reflections, with the cell and space group of the first
    """
    sets = [r for r in reflection_sets if r.no_reflections]
    if not sets:
        return None
    cell, group = sets[0].unit_cell, sets[0].space_group
    asu, ops = gemmi.ReciprocalAsu(group), group.operations()
    d = {tuple(int(v) for v in hkl): cell.calculate_d([int(v) for v in hkl]) for r in sets for hkl in r.hkls}
    d_high, d_low = min(d.values()), max(d.values())
    possible = len(gemmi.make_miller_array(cell, group, d_high * (1 - 1e-9), d_low * (1 + 1e-9), True))
    observed = {
        tuple(asu.to_asu([int(v) for v in hkl], ops)[0])
        for r in sets
        for hkl in r.hkls[np.isfinite(r.columns['F_squared_meas'])]
    }
    return round(100 * len(observed) / possible, 1) if possible else None


def remark_text(number: int, lines: Sequence[str]) -> str:
    """
    PDB ``REMARK`` records as the text of :mmcif:`_pdbx_database_remark.text`: ``REMARK nnn`` and each line, padded to
    the 80 columns of a PDB record, and indented so that the records line up behind the text field's opening ``;``.

    :param number: the remark's number, e.g. 250
    :param lines: what follows the record name, a line each
    """
    records = [f'REMARK {number:3d}{line}'.ljust(80) for line in lines]
    return '  ' + '\n   '.join(records)


def software_rows(software: Iterable[Software]) -> list[dict[str, Any]]:
    """The rows of ``_software``, numbered."""
    return [{**items_by_category(s)['_software'], 'pdbx_ordinal': i} for i, s in enumerate(software, 1)]


def write_cif(document: gemmi.cif.Document, path: Path) -> None:
    """
    Write a document as PDB files look: a ``#`` line between categories, pair values in one column, and the columns
    of loops aligned; UTF-8, with LF line ends. Empty loops are left out: gemmi writes some (e.g. ``_struct_conn``
    without connections), which would leave only their ``#`` lines.
    """
    for block in document:
        empty = [item.loop.tags[0].partition('.')[0] + '.' for item in block if item.loop and item.loop.length() == 0]
        for prefix in empty:
            block.find_mmcif_category(prefix).erase()
    options = gemmi.cif.WriteOptions()
    options.misuse_hash = True
    options.align_pairs = _PAIR_COLUMN
    options.align_loops = _LOOP_COLUMN_WIDTH
    # LF line ends on every platform: gemmi's write_file() writes CRLF on Windows, which ends up inside multi-line
    #  values, where the dictionary's types don't allow a carriage return
    Path(path).write_bytes(document.as_string(options).encode('utf-8'))


def bundle_zip(artifacts: Sequence[Artifact], path: Path) -> Artifact:
    """The built files in a zip, by their names, for upload."""
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for artifact in artifacts:
            z.write(artifact.path, arcname=artifact.path.name)
    return Artifact.from_file(path, 'bundle')
