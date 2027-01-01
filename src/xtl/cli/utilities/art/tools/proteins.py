"""
Make ``assets/art/molecules/proteins.json``, the points that :mod:`xtl.cli.utilities.art.proteins` draws, from entries of
the PDB. To add a protein, add it to :data:`SOURCES`. It needs a connection to https://files.rcsb.org:

    python -m xtl.cli.utilities.art.tools.proteins
    python -m xtl.cli.utilities.art.tools.proteins --show     # also print each protein
"""

from argparse import ArgumentParser
from base64 import b85encode
from dataclasses import dataclass, field
import json
import math
from random import Random

import numpy as np

from xtl.cli.utilities.art.physics import turn
from xtl.cli.utilities.art.proteins import DATA, Protein, draw_protein, get_proteins, make_surface
from xtl.cli.utilities.art.tools import download


@dataclass
class Source:
    """
    How to draw an entry of the PDB.
    """

    name: str
    pdb_id: str
    view: str
    """``ligand`` (the one that shows the most of it), ``flat`` (along the shortest axis), ``top`` or ``side`` (along or
    across the symmetry axis), or ``fivefold``"""

    strong: str = ''
    """The chains with the strong color, or ``short`` for the shorter ones, or ``fivefold`` for what is around these axes"""

    ligand: str = ''
    """The name of a residue, or the numbers of residues whose side chains are shown as one"""

    assembly: int = 0
    """Which biological assembly to build from ``REMARK 350``. 0 for what is in the file"""

    residues_per_bead: int = 1
    max_distance: float = math.inf
    """Leave out protein that is further away from the center, in Å, e.g. loose tails"""

    options: dict[str, float] = field(default_factory=dict)
    """Other fields of `Protein`"""


SOURCES = [
    Source('lysozyme', '1LYZ', 'ligand', ligand='35,52', options={'turn': 12}),
    Source('myoglobin', '1MBO', 'ligand', ligand='HEM'),
    Source('hemoglobin', '4HHB', 'flat', strong='BD', residues_per_bead=2),
    Source('streptavidin', '1STP', 'ligand', ligand='BTN'),
    Source('antibody', '1IGT', 'flat', strong='BD', residues_per_bead=3),
    Source('proteasome', '1PMA', 'side', strong='short', residues_per_bead=6),
    Source('insulin', '4INS', 'top', strong='CD', ligand='ZN', assembly=3),
    Source('nucleosome', '1AOI', 'flat', strong='IJ', residues_per_bead=2, max_distance=50),
    Source('sliding clamp', '2POL', 'flat', strong='B', residues_per_bead=2),
    Source(
        'virus capsid', '2BUK', 'fivefold', strong='fivefold', assembly=1, residues_per_bead=5,
        options={'min_radius': 2.1, 'smoothness': 0.5},
    ),
]  # fmt: skip


def read_assembly(text: str, number: int) -> list[np.ndarray]:
    """The operators (3 x 4) of an assembly."""
    rows, is_it = [], False
    for line in text.splitlines():
        if line.startswith('REMARK 350 BIOMOLECULE:'):
            is_it = int(line.split(':')[1].split(',')[0]) == number
        elif is_it and line.startswith('REMARK 350   BIOMT'):
            rows.append([float(value) for value in line.split()[4:8]])
    return [np.array(rows[i : i + 3]) for i in range(0, len(rows), 3)] if number else [np.eye(3, 4)]


def read_atoms(text: str, source: Source) -> tuple[list[tuple[str, np.ndarray]], np.ndarray]:
    """The chain and position of each bead, and the atoms of the ligand."""
    residues: dict[tuple[str, str], list[list[float]]] = {}
    ligand = []
    numbers = source.ligand.split(',')
    for line in text.splitlines():
        if line.startswith('ENDMDL'):
            break
        if not line.startswith(('ATOM', 'HETATM')):
            continue
        atom, residue, chain, number = line[12:16].strip(), line[17:20].strip(), line[21], line[22:26].strip()
        position = [float(line[i : i + 8]) for i in (30, 38, 46)]
        if line.startswith('HETATM'):
            if residue == source.ligand:
                ligand.append(position)
            continue
        residues.setdefault((chain, line[22:27]), []).append(position)
        if number in numbers and atom not in ('N', 'C', 'O'):
            ligand.append(position)
    beads = []
    for chain in dict.fromkeys(chain for chain, _ in residues):
        centers = [np.mean(atoms, axis=0) for (c, _), atoms in residues.items() if c == chain]
        n = source.residues_per_bead if len(centers) > source.residues_per_bead else 1
        beads += [(chain, np.mean(centers[i : i + n], axis=0)) for i in range(0, len(centers), n)]
    return beads, np.array(ligand).reshape(-1, 3)


def find_fivefold_axes(operators: list[np.ndarray]) -> np.ndarray:
    axes = []
    for rotation in (operator[:, :3] for operator in operators):
        if abs(np.trace(rotation) - (1 + 2 * math.cos(math.tau / 5))) < 0.01:
            values, vectors = np.linalg.eig(rotation)
            axis = np.real(vectors[:, np.argmin(abs(values - 1))])
            axes += [axis, -axis]
    return np.array(axes)


def look_along(axis: np.ndarray) -> np.ndarray:
    """A rotation that turns an axis to the viewer."""
    z = axis / np.linalg.norm(axis)
    x = np.cross((0.3, 0.9, 0.1), z)
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(z, x), z])


def find_view(source: Source, beads: np.ndarray, ligand: np.ndarray, fivefold: np.ndarray) -> np.ndarray:
    """A rotation to x (right), y (up) and z (towards the viewer)."""
    if source.view == 'fivefold':
        return look_along(fivefold[0])
    if source.view == 'ligand':
        rng, best = np.random.default_rng(1), (-1, np.eye(3))
        for _ in range(150):
            view = look_along(rng.normal(size=3))
            protein = Protein('', '', to_screen(beads @ view.T), [], to_screen(ligand @ view.T))
            best = max(
                best, (len(make_surface(protein, protein.beads, protein.ligand).ligand), view), key=lambda v: v[0]
            )
        return best[1]
    moments, axes = np.linalg.eigh(beads.T @ beads)  # from the shortest to the longest axis
    order = [2, 1, 0]
    if source.view in ('top', 'side'):
        # The symmetry axis is the one whose length differs from the other two
        unique = 0 if moments[1] - moments[0] > moments[2] - moments[1] else 2
        first, second = (i for i in range(3) if i != unique)
        order = [first, second, unique] if source.view == 'top' else [first, unique, second]
    view = axes[:, order].T
    # NB: The axes can also be a mirror image, which would turn L into D amino acids
    return view if np.linalg.det(view) > 0 else view * [[1], [-1], [1]]


def to_screen(points: np.ndarray) -> list[tuple[float, float, float]]:
    """From y up to y down. Without this, all proteins would be mirror images."""
    return [(float(x), float(-y), float(z)) for x, y, z in points]


def find_visible(protein: Protein) -> list[int]:
    """The beads that are seen in any of many turns."""
    visible, rng = set(), Random(1)
    for i in range(60):
        tilt = math.radians(protein.turn) * (i % 4) / 3
        beads = turn(protein.beads, tilt, rng.uniform(0, math.tau), 0)
        visible.update(make_surface(protein, beads, []).beads.values())
    return sorted(visible)


def make_entry(source: Source) -> dict[str, object]:
    text = download(f'download/{source.pdb_id}.pdb')
    operators = read_assembly(text, source.assembly)
    beads, ligand = read_atoms(text, source)
    chains = [chain for _ in operators for chain, _ in beads]
    positions = np.array([operator[:, :3] @ p + operator[:, 3] for operator in operators for _, p in beads])
    # NB: The center isn't always at the origin, e.g. not for the virus
    center = positions.mean(axis=0)
    positions, ligand = positions - center, ligand - center

    fivefold = find_fivefold_axes(operators)
    lengths = {chain: chains.count(chain) for chain in chains}
    if source.strong == 'short':
        is_strong = np.array([2 * lengths[chain] < min(lengths.values()) + max(lengths.values()) for chain in chains])
    elif source.strong == 'fivefold':
        cosines = (positions @ fivefold.T).max(axis=1) / np.linalg.norm(positions, axis=1)
        is_strong = cosines > math.cos(math.radians(17.5))
    else:
        is_strong = np.array([chain in source.strong for chain in chains])
    keep = is_strong | (np.linalg.norm(positions, axis=1) < source.max_distance)
    positions, is_strong = positions[keep], is_strong[keep]

    view = find_view(source, positions, ligand, fivefold)
    order = np.argsort(is_strong, kind='stable')
    points, is_strong = to_screen(positions[order] @ view.T), is_strong[order]
    protein = Protein(source.name, source.pdb_id, points, [], to_screen(ligand @ view.T), **source.options)
    visible = find_visible(protein)
    points = [points[i] for i in visible]

    step = max(0.2, math.ceil(max(abs(value) for point in points for value in point) / 127 * 100) / 100)
    encode = lambda points: b85encode(bytes(round(value / step) + 128 for point in points for value in point)).decode()
    weak = int(len(visible) - is_strong[visible].sum())
    entry = {'name': source.name, 'pdb_id': source.pdb_id, **source.options, 'step': step, 'weak': weak}
    return {**entry, 'beads': encode(points), 'ligand': encode(protein.ligand)}


def main() -> None:
    parser = ArgumentParser(description='Make the points for the pictures of proteins from entries of the PDB')
    parser.add_argument('--show', action='store_true', help='print each protein')
    args = parser.parse_args()
    entries = [make_entry(source) for source in SOURCES]
    text = '[\n' + ',\n'.join(json.dumps(entry) for entry in entries) + '\n]\n'
    DATA.write_text(text, encoding='utf-8', newline='\n')
    for protein in get_proteins().values():
        print(f'{protein.name} ({protein.pdb_id}): {len(protein.beads)} beads, {len(protein.ligand)} atoms of a ligand')
        if args.show:
            _, lines = draw_protein(Random('1'), pdb_id=protein.pdb_id)
            print('\n'.join(''.join(cell.character for cell in line) for line in lines))
    print(f'Wrote {DATA} ({DATA.stat().st_size / 1000:.1f} kB)')


if __name__ == '__main__':
    main()
