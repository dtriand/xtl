"""
Make ``assets/art/molecules/amino_acids.json``, the atoms and bonds of the standard amino acids, from their entries in
the chemical component dictionary of the PDB. It needs gemmi and a connection to https://files.rcsb.org:

    python -m xtl.cli.utilities.art.tools.amino_acids
"""

import json

import gemmi
import numpy as np

from xtl.assets import ASSETS
from xtl.cli.utilities.art.tools import download

CODES = (
    *('ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE'),
    *('LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'),
)
OUTPUT = ASSETS / 'art' / 'molecules' / 'amino_acids.json'


def read_component(text: str) -> tuple[dict[str, np.ndarray], list[tuple[str, str]]]:
    """
    The ideal positions of the atoms by name, and the bonds between them. Without hydrogens, and without the oxygen that
    is lost in a chain.

    :param text: The CIF file of a component.
    """
    block = gemmi.cif.read_string(text).sole_block()
    coordinates = [f'pdbx_model_Cartn_{axis}_ideal' for axis in 'xyz']
    atoms = {
        row.str(0): np.array([float(row[i]) for i in (2, 3, 4)])
        for row in block.find('_chem_comp_atom.', ['atom_id', 'type_symbol', *coordinates])
        if row[1] != 'H' and row.str(0) != 'OXT'
    }
    bonds = [(row.str(0), row.str(1)) for row in block.find('_chem_comp_bond.', ['atom_id_1', 'atom_id_2'])]
    return atoms, [bond for bond in bonds if {*bond} <= atoms.keys()]


def find_view(atoms: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    Turn a residue so that its longest axis is horizontal, its shortest one towards the viewer, and its nitrogen on the
    upper left.

    :return: The positions to the right, down, and towards the viewer.
    """
    positions = np.array(list(atoms.values()))
    positions -= positions.mean(axis=0)
    _, axes = np.linalg.eigh(positions.T @ positions)  # from the shortest to the longest axis
    nitrogen = positions[list(atoms).index('N')]
    right, up = axes[:, 2], axes[:, 1]
    right = right if nitrogen @ right < 0 else -right
    up = up if nitrogen @ up > 0 else -up
    # NB: With `cross`, it is never a mirror image, which would be a D amino acid
    return dict(zip(atoms, positions @ np.array([right, -up, np.cross(right, up)]).T))


def main() -> None:
    lines = []
    for code in CODES:
        atoms, bonds = read_component(download(f'ligands/download/{code}.cif'))
        positions = {name: [round(float(value), 2) for value in atom] for name, atom in find_view(atoms).items()}
        lines.append(f'{json.dumps(code.capitalize())}: {json.dumps({"atoms": positions, "bonds": bonds})}')
        print(f'{code}: {len(atoms)} atoms, {len(bonds)} bonds')
    OUTPUT.write_text('{\n' + ',\n'.join(lines) + '\n}\n', encoding='utf-8', newline='\n')
    print(f'Wrote {OUTPUT} ({OUTPUT.stat().st_size / 1000:.1f} kB)')


if __name__ == '__main__':
    main()
