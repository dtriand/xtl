"""
The PDB's targets, one per method, sharing what every PDB entry has (:mod:`.base`).

* :mod:`.mx`: ``pdb.mx``, crystallography (powder diffraction so far)
"""

from xtl.deposition.targets.pdb.mx import PDBMXTarget

__all__ = ['PDBMXTarget']
