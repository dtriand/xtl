"""
Deposition of data to archives such as the PDB, prepared from the files of the programs that produced it.

Sources read a program's files into neutral domain models, and targets build an archive's files from those models,
so each program and each archive needs one adapter rather than one per pair.

* :mod:`.core` -- the workflow, independent of any source or target
"""
