``xtl.deposition``
==================

``xtl.deposition`` prepares the files that a structure archive, such as the PDB, takes at deposition, from the
output of the program that refined the structure. It never submits anything: it stops at a package ready for upload,
and the deposition itself stays with you.

.. toctree::
   :maxdepth: 1
   :caption: Guides

   gsas_to_onedep.rst

Sources and targets
-------------------
A deposition goes from a *source*, the program whose files are read, to a *target*, the archive and method the files
are written for:

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Source
     - Reads
   * - ``gsas``
     - A GSAS/EXPGUI powder refinement: the pdCIF from GSAS2CIF, the listing (``EXPNAM.LST``) and the PDB file from
       GSAS2PDB

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Target
     - Writes
   * - ``pdb.mx``
     - A crystallographic entry for the PDB, through OneDep: a PDBx/mmCIF model file (``model.cif``) and a
       structure-factor file (``sf.cif``)

A source reads its files into neutral models of the structure, the datasets and the refinement, and a target writes
the archive's files from those models, so any source can feed any target that needs no more than the source gives.
``xtl.deposition targets`` lists the installed targets and the sources that fit each one.

The deposition directory
------------------------
Each deposition lives in a directory of its own, which ``init`` creates:

.. code-block:: text

   my-deposition/
       deposition.toml   what is deposited where, from which files, and what the files don't say
       out/              the files built for the archive, and the package for upload
       report.txt        what the last step found, for people
       report.json       the same, for programs
       manifest.json     what was built from what, and how each step went

The input files stay where they are: ``deposition.toml`` refers to them by path. Every step after ``init`` takes only
the directory.

The steps
---------

.. code-block:: console

   $ xtl.deposition init TARGET SOURCE FILE... -o my-deposition
   $ xtl.deposition check my-deposition
   $ xtl.deposition build my-deposition
   $ xtl.deposition validate my-deposition
   $ xtl.deposition bundle my-deposition

``init``
   Recognises the input files by their contents (or takes them from flags, one per kind of file, *e.g.*
   ``--pdcif``), reads them, and writes ``deposition.toml``, filled in with what the files say. ``init TARGET SOURCE
   --help`` lists the flags and options of a pair.

``check``
   Reads the input files again and checks them against each other and against the TOML, without writing anything.

``build``
   Checks as ``check`` does and, if that passes, writes the archive's files into ``out/``.

``validate``
   Checks the built files, *e.g.* against the archive's dictionary (see `Validation`_).

``bundle``
   Packages the built files for upload, once ``validate`` has passed.

``validate`` and ``bundle`` refuse to run when an input file, the TOML or a built file has changed since the last
``build``: run ``build`` again first. Every step writes ``report.txt`` and ``report.json``, and records how it went in
``manifest.json``, with the checksums of the files and the versions of the software.

``deposition.toml``
-------------------
The TOML has four tables:

``[deposition]``
   The target, the source and the input files; written by ``init``.

``[source]``
   The source's options, *e.g.* how the ``gsas`` source estimates σ(F²).

``[target]``
   What the input files don't say, *e.g.* where each dataset was measured, and how the target writes its files.
   ``init`` writes every field with its description as a comment; values it could find in the files are filled in,
   with where they came from, and values it could only guess are written commented out, as suggestions to confirm.
   Values read from the files always win over typed ones, and a disagreement is reported.

``[[waive]]``
   Findings you accept, each with a reason (see below).

Findings and waivers
--------------------
Each step reports *findings*, each with a severity, a code and what it's about:

.. code-block:: text

   WARNING ddl2.deposition_vocabulary (model.cif:_diffrn_source.pdbx_synchrotron_beamline): ID31 is not one of the
           allowed values (251 allowed) (block xxxx, line 104)

A step fails on an error; with ``--strict``, it fails on a warning too. A finding you've looked at and accept is
waived in the TOML, with a reason; ``code`` and ``where`` take shell-style wildcards:

.. code-block:: toml

   [[waive]]
   code = "ddl2.deposition_vocabulary"
   where = "model.cif:_diffrn_source.*"
   reason = "ID31 isn't in OneDep's list of beamlines yet"

Waived findings stay in the report, with their reason, and a waiver that no longer matches anything is reported too.
A target also waives some findings by default, for things its files do on purpose; these are marked ``waived by
default`` in the report.

.. _deposition-validation:

Validation
----------
``validate`` checks the built files against the archive's dictionary or schema. For ``pdb.mx``, that is the
PDBx/mmCIF dictionary as wwPDB currently releases it (``mmcif_pdbx_v50.dic``), with OneDep's own lists of allowed
values (*e.g.* beamlines) and expected ranges, which are reported as warnings.

The dictionary is downloaded the first time and kept in xtl's cache directory, and downloaded again after 30 days; if
that fails, *e.g.* offline, the cached copy is used, with a warning. The report says which dictionary and which
version was used, and the manifest records it:

.. code-block:: text

   INFO    deposition.schema (mmcif_pdbx_v50): PDBx/mmCIF dictionary mmcif_pdbx_v50 5.420, downloaded from
           https://mmcif.wwpdb.org/dictionaries/ascii/mmcif_pdbx_v50.dic on 2026-12-12, cached at ...

To use a local copy instead, *e.g.* on a machine without internet access or to check against a given release, pass
it with ``--schema``:

.. code-block:: console

   $ xtl.deposition validate my-deposition --schema path/to/mmcif_pdbx_v50.dic
