GSAS to OneDep
==============

This guide prepares the files of a macromolecular powder diffraction refinement in GSAS/EXPGUI for deposition to `wwPDB
OneDep <https://deposit.wwpdb.org/>`_. Currently, only single-phase, constant-wavelength data are supported.
Multi-dataset refinements are supported. See :doc:`index` for more details on how depositions work.

1. Export the files from GSAS
-----------------------------
The ``gsas`` source reads three files that GSAS writes for an experiment, ``EXPNAM.EXP``:

.. list-table::
   :header-rows: 1
   :widths: 20 25 55

   * - File
     - Written by
     - Holds
   * - pdCIF (``.CIF``)
     - GSAS2CIF
     - The last refinement state: the phase, and for each histogram its wavelengths, profile and reflections with
       their extracted F², and the R factors
   * - Listing (``EXPNAM.LST``)
     - every GSAS program
     - The record of each run; the source reads the last GENLES run, for the number of observations and the χ² of
       each kind of restraint, and to check that the pdCIF is from it
   * - PDB file (``.ENT``)
     - GSAS2PDB
     - The model: atoms, sequences (``SEQRES``), coordinate esds (``SIGATM``), and the restraint statistics of
       ``REMARK 250``

Export them right after the final refinement, in this order. The programs take the experiment name; EXPGUI runs the
same programs from its menus.

#. **Finish the refinement with GENLES.** The last GENLES run is the one deposited. GSAS writes coordinate esds only
   for the parameters refined in that run: if its last run refined only profile, background and scale parameters,
   the files have no coordinate esds. To deposit them, end with a run that refines the atom positions.

#. **Run DISAGL, then GSAS2CIF.** GSAS2CIF needs GENLES and then DISAGL to have run just before it. It writes the
   pdCIF, with a data block for the overall refinement, for each phase and for each histogram.

   .. code-block:: console

      $ genles EXPNAM
      $ disagl EXPNAM
      $ gsas2cif EXPNAM

#. **Run GSAS2PDB.** It is started without the experiment name and asks for it, and for what to write, through its
   menus; have it write the PDB file of the experiment.

   .. code-block:: console

      $ gsas2pdb

#. **Keep the listing.** ``EXPNAM.LST`` is in the experiment's directory already. GSAS adds to it with every run, and
   the source finds the last GENLES run in it.

The names of the files don't matter: ``init`` tells the three apart by their contents.

.. tip::
   Export the PDB file from the same refinement state as the pdCIF. If they differ, *e.g.* a PDB file written before
   the last GENLES run, the source reports it (``gsas.ent.other_state``), naming the atoms and the cell that differ.

2. Start the deposition
-----------------------
Give ``init`` the three files, in any order, and the directory to create:

.. code-block:: console

   $ xtl.deposition init pdb.mx gsas EXPNAM.CIF EXPNAM.LST EXPNAM.ENT -o my-deposition

or name each one with its flag, *e.g.* when ``init`` can't tell them apart:

.. code-block:: console

   $ xtl.deposition init pdb.mx gsas --pdcif EXPNAM.CIF --lst EXPNAM.LST --ent EXPNAM.ENT -o my-deposition

Optionally, specify ``--sigma`` to choose how σ(F²) will be estimated (see :ref:`gsas-sigma`). By default,
sigmas are estimated from the profile by a Rietveld-like approach (``profile``), but ``sqrt`` can also be chosen. This
can be changed later in the TOML file.

``init`` reads the files and writes ``my-deposition/deposition.toml``.

3. Fill in the TOML
-------------------
The ``[target]`` table holds metadata that the input files do not specify. Everything in it is optional, but some of
the information will be asked by OneDep during deposition.

.. code-block:: toml

   [source]
   sigma = "profile"         # or "sqrt"

   [target]
   entry_id = "xxxx"
   refine_rows = "per_dataset"
   cross_valid_method = "NONE"
   method_to_determine_struct = "MOLECULAR REPLACEMENT"
   dictionary_only = true
   strained_cells = true

   [target.datasets.1]       # one table per histogram, by its GSAS number
   source_class = "SYNCHROTRON"
   type = "ESRF BEAMLINE ID22"
   synchrotron_site = "ESRF"
   synchrotron_beamline = "ID22"
   ambient_temp = 295.0

   [target.datasets.2]
   source_class = "SEALED TUBE"
   target = "Cu"             # from the wavelengths of the histogram
   ambient_temp = 293.0

``[target.datasets.N]``, one table per histogram:
   ``source_class``, ``type``, ``synchrotron_site``, ``synchrotron_beamline`` and ``target`` (the anode of a lab
   source) describe the source (:mmcif-category:`diffrn_source`), and ``ambient_temp`` the temperature during data
   collection, in K (:mmcif:`_diffrn.ambient_temp`). ``init`` fills in the anode from the wavelengths of a lab
   histogram, and suggests, commented out, a class of source (a Kα doublet suggests a sealed tube, a wavelength
   under 1 Å a synchrotron) and a beamline (GSAS's instrument name, which may not always be right).

``entry_id``
   The id of the entry: the name of the data block of ``model.cif`` (``data_xxxx``) and of each block of ``sf.cif``
   (``rxxxx_hNsf``), the value of :mmcif:`_entry.id` and of the other ``entry_id`` items, and the name of the zip
   (``xxxx_pdb_mx.zip``). It defaults to ``xxxx``, a placeholder that OneDep replaces with the real id; letters,
   digits, ``_`` and ``-`` only.

``refine_rows``
   ``per_dataset`` (the default) writes a :mmcif-category:`refine` row per histogram, while ``overall`` writes one
   for the whole refinement.

``cross_valid_method``
   :mmcif:`_refine.pdbx_ls_cross_valid_method`: ``NONE`` (the default, as GSAS keeps no free set of reflections),
   ``FREE R-VALUE`` or ``THROUGHOUT``.

``method_to_determine_struct``
   How the structure was solved, :mmcif:`_refine.pdbx_method_to_determine_struct`, *e.g.*
   ``MOLECULAR REPLACEMENT``; left empty, OneDep asks for it.

``restraint_types``
   The :mmcif:`_refine_ls_restr.type` of each kind of restraint, by GSAS's name for it in ``REMARK 250``. The
   defaults map GSAS's macromolecular restraints (*e.g.* ``INTERATOMIC DISTANCES`` to ``bond_d``).

``dictionary_only``
   ``true`` (the default) only writes entries that are supported in the PDBx/mmCIF dictionary in the output files.
   ``false`` additionally writes a non-standard ``_pdbx_powder_data`` block in ``sf.cif`` that contains the refined
   powder histograms.

``strained_cells``
   ``true`` (the default) gives each block of ``sf.cif`` its histogram's own cell, from its strain terms (see
   :ref:`gsas-strain`); ``false`` gives every block the phase cell of ``model.cif``.

4. Build the files
------------------
From here on, every command takes the deposition directory and nothing else. Run them in this order:

.. code-block:: console

   $ xtl.deposition check my-deposition      # optional: are the files and the TOML in order?
   $ xtl.deposition build my-deposition      # write out/model.cif and out/sf.cif
   $ xtl.deposition validate my-deposition   # check them against the latest PDBx/mmCIF dictionary

``check``: are the files and the TOML in order?
   Reads the three GSAS files again, compares them with each other (the same atoms and cell in the pdCIF and the PDB
   file, the same histograms in the pdCIF and the listing) and reads the TOML. It writes nothing but the report, so
   run it as often as you like while filling in the TOML.

   *If it fails:* fix what the errors point at, either in the TOML or by re-exporting the files from GSAS.

``build``: write the files
   Runs the checks of ``check`` and, if they pass, writes ``out/model.cif`` and ``out/sf.cif``. It also remembers
   which input files and which TOML it built from, so the next steps can tell if anything changed since.

   *If it fails:* nothing is written; fix the errors as for ``check``.

``validate``: check the files against the dictionary
   Checks ``model.cif`` and ``sf.cif`` against the PDBx/mmCIF dictionary and OneDep's own lists of allowed values and
   ranges (see :ref:`deposition-validation`). The first time, it downloads the dictionary, so it needs an internet
   connection, or a local copy given with ``--schema``.

   *If it fails, or warns:* a finding about something you can fix, *e.g.* a value in the TOML, is fixed there, and
   then ``build`` and ``validate`` run again. A warning about a value that is right, *e.g.* a beamline that OneDep's
   list doesn't have yet, can be waived in the TOML with a reason (see :doc:`index`). Either way the TOML changed, so
   run ``build`` and then ``validate`` again.

Expected findings
^^^^^^^^^^^^^^^^^

``gsas.ent.skipped`` (info)
   GSAS2PDB writes an empty ``DBREF`` record, after which gemmi, which reads the PDB file, would read no atoms; the
   source skips it.

``gsas.restraint_labels`` (info)
   The PDB file and the listing name the kinds of restraint differently; both sets are kept.

``ddl2.deposition_vocabulary`` (warning)
   A value not in OneDep's list, *e.g.* a beamline the list doesn't have yet. It fails ``validate --strict``; if the
   value is right, waive it with a reason.

``ddl2.duplicate_key``, ``ddl2.missing_parent`` (waived by default)
   The :mmcif-category:`refine` rows of the histograms share a key, the Kα1 and Kα2 rows of a reflection share its
   indices, and ions, ligands and waters have no row in :mmcif-category:`entity_poly_seq`; all on purpose.

5. Upload to OneDep
-------------------
Upload ``out/xxxx_pdb_mx.zip``, or the two files in it, to OneDep, and fill in there what the files don't have:
authors, citation, crystallisation, and whatever the TOML left empty. The entry id in the files is ``entry_id``,
``xxxx`` unless you set it: OneDep gives the real one.

Data provenance
---------------

The following tables describe where the data in the final deposition files comes from.

``model.cif``
^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Category
     - From
   * - :mmcif-category:`atom_site`
     - ENT: atoms, coordinates, B factors, occupancies and alternate locations, as GSAS2PDB wrote them;
       ``Cartn_x_esd`` … from its ``SIGATM`` records (none for atoms not refined in the last run)
   * - :mmcif-category:`entity`, :mmcif-category:`entity_poly`, :mmcif-category:`entity_poly_seq`,
       :mmcif-category:`struct_asym`
     - ENT: the chains, and the full sequences from ``SEQRES``. As in the PDB archive, there is an entity per
       polymer and per kind of ligand or ion, and one for water, numbered 1, 2, 3… in that order (polymers,
       non-polymers, water); each ligand or ion molecule has its own asym (:mmcif:`_atom_site.label_asym_id`), and the
       waters of a chain share one, named A, B, C… in the same order. The chains of the PDB file stay as
       :mmcif:`_atom_site.auth_asym_id`. GSAS2PDB lists a chain's waters and ligands in ``SEQRES`` too: they are left
       out of the sequences (``gsas.ent.seqres``), and stay in the model as its non-polymer entities
   * - :mmcif-category:`pdbx_entity_nonpoly`, :mmcif-category:`pdbx_poly_seq_scheme`,
       :mmcif-category:`pdbx_nonpoly_scheme`
     - ENT: the component of each non-polymer entity, and the author's chain and number of each residue of the
       sequences (``?`` for one not in the model) and of each ligand, ion and water molecule
   * - :mmcif-category:`struct_keywords`
     - ENT: the classification of the ``HEADER`` record, as :mmcif:`_struct_keywords.text`
   * - :mmcif-category:`cell`, :mmcif-category:`symmetry`
     - pdCIF: the refined cell (the PDB file rounds it) with the esds of its refined parameters, and the space
       group. :mmcif:`_cell.volume` is computed, with its esd propagated from those of the independent parameters
       (*e.g.* :math:`\sigma(V) = 3a^2\sigma(a)` for a cubic cell)
   * - :mmcif-category:`exptl`
     - ``POWDER DIFFRACTION``, and the number of histograms
   * - :mmcif-category:`exptl_crystal`, :mmcif-category:`diffrn`
     - A row per histogram, by its GSAS number; :mmcif:`_diffrn.ambient_temp` from ``[target.datasets.N]``
   * - :mmcif-category:`diffrn_source`
     - ``[target.datasets.N]`` (class, type, site, beamline, anode); :mmcif:`_diffrn_source.pdbx_wavelength_list`
       from the pdCIF
   * - :mmcif-category:`diffrn_radiation`
     - pdCIF: the probe and the polarisation ratio of each histogram
   * - :mmcif-category:`diffrn_radiation_wavelength`
     - pdCIF: the wavelengths of each histogram and their weights (Kα1 and Kα2 of a lab source), numbered through
       all the histograms
   * - :mmcif-category:`refine`
     - See `The refinement statistics`_ below
   * - :mmcif-category:`refine_ls_restr`
     - ENT: the RMS deviation and the number of each kind of restraint, from ``REMARK 250``, with the types of
       ``restraint_types``
   * - :mmcif-category:`software`
     - GSAS, with the build from the LST
   * - :mmcif-category:`pdbx_database_remark`
     - ENT: ``REMARK 250``, GSAS's summary of the refinement, as GSAS2PDB wrote it, as remark 1

The refinement statistics
^^^^^^^^^^^^^^^^^^^^^^^^^
:mmcif-category:`refine` has a row per histogram (``refine_rows = "per_dataset"``), or one for the whole refinement
(``"overall"``). The pdCIF's values are used where it has them, since it holds the refinement deposited; the LST's
last complete GENLES cycle fills what it lacks, and its R factors are checked against the pdCIF's
(``gsas.lst.statistics``).

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Item
     - From
   * - :mmcif:`_refine.pdbx_method_to_determine_struct`, :mmcif:`_refine.pdbx_ls_cross_valid_method`
     - ``[target]``
   * - :mmcif:`_refine.ls_d_res_high`, :mmcif:`_refine.ls_d_res_low`
     - pdCIF ``_reflns_d_resolution_high``/``_low`` of the histogram; else the d range of its reflections. Overall:
       the range over all histograms
   * - :mmcif:`_refine.ls_number_reflns_obs`
     - pdCIF ``_reflns_number_total``; else the LST's; else the reflections listed. Overall: the sum
   * - :mmcif:`_refine.ls_percent_reflns_obs`
     - Computed: the unique reflections with a measured F², as a percentage of those the space group allows in the d
       range of the histogram's reflections (overall: of all of them)
   * - :mmcif:`_refine.ls_number_parameters`
     - pdCIF ``_refine_ls_number_parameters``; else the variables of the LST
   * - :mmcif:`_refine.ls_number_restraints`
     - pdCIF ``_refine_ls_number_restraints``; else the restraints of the LST
   * - :mmcif:`_refine.ls_goodness_of_fit_all`
     - pdCIF ``_refine_ls_goodness_of_fit_all``; else √ of the LST's reduced χ². The same in every row
   * - :mmcif:`_refine.ls_wR_factor_all`
     - pdCIF overall ``_pd_proc_ls_prof_wR_factor``; else the LST's powder totals. The same in every row
   * - :mmcif:`_refine.ls_R_Fsqd_factor_obs`, :mmcif:`_refine.pdbx_pd_Fsqrd_R_factor`
     - pdCIF ``_refine_ls_R_Fsqd_factor`` of the histogram; else the LST's R(F²). None overall
   * - :mmcif:`_refine.pdbx_pd_number_of_powder_patterns`
     - The number of histograms in the pdCIF
   * - :mmcif:`_refine.pdbx_pd_meas_number_of_points`
     - The points of the histogram's profile in the pdCIF. Overall: the sum
   * - :mmcif:`_refine.pdbx_pd_number_of_points`
     - The points fitted, without excluded regions: the LST's ``Ndata``; else the pdCIF's points with a weight.
       Overall: the sum
   * - :mmcif:`_refine.pdbx_pd_proc_ls_prof_R_factor`, :mmcif:`_refine.pdbx_pd_proc_ls_prof_wR_factor`
     - pdCIF ``_pd_proc_ls_prof_R_factor`` and ``_wR_factor`` of the histogram (overall: of the overall block);
       else the LST's

The items are written grouped: the identifiers, then the least-squares items (``ls_*``), then the powder ones
(``pdbx_pd_*``).

``sf.cif``
^^^^^^^^^^
One data block per histogram, ``rxxxx_hNsf`` (with the ``entry_id`` in place of ``xxxx``, and GSAS's number for the
histogram as ``N``, which the pdCIF gives at the end of the histogram block's name, ``EXPNAM_p_NN``):

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Category
     - From
   * - :mmcif-category:`cell`, :mmcif-category:`symmetry`
     - pdCIF: the phase cell and its esds; for a strained histogram, its own cell and propagated esds (see
       :ref:`gsas-strain`), unless ``strained_cells = false``; and the volume of the cell, with its esd
   * - :mmcif-category:`diffrn_radiation_wavelength`
     - pdCIF: the histogram's wavelengths, with the ids of ``model.cif``
   * - :mmcif-category:`refln`
     - pdCIF: the indices, :mmcif:`_refln.F_squared_meas` (extracted from the profile by GSAS),
       :mmcif:`_refln.F_squared_calc`, :mmcif:`_refln.phase_calc` and :mmcif:`_refln.d_spacing` (of the block's
       cell, for a strained histogram), with each
       reflection's wavelength; status ``x`` for a reflection without a measured F². :mmcif:`_refln.F_squared_sigma`
       is estimated (see below), with as many significant digits as its F²
   * - ``_pdbx_powder_data`` (only with ``dictionary_only = false``)
     - pdCIF: the profile; 2θ as measured and, if GSAS corrected it, as corrected for the zero shift; the observed,
       calculated and background intensities, the esds of the observed ones, and the least-squares weights

.. _gsas-sigma:

Structure factors error estimation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
GSAS2CIF writes no usable σ(F²) for the extracted observed F², so the ``gsas`` source estimates them, as
``[source] sigma`` says.

``profile`` (the default)
   GSAS extracts each reflection's F² from the profile by Rietveld partitioning: the observed counts above the
   background are shared out among the reflections that overlap there, in proportion to their calculated
   contributions,

   .. math::

      I_{hkl}^{\mathrm{obs}} = \sum_i w_{hkl,i}\,\left(y_i^{\mathrm{obs}} - b_i\right), \qquad
      w_{hkl,i} = \frac{y_{hkl,i}}{y_i^{\mathrm{calc}} - b_i},

   where :math:`y_i^{\mathrm{obs}}`, :math:`y_i^{\mathrm{calc}}` and :math:`b_i` are the observed, calculated and
   background intensities of profile point :math:`i`, and :math:`y_{hkl,i}` is the reflection's own calculated
   contribution there. The esds of the points then give
   :math:`\sigma^2(I_{hkl}) = \sum_i w_{hkl,i}^2\,\sigma^2(y_i^{\mathrm{obs}})`.

   The pdCIF doesn't hold the reflections' own profiles :math:`y_{hkl,i}`, so the pattern is split into *peak groups*
   :math:`g` at every minimum of the calculated Bragg profile :math:`y^{\mathrm{calc}} - b` (points with zero weight
   also split groups), and the partition is taken as constant within a group. Every reflection then has the relative
   uncertainty of its group, scaled by the goodness of fit of its histogram:

   .. math::

      \sigma(F^2_{hkl}) = \mathrm{GoF} \cdot F^2_{hkl}\,\frac{\sqrt{V_g}}{N_g}, \qquad
      N_g = \sum_{i \in g} \left(y_i^{\mathrm{obs}} - b_i\right), \qquad
      V_g = \sum_{i \in g} \sigma^2(y_i^{\mathrm{obs}}),

   where :math:`N_g` are the net observed counts of the group and :math:`V_g` their variance. In a group without
   significant net counts (:math:`N_g < 2\sqrt{V_g}`), or for a reflection with :math:`F^2_{hkl} \le 0`, the
   conversion from counts to F² comes from the model instead, which avoids dividing by about zero:

   .. math::

      \sigma(F^2_{hkl}) = \mathrm{GoF} \cdot F^2_{hkl,\mathrm{calc}}\,\frac{\sqrt{V_g}}{N_g^{\mathrm{calc}}}, \qquad
      N_g^{\mathrm{calc}} = \sum_{i \in g} \left(y_i^{\mathrm{calc}} - b_i\right).

   Counting statistics alone underestimate σ where the model doesn't fit the data, hence the scaling by the goodness
   of fit of the histogram, computed from the pdCIF's profile over the :math:`N` points with a weight :math:`w_i > 0`:

   .. math::

      \mathrm{GoF} = \sqrt{\chi^2_\nu} = \sqrt{\frac{1}{N}\sum_i w_i\left(y_i^{\mathrm{obs}} - y_i^{\mathrm{calc}}\right)^2}.

   This σ follows the counting statistics and the resolution of each histogram, and doesn't depend on the scale of F².
   Like the partition itself, it ignores the extra uncertainty of splitting exactly or heavily overlapped reflections,
   so it is a lower bound for those.

``sqrt``
   .. math::

      \sigma(F^2_{hkl}) = \sqrt{F^2_{hkl}},

   with negative F² taken as zero, and zeros given the smallest non-zero σ of the histogram, since a σ must be
   positive. It depends on the arbitrary scale of F² (scaling F² by :math:`k` scales :math:`F^2/\sigma` by
   :math:`\sqrt{k}`), so it says nothing about the data and can't be compared between histograms.

.. _gsas-strain:

Strained histograms
^^^^^^^^^^^^^^^^^^^
In a refinement of several histograms with one cell, GSAS's CW profile function 5 ([GSAS]_, pp. 161–162) lets each
histogram's lattice differ from the phase's, e.g. by thermal expansion: the strain terms :math:`\delta_{ij}` are fixed
at zero for one histogram and refined for the others. With

.. math::

   \Delta T = \left(\delta_{11}h^2 + \delta_{22}k^2 + \delta_{33}l^2 + \delta_{12}hk + \delta_{13}hl + \delta_{23}kl\right)
   d^2 \tan\theta

in centidegrees of 2θ, GSAS moves every reflection by :math:`-\Delta T`, so a positive :math:`\delta_{ij}` moves
reflections to lower angles and enlarges the cell. That is the same as taking :math:`\frac{\pi}{18000}\,\delta_{ij}` off the reciprocal metric
:math:`1/d^2 = A_{11}h^2 + A_{22}k^2 + A_{33}l^2 + A_{12}hk + A_{13}hl + A_{23}kl`. So each histogram has a cell of its
own, which goes with its reflections in ``sf.cif`` (unless ``strained_cells = false``); ``model.cif`` keeps the phase
cell.

GSAS2CIF writes the d spacings of the phase cell for every histogram, strained or not. A strained histogram's
:mmcif:`_refln.d_spacing` in ``sf.cif`` are those of its own cell instead (of the model's cell with
``strained_cells = false``), with the pdCIF's decimals, and the ``profile`` σ(F²) places its reflections on the profile
by them.

The pdCIF doesn't hold the strain terms: they come from the profile coefficients of the listing's last complete GENLES
cycle, where GSAS names the independent terms of the Laue class ``D1`` to ``Dn``, in the order of the triclinic form
above:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Laue class
     - ``D1`` …
   * - cubic
     - :math:`\delta_{11}`
   * - hexagonal, trigonal (hexagonal axes), tetragonal
     - :math:`\delta_{11}, \delta_{33}`
   * - trigonal (rhombohedral axes)
     - :math:`\delta_{11}, \delta_{12}`
   * - orthorhombic
     - :math:`\delta_{11}, \delta_{22}, \delta_{33}`
   * - monoclinic
     - :math:`\delta_{11}, \delta_{22}, \delta_{33}` and :math:`\delta_{13}` (b unique), :math:`\delta_{12}` (c) or
       :math:`\delta_{23}` (a)
   * - triclinic
     - all six

A listing with other strain terms than its Laue class has is an error. A strained histogram is reported
(``gsas.strain``) with its cell.

The esds of a strained cell are propagated to first order from the esds of the phase cell (pdCIF) and of the strain
terms (the listing's ``Sigmas``), over the independent parameters :math:`u_j` of the cell (*e.g.* the one :math:`a`
of a cubic cell) and the independent strain terms :math:`\delta_m`:

.. math::

   \sigma^2(p'_k) = \sum_j \left(\frac{\partial p'_k}{\partial u_j}\right)^2 \sigma^2(u_j)
   + \sum_m \left(\frac{\partial p'_k}{\partial \delta_m}\right)^2 \sigma^2(\delta_m),

where :math:`p'_k` is each parameter of the strained cell. For a cubic cell, this is
:math:`\sigma^2(a') = (a'/a)^6\,\sigma^2(a) + \left(\tfrac{\pi}{36000}\,a'^3\right)^2 \sigma^2(\delta_{11})`. The
phase cell and the strain terms are refined together and are correlated, but GSAS doesn't list their covariances,
so they are left out: the esds are an estimate. In the files, an esd is rounded to two significant digits, and its
parameter to as many decimals; parameters fixed by symmetry have no esd.

Checks between the files
^^^^^^^^^^^^^^^^^^^^^^^^
The source compares the files with each other and reports what doesn't match:

* the PDB file against the pdCIF: the atoms, their positions, the cell and the space group
  (``gsas.ent.other_state``);
* the pdCIF's d spacings against the phase cell, which GSAS2CIF writes them from, beyond their rounding
  (``gsas.pdcif.d_spacing``);
* the listing against the pdCIF: the number of histograms and of refined parameters, whether the last GENLES run
  was interrupted, and histograms without profile coefficients (``gsas.lst.*``).

References
----------

.. [GSAS] A. C. Larson and R. B. Von Dreele, *General Structure Analysis System (GSAS)*, Los Alamos National
   Laboratory Report LAUR 86-748 (2004). Copies of the manual: `APS EXPGUI repository
   <https://subversion.xray.aps.anl.gov/EXPGUI/gsas/all/GSAS%20Manual.pdf>`__, `CCP14 mirror (Internet Archive)
   <https://web.archive.org/web/20240509202016/http://www.ccp14.ac.uk/ccp/ccp14/ftp-mirror/gsas/public/gsas/manual/GSASManual.pdf>`__
   and `CCP14's GSAS page <https://www.cristal.org/DU-SDPD/nexus/ccp14/web/solution/gsas/index2.htm>`__.
