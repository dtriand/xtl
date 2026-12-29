Environment variables
=====================
These environment variables change how XTL behaves. An empty variable counts as unset.

.. _env-xtl-config:

``XTL_CONFIG``
--------------
Path to the config file to use, ahead of all other config file locations (see
:ref:`config-locations`). If the file does not exist, it is created with the default
settings. Environment variables and ``~`` in the path are expanded. A path to a
directory is ignored with a warning.

Useful for keeping separate settings per project, job or test run:

.. set-env:: XTL_CONFIG /path/to/my-config.toml
   :windows: C:\path\to\my-config.toml

.. _env-xtl-compute-site:

``XTL_COMPUTE_SITE``
--------------------
Enables compute sites that only exist at specific facilities. Currently, the only
recognised value is ``BIOTIX_HPC``, which adds the ``biotix`` compute site. Set it before
starting Python, since it is read when the compute sites are first imported.

.. set-env:: XTL_COMPUTE_SITE BIOTIX_HPC

.. _env-xtl-temp-dir:

``XTL_TEMP_DIR``
----------------
Directory for XTL's temporary files, *e.g.* those of jobs that keep nothing, instead of the
one that XTL makes in the system's temporary directory (see :doc:`directories`). It is
created when needed, and used as it is: on a computer with several users, give each their
own, *e.g.* ``/scratch/$USER/xtl``. Environment variables and ``~`` in the path are expanded.

Useful when the system's temporary directory is small, or can't be reached from other
computers of a cluster. It only moves XTL's own files: the programs that XTL runs still
decide for themselves where theirs go, usually by ``TMPDIR`` (``TEMP`` on Windows).

.. set-env:: XTL_TEMP_DIR /path/to/scratch
   :windows: C:\path\to\scratch

.. seealso::
   :mod:`xtl.shared.environment` for the variables, :mod:`xtl_core.system.environment` for :class:`~xtl_core.system.environment.EnvVar`.
