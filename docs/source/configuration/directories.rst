Directories
===========
Besides the files you ask for, XTL uses these directories:

.. list-table::
   :header-rows: 1
   :widths: 16 34 50

   * - Directory
     - What is kept there
     - Path
   * - Settings
     - Your ``xtl.toml``. It can also be in other places, see :ref:`config-locations`.
     - ``~/.config/xtl`` on Linux, ``~/Library/Application Support/xtl`` on macOS and ``%LOCALAPPDATA%\xtl`` on Windows
   * - Temporary files
     - The directories of jobs that keep nothing, *e.g.* ``xtl_saxs_compare_<random>``. A job deletes its directory when
       it succeeds; after a failure it stays, so that you can look into it.
     - The system's temporary directory, *e.g.* ``/tmp`` on Linux, unless ``XTL_TEMP_DIR`` gives another (see
       :ref:`env-xtl-temp-dir`)

They also follow the usual environment variables of the system: ``XDG_CONFIG_HOME`` moves the settings on Linux, and
``TMPDIR`` the temporary files (``TEMP`` on Windows), together with those of other programs.

.. seealso::
   :mod:`xtl.shared.directories` for using them in code.
