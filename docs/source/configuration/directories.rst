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
   * - State
     - What the commands keep between runs, in a directory for each program, *e.g.* the logs of ``xtl.saxs`` (see
       :ref:`command-logs`)
     - ``~/.local/state/xtl`` on Linux, and the same as for the settings on macOS and Windows
   * - Temporary files
     - The directories of jobs that keep nothing, *e.g.* ``xtl_saxs_compare_<random>``. A job deletes its directory when
       it succeeds; after a failure it stays, so that you can look into it.
     - A directory in the system's temporary one: ``xtl-<user ID>`` on Linux and macOS, *e.g.* ``/tmp/xtl-1000``, which
       only you can open, and ``%TEMP%\xtl`` on Windows. Or the directory in ``XTL_TEMP_DIR`` (see
       :ref:`env-xtl-temp-dir`)

``xtl.config dirs`` shows where they are on your computer, and how much XTL has in them. ``xtl.admin clean`` deletes old
logs and temporary files (see :doc:`/cli/xtl.admin`).

They also follow the usual environment variables of the system: ``XDG_CONFIG_HOME`` moves the settings on Linux,
``XDG_STATE_HOME`` the state, and ``TMPDIR`` the temporary files (``TEMP`` on Windows), together with those of other
programs.

.. seealso::
   :mod:`xtl.shared.directories` for using them in code.
