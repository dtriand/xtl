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

``xtl.config dirs`` shows where they are on your computer, and how much XTL has in them.

They also follow the usual environment variables of the system: ``XDG_CONFIG_HOME`` moves the settings on Linux,
``XDG_STATE_HOME`` the state, and ``TMPDIR`` the temporary files (``TEMP`` on Windows), together with those of other
programs.

.. _command-logs:

Logs of the commands
--------------------
Every command writes a log in the state directory, named after the command and the time it started, *e.g.*
``xtl.saxs/xtl.saxs_subtract_20261228-143012.log``. It has what was typed, where it ran, which ``xtl.toml`` was used,
what the command printed, the messages of its jobs, and how it ended, with the whole error if it crashed:

.. code-block:: text

   # xtl.saxs subtract sample.dat -b background.dat
   #
   # Started:     2026-12-28 14:30:12 +01:00
   # Directory:   /home/user/project
   # Host:        user@node01 (Ubuntu 24.04), process 48211
   # xtl:         0.2.0, Python 3.12.8 in /home/user/xtl/.venv
   # Config:      /home/user/.config/xtl/xtl.toml (user)
   # Environment: SLURM_JOB_ID=123456

   (output and messages)

   # Finished:    2026-12-28 14:30:15 (2.9 s), exit code 0

Messages of jobs start with their time. The output is plain text, without progress bars, and the same if it's piped to
another program. What external programs print is in the directories of the jobs. The output of ``pdbapi``, and typer's
messages about wrong flags, aren't in the logs.

A log without the last line is that of a command that still runs, or that was killed. The file ``last`` in the state
directory has the path of the newest log:

.. code-block:: console

   $ less "$(cat ~/.local/state/xtl/last)"

With ``--debug``, a command prints the path of its log when it starts, to stderr.

The latest 100 logs of each command are kept. On Linux and macOS, only you can read them. Of the environment variables,
they only have XTL's own and a few known ones (:data:`xtl.shared.environment.LOGGED_VARIABLES`), but arguments are
written as they were typed. To switch the logs off:

.. code-block:: toml
   :caption: ``xtl.toml``

   [cli]
   cmd_logs = false

.. seealso::
   :mod:`xtl.shared.directories` for using them in code.
