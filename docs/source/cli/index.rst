Tools
=====

A few handy CLIs for frequent tasks. The ``xtl`` command lists all of them, and ``xtl --version`` prints the version of
XTL.

.. toctree::
   :maxdepth: 1
   :caption: Contents:

   xtl.admin.rst
   xtl.autoproc.rst
   xtl.config.rst
   xtl.diffraction.rst
   xtl.jobs.rst
   xtl.math.rst
   xtl.nanobragg.rst
   xtl.saxs.rst
   xtl-python.rst

.. _exit-codes:

Exit codes
----------
The exit codes mean the same for all commands. The page of each program lists the reasons that are special to a command.

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Code
     - Meaning
     - For example
   * - ``0``
     - Success
     - The command finished, even if some of its jobs failed
   * - ``1``
     - Unexpected error
     - The command crashed because of a bug
   * - ``2``
     - Invalid usage
     - A flag is unknown, or a given file does not exist
   * - ``3``
     - Invalid input
     - An image could not be read, or ``xtl.toml`` has errors
   * - ``4``
     - Output error
     - An output file already exists, or could not be written
   * - ``5``
     - Missing requirement
     - An external program, a module or a Python package was not found, or the operating system is not supported
   * - ``6``
     - Failed job
     - At least one job failed (only if switched on, see below)
   * - ``130``
     - Stopped by the user
     - You pressed :kbd:`Ctrl+C`, or answered "no" when asked for a confirmation

.. _job-exit-codes:

Commands with jobs
~~~~~~~~~~~~~~~~~~
All commands that run jobs have these exit codes, besides those that are listed at the command itself:

.. list-table::
   :header-rows: 1
   :class: cli-exit-codes

   * - Exit code
     - Reason
   * - ``5``
     - A program that the jobs need was not found (see :doc:`/configuration/dependencies`)

       A module that the jobs need could not be loaded, or the ``module`` command is missing

       The operating system is not supported by the command
   * - ``6``
     - At least one job failed (only if ``job_failure_code`` is on)

If a job fails, the command reports it on stderr, but its exit code is still ``0``. A script, or a job scheduler such as
:ext:`slurm`, then continues as if everything had worked. To get exit code ``6`` instead, switch it on:

.. code-block:: toml
   :caption: ``xtl.toml``

   [cli]
   job_failure_code = true

One failed job is enough, even if all others worked. If the command also ends with another error, *e.g.* ``4``, that code
is used.

.. _command-logs:

CLI logging
-----------
Every command (except ``xtl`` and ``xtl-python``) writes a log in XTL's state directory (see
:doc:`/configuration/directories`), named after the command and the time it started, *e.g.*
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

Messages of jobs start with their time. The output is plain text, without progress bars, or other formatting.

A log without the last line is that of a command that still runs, or that was killed.

:doc:`xtl.admin` finds and shows the logs, and those of the jobs:

.. code-block:: console

   $ xtl.admin logs list
   $ xtl.admin logs show --latest

For scripts, the file ``last`` in the state directory has the path of the newest log, except those of ``xtl.admin``.

With ``--debug``, a command prints the path of its log when it starts, to stderr.

The latest 100 logs of each command are kept. On Linux and macOS, only you can read them. The logs also report a few
environment variables: XTL's own and :data:`a few known ones <xtl.shared.environment.LOGGED_VARIABLES>`.

To switch the CLI logs off:

.. code-block:: toml
   :caption: ``xtl.toml``

   [cli]
   cmd_logs = false
