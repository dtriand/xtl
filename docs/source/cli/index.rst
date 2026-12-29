Tools
=====

A few handy CLIs for frequent tasks.

.. toctree::
   :maxdepth: 1
   :caption: Contents:

   xtl.admin.rst
   xtl.autoproc.rst
   xtl.config.rst
   xtl-python.rst

.. _command-logs:

CLI logging
-----------
Every command (except ``xtl-python``) writes a log in XTL's state directory (see :doc:`/configuration/directories`), named
after the command and the time it started, *e.g.* ``xtl.saxs/xtl.saxs_subtract_20261228-143012.log``. It has what was
typed, where it ran, which ``xtl.toml`` was used, what the command printed, the messages of its jobs, and how it ended,
with the whole error if it crashed:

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
