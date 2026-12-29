``xtl.admin``
=============
The ``xtl.admin`` command looks after XTL's own files, such as the :ref:`logs of the commands <command-logs>`.

Commands
--------
.. hint::
   Run ``xtl.admin clean --help`` or ``xtl.admin logs <command> --help`` for all the options of a command.

``logs list``
   List the logs of commands, the newest first: when each command started, how it ended, how long it ran, and what was typed.
   The outcome is ``completed``, ``failed``, ``stopped`` (*e.g.* with :kbd:`Ctrl+C`), or ``unfinished`` for a command that still runs
   or was killed.

   .. code-block:: console

      $ xtl.admin logs list
      $ xtl.admin logs list xtl.saxs compare
      $ xtl.admin logs list --failed -n 5
      $ xtl.admin logs list --csv -n 100 > logs.csv

   ``--csv`` and ``--json`` are for other programs, and also have the exit codes and the paths of the logs.

   Looking at logs doesn't change their numbers, but every other command adds a new number 1. The logs of ``xtl.admin``
   itself are only listed with ``xtl.admin logs list xtl.admin``, without numbers.

``logs show``
   Show a log: by its number in the list, its path, or the command that wrote it, of which it takes the newest log.
   ``--latest`` is for the last command. In a terminal, the level of each message is in color, and the lines that have
   warnings and errors are named at the end. Another program, *e.g.* ``grep``, gets the log as it is.

   .. code-block:: console

      $ xtl.admin logs show --latest
      $ xtl.admin logs show 3
      $ xtl.admin logs show xtl.saxs compare
      $ xtl.admin logs show path/to/xtl.log

   ``--level`` shows only the messages of a level and those above it, with their line numbers: ``debug``, ``info``,
   ``warning``, ``error`` or ``critical``. ``--errors`` is the same as ``--level warning``. ``--hide`` leaves out parts of
   the messages: ``date``, ``time`` (also the date), ``level``, ``pool`` or ``job``. Without the level, the message itself is in
   color. ``--path`` shows only the path of the log:

   .. code-block:: console

      $ xtl.admin logs show --latest --errors
      $ xtl.admin logs show --latest --level info --hide time,pool
      $ less "$(xtl.admin logs show 3 --path)"

   When jobs run at the same time, their messages are mixed. ``--tree`` sorts them by pool, job and step, and then by
   time, also together with ``--level``, ``--errors`` or ``--hide``. The names of a job and its steps have the color of
   the worst message in the job. What the command printed is at the top:

   .. code-block:: console

      $ xtl.admin logs show 3 --tree
      xtl.saxs compare a.dat b.dat
      ├── Comparing 2 files
      └── AsyncPool#Xa3f9
          ├── DatcmpJob|1
          │   ├── 15:45:00,123 INFO     Launching job
          │   └── 15:45:02,456 INFO     Job finished: completed (2.3 s)
          └── DatcmpJob|2
              ├── 15:45:00,125 INFO     Launching job
              └── 15:45:01,789 ERROR    Job failed due to an exception: no such file

   The jobs of a command have logs of their own, with more detail. ``--jobs`` lists the jobs, with how they ended and
   where their logs are, and ``--job`` shows the log of one, by its number or ID, also together with the flags above:

   .. code-block:: console

      $ xtl.admin logs show 3 --jobs
      $ xtl.admin logs show 3 --job 2 --errors

   The log of a job with a temporary directory is ``deleted`` once the job succeeds, so only those of failed jobs are left.
   One that was in another directory and isn't there anymore is ``missing``.

``clean``
   Delete what isn't needed anymore: the ``cache``, temporary files (``temp``) and the ``logs`` of commands. Without a name,
   it only shows how much there is. With one or more, it asks before it deletes anything, unless ``--yes`` is given.
   ``--verbose`` lists each file and directory.

   .. code-block:: console

      $ xtl.admin clean
      $ xtl.admin clean temp logs
      $ xtl.admin clean logs --older-than 7d --yes

   Temporary files and logs are only deleted if they weren't changed for a day, so that those of running commands and of
   today's problems stay. ``--older-than`` changes that, also for the cache, *e.g.* ``30min``, ``12h``, ``7d`` or ``2w``. A
   directory is as new as the newest file in it. ``--all`` is the same as ``--older-than 0s``: don't use it while other
   XTL commands are running, since it also deletes their logs and temporary files.

   Your settings, the results that commands save next to their logs, and the directories of jobs elsewhere are never
   deleted. Neither is anything in a directory from ``XTL_TEMP_DIR`` that isn't from XTL. See :doc:`/configuration/directories`
   for where all of these are.
