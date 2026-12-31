Checklist for a new job
=======================

The rules from the other pages, to go through when adding a job to xtl or to your own package. The jobs in
``xtl.scattering.jobs`` and ``xtl.nanobragg.jobs`` are worked examples.

Classes
-------

.. rst-class:: checklist

- The configuration subclasses :class:`~xtl.jobs.config.JobConfig` (or :class:`~xtl.jobs.config.BatchJobConfig`),
  and every field is an ``Option`` with a ``desc``. A stepped job can use
  :class:`~xtl.jobs.config.SteppedJobConfig` as it is.
- The job names its configuration in brackets: ``class MyJob(Job[MyConfig])``.
- Both classes are defined at module level in an importable module (:ref:`jobs-in-workers`).
- Everything the job needs is in its configuration: no attributes set on the job from outside, no globals set at run
  time.
- Paths are ``Path`` fields, with ``path_exists=True`` for inputs.

Work and results
----------------

.. rst-class:: checklist

- ``_execute()`` returns the job's data, picklable for process pools, and raises an exception when it fails.
- The job logs through ``self.logger``, with ``%``-style arguments (``self.logger.info('Read %d frames', n)``), not
  f-strings or ``print()``.
- Long blocking calls in a job meant for ``AsyncPool`` go through :func:`asyncio.to_thread`.
- Cleanup that must happen when the job is cancelled is in a ``finally`` block.

Files
-----

.. rst-class:: checklist

- Working files go in ``self.directory``, the path of the job directory.
- The job class says what it needs the directory for with ``_directory_mode``; ``_job_prefix`` is only set if
  the default, from the package and the name of the class, doesn't read well. Its
  configuration doesn't redefine ``job_directory``.
- Results the user keeps go outside it (e.g. an ``output`` field), or the mode is ``DirectoryMode.PERMANENT``.

Batch jobs
----------

.. rst-class:: checklist

- There is a template for the shell of every system the job runs on (``Shell.BASH``, and ``Shell.CMD`` for Windows).
- Template lines end with ``__XTL_NL__``.
- Template values come from ``get_context()``; paths are ``Path`` objects (quoted for the shell), and every other
  value is safe on a command line.
- The job class names its programs in ``_dependencies``, as in the ``[dependencies]`` section of ``xtl.toml``, so
  that they are checked before the job runs, set up and guarded in the batch file; every program the job runs is one
  that its dependencies provide.
- Template values don't depend on the shell (the configuration doesn't know it): paths, and lists of paths, are
  quoted by the batch file.
- ``filename`` names the batch file after the program, so that it and its logs are easy to recognize.

Stepped jobs
------------

.. rst-class:: checklist

- Each step's options come from ``defaults`` and ``dynamic_defaults`` (reading ``ctx.parent.config`` and
  ``ctx.data``); ``post_processor`` passes on only what later steps or the caller need.
- Steps whose files may help debug a later step's failure set ``_directory_mode = DirectoryMode.PERMANENT``, and
  the stepped job sets ``DirectoryMode.TEMPORARY`` if it doesn't keep its own.

Pools and shared state
----------------------

.. rst-class:: checklist

- Locks, queues and states the jobs use are created on the pool before launching (the default lock always exists).
- A job that opens pools of its own has a resource request (``_resources`` or ``config.resources``).

Command line tools
------------------

.. rst-class:: checklist

- The command gets its console from ``@attach_console(jobs=True, requires=[...])``, with the same names as its jobs'
  ``_dependencies`` (``'atsas:datcmp'`` for jobs with ``_programs``), and ``systems=[...]`` if the programs
  don't run everywhere.
- Its usage examples are given with ``@examples(Example('input.dat -o output'), ...)``, without the command, which the
  help adds. The tests check that they can be parsed.
- Files the command itself saves (not its jobs) go in the program's state directory:
  ``console.get_state_file('results.csv')``.
- With ``check=False``, it calls ``console.check_requirements()`` itself, before it starts any jobs.

Tests
-----

.. rst-class:: checklist

- The job runs in a ``SimplePool`` and in a ``MultiprocessPool`` (the strictest), with its records reaching a
  handler added with ``pool.add_handler()``.
- Its configuration survives ``to_dict()`` and ``from_dict()``.
- A failing run returns a result with the error, and leaves the job directory in place.
