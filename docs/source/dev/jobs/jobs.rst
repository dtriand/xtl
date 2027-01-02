.. |BatchJob| replace:: :class:`BatchJob <xtl.jobs.jobs.batch.BatchJob>`
.. |Job| replace:: :class:`Job <xtl.jobs.jobs.base.Job>`
.. |JobConfig| replace:: :class:`JobConfig <xtl.jobs.config.JobConfig>`
.. |JobResults| replace:: :class:`JobResults <xtl.jobs.results.JobResults>`
.. |Options| replace:: :class:`Options <xtl_core.options.base.Options>`
.. |RunDirectory| replace:: :class:`RunDirectory <xtl.jobs.directories.RunDirectory>`
.. |run| replace:: :meth:`run() <xtl.jobs.jobs.base.Job.run>`
.. |SteppedJob| replace:: :class:`SteppedJob <xtl.jobs.jobs.stepped.SteppedJob>`

Writing jobs
============

A job is one unit of work, made of two classes: a configuration (|JobConfig|), which holds what the job needs to know,
and the job itself (|Job|), whose ``_execute()`` coroutine does the work. This page shows how to write both, and how
a job runs alone or in a pool.

Two kinds of job need no ``_execute()`` of their own:

- a |BatchJob| runs an external program through a script it generates from templates (see :doc:`batch-jobs`);
- a |SteppedJob| runs other jobs one after the other, each configured from what the earlier ones produced (see
  :doc:`stepped-jobs`).

Job and configuration
---------------------

A configuration is a subclass of |JobConfig|, which is an |Options| model (see :doc:`../../core/options`). Its
fields are typed and validated when the configuration is created, so a wrong value fails there, with a clear message,
rather than halfway through the job. A configuration also saves to and loads from a dict, JSON or TOML, so a job can
be described in a file, or sent to another process.

This job computes the mean and the standard deviation of a list of numbers:

.. code-block:: python

    import math

    from xtl_core.options import Option
    from xtl.jobs import Job, JobConfig


    class StatsConfig(JobConfig):
        values: list[float] = Option(..., desc='The numbers to summarize')


    class StatsJob(Job[StatsConfig]):
        async def _execute(self) -> dict[str, float]:
            values = self.config.values
            mean = sum(values) / len(values)
            stdev = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
            self.logger.info('%d values: mean %.2f, standard deviation %.2f', len(values), mean, stdev)
            return {'mean': mean, 'stdev': stdev}

A few things to note:

* The job names its configuration class in brackets, ``Job[StatsConfig]``, and accepts only configurations of that
  class.
* ``_execute()`` is a coroutine (``async def``), but it can run ordinary blocking code too; see :doc:`pools` for which
  pools run such jobs in parallel.
* Inside ``_execute()``, ``self.config`` is the configuration and ``self.logger`` the job's logger. Log with it
  instead of ``print()``, so that messages carry the job's name and reach the pool's handlers.
* What ``_execute()`` returns becomes the job's result.
* A job that works with files does so in ``self.directory``, the path of its `Job directory`_.

Every |JobConfig| also has these fields:

- ``job_directory`` (default: ``None``, a temporary directory if the job needs one): where the job works, a path or a
  |RunDirectory| (see `Job directory`_);
- ``resources`` (default: ``None``): the most resources the job may use in a pool (see :doc:`pools`);
- ``log_handlers`` (default: empty): log handlers of the job's own (see :doc:`logging`).

Running a job
-------------

Run a single job directly, by awaiting its |run|:

.. code-block:: python

    job = StatsJob(StatsConfig(values=[2, 4, 4, 4, 5, 5, 7, 9]))
    result = await job.run()
    result.success  # True
    result.data     # {'mean': 5.0, 'stdev': 2.0}

A job runs once; running it again returns ``None``.

To run many jobs, submit them to a pool, which runs up to ``max_jobs`` of them at a time and returns their results
in the order they were submitted (see :doc:`pools`):

.. code-block:: python

    from xtl.jobs import AsyncPool

    async with AsyncPool(max_jobs=4) as pool:
        pool.submit(StatsJob, configs=[StatsConfig(values=v) for v in ([1, 2, 3], [2, 4, 4, 4, 5, 5, 7, 9], [])])
        results = await pool.launch()

    [r.data for r in results]
    # [{'mean': 2.0, 'stdev': 0.816...}, {'mean': 5.0, 'stdev': 2.0}, None]

Either way, each job gives a |JobResults|:

- ``job_id``: the job's id;
- ``data``: what ``_execute()`` returned, or ``None`` if it failed;
- ``error``: the exception that made the job fail (above, a :class:`ZeroDivisionError` for the empty list), or
  ``None``;
- ``success``: ``True`` if there is no error;
- ``job_directory``: the path of the job's directory, or ``None`` if there is none after the run (see
  `Job directory`_).

A stepped job's results also have the results of each step (see :doc:`stepped-jobs`).

Errors
------

``_execute()`` may raise any exception. The job catches it, logs it, and returns it as ``result.error``, so a failing
job never stops its caller or the other jobs of its pool. Only cancellation is raised again, so that it reaches the
caller.

Three errors come from the jobs machinery itself, not from job code:

- :class:`~xtl.jobs.exceptions.SubprocessError`: a batch job's program failed (a non-zero return code) or couldn't
  start; it holds the ``command`` that was run (see :doc:`batch-jobs`).
- :class:`~xtl.jobs.exceptions.JobFailedError`: the job ran to its end, but its summary says that the results are of no
  use (see `Summaries`_).
- :class:`~xtl.jobs.exceptions.WorkerError`: in a process pool, a job's error or data couldn't be sent back to the
  main process, because it can't be pickled. It holds the original error's type and traceback as text. An exception
  class of your own avoids it by being importable and picklable.

Job directory
-------------

Whether a job has a directory of its own, and what becomes of it, is up to the job class. It can set two attributes:

.. code-block:: python

    from xtl.jobs import BatchJob, DirectoryMode


    class SimulateJob(BatchJob[SimulateConfig]):
        _job_prefix = 'xtl_simulate'
        _directory_mode = DirectoryMode.PERMANENT

``_job_prefix`` starts the name of any directory that is made for the job: ``xtl_simulate_<random>`` in the temporary
directory, or ``xtl_simulate_run01`` for a run directory (see below). A class that sets none, and inherits none that was
set, gets ``<package>_<name>``: the package it's defined in, and its name in snake case without ``Job`` at the end.
Hence ``SAXSCompareJob`` in ``xtl`` has ``xtl_saxs_compare``, and the line above could go. Set it when the name of the
class doesn't read well (``xtl_nanobragg`` rather than ``xtl_nano_bragg``), or when the names of kept directories should
stay the same if the class is renamed.

``_directory_mode`` says what the job needs the directory for:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - ``DirectoryMode``
     - Without a ``job_directory``
     - After a successful run
   * - ``NONE`` (default)
     - The job has no directory.
     - Deleted, if the run created it.
   * - ``TEMPORARY`` (batch jobs)
     - The job works in a new temporary directory.
     - Deleted, if the run created it.
   * - ``PERMANENT``
     - An error, as soon as the job gets its configuration.
     - Kept.

A stepped job takes the most demanding mode of its steps, unless its class sets another (see :doc:`stepped-jobs`).

Use ``PERMANENT`` for a job whose output is expensive and stays in its directory, so that it can't end up in a temporary
one by mistake. A job that writes its results elsewhere (*e.g.* to an ``output`` field) needs no more than
``TEMPORARY``.

The path of a temporary directory is known once the job starts, as ``self.directory``. Building, copying or pickling a
configuration never touches the disk. Jobs that work in their directory (``TEMPORARY`` and ``PERMANENT``) create it with
any missing parents when they run, once their dependencies are found; on POSIX systems, these directories get
``jobs.permissions.directories`` when ``jobs.permissions.update`` is on. Other jobs create nothing up front, so a step
that doesn't need its directory doesn't get one; whatever their run does create there (*e.g.* a log file) counts as
theirs all the same.

A job that **deletes** its directory also deletes the parents that creating it made, as long as they are empty (another
job's files next to it keep them). A directory that existed before the run stays, with everything in it, so a job never
deletes a folder it didn't make. Nothing is deleted when ``jobs.keep_temp`` is on in ``xtl.toml``, or when the job
fails, so that its inputs and logs can be inspected. The steps of a stepped job with a permanent directory keep theirs
too.

On POSIX systems, a job directory that stays, after a success or a failure, gets ``jobs.permissions.files`` and
``jobs.permissions.directories`` with everything in it, when ``jobs.permissions.update`` is on. Only the batch files of
the job and its steps keep their own (``jobs.permissions.scripts``), so that they can be executed again. A cancelled run
leaves the permissions as they are, so that it stops at once.

Run directories
^^^^^^^^^^^^^^^

Runs whose results are kept next to each other, *e.g.* of one dataset processed with different options, each need a
directory of their own. Give such a job a |RunDirectory| instead of a path:

.. code-block:: python

    from xtl.jobs import RunDirectory

    config = SimulateConfig(job_directory=RunDirectory(parent='processed', label='p21'))

    job = SimulateJob(config)
    job.directory               # None
    results = await job.run()
    job.directory               # processed/xtl_simulate_run01_p21
    results.job_directory       # the same; None if the job removed it

The job **claims** the directory when it starts: it creates ``<_job_prefix>_run<NN>[_<label>]``, with a number one above
the highest that this prefix has in the parent directory, whatever the labels. No two runs get the same directory, even
if they start at the same time from different commands or computers. The optional label may have letters, digits, ``.``,
``_`` and ``-``, but no dot at the end.

- **Before the claim there is no path.** A job that waits in a pool, is cancelled before it starts or lacks a dependency
  creates nothing and uses up no number. Hence its log files are opened after the claim, and an error before it is only
  in the results and in the log of the pool.
- **The configuration isn't changed**, so it can be used for several runs. The job works with a copy that has the path:
  its run record, its steps and its batch files only see that.
- **Read the path from** ``results.job_directory``. ``job.directory`` has it too, but not for the job objects submitted
  to a thread or process pool, which aren't updated.
- **It is a job directory like any other after that**: deleted on success unless the job's mode is ``PERMANENT``, and
  kept on failure. Only the parents stay in any case, since they are for other runs too.

Which one to use is up to the caller: a run directory for runs to keep and compare, a path for one exact place, and
nothing for work that leaves no files behind.

.. _run-records:

Run records
-----------

A job class that sets ``_provenance = True`` writes a record of each run, ``xtl-run.json``, in its job directory (a job
without one writes none): a unique run ID, the job's class and configuration as it ran (so that
``Job.deserialize(record.job)`` gives a job that runs again), where and when it ran, how it went (``running``,
``succeeded``, ``failed`` or ``cancelled``, with the error), the files it read and wrote, and its metrics. The record is
written as the run starts and again as it ends. Records link up into a graph:

- a run started by a recorded run in the same process (a step, or a job in a pool that the job opened) names it as its
  ``parent_id``; steps are of ``kind`` ``'step'``, and record their runs as their parent does;
- a file that a run reads names the run that wrote it (``produced_by``), if that run was recorded in the same process
  and the file hasn't changed since; its SHA-256 ties it to that record in any case. Runs of an earlier command or
  another process count too once their records are loaded with
  :func:`~xtl.jobs.provenance.artifacts.load_producers` (e.g. the records of the runs that wrote a command's inputs,
  read before it starts its jobs).

``env`` says where the run happened: the command that started it with its arguments (``command``), the current directory
(``cwd``), the computer, the user, and the versions of Python and xtl. Scripts have their file name as the
command, and notebooks have none. Anyone who can read the job directory can read these too, so don't pass passwords as
arguments.

A job declares its files and metrics by overriding ``_provenance_inputs()``, ``_provenance_outputs(result)`` and
``_provenance_metrics(result)``, with :func:`~xtl.jobs.provenance.artifacts.artifact` for each file. Batch jobs record
their batch file and its standard output and error. A record that can't be written is reported in the job's log, and the
job's outcome stands. Read one with :func:`~xtl.jobs.provenance.records.read_record`.

Files larger than 256 MiB aren't read whole for their record. Instead of the SHA-256, they get a ``fingerprint``, by
default from 64 blocks of 64 KiB spread over the file (see
:class:`~xtl.jobs.provenance.fingerprints.SampledSHA256`). It tells files apart, and notices a copy that was cut short,
but probably not one in which only a few bytes changed. ``record.outputs[0].fingerprint.matches(path)`` checks a file
against it.

A job that runs external programs can also record their versions, with ``_provenance_versions(result)``: a dict by
program name, e.g. ``{'xds': '...'}``, written to ``env['dependencies']``. It is called after the run, since programs
often tell their version only in their output. A version that is ``None`` is left out.

What a failed run gives is recorded too, since it may have written files before it failed. The methods that take the
``result`` are therefore also called after a failure (not after a cancellation), with ``None`` if ``_execute()`` raised
an error. They needn't cope with that: what they raise after a failure is only logged at the ``DEBUG`` level, and one
doesn't stop the others. Outputs that don't exist are left out of the record. After a failure, so are files last written
before the run started, *e.g.* by an earlier run with the same output path; this includes files that the job copied with
their old modification time.

.. code-block:: python

    from xtl.jobs import DirectoryMode, Job
    from xtl.jobs.provenance import artifact


    class CopyJob(Job[CopyConfig]):
        _provenance = True
        _directory_mode = DirectoryMode.PERMANENT  # or the record goes with the directory

        def _provenance_inputs(self):
            return [artifact(self.config.source, 'text')]

        def _provenance_outputs(self, result):
            return [artifact(self.config.target, 'text.copy')]

Recorded runs can be found and opened later, also after they were moved, with
:class:`~xtl.jobs.provenance.runs.JobRun`.

Summaries
---------

A job that records its runs can also keep the results that matter, *e.g.* the statistics in a program's log file. It
names a subclass of :class:`~xtl.jobs.provenance.runs.JobSummary`, which has the values as options and reads them in
``from_run()``:

.. code-block:: python

    from xtl.jobs.provenance import JobSummary, Outcome


    class CopySummary(JobSummary):
        lines: int = Option(..., desc='Lines in the copy')

        @classmethod
        def from_run(cls, run):
            return cls(lines=len(run.config.target.read_text().splitlines()))

        def get_outcome(self):
            return Outcome() if self.lines else Outcome('failed', 'The copy is empty')

        def get_metrics(self):
            return {'lines': self.lines}


    class CopyJob(Job[CopyConfig]):
        _provenance = True
        _summary = CopySummary

After each run, the job reads its summary, saves it as ``xtl-summary.json`` in its directory, and returns it as
``result.summary``. The record gets the saved file, and what ``get_metrics()``, ``get_versions()`` and ``get_files()``
give, unless a ``_provenance_*()`` method of the job gives the same metric, program or role. The outcome is recorded as
the metric ``outcome``:

- ``complete``, the default: the job succeeds;
- ``partial``: the job succeeds, with the text of the outcome as a warning in its log;
- ``failed``: the job fails with a :class:`~xtl.jobs.exceptions.JobFailedError`.

A failed run is summarized too, as far as its output goes, and keeps its own error. Two kinds of runs have no summary:
cancelled ones, and those that fail with an error in a directory that existed before, which may hold the output of an
earlier run. The summary of an earlier run is deleted when a new one starts in the same directory. If a summary can't be
read or saved, that is reported in the job's log, and the job's outcome stands.

``from_run()`` is called before the record is complete, so it should use only the directory, the configuration and the
steps of the run, not its status or outputs. It runs in a thread, which isn't counted in the job's resources (see
:doc:`pools`), so it should be quick: a job with more to compute does that in ``_execute()``.

Tables of runs
^^^^^^^^^^^^^^

A :class:`~xtl.jobs.provenance.reports.Report` has tables of recorded runs, one for each type of job. Every run has its
directory, status, start, duration and error, and the metrics in its record. The summary can say how the metrics are
called and shown:

.. code-block:: python

    from xtl.jobs.provenance import Column


    class CopySummary(JobSummary):
        ...

        @classmethod
        def get_columns(cls):
            return {'runs': [Column('lines', 'Lines in the copy', format=',d', better='higher', is_key=True)]}

- ``is_key`` columns are shown in a terminal, where there's only space for a few, and at first in an HTML page;
- ``better`` colors the values, where that is possible;
- ``description`` says what the values are, when the mouse is over the header in an HTML page;
- ``is_detailed`` columns are left out unless they are asked for. Use it for values that aren't in the summary, and have
  to be read from the output again.

For values that aren't metrics, and for more tables, *e.g.* one with a row for each dataset of a run, override
``get_rows()`` too:

.. code-block:: python

        @classmethod
        def get_columns(cls):
            return {
                'runs': [Column('lines', 'Lines in the copy', is_key=True)],
                'words': [Column('word', 'Word', is_key=True), Column('count', 'Count', is_key=True)],
            }

        @classmethod
        def get_rows(cls, run, table, *, detailed=False):
            if table == 'runs':
                return super().get_rows(run, table)
            return [{'word': word, 'count': n} for word, n in run.summary.words.items()] if run.summary else []

``run.summary`` is None for a run without one, *e.g.* since it was cancelled. An error in ``get_rows()`` leaves the cells
of that run empty, and the report says why.

A report is called "Run report", unless the summary gives it another title:

.. code-block:: python

        @classmethod
        def get_title(cls):
            return 'Copy report'

A report of several types of jobs has the title only if they all give the same one.

To share a report, :func:`~xtl.jobs.provenance.hiding.hide` makes a copy without the names of users and computers, the
commands, or absolute paths. It looks for them in all values of the tables, also in those of ``get_rows()``. Paths are
found most reliably if they are :class:`~pathlib.Path` objects and not part of a text.

Class attributes
----------------

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Attribute
     - Default
     - Meaning
   * - ``_job_prefix``
     - ``<package>_<name>``
     - Start of the names of the directories made for the job, *e.g.* ``xtl_saxs_compare`` for ``SAXSCompareJob`` (see
       `Job directory`_).
   * - ``_directory_mode``
     - ``NONE``
     - What the job needs its directory for (see `Job directory`_); ``TEMPORARY`` for batch jobs, and that of its
       steps for a stepped job.
   * - ``_provenance``
     - ``False``
     - Write a record of each run in the job directory (see `Run records`_); its steps write theirs.
   * - ``_summary``
     - ``None``
     - The class that holds the summary of a run (see `Summaries`_); needs ``_provenance = True``.
   * - ``_resources``
     - ``None``
     - The job type's resource limit, used when its configuration has none (see :doc:`pools`).
   * - ``_dependencies``
     - empty
     - Names of the external programs the job needs, as in the ``[dependencies]`` section of ``xtl.toml`` (e.g.
       ``{'atsas'}``); ``dependencies()`` returns them. They are checked before the job runs, and a missing one fails
       the job with a :class:`~xtl.jobs.exceptions.DependencyError` (see :doc:`batch-jobs`).
   * - ``_programs``
     - ``None``
     - Names of the programs of its dependencies that the job runs (e.g. ``{'datcmp'}``), if not all that they
       provide; ``programs()`` returns them. The job doesn't fail if another one is missing.

Jobs and pools
--------------

A pool runs many jobs, up to ``max_jobs`` at a time, in one of four ways: one after the other (``SimplePool``),
concurrently in one event loop (``AsyncPool``), in worker threads (``ThreadedPool``) or in worker processes
(``MultiprocessPool``). See :doc:`pools`.

A job meets two kinds of pool:

- its **parent pool**, the pool it was submitted to, as ``self.pool`` (``None`` for a job run directly);
- **child pools**, which the job opens itself with :meth:`self.get_pool() <xtl.jobs.jobs.base.Job.get_pool>`, e.g. to
  run sub-tasks in parallel. A child pool's jobs share the resources of the job that opened it, and their logs
  appear under its log.

  .. code-block:: python

      async def _execute(self):
          async with self.get_pool('threads', max_jobs=4) as pool:
              pool.submit(StatsJob, configs=[StatsConfig(values=v) for v in self.config.groups])
              return [r.data for r in await pool.launch()]

The jobs of a pool can share three kinds of objects, by name, through their parent pool:

- **locks**, to let one job at a time do something: ``async with self.lock(name):`` (or the pool's default lock
  when no name is given); outside a pool, it locks nothing. A job that takes a lock it already holds waits forever, so
  don't run another job that needs the same lock while holding it
- **queues**, to pass items between jobs: ``self.pool.get_queue(name)``, with ``await put(item)`` and
  ``await get()``
- **states**, dicts shared by all jobs: ``self.pool.get_state(name)``. Each read or write is atomic, but a
  read-modify-write such as ``state['n'] += 1`` needs a lock around it.

They work the same in all four pool types, so a job doesn't need to know which pool runs it:

.. code-block:: python

    async def _execute(self):
        totals = self.pool.get_state('totals')
        async with self.lock():
            totals['n'] = totals.get('n', 0) + len(self.config.values)

.. _jobs-in-workers:

Thread and process pools gotchas
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``ThreadedPool`` and ``MultiprocessPool`` don't run the job instances you submit: they rather serialize and submit the
job to a worker, which builds a new job instance. Hence:

- **Define job and configuration classes at module level**, in an importable module: a process worker imports them
  by name, and can't find a class defined inside a function or in a script run as ``python script.py``.
- **Put everything a job needs in its configuration.** Attributes set on the job object don't reach the worker.
- **Read the outcome from the results** that ``launch()`` returns: the submitted job object isn't updated.
- **Create every named lock, queue and state with the pool before launching** (``pool.get_state('totals')``): a
  worker can't create new ones, and raises :class:`KeyError` for a name the pool doesn't have. Only the default lock is
  always there.
- **Use picklable values in a process pool:** results, and what goes into queues and states, cross from one process
  to another.
- **Don't rely on module state** set at run time (globals, monkeypatches) in a process pool: a worker process starts
  from a fresh import on Windows and macOS. ``xtl.settings`` is the exception: the pool sends the parent's settings
  with each job.

:doc:`internals` shows what travels.
