.. |SimplePool| replace:: :class:`SimplePool <xtl.jobs.pools.local.SimplePool>`
.. |AsyncPool| replace:: :class:`AsyncPool <xtl.jobs.pools.local.AsyncPool>`
.. |ThreadedPool| replace:: :class:`ThreadedPool <xtl.jobs.pools.threads.ThreadedPool>`
.. |MultiprocessPool| replace:: :class:`MultiprocessPool <xtl.jobs.pools.processes.MultiprocessPool>`
.. |Resources| replace:: :class:`Resources <xtl.jobs.resources.Resources>`
.. |JobResults| replace:: :class:`JobResults <xtl.jobs.results.JobResults>`
.. |JobStatus| replace:: :class:`JobStatus <xtl.jobs.results.JobStatus>`

Pools
=====

A pool runs many jobs, at most ``max_jobs`` at a time. All pools have the same interface, so any job runs in any of
them; they differ in where the jobs run.

The pool types
--------------

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Pool
     - Runs the jobs
     - Best for
   * - |SimplePool|
     - in the event loop, one after the other
     - running jobs strictly in order, e.g. while debugging
   * - |AsyncPool|
     - in the event loop, concurrently
     - batch jobs, and anything that mostly waits (e.g. API calls)
   * - |ThreadedPool|
     - in worker threads
     - Python code that blocks but releases the GIL (I/O, numpy, C extensions)
   * - |MultiprocessPool|
     - in worker processes
     - CPU-bound Python code; slower to start

Thread and process pools build a copy of each job in the worker, which brings a few rules
(:ref:`jobs-in-workers`).

Where a pool type is configurable, it goes by name: ``'simple'``, ``'async'``, ``'threads'`` or ``'processes'``
(``JobPool('threads').get()`` returns |ThreadedPool|).

Running jobs
------------

Running jobs in a pool takes three steps: open the pool, submit the jobs, and launch them.

.. code-block:: python

    from xtl.jobs import ThreadedPool

    configs = [StatsConfig(values=v) for v in ([1, 2, 3], [2, 4, 6], [], [5, 5])]

    async with ThreadedPool(max_jobs=2, name='stats') as pool:  # 1. open
        jobs = pool.submit(StatsJob, configs=configs)           # 2. submit
        results = await pool.launch()                           # 3. launch

    [job.job_id for job in jobs]  # ['StatsJob-1', 'StatsJob-2', 'StatsJob-3', 'StatsJob-4']
    [r.success for r in results]  # [True, True, False, True]

#. **Open** the pool with ``async with``. Its arguments are ``max_jobs``, how many jobs run at once, and optionally a
   ``name``, shown in its logs, and a ``logger_config`` (:doc:`logging`). A pool is single-use: once it has exited,
   entering it again raises :class:`RuntimeError`, so create a new one for the next batch.
#. **Submit** jobs with :meth:`~xtl.jobs.pools.base.BasePool.submit`: a job class and a list of configurations, one per
   job. The pool numbers the jobs (``StatsJob-1``, ``StatsJob-2``...) and returns them. Nothing runs yet.
#. **Launch** them with :meth:`~xtl.jobs.pools.base.BasePool.launch`, which runs the jobs submitted so far and returns
   their |JobResults| in the order they were submitted. To handle each result as soon as its job finishes instead,
   stream them:

   .. code-block:: python

       async for result in await pool.launch('stream'):
           print(result.job_id, result.success)

   You can submit and launch again within the same ``async with``; each launch runs only the jobs submitted since the
   previous one.

**Dependencies:** before a launch runs its jobs, the pool checks the external programs they need (``_dependencies``,
see :doc:`batch-jobs`), once for all of them: each dependency is checked once per compute site and shell, and the
outcome is remembered, so the jobs don't check again when they start (in a process pool, the workers receive it with
the settings). A job whose dependency is missing doesn't run: its result has a
:class:`~xtl.jobs.exceptions.DependencyError`, its status is ``FAILED``, and the other jobs run as usual. Nothing is
checked if ``dependencies.check`` is off in ``xtl.toml``.

**When something fails:** a failing job doesn't stop the others; its exception is in its result (above, the empty list
in ``StatsJob-3``). An exception in your own code inside the ``async with`` block, ``Ctrl+C`` or a cancellation is
different: the pool stops the running jobs (see `Cancellation`_), and the exception propagates.

Job status
----------

While the jobs run, the pool knows where each one stands, as a |JobStatus|: ``SUBMITTED``, ``QUEUED`` (launched,
waiting for a slot), ``RUNNING``, ``DONE``, ``FAILED`` or ``CANCELLED``:

.. code-block:: python

    async with AsyncPool(max_jobs=2) as pool:
        pool.submit(StatsJob, configs=configs)
        task = asyncio.create_task(pool.launch())
        ...
        pool.counts()  # {JobStatus.QUEUED: 2, JobStatus.RUNNING: 2, JobStatus.DONE: 0, ...}
        pool.status    # {'StatsJob-1': JobStatus.RUNNING, 'StatsJob-2': JobStatus.RUNNING, 'StatsJob-3': ...}

Both return copies, which stay readable after the pool exits, e.g. to draw a progress bar from another thread.

Cancellation
------------

A pool cancels its running and waiting jobs when:

- your code inside the ``async with`` block raises an exception
- ``Ctrl+C`` is pressed
- the task that awaits ``launch()`` is cancelled, e.g. by a timeout:

.. code-block:: python

    async with ThreadedPool(max_jobs=2) as pool:
        pool.submit(SlowJob, configs=configs)
        results = await asyncio.wait_for(pool.launch(), timeout=60)  # TimeoutError after 60 s

The exception (here :class:`TimeoutError`) propagates once the jobs have stopped, and there are no results; the
pool's ``status`` shows each job as ``CANCELLED``.

**What a job sees:** :class:`asyncio.CancelledError`, raised at the ``await`` where it waits, in every pool type (in a
thread or process pool, within a fraction of a second). Clean up in a ``finally`` block:

.. code-block:: python

    class SlowJob(Job[JobConfig]):
        async def _execute(self):
            try:
                await asyncio.sleep(600)
            finally:
                self.logger.info('cleaning up')  # runs when the job is cancelled too

A batch job stops the programs it started (:doc:`batch-jobs`).

**A job that doesn't stop**, because it catches the cancellation, or blocks without awaiting (e.g. ``time.sleep()``, a
long computation), gets a grace period of 15 seconds. Then a process pool ends its worker processes, while a thread
pool, which can't end a thread, waits for it.

If a worker process dies (a crash, or the system killing it for memory), the process pool is broken: the jobs running
at the time, and every job launched later in that pool, fail with
:class:`~concurrent.futures.process.BrokenProcessPool`.

Resources
---------

Pools share a machine's resources: a count of ``jobs``, ``threads`` and ``processes`` (a |Resources|). The totals come
from the ``[jobs.resources]`` section of ``xtl.toml`` (by default, the number of CPU cores each).

- A pool takes its share when it's entered and gives it back on exit. If not enough is free, entering waits for
  another pool to give some back.
- A job can ask for less than its pool's share: its configuration's ``resources``, or else its class's
  ``_resources``.
- A pool opened inside a job (:meth:`~xtl.jobs.jobs.base.Job.get_pool`) gets its share from the pool that runs the job, so
  nested pools never use more than their parent. ``get_pool()`` lowers ``max_jobs`` to that share, with a warning;
  ``max_jobs=None`` takes all of it. Child pools of one parent share its share: one that doesn't fit waits on
  entering until another gives some back.

Sharing state between jobs
--------------------------

Locks, queues and states that the jobs use must be created with the pool before launching (see :doc:`jobs` for
using them inside a job):

.. code-block:: python

    async with ThreadedPool(max_jobs=8) as pool:
        state = pool.get_state('counts')
        state['n'] = 0
        pool.submit(Counter, configs=[None] * 32)  # each job adds 1, under the pool's default lock
        await pool.launch()
        state['n']  # 32

Values in a ``MultiprocessPool``'s queues and states cross processes, so they must be picklable.

Pools with a live display: ``LivePool``
---------------------------------------

The command line tools use ``xtl.tui.pools.live_pool.LivePool``, which wraps a pool and draws a progress bar and the
jobs' latest log lines on the console:

.. code-block:: python

    from xtl.tui.console import ConsoleIO

    console = ConsoleIO(verbose=0, debug=False)
    async with console.get_pool('async', max_jobs=4) as pool:
        pool.submit(StatsJob, configs=configs)
        results = await pool.launch()

The progress bar shows the jobs that are done in green, those that have failed in red, and those that are running in
blue, followed by their counts: ``24+3/60`` are 24 jobs done and 3 failed, out of 60. The spinner says what the pool does,
and with ``verbose`` it is also written out: ``starting``, ``12 running``, ``waiting`` (nothing runs now) or
``cancelling``. With ``fancy_progress=False``, which the tools get from ``cli.format.fancy_progress`` in ``xtl.toml``, or
without colors, there is a simple bar of the jobs that have finished.

It has the same ``submit()``, ``launch()`` and shared-state methods. In addition, every job writes ``xtl.log`` in its
job directory (unless ``cli.job_logs = false`` in ``xtl.toml``). If jobs fail, it says how many once the pool has exited,
with the command that shows their errors in the log of the tool:

.. code-block:: text

    2 of 40 jobs failed
    To see the errors:
      xtl.admin logs show ~/.local/state/xtl/xtl.saxs/xtl.saxs_compare_20260131-154500.log --errors

Without such a log (``cli.cmd_logs = false``, or a console that isn't used by one of XTL's tools), it prints the errors
instead. A tool that reports failed jobs itself turns that off with ``print_job_errors=False``.

With ``report_jobs=True``, the pool prints how each job ended as it ends, and the total once it has exited. What is
missing in partial results comes from the summary of the job (see :doc:`jobs`):

.. code-block:: text

    Run 1: completed, processed/xtl_autoproc_run01
    Run 3: partial (only isotropic data), processed/xtl_autoproc_run03
    Run 2: failed, processed/xtl_autoproc_run02
      Error: No reflections were written
    Ran 3 jobs in 0:42:10: 2 completed (1 partial), 1 failed
    List of runs: ~/.local/state/xtl/xtl.autoproc/xtl.autoproc_process_20260131-154500_runs.csv

The list of runs is written by every tool whose jobs are recorded and keep their directory, also without
``report_jobs``. It's a CSV file with one column, ``job_dir``, to which each run is added as it ends; runs that were
stopped with Ctrl+C are added if they ran in an ``'async'`` or ``'simple'`` pool. The report goes to stdout, since the
tool asked for it. Otherwise, only the line with the list is printed, to stderr, so that it doesn't get in the way of
what the tool prints for other programs.

:doc:`xtl.jobs summarize </cli/xtl.jobs>` makes tables of the runs in a list.

Pools that run at the same time with the same console share one display, with a progress bar for each. Give them a
``label``, which is written at their bars, before their messages and at their number of failed jobs; otherwise their bars
say ``Running``. The ``title`` of the panel is that of the first pool (default: ``Job logs``). What went wrong is printed
when the last one has exited:

.. code-block:: python

    async with console.get_pool('processes', max_jobs=4, title='Data reduction', label='Plotting') as plots:
        async with console.get_pool('async', max_jobs=4, label='Merging') as merges:
            ...

The messages of the jobs, and what the tool prints with its console, are also in the log of the command (see
:ref:`command-logs`). For output that other programs read, use ``console.print_plain()``: it prints text as it is.
Its warnings then go to stderr, with ``stderr=True``, which all ``print`` methods have. ``console.print_table()`` prints a
:class:`~xtl_core.containers.tables.Table`, and ``console.ask()`` asks for text or a number.

A command line tool gets its console from the decorator :func:`~xtl.cli.utilities.console.attach_console`, which adds
the flags that the tool asks for, and says what the tool needs:

.. code-block:: python

    from xtl.cli.utilities.console import attach_console
    from xtl.tui.console import ConsoleIO


    @app.command('compare')
    @attach_console(jobs=True, requires=['atsas'])
    async def cli_saxs_compare(..., *, console: ConsoleIO):
        async with console.get_pool('async', max_jobs=4) as pool:
            ...

It also runs an ``async`` tool in an event loop. ``--debug`` is always there, and ``--verbose`` unless turned off.
``jobs=True`` adds the flags for jobs, such as ``--compute-site`` and ``--modules``, which are in the settings when the
tool starts, and ``yes=True`` adds ``--yes``, for tools that ask with ``console.confirm_or_exit()``. In the help, these
come after the tool's own flags.

``requires`` names the external programs that the jobs need: ``'atsas'`` for all programs of a dependency, or
``'atsas:datcmp'`` for only one of them, as for jobs with ``_programs`` (see :doc:`batch-jobs`). ``systems`` names the
operating systems that the tool runs on (``linux``, ``macos``, ``windows``; all by default). Both are checked once,
before the tool starts; its pools and jobs then find the outcome and don't check again. A tool that can also do
something without them, *e.g.* only show what it would run, turns that off with ``check=False`` and calls
``console.check_requirements()`` when it needs them.

If a program is missing, the tool prints what's missing to stderr (and what the check printed, with ``-v``) and exits
with code 5 (see :ref:`exit-codes`). The tool's log always has what was checked, and where.

Each problem gets a line of its own, which says what is missing and what needs it, *e.g.*:

.. code-block:: text

    Missing dependencies:
    - module atsas/9.9 not found (required for atsas)
    - executables datcmp, datop not found (required for atsas)
    Run with -v to see what the checks printed.

Other lines read ``module command `envmodule` not found (required for atsas, to load atsas/4.1.3)``, ``module gcc/12
not found (loaded for every job)``, ``atsas could not be checked: <reason>`` (*e.g.* the check didn't finish, or an
unsafe module name) or ``unknown dependency <name>``. With one of the last two, the title is ``Problems with
dependencies:``, since the program may well be there. A job's :class:`~xtl.jobs.exceptions.DependencyError` uses the
same lines.
