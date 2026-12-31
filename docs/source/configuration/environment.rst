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

.. _env-xtl-cli-theme:

``XTL_CLI_THEME``
-----------------
The background of this terminal: ``dark``, ``light``, or ``auto``. It is used instead of ``theme`` in ``[cli.terminal]``
of the config file (see :ref:`config-terminal`), *e.g.* if you have terminals with different backgrounds. Anything else
is ignored, and so is the variable unless ``style`` is ``xtl``.

.. set-env:: XTL_CLI_THEME light

.. _env-editor:

``EDITOR`` and ``VISUAL``
-------------------------
Certain XTL programs (like ``xtl.config edit --editor``) require a text editor. Many other programs use these variables too, *e.g.* Git. If both are
set, XTL uses ``VISUAL``. If neither is set, it uses Notepad on Windows, and the first of ``nano``, ``vim`` and ``vi``
that is installed on other systems.

An editor with a window of its own needs an option to wait until the file is closed. Otherwise, XTL
thinks that you are done as soon as the window opens. These are the values for some common editors:

.. tab-set::
   :sync-group: os

   .. tab-item:: Windows
      :sync: windows

      .. list-table::
         :header-rows: 1
         :widths: 25 75

         * - Editor
           - Value
         * - Microsoft Edit
           - ``edit``
         * - Notepad
           - ``notepad``
         * - Notepad++
           - ``"C:\Program Files\Notepad++\notepad++.exe" -multiInst -nosession``
         * - PyCharm
           - ``pycharm64 --wait``
         * - Sublime Text
           - ``"C:\Program Files\Sublime Text\subl.exe" --wait``
         * - Vim
           - ``vim``
         * - VS Code
           - ``code --wait``

      If the program isn't found, give its full path, in double quotes if there are spaces in it.

   .. tab-item:: macOS
      :sync: macos

      .. list-table::
         :header-rows: 1
         :widths: 25 75

         * - Editor
           - Value
         * - Emacs
           - ``emacs -nw``
         * - Nano
           - ``nano``
         * - PyCharm
           - ``pycharm --wait``
         * - Sublime Text
           - ``subl --wait``
         * - Vim
           - ``vim``
         * - VS Code
           - ``code --wait``

      PyCharm, Sublime Text and VS Code may need their command to be installed first. In VS Code, run *Shell Command:
      Install 'code' command in PATH* from the command palette.

   .. tab-item:: Linux
      :sync: linux

      .. list-table::
         :header-rows: 1
         :widths: 25 75

         * - Editor
           - Value
         * - Emacs
           - ``emacs -nw``
         * - gedit
           - ``gedit --wait``
         * - Kate
           - ``kate --block``
         * - Nano
           - ``nano``
         * - PyCharm
           - ``pycharm --wait``
         * - Sublime Text
           - ``subl --wait``
         * - Vim
           - ``vim``
         * - VS Code
           - ``code --wait``

To set the editor for the current terminal:

.. set-env:: EDITOR "code --wait"
   :windows: code --wait

To set it for all new terminals (with zsh, the default on macOS, use ``~/.zshrc`` instead of ``~/.bashrc``):

.. shell-command::
   :bash: echo 'export EDITOR="code --wait"' >> ~/.bashrc
   :pwsh: [Environment]::SetEnvironmentVariable('EDITOR', 'code --wait', 'User')
   :cmd: setx EDITOR "code --wait"

In PowerShell, put a value that has double quotes in it between single quotes, as in the last example.

.. seealso::
   :mod:`xtl.shared.environment` for the variables, :mod:`xtl_core.system.environment` for :class:`~xtl_core.system.environment.EnvVar`.
