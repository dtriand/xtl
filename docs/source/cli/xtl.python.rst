``xtl.python``
==============
The ``xtl.python`` command runs the Python that XTL is installed with. Use it for your own scripts that import ``xtl``:
it works without activating XTL's environment first, *e.g.* when XTL was installed with ``uv tool`` or comes from a
module.

.. code-block:: console

   $ xtl.python script.py --flag
   $ xtl.python -c "import xtl; print(xtl.__version__)"
   $ xtl.python

The last one starts an interactive session. Everything after ``xtl.python`` goes to Python, so ``xtl.python --help``
shows Python's own help. Unlike XTL's other commands, it doesn't write a log.

Scripts
-------
On Linux and macOS, a script can also name ``xtl.python`` in its first line:

.. code-block:: python

   #!/usr/bin/env xtl.python
   import xtl

   print(xtl.__version__)

It then runs like any other program:

.. code-block:: console

   $ chmod +x script.py
   $ ./script.py

Other packages
--------------
A script can only import what is installed in XTL's environment. To see which one that is:

.. code-block:: console

   $ xtl.python -c "import sys; print(sys.prefix)"

Environments that were made with ``uv`` don't have ``pip``, so ``xtl.python -m pip`` may not work there. With ``uv``,
give it the path of the environment instead:

.. code-block:: console

   $ uv pip install --python <path of the environment> <package>
