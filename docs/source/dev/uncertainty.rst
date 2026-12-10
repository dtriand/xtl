.. |ValueSU| replace:: :class:`ValueSU <xtl.math.uncertainty.ValueSU>`
.. |ValueSUArray| replace:: :class:`ValueSUArray <xtl.math.uncertainty.ValueSUArray>`

Values with uncertainties
=========================

:mod:`xtl.math.uncertainty` reads and writes numbers with a standard uncertainty (s.u., formerly *esd*), such as
``78.86015(7)`` for 78.86015 ± 0.00007. |ValueSU| holds one value, |ValueSUArray| many; both have the same methods,
and the array's are vectorized.

Quickstart
----------

.. code-block:: python

   from xtl.math.uncertainty import ValueSU, ValueSUArray

   x = ValueSU.from_str('1330(36)')   # ValueSU(value=1330.0, su=36.0)
   value, su = x                      # unpacks like a tuple

   str(x)                             # '1330(36)'
   f'{x:pm}'                          # '1330 ± 36'
   x.format('latex', exponent='after')  # '(1.330 \pm 0.036) \times 10^{3}'
   x.round()                          # ValueSU(value=1330.0, su=40.0)

   a = ValueSUArray.from_strs(['1.234(12)', '5', '2.5 +/- 0.3'])
   a.values, a.sus                    # numpy arrays; the s.u. is nan where missing
   a.format()                         # ['1.234(12)', '5', '2.5(3)']
   a[0]                               # ValueSU(value=1.234, su=0.012)

Formatting
----------

:meth:`~xtl.math.uncertainty.ValueSU.format` takes these options, plus the units and prefixes below:

``notation``
   ``'parentheses'`` (the default), ``'plus_minus'`` or ``'latex'``.
``max_su_digits``
   The maximum number of significant digits of the s.u.; 2 by default.
``symbol``
   The ± symbol of ``'plus_minus'``: ``'±'`` by default, or e.g. ``'+/-'`` for ASCII output.
``exponent``
   ``None`` (the default) for fixed point; ``'after'`` or ``'before'`` the s.u. for scientific notation. Only
   ``'parentheses'`` tells the two apart.

For ``ValueSU(1.234e-5, 4.1e-7)``:

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - ``notation``
     - ``exponent``
     - Output
   * - ``'parentheses'``
     - ``None``
     - ``0.00001234(41)``
   * - ``'parentheses'``
     - ``'after'``
     - ``1.234(41)e-05``
   * - ``'parentheses'``
     - ``'before'``
     - ``1.234e-05(41)``, as CIF writes them
   * - ``'plus_minus'``
     - ``None``
     - ``0.00001234 ± 0.00000041``
   * - ``'plus_minus'``
     - ``'after'``
     - ``(1.234 ± 0.041)e-05``
   * - ``'latex'``
     - ``'after'``
     - ``(1.234 \pm 0.041) \times 10^{-5}``

A value without a s.u. (``None``, ``nan``, zero or negative) is written alone: ``ValueSU(2.0)`` gives ``2``.

In f-strings, the format spec ``[.N][pm|L][e]`` sets the maximum s.u. digits, the ± or LaTeX notation and
scientific notation (with the exponent after the s.u.):

.. code-block:: python

   x = ValueSU(1330.0, 36.47)
   f'{x}'       # '1330(36)'
   f'{x:.1}'    # '1330(40)'
   f'{x:pm}'    # '1330 ± 36'
   f'{x:L}'     # '1330 \pm 36'
   f'{x:e}'     # '1.330(36)e+03'
   f'{x:.1pme}' # '(1.33 ± 0.04)e+03'

Units and prefixes
------------------

``unit`` writes a unit after the number, and ``prefix`` scales it to an SI prefix (``True``) or a binary one
(``'binary'``: Ki, Mi, …), chosen from the larger of the value and its s.u. With ± or LaTeX, the number is put in
parentheses so that the unit applies to both:

.. code-block:: python

   x = ValueSU(0.01234, 0.00041)
   x.format(unit='s', prefix=True)                   # '12.34(41) ms'
   x.format('plus_minus', unit='s', prefix=True)     # '(12.34 ± 0.41) ms'
   x.format('latex', unit='s', prefix=True)          # '(12.34 \pm 0.41)\,\mathrm{ms}'
   ValueSU(1330, 36).format(unit='B', prefix='binary')  # '1.299(35) KiB'
   ValueSU(1330, 36.47).format(unit='s')             # '1330(36) s'

As with exponents, the prefix follows the rounded value: ``ValueSU(9.9996e-4, 1e-6)`` gives ``1.000(1) ms``, not
``1000(1) µs``. ``ascii_only=True`` writes micro as ``u``. A prefix and an exponent can't be used together.

:func:`~xtl.math.format.human_readable` formats plain numbers the same way, rounded to a number of significant digits
instead (``human_readable(0.0123456, 's')`` gives ``'12.3 ms'``), and passes a |ValueSU| on to ``format()``:
``human_readable(x, 's')`` gives ``'12.34(41) ms'``.

Rounding
--------

The s.u. is rounded to at most ``max_su_digits`` significant digits, and the value to the same decimal place:

- **No trailing zero:** 0.100 with 2 digits is written as ``(1)`` in the first decimal, not ``(10)`` in the
  second: ``ValueSU(5.0, 0.0996)`` gives ``5.0(1)``.
- **Rounding can add a digit:** 0.0996 rounds to 0.10, so it keeps one decimal less. In scientific notation, a
  mantissa that rounds to 10 moves to the next exponent: ``ValueSU(9.9996e-5, 1e-6).format(exponent='after')``
  gives ``1.00(1)e-04``, not ``10.0(1)e-05``.
- **A s.u. of 10 or more:** the value is written to the units and the rounded s.u. in full:
  ``ValueSU(1330.0, 36.47).format(max_su_digits=1)`` gives ``1330(40)``.
- **Halves** round to even, as Python's :func:`round` does.

:meth:`~xtl.math.uncertainty.ValueSU.round` applies the same rules to the numbers themselves (with 1 digit by
default) and returns a new |ValueSU|.

Parsing
-------

:meth:`ValueSU.from_str() <xtl.math.uncertainty.ValueSU.from_str>` and
:meth:`ValueSUArray.from_strs() <xtl.math.uncertainty.ValueSUArray.from_strs>` read all the notations above, whatever
was used to write them:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Input
     - Read as
   * - ``78.86015(7)``, ``388(21)``
     - s.u. in units of the last digit: 0.00007, 21
   * - ``1.5e-3(2)``, ``1.5(2)e-3``
     - exponent before or after the s.u.: 0.0015 ± 0.0002
   * - ``12.3(1.2)``
     - a s.u. with a decimal point is absolute: 12.3 ± 1.2
   * - ``2.34 ± 0.05``, ``2.34 +/- 0.05``, ``2.34+-0.05``
     - 2.34 ± 0.05
   * - ``(1.23 ± 0.04)e-05``
     - the exponent applies to both: 1.23e-05 ± 4e-07
   * - ``$(1.23 \pm 0.04) \times 10^{-5}$``
     - LaTeX, with or without ``$``: 1.23e-05 ± 4e-07
   * - ``1.5D-03``
     - Fortran exponents: 0.0015
   * - ``.``, ``?``, empty
     - missing: ``ValueSU(nan)``

Anything else raises :class:`ValueError`, including ``nan``, ``inf`` and ``1_000``, which :class:`float` would
accept.

Arrays
------

|ValueSUArray| holds the values and the s.u. as two numpy arrays, ``values`` and ``sus``, with ``nan`` for a missing
s.u. It gives the same results as |ValueSU|, element by element, but does the rounding on whole arrays, so use it for
columns of numbers rather than looping over |ValueSU|: formatting a million values takes about a third of the time.

Indexing with an integer gives a |ValueSU|; a slice, a mask or an index array gives a |ValueSUArray|. ``len()`` and
iteration work as for a list of |ValueSU|.

See also the :doc:`API reference </api/xtl.math.uncertainty>`.
