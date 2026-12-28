.. |Table| replace:: :class:`Table <xtl_core.containers.tables.Table>`
.. |MissingValue| replace:: :class:`MissingValue <xtl_core.containers.tables.MissingValue>`
.. |MissingValueConfig| replace:: :class:`MissingValueConfig <xtl_core.containers.tables.MissingValueConfig>`
.. |numpy| replace:: :mod:`numpy`
.. |array| replace:: :func:`numpy.ndarray`
.. |pandas| replace:: :mod:`pandas`
.. |DataFrame| replace:: :class:`pandas.DataFrame <pandas.DataFrame>`
.. |rich| replace:: :mod:`rich`
.. |RichTable| replace:: :class:`rich.Table <rich.table.Table>`

Tables
======

The :mod:`xtl_core.containers.tables` module provides the |Table| class for handling 2D tabular data. |Table| provides slicing
capabilities similar to |DataFrame|, handles serialization of missing values and supports various import/export options.

Quickstart
----------

The module provides three main classes: |Table|, |MissingValue| and |MissingValueConfig|.
Below is a simple example:

.. code-block:: python

   from xtl_core.containers.tables import Table

   # Create a table with data and headers
   table = Table(
       data=[
           [1, 'Alpha', 10.5, True],
           [2, 'Beta', 20.3, False],
           [3, 'Gamma', 30.7, True]
       ],
       headers=['ID', 'Name', 'Value', 'Active']
   )

   # Access data using pandas-like slicing
   subset = table['Name':'Active', 1:3]  # Slice by column names and row indices
   single_value = table['Name', 2]  # Get the name in the third row: 'Gamma'

   # Modify data
   table['Value', 2] = 35.0  # Update a single value
   table['ID'] = [10, 20, 30]  # Update an entire column

   # Export to different formats
   csv_string = table.to_csv()
   pandas_df = table.to_pandas()
   numpy_array = table.to_numpy()
   rich_table = table.to_rich()  # For console printing

Missing values are handled automatically:

.. code-block:: python

   table = Table(
       data=[
           ['A', 1, 'x'],
           ['B', 'N/A', 'y'],
           ['C', 3, None]
       ],
       headers=['Col1', 'Col2', 'Col3'],
       missing_values=['N/A', None],  # Treat these as missing
       missing_value_repr='-'         # And represent them as '-'
   )

   print(table)
   # Col1 | Col2 | Col3
   # -----+------+-----
   # A    | 1    | x
   # B    | -    | y
   # C    | 3    | -

Core Concepts
-------------

Table initialization
^^^^^^^^^^^^^^^^^^^^

A |Table| can be initialized in several ways:

1. Directly with data and headers:

   .. code-block:: python

      table = Table(
          data=[[1, 'A'], [2, 'B'], [3, 'C']],
          headers=['Number', 'Letter']
      )

2. Empty table with predefined headers:

   .. code-block:: python

      # Create an empty table first, then add rows one by one
      table = Table(headers=['Name', 'Age', 'City'])
      table.add_row(['John', 30, 'New York'])
      table.add_row(['Alice', 25, 'London'])

3. From other data structures:

   .. code-block:: python

      # Create from a dictionary with column names as keys
      table = Table.from_dict({
          'Name': ['John', 'Alice', 'Bob'],
          'Age': [30, 25, 35],
          'City': ['New York', 'London', 'Paris']
      })

      # Create from a numpy array with optional headers
      import numpy as np
      array = np.array([[1, 2, 3], [4, 5, 6]])
      table = Table.from_numpy(array, headers=['A', 'B', 'C'])

      # Create from a pandas DataFrame
      import pandas as pd
      df = pd.DataFrame({'A': [1, 2], 'B': [3, 4]})
      table = Table.from_pandas(df)

   NaN values of an array, and the values pandas considers missing (``None``, NaN, ``NaT``, ...), become missing
   values, unless a |MissingValueConfig| is given as ``missing_values``.


Appending data
^^^^^^^^^^^^^^

Data can easily be appended to an existing |Table| using either dedicated methods or Python built-in operations:

.. code-block:: python

   table = Table(
          data=[[1, 'A'], [2, 'B']],
          headers=['Number', 'Letter'],
          missing_values=[None],
          missing_value_repr='?'
      )

   # Append a row
   table.add_row([3, 'C'])
   table += [4, 'D']       # Using the += operator
   table += {'Number': 0}  # Only appends the 'Number' column, 'Letter' will be MissingValue
   print(table)
   # Number | Letter
   # -------+-------
   # 1      | A
   # 2      | B
   # 3      | C
   # 4      | D
   # 0      | ?

   # Append a column
   table.add_col(['a', 'b', 'c', 'd', None], col_name='Lowercase')
   table |= {'IsEven': [False, True, False, True, True]}  # Using the |= operator
   table.add_col('Empty')
   print(table)
   # Number | Letter | Lowercase | IsEven | Empty
   # -------+--------+-----------+--------+------
   # 1      | A      | a         | False  | ?
   # 2      | B      | b         | True   | ?
   # 3      | C      | c         | False  | ?
   # 4      | D      | d         | True   | ?
   # 0      | ?      | ?         | True   | ?

Removing data
^^^^^^^^^^^^^

Similarly, data can be removed from a |Table| using methods or Python built-in operations:

.. code-block:: python

   # Remove a row
   table.del_row(4)
   print(table)
   # Number | Letter | Lowercase | IsEven | Empty
   # -------+--------+-----------+--------+------
   # 1      | A      | a         | False  | ?
   # 2      | B      | b         | True   | ?
   # 3      | C      | c         | False  | ?
   # 4      | D      | d         | True   | ?

   # Remove a column
   table.del_col('Lowercase')    # By name
   table.del_col(0)              # By index
   table -= ['IsEven', 'Empty']  # Using the -= operator
   print(table)
   # Letter
   # ------
   # A
   # B
   # C
   # D

Accessing data
^^^^^^^^^^^^^^

|Table| implements a slicing syntax inspired by |DataFrame|, allowing slicing either by name or by index:

.. code-block:: python

   table = Table(
       data=[
           [1, 'Alpha', 10.5, True],
           [2, 'Beta', 20.3, False],
           [3, 'Gamma', 30.7, True]
       ],
       headers=['ID', 'Name', 'Value', 'Active']
   )

   # Get a single column as a Table
   table['Name']

   # Get multiple columns
   table['ID':'Value']  # Columns from 'ID' through 'Value'
   table[0:3]  # First three columns

   # Get a single cell
   table['Name', 2]  # Value at 'Name' column, row index 2
   table[1, 2]  # Value at column index 1, row index 2

   # Get a subset of rows from a column
   table['Value', 1:3]  # Values from rows 1, 2 in 'Value' column

   # Get a rectangular subset
   table['Name':'Active', 1:3]  # Columns 'Name' through 'Active', rows 1, 2

   # Using negative indices (from the end)
   table[-1]  # Last column
   table['Name', -1]  # Last row in 'Name' column

   # Using step in slices
   table[::2]  # Every other column
   table[:, ::2]  # Every other row

You can also set values using similar syntax:

.. code-block:: python

   # Set a single cell
   table['Value', 2] = 35.0

   # Set multiple cells in a column
   table['Value', 1:3] = [25.0, 35.0]

   # Set an entire column
   table['Active'] = [True, True, False]

.. note::

   |Table| does not provide any type of data validation or type checking. It only serves as a structured data container.

Slices and the results of ``+``, ``|`` and ``-`` are new tables with copies of the rows, so changing them leaves the
original as it is. :attr:`headers <xtl_core.containers.tables.Table.headers>` returns a copy too: rename the columns
with ``table.headers = [...]``. Columns with the same name are looked up as the first of them.

Alternatively, |Table| also support methods for accessing and modifying data:

.. code-block:: python

   # Get a row by index
   table.get_row(1)  # Returns the second row

   # Get a column by name or index
   table.get_col('Name')  # By name
   table.get_col(2)  # By index (0-based)

   # Set data for a row
   table.set_row(0, [10, 'Alpha Prime', 15.0, True])

   # Set data for a column
   table.set_col('Active', [False, True, True])

Missing values
^^^^^^^^^^^^^^

|Table| provides support for handling missing values through |MissingValue| and |MissingValueConfig|. Values that should
be treated as missing and their serialization are defined during table initialization:

.. code-block:: python

   # Create a table with potentially missing data
   table = Table(
       data=[
           [1, 'Alpha', 10.5],
           [2, 'Beta', 'N/A'],
           [3, 'Gamma', None]
       ],
       headers=['ID', 'Name', 'Value'],
       missing_values=['N/A', None],  # Values to treat as missing
       missing_value_repr='-'         # Representation for missing values
   )

When you access the data, missing values are returned using the specified representation:

.. code-block:: python

   print(table.data)
   # [[1, 'Alpha', 10.5], [2, 'Beta', '-'], [3, 'Gamma', '-']]

   # Original values are preserved internally
   print(table._data)
   # [[1, 'Alpha', 10.5], [2, 'Beta', MissingValue('N/A')], [3, 'Gamma', MissingValue(None)]]

You can update the missing values configuration at any time, and all values will update accordingly:

.. code-block:: python

   # Change which values are considered missing
   table.missing = ['N/A']  # We no longer treat 'None' as missing

   # Change the representation
   table.missing.repr = '?'

   # All values have been re-evaluated
   print(table)
   # ID | Name  | Value
   # ---+-------+------
   # 1  | Alpha | 10.5
   # 2  | Beta  | ?
   # 3  | Gamma | None

.. _tables-formatting:

Formatting
^^^^^^^^^^

The way values are rendered can be customized on a per-column basis with the ``formats`` argument, which maps column
names to standard Python `format strings <https://docs.python.org/3/library/string.html#formatspec>`_. A format can
either be a format spec (e.g. ``'.2f'``, ``'>8,d'``), which is applied with :func:`format`, or a full format string
containing a replacement field (e.g. ``'{:.1f} keV'``), which is applied with :meth:`str.format`:

.. code-block:: python

   table = Table(
       data=[
           [1, 'Alpha', 10.5, 1234567, 8.04778],
           [2, 'Beta', None, 42, 17.47934],
           [3, 'Gamma', 3.14159, 'n/a', 12.39842]
       ],
       headers=['ID', 'Name', 'Value', 'Counts', 'Energy'],
       missing_values=[None],
       missing_value_repr='-',
       formats={
           'Value': '.2f',            # Two decimal digits
           'Counts': ',d',            # Thousands separator
           'Energy': '{:.1f} keV',    # Format string with units
           'Name': '^'                # Centered text
       }
   )

   print(table)
   # ID |  Name | Value |    Counts |   Energy
   # ---+-------+-------+-----------+---------
   # 1  | Alpha | 10.50 | 1,234,567 |  8.0 keV
   # 2  |  Beta |     - |        42 | 17.5 keV
   # 3  | Gamma |  3.14 |       n/a | 12.4 keV

A few things to note:

- Formats only affect the rendering of the table, *i.e.* printing, :func:`to_rich() <xtl_core.containers.tables.Table.to_rich>`
  and :func:`to_csv() <xtl_core.containers.tables.Table.to_csv>`. The stored data remain unchanged, so
  :attr:`data <xtl_core.containers.tables.Table.data>`, :func:`get_col() <xtl_core.containers.tables.Table.get_col>`,
  :func:`to_numpy() <xtl_core.containers.tables.Table.to_numpy>`, *etc.* return the original values.
- Missing values are never formatted and are always rendered with their representation.
- If a format cannot be applied to a value (*e.g.* ``'.2f'`` on a string), the value is rendered with :class:`str`
  instead.
- The column alignment is determined by the alignment of the format (``<``, ``>`` or ``^``). If the format does not
  specify an alignment, then columns containing numbers are right-aligned and all other columns are left-aligned.
  Columns without a format are always left-aligned.

Formats can also be modified after the table has been created:

.. code-block:: python

   table.set_format('ID', '03d')  # Set the format of a column (by name or index)
   table.set_format('Name', None)  # Clear the format of a column
   table.get_format('Value')       # '.2f'
   table.formats                   # {'Value': '.2f', 'Counts': ',d', 'Energy': '{:.1f} keV', 'ID': '03d'}

   # Add a new column along with its format
   table.add_col([0.1, 0.2, 0.3], col_name='Error', fmt='.1e')

   print(table)
   #  ID | Name  | Value |    Counts |   Energy |   Error
   # ----+-------+-------+-----------+----------+--------
   # 001 | Alpha | 10.50 | 1,234,567 |  8.0 keV | 1.0e-01
   # 002 | Beta  |     - |        42 | 17.5 keV | 2.0e-01
   # 003 | Gamma |  3.14 |       n/a | 12.4 keV | 3.0e-01

Formats are carried over when slicing, combining or subtracting tables, and are updated accordingly when columns are
deleted or the headers are renamed. For tables without headers, formats are specified by column index instead, *e.g.*
``formats={0: '.2f'}``.

Table operations
^^^^^^^^^^^^^^^^

|Table| supports operations for combining tables:

.. code-block:: python

    # Create two tables with the same structure
    table1 = Table(
        data=[[1, 'A'], [2, 'B']],
        headers=['Number', 'Letter']
    )

    table2 = Table(
        data=[[3, 'C'], [4, 'D']],
        headers=['Number', 'Letter']
    )

    # Concatenate rows (tables must have the same columns)
    combined = table1 + table2

    # In-place row concatenation
    table1 += table2

    # Table with different columns
    table3 = Table(
        data=[[True, 10], [False, 20]],
        headers=['Active', 'Value']
    )

    # Concatenate columns (tables must have the same number of rows)
    wider_table = table1 | table3

    # In-place column concatenation
    table1 |= table3

I/O operations
--------------

|Table| supports various import and export formats.

Data import
^^^^^^^^^^^

Import from Python built-in types:

.. code-block:: python

   # Create from a dictionary with column names as keys
   data = {
       'ID': [1, 2, 3],
       'Name': ['Alpha', 'Beta', 'Gamma'],
       'Value': [10.5, '-', '-']
   }
   table = Table.from_dict(data_dict)

Import from third-party libraries:

.. code-block:: python

   # Import from a numpy array
   import numpy as np
   array = np.array([[1, 'Alpha', 10.5], [2, 'Beta', 'N/A'], [3, 'Gamma', None]])
   table = Table.from_numpy(array, headers=['ID', 'Name', 'Value'])

   # Import from a pandas DataFrame
   import pandas as pd
   df = pd.DataFrame({
       'ID': [1, 2, 3],
       'Name': ['Alpha', 'Beta', 'Gamma'],
       'Value': [10.5, '-', '-']
   })
   table = Table.from_pandas(df)

Import from CSV:

.. code-block:: python

   # From a file
   table = Table.from_csv('data.csv', header_line=0)

   # From a string
   csv_content = """ID,Name,Value
   1,Alpha,10.5
   2,Beta,20.3
   3,Gamma,30.7"""
   table = Table.from_csv(csv_content, header_line=0)

   # With custom parameters
   table = Table.from_csv('data.csv',
                         delimiter=';',         # Use semicolon as delimiter
                         header_line=1,         # Headers on the second line, the first is skipped
                         header_char='#',       # Headers prefixed with # character, with or without a space
                         comment_char='#',      # Skip the other lines that start with #
                         encoding='latin-1')    # Not UTF-8

Quoted values are read as in Python's :mod:`csv` module, so they may contain the delimiter, quotes and line breaks. All
values are read as strings.

Rows with the wrong number of columns raise an error that names their lines. To name the line of a row in messages of
your own, ``line_column`` adds a last column with the numbers of the lines, counted from 1 and including those that are
skipped:

.. code-block:: python

   csv_content = """# ID,Name
   1,Alpha
   # 2,Beta
   3,Gamma"""
   table = Table.from_csv(csv_content, header_line=0, header_char='#', comment_char='#', line_column='line')

   print(table)
   # ID | Name  | line
   # ---+-------+-----
   # 1  | Alpha | 2
   # 3  | Gamma | 4

Data export
^^^^^^^^^^^

Export to Python built-in types:

.. code-block:: python

   table = Table(
      data=[
          [1, 'Alpha', 10.5],
          [2, 'Beta', 'N/A'],
          [3, 'Gamma', None]
      ],
      headers=['ID', 'Name', 'Value'],
      missing_values=['N/A', None],  # Values to treat as missing
      missing_value_repr='-'         # Representation for missing values
   )

   # Get raw data as nested lists
   data = table.data
   # [[1, 'Alpha', 10.5], [2, 'Beta', '-'], [3, 'Gamma', '-']]

   # Get all values as a flattened list
   flat_list = table.to_list()
   # [1, 'Alpha', 10.5, 2, 'Beta', '-', 3, 'Gamma', '-']

   # Get dictionary with column names as keys
   data_dict = table.to_dict()
   # {'ID': [1, 2, 3], 'Name': ['Alpha', 'Beta', 'Gamma'], 'Value': [10.5, '-', '-']}

Export to third-party libraries:

.. code-block:: python

   # Export to numpy array
   numpy_array = table.to_numpy()

   # Export to pandas DataFrame
   pandas_df = table.to_pandas()

   # Export to rich.Table for console display
   rich_table = table.to_rich()

   # Custom formatting can be applied when creating a rich table
   # (this overrides any column formats)
   rich_table = table.to_rich(cast_as=lambda v: f"Value: {v}")

Export to CSV:

.. code-block:: python

   # Get as CSV string
   csv_string = table.to_csv()

   # Write to CSV file
   table.to_csv(filename='data.csv')

.. code-block:: csv
   :caption: ``data.csv``

   ID,Name,Value
   1,Alpha,10.5
   2,Beta,-
   3,Gamma,-

But the CSV export can also be customized with various parameters:

.. code-block:: python

   # Customize CSV output with various parameters
   table.to_csv(
       filename='data.csv',
       delimiter=';',
       new_line='\r\n',
       header_char='# ',  # Add a character before the header line
   )

.. code-block:: csv
   :caption: ``data.csv``

   # ID;Name;Value
   1;Alpha;10.5
   2;Beta;-
   3;Gamma;-

If the table has any :ref:`formats <tables-formatting>`, these are also applied to the CSV output (without any
padding). Use ``formatted=False`` to write the raw values instead:

.. code-block:: python

   table.set_format('Value', '.2f')
   table.to_csv()                 # 1,Alpha,10.50 ...
   table.to_csv(formatted=False)  # 1,Alpha,10.5 ...

Values that contain the delimiter, quotes or line breaks are quoted, as in Python's :mod:`csv` module (*e.g.* formats
with a thousands separator, ``',d'``, give ``"1,234"``), so that :func:`from_csv()
<xtl_core.containers.tables.Table.from_csv>` reads them back. Files are written in UTF-8 unless ``encoding`` says
otherwise, and with the line breaks of ``new_line`` on every system.

Console
^^^^^^^

|Table| can be printed directly into the console:

.. code-block:: python

   print(table)
   # Number | Letter | Active | Value
   # -------+--------+--------+------
   # 1      | A      | True   | 10
   # 2      | B      | False  | 20
   # 3      | C      | True   | 30
   # 4      | D      | False  | 40

For more advanced terminal display, you can use the :func:`to_rich() <xtl_core.containers.tables.Table.to_rich>` method:

.. code-block:: python

   from rich.console import Console

   console = Console()
   rich_table = table.to_rich()
   console.print(rich_table)

Other arguments are those of ``rich.table.Table``, *e.g.* for a title. Text in the table is shown as it is, unless it's
said to be rich's markup:

.. code-block:: python

   table = Table([['a', '[green]passed[/]'], ['b', '[red]failed[/]']], headers=['Sample', 'Status'])
   console.print(table.to_rich(title='Results', box=None, markup=True))
