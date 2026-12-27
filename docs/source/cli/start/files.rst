.. _cli-files:

Files, columns and units
========================

.. rst-class:: wx-app-lead

What a file must look like, and what to do when WATex does not find a column.

Kinds of files
--------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - File
     - Read by
   * - ``.csv``, ``.txt``
     - All the commands. The columns are separated by a comma, a semicolon or a tab.
   * - ``.xlsx``
     - All the commands. ``--sheet`` chooses the sheet.
   * - ``.xls``
     - All the commands, with the package ``xlrd``
   * - ``.dat`` of Res2dinv
     - ``ert``, ``timelapse``, ``ip``, ``sip``
   * - ``.data``, ``.ohm`` of pyGIMLi and BERT
     - ``ert``, ``timelapse``
   * - ``.WDA``, Wenner array
     - ``ert``, ``timelapse``
   * - ``.SRS``
     - ``ssip``

The first line has the names of the columns. Remove the title and the notes above it.

A file of a French spreadsheet
------------------------------

A semicolon between the columns and a comma in the numbers are read as they are. Here is
``point.csv``:

.. code-block:: text
   :caption: point.csv

   Point;Rho a (ohm.m)
   0;120,5
   10;80,2
   20;95
   30;110
   40;130

The resistivity is found under another name, but ``Point`` is not a known name for a station:

.. code-block:: console

   $ watex check erp point.csv
   watex: error: Column 'station' not found, and there are no coordinates to compute it. Columns are: Point, Rho a (ohm.m). Name it with --columns "your column=station".

``--columns`` gives it. Write your name first, then that of WATex, and repeat the option for each
column:

.. code-block:: console

   $ watex check erp point.csv --columns Point=station
   5 rows, read as erp
    station  resistivity
        0.0        120.5
       10.0         80.2
       20.0         95.0
       30.0        110.0
       40.0        130.0
   - Column 'Rho a (ohm.m)' was read as 'resistivity'.

Use the same option in the command that follows, such as ``watex erp``.

Several soundings in one file
-----------------------------

.. code-block:: text
   :caption: soundings.csv

   AB/2,SE1,SE2
   1,100,90
   3,90,70
   6,80,60

A file can have one column for each sounding. The command asks which one:

.. code-block:: console

   $ watex check ves soundings.csv
   watex: error: This table holds 2 soundings: 'SE1', 'SE2'. Choose one with --sounding "SE1".
   $ watex check ves soundings.csv --sounding SE2
   3 rows, read as ves
    ab2  resistivity
    1.0         90.0
    3.0         70.0
    6.0         60.0
   - Column 'AB/2' was read as 'ab2'.

AB or AB/2
----------

.. code-block:: text
   :caption: spacing.csv

   AB,resistivity
   2,100
   6,90
   12,80

``AB`` alone can be the full spacing or half of it. WATex does not guess, because the depths would be wrong
by a factor of two:

.. code-block:: console

   $ watex check ves spacing.csv
   watex: error: Column 'AB' can be the full spacing or half of it. Use --columns "AB=ab" for the full spacing, or --columns "AB=ab2" for half.
   $ watex check ves spacing.csv --columns AB=ab
   3 rows, read as ves
    ab2  resistivity
    1.0        100.0
    3.0         90.0
    6.0         80.0
   - Column 'AB' was divided by two to get 'ab2'.

Units
-----

.. list-table::
   :header-rows: 1
   :widths: 36 24 40

   * - Value
     - Unit
     - To change it
   * - Distances and depths
     - m
     - none
   * - Resistivity
     - ohm.m
     - none
   * - Self-potential
     - mV
     - none
   * - Chargeability, phase
     - mV/V, mrad
     - none
   * - Time of a pumping test
     - min
     - ``--time-unit``
   * - Flow
     - m³/h
     - ``--flow-unit``
   * - Flow of a river
     - m³/s
     - none
   * - Suspended matter of a river
     - mg/L
     - none
   * - Contaminants of the suspended matter
     - mg/kg
     - none, or the unit in the name of the column
   * - Substances in the water
     - mg/L
     - ``--unit``, or the unit in the name of the column

Names that are found
--------------------

Capitals, spaces, accents and the unit in brackets do not matter: ``Rho a (ohm.m)`` is read as ``rhoa``. For
surveys and tests:

.. column-names:: station flow

For water samples:

.. column-names:: calcium zinc

.. seealso::

   :ref:`watex check <cli-check>` shows how a file is read. :ref:`guide-water-file` and :ref:`guide-ert-field` start from
   real files.
