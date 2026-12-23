.. _cli-check:

watex check: reading of a file
==============================

.. rst-class:: wx-app-lead

Show how WATex reads a file, before any calculation. A wrong column can give a wrong result without any
error, so run it first on each new kind of file.

First run
---------

Give the method that will use the file, then the file:

.. code-block:: console

   $ watex example water samples.csv
   Written: samples.csv
   $ watex check water samples.csv
   4 rows, read as water
   site  calcium  magnesium  sodium  potassium  bicarbonate  chloride  sulfate  nitrate  fluoride
     F1     48.0       12.0    14.0        2.0        214.0      12.0      8.0      4.0       0.4
     F2     60.0       18.0    45.0        6.0        150.0      85.0     25.0     92.0       0.3
     F3      9.0        4.0   110.0        3.0        300.0      15.0     12.0      2.0       2.6
     F4     75.0       20.0    30.0        4.0        210.0      25.0     20.0     10.0       1.2
   - Column 'Ca' was read as 'calcium'.
   - Column 'Mg' was read as 'magnesium'.
   - Column 'Na' was read as 'sodium'.
   - Column 'K' was read as 'potassium'.
   - Column 'HCO3' was read as 'bicarbonate'.
   - Column 'Cl' was read as 'chloride'.
   - Column 'SO4' was read as 'sulfate'.
   - Column 'NO3' was read as 'nitrate'.
   - Column 'F' was read as 'fluoride'.

The lines that start with ``-`` say what WATex decided. Read them all.

When a column is not found
--------------------------

The message lists the columns of the file. Here a sounding is read as a profile:

.. code-block:: console

   $ watex example boundiali sounding.csv --sounding SE4
   Written: sounding.csv
   $ watex check erp sounding.csv
   watex: error: Column 'station' not found, and there are no coordinates to compute it. Columns are: ab2, mn2, resistivity. Name it with --columns "your column=station".

``--columns YOURS=WATEX`` names a column that WATex does not know. Use the same option in the command of
the method.

Files with a unit or a level
----------------------------

``check`` has the options of the method that change the reading, such as ``--static-level`` for a
pumping test:

.. code-block:: console

   $ watex example pumping test.csv
   Written: test.csv
   $ watex check pumping test.csv --static-level 11.8 --table read.csv
   17 rows, read as pumping
    time  drawdown
     1.0      3.25
     2.0      3.49
     3.0      3.62
     5.0      3.77
     8.0      3.95
   - Column 'level' was read as 'water_level'.
   - The drawdown is the water level less the static level of 11.8 m.
   Written: read.csv

``--table`` writes all the rows that were read, to compare them with your file.

What to look at
---------------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Look at
     - A problem looks like
   * - The number of rows
     - Fewer rows than in the file: a sheet, a blank line or a title in the middle
   * - The first values
     - A resistivity below 1 or above 100 000 ohm.m, or distances in km
   * - The lines with ``-``
     - A column taken for another one, such as ``pos`` for the station when it is the elevation
   * - The names
     - A column that you expected is missing: WATex did not know its name

Methods that can be checked
---------------------------

``check`` accepts ``erp``, ``erp-map``, ``ves``, ``ert``, ``ip``, ``sip``, ``ssip``, ``sp``, ``sp-section``, ``inflows``, ``pumping``, ``step-test``,
``hydraulic-section`` and ``water``. For a time-lapse study, check each date as ``ert``. For a line of electrodes, ``a``, ``b``, ``m`` and ``n`` become the numbers of the electrodes, from 0:

.. code-block:: console

   $ watex example ert line.csv
   Written: line.csv
   $ watex check ert line.csv
   378 rows, read as ert
    a  b  m  n  resistance  resistivity
    1  0  2  3    2.238779   210.999950
    2  1  3  4    2.156084   203.206130
    3  2  4  5    2.204377   207.757638
    4  3  5  6    2.321785   218.823081
    5  4  6  7    2.388351   225.096779

Options
-------

.. cli-options:: check pumping

The same in Python
------------------

.. code-block:: python

   import watex as wx

   wx.read_erp("line.csv")
   wx.read_ves("sounding.csv")
   wx.read_ert("line.csv")

.. seealso::

   :ref:`guide-water-file` and :ref:`guide-ert-field` start from real files, with their problems.
