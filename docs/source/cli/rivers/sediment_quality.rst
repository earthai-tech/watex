.. _cli-sediment-quality:

watex sediment-quality: limits of toxicity
==========================================

.. rst-class:: wx-app-lead

Compare the metals, PAHs and PCBs of suspended matter or sediment with two limits of toxicity.

First run
---------

.. code-block:: console

   $ watex example contaminants trap.csv
   Written: trap.csv
   $ watex sediment-quality trap.csv --figure limits.png --table quality.csv
   Contaminants of the suspended matter
     (note: Columns were read: As as arsenic, Cd as cadmium, Cr as chromium, Cu
      as copper, Pb as lead, Ni as nickel, Zn as zinc. 3 percent of the samples
      of 'nickel' are above the limit where harmful effects are frequent.)
   substance  median    tec   pec  above_tec  above_pec                status
     arsenic    13.3   9.79    33       90.3          0    between the limits
     cadmium    0.41   0.99  4.98          0          0 below the first limit
    chromium      77   43.4   111        100          0    between the limits
      copper    40.8   31.6   149       77.4          0    between the limits
        lead      30   35.8   128       16.1          0 below the first limit
      nickel    41.2   22.7  48.6        100       3.23    between the limits
        zinc     124    121   459       51.6          0    between the limits
   total PCB  0.0216 0.0598 0.676       3.23          0 below the first limit
   Written: quality.csv
   Written: limits.png

.. figure:: /images/cli/sediment_quality_limits.png
   :alt: Content of eight substances divided by their first limit.
   :align: center
   :width: 80%

   Each point is a sample. In the colored band, harmful effects are possible.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Column
     - Meaning
   * - ``median``
     - Usual content, in mg/kg of dry matter
   * - ``tec``, ``pec``
     - Harmful effects are not expected below the first limit, and are frequent above the second one
   * - ``above_tec``, ``above_pec``
     - Percent of the samples above each limit
   * - ``status``
     - Place of the median between the limits

File of the laboratory
----------------------

One row for each sample, with a date, or with the ``start`` and the ``end`` of a trap. One column for each substance, with
its symbol or its name. Write the unit in the name if it is not mg/kg, such as ``total PCB (µg/kg)``. Values such as
``<0.5`` are read as half of the limit.

:ref:`watex check <cli-check>` shows how the file is read:

.. code-block:: console

   $ watex check sediment-quality trap.csv
   31 rows, read as sediment-quality
         date        end  arsenic  cadmium  chromium  copper  lead  nickel  zinc  total PCB
   2021-01-04 2021-02-01      8.8     0.45      57.0    39.8  19.6    38.5 128.0     0.0171
   2021-02-08 2021-03-08     10.6     0.40      64.0    43.9  29.7    37.1  98.0     0.0192
   2021-03-15 2021-04-12     15.0     0.40      61.0    38.9  30.0    38.2  82.0     0.0139
   2021-04-19 2021-05-17     13.6     0.39      73.0    41.3  34.2    42.7 155.0     0.0301
   2021-05-24 2021-06-21     13.0     0.37      65.0    43.8  38.5    44.6 181.0     0.0304
   - Column 'As' was read as 'arsenic'.
   - Column 'Cd' was read as 'cadmium'.
   - Column 'Cr' was read as 'chromium'.
   - Column 'Cu' was read as 'copper'.
   - Column 'Pb' was read as 'lead'.
   - Column 'Ni' was read as 'nickel'.
   - Column 'Zn' was read as 'zinc'.

Own limits
----------

``--limits`` replaces the two limits of one substance, in mg/kg. Repeat it for each one:

.. code-block:: console

   $ watex sediment-quality trap.csv --limits lead=25,100 --limits zinc=150,500
   Contaminants of the suspended matter
     (note: Columns were read: As as arsenic, Cd as cadmium, Cr as chromium, Cu
      as copper, Pb as lead, Ni as nickel, Zn as zinc. 3 percent of the samples
      of 'nickel' are above the limit where harmful effects are frequent.)
   substance  median    tec   pec  above_tec  above_pec                status
     arsenic    13.3   9.79    33       90.3          0    between the limits
     cadmium    0.41   0.99  4.98          0          0 below the first limit
    chromium      77   43.4   111        100          0    between the limits
      copper    40.8   31.6   149       77.4          0    between the limits
        lead      30     25   100       64.5          0    between the limits
      nickel    41.2   22.7  48.6        100       3.23    between the limits
        zinc     124    150   500       19.4          0 below the first limit
   total PCB  0.0216 0.0598 0.676       3.23          0 below the first limit

Trend and season
----------------

``--view boxes`` draws each substance beside its limits. ``--view trend`` draws the change over the years, and ``--view season`` the four seasons. ``--substances`` chooses what to
draw. The table of ``--table`` holds the trend of each substance in percent each year, with its interval ``trend_low`` and
``trend_high``:

.. code-block:: console

   $ watex sediment-quality trap.csv --view season --substances lead --substances "total PCB" --figure season.png
   Contaminants of the suspended matter
     (note: Columns were read: As as arsenic, Cd as cadmium, Cr as chromium, Cu
      as copper, Pb as lead, Ni as nickel, Zn as zinc. 3 percent of the samples
      of 'nickel' are above the limit where harmful effects are frequent.)
   substance  median    tec   pec  above_tec  above_pec                status
     arsenic    13.3   9.79    33       90.3          0    between the limits
     cadmium    0.41   0.99  4.98          0          0 below the first limit
    chromium      77   43.4   111        100          0    between the limits
      copper    40.8   31.6   149       77.4          0    between the limits
        lead      30   35.8   128       16.1          0 below the first limit
      nickel    41.2   22.7  48.6        100       3.23    between the limits
        zinc     124    121   459       51.6          0    between the limits
   total PCB  0.0216 0.0598 0.676       3.23          0 below the first limit
   Written: season.png

.. figure:: /images/cli/sediment_quality_season.png
   :alt: Lead and total PCB in the four seasons.
   :align: center
   :width: 85%

   Lead and PCBs are higher in summer.

A trend whose interval holds zero is not sure. A few years are rarely enough.

Options
-------

.. cli-options:: sediment-quality

The same in Python
------------------

.. code-block:: python

   import watex as wx

   quality = wx.SedimentQuality().fit("trap.csv")
   quality.table_
   quality.trends_
   quality.plot()

.. seealso::

   :ref:`guide-river-contaminants` explains the limits and the trend.
