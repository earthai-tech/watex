.. _cli-contaminants:

watex contaminants: flux of metals, PAHs and PCBs
=================================================

.. rst-class:: wx-app-lead

Calculate the kilograms of each contaminant that the suspended matter carries.

First run
---------

The command needs two files: the river, and the content of its suspended matter.

.. code-block:: console

   $ watex example river river.csv
   Written: river.csv
   $ watex example contaminants trap.csv
   Written: trap.csv
   $ watex contaminants river.csv --contents trap.csv --complete --figure years.png --table years.csv
   Missing data
     method  trees
     filled  6.849 %
     (note: The methods were tested on 41 hidden periods of 25 days. Two power
      laws predict hidden periods better than one. The second one starts at 17.6
      m3/s. Usual error on hidden periods: x1.77 for 'season', x1.59 for
      'rating', x1.28 for 'trees'. 'trees' is used.)
   Flux of contaminants
     flood_flow  38.52 m3/s
     sampled     78.83 %
     (note: Columns were read: As as arsenic, Cd as cadmium, Cr as chromium, Cu
      as copper, Pb as lead, Ni as nickel, Zn as zinc. The river is in flood
      above 38.5 m3/s, half of the median of the highest flows of each year.
      Change it with --flood-flow.)
   substance   load    low   high  yearly  content  sampled
     arsenic  1,670  1,180  2,440     557     13.1     78.8
     cadmium     52   32.8   73.6    17.3    0.407     78.5
    chromium  9,560  6,310 12,900   3,190     74.8     77.9
      copper  4,910  3,560  6,380   1,640     38.4     78.3
        lead  3,600  2,760  4,970   1,200     28.2     78.8
      nickel  5,100  3,900  6,900   1,700     39.9     78.5
        zinc 14,300 10,600 19,900   4,790      112     78.2
   total PCB    2.6   1.98   3.75   0.869   0.0204     78.9
   Written: years.csv
   Written: years.png

.. figure:: /images/cli/contaminants_years.png
   :alt: Load of six substances in each year.
   :align: center
   :width: 95%

   Load of each year. The orange part was estimated, because no trap was in the water.

``--complete`` estimates the missing suspended matter first, as :ref:`watex gaps <cli-gaps>` does. If your station has a
turbidity and no concentration, add the samples of its curve with ``--samples``.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Result
     - Meaning
   * - ``load``, ``low``, ``high``
     - What passed in the whole period, with its 90% interval (kg)
   * - ``yearly``
     - Mean of a year (kg)
   * - ``content``
     - Load divided by the suspended matter (mg/kg)
   * - ``sampled``
     - Percent of the load that passed during a sample
   * - ``flood_flow``
     - Above this flow, a date without a sample takes the median of the floods

Months and hydrological years
-----------------------------

``--by`` chooses the rows of ``--table``, and ``--year-start 9`` starts the year in September. ``--flood-flow`` replaces the
limit that WATex found:

.. code-block:: console

   $ watex contaminants river.csv --contents trap.csv --by month --year-start 9 --flood-flow 45 --table months.csv
   Flux of contaminants
     flood_flow  45 m3/s
     sampled     80.01 %
     (note: Columns were read: As as arsenic, Cd as cadmium, Cr as chromium, Cu
      as copper, Pb as lead, Ni as nickel, Zn as zinc. 7 percent of the time has
      no flow or no concentration. It is not in the total. Fewer than 3 samples
      were taken in a flood for arsenic, cadmium, chromium, copper, lead, nickel,
      zinc, total PCB. All the samples were used for the floods.)
   substance   load   low   high  yearly  content  sampled
     arsenic  1,430 1,020  2,100     514     13.3     80.2
     cadmium   44.5  28.9   63.7      16    0.415     79.8
    chromium  8,050 5,490 10,700   2,890       75     79.2
      copper  4,210 3,120  5,590   1,510     39.3     79.1
        lead  3,100 2,320  4,180   1,110     28.9     79.2
      nickel  4,320 3,300  5,680   1,550     40.3     79.1
        zinc 12,200 9,030 16,500   4,380      114       78
   total PCB   2.22  1.72   3.14   0.798   0.0207       79
   Written: months.csv

Without ``--complete``, the periods without a concentration are not in the loads, so they are lower.

Figures
-------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - ``--view``
     - What it draws
   * - ``years``, ``months``
     - Load of each year, or of each month of the year
   * - ``regime``
     - Water, matter and contaminants of each month, in percent of the year
   * - ``series``
     - Content used at each date, from a sample or from a median

The options of the title, language, size and colors are explained in :ref:`guide-river-look`.

Options
-------

.. cli-options:: contaminants

The same in Python
------------------

.. code-block:: python

   import watex as wx

   river = wx.GapFiller().fit("river.csv")
   flux = wx.ContaminantFlux().fit(river, "trap.csv")
   flux.table_
   flux.by("month")
   flux.plot("years")

.. seealso::

   :ref:`guide-river-contaminants` explains the calculation, and what it leaves out.
