.. _cli-flux:

watex flux: suspended matter of a river
=======================================

.. rst-class:: wx-app-lead

Calculate the tonnes of suspended matter that a river carries: flow times concentration.

First run
---------

.. code-block:: console

   $ watex example mara station.csv
   Written: station.csv
   $ watex example mara-samples samples.csv
   Written: samples.csv
   $ watex flux station.csv --samples samples.csv --view years --figure years.png --table years.csv
   Turbidity curve of samples.csv: C = 0.957 T^1, usual error x1.31
   Flux of suspended matter
     total           2.504e+05 t
     total_interval  2.078e+05, 3.02e+05 t
     daily           732.7 t/day
     water           3.752e+08 m3
     concentration   667.4 mg/L
     covered         26.36 %
     estimated       0 %
     half_time       7.87 %
     (note: 181 value(s) of turbidity are above the highest sample (2544.22), so
      their concentration is less sure. 74 percent of the time has no flow or no
      concentration. It is not in the total.)
   Written: years.csv
   Written: years.png

``--samples`` turns the turbidity of the station into a concentration first. Leave it out when your file already has a
``concentration``.

.. figure:: /images/cli/flux_years.png
   :alt: Load of each year with its interval.
   :align: center
   :width: 85%

   Load of each year. Only the hours that were measured are counted.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Result
     - Meaning
   * - ``total``, ``total_interval``
     - What passed during the measured time, with its 90% interval
   * - ``daily``
     - Mean of a measured day
   * - ``water``
     - Volume of water during the same time
   * - ``concentration``
     - Total divided by this volume
   * - ``covered``
     - Part of the time with a flow and a concentration
   * - ``estimated``
     - Part of the total that comes from estimated values
   * - ``half_time``
     - Part of the time that was enough to carry half of the total

.. warning::

   Look at ``covered`` first. Here it is 26%, so the total is not what the river carried in four years.

Missing values
--------------

``--complete`` estimates them first, as :ref:`watex gaps <cli-gaps>` does, and puts their errors in the interval. The
simulated ``river`` lost its sensor three times, during 75 days:

.. code-block:: console

   $ watex example river river.csv
   Written: river.csv
   $ watex flux river.csv
   Flux of suspended matter
     total           1.072e+05 t
     total_interval  8.895e+04, 1.293e+05 t
     daily           105.5 t/day
     water           1.477e+09 m3
     concentration   72.58 mg/L
     covered         92.87 %
     estimated       0 %
     half_time       3.936 %
     (note: 7 percent of the time has no flow or no concentration. It is not in
      the total.)
   $ watex flux river.csv --complete
   Missing data
     method  trees
     filled  6.849 %
     (note: The methods were tested on 41 hidden periods of 25 days. Two power
      laws predict hidden periods better than one. The second one starts at 17.6
      m3/s. Usual error on hidden periods: x1.77 for 'season', x1.59 for
      'rating', x1.28 for 'trees'. 'trees' is used.)
   Flux of suspended matter
     total           1.277e+05 t
     total_interval  1.032e+05, 1.547e+05 t
     daily           116.7 t/day
     water           1.648e+09 m3
     concentration   77.48 mg/L
     covered         100 %
     estimated       16.04 %
     half_time       3.838 %

The true load is 126,000 t. Without the missing days, the result is 15% too low. With the estimates, it is about 1% too high, and
the interval holds the true value.

Months, days and seasons
------------------------

``--by`` chooses the rows of ``--table``: ``year``, ``month``, ``day``, or ``"month of the year"`` to compare the seasons.
``--year-start 9`` starts the year in September, as many hydrologists do:

.. code-block:: console

   $ watex flux station.csv --samples samples.csv --by month --year-start 9 --table months.csv
   Turbidity curve of samples.csv: C = 0.957 T^1, usual error x1.31
   Flux of suspended matter
     total           2.504e+05 t
     total_interval  2.078e+05, 3.02e+05 t
     daily           732.7 t/day
     water           3.752e+08 m3
     concentration   667.4 mg/L
     covered         26.36 %
     estimated       0 %
     half_time       7.87 %
     (note: 181 value(s) of turbidity are above the highest sample (2544.22), so
      their concentration is less sure. 74 percent of the time has no flow or no
      concentration. It is not in the total.)
   Written: months.csv

Figures
-------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - ``--view``
     - What it draws
   * - ``series``
     - Flow, concentration and flux along the time
   * - ``years``, ``months``
     - Load of each year, or of each month of the year
   * - ``regime``
     - Water and matter of each month, in percent of the year
   * - ``total``
     - What was carried since the start
   * - ``double``
     - The matter since the start against the water since the start
   * - ``time``
     - Part of the time that carries each part of the total

``--start`` and ``--end`` limit ``series`` and ``total`` to some dates.

The options of the title, language, size and colors are explained in :ref:`guide-river-look`.

Options
-------

.. cli-options:: flux

The same in Python
------------------

.. code-block:: python

   import watex as wx

   curve = wx.TurbidityCurve().fit("samples.csv")
   flux = wx.SedimentFlux().fit(curve.transform("station.csv"))
   print(flux.summary())
   flux.by("month")
   flux.plot("years")

.. seealso::

   :ref:`guide-suspended-matter` explains the calculation and its limits.
