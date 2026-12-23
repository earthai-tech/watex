.. _cli-budget:

watex budget: tributaries and storage
=====================================

.. rst-class:: wx-app-lead

Compare the suspended matter that enters a part of a river with what leaves it.

First run
---------

``basin`` writes a folder with three tributaries and their outlet. Give the outlet first, then the inputs with their names:

.. code-block:: console

   $ watex example basin basin
   Written: 5 files in basin
   $ watex budget basin/outlet.csv --inputs Alpine=basin/alpine.csv Southern=basin/southern.csv Northern=basin/northern.csv --year-start 9 --figure years.png
   Budget of a river
     outlet            1.973e+06 t
     inputs            1.986e+06 t
     balance           -1.276e+04 t
     balance_interval  -4.217e+05, 4.342e+05 t
     status            balanced
     days              1460 days
     (note: The difference is smaller than the errors of the stations, so no
      storage or other input is proved.)
    station   role      load       low      high  share  share_low  share_high
     Alpine  input   725,000   602,000   880,000   36.8       27.7        48.5
   Southern  input   705,000   582,000   847,000   35.7       27.5        46.1
   Northern  input   556,000   466,000   657,000   28.2       21.8          37
     Outlet outlet 1,970,000 1,630,000 2,410,000    100        100         100
   Written: years.png

.. figure:: /images/cli/budget_years.png
   :alt: Load of three tributaries and of their outlet in each year.
   :align: center
   :width: 85%

   The colors are the inputs, and the black marks are the outlet.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Result
     - Meaning
   * - ``balance``
     - Outlet minus inputs. Below zero, matter stayed between the stations
   * - ``status``
     - ``storage``, ``other inputs``, or ``balanced`` if the difference is smaller than the errors
   * - ``days``
     - Days with data at all the stations. The others are left out
   * - ``share``
     - Part of the load of the outlet, in percent, with its interval

Files with gaps
---------------

A day that one station did not measure is left out everywhere. ``--complete`` estimates the missing concentrations of each
station first, as :ref:`watex gaps <cli-gaps>` does, and ``--max-gap 30D`` leaves the long gaps empty.

A station with only a turbidity needs its concentration first: see :ref:`watex turbidity <cli-turbidity>`.

Years, months and seasons
-------------------------

``--by`` writes the budget of each period in ``--table``: ``year``, ``month`` or ``"month of the year"``.

.. code-block:: console

   $ watex budget basin/outlet.csv --inputs Alpine=basin/alpine.csv Southern=basin/southern.csv Northern=basin/northern.csv --by month --table months.csv --view stored --figure stored.png
   Budget of a river
     outlet            1.973e+06 t
     inputs            1.986e+06 t
     balance           -1.276e+04 t
     balance_interval  -4.217e+05, 4.342e+05 t
     status            balanced
     days              1460 days
     (note: The difference is smaller than the errors of the stations, so no
      storage or other input is proved.)
    station   role      load       low      high  share  share_low  share_high
     Alpine  input   725,000   602,000   880,000   36.8       27.7        48.5
   Southern  input   705,000   582,000   847,000   35.7       27.5        46.1
   Northern  input   556,000   466,000   657,000   28.2       21.8          37
     Outlet outlet 1,970,000 1,630,000 2,410,000    100        100         100
   Written: months.csv
   Written: stored.png

.. figure:: /images/cli/budget_stored.png
   :alt: Matter that settled between the stations since the start.
   :align: center
   :width: 90%

   Matter settles between the floods, and the floods take it again.

Figures
-------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - ``--view``
     - What it draws
   * - ``years``
     - Inputs and outlet of each year
   * - ``months``
     - Load and part of each input in each month of the year
   * - ``share``
     - Each input as a part of the outlet, with its interval
   * - ``ring``
     - Parts of the inputs as a ring, for a report
   * - ``river``
     - Branches that join, as wide as their load
   * - ``total``, ``stored``
     - Loads since the start, and their difference

The options of the title, language, size and colors are explained in :ref:`guide-river-look`.

Options
-------

.. cli-options:: budget

The same in Python
------------------

.. code-block:: python

   import watex as wx

   budget = wx.FluxBudget(year_start=9).fit(
       "basin/outlet.csv",
       {"Alpine": "basin/alpine.csv", "Southern": "basin/southern.csv", "Northern": "basin/northern.csv"},
   )
   budget.table_
   budget.by("month")
   budget.plot("stored")

.. seealso::

   :ref:`guide-river-budget` explains the budget, also for one contaminant, which needs Python.
