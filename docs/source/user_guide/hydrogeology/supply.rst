.. _guide-supply:

Water supply of villages
========================

A borehole that is enough today can be too small in five years. WATex compares the water that villages need with what
their boreholes give, for the next years, and helps to choose where to act first. These tools were made for
WATER4ALL-Africa, and they work with any table of villages. The villages of this page are invented.

Needs and capacity of each village
----------------------------------

Three columns are enough: the name, the population, and the flow of the water points that work, in m3/h:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> villages = pd.DataFrame(
   ...     {
   ...         "site": ["A", "B", "C", "D", "E", "F"],
   ...         "population": [800, 2000, 2600, 1500, 3100, 1200],
   ...         "flow": [6.0, 5.8, 4.0, np.nan, 11.0, 3.4],
   ...     }
   ... )
   >>> supply = wx.SupplyForecast(growth=3).fit(villages)
   >>> supply.to_frame()[["site", "risk", "deficit_chance"]].round(2)
     site              risk  deficit_chance
   0    A            enough            0.00
   1    B  deficit expected            0.53
   2    C       deficit now            0.99
   3    D   not enough data             NaN
   4    E             watch            0.25
   5    F  deficit expected            0.57

``growth`` is the growth of the population, in percent each year. By default, a person needs 20 litres each day, the basic
access of the World Health Organization, and the pumps work 8 hours. Village B has enough water today, but its
chance of a deficit passes 50 percent in five years.

.. figure:: /images/user_guide/supply_risk.png
   :alt: Chance of a deficit for six villages, now and in 1, 3 and 5 years.
   :align: center
   :width: 85%

   One row for each village, the most urgent on top. Village D has no flow in the table, so nothing is said about it.

A village without data is never green. ``"not enough data"`` means that somebody has to measure, not that all is well.

Future of one village
---------------------

.. code-block:: pycon

   >>> table = supply.forecast_
   >>> table[table["site"] == "B"].iloc[:, 1:].round(2)
      year   need  capacity  coverage   low  high  deficit_chance
   4   0.0  39.99     46.38      1.16  0.75  1.80            0.30
   5   1.0  41.24     46.13      1.12  0.72  1.74            0.34
   6   3.0  43.74     45.74      1.05  0.68  1.63            0.43
   7   5.0  46.51     45.31      0.98  0.63  1.53            0.53
   >>> ax = supply.plot("site", site="B")

``need`` and ``capacity`` are in m3 each day. ``coverage`` is the capacity divided by the need, with its 90 percent
interval: below 1, water is missing.

.. figure:: /images/user_guide/supply_village.png
   :alt: Need and capacity of village B for five years, with their intervals.
   :align: center
   :width: 85%

   The lines cross in about four years, but the bands cover each other from the start. The date alone would hide it.

``years_left_`` gives the time before the two lines cross, and ``extra_flow_`` the flow to add so that a deficit stays
unlikely (20 percent) at the last horizon:

.. code-block:: pycon

   >>> supply.to_frame()[["site", "years_left", "extra_flow"]].round(1)
     site  years_left  extra_flow
   0    A        33.1         0.0
   1    B         4.3         1.4
   2    C         0.0         4.9
   3    D         NaN         NaN
   4    E        10.3         0.5
   5    F         3.7         0.9

A new borehole for village C must then give this flow for years, not for one hour: see
:meth:`~watex.PumpingTest.long_term_yield`.

Equation of the forecast
------------------------

For a population :math:`P` that grows by :math:`g` each year, and a flow :math:`Q` that falls by :math:`d`, the need
:math:`N` and the capacity :math:`C` after :math:`t` years are

.. math::
   :label: eq-supply

   N(t) = P\, l\, (1 + g)^t, \qquad
   C(t) = Q\, h\, s \left(1 - \frac{j}{365}\right) (1 - d)^t

with :math:`l` the water for one person, :math:`h` the hours of pumping, :math:`s` the part of the flow that stays in the
dry season, and :math:`j` the days without water each year. WATex draws thousands of values around yours, and counts how
often :math:`C(t) < N(t)`.

Dry season, failures and loss of flow
-------------------------------------

Add a column for what you know. An empty cell takes the value of the option:

.. code-block:: pycon

   >>> better = villages.assign(
   ...     growth=[2.5, 3.5, 3, 3, 4, 2],
   ...     dry_season=[0.9, 0.7, 0.8, 1, 0.9, 0.6],
   ...     outage_days=[5, 40, 10, 0, 15, 60],
   ... )
   >>> dry = wx.SupplyForecast(decline=1).fit(better)
   >>> dry.risk_.tolist()
   ['enough', 'deficit now', 'deficit now', 'not enough data', 'deficit expected', 'deficit now']

Village B, which was only expected to be short of water, now has a deficit in the dry season. The mean of the year hides
the months that matter.

Priority of the villages
------------------------

Flow is not the only problem: people also walk, wait and find the pump broken. :class:`~watex.PriorityIndex` gives each
problem a mark from 0 to 1 and adds them. The result of the forecast can be one of the columns:

.. code-block:: pycon

   >>> survey = pd.DataFrame(
   ...     {
   ...         "site": ["A", "B", "C", "D", "E", "F"],
   ...         "distance": [150, 400, 900, 700, 300, 600],
   ...         "queue_time": [10, 35, 55, np.nan, 20, 50],
   ...         "outage_days": [5, 40, 10, np.nan, 15, 60],
   ...     }
   ... )
   >>> table = survey.merge(dry.to_frame(), on="site")
   >>> index = wx.PriorityIndex(n_first=2).fit(table)
   >>> columns = ["score", "first_chance", "measure_next"]
   >>> index.ranking_[columns].round(2)
         score  first_chance                             measure_next
   site
   F     86.08          1.00
   C     75.61          0.78
   B     65.46          0.13
   D     55.32          0.09  queue_time, outage_days, deficit_chance
   E     35.88          0.00
   A     10.10          0.00

.. figure:: /images/user_guide/supply_priority.png
   :alt: Score of six villages from 0 to 100, with intervals.
   :align: center
   :width: 85%

   The percentages are the chance to be one of the first two villages when the weights change.

``measure_next`` says which value is missing. Village D has a wide interval for this reason, and it is marked
``"not enough data"``.

Weights and their effect
------------------------

Nobody knows the right weights, and they decide the rank. So WATex tries thousands of weights around yours. When a village
stays first with nearly all of them, the choice is solid. When two villages change places, the weights must be discussed:

.. code-block:: pycon

   >>> chosen = wx.PriorityIndex(
   ...     weights={"deficit_chance": 3, "distance": 2}, n_first=2
   ... ).fit(table)
   >>> chosen.ranking_.index.tolist()
   ['F', 'C', 'B', 'D', 'E', 'A']

Test the index with the people who know the villages before it decides anything.

Values of the marks
-------------------

A mark of 0.5 is at the standard, where one exists. Give your own values with ``criteria``:

.. list-table::
   :header-rows: 1
   :widths: 26 16 16 42

   * - Column
     - No problem
     - Worst
     - Middle value
   * - ``distance``
     - 0 m
     - 1000 m
     - 500 m, Sphere standard
   * - ``queue_time``
     - 0 min
     - 60 min
     - 30 min, choice of WATex
   * - ``collection_time``
     - 0 min
     - 60 min
     - 30 min, basic service of WHO and UNICEF
   * - ``litres``
     - 30
     - 0
     - 15 litres each day, Sphere standard
   * - ``people_per_point``
     - 0
     - 1000
     - 500 people for a hand pump, Sphere guidance
   * - ``outage_days``
     - 0
     - 60
     - Choice of WATex
   * - ``dry_season``
     - 1
     - 0
     - Choice of WATex
   * - ``deficit_chance``
     - 0
     - 1
     - From :class:`~watex.SupplyForecast`
   * - ``quality_ratio``
     - 0
     - 2
     - The limit of the substance, from :class:`~watex.WaterQuality`

The Sphere standards are for emergencies, and a Sphere text asks for a queue of 15 minutes at most. A national standard is better if your country has one.

.. code-block:: pycon

   >>> costly = table.assign(cost=[200, 500, 100, 300, 900, 250])
   >>> index = wx.PriorityIndex(criteria={"cost": (0, 1000)})
   >>> index.fit(costly).marks_["cost"].tolist()
   [0.2, 0.5, 0.1, 0.3, 0.9, 0.25]

Limits of the forecast
----------------------

- The trends are steady. A drought, a new road or a new borehole changes everything: calculate again each year.
- The recharge of the aquifer is not simulated. Repeated water levels are the best control of ``decline``.
- A flow never grows by itself, so its error makes the capacity fall a little, even with ``decline=0``.
- The errors by default are starting values, not measurements. Replace them with ``errors`` when you know yours.
- The forecast was checked against exact calculations. It was not yet compared with villages followed for years.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 34 22 44

   * - Option
     - Default
     - When to change it
   * - ``SupplyForecast(horizons=)``
     - 1, 3 and 5 years
     - For the years of your plan
   * - ``litres``
     - 20
     - The national standard, or 50 for water at home
   * - ``growth``
     - needed
     - From the census. A column gives one for each village
   * - ``decline``
     - 0
     - When the flow of the boreholes falls with age
   * - ``hours``
     - 8
     - Fewer hours with solar pumps, more with a network
   * - ``errors``
     - 10, 15 and 20 percent
     - Smaller for a recent census or a long pumping test
   * - ``PriorityIndex(criteria=)``
     - the table above
     - To add a column or use national standards
   * - ``weights``, ``weight_doubt``
     - equal, 0.5
     - After a discussion. 0 keeps your weights fixed
   * - ``n_first``
     - 5
     - The number of villages that the budget allows
   * - ``min_data``
     - 0.6
     - Higher to rank only well-known villages

Complete script for your data
-----------------------------

This script reads a table of villages, and writes the forecast, the ranking and the three figures:
``python study_supply.py villages.csv --growth 3``. Without a file, it uses the villages of this page.

.. code-dropdown:: /../scripts/study_supply.py
   :language: python
   :title: View the script: study_supply.py

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   water4all

.. code-dropdown:: /../scripts/generate_user_guide_supply.py
   :language: python
   :title: View the script of the figures on this page
