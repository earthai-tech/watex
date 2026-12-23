.. _guide-river-budget:

Budget between stations
=======================

Several stations on one river answer two more questions: which tributary brings the matter, and does all of it reach the
outlet? :class:`~watex.FluxBudget` adds what enters, compares it with what leaves, and says if the difference is larger than
the errors of the stations.

The example is a simulated basin with three tributaries and a station downstream, during four years. The command
``watex example`` writes its files:

.. code-block:: pycon

   >>> import watex as wx
   >>> from watex.cli import main
   >>> done = main(["example", "basin", "basin"])
   Written: 5 files in basin

Part of each tributary
----------------------

Give the station of the outlet, and the inputs with their names. The year starts in September here:

.. code-block:: pycon

   >>> names = ["alpine", "southern", "northern"]
   >>> budget = wx.FluxBudget(year_start=9).fit(
   ...     "basin/outlet.csv", {n: f"basin/{n}.csv" for n in names}
   ... )
   >>> budget.table_["share"].round()
   station
   alpine       37.0
   southern     36.0
   northern     28.0
   Outlet      100.0
   Name: share, dtype: float64

The shares are parts of the load of the outlet, so their sum is not exactly 100. A station can also be a fitted
:class:`~watex.SedimentFlux` with its own errors, or a :class:`~watex.GapFiller` if it has missing values.

.. figure:: /images/user_guide/river_budget.png
   :alt: Load of three tributaries and of their outlet in each year, with their mean.
   :align: center
   :width: 80%

   ``budget.plot("years")``. The diamond is the outlet, with its interval. The last bar is the mean of the years.

.. figure:: /images/user_guide/river_budget_months.png
   :alt: Mean load and part of each tributary in each month.
   :align: center
   :width: 85%

   ``budget.plot("months")``. The alpine river brings almost everything in summer, when its snow melts.

.. figure:: /images/user_guide/river_ring.png
   :alt: Ring with the part and the mean load of each tributary.
   :align: center
   :width: 62%

   ``budget.plot("ring")``, for a report.

The parts change with the season. The Alpine river carries almost everything in June, when the snow melts, and the Southern
river leads in October, with its autumn storms. One share for the whole year hides this. ``by("year")``, ``by("month")`` and
``by("month of the year")`` give the numbers.

.. important::

   WATex compares only the days that all the stations have. A station that stopped during a flood removes this flood from
   the budget. Look at ``days_``, and complete the series with gaps first, as in :ref:`guide-missing-river-data`.

Storage between the stations
----------------------------

The balance is the outlet minus the inputs:

.. math::
   :label: eq-flux-budget

   B = M_\mathrm{outlet} - \sum_i M_i

.. list-table::
   :header-rows: 1
   :widths: 18 24 58

   * - Balance
     - ``status_``
     - What it can mean
   * - Below zero
     - ``storage``
     - Matter settled on the bed, in a lake or behind a dam
   * - Above zero
     - ``other inputs``
     - A river without a station, a town, or the bed that the river digs
   * - Interval with zero
     - ``balanced``
     - The errors of the stations are larger than the difference

.. code-block:: pycon

   >>> budget.status_, budget.days_
   ('balanced', 1460)

In four years, what enters equals what leaves. But the budget moves a lot between the two dates:

.. figure:: /images/user_guide/river_stored.png
   :alt: Loads of the inputs and of the outlet since the start, and what is stored.
   :align: center
   :width: 95%

   ``budget.plot("total")``. Below, the inputs minus the outlet. ``budget.plot("stored")`` draws only this part.

The curve rises at low water, when the matter settles, and falls in a few days when a flood takes it again. In the last
autumn, 40,000 t were waiting on the bed. An early flood would bring them, with their contaminants, to the outlet.

.. note::

   This curve adds small differences between large numbers. An error of 10 percent at one station makes it climb or fall
   slowly for years. Trust its fast changes more than its slow slope.

Source of a contaminant
-----------------------

The same budget works for one substance. Each station is then a :class:`~watex.ContaminantFlux`, with
:ref:`its analyses <guide-river-contaminants>`:

.. code-block:: pycon

   >>> def carry(name):
   ...     lab = wx.read_contaminants("basin/lead.csv", site=name)
   ...     return wx.ContaminantFlux().fit(f"basin/{name}.csv", lab)
   >>> lead = wx.FluxBudget(year_start=9).fit(
   ...     carry("outlet"), {n: carry(n) for n in names}, substance="lead"
   ... )
   >>> lead.status_
   'other inputs'

.. figure:: /images/user_guide/river_lead.png
   :alt: Part of each tributary in the lead of the outlet, and the part that no tributary explains.
   :align: center
   :width: 80%

   ``lead.plot("share")``. About 40 percent of the lead does not come from the three tributaries.

.. figure:: /images/user_guide/river_branches.png
   :alt: Tributaries drawn as branches that join, as wide as their load of lead.
   :align: center
   :width: 95%

   ``lead.plot("river")``: the same result as branches that join. The hatched one is what no station measured.

The matter is balanced but the lead is not, so lead enters between the stations: in the simulation, from a town. This is how
the towns and the factories of a valley are found [#delile]_. The balance says that a source exists, not where: a sample
upstream and one downstream of each town show it.

Doubt of the balance
--------------------

WATex draws 1000 possible loads for each station, from its errors, and takes the interval that holds 90 percent of the
balances. The errors of two stations are independent. On 150 simulated basins where all the matter arrives, WATex
announced a difference by mistake in 7 percent. With 40 percent of the matter stored, it found it in 99 percent.

- With errors of 5 percent on the flow and 10 percent on the matter, a difference below about 20 percent cannot be proved.
- If all the stations use the same turbidity curve, their errors are not independent, and the true interval is narrower.
- The time that the water needs between two stations is not corrected. It does not matter for a year, but can move a flood
  at the end of a month to the next one.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Option
     - Default
     - When to change it
   * - ``FluxBudget(year_start=)``
     - 1
     - 9 or 10 for a hydrological year
   * - ``fit(name=)``
     - ``"Outlet"``
     - Name of the station downstream in the tables and figures
   * - ``fit(substance=)``
     - the suspended matter
     - Budget of one contaminant

In a terminal, use :ref:`watex budget <cli-budget>`.

.. rubric:: References

.. [#delile] Tributaries and towns of the Rhône:

.. paper:: Delile et al. (2020)
   :doi: 10.1016/j.watres.2020.116067

   Delile, H., Masson, M., Miège, C., Le Coz, J., Poulier, G., Le Bescond, C., Radakovitch, O., Coquery, M. (2020).
   Hydro-climatic drivers of land-based organic and inorganic particulate micropollutant fluxes: the regime of the largest
   river water inflow of the Mediterranean Sea. *Water Research*, **185**, 116067.

.. code-dropdown:: /../scripts/generate_user_guide_rivers.py
   :language: python
   :title: View the script of the figures on this page
