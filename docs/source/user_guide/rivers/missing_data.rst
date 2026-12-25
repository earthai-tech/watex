.. _guide-missing-river-data:

Missing data: Rating curve and learning
=======================================

A sensor gets covered with algae, a flood takes it away, or nobody can come to clean it. The gap often falls on the flood
that carries half of the year. :class:`~watex.GapFiller` completes the series from the periods that were measured. It
says which values it estimated, and how far they can be wrong.

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> curve = wx.TurbidityCurve().fit(wx.datasets.load_mara_samples())
   >>> river = curve.transform(wx.datasets.load_mara())
   >>> river = river[["date", "flow", "concentration"]]

To see if this works, take two weeks that were measured, and hide them:

.. code-block:: pycon

   >>> hidden = river["date"].between("2014-10-20", "2014-11-05")
   >>> damaged = river.copy()
   >>> damaged.loc[hidden, "concentration"] = np.nan

Rating curve
------------

The usual answer is a power of the flow, the :term:`sediment rating curve`:

.. math::
   :label: eq-sediment-rating

   C = a\,Q^{b}

.. code-block:: pycon

   >>> rating = wx.SedimentRating().fit(damaged)
   >>> rating.power_.round(1), round(rating.r2_, 1)
   (array([0.5]), 0.1)

.. figure:: /images/user_guide/river_rating.png
   :alt: Number of measurements by flow and concentration, with the rating curve.
   :align: center
   :width: 75%

   ``rating.plot()`` on the complete series. Top: the part of the measurements, and of the matter, in each range of flow. The
   black points are the medians.

On many large rivers this works well. Here the flow explains only 10 percent of the variations, because the first flood
after a dry month carries far more soil than the next one. With enough data, WATex also tries two powers, with a limit
between low water and floods, and keeps them if they fit clearly better. :ref:`guide-rating-curve` shows how to read them.

Choice of the method
--------------------

``GapFiller`` compares three methods:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Method
     - What it uses
   * - ``"rating"``
     - The flow only, with the curve above
   * - ``"trees"``
     - The rating curve, corrected by boosted trees that see all your columns, what they did in the last hours and days,
       the season, and other stations
   * - ``"season"``
     - The same time of the year. It is also what remains when no other column was measured

It hides whole periods, one after the other, estimates them, and keeps the method with the smallest error. Whole
periods matter: beside a value that is known, any method looks good.

.. code-block:: pycon

   >>> upstream = curve.transform(wx.datasets.load_mara("Emarti"))
   >>> filler = wx.GapFiller(max_gap="20D")
   >>> filler = filler.fit(damaged, stations={"Emarti": upstream})
   >>> filler.scores_["error_factor"].round(1).to_dict()
   {'season': 2.0, 'rating': 1.8, 'trees': 1.9}
   >>> filler.travel_time_
   {'Emarti': 16.0}

``stations`` adds another station of the river. WATex finds that the same variations pass at Emarti 16 hours before. The
three errors are close, between 1.8 and 2.0 times too high or too low. This river is hard to predict, and the scores
say it before you use the result.

.. figure:: /images/user_guide/river_gap.png
   :alt: Flow and suspended matter, with two weeks estimated, their interval and the hidden values.
   :align: center
   :width: 95%

   ``filler.plot(start="2014-10-08", end="2014-11-18")`` with ``method="trees"``. The bands are the gaps. The gray line
   is the values that were hidden, added to the figure.

.. figure:: /images/user_guide/river_gap_test.png
   :alt: Hidden values and their estimates, with the scores.
   :align: center
   :width: 62%

   ``filler.plot("test")``: all the hidden periods. A dark cell has many values.

The estimate follows the level of the river but not its peaks of a few hours. The interval holds most of
them. At both sides of the gap, WATex also uses the last values measured: if the model was too low
there, it moves the estimate up, less and less far into the gap.

Load with estimated values
--------------------------

Give the ``GapFiller`` itself to :class:`~watex.SedimentFlux`, and not only its table. The errors of the estimates then
go into the load:

.. code-block:: pycon

   >>> flux = wx.SedimentFlux().fit(filler)
   >>> known = wx.SedimentFlux().fit(river[river["date"] >= "2014"])
   >>> flux.by("year").loc["2014", ["load", "low", "high"]].round(-4).tolist()
   [100000.0, 80000.0, 140000.0]
   >>> round(float(flux.by("year").loc["2014", "load"]) / known.total_, 2)
   1.05

With two weeks hidden, the load of 2014 is only 5 percent above that of the complete data, and the interval holds the
true value. The bar plot, ``flux.plot("years")``, draws the estimated part with hatches.

.. figure:: /images/user_guide/river_months.png
   :alt: Water and load of each month, with the estimated part in hatches.
   :align: center
   :width: 85%

   ``flux.plot("months")`` on a simulated river. The hatches are the estimated part, and they widen the interval.

Rivers with rain data
---------------------

The trees need something to learn from. The river below is simulated, so the truth is known. Its floods wash a stock
of loose soil that needs weeks to come back, and the file has the rain. ``"methods"`` draws the largest flood, and what
each method gave when it was hidden:

.. figure:: /images/user_guide/river_methods.png
   :alt: Rain, flow and suspended matter of a flood, measured and estimated by three methods.
   :align: center
   :width: 95%

   ``filler.plot("methods")``. The number of each method is its usual error on all the hidden periods.

Here is a longer gap of another river:

.. figure:: /images/user_guide/river_models.png
   :alt: Concentration and load in a gap of five weeks, true and estimated by two methods.
   :align: center
   :width: 95%

   A gap of five weeks in a simulated river. Top: the concentration. Bottom: what was carried since the start of the gap.
   The true values were hidden from both methods.

In this gap the rating curve finds a little more than half of the load, because it misses the peak of the flood. The
trees see the rain and come within 15 percent. On 20 simulated rivers of three years, each with 12 gaps:

.. list-table::
   :header-rows: 1
   :widths: 46 27 27

   * - Median, or number of rivers
     - ``"rating"``
     - ``"trees"``
   * - Usual error of one hour
     - x1.6
     - x1.5
   * - True hours inside their 90% interval
     - 91%
     - 92%
   * - Rivers whose true load is inside its interval
     - 17 of 20
     - 17 of 20

.. warning::

   The interval of a load is a little too narrow: it holds the true value for 17 rivers of 20, not 18. In the worst
   case the largest flood of the three years fell in a gap, and the load was wrong by 16 percent with the trees and by 23
   percent with the rating curve. No method can learn a flood that nobody measured. WATex says so in ``fit_log_`` when the
   flow in a gap is above all those measured with a concentration.

Columns that help
-----------------

- **Rain** of the basin, in a column ``rain`` (mm for each step). WATex adds it over 6 hours to 10 days.
- **Another station**, upstream or downstream, with ``stations``. A tributary counts too.
- **The turbidity**, when only the samples are missing.
- **A longer history.** At least one year, with several floods.

The same class completes another column. For the flow, use ``GapFiller("flow")`` with the rain or a neighbour station.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 22 24 54

   * - Option
     - Default
     - When to change it
   * - ``target``
     - ``"concentration"``
     - ``"flow"``, ``"turbidity"``, or a column of your file
   * - ``method``
     - ``"auto"``
     - To impose one, such as ``"rating"`` to compare with an older study
   * - ``step``
     - that of the data
     - ``"1D"`` for daily values. A long series each 5 minutes is faster with ``"1h"``
   * - ``max_gap``
     - none
     - ``"30D"`` leaves longer gaps empty
   * - ``hidden``
     - length of your gaps
     - The length of the periods that are hidden for the test
   * - ``max_travel``
     - ``"5D"``
     - The water needs longer between two stations

.. rubric:: References

The two-part rating curve and the quality of each value, on a network of stations of the Rhône:

.. paper:: Lepage et al. (2022)
   :doi: 10.5194/essd-14-2369-2022

   Lepage, H., Gruat, A., Thollet, F., Le Coz, J., Coquery, M., Masson, M., Dabrin, A., Radakovitch, O., Labille, J.,
   Ambrosi, J.-P., Delanghe, D., Raimbault, P. (2022). Concentrations and fluxes of suspended particulate matter and
   associated contaminants in the Rhône River from Lake Geneva to the Mediterranean Sea. *Earth System Science Data*,
   **14**, 2369–2384.

The meaning of the two numbers of a rating curve:

.. paper:: Asselman (2000)
   :doi: 10.1016/S0022-1694(00)00253-5

   Asselman, N. E. M. (2000). Fitting and interpretation of sediment rating curves. *Journal of Hydrology*, **234**,
   228–248.

.. code-dropdown:: /../scripts/generate_user_guide_rivers.py
   :language: python
   :title: View the script of the figures on this page
