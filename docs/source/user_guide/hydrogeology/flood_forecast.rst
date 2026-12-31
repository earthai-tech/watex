.. _guide-flood-forecast:

Water treatment: Forecast a flood
=================================

A storm falls on the hills, and the mud reaches the plant some hours later. A rain gauge upstream already knows. :class:`~watex.TurbidityForecast`
learns this from a record, and gives the time to do a jar test, prepare the product or fill the reservoir with clear water.

How long does the water need?
-----------------------------

.. code-block:: pycon

   >>> import watex as wx
   >>> plant = wx.simulate_plant(365, faults=False)
   >>> forecast = wx.TurbidityForecast("4h").fit(plant.records)
   >>> print(forecast.delay_["rain"])
   5.0

The turbidity rises 5 hours after the rain. This is the limit of any forecast from this gauge:

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - ``ahead``
     - Usual error in floods
     - Floods announced
     - False alerts each month
   * - 2 hours
     - 3 %
     - 88 %
     - 0.2
   * - 4 hours
     - 4 %
     - 92 %
     - 0.3
   * - 5 hours
     - 4 %
     - 92 %
     - 0.3
   * - 6 hours
     - 5 %
     - 21 %
     - 0.5
   * - 8 hours
     - 6 %
     - 4 %
     - 0.8

Six hours before, the rain has not yet fallen for most floods, so they come as a surprise. To win time, put a gauge further upstream. Several gauges
can be used: each one is a column of the table.

Is it useful?
-------------

.. code-block:: pycon

   >>> print(forecast.comparison_.round(2).to_string())
                 error  floods_seen  false_alerts
   forecast       3.93         0.92           0.3
   stays as now  13.35         0.00           0.0

The record is cut in six parts. Each one, after the first, is forecast by a model that knows only the earlier ones. "Stays as now" is the simple guess
that the water will not change: it never announces a flood. A flood is a time above ``alert``, by default three times the usual turbidity.

.. figure:: /images/user_guide/flood_forecast.png
   :alt: Measured and forecast turbidity during the largest flood, with the range.
   :align: center
   :width: 95%

   The largest flood of the test. The range is wide while the water rises, and narrow when it falls.

``forecast.predict(last_days)`` gives the turbidity after the last row, its range, the chance to pass the alert and a warning.

A real river where it fails
---------------------------

These results are too good, because the river is invented and it has only one rain. The Mara River, in Kenya, is real. It has a turbidity sensor at
Emarti, upstream of the one at New Mara Bridge. A sensor in the river can replace the rain, with ``upstream``:

.. code-block:: pycon

   >>> down = wx.datasets.load_mara("New Mara Bridge")[["date", "turbidity"]]
   >>> up = wx.datasets.load_mara("Emarti")[["date", "turbidity"]]
   >>> both = down.merge(up.rename(columns={"turbidity": "Emarti"}), on="date")
   >>> mara = wx.TurbidityForecast("8h").fit(both, upstream=["Emarti"])
   >>> print(mara.comparison_.round(2).to_string())
                 error  floods_seen  false_alerts
   forecast      33.48         0.11          0.37
   stays as now  30.09         0.07          0.00
   >>> print(mara.fit_log_[-1])
   The forecast is not better than saying that the water stays as it is now. Do not use it.

The mud at the bridge does not follow the one at Emarti: other rivers join the Mara between the two, and they have their own storms. WATex sees it and
says not to use the forecast. One sensor on the wrong branch of a river does not help, so look at the map before you buy one.

.. note::

   This tool has not yet been tested with success on a real river with rain gauges. Test it on your own record first: ``comparison_`` tells you if it
   works there.

Options and limits
------------------

.. list-table::
   :header-rows: 1
   :widths: 24 18 58

   * - Option
     - Default
     - When to change it
   * - ``ahead``
     - ``"4h"``
     - The time that your plant needs, but not longer than ``delay_``
   * - ``alert``
     - 3 × the usual
     - The turbidity from which you change something
   * - ``rain``, ``upstream``
     - columns named rain
     - The names of your gauges, and of your sensors in the river

- At least one value every 3 hours, and at least 300 complete rows. A whole rainy season is better, with 5 floods in the tested part.
- The forecast cannot go much above the largest flood of the record. Treat an alert as "a flood comes", not as its exact size.
- A gauge that stops makes the forecast stop: it is not read as a dry day.

.. code-dropdown:: /../scripts/generate_user_guide_plant_operation.py
   :language: python
   :title: View the script of the figures on this page
