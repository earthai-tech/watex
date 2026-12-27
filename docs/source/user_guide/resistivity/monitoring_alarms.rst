.. _guide-monitoring-alarms:

Time-lapse: Alarms on a dam
===========================

A line that stays on a dam, a tailings storage or a landfill gives a new section each week or each month. Nobody can compare
hundreds of sections by eye. :class:`~watex.ZoneWatch` follows the zones that you name, learns what is usual for each one, and raises an alarm
when a zone leaves its usual range.

.. warning::

   An alarm does not prove a leak, and no alarm does not prove that there is none. It says where to go and look. It never
   replaces the inspection, the piezometers or the engineer in charge of the dam.

Example with a leak
-------------------

This dam is simulated, so the right answer is known. Its line is measured each month. The rain changes the first 2 m by 20 percent during the year. In the 14th month,
water passes under the right side, and the resistivity falls by half between 2 and 7 m:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> plan = wx.make_survey("wenner", n_electrodes=28, spacing=3)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> lines = {}
   >>> for i, day in enumerate(pd.date_range("2025-09-01", periods=16, freq="MS")):
   ...     rain = 1 + 0.2 * np.cos(2 * np.pi * (i - 3) / 12)
   ...     ground = mesh.fill(120)
   ...     ground[mesh.box(depth=(0, 2))] = 260 * rain
   ...     if i >= 13:
   ...         ground[mesh.box(x=(48, 57), depth=(2, 7))] *= 0.5
   ...     lines[f"{day:%Y-%m-%d}"] = wx.Ground2D(mesh, ground).simulate(
   ...         plan, noise=0.007, random_state=i
   ...     )

With your files, give their names: ``{"2025-09-01": "september.dat", ...}``. Write the dates as year-month-day, and WATex knows the time between them.

Follow the zones
----------------

A zone has a name, its two ends on the line and its two depths, in metres. The first 12 dates are a complete year without a leak:

.. code-block:: pycon

   >>> lapse = wx.TimeLapse().fit(lines)
   >>> zones = {
   ...     "left": (15, 30, 0, 6),
   ...     "middle": (30, 45, 0, 6),
   ...     "right": (45, 60, 0, 6),
   ... }
   >>> watch = wx.ZoneWatch(zones, n_normal=12).fit(lapse)
   >>> watch.zones_[["zone", "state", "difference", "fall", "since"]].round(0)
        zone   state  difference  fall       since
   0    left  normal        -2.0   5.0
   1  middle  normal        -2.0   5.0
   2   right   alarm       -20.0   5.0  2026-11-01

``difference`` is the change since the normal dates, in percent. ``fall`` is the smallest fall that this zone can show: a smaller one raises no alarm. The
leak begins in October. The zone is then *to watch*, and it is in alarm in November, because the second date agrees with the first.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - State
     - What it means
   * - ``learning``
     - One of the first dates, that teach what is usual
   * - ``normal``
     - Inside of the usual range
   * - ``watch``
     - Outside once. Measure again soon
   * - ``alarm``
     - Outside two times in a row. Go and see the place

Take away the rain
------------------

By default, WATex takes away what the rest of the line does at the same depth. Without it, the same leak raises no alarm:

.. code-block:: pycon

   >>> alone = wx.ZoneWatch(zones, n_normal=12, compare="alone").fit(lapse)
   >>> alone.zones_[["zone", "state", "difference", "fall"]].round(0)
        zone   state  difference  fall
   0    left  normal         8.0  19.0
   1  middle  normal         8.0  19.0
   2   right  normal       -10.0  19.0

.. figure:: /images/user_guide/watch_history.png
   :alt: The history of the zones with and without the comparison with the rest of the line.
   :align: center
   :width: 95%

   The green band is the usual range. Above, the seasons hide the leak. In the middle, the rest of the line is taken away, and the
   leak is clear. Below, a zone without a leak.

Use ``compare="alone"`` when the change can reach all the line, such as a rise of the water in the whole dam. ``"line"`` cannot see it.

Rule of the alarm
-----------------

For the zone at the date :math:`t`, WATex follows

.. math::

   d_t = \ln\frac{\rho_t}{\rho_1} - \operatorname{median}\left(\ln\frac{\rho'_t}{\rho'_1}\right),

where :math:`\rho` is the resistivity of the zone and :math:`\rho'` those of the blocks at the same depth, away from the zone. From the :math:`n` normal
dates, with their mean :math:`\bar d` and their standard deviation :math:`s`, a new date is outside when

.. math::

   d_t < \bar d - t_{0.995,\,n-1}\; s\,\sqrt{1 + \frac{1}{n}}.

It is the range that holds a new normal date 99 times in 100, if the dates are independent and follow a normal law. Few
normal dates give a wide range, so a small leak is not seen. The range is never under 5 percent.

A year of normal dates is better, because it holds the dry and the wet seasons. If your company or your regulation asks for a fixed limit, write it: ``limit=20`` for all the
zones, or a column ``limit`` in a table of zones.

Add a new date
--------------

Next month, add the new file. The other dates are not calculated again:

.. code-block:: python

   lapse.add("2027-01-01", "january.dat")
   watch = wx.ZoneWatch(zones, n_normal=12).fit(lapse)

``write_report`` makes a page with the state of the zones, the alarms, the quality of each date and the place to sign. A
browser prints it to paper or PDF:

.. code-block:: pycon

   >>> file = watch.write_report("december.html", title="Dam of the example", author="A. Koffi")
   >>> file.name
   'december.html'

Without the name of a ``reviewer``, the report says that no engineer has checked it.

Test on two years of real measurements
--------------------------------------

The line of Rochefort, in Belgium, stayed above a cave and measured each day from 2015 to 2017. There is no leak, but a lot of rain. So **each alarm is
false**. We used 147 dates, one in four, and 21 zones. The first year is normal:

.. list-table::
   :header-rows: 1
   :widths: 52 24 24

   * - Rule
     - Dates in false alarm
     - Zones with one
   * - Learned range, rest of the line taken away (default)
     - 1.2%
     - 3 of 21
   * - Learned range, zone alone
     - 2.4%
     - 2 of 21
   * - Limit of 20%, rest of the line taken away
     - 8.7%
     - 11 of 21
   * - Limit of 20%, zone alone
     - 14.8%
     - 18 of 21

Then we put a leak in these real measurements, 5 m wide and from 0.5 to 3 m deep, at 3 places and 3 dates:

.. list-table::
   :header-rows: 1
   :widths: 52 48

   * - Fall of the resistivity in the leak
     - Leaks in alarm at the second date
   * - 40%
     - 2 of 9
   * - 60%
     - 7 of 9
   * - 80%
     - 9 of 9

.. figure:: /images/user_guide/watch_rochefort.png
   :alt: Two years of a real zone, without a leak and with a leak added.
   :align: center
   :width: 95%

   A zone of the line of Rochefort. Above, the real measurements. Below, the same with a leak added from November 2016.

A fixed limit of 20 percent is easy to explain, but here it calls for nothing many times. After some of these, nobody goes to look. A small leak stays
invisible: :ref:`guide-monitoring-plan` says what your line can see.

This is one site, and the rule was chosen with it. A real leak in a dam has not been compared yet. If you have such measurements, please send them.

.. paper:: Watlet et al. (2018)
   :doi: 10.5194/hess-22-1563-2018

   Watlet, A., Kaufmann, O., Triantafyllou, A., Poulain, A., Chambers, J. E., Meldrum, P. I., Wilkinson, P. B., Hallet, V., Quinif, Y., Van
   Ruymbeke, M., and Van Camp, M. (2018). Imaging groundwater infiltration dynamics in the karst vadose zone with long-term ERT
   monitoring. *Hydrology and Earth System Sciences*, **22**, 1563-1592.

The data are free, under the licence CC BY 4.0: `doi.org/10.5281/zenodo.1158631 <https://doi.org/10.5281/zenodo.1158631>`__.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 24 18 58

   * - Option
     - Default
     - When to change it
   * - ``n_normal``
     - 10
     - The number of dates of your first year without a problem
   * - ``limit``
     - learned
     - A regulation gives a number, in percent
   * - ``look_for``
     - ``"fall"``
     - ``"rise"`` for a void or a drying, ``"both"`` for all
   * - ``compare``
     - ``"line"``
     - ``"alone"`` if all the line can change
   * - ``repeat``
     - 2
     - 1 to be told at once, with more false alarms

Before you trust it
-------------------

- Leave the electrodes in the ground. If one moves, start again with new normal dates.
- Read ``fit_log_``: it names the dates that are not well explained, and the zones that the line hardly measures.
- A leak that was already there during the normal dates is not seen, because it is taken as usual.
- A leak that grows very slowly is seen only when it passes the limit.

.. seealso::

   :ref:`guide-monitoring`, the changes between dates. In SBC, the same work has a window: :ref:`app-monitoring`.

.. code-dropdown:: /../scripts/generate_user_guide_monitoring_alarms.py
   :language: python
   :title: View the script of the first figure

.. code-dropdown:: /../scripts/check_zone_watch.py
   :language: python
   :title: View the script of the test on real measurements
