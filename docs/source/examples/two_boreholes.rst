.. _example-two-boreholes:

Two boreholes that lose their flow
==================================

Two villages have the same complaint: their borehole gives much less than in 2018. The district has money to clean both, or to clean one and
to help the other in a different way. From outside, the two boreholes look the same. This study finds that they are not ill in the same place. The
numbers are invented, with usual values for hard rock.

Same step test, eight years later
---------------------------------

A :term:`step test` was made when the boreholes were new. The team repeats it, with the same flows and the same times:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> flows = [2, 4, 6, 8]
   >>> drawdowns = {
   ...     ("F1", 2018): [1.19, 2.88, 5.06, 7.73],
   ...     ("F1", 2026): [1.77, 5.15, 10.14, 16.73],
   ...     ("F2", 2018): [1.10, 2.64, 4.61, 7.01],
   ...     ("F2", 2026): [2.14, 4.77, 7.89, 11.51],
   ... }
   >>> tests = {
   ...     name: wx.StepDrawdownTest().fit(pd.DataFrame({"flow": flows, "drawdown": s}))
   ...     for name, s in drawdowns.items()
   ... }
   >>> rows = {
   ...     name: {
   ...         "aquifer": round(test.aquifer_loss_, -2),
   ...         "well": round(test.well_loss_ / 1e5, 1),
   ...         "efficiency": round(float(test.efficiency(6))),
   ...     }
   ...     for name, test in tests.items()
   ... }
   >>> pd.DataFrame(rows).T
            aquifer  well  efficiency
   F1 2018   1700.0   8.0        56.0
      2026   1700.0  26.1        29.0
   F2 2018   1600.0   7.0        58.0
      2026   3400.0   8.0        72.0

``aquifer`` is the loss in the rock, and ``well`` the loss in the screen and the pipe, :eq:`eq-step-losses`. In F1, the aquifer has not changed and the
loss of the borehole is three times larger: its screen is closed. In F2 it is the reverse. The borehole is as good as before, and the aquifer gives less.

.. figure:: /images/examples/two_boreholes_tests.png
   :alt: Drawdown divided by flow against flow, for the two boreholes in 2018 and 2026.
   :align: center
   :width: 100%

   The drawdown of each metre cubed. A line that becomes steeper is a closed screen. A line that moves up and stays parallel is an aquifer
   that gives less.

Water level at rest
-------------------

The caretakers noted the level each March, before the pump started:

.. code-block:: pycon

   >>> years = range(2018, 2027)
   >>> levels = {
   ...     "F1": [10.1, 9.8, 10.2, 10.0, 10.3, 9.9, 10.1, 10.2, 10.0],
   ...     "F2": [10.0, 10.7, 11.2, 12.0, 12.4, 13.2, 13.7, 14.5, 15.0],
   ... }
   >>> visits = pd.DataFrame(
   ...     [
   ...         {"site": site, "date": f"{year}-03-15", "static_level": level}
   ...         for site, values in levels.items()
   ...         for year, level in zip(years, values)
   ...     ]
   ... )
   >>> trend = wx.WaterTrend(value="static_level").fit(visits)
   >>> trend.changes_[["site", "change", "low", "high", "trend"]].round(2)
     site  change   low  high            trend
   0   F1    0.01 -0.04  0.05  no clear change
   1   F2    0.62  0.60  0.65            falls

The level of F2 falls by more than half a metre each year. The upper fractures are probably dry now, which would explain the larger loss of the aquifer. More
water leaves this place than the rain brings back.

.. figure:: /images/examples/two_boreholes_levels.png
   :alt: Depth of the water at rest each year, flat for F1 and falling for F2.
   :align: center
   :width: 85%

   The depth of the water before pumping. The same complaint has two causes.

Gain of a cleaning
------------------

The pump is at 27 m, and 3 m of water must stay above it. A cleaning gives back the ``well`` loss of 2018, and leaves the aquifer as it is. What
would each borehole then give for one hour?

.. code-block:: pycon

   >>> def largest_flow(aquifer, well, available):
   ...     q = np.linspace(0, 20, 2001)
   ...     drop = aquifer * q / 3600 + well * (q / 3600) ** 2
   ...     return round(float(q[drop <= available].max()), 1)
   >>> gains = {}
   >>> for site in ("F1", "F2"):
   ...     new, now = tests[site, 2018], tests[site, 2026]
   ...     room = 27 - 3 - levels[site][-1]
   ...     gains[site] = {
   ...         "2018": largest_flow(new.aquifer_loss_, new.well_loss_, 14),
   ...         "now": largest_flow(now.aquifer_loss_, now.well_loss_, room),
   ...         "cleaned": largest_flow(now.aquifer_loss_, new.well_loss_, room),
   ...     }
   >>> pd.DataFrame(gains).T
       2018  now  cleaned
   F1  11.7  7.2     11.6
   F2  12.5  6.6      6.8

.. figure:: /images/examples/two_boreholes_gain.png
   :alt: Largest flow of each borehole in 2018, now and after a cleaning.
   :align: center
   :width: 80%

   The largest flow for one hour. The cleaning gives almost all its water back to F1, and almost nothing to F2.

Decision
--------

- **F1:** clean it, repeat the step test the next day, and note the new numbers. Do it again when the well loss has doubled.
- **F2:** do not pay for a cleaning. A deeper pump helps only for a time, because the level goes on falling. Pump less now, look for who else pumps the
  same aquifer, and study a second place away from this one.

.. tip::

   A step test at the start costs a few hours, and this study is impossible without it. Keep the table with the papers of the borehole.

.. warning::

   These flows are for one hour, to compare the boreholes. For the flow of a pump that works for years, add a long test, as in
   :ref:`guide-pumping-steps`.

:ref:`guide-water-trend` explains the trends, and :ref:`example-village` the needs of a village.

.. code-dropdown:: /../scripts/generate_example_two_boreholes.py
   :language: python
   :title: View the script of the figures on this page
