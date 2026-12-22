.. _guide-pumping-limits:

Pumping: Aquifer with a limit
=============================

A test of two hours looks at the aquifer near the borehole. A dry rock wall at 150 m is not seen
yet, and it will lower the water for the next ten years. This page shows how a limit appears in a
test, and how long to pump to see it. All the data are
simulated, so the right answer is known.

Effect of a wall and of a river
-------------------------------

The aquifer has a transmissivity of 4e-4 m²/s and is pumped at 6 m³/h. The water is measured in
a borehole 25 m away. A wall acts like a second pump behind it, which makes the water fall more. A river acts like a
pump that gives the water back:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> from scipy.special import exp1
   >>> def fall(radius, minutes, T=4e-4, S=3e-4, flow=6 / 3600):
   ...     u = radius**2 * S / (4 * T * 60 * minutes)
   ...     return flow / (4 * np.pi * T) * exp1(u)
   >>> time = np.array(
   ...     [1, 2, 3, 5, 8, 12, 20, 30, 45, 60, 90, 120, 180, 240,
   ...      360, 480, 720, 1080, 1440, 2160, 2880]
   ... )
   >>> noise = np.random.default_rng(0).normal(0, 0.01, time.size)
   >>> alone = fall(25, time) + noise
   >>> tests = {
   ...     "no limit": alone,
   ...     "wall": alone + fall(275, time),
   ...     "river": alone - fall(275, time),
   ... }

Fit each test twice, with the first four hours and with the two days:

.. code-block:: pycon

   >>> for name, depth in tests.items():
   ...     table = pd.DataFrame({"time": time, "drawdown": depth.clip(0.001)})
   ...     for end in (240, 2880):
   ...         part = table[table["time"] <= end]
   ...         test = wx.PumpingTest().fit(part, pumping_rate=6, radius=25)
   ...         T, gap = test.transmissivity_, test.misfit_
   ...         print(f"{name:8} {end:4} min: T = {T:.1e}, misfit {gap:.3f} m")
   ...         for note in test.fit_log_:
   ...             print("  ", note.split(". ")[0])
   no limit  240 min: T = 4.1e-04, misfit 0.008 m
   no limit 2880 min: T = 4.0e-04, misfit 0.008 m
   wall      240 min: T = 3.9e-04, misfit 0.016 m
   wall     2880 min: T = 2.9e-04, misfit 0.090 m
      At the end, the drawdown grows faster than the model
   river     240 min: T = 4.3e-04, misfit 0.015 m
   river    2880 min: T = 5.7e-04, misfit 0.095 m
      At the end, the drawdown grows more slowly than the model

After four hours, nobody can tell the three aquifers apart, and the transmissivity is right. After two days,
the wall and the river are clear, and WATex says it.

.. figure:: /images/user_guide/pumping_limits.png
   :alt: Three drawdown curves that separate after four hours.
   :align: center
   :width: 85%

   The same aquifer without a limit, with a wall and with a river at 150 m. The dashed line is the
   end of the short test.

Look at the transmissivity of the long tests too. It is wrong, because the model of Theis has no limit
and bends to follow the late points. When a note speaks of the end of the test, take the
transmissivity from the first part, as here with four hours, and keep the end for the yield.

Effect on the long-term yield
-----------------------------

The yield uses the pumped borehole itself. Take a wall at 150 m again, and 10 m of water that can be used:

.. code-block:: pycon

   >>> import warnings
   >>> hours = np.array([1, 3, 10, 30, 100, 300, 600, 1000, 1500, 2000, 2880])
   >>> depth = fall(0.15, hours) + fall(300, hours)
   >>> table = pd.DataFrame({"time": hours, "drawdown": depth})
   >>> for end in (100, 2880):
   ...     part = table[table["time"] <= end]
   ...     test = wx.PumpingTest().fit(part, pumping_rate=6)
   ...     with warnings.catch_warnings():
   ...         warnings.simplefilter("ignore")
   ...         flow = test.long_term_yield(10, years=10)
   ...     print(f"{end:4} min: {flow:.1f} m3/h")
    100 min: 7.4 m3/h
   2880 min: 5.5 m3/h
   >>> years = 10 * 365.25 * 24 * 60
   >>> print(f"true: {60 / (fall(0.15, years) + fall(300, years)):.1f} m3/h")
   true: 5.4 m3/h

The short test promises too much, because it knows nothing of the wall. The long one is
almost right, because WATex continues the trend of its last points.

.. important::

   Pump for two or three days when a village depends on the borehole, and keep a margin under the
   calculated yield. ``long_term_yield`` cannot know a limit that the test has not reached.

Distance seen by a test
-----------------------

The effect of the pump travels with the square root of time. A useful order of size is

.. math::
   :label: eq-pumping-reach

   R \approx 1.5 \sqrt{\frac{T \, t}{S}}

with :math:`T` in m²/s and :math:`t` in seconds. A wall at a distance :math:`d` sends the effect back, so the
test must reach :math:`2d`:

.. code-block:: pycon

   >>> for hours in (4, 24, 48):
   ...     reach = 1.5 * np.sqrt(4e-4 * hours * 3600 / 3e-4)
   ...     print(f"{hours:2} h: {reach:.0f} m, so a wall up to {reach / 2:.0f} m")
    4 h: 208 m, so a wall up to 104 m
   24 h: 509 m, so a wall up to 255 m
   48 h: 720 m, so a wall up to 360 m

The first signs come at this distance, and a clear effect later. In an open aquifer, where the storativity is a
hundred times larger, the same test sees ten times less far.

.. code-dropdown:: /../scripts/generate_user_guide_pumping_limits.py
   :language: python
   :title: View the script of the figure on this page
