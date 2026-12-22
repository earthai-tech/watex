.. _guide-pumping:

Pumping tests
=============

Three boreholes each give 5 m3/h. The water falls by 2 m in the first one, by
10 m in the second and by 25 m in the third. The same flow hides three very
different boreholes, and the :term:`specific capacity`, the flow for each metre
of :term:`drawdown`, shows it:

.. code-block:: pycon

   >>> import watex as wx
   >>> wx.specific_capacity(5, static_level=10, dynamic_level=[12, 20, 35])
   array([2.5, 0.5, 0.2])

The first one gives 2.5 m3/h for each metre, and the last one 0.2. Compare only
tests with a similar duration and flow, because the value falls when you pump
longer or faster.

Properties of the aquifer
-------------------------

A pumping test at a constant flow tells how the aquifer carries and stores
water. Its :term:`transmissivity` says how easily the water comes, and its
:term:`storativity` how much water each square metre gives when the level falls
by a metre. The drawdown here was measured 25 m from a borehole that pumped
6 m3/h:

.. code-block:: pycon

   >>> import pandas as pd
   >>> field = pd.DataFrame(
   ...     {
   ...         "time": [1, 2, 3, 5, 8, 12, 20, 30, 45, 60, 90, 120,
   ...                  180, 240, 360, 480, 720],
   ...         "drawdown": [
   ...             0.021, 0.084, 0.139, 0.225, 0.361, 0.467,
   ...             0.606, 0.741, 0.867, 0.958, 1.086, 1.185,
   ...             1.305, 1.405, 1.535, 1.641, 1.769,
   ...         ],
   ...     }
   ... )
   >>> test = wx.PumpingTest().fit(field, pumping_rate=6, radius=25)
   >>> print(test.summary())
   Pumping test
     transmissivity  0.0004009 m2/s
     storativity     0.0002976
     misfit          0.005775 m
     (method: theis)
     (transmissivity 95% interval: 0.0004 to 0.00041)
     (storativity 95% interval: 0.00029 to 0.00031)
     (assumes: confined, uniform aquifer without limits)

Times are in minutes and flows in m3/h, as on a field sheet; ``time_unit`` and
``flow_unit`` change them. The results are in m2/s. The numbers come from a
simulated aquifer with a transmissivity of 4e-4 m2/s and a storativity of 3e-4,
with an error of 1 cm on the levels, and the intervals hold both values.

A file can give the depth of the water instead of the drawdown. Add then the
level before the test, ``static_level``. French names such as ``Temps`` and
``Rabattement`` are recognized.

Losses of the borehole
----------------------

A borehole with a blocked screen wastes a part of the drawdown. A
:term:`step test`, with three flows or more, separates this loss from that of the
aquifer:

.. code-block:: pycon

   >>> steps = pd.DataFrame(
   ...     {"flow": [2, 4, 6, 8], "drawdown": [2.4, 5.5, 9.7, 14.7]}
   ... )
   >>> borehole = wx.StepDrawdownTest().fit(steps)
   >>> borehole.efficiency([2, 4, 8]).round(0)
   array([82., 69., 53.])

.. figure:: /images/user_guide/pumping_and_step_tests.png
   :alt: Drawdown against time, and drawdown against flow.
   :align: center
   :width: 95%

   Left: the pumping test and the Theis model. Right: the step test, with the
   losses of the aquifer in blue and those of the borehole in orange.

At 2 m3/h, 82 percent of the drawdown comes from the aquifer. At 8 m3/h only
53 percent does, and the rest is lost in the borehole. Two smaller pumps in two
boreholes would lower the water less than a large one here.

Long-term yield
---------------

The flow of a test is not the flow that the borehole can keep.
``long_term_yield`` extends the drawdown to many years, without any rain, and
gives the flow that keeps the water above a level that you choose. It needs the
drawdown in the pumped borehole, so leave ``radius`` out:

.. code-block:: pycon

   >>> pumped = pd.DataFrame(
   ...     {
   ...         "time": [1, 3, 10, 30, 100, 300, 1000, 2880],
   ...         "drawdown": [3.1, 3.5, 3.9, 4.3, 4.7, 5.1, 5.5, 5.9],
   ...     }
   ... )
   >>> test = wx.PumpingTest().fit(pumped, pumping_rate=6)
   >>> flow = test.long_term_yield(available_drawdown=7, years=10)
   >>> round(float(flow), 1)
   4.9

The test ran at 6 m3/h and lowered the water by 5.9 m in two days. If the water
can fall by 7 m only, the borehole keeps less than that for ten years. WATex warns
when the answer is above the tested flow, because the losses in the borehole grow
faster than the flow. Test at the flow that you want to use.

Cooper-Jacob and recovery
-------------------------

``PumpingTest(method="cooper_jacob")`` fits a straight line to the late points,
as on semi-logarithmic paper. ``method="recovery"`` uses the levels after the
pump stops (*remontée*), which are quieter than those during the pumping:

.. code-block:: pycon

   >>> line = wx.PumpingTest(method="cooper_jacob")
   >>> line = line.fit(field, pumping_rate=6, radius=25)
   >>> f"{line.transmissivity_:.1e}", int(line.used_.sum())
   ('4.0e-04', 4)
   >>> rising = pd.DataFrame(
   ...     {"time": [2, 5, 10, 30, 60], "drawdown": [2.1, 1.7, 1.4, 0.9, 0.7]}
   ... )
   >>> recovery = wx.PumpingTest(method="recovery")
   >>> recovery = recovery.fit(rising, pumping_rate=6, pumping_time=240)
   >>> f"{recovery.transmissivity_:.1e}"
   '3.0e-04'

Only a few points of the first test are late enough for the straight line. Theis
uses them all, so prefer it when both are possible. In the recovery, ``time``
starts when the pump stops.

.. warning::

   These models suppose a confined and uniform aquifer without limits. Fractured
   rock is none of these. The fit can be good and the storativity still have no
   meaning. If the drawdown grows faster at the end of the test, the aquifer has
   a limit: ``fit_log_`` says so, and the long-term yield takes it into account.

Duration of a test
------------------

A test costs fuel and a team, so ask what the last hours bring. Fit the first half hour, two hours and the twelve hours of the
same test:

.. code-block:: pycon

   >>> for minutes in (30, 120, 720):
   ...     part = field[field["time"] <= minutes]
   ...     short = wx.PumpingTest().fit(part, pumping_rate=6, radius=25)
   ...     low, high = short.intervals_["transmissivity"]
   ...     print(f"{minutes:3} min: {short.transmissivity_:.2e}, from {low:.2e} to {high:.2e}")
    30 min: 4.00e-04, from 3.74e-04 to 4.29e-04
   120 min: 3.99e-04, from 3.88e-04 to 4.10e-04
   720 min: 4.01e-04, from 3.95e-04 to 4.06e-04

.. figure:: /images/user_guide/pumping_duration.png
   :alt: A long test, with the models of a short and of a long part of it.
   :align: center
   :width: 95%

   The model of the first thirty minutes, continued to twelve hours, and its error. This
   aquifer has no limit, so the short test is enough.

In an ideal aquifer, half an hour is almost enough: the interval is seven percent wide on each side, and it does not leave the truth.
The long hours serve another purpose. They show what the ideal aquifer does not have, a wall, a river or a second fracture, and
:ref:`guide-pumping-limits` shows how to see them.

``predict`` continues the model, here to a day and a month:

.. code-block:: pycon

   >>> test = wx.PumpingTest().fit(field, pumping_rate=6, radius=25)
   >>> test.predict([60, 24 * 60, 30 * 24 * 60]).round(2)
   array([0.96, 2.  , 3.12])

A well of the village at 25 m would lose three metres in a month. This is the number to give to its owner before the pump is
installed.

Control of the units
--------------------

The transmissivity is proportional to the flow. Write the flow in litres, and everything looks normal except one number:

.. code-block:: pycon

   >>> wrong = wx.PumpingTest().fit(field, pumping_rate=6000, radius=25)
   >>> print(f"{wrong.transmissivity_:.2g} m2/s, misfit {wrong.misfit_:.3f} m")
   0.4 m2/s, misfit 0.006 m
   >>> wrong.fit_log_
   []

The curve fits as well as before, and no note warns you. Know the usual values: fractured basement is often between 1e-6 and 1e-3
m²/s, and 0.4 is more than ten metres of clean gravel usually give. A wrong ``radius`` hides in the same way, in the storativity, which changes with its
square.

Plots of the three methods
--------------------------

:eq:`eq-theis`, :eq:`eq-cooper-jacob` and :eq:`eq-recovery` are the three models. ``plot`` draws each one on its own axes:

.. figure:: /images/user_guide/pumping_methods.png
   :alt: A straight line on the late points, and a recovery.
   :align: center
   :width: 95%

   Left: the straight line of Cooper and Jacob. The open points are too early for it. Right: the
   recovery, against the time since the pump stopped.

Compare the transmissivity of the pumping with that of the recovery whenever you have both. If they differ by more than a factor
of two, the flow was not constant, or the aquifer is not simple.

Choice of the pump
------------------

The step test answers this with :eq:`eq-step-test`. ``predict`` gives the drawdown of any flow. Suppose that the water may fall
by 12 m:

.. code-block:: pycon

   >>> import numpy as np
   >>> flows = np.arange(2, 11, 2)
   >>> table = pd.DataFrame({"flow": flows, "drawdown": borehole.predict(flows)})
   >>> table["efficiency"] = borehole.efficiency(flows)
   >>> table["energy"] = table["drawdown"] / table["drawdown"].iloc[0]
   >>> table.round(1)
      flow  drawdown  efficiency  energy
   0     2       2.4        81.8     1.0
   1     4       5.6        69.2     2.4
   2     6       9.7        60.0     4.1
   3     8      14.6        52.9     6.2
   4    10      20.5        47.4     8.6

.. figure:: /images/user_guide/pumping_choose_flow.png
   :alt: Drawdown against the flow, with a limit at 12 m.
   :align: center
   :width: 80%

   The drawdown at each flow, with the limit of 12 m. The shaded part is beyond the largest
   flow of the test, where the model was not checked.

At 6 m³/h the water falls by less than 10 m, and at 8 m³/h it passes the limit. ``energy`` compares the height that each cubic
metre must climb because of the drawdown: with five times the flow, it climbs about nine times higher. The step test lasts a few hours, and the level goes
on falling after it. So use it to choose the pump, and ``long_term_yield`` to choose the flow.

Specific capacity and transmissivity
------------------------------------

The specific capacity is quick, and the transmissivity is what you want. When several boreholes of a region have both, a line on
logarithmic axes joins them, and gives the second from the first for the old boreholes that were never tested. WATex does not contain such
a law, because it changes from one rock to another.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 32 16 52

   * - Class and option
     - Default
     - When to change it
   * - ``PumpingTest(method=)``
     - ``"theis"``
     - ``"recovery"`` when the flow was not steady; ``"cooper_jacob"`` to check
   * - ``time_unit``
     - ``"min"``
     - ``"s"``, ``"h"`` or ``"day"``
   * - ``flow_unit``
     - ``"m3/h"``
     - Any of the flow units, as ``"L/s"``
   * - ``fit(radius=)``
     - none
     - The distance, only if another borehole was observed
   * - ``fit(start=)``
     - 0
     - 5 or 10 min in a wide borehole, whose own water comes first
   * - ``fit(static_level=)``
     - none
     - When the file has the depth of the water
   * - ``fit(pumping_time=)``
     - none
     - Always with ``"recovery"``

Complete script for your data
-----------------------------

This script reads a test, and a step test if you have one, and writes the results, the figures and a table of flows:
``python study_pumping.py test.csv --rate 6 --radius 25 --steps steps.csv``. Without a file, it uses the numbers of this page.

.. code-dropdown:: /../scripts/study_pumping.py
   :language: python
   :title: View the script: study_pumping.py

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   pumping_steps
   pumping_limits

.. code-dropdown:: /../scripts/generate_user_guide_pumping.py
   :language: python
   :title: View the script of the figure on this page
