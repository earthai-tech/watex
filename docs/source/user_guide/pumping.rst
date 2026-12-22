.. _guide-pumping:

Measure what a borehole can give
================================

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

The aquifer
-----------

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

The borehole itself
-------------------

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

How much for ten years
----------------------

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

Other methods
-------------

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

Go further
----------

.. toctree::
   :maxdepth: 1

   pumping_limits

.. code-dropdown:: /../scripts/generate_user_guide_pumping.py
   :language: python
   :title: View the script of the figure on this page
