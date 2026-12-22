.. _guide-pumping-steps:

Pumping: Step test and choice of the pump
=========================================

A long test tells what the aquifer can give. A :term:`step test` tells what the borehole wastes. It costs a few hours, and it
decides the flow of the pump and whether the borehole needs a cleaning. The numbers of this page are invented, with usual values for
hard rock.

Losses of the aquifer and of the borehole
-----------------------------------------

Pump at a small flow for one hour, note the level, and raise the flow without stopping. Four steps are better than three. The
drawdown :math:`s` at a flow :math:`Q` has two parts:

.. math::
   :label: eq-step-losses

   s = B\,Q + C\,Q^2

:math:`B` is the loss of the aquifer, where the water moves slowly. :math:`C` is the loss of the borehole, where it moves fast through
the screen and the pipe. Divide by :math:`Q`, and the points are on a straight line. This is what :class:`~watex.StepDrawdownTest` fits.

The file may have the depth of the water instead of the drawdown. Give the level before the test:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> steps = pd.DataFrame(
   ...     {"flow": [2, 4, 6, 8], "level": [13.0, 14.6, 16.9, 19.5]}
   ... )
   >>> borehole = wx.StepDrawdownTest().fit(steps, static_level=11.8)
   >>> print(borehole.summary())
   Step-drawdown test
     aquifer_loss  1687 s/m2
     well_loss     8.019e+05 s2/m5
     misfit        0.04514 m
     (note: Column 'level' was read as 'water_level'. The drawdown is the water level less the static level of 11.8 m.)

.. figure:: /images/user_guide/pumping_steps.png
   :alt: The two losses against the flow, and the efficiency against the flow.
   :align: center
   :width: 95%

   Left: the drawdown of each step and its two parts. Right: the efficiency, with the four tested flows.

Efficiency at each flow
-----------------------

``predict`` gives the drawdown at any flow, and ``efficiency`` the part that comes from the aquifer:

.. code-block:: pycon

   >>> flow = np.array([2, 4, 6, 8, 10])
   >>> table = pd.DataFrame(
   ...     {
   ...         "drawdown": borehole.predict(flow).round(1),
   ...         "efficiency": borehole.efficiency(flow).round(),
   ...         "specific": (flow / borehole.predict(flow)).round(2),
   ...     },
   ...     index=pd.Index(flow, name="flow"),
   ... )
   >>> table
         drawdown  efficiency  specific
   flow
   2          1.2        79.0      1.69
   4          2.9        65.0      1.40
   6          5.0        56.0      1.19
   8          7.7        49.0      1.04
   10        10.9        43.0      0.92

``specific`` is the :term:`specific capacity`, the flow for each metre of drawdown. It falls when the flow rises, so two boreholes can
be compared only at the same flow and after the same time. The last row is a prediction above the tested flows. Use it with care: a fracture can become dry, and the drawdown
then grows much faster.

Pump for the borehole
---------------------

The pump is at 35 m, and 3 m of water must stay above it. The static level falls by 4 m in the dry season. So the drawdown that can be
used is

.. code-block:: pycon

   >>> available = (35 - 3) - (11.8 + 4)
   >>> round(available, 1)
   16.2

The step test gives the flow that the borehole itself allows, for one hour:

.. code-block:: pycon

   >>> flows = np.linspace(0.5, 15, 146)
   >>> float(flows[borehole.predict(flows) <= available].max().round(1))
   12.8

This is not the flow to buy. One hour says nothing about years, so add the long test of the same borehole, here at 6 m³/h for two days:

.. code-block:: pycon

   >>> long = pd.DataFrame(
   ...     {
   ...         "time": [1, 3, 10, 30, 100, 300, 1000, 2880],
   ...         "drawdown": [3.9, 4.3, 4.7, 5.1, 5.5, 5.9, 6.3, 6.7],
   ...     }
   ... )
   >>> test = wx.PumpingTest().fit(long, pumping_rate=6)
   >>> hour, end = test.predict([60, 10 * 365.25 * 24 * 60])
   >>> slope = float(end - hour)
   >>> print(f"{slope:.1f} m more in ten years, at 6 m3/h")
   4.0 m more in ten years, at 6 m3/h

This slow fall is proportional to the flow. Join the two tests, the losses after one hour and the fall that follows:

.. code-block:: pycon

   >>> def level_drop(flow):
   ...     return borehole.predict(flow) + slope * flow / 6
   >>> years = float(flows[level_drop(flows) <= available].max().round(1))
   >>> years, float(level_drop(6).round(1))
   (9.4, 9.0)

The first number is the largest flow, and the second the drawdown at 6 m³/h after ten years. Take a margin of a quarter under the largest flow,
which leaves 7 m³/h, and stay near the flow of the long test. The pump to buy gives 6 m³/h, and lifts the water from 25 m at the end of the
dry season, ten years from now.

.. important::

   ``long_term_yield`` alone supposes that the drawdown is proportional to the flow. It is right near the tested flow. For a larger flow, add the
   loss of the borehole as here, or the answer is too good.

Same test after a cleaning
--------------------------

Clay and iron close a screen with the years. The aquifer does not change, so :math:`B` stays and :math:`C` grows. Repeat the step test every few years, and
compare the two numbers:

.. code-block:: pycon

   >>> def step_test(aquifer, well):
   ...     q = np.array([2, 4, 6, 8]) / 3600
   ...     return pd.DataFrame({"flow": q * 3600, "drawdown": aquifer * q + well * q**2})
   >>> tests = {
   ...     "new": step_test(1700, 8e5),
   ...     "ten years later": step_test(1700, 2.4e6),
   ...     "cleaned": step_test(1700, 1e6),
   ... }
   >>> for name, table in tests.items():
   ...     one = wx.StepDrawdownTest().fit(table)
   ...     drop, share = one.predict(6), one.efficiency(6)
   ...     print(f"{name:15} C = {one.well_loss_:.1e}, {drop:.1f} m at 6 m3/h, efficiency {share:.0f} %")
   new             C = 8.0e+05, 5.1 m at 6 m3/h, efficiency 56 %
   ten years later C = 2.4e+06, 9.5 m at 6 m3/h, efficiency 30 %
   cleaned         C = 1.0e+06, 5.6 m at 6 m3/h, efficiency 50 %

The old borehole lowers the water almost twice as much for the same flow. The aquifer is not empty: the screen is closed, and a cleaning
costs less than a new borehole.

.. figure:: /images/user_guide/pumping_ageing.png
   :alt: Drawdown against flow for the new, the old and the cleaned borehole.
   :align: center
   :width: 80%

   The same aquifer behind a new, an old and a cleaned screen.

If :math:`B` had grown too, the level of the aquifer or its permeability would have changed, and a cleaning would not help.

Mistakes to avoid
-----------------

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Sign
     - What to do
   * - The drawdown still falls fast at the end of a step
     - Make the steps longer, all of the same time
   * - A note says that the specific drawdown falls when the flow rises
     - The test cleaned the borehole. Repeat it the next day
   * - The last step is far above the line
     - A fracture became dry. Stay under this flow
   * - The efficiency is under 50 percent at the flow you need
     - Clean the borehole, or share the flow between two

.. code-dropdown:: /../scripts/generate_user_guide_pumping_steps.py
   :language: python
   :title: View the script of the figures on this page
