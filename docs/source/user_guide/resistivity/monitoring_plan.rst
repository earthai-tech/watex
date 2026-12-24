.. _guide-monitoring-plan:

Time-lapse: Smallest change that can be seen
============================================

Monitoring costs a visit each month or each year. Before the first one, check that the change you wait for is
large enough to be seen at its depth. This page draws a wet zone, changes it by known amounts, and notes when
:class:`~watex.TimeLapse` is sure. All the data are simulated, so the right answer is known.

Test of one change
------------------

The function puts a zone 20 m wide and 6 m thick under a depth ``top``, lowers its resistivity by ``change`` percent, and measures both
dates. ``noise`` is the error of one measurement that does not come back at the next date:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=32)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> dry = mesh.fill(300)
   >>> dry[mesh.box(depth=(0, 3))] = 100
   >>> before = {
   ...     noise: wx.Ground2D(mesh, dry).simulate(plan, noise=noise, random_state=0)
   ...     for noise in (0.005, 0.02)
   ... }
   >>> def follow(top, change, noise):
   ...     wet = dry.copy()
   ...     wet[mesh.box(x=(60, 80), depth=(top, top + 6))] *= 1 + change / 100
   ...     after = wx.Ground2D(mesh, wet).simulate(plan, noise=noise, random_state=1)
   ...     lapse = wx.TimeLapse(change_error=1.4 * noise)
   ...     lapse = lapse.fit({"before": before[noise], "after": after})
   ...     return lapse.zone(x=(60, 80), depth=(top, top + 6)).loc["after"]

``change_error`` is the error of a difference, and not of one measurement. Two errors of the same size add to 1.4 times one of them.

Table of what is seen
---------------------

.. code-block:: pycon

   >>> rows = []
   >>> for noise in (0.005, 0.02):
   ...     for top in (3, 9, 15):
   ...         for change in (-20, -40):
   ...             seen = follow(top, change, noise)
   ...             rows.append([100 * noise, top, change, seen["change"], seen["clear"]])
   >>> names = ["noise %", "top m", "true %", "found %", "clear"]
   >>> table = pd.DataFrame(rows, columns=names)
   >>> table.round(1)
       noise %  top m  true %  found %  clear
   0       0.5      3     -20     -9.2    1.0
   1       0.5      3     -40    -21.1    1.0
   2       0.5      9     -20     -4.6    0.3
   3       0.5      9     -40    -13.5    1.0
   4       0.5     15     -20     -1.3    0.0
   5       0.5     15     -40     -5.8    1.0
   6       2.0      3     -20     -6.0    0.8
   7       2.0      3     -40    -18.1    1.0
   8       2.0      9     -20     -0.9    0.0
   9       2.0      9     -40     -7.1    1.0
   10      2.0     15     -20     -0.0    0.0
   11      2.0     15     -40     -1.0    0.0

``clear`` is the part of the zone where the change is more than the errors can give. Read the table with one rule, such as "seen when half of the zone is clear".

.. figure:: /images/user_guide/timelapse_limits.png
   :alt: The change that is found against the true one, for three depths and two errors.
   :align: center
   :width: 95%

   The change that is found against the true one, at three depths. Left with quiet measurements, right with noisy ones. A full point is
   clear, an empty one is not. The dashed line is the truth.

- At 3 m, a fall of 20 percent is seen even with noisy measurements.
- At 9 m, it needs 40 percent.
- At 15 m, 40 percent is seen only with quiet measurements.

The change that is found is always smaller than the true one: about half of it at 3 m, and a tenth or less at 15 m. So a result of -5 percent at 15 m can be a real
fall of 40 percent. Say "at least 5 percent" in a report, never "5 percent".

Change to expect
----------------

Compare the table with what your project can cause. The usual orders of size, from Archie's law, :eq:`eq-archie`:

.. code-block:: pycon

   >>> def fall(saturation=(1, 1), water=(1, 1)):
   ...     return 100 * ((saturation[1] / saturation[0]) ** -2 * water[1] / water[0] - 1)
   >>> cases = {
   ...     "sand from 80 to 90 % of water": fall(saturation=(0.8, 0.9)),
   ...     "sand from 50 to 100 % of water": fall(saturation=(0.5, 1.0)),
   ...     "water from 500 to 750 µS/cm": fall(water=(1 / 500, 1 / 750)),
   ...     "water from 500 to 5000 µS/cm": fall(water=(1 / 500, 1 / 5000)),
   ... }
   >>> for name, value in cases.items():
   ...     print(f"{name:31} {value:.0f} %")
   sand from 80 to 90 % of water   -21 %
   sand from 50 to 100 % of water  -75 %
   water from 500 to 750 µS/cm     -33 %
   water from 500 to 5000 µS/cm    -90 %

The infiltration of a rainy season in a dry sand, or the arrival of salt water, is easy to see. A few percent of water more is not, below
the first metres.

Ways to see less change
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Action
     - Effect
   * - Leave the electrodes in the ground
     - Their errors come back at each date, and cancel
   * - Measure at the same hour and season
     - The temperature moves the resistivity by 2 percent for one degree
   * - Measure each date twice
     - Gives the true ``change_error``, and shows a bad electrode
   * - Bring the electrodes nearer to the target
     - Shorter spacing for a shallow zone, electrodes in a borehole for a deep one
   * - Add a sensor in a borehole
     - A level or a conductivity at one point proves what the section suggests

Do the first measurement twice, before anything changes. It is the cheapest hour of the project: it gives the noise, and this page then gives the limit.

.. code-dropdown:: /../scripts/generate_user_guide_monitoring_plan.py
   :language: python
   :title: View the script of the figure on this page
