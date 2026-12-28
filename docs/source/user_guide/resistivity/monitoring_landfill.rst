.. _guide-monitoring-landfill:

Time-lapse ERT: polarization and temperature
============================================

In summer the ground is warm and conducts better, as if water had come. Two things separate the season from a leak: the temperature, which you can take away, and the
chargeability, which hardly follows it. This page adds both to :ref:`guide-monitoring`, on a landfill where leachate rises. It works for a dam or a field too.

Temperature of the ground
-------------------------

The resistivity falls by about 2 percent for each degree. Between winter and summer, that is 30 percent near the surface. A probe in the ground gives the temperature at each date. Without one, the season gives an estimate:

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> dates = ["2026-01-20", "2026-04-20", "2026-07-20"]
   >>> heat = wx.season_temperature(dates, mean=15, swing=10)
   >>> heat[heat["depth"].isin([0, 2.2, 4.4])].pivot(
   ...     index="depth", columns="date", values="temperature"
   ... ).round(0)
   date   2026-01-20  2026-04-20  2026-07-20
   depth
   0.0           5.0        15.0        25.0
   2.2          13.0        12.0        17.0
   4.4          16.0        14.0        14.0

``mean`` is the mean temperature of the year, and ``swing`` half of the difference between the warmest and the coldest month. South of the equator, give ``warmest="01-20"``. With :math:`z` the depth and :math:`t` the days since the
warmest one:

.. math::
   :label: eq-season

   T(z, t) = T_0 + A \, e^{-z/d} \cos\left(\frac{2 \pi t}{365} - \frac{z}{d}\right)

:math:`d` is the ``damping``, 2.2 m for a usual soil. The heat of a waste that decays is not in this estimate, but only its change between two dates counts.

Follow both properties
----------------------

The waste has 38 ohm.m in winter, and 8 mV/V. In July, leachate comes between 60 and 85 m, from 4 to 10 m deep:

.. code-block:: pycon

   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> depth = (mesh.depth[1:] + mesh.depth[:-1]) / 2
   >>> leak = mesh.box(x=(60, 85), depth=(4, 10))
   >>> lines = {}
   >>> for i, (date, table) in enumerate(heat.groupby("date")):
   ...     degrees = np.interp(depth, table["depth"], table["temperature"])
   ...     rho = 30 / np.repeat(1 + 0.02 * (degrees - 25), len(mesh.x) - 1)
   ...     m = mesh.fill(8)
   ...     if date == "2026-07-20":
   ...         rho[leak] *= 0.4
   ...         m[leak] = 25
   ...     ground = wx.Ground2D(mesh, rho, chargeability=m)
   ...     lines[date] = ground.simulate(
   ...         plan, noise=0.007, chargeability_noise=0.2, random_state=i
   ...     )
   >>> raw = wx.TimeLapse().fit(lines)
   >>> lapse = wx.TimeLapse(wx.IP()).fit(lines, temperatures=heat)

``TimeLapse(wx.IP())`` follows the chargeability too, and ``temperatures`` takes the season away. Compare the top of the waste, far from the leak:

.. code-block:: pycon

   >>> top = {"x": (110, 140), "depth": (0, 3)}
   >>> print(f"{raw.zone(**top).loc['2026-07-20', 'change']:.0f} % with the season")
   -18 % with the season
   >>> print(f"{abs(lapse.zone(**top).loc['2026-07-20', 'change']):.0f} % without it")
   1 % without it

.. figure:: /images/user_guide/landfill_raw.png
   :alt: Change of the resistivity in July. The whole surface changed, and the leak is under it.
   :align: center
   :width: 85%

   July against January, with the season. The whole surface seems to be wetter, down to 3 m.

.. figure:: /images/user_guide/landfill_season.png
   :alt: The same change after the correction. Only the leak is left.
   :align: center
   :width: 85%

   The same, with ``temperatures``. Only the leachate is left.

Now the leak itself, with both properties:

.. code-block:: pycon

   >>> zone = lapse.zone(x=(60, 85), depth=(4, 10))
   >>> zone[["change", "clear", "ip_change", "ip_clear"]].round(0).abs()
               change  clear  ip_change  ip_clear
   date
   2026-01-20     0.0    0.0        0.0       0.0
   2026-04-20     0.0    0.0        0.0       0.0
   2026-07-20    44.0    1.0      118.0       1.0

The resistivity fell by 44 percent and the chargeability more than doubled, both at the same place. That is what leachate does in a waste. A fall of the resistivity **alone** can be rain, or heat.

.. figure:: /images/user_guide/landfill_ip.png
   :alt: Change of the chargeability in July, with one zone.
   :align: center
   :width: 85%

   ``lapse.plot("2026-07-20", kind="ip_change")``: the change of the chargeability.

The correction is inside the inversion, and not after it. A section is blurred, so a correction made afterwards takes away too much near the surface. ``temperature_effect_`` has what was taken away. All the changes
are for the temperature of the first date.

How well it works
-----------------

We tested 24 simulated landfills, 12 of them with a leak in July. The true season was up to 20 percent stronger or weaker than the estimate:

.. list-table::
   :header-rows: 1
   :widths: 40 24 36

   * - What shows the leak
     - Leaks found
     - Ground without a leak that is marked
   * - Resistivity, with the season
     - 12 of 12
     - 30 %
   * - Resistivity, with ``temperatures``
     - 12 of 12
     - 0 %
   * - Chargeability
     - 12 of 12
     - 0 %

These leaks were strong, with a resistivity divided by 2.5 and a chargeability multiplied by 3, and none was deeper than 14 m. So read the last column: the season alone marks a third of the ground, and each of the two ways removes it. A weak or a deep leak can be missed: :ref:`guide-monitoring-alarms` has a
test with weaker ones.

Alarms on the polarization
--------------------------

:class:`~watex.ZoneWatch` follows the chargeability with ``value="polarization"``. Leachate makes it rise, so change ``look_for`` too:

.. code-block:: python

   zones = {"foot": (60, 85, 4, 10)}
   watch = wx.ZoneWatch(zones, value="polarization", look_for="rise")
   watch.fit(lapse)

It needs the normal dates first: see :ref:`guide-monitoring-alarms`.

One date for another method
---------------------------

``lapse.section(date)`` gives the section of one date to :ref:`TargetSection <guide-target>` or to :ref:`WaterContent <guide-water-content>`:

.. code-block:: pycon

   >>> each = {date: lapse.section(date) for date in lapse.dates_}
   >>> limits = {"resistivity": (None, 25), "polarization": (14, None)}
   >>> found = wx.TargetSection(**limits).fit(each)
   >>> found.zones_[["line", "x_from", "x_to", "depth_from", "depth_to"]].round(0)
               line  x_from  x_to  depth_from  depth_to
   zone
   1     2026-07-20    64.0  81.0         4.0       9.0

Limits
------

- The chargeability is noisier than the resistivity. ``ip_change_error`` is the usual difference between two surveys of the same day, 5 percent of the middle value if you do not give it.
- The effect of the temperature on the chargeability itself is small, and it is not corrected.
- Leachate does not always polarize the ground. Without a change of the chargeability, a leak is still possible.
- The rain changes the top of the ground too. The temperature does not take it away.
- These tests are simulated. We did not test the change of the chargeability on a real landfill yet.

.. code-dropdown:: /../scripts/generate_user_guide_monitoring_landfill.py
   :language: python
   :title: View the script of the figures and of the test on this page
