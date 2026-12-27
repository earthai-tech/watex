.. _tutorial-chaling-certainty:

What the data prove
===================

The simplest way to test a zone is to change it. Fill the zone with rock, calculate the measurements that this ground would give, and compare
them with the real ones. If the misfit rises, the data need the zone. If nothing changes, the data do not know.

The test
--------

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> def fill(ert, x, top, value):
   ...     """Change the ground below a depth, and measure again."""
   ...     table = ert.section_
   ...     zone = table["x"].between(*x) & (table["depth"] > top)
   ...     rho = table["resistivity"].mask(zone, value).to_numpy()
   ...     ground = wx.Ground2D(ert.mesh_, rho[ert.blocks_.cell])
   ...     new = ground.simulate(ert.survey_, noise=0).to_frame()
   ...     new = np.log(new["resistivity"].to_numpy())
   ...     error = new - np.log(ert.measured_)
   ...     misfit = np.sqrt(np.average(error**2, weights=ert.weight_))
   ...     moved = np.abs(new - np.log(ert.predicted_)) > 0.03
   ...     return round(100 * misfit, 1), int(moved.sum())

The function returns the misfit in percent, and the number of measurements that move by more than 3 percent.

Zone 2
------

Take G2010, where the trough is the strongest. Fill it with rock of 1000 ohm.m, below 35 m, then 26 m, then 20 m:

.. code-block:: pycon

   >>> ert = wx.ERT(max_iter=20).fit("2010_RES2D.dat")
   >>> round(ert.misfit_, 1)
   12.6
   >>> pd.DataFrame(
   ...     [fill(ert, (155, 192), top, 1000) for top in (35, 26, 20)],
   ...     index=pd.Index([35, 26, 20], name="rock below (m)"),
   ...     columns=["misfit (%)", "moved"],
   ... )
                   misfit (%)  moved
   rock below (m)
   35                    11.8    204
   26                    12.2    230
   20                    13.5    327

- **Rock below 35 m:** the misfit does not rise. The data do not need the deep part.
- **Rock below 26 m:** it does not rise either.
- **Rock below 20 m:** it rises by almost 1 point. The fit is a little worse.

So this noisy line needs the conductive body down to 20 m at least, and says little below. The same test on the
two lines beside it gives:

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Line
     - Misfit (%)
     - Rock below 26 m
     - Rock below 20 m
   * - G2000
     - 5.5
     - 6.7
     - 9.1
   * - G2010
     - 12.6
     - 12.2
     - 13.5
   * - G2020
     - 11.9
     - 11.1
     - 12.1

G2000 is the cleanest of the three, and it is clear: with rock below 20 m, its misfit rises by more than 3 points, and with rock below 26 m by 1 point. G2020 is too noisy to decide.
Together, the lines prove a conductive body down to **about 25 m**. Whether it continues below, nobody can say.

Zone 1
------

The report sees a window of about 200 ohm.m in the rock under G3010, between 125 and 135 m. Put it in our section:

.. code-block:: pycon

   >>> ert = wx.ERT(max_iter=20).fit("3010_RES2D.dat")
   >>> round(ert.misfit_, 1)
   3.2
   >>> pd.DataFrame(
   ...     [fill(ert, (125, 135), 20, value) for value in (200, 20)],
   ...     index=pd.Index([200, 20], name="window (ohm.m)"),
   ...     columns=["misfit (%)", "moved"],
   ... )
                   misfit (%)  moved
   window (ohm.m)
   200                    3.3      0
   20                     4.5     90

The window of 200 ohm.m moves none of the 570 measurements. **This line can't see it, so it can neither prove nor exclude the leak of zone 1.** A window full of leachate,
at 20 ohm.m, would be seen: the misfit rises by more than 1 point. G3000 gives the same answer.

.. figure:: /images/tutorials/chaling/tests.png
   :alt: Misfit of G2000, G2010 and G3010 after each change of the ground.
   :align: center
   :width: 100%

   Left and middle: closing the trough of zone 2 at 20 m spoils the fit of G2000, and that of G2010 a little. Right: adding the window of zone 1 changes almost nothing, unless it is very conductive.

The report has another argument for zone 1: four short electromagnetic lines (S002 to S005) also saw a low resistivity there. We did not process them, because WATex does not read electromagnetic data.

Many sections
-------------

:meth:`~watex.ERT.explore` finds many sections that explain the same data. On G2010 it takes about 5 minutes:

.. code-block:: python

   ert = wx.ERT(max_iter=20).fit("2010_RES2D.dat").explore(random_state=0)
   ert.zone(x=(165, 185), depth=(16, 27))
   ert.zone(x=(165, 185), depth=(27, 46))

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Depth (m)
     - Low
     - Median
     - High
   * - 16 to 27
     - 4
     - 6
     - 10
   * - 27 to 46
     - 14
     - 138
     - 852

From 16 to 27 m, all the sections are very conductive, as the test says. From 27 to 46 m, they go from a wet ground of 14 ohm.m to a solid rock of 852, and the section of
``fit`` has 6 at the same place. All explain the data. When the answer changes this much, **it comes from the method and not from the ground**: the line says nothing about this depth.

.. tip::

   Make the test of this page for every target before you write a report. It takes one minute, and it can save a hole.

Next: :doc:`votes`.
