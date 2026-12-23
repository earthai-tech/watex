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

   >>> ert = wx.ERT().fit("2010_RES2D.dat")
   >>> round(ert.misfit_, 1)
   8.8
   >>> pd.DataFrame(
   ...     [fill(ert, (155, 192), top, 1000) for top in (35, 26, 20)],
   ...     index=pd.Index([35, 26, 20], name="rock below (m)"),
   ...     columns=["misfit (%)", "moved"],
   ... )
                   misfit (%)  moved
   rock below (m)
   35                     8.6    161
   26                     9.2    211
   20                    12.1    331

- **Rock below 35 m:** the misfit does not rise. The data do not need the deep part.
- **Rock below 26 m:** it rises a little.
- **Rock below 20 m:** it rises by more than 3 points. The fit is clearly worse.

So the conductive body is real, and it goes down to **about 25 m**. Whether it continues below, nobody can say from this line. The same test on the
two lines beside it gives:

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Line
     - Misfit (%)
     - Rock below 26 m
     - Rock below 20 m
   * - G2000
     - 4.1
     - 4.5
     - 6.7
   * - G2010
     - 8.8
     - 9.2
     - 12.1
   * - G2020
     - 9.7
     - 8.9
     - 9.8

G2000 agrees with G2010. G2020 is too noisy to decide.

Zone 1
------

The report sees a window of about 200 ohm.m in the rock under G3010, between 125 and 135 m. Put it in our section:

.. code-block:: pycon

   >>> ert = wx.ERT().fit("3010_RES2D.dat")
   >>> round(ert.misfit_, 1)
   5.1
   >>> pd.DataFrame(
   ...     [fill(ert, (125, 135), 20, value) for value in (200, 20)],
   ...     index=pd.Index([200, 20], name="window (ohm.m)"),
   ...     columns=["misfit (%)", "moved"],
   ... )
                   misfit (%)  moved
   window (ohm.m)
   200                    5.3      2
   20                     6.6     61

The window of 200 ohm.m moves only two measurements out of 570. **This line can't see it, so it can neither prove nor exclude the leak of zone 1.** A window full of leachate,
at 20 ohm.m, would be seen: the misfit rises by 1.5 points. G3000 gives the same answer.

.. figure:: /images/tutorials/chaling/tests.png
   :alt: Misfit of G2010 and G3010 after each change of the ground.
   :align: center
   :width: 100%

   Left: closing the trough of zone 2 at 20 m spoils the fit. Right: adding the window of zone 1 changes almost nothing, unless it is very conductive.

The report has another argument for zone 1: four short electromagnetic lines (S002 to S005) also saw a low resistivity there. We did not process them, because WATex does not read electromagnetic data.

Many sections
-------------

:meth:`~watex.ERT.explore` finds many sections that explain the same data. On G2010 it takes 3 to 4 minutes:

.. code-block:: python

   ert = wx.ERT().fit("2010_RES2D.dat").explore(random_state=0)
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
     - 1.1
     - 1.3
     - 1.6
   * - 27 to 46
     - 598
     - 1023
     - 1593

From 16 to 27 m, all the sections are very conductive, as the test says. From 27 to 46 m, they all have rock, while the section of ``fit`` has
4 ohm.m at the same place. Both explain the data. These sections prefer flat layers, and ``fit`` does not. When
the answer changes with the preference, **it comes from the method and not from the ground**.

.. tip::

   Make the test of this page for every target before you write a report. It takes one minute, and it can save a hole.

Next: :doc:`votes`.
