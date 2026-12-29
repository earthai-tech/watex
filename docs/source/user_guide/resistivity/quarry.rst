.. _guide-quarry:

Volume of a quarry
==================

A company that opens a quarry, and the State that gives the permit, both need the volume of good rock. Nobody can measure it exactly before the work. A single number hides this:
if it is too high, the company buys machines for rock that does not exist, and if it is too low, the permit and the tax are wrong. :class:`~watex.QuarryEstimate` gives a range, and says how likely it is.

.. figure:: /images/user_guide/quarry_map.png
   :alt: Map of the depth of the good rock, with the lines, the boreholes, the permit and the rock inside the pit.
   :align: center
   :width: 80%

   Depth of the good rock in a simulated site, with four lines and five boreholes. The blue line is the rock that the pit reaches.

What you need
-------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Data
     - Why
   * - Three ERT lines or more, some of them across the others
     - They show the shape of the rock between the boreholes. They must go deeper than the floor of the quarry
   * - Four boreholes or more
     - They give the true depth of the good rock. The sections alone can be wrong by a factor of 1.5
   * - The topography
     - For a flat floor, and for the ground to take away
   * - The corners of the permit
     - Only the rock inside counts
   * - Cores and laboratory tests
     - The density, the quality of the stone, and the part that can not be sold. ERT does not give them

On this page, the ground is simulated: soft ground of 90 ohm.m over a rock of 4000 ohm.m, whose depth changes from 4 to 12 m. The first 1.5 m are a dry soil of 700 ohm.m.

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> def find_top(x, y):
   ...     return 7 + 3 * np.sin(x / 25) * np.cos(y / 30) + y / 40
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=24, spacing=5)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> def measure(start, end):
   ...     cells = mesh.centers
   ...     part = cells["x"].clip(0, 115) / 115
   ...     x = start[0] + part * (end[0] - start[0])
   ...     y = start[1] + part * (end[1] - start[1])
   ...     rho = np.where(cells["depth"] > find_top(x, y), 4000, 90)
   ...     rho = np.where(cells["depth"] < 1.5, 700, rho)
   ...     line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
   ...     return wx.ERT().fit(line)
   >>> places = {f"E{y}": [(0, y), (115, y)] for y in (10, 57, 105)}
   >>> places["C60"] = [(60, 0), (60, 115)]
   >>> lines = {name: (measure(*ends), ends) for name, ends in places.items()}
   >>> block = wx.make_block(lines, cell=5)

:ref:`guide-block` explains the block and its checks. The boreholes are a table with the depth ``top`` where the good rock begins:

.. code-block:: pycon

   >>> holes = pd.DataFrame(
   ...     {"easting": [20, 100, 35, 95, 65], "northing": [15, 25, 80, 95, 55]}
   ... )
   >>> holes["top"] = find_top(holes["easting"], holes["northing"])

:ref:`guide-borehole-quarry` finds this depth from the cores. If a borehole met no good rock, leave ``top`` empty and give the depth where it stopped in ``bottom``. This is useful too: the rock is deeper there.

Estimate and its range
----------------------

Give the pit: the depth of its floor, the angle of its sides, and the density as its lowest and highest value.

.. code-block:: pycon

   >>> quarry = wx.QuarryEstimate(floor=15, slope=60, density=(2.6, 2.7))
   >>> quarry = quarry.fit(
   ...     block,
   ...     boreholes=holes,
   ...     permit=[(5, 12), (110, 12), (110, 100), (5, 100)],
   ... )
   >>> quarry.ranges_.round(-3)
                 P95       P50        P5
   volume    40000.0   48000.0   53000.0
   cover     55000.0   60000.0   65000.0
   tonnage  106000.0  126000.0  142000.0

Read the row of the volume like this:

- ``P95``: 95 chances in 100 to have at least this. It is the careful number, for a loan or a first contract.
- ``P50``: the middle. It is as likely to be too high as too low.
- ``P5``: only 5 chances in 100 to have more.

``cover`` is the ground to take away above the rock, and ``ratio_`` is this ground for one cubic metre of rock. The true volume is known here, and it is inside the range:

.. code-block:: pycon

   >>> x, y = np.meshgrid(block.easting, block.northing)
   >>> rock = np.maximum(np.nan_to_num(quarry.pit_) - find_top(x, y), 0)
   >>> float(round(rock.sum() * 25, -3))
   47000.0

``top_low_`` and ``top_high_`` give the interval of the depth of the rock in each place, and ``boreholes_`` compares each borehole with the depth ``expected`` from the sections.

Another pit in the same ground
------------------------------

:meth:`~watex.QuarryEstimate.dig` changes the pit and keeps the ground, so it answers at once. Compare a deeper floor, or a strip of 10 m that stays untouched
along the edge of the permit:

.. code-block:: pycon

   >>> pits = {
   ...     "first": quarry,
   ...     "floor at 18 m": quarry.dig(floor=18),
   ...     "strip of 10 m": quarry.dig(setback=10),
   ... }
   >>> pd.DataFrame(
   ...     {name: pit.ranges_.loc["volume"] for name, pit in pits.items()}
   ... ).T.round(-3)
                      P95      P50       P5
   first          40000.0  48000.0  53000.0
   floor at 18 m  58000.0  66000.0  71000.0
   strip of 10 m  22000.0  28000.0  31000.0

.. figure:: /images/user_guide/quarry_rock_and_pit.png
   :alt: The rock of the pit under a clear ground, and the pit dug in the ground, with the lines and the boreholes.
   :align: center
   :width: 100%

   ``quarry.plot("rock")`` and ``quarry.plot("pit")``. Blue boreholes are drilled, and their thick part is in the good rock. The red ones are proposed. With
   ``surface="low"`` and ``surface="high"``, compare the rock of a small volume and that of a large one: the doubt is where they differ.

With ``floor_elevation``, the floor is flat, at an elevation. With ``waste=(0.05, 0.15)``, 5 to 15 percent of the rock can not be sold.

Where to drill next
-------------------

A borehole costs money, and each one brings less than the one before. :meth:`~watex.QuarryEstimate.plan_boreholes` shows what yours brought, chooses the next places, and
says what to expect from them:

.. code-block:: pycon

   >>> plan = quarry.plan_boreholes(3)
   >>> plan[["boreholes", "easting", "northing", "range", "planned"]].round(2)
      boreholes  easting  northing  range  planned
   0          0      NaN       NaN   0.84    False
   1          1     20.0      15.0   0.52    False
   2          2    100.0      25.0   0.34    False
   3          3     35.0      80.0   0.20    False
   4          4     95.0      95.0   0.19    False
   5          5     65.0      55.0   0.14    False
   6          6     30.0      45.0   0.11     True
   7          7     70.0      35.0   0.10     True
   8          8     90.0      75.0   0.08     True

``range`` is the half width of the range, as a part of the volume. The numbers of the planned boreholes suppose that they agree with the estimate. If one of them is a surprise, the range can grow, and this is right.

The table also has the coordinates of each place, the ``length`` to drill, which goes down to the floor, and the depths between which the good rock should be met. ``avoid`` leaves out the
places where nobody can drill, such as a house or a road:

.. code-block:: pycon

   >>> house = [(20, 35), (45, 35), (45, 55), (20, 55)]
   >>> plan = quarry.plan_boreholes(2, avoid=[house])
   >>> names = ["easting", "northing", "length", "top_low", "top_high"]
   >>> plan.loc[plan["planned"], names].round(1)
      easting  northing  length  top_low  top_high
   6     45.0      35.0    15.0      6.3      12.2
   7     85.0      75.0    15.0      6.9      12.4

No borehole is needed to begin. With the lines alone, ``plan_boreholes`` gives the first places. On 120 simulated quarries without any borehole, four boreholes were chosen in three ways.
The volume was then wrong by less than this in 9 sites of 10:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Places of the four boreholes
     - Usual ground
     - Rough and fractured rock
   * - Random
     - 24 %
     - 42 %
   * - Spread over the site
     - 33 %
     - 55 %
   * - ``plan_boreholes``
     - 19 %
     - 33 %

The method is in :ref:`theory-quarry`.

.. figure:: /images/user_guide/quarry_range.png
   :alt: Range of the volume in percent against the number of boreholes, narrower with each borehole.
   :align: center
   :width: 85%

   ``quarry.plot("range")``. The boreholes that were drilled, then the next ones. Stop when a new borehole costs more than the doubt that it removes.

How far to trust it
-------------------

The rule was learned on 160 simulated quarries, then tested on 120 others that it never saw. With four boreholes, the range held the true volume in 92 percent of the
usual sites, and in 88 percent of those with a rough and fractured rock. With eight boreholes, this last number is only 78 percent, so read the range with care in such a rock.
:ref:`theory-quarry` gives the method and all the results.

.. admonition:: Limits of the method

   - It is made for hard rock under a softer and more conductive ground. For sand, gravel or laterite, use :class:`~watex.TargetBodies` and boreholes.
   - It supposes that the rock is good from its top to the floor. A clay zone or a weathered layer inside it shows only in boreholes that go down to the floor.
     Put it in ``waste``.
   - It was tested on simulated ground. Follow the first months of the work, and compare the volume taken out with the range.
   - The estimate is not a legal statement of reserves. A competent person signs that one, with cores and tests.

.. code-dropdown:: /../scripts/generate_user_guide_quarry.py
   :language: python
   :title: View the script of the figures on this page
