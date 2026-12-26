.. _tutorial-quarry-block:

Rock in 3D and its volume
=========================

The map gives the area, and the soundings the depth at three places. For the volume, the team came back with 32 electrodes and measured five lines that cross on
the high of the map: three from west to east, ``E1`` to ``E3``, and two across them, ``C1`` and ``C2``. Four short boreholes complete them.

:download:`E1.bin <data/E1.bin>`, :download:`E2.bin <data/E2.bin>`, :download:`E3.bin <data/E3.bin>`,
:download:`C1.bin <data/C1.bin>`, :download:`C2.bin <data/C2.bin>`,
:download:`lines_gps.txt <data/lines_gps.txt>`, :download:`boreholes.csv <data/boreholes.csv>`

Lines in the block
------------------

The GPS points have the name of their line. They give the place of each line, and the topography:

.. code-block:: pycon

   >>> import warnings
   >>> import pandas as pd
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> gps = wx.read_waypoints("lines_gps.txt")
   >>> lines = {}
   >>> for name in ("E1", "E2", "E3", "C1", "C2"):
   ...     path = gps[gps["name"].str.startswith(name)]
   ...     lines[name] = (wx.ERT().fit(f"{name}.bin"), path)
   >>> block = wx.make_block(lines, topography=gps)
   >>> block
   GroundBlock(17180 cells of 5 x 5 x 1.3 m, 5 lines, 0 soundings)
   >>> block.crossings[["line", "other", "factor"]].round(1)
     line other  factor
   0   E1    C1     1.5
   1   E1    C2     1.0
   2   E2    C1     1.5
   3   E2    C2     1.2
   4   E3    C1     1.2
   5   E3    C2     1.0

.. figure:: /images/tutorials/quarry/fence.png
   :alt: Five sections that cross, standing on the slope, with the rock in red under the high.
   :align: center
   :width: 90%

   The five lines on the ground. The rock is near the surface in the west.

The lines agree within a factor of 1.5. The largest differences are with ``C1``, which follows the side of the rock. The current also goes into the rock beside it.

.. figure:: /images/tutorials/quarry/block.png
   :alt: Volume of the ground with its front corner taken out. The rock rises in the middle.
   :align: center
   :width: 90%

   The volume between the lines, without its front corner. Dry ground at the top, wet ground in blue, and the rock below.

Rock above the floor of the quarry
----------------------------------

The floor is at 15 m. The dry ground of the surface is resistive too, so start at 2 m. The boreholes say where the rock begins. ``B4`` met it at 18 m, under the floor:

.. code-block:: pycon

   >>> holes = pd.read_csv("boreholes.csv")
   >>> rule = wx.TargetBodies(
   ...     resistivity=(1000, None), depth=(2, 15), density=2.6, min_volume=5000
   ... )
   >>> rock = rule.fit(block, boreholes=holes)
   >>> rock.boreholes_[["name", "top", "found"]].round(1)
     name   top  found
   0   B1   1.3    2.5
   1   B2   3.9    4.7
   2   B3   7.5    9.6
   3   B4  18.2   18.8
   >>> print(rock.fit_log_[1])
   With 4 borehole(s), the limit of the resistivity is 320 ohm.m instead of 1000. The tops then differ by 1.2 m.
   >>> body = rock.bodies_.loc[1]
   >>> body[["volume_low", "volume", "volume_high"]].round(-3).tolist()
   [62000.0, 81000.0, 105000.0]
   >>> float(round(body["tonnage"], -4))
   210000.0

.. figure:: /images/tutorials/quarry/rock_body.png
   :alt: The body of rock in orange under the lines, and the best place to drill.
   :align: center
   :width: 90%

   The rock between 2 and 15 m. It reaches the side of the block in the west, so it continues toward the outcrop.

Without the boreholes, the limit of 1000 ohm.m seems reasonable, but it gives less than half of the rock:

.. code-block:: pycon

   >>> round(rule.fit(block).volume_, -3)
   41000.0

The site is simulated, so the true volume in the same block is known: about 102,000 m³. The answer with the boreholes is 20 percent too low, because they found the rock 1 or 2 m
higher than the block shows it. The interval holds the true value. For a report, write the interval, not only the middle.

.. list-table:: Comparison with the map
   :header-rows: 1
   :widths: 34 33 33

   * - Question
     - Map and soundings
     - Block and boreholes
   * - Rock above the floor
     - 42,000 to 92,000 m³, only where the cover is less than 5 m
     - 62,000 to 105,000 m³, under any cover
   * - Shape of the rock
     - Not known
     - Deeper to the north and to the east

The method, its options and its limits are in :ref:`guide-block`. For a permit or a contract, :class:`~watex.QuarryEstimate` digs a real pit in this block, with its sides and
the corners of the permit, and shows what each borehole brings: see :ref:`guide-quarry`.
