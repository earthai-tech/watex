.. _tutorial-quarry-rock:

Zone to open and its area
=========================

Limit on the map
----------------

Suppose that the quarry accepts up to 5 m of cover. Which resistivity of the map does this give? Compute it with the layers of the soundings: about 350 ohm.m for the dry ground, 80 ohm.m for the wet
one, and a hard rock below. The array of the map had AB = 400 m and MN = 10 m:

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> from watex.forward import LayeredEarth
   >>> warnings.simplefilter("ignore")
   >>> for cover in (2, 5, 10, 25):
   ...     ground = LayeredEarth([350, 80, 7000], [0.3 * cover, 0.7 * cover])
   ...     print(cover, "m:", ground.response([200], mn2=[5]).round()[0], "ohm.m")
   2 m: 4583.0 ohm.m
   5 m: 2748.0 ohm.m
   10 m: 1646.0 ohm.m
   25 m: 750.0 ohm.m

A cover of 5 m gives the limit. Check it with the map at the soundings:

.. code-block:: pycon

   >>> survey = wx.read_gradient("quarry.gdb")
   >>> value = survey.set_index(["line", "station"])["resistivity"]
   >>> [round(float(value[place])) for place in ((0, -45), (0, 25), (-80, 75))]
   [4922, 1610, 813]

SE1, SE2 and SE3 have 2, 10 and 27 m of cover, and the map agrees with the table.

Area
----

.. code-block:: pycon

   >>> grid = wx.make_grid(survey, crs=32630)
   >>> limit = 2750
   >>> round(grid.area(limit), -2)
   5800.0
   >>> zone = grid.outline(limit)
   >>> zone["shape"].nunique()
   1

.. figure:: /images/tutorials/quarry/zone.png
   :alt: Resistivity map with an orange line around the high that touches the outcrop.
   :align: center
   :width: 95%

   The zone with less than 5 m of cover. It touches the outcrop, so the work can start there.

The limit is not exact. The resistivity of the rock and of the cover changes from place to place, so repeat with other limits:

.. code-block:: pycon

   >>> [round(grid.area(value), -2) for value in (2300, 2750, 3400)]
   [7700.0, 5800.0, 3500.0]

Volume
------

With a floor 15 m below the ground and a mean cover of 3 m, about 12 m of rock can be taken:

.. code-block:: pycon

   >>> [round(grid.area(value) * (15 - 3), -3) for value in (3400, 2300)]
   [42000.0, 92000.0]

.. list-table:: Answer for the report
   :header-rows: 1
   :widths: 32 68

   * - Question
     - Answer
   * - Does the rock continue?
     - Yes, to the north-east of the outcrop
   * - Area with less than 5 m of cover
     - About 5,800 m², and between 3,500 and 7,700 m²
   * - Rock above a floor at 15 m
     - Between 42,000 and 92,000 m³, without the outcrop
   * - Not known
     - The quality of the stone. A high resistivity says that the rock has few open fractures, not that it is good for a road
   * - Next step
     - Two or three core drillings inside the zone, and tests on the stone
