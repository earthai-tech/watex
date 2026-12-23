.. _tutorial-crossing-fractures:

Two fractures on the plan
=========================

A fracture is long, so it must cut several lines. A pocket of clay stays on one. Take the lowest station of each low:

.. code-block:: pycon

   >>> import warnings
   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> ranges = [("L1", 0, 170), ("L2", 0, 170), ("T1", 0, 110), ("T1", 110, 170), ("T2", 0, 90), ("T2", 90, 170)]
   >>> rows = []
   >>> for name, first, last in ranges:
   ...     line = wx.read_erp(f"{name}.bin")
   ...     points = wx.read_waypoints(f"{name}_gps.txt")
   ...     part = line[line["station"].between(first, last)]
   ...     low = part.loc[part["resistivity"].idxmin()]
   ...     place = [np.interp(low["station"], points["distance"], points[c]) for c in ("easting", "northing")]
   ...     rows.append((name, low["station"], round(low["resistivity"]), *np.round(place)))
   >>> lows = pd.DataFrame(rows, columns=["line", "station", "rho", "easting", "northing"])
   >>> lows
     line  station  rho   easting  northing
   0   L1     95.0  421  455089.0  915032.0
   1   L2     75.0  419  455049.0  915082.0
   2   T1     70.0  398  455046.0  915049.0
   3   T1    145.0  392  455020.0  915119.0
   4   T2     60.0  420  455106.0  915060.0
   5   T2    120.0  169  455085.0  915116.0

Three lows on one straight line
-------------------------------

Join the lows of L1 and L2, and extend this line to the north. Does another low lie on it?

.. code-block:: pycon

   >>> place = lows[["easting", "northing"]].to_numpy()
   >>> def distance(point, start, end):
   ...     way = (end - start) / np.linalg.norm(end - start)
   ...     away = point - start
   ...     return abs(way[0] * away[1] - way[1] * away[0])
   >>> [round(float(distance(place[k], place[0], place[1]))) for k in (2, 3, 4, 5)]
   [23, 0, 31, 49]

The low of T1 at 145 m is less than 1 m from this line. Three lines see the same fracture. It has a direction:

.. code-block:: pycon

   >>> def direction(start, end):
   ...     east, north = end - start
   ...     return round(float(np.degrees(np.arctan2(east, north)) % 180))
   >>> direction(place[0], place[3]), direction(place[2], place[4])
   (142, 80)

.. figure:: /images/tutorials/crossing/plan.png
   :alt: Plan of the four lines. A blue fracture joins three lows, a green one joins two lows, and they cross at SE1.
   :align: center
   :width: 80%

   The blue fracture has three lows. The green one has two. The low of T2 at 120 m is on neither of them.

The directions count from the north. The first fracture is N142, and the second is N80. Only two lows support the second one, and two points always make a line, so it is less sure. Compare both directions with the
fractures on the outcrops and on the satellite image of your area.

Crossing
--------

.. code-block:: pycon

   >>> one, two = place[3] - place[0], place[4] - place[2]
   >>> step = np.linalg.solve(np.column_stack([one, -two]), place[2] - place[0])
   >>> crossing = place[0] + step[0] * one
   >>> crossing.round()
   array([455072., 915054.])

No line goes through this point, so nothing was measured there yet. This is the place for the first sounding, SE1. SE2 goes to the fracture on L1. SE3 goes to the strong low of T2, to know what it is.
