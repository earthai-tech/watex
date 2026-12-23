.. _tutorial-crossing-export:

Drilling place and files
========================

Order of the places
-------------------

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> places = wx.read_waypoints("soundings_gps.txt")[["name", "easting", "northing", "elevation"]]
   >>> models = [wx.VerticalSounding(n_layers=3).fit(f"{n}.bin") for n in places["name"]]
   >>> places["weathered_to"] = [round(m.depth_[-1]) for m in models]
   >>> places["rock"] = [round(m.resistivity_[-1]) for m in models]
   >>> places["order"] = places["rock"].rank().astype(int)
   >>> places
     name   easting  northing  elevation  weathered_to  rock  order
   0  SE1  455073.0  915054.0      400.0            26   245      1
   1  SE2  455089.0  915032.0      399.0            19   749      2
   2  SE3  455085.0  915116.0      400.0            13  2592      3

Check the place of SE1 on the ground before the machine comes: the access, the distance to latrines and to waste, and the owner of the land.

Files
-----

.. code-block:: pycon

   >>> places.to_csv("places.csv", index=False)
   >>> file = wx.export_map(places, "places.shp", crs=32630)
   >>> file = wx.export_map(places, "places.xyz")

``places.shp`` is for ArcGIS and QGIS, and ``places.xyz`` for Geosoft. Export the four lines too, in one file:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> parts = []
   >>> for number, name in enumerate(("L1", "L2", "T1", "T2"), 1):
   ...     line = wx.read_erp(f"{name}.bin").assign(line=number)
   ...     points = wx.read_waypoints(f"{name}_gps.txt")
   ...     for axis in ("easting", "northing"):
   ...         line[axis] = np.interp(line["station"], points["distance"], points[axis])
   ...     parts.append(line)
   >>> survey = pd.concat(parts, ignore_index=True)
   >>> file = wx.export_map(survey, "survey.xyz")
   >>> file = wx.export_map(survey, "survey.shp", shape="lines", crs=32630)
   >>> wx.read_geosoft("survey.xyz").groupby("line").size().tolist()
   [35, 35, 35, 35]

:ref:`tutorial-quarry-export` has the table of all the formats.

.. list-table:: Drilling proposal
   :header-rows: 1
   :widths: 30 70

   * - Question
     - Answer
   * - Where
     - SE1, at the crossing of the two fractures
   * - Second choice
     - SE2, on the first fracture
   * - Do not drill
     - SE3: clay over hard rock
   * - Weathered zone at SE1
     - Down to 20 to 32 m
   * - What to look for
     - Water in the fractured rock below it
   * - Not known
     - The flow and the depth of the fractures. A pumping test gives the flow
