.. _tutorial-pylon-report:

Table for the engineer
======================

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> table = wx.read_waypoints("pylons_gps.txt")[["name", "easting", "northing"]]
   >>> plans = {"P1": (7, [(0, 0), (8, 0), (8, 8), (0, 8)]), "P2": (5, None)}
   >>> rows = []
   >>> for name, (length, places) in plans.items():
   ...     model = wx.VerticalSounding(n_layers=3, array="wenner").fit(f"{name}.bin")
   ...     ohms = wx.earth_resistance(model, length, places=places)
   ...     rows.append((len(places or [0]), length, round(ohms, 1)))
   >>> table[["rods", "length", "ohms"]] = rows
   >>> table = table.astype({"rods": int})
   >>> table
     name   easting  northing  rods  length  ohms
   0   P1  612240.0  702315.0     4     7.0   6.8
   1   P2  612655.0  702410.0     1     5.0   9.1

Export it for the spreadsheet and for the map of the line:

.. code-block:: pycon

   >>> table.to_csv("earthing.csv", index=False)
   >>> file = wx.export_map(table, "earthing.shp", crs=32630)

.. list-table:: Answer for the report
   :header-rows: 1
   :widths: 14 43 43

   * - Pylon
     - Rods
     - Condition
   * - P1
     - Four rods of 7 m, one at each foot, connected together
     - Each rod goes at least 2 m into the clay. If not, make it longer
   * - P2
     - One rod of 5 m
     - It stops above the rock. If the dry season goes over the limit, add a second rod instead of a longer one
   * - Both
     - Measure the finished earthing with an earth tester
     - Again at the end of the dry season

:ref:`tutorial-quarry-export` explains the other formats for ArcGIS and Geosoft.
