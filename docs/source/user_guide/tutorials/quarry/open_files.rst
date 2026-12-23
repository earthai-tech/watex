.. _tutorial-quarry-files:

Files of Geosoft and of the instrument
======================================

Database
--------

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> table = wx.read_geosoft("quarry.gdb")
   >>> table.head(3)
      line  Station         x         y      z      Rho
   0 -80.0    -95.0  519954.0  639885.0  220.0  1242.22
   1 -80.0    -85.0  519963.0  639889.0  219.0  1266.31
   2 -80.0    -75.0  519971.0  639894.0  218.0  1035.90
   >>> table.attrs["log"]
   ['This is a database of Geosoft.', '5 lines were read.']

Each line of the database gives its name to the column ``line``: ``L-80`` becomes -80. You rarely need this step alone, because :func:`~watex.read_gradient` opens the database too. It finds the usual names
of the columns:

.. code-block:: pycon

   >>> survey = wx.read_gradient("quarry.gdb")
   >>> survey.head(3)
      line  station  resistivity   easting  northing
   0 -80.0    -95.0      1242.22  519954.0  639885.0
   1 -80.0    -85.0      1266.31  519963.0  639889.0
   2 -80.0    -75.0      1035.90  519971.0  639894.0
   >>> print("\n".join(survey.attrs["log"]))
   This is a database of Geosoft.
   5 lines were read.
   Column 'Station' was read as 'station'.
   Column 'Rho' was read as 'resistivity'.
   Column 'x' was read as 'easting'.
   Column 'y' was read as 'northing'.

.. admonition:: If a database does not open

   Geosoft does not publish the format of its databases. WATex reads those of Oasis montaj 7, and refuses a layout that it does not know. In that case, export the database from Oasis montaj as
   Geosoft XYZ. :func:`~watex.read_geosoft` and :func:`~watex.read_gradient` open the ``.xyz`` file in the same way.

Check with the instrument
-------------------------

A database passes through many hands. The memory of the instrument does not. Compare them once:

.. code-block:: pycon

   >>> files = [f"L{y}.bin" for y in (-80, -40, 0, 40, 80)]
   >>> field = wx.read_gradient(files)
   >>> both = survey.merge(field, on=["line", "station"], suffixes=("", "_field"))
   >>> len(both)
   100
   >>> float((both["resistivity"] / both["resistivity_field"] - 1).abs().max()) < 0.001
   True

All the 100 stations agree. The database adds the coordinates, so the next pages use it.

Outcrop
-------

The edge of the rock is a polygon of Geosoft, made from the points of the GPS:

.. code-block:: pycon

   >>> outcrop = wx.read_shapes("outcrop.ply")
   >>> outcrop.head(3)
      shape  part   easting  northing
   0      1     0  519891.5  639974.0
   1      1     0  519883.8  639997.1
   2      1     0  519856.0  639998.2
   >>> points = wx.read_waypoints("outcrop_gps.txt")
   >>> len(points)
   10

.. figure:: /images/tutorials/quarry/survey.png
   :alt: Map of the five lines, the three soundings and the outcrop at their south-west.
   :align: center
   :width: 85%

   The five lines start beside the outcrop and go to the north-east.

Maps of Geosoft and ArcGIS
--------------------------

A ``.map`` of Oasis montaj or an ``.mxd`` of ArcMap is a drawing. WATex cannot draw it again, but the file names the databases and the grids that it shows. When somebody sends you such a map,
ask which files it needs:

.. code-block:: python

   wx.read_map_links("my_map.map")

The column ``found`` is empty for a file that is not beside the map: ask for it.
