.. _tutorial-quarry-export:

Export to Geosoft, ArcGIS and QGIS
==================================

The end of the name chooses the format.

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> survey = wx.read_gradient("quarry.gdb")
   >>> grid = wx.make_grid(survey, crs=32630)
   >>> zone = grid.outline(2750)

For Geosoft Oasis montaj
------------------------

.. code-block:: pycon

   >>> file = wx.export_map(survey, "result.xyz")
   >>> file = grid.save("result.grd")
   >>> file = wx.export_map(zone, "zone.ply")
   >>> print(open("result.xyz").read()[:97])
   / easting northing station resistivity
   Line -80
   519954 639885 -95 1242.22
   519963 639889 -85 1266.

- ``result.xyz`` holds the lines. Import it as *Geosoft XYZ* in a new database.
- ``result.grd`` is a grid. Choose its coordinate system in Oasis montaj, because Geosoft keeps it in another file.
- ``zone.ply`` is a polygon, to cut a grid or to compute a volume.

For ArcGIS and QGIS
-------------------

.. code-block:: pycon

   >>> file = wx.export_map(survey, "stations.shp", crs=32630)
   >>> file = wx.export_map(survey, "lines.shp", shape="lines", crs=32630)
   >>> file = wx.export_map(zone, "zone.shp", shape="polygon", crs=32630)
   >>> file = grid.save("grid.asc")

Add these files to the map with *Add Data*. A shapefile is several files with the same name: send them together. The ``.prj`` file holds the coordinate system, so the layers fall at their place. For a web map,
write ``zone.geojson``.

Read the files again before you send them:

.. code-block:: pycon

   >>> again = wx.read_shapes("zone.shp")
   >>> len(again) == len(zone)
   True
   >>> wx.read_grid("result.grd", name="resistivity")
   MapGrid(resistivity, 25 rows, 27 columns, step 10 m)

What goes where
---------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 13 52

   * - Format
     - Read
     - Write
     - Function
   * - Geosoft ``.gdb``
     - Yes
     - No
     - :func:`~watex.read_geosoft`. Write an ``.xyz`` for Oasis montaj
   * - Geosoft ``.xyz``
     - Yes
     - Yes
     - :func:`~watex.read_geosoft`, :func:`~watex.export_map`
   * - Geosoft ``.grd``
     - Yes
     - Yes
     - :func:`~watex.read_grid`, :meth:`MapGrid.save <watex.MapGrid.save>`
   * - Geosoft ``.ply``
     - Yes
     - Yes
     - :func:`~watex.read_shapes`, :func:`~watex.export_map`
   * - Geosoft ``.map``, ArcGIS ``.mxd``
     - Names of the files
     - No
     - :func:`~watex.read_map_links`. Add the exported files to a map there
   * - ArcGIS ``.shp``, ``.geojson``
     - Yes
     - Yes
     - :func:`~watex.read_shapes`, :func:`~watex.export_map`
   * - ArcGIS ``.asc``
     - Yes
     - Yes
     - :func:`~watex.read_grid`, :meth:`MapGrid.save <watex.MapGrid.save>`
   * - Surfer ``.grd``
     - Yes
     - Yes
     - The same, with ``format="surfer"`` to write
