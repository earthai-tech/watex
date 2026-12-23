.. _tutorial-quarry-grid:

Grid of the map
===============

Grid of Geosoft
---------------

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> survey = wx.read_gradient("quarry.gdb")
   >>> old = wx.read_grid("quarry.grd", name="resistivity")
   >>> old
   MapGrid(resistivity, 25 rows, 27 columns, step 10 m)
   >>> survey["resistivity"].agg(["min", "max"]).round().tolist()
   [722.0, 5343.0]
   >>> old.to_frame()["resistivity"].agg(["min", "max"]).round().tolist()
   [720.0, 5167.0]

Compare the limits of a grid with those of the measurements. A smooth surface can go above the highest station and below the lowest one. When the resistivity changes by a large factor, a grid made without
the logarithm can even give values below zero, which no rock has. If you see negative numbers in the color bar of a resistivity map, make the grid again.

New grid
--------

:func:`~watex.make_grid` works with the logarithm of the resistivity, so its values are always above zero:

.. code-block:: pycon

   >>> grid = wx.make_grid(survey, crs=32630)
   >>> grid
   MapGrid(resistivity, 25 rows, 27 columns, step 10 m)
   >>> grid.to_frame()["resistivity"].agg(["min", "max"]).round().tolist()
   [743.0, 5105.0]

``crs`` is the EPSG code of the coordinates: 32630 is UTM zone 30 North. It is written in the files for ArcGIS.

.. figure:: /images/tutorials/quarry/grids.png
   :alt: The grid of Geosoft and the grid of WATex, both with high resistivity in the south-west.
   :align: center
   :width: 100%

   Both grids show the same high. They differ between the lines, where nobody measured.

The high touches the outcrop and continues to the north-east. This is what rock under a thin cover does. But the map alone does not give the thickness of this cover. The soundings do.
