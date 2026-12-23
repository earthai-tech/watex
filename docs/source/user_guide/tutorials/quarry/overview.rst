.. _tutorial-quarry-overview:

Question, files and steps
=========================

A road needs crushed stone. Hard rock shows at the surface in one place, and the geologist wants to know if it continues beside it, under a thin cover. The team measured a map with the gradient array,
three soundings and later five lines that cross, and a colleague already worked on them in Geosoft Oasis montaj. This tutorial starts from all these files. It ends with the zone to open, its area, and files for Geosoft and ArcGIS.

.. figure:: /images/tutorials/quarry/overview.png
   :alt: The five lines beside the outcrop, the ground under the three soundings, and the map with the zone of shallow rock beside the outcrop.
   :align: center
   :width: 100%

   The end of the study. The rock continues to the north-east of the outcrop, under less than 5 m of soft ground inside the orange line.

Files
-----

.. list-table::
   :header-rows: 1
   :widths: 28 42 30

   * - File
     - What it is
     - Function
   * - ``L-80.bin`` to ``L80.bin``
     - Five lines of a gradient array, from a Syscal Pro, AB = 400 m
     - :func:`~watex.read_gradient`
   * - ``quarry.gdb``
     - The same lines in a database of Geosoft, with coordinates
     - :func:`~watex.read_geosoft`
   * - ``quarry.grd``
     - The grid that Geosoft made from them
     - :func:`~watex.read_grid`
   * - ``outcrop.ply``
     - The edge of the outcrop, a polygon of Geosoft
     - :func:`~watex.read_shapes`
   * - ``outcrop_gps.txt``, ``soundings_gps.txt``
     - Points of a Garmin GPS
     - :func:`~watex.read_waypoints`
   * - ``SE1.bin`` to ``SE3.bin``
     - Three Schlumberger soundings of the Syscal
     - :func:`~watex.read_ves`
   * - ``E1.bin`` to ``C2.bin``, ``lines_gps.txt``
     - Five lines of 32 electrodes that cross, dipole-dipole, and their GPS points
     - :class:`~watex.ERT`
   * - ``boreholes.csv``
     - Four short boreholes
     - :meth:`TargetBodies.fit <watex.TargetBodies.fit>`

.. admonition:: Simulated files

   The formats are those of the instruments and of Geosoft, but the site, the values and the coordinates do not exist. Each station of the map is computed over the flat layers that are under it, with
   5 percent of noise. A real map also changes with the ground around the station.

:download:`L-80.bin <data/L-80.bin>`, :download:`L-40.bin <data/L-40.bin>`, :download:`L0.bin <data/L0.bin>`,
:download:`L40.bin <data/L40.bin>`, :download:`L80.bin <data/L80.bin>`,
:download:`quarry.gdb <data/quarry.gdb>`, :download:`quarry.grd <data/quarry.grd>`, :download:`outcrop.ply <data/outcrop.ply>`,
:download:`outcrop_gps.txt <data/outcrop_gps.txt>`, :download:`soundings_gps.txt <data/soundings_gps.txt>`,
:download:`SE1.bin <data/SE1.bin>`, :download:`SE2.bin <data/SE2.bin>`, :download:`SE3.bin <data/SE3.bin>`

The page :doc:`block` has the files of the lines and of the boreholes.

Put them in one folder, and start Python there.

Steps
-----

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Page
     - Result
   * - :doc:`open_files`
     - The database and the instrument give the same values
   * - :doc:`grid`
     - A new grid, which stays inside the measured values
   * - :doc:`soundings`
     - The rock is at 2 m, 10 m and 27 m
   * - :doc:`rock`
     - The zone with less than 5 m of cover, and its area
   * - :doc:`block`
     - The rock in 3D, with its volume and its tonnage
   * - :doc:`export`
     - The files for Geosoft, ArcGIS and QGIS
   * - :doc:`in_sbc`
     - The same files in the application
