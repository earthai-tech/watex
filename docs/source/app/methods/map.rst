.. _app-map:

Map of lines or boreholes
=========================

Open the file of a rectangle gradient survey, and SBC draws all its lines together. ``File > Examples >
Simulated map of eleven lines`` shows one.

.. figure:: /images/app/map_of_lines.png
   :alt: A map of resistivity with eleven lines, the settings and the table of the measurements.
   :align: center
   :width: 100%
   :figclass: wx-window

   A simulated zone with a long conductive band and a body of clay.

1. Choose the **Quantity to show**: the resistivity, then the chargeability if you measured it.
2. Look for a conductive band that crosses several lines. Clay conducts too, but it polarizes more.
3. Put the mouse on the map to read the nearest station below the figure.
4. Untick a bad measurement in the table to leave it out.
5. Press **Make a profile of each line**, and choose the :ref:`station to drill <app-profile>` on them.

The colors between the lines are only drawn: nothing was measured there.

Table of boreholes
------------------

A table with the name and the place of each borehole also becomes a map. It shows the flow, the
depth, the thickness of the weathered ground or the water level.

Coordinates such as ``003° 22' 58''`` are understood. If the table does not say that the longitudes are
west of Greenwich, as in Ivory Coast, tick **Longitudes are west of Greenwich**. Otherwise the map is
reversed.

The names are written on the map up to 15 boreholes. With more, put the mouse on a point to read
its name.

What the file needs
-------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - File
     - Columns
   * - Map of lines
     - Line, station, resistivity; chargeability, voltage, current and coordinates if you have them
   * - Boreholes
     - Name, and longitude and latitude or easting and northing; flow, depths and levels if you have them

If a file with several lines has no voltage and no chargeability, SBC opens each line as a profile. To
see them as a map, use ``File > Open data as > Map of parallel lines``.
