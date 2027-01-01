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

What to show
------------

``Show``, in the settings, has five maps of the same measurements. Each one answers another question:

.. list-table::
   :header-rows: 1
   :widths: 28 40 32

   * - Show
     - What you see
     - What it does not say
   * - Colors
     - Where the ground is conductive
     - What is between two lines
   * - Colors and isolines
     - The same, with lines of equal value to read a number, as on an iso-resistivity map
     - What is between two lines
   * - Profiles at their places
     - The measurements themselves. The blue parts are under the usual value
     - Weak lows are hard to see
   * - Shapes of the anomalies
     - The letter of each anomaly, from ``V`` to ``M``, and what continues from line to line
     - How conductive the zone is
   * - Types of the anomalies
     - The same with ``EC``, ``NC``, ``CP`` and ``CB2P``
     - How conductive the zone is

.. figure:: /images/app/map_of_lines_kinds.png
   :alt: The same eight lines with isolines, as curves at their places, and with the types of the anomalies.
   :align: center
   :width: 100%
   :figclass: wx-window

   One survey, with the isolines, the profiles and the types.

For the profiles, ``Usual value of the profiles`` compares each line with the whole site, or with itself. The second choice shows the
lows of a line that is resistive everywhere.

.. _app-map-shapes:

Shapes that continue
--------------------

One profile gives one letter, and the noise can change it. The same letter on eight lines is hard to doubt. ``File > Examples >
Simulated profiles over a contact`` shows it:

.. figure:: /images/app/map_of_shapes.png
   :alt: A map with a row of C letters and a row of U letters over eight lines, and the tables under it.
   :align: center
   :width: 100%
   :figclass: wx-window

   A contact between two rocks, and a wide zone. The ``V`` is a pocket of clay: it is on one line only, so its letter is white.

1. Choose *Shapes of the anomalies*. SBC reads every line and joins the letters that follow each other.
2. Look for full letters over many lines. A white letter is alone, and a dashed line can come from chance only.
3. Open the tab **Interpretation**: it has the shapes that continue, their lines, their width, the part that chance can explain, and what
   each family can mean.
4. Put the mouse on a station to read its shape and its type below the figure.
5. Check the place with a :ref:`sounding <app-sounding>` or a :ref:`line of electrodes <app-ert>`.

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Family
     - Shapes
     - When it continues over many lines
   * - Narrow low
     - ``V``, ``W``
     - A fracture zone, and its direction
   * - Wide low
     - ``U``, ``H``
     - A thick weathering, a wide broken zone, or a valley with clay
   * - Contact
     - ``C``, ``K``
     - The limit between two rocks. The colors do not show it well, because it has no low to follow
   * - Broken high
     - ``M``
     - A resistive body, broken in its middle
   * - End of line
     - any
     - Unknown, because the line stops too near: measure a longer one

.. warning::

   A shape says how the ground changes, and not what fills it. It is not a proof of water. On simulated sites, the shapes found the wide
   zones and the contacts, but only 2 of 10 thin fractures under 15 m of weathered ground: for these, use a line of electrodes. The
   :ref:`tests are in the guide of WATex <guide-profiling-several-lines>`.

It needs three parallel lines or more, with five stations on each. If your lines turn by more than 30 degrees from each other, SBC says it,
and the profiles at their places still work.

.. _app-map-profiles:

Profiles from several files
---------------------------

Each of your ERP lines is in its own file:

1. Open them all together, with ``File > Open data``.
2. To use only some of them, select these in the panel *Project* with ``Ctrl``.
3. Press ``Section > Map of the profiles``. It is also ``ERP map`` in the tools of the :ref:`kind of work <app-works>` *VES, ERP*.
4. If the profiles have coordinates, or are placed on the :ref:`map of the project <app-space>`, the new map opens at once. If not, SBC asks
   how far each one is from the first:

.. figure:: /images/app/profile_distances.png
   :alt: A window with three profiles and the distance of each one, 0, 50 and 100 m.
   :align: center
   :width: 60%

   Write one distance for all of them, or change them in the table.

Without coordinates, the profiles must be parallel, with their station 0 on the same side. With coordinates, a line that was walked the other
way is turned by itself. The map is a copy: a profile that you change later does not change it.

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
see them as a map, use ``Section > Map of the profiles``, or ``File > Open data as > Map of parallel lines``.

.. sbc-settings:: Maps
