.. _app-topography:

Topography
==========

The current follows the ground, not a straight line. If a hill or a valley is forgotten, the section
draws false zones near the surface. Press **Topography** in the toolbar, or ``Open or change`` in the
settings of a line.

.. figure:: /images/app/topography_window.png
   :alt: The table of the elevations, and the ground with its electrodes.
   :align: center
   :width: 90%
   :figclass: wx-window

   The ground of the SSIP example. The blue marks are the electrodes.

Give the elevations
-------------------

Choose one of three ways:

- **Open a file**: CSV, text or Excel. SBC looks for the columns of the distance and of the
  elevation. If it does not find them, choose them in the two lists above the table.
- **Paste**: copy two columns in Excel, then press **Paste** or Ctrl+V.
- **Write** them in the table, with ``Add a row``.

The drawing follows each change. The table does not need one row for each electrode: SBC draws
straight lines between the points. Outside of the points, the ground is taken as flat, and a line of
text under the table says so.

``Flat ground`` removes all the points. If the file of the line has its own topography, SBC uses it
until you give another one.

Distances on the slope or on a map
----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Your distances come from
     - *Distances measured on the slope*
   * - A tape or a cable laid on the ground
     - Tick it
   * - A GPS, a total station or a map
     - Leave it empty

With the box ticked, SBC changes the distances into horizontal ones, for the points and for the
electrodes. On steep ground the difference is large: 100 m on a slope of 20 degrees are only 94 m
on the map.

Then invert again
-----------------

The voltages that you measured do not change, but the apparent resistivities do, because the distances
between the electrodes are not the same. SBC removes the old section: press **Invert** again.

For soundings, write the **Elevation** of each one in its settings. The :ref:`section between
soundings <app-section>` uses them.
