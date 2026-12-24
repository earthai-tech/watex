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

Why it matters
--------------

.. figure:: /images/app/topography_forgotten.png
   :alt: A section with its hill, then the same data on a flat ground.
   :align: center
   :width: 100%
   :figclass: wx-window

   The SSIP example with its hill, 35 m high, then as if the ground were flat.

Without the hill, the top of it seems to be at about 100 ohm.m, instead of 168 ohm.m in the correct section,
and the flat parts on each side are covered with small false spots. The RMS does not show the mistake:
it is even a little smaller, 2.9% instead of 3.0%. So decide from the field, not from the RMS. A slope of
a few degrees changes little. A hill, a valley or a dam needs its elevations.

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

Blocks under the hill
---------------------

The rows of blocks follow the ground surface. For horizontal layers under a hill, they can become horizontal with
depth: see *Rows under a hill* in :ref:`app-line-settings`.

Then invert again
-----------------

The voltages that you measured do not change, but the apparent resistivities do, because the distances
between the electrodes are not the same. SBC removes the old section: press **Invert** again.

For soundings, write the **Elevation** of each one in its settings. The :ref:`section between
soundings <app-section>` uses them.
