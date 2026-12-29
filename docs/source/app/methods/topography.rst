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

.. _app-water:

Water over the electrodes
-------------------------

Electrodes can lie on the bottom of a river, a lake or the sea. The current then also goes through the
water. Open the line, then use ``Line > Water over the electrodes``, or ``Open or change`` in the
settings.

.. figure:: /images/app/water_window.png
   :alt: The resistivity and the level of the water, and the lake with its electrodes.
   :align: center
   :width: 90%
   :figclass: wx-window

   A line of 48 electrodes across the Feldungel lake, in Germany. The data come with pyGIMLi (CC BY 4.0).

1. Give the topography first. Here it is the **bottom**, where the electrodes are.
2. Tick ``The electrodes lie on the bottom``.
3. Write the **resistivity of the water**. Measure it at the place: 10,000 divided by the conductivity in
   µS/cm gives ohm.m.
4. Write the **elevation of its surface**, in the same system as the topography. Over a flat bottom, you
   can write the depth of the water instead.
5. Press **Invert**.

Electrodes that are higher than the surface are on dry ground, as on the two sides of a river. The ends of
the water can stay empty. Write them if some low ground is dry, for instance behind a dyke.

.. figure:: /images/app/water_section.png
   :alt: The section under the lake, with the water in light blue.
   :align: center
   :width: 100%
   :figclass: wx-window

   The section of this lake in SBC.

With the usual settings, the first metre of this bottom has 36 ohm.m. If the water is forgotten, it has 13,
and the RMS is as good: 2.8% instead of 2.9%. A wrong resistivity of the water does not show in the RMS
either, so measure it.

A RES2DINV file can already have the water. SBC then uses it, and you can change it or take it away.

.. note::

   This is not for electrodes that float on the water, for the recordings of SSIP, or for the inversion of
   several lines together in 3D. An SBC before 0.45 does not open a project where a line has water.

For soundings, write the **Elevation** of each one in its settings. The :ref:`section between
soundings <app-section>` uses them.
