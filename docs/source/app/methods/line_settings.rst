.. _app-line-settings:

Blocks, known zones and limits
==============================

An inversion cuts the ground into blocks, and gives a resistivity to each one. The usual blocks suit most
lines. This window shows them before the calculation, and it is the place to write what you already know
of the ground, for instance from a borehole.

Open it with the button ``Blocks, known zones, limits...`` in the settings of a line, with
``Line > Blocks, known zones and limits`` or with F9. It serves ERT, IP, SIP and SSIP.

.. figure:: /images/app/settings_blocks.png
   :alt: The boxes of the blocks on the left, the blocks and the measurements on the right.
   :align: center
   :width: 100%
   :figclass: wx-window

   The usual blocks of the ERT example. The blue points are the measurements, the marks at the top the electrodes.

The figure follows what you write. If a value is not possible, a line of text under the figure says why, and
**OK** waits. An empty box means the usual value, which is written in gray.

Detail of the blocks
--------------------

Three ready choices are in the settings of the line, without this window:

.. list-table::
   :header-rows: 1
   :widths: 24 30 46

   * - Choice
     - Blocks between two electrodes
     - Use it for
   * - Fast, wide blocks
     - 1
     - A first look, or a very long line
   * - Usual
     - 2
     - The section of the report
   * - Fine, narrow blocks
     - 4
     - A small body near the surface

.. figure:: /images/app/line_speeds.png
   :alt: The same line with wide, usual and narrow blocks.
   :align: center
   :width: 100%
   :figclass: wx-window

   Fast, usual and fine. The RMS is 3.0, 3.0 and 2.9%.

All three find the fracture and the clay at the same places. Narrow blocks draw rounder shapes, but the
data do not see more with them. *Fast* takes about half of the time or less.

.. warning::

   On a noisy line with strong contrasts, *Fast* gives other values. On two lines of the landfill of Chaling, its
   RMS was 9 and 21%, instead of 6 and 15%. Look for the zones with it, then calculate the final section with *Usual*.

.. _app-rock:

Rock found in boreholes
-----------------------

The deepest measurements see little of the rock, so a section often shows it too weak and without a clear limit. If boreholes
on the line entered the rock, open the part *What is known* and press **Rock found in boreholes...**:

.. figure:: /images/app/rock_in_boreholes.png
   :alt: Small window with one row for each borehole: distance, depth of the rock, resistivity.
   :align: center
   :width: 60%
   :figclass: wx-window

   Two boreholes. The resistivity of the rock can stay empty.

1. Write the distance of each borehole along the line, and the depth where it entered the rock.
2. Give the resistivity of the rock if you know it, for instance from an outcrop or a sounding.
3. Choose how far each depth is used on its two sides, or leave the usual distance of 10 electrode spacings.
4. Press **OK**. SBC writes a border at the top of the rock, and a known zone where you gave a resistivity. You can still change
   them in the tables.
5. Invert the line again. The section shows the boreholes down to the rock. *Look of the sections* can hide them.

The depths are from the ground at each borehole. With a topography, SBC follows it.

.. warning::

   The RMS often stays the same with a wrong depth, because the measurements do not decide there. :ref:`guide-ert-rock-depth`
   shows it on a simulated line, and says how to test a depth.

.. _app-known-zones:

Known zones
-----------

The part *What is known* has two tables. The first one holds rectangles of the ground: a resistivity, a
distance *From* and *To*, a depth *Top* and *Bottom* (m), and how well you know the value.

.. figure:: /images/app/settings_known.png
   :alt: The tables of the known zones and of the borders, and both drawn over the blocks.
   :align: center
   :width: 100%
   :figclass: wx-window

   A known zone of 700 ohm.m and a border. The rows of blocks move to the top and the bottom of the zone.

Here is why it matters. In this example, the clay goes from 4 to 15 m, and the rock under it has 700 ohm.m. The
current stays in the clay, so the section draws it too deep. Suppose that a borehole found the rock at 15 m:

.. figure:: /images/app/line_known_zone.png
   :alt: The section without and with the known zone. The clay on the right is thinner in the second one.
   :align: center
   :width: 100%
   :figclass: wx-window

   Without the borehole, the ground from 16 to 24 m under the clay has about 160 ohm.m. With it, about 610.

Both sections explain the data equally well: the RMS is 3.0 and 2.8%. Only the borehole can tell which one is
true.

- **IP**: the chargeability (mV/V) or the phase (mrad, without the minus sign) of the zone. It can stay empty.
- **Error**: 10% is usual. With 1%, the zone hardly changes. With 50%, it is only a hint.
- **Sharp**: tick it if the rock changes at the limits of the zone. Otherwise, the ground around becomes similar to it.
- **From the section**: after an inversion, click with the right button on the section, and choose ``The ground is
  known at...``. SBC writes a zone at this place, with the value of the section. Change it.

For a line with IP, the part *Calculation* also has three settings for the polarization alone: its smoothing, its
lowest and highest value, and its style. :ref:`guide-ip-ore` shows when an ore body needs them.

.. important::

   Write only what you measured or saw. A zone that you only suppose comes back in the section, and looks
   as if the data had found it. The sheet *Method* of the :ref:`Excel export <app-results>` names each known zone, for
   the reader of the report.

Borders
-------

The second table holds lines where the ground can change suddenly: a fault, the top of the rock, the side of an
old quarry. Write two points or more for each border, with the same number in the first column. The
inversion does not smooth across it. It does not have to find a change there either: if the data see none, the
border has no effect.

Rows under a hill
-----------------

The calculation always follows the true ground surface. This setting only says how the deep rows of blocks go:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Choice
     - When
   * - Parallel to the ground surface
     - The usual one. Weathering follows the surface
   * - Horizontal with depth
     - Horizontal layers under a hill that erosion made
   * - Parallel to the general slope
     - A long slope with small bumps

In our tests on simulated hills, the three gave almost the same section. The *Flatness* had more effect.

Limits and smoothing
--------------------

The part *Calculation* has the settings that need the most care:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Setting
     - Use
   * - Smoothing
     - 2 for a simpler section, 0.5 for more details and more false zones
   * - Smoothing with depth
     - 1.05 to 1.1 if false zones appear at the bottom
   * - First resistivity
     - Invert twice, with a low and a high value. The zones that change are not known
   * - Stop at this RMS
     - Stop early on data that you do not trust
   * - Limits of the resistivity
     - ``10 5000`` for example, when the section goes to values that no rock of the place has

Keep the settings
-----------------

- ``Save settings...`` writes a small file. ``Open settings...`` reads it for another project.
- ``Use them for the other lines too`` gives the same blocks to all the lines of the project, to compare them. The known
  zones and the borders stay with their own line.
- ``Usual settings`` empties all the boxes.

The project keeps them for each line, and the button in the settings says how many are changed. In Python, the
same file goes in ``wx.ERT(settings="settings.json")``: see :ref:`guide-ert-blocks`.
