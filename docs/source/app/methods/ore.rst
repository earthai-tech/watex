.. _app-ore:

Mineral exploration
===================

SBC goes from the files of several IP lines to the first borehole, without any code. This page gives the way, and what to check
at each step. The tutorial :ref:`tutorial-ore` has nine lines to download, to do the same.

.. list-table::
   :header-rows: 1
   :widths: 6 44 50

   * - Step
     - What to do
     - What you get
   * - 1
     - Clean and invert each line: :ref:`app-ip`
     - The sections, and the lines that need a check
   * - 2
     - Look at *Kinds of ground, for ore*
     - Where the ground is polarized, conductive, or both
   * - 3
     - Press **3D**, then **Invert in 3D**: :ref:`app-fence`
     - One block of the ground, from all the lines
   * - 4
     - Write the limits, and press **Find the bodies**: :ref:`app-bodies`
     - The volume, the tonnage and a borehole for each body
   * - 5
     - Drill, send the core to the laboratory, and press **Ore**: :ref:`app-ore-grade`
     - The tonnes, the grade and the next boreholes

Lines to measure
----------------

- Parallel lines, across the direction of the ore, and not more than about 4 times the distance between the electrodes apart.
- Longer than the zone, on both sides. At the ends of the lines nothing is known at depth, and false bodies appear there.
- All of them with IP. If one line has no IP, SBC inverts only the resistivity of the block.
- The coordinates of both ends of each line, and the elevations if the ground is not flat.

Limits to begin with
--------------------

**Middle of the block** gives the usual values of the ground. Then:

.. list-table::
   :header-rows: 1
   :widths: 28 36 36

   * - Target
     - Chargeability
     - Resistivity
   * - Disseminated ore, with scattered grains
     - Over about 3 times the middle
     - Over a value that leaves out the graphite
   * - Massive ore
     - Over about 3 times the middle, but it can look weak
     - Under a quarter of the middle

These are only first values. The boreholes give the true ones.

Read the tonnage with care
--------------------------

.. figure:: /images/tutorials/ore/sbc_bodies.png
   :alt: SBC with an ore body and its inclined borehole, a false body beside it, and their table below.
   :align: center
   :width: 100%
   :figclass: wx-window

   Body 1 is the ore. Body 2 is measured for 1% only, and does not exist.

The tonnage is the volume times the density, for the **rock** inside of the limits. It is not a tonnage of metal: only the cores give the grade. The volume
depends on your choices more than on the ground. In the tutorial, the true ore has 710,000 m³ down to 100 m, and the block gives:

.. list-table::
   :header-rows: 1
   :widths: 46 27 27

   * - Choice
     - Volume
     - Part that is really ore
   * - Smooth, over 20 mV/V
     - 850,000 m³
     - 51%
   * - Smooth, over 25 mV/V
     - 470,000 m³
     - 67%
   * - Smooth, over 40 mV/V
     - 130,000 m³
     - 92%

With blocky limits and 25 mV/V, SBC gives 1,300,000 m³. So write an interval in the report, and never one number.

.. important::

   Do these three checks before you propose a borehole:

   - ``Measured`` is over 50%. Under it, the body is mostly a guess.
   - The body stays with *Smooth* and with *Blocky*, and with a limit a little higher.
   - Nothing else explains it: graphite, pyrite without value, clay, a pipe or a fence are polarized too.

Give the boreholes to the driller
---------------------------------

``File > Export results`` writes the boreholes as a table (``.csv``): the place and the elevation of the top, the azimuth from the north, the dip
from the horizontal, the length, and the depths along the borehole where it should enter and leave the body. The Excel file also has the bodies
and the notes. An inclined borehole begins at the side to which the body goes down, and crosses it from there.

After the first borehole, compare the depth where it met the ore with *Enters the body*. Then change the limits until the block agrees. With
three boreholes or more, :class:`~watex.TargetBodies` finds the best limit of the resistivity for you, in Python.

What SBC does not do
--------------------

- It gives no grade and no reserve. These need cores, and a person who is qualified to sign them.
- It has no magnetic, gravity or electromagnetic data. Compare with them when you have them: magnetite and pyrrhotite are magnetic, graphite is not.
