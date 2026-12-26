.. _app-ore-grade:

Ore: tonnes and grade
=====================

SBC estimates the tonnes, the mean grade and the metal of an ore body from several IP lines and the assays of the boreholes. Each one is
a **range**, never one number. It also says **where to drill next**.

.. figure:: /images/app/ore_grade_window.png
   :alt: SBC with the map of an ore, its settings, and the table of the tonnes.
   :align: center
   :width: 100%
   :figclass: wx-window

   The simulated ore of the examples. The dots are the samples of the boreholes, and the red lines are the next boreholes, in their order.

Without assays, use :ref:`app-bodies` first: IP shows where the ground is polarized, but not how rich it is.

.. warning::

   This is an estimate to plan the exploration. It is not a *mineral resource* and not an *ore reserve*. Only a competent person can
   use these words, and a reserve also needs a mining and economic study.

Steps
-----

#. Open the lines and press **Invert all** (F6). They need the chargeability or the phase. Three lines or more are better.
#. Press **Ore**, and read the places of the lines. If you use **Invert in 3D** there, SBC takes its block.
#. Press **Read the collars**, then **Read the assays**.
#. Write the density of the ore, and the cut-off grade.
#. Press **Estimate the ore** (F5).
#. Move the slider of the cut-off grade. The figure and the tonnes follow at once.

``File > Examples > Simulated ore with boreholes`` has all of this, to try it now.

What you prepare
----------------

.. list-table::
   :header-rows: 1
   :widths: 22 48 30

   * - File
     - Columns
     - Needed
   * - Places of the lines
     - ``line``, ``easting``, ``northing``, and ``elevation``
     - Yes
   * - Collars
     - ``hole``, ``easting``, ``northing``. Then ``azimuth``, ``dip`` and ``length``
     - Yes. Without ``dip``, a borehole is vertical
   * - Assays
     - ``hole``, ``from``, ``to``, and one column for each metal. ``density`` can follow
     - Yes, with the poor samples and the boreholes without ore
   * - Directions
     - ``hole``, ``depth``, ``azimuth``, ``dip``
     - No. For the boreholes that bend

All the files use the same coordinates in metres, such as UTM. SBC stops if two samples overlap or if a borehole has no collar, and says
which one.

Read the tonnes
---------------

The tab **Interpretation** gives three lines. In the example, for a cut-off grade of 0.3% of copper:

- 95 chances in 100 to have **at least 890,000 t**. This is the careful value;
- the middle, 1,500,000 t;
- 5 chances in 100 to have at least 2,800,000 t. Do not promise this one.

The truth of this simulated ore is 1,550,000 t. The mean grade and the metal have their own ranges. Do not multiply the tonnes of a row by its
grade: the largest ore is often the poorest.

.. figure:: /images/app/ore_grade_curve.png
   :alt: The tonnes fall and the mean grade rises when the cut-off grade rises.
   :align: center
   :width: 90%

   *Ore: tonnes and cut-off grade*. A high cut-off gives less ore, but a richer one.

Look at the test first
----------------------

SBC hides each borehole and finds its grade from the others. The table says if it was *inside* or *outside* of the range. If several are outside, do
not use the tonnes: there can be two kinds of ore, or a fault between them.

The notes under the tables say what else to check. The most important one is *the strongest polarization has no borehole near it*: the
tonnes can then be far too low.

The body in 3D
--------------

.. figure:: /images/app/ore_grade_body.png
   :alt: The cells of ore under the lines, colored by their grade, with the boreholes.
   :align: center
   :width: 90%

   The cells with one chance in two or more to be ore. Drag to turn them.

Where to drill next
-------------------

Each new borehole crosses the most metal that no borehole has reached yet, at a right angle to a long body. The table gives the
coordinates, the azimuth, the dip, the length, the chance to meet ore and the metres to expect. Also drill one or two boreholes at the edges, to
know where the ore stops. Then add them to the two tables and estimate again.

Settings
--------

.. sbc-settings:: Ore

What SBC does not do
--------------------

- It counts only the ground that the lines reach. Ore that goes deeper is not in the tonnes.
- With graphite or clay the range can be a little too narrow: :ref:`guide-ore` has the tests, on 100 simulated deposits.
- No real deposit has been compared yet.
- It does not count the losses of the mine and of the plant, or the price of the metal.

``File > Export results`` writes the places to drill (``.csv``), all the tables and settings in one Excel file, or the cells with their grade and
their chance of ore (``.vtk``) for ParaView and the programs of mine planning.
