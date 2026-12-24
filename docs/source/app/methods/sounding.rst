.. _app-sounding:

Soundings (VES)
===============

How deep is the rock under this point? A sounding answers with a few layers, each with a resistivity
and a thickness. The curve that you measured is on the left, and the layers are on the right.

1. Open the sounding
--------------------

Open a table with AB/2 and the apparent resistivity, and MN/2 if you have it. A file can hold several
soundings, with a column for their names. ``File > New sounding`` opens an empty table.

.. figure:: /images/app/sounding_measured.png
   :alt: The measured curve of a sounding, without layers yet.
   :align: center
   :width: 80%
   :figclass: wx-window

   Boundiali SE1 before the inversion.

Look at the curve before anything else. It goes down, then up: a conductive layer lies between two
that are more resistive, so three layers are the least that you need. A point far from the curve is
often a reading error.

2. Choose the settings
----------------------

- **Array**: Schlumberger or Wenner.
- **Layers**: from 1 to 8. Begin with the number that the shape of the curve suggests.
- **Error of the data**: 5% is usual.

``Position`` and ``Elevation`` are only for a :ref:`section between soundings <app-section>`.

3. Invert
---------

Press **Invert**, or F6 for all the soundings of the project.

.. figure:: /images/app/sounding_and_layers.png
   :alt: The calculated curve on the measurements, and the three layers.
   :align: center
   :width: 100%
   :figclass: wx-window

   Three layers explain Boundiali SE1 with an RMS of 2.9%.

The orange curve must pass through the points. Here it does, and the rock begins at 46.5 m, under a
conductive layer of 34 ohm.m. The curve can be in several parts, one for each MN: a small
step between them is normal, and the inversion takes it into account.

If the curve misses several points in the same way, add a layer. If it already passes through all
of them, one more layer adds nothing that you can trust.

Number of layers
----------------

This choice can move the rock more than anything else. Here is the same sounding with 2, 3 and 4
layers:

.. figure:: /images/app/sounding_two_to_four_layers.png
   :alt: The curve and the layers of a sounding with two, three and four layers.
   :align: center
   :width: 80%
   :figclass: wx-window

   Boundiali SE1 with 2, 3 and 4 layers.

.. list-table::
   :header-rows: 1
   :widths: 14 14 22 50

   * - Layers
     - RMS
     - Top of the rock
     - What SBC says
   * - 2
     - 11.9%
     - Not found
     - The model misses the data: try 3 layers
   * - 3
     - 2.9%
     - 46.5 m
     - Nothing: all the numbers are known well enough
   * - 4
     - 2.1%
     - 31.7 m
     - The thickness of layers 2 and 3 is uncertain by more than a factor 2

Two layers are refused by the data. Three and four both explain them better than the usual error of 5%,
but they do not give the same depth: 46 m or 32 m. The simplest one is the best first answer,
not a proof. If this depth decides the budget, ask a borehole nearby, or a :ref:`line of electrodes
<app-ert>`, whether a more conductive layer lies above the rock.

What the layers can be
----------------------

The tab **Interpretation**, under the figure, gives a name to each layer from its resistivity. It also says how deep the rock is, with its
95% interval, and how well the ground above it protects the water. Tick **Column of the ground** in the settings to draw the names beside the layers.

.. figure:: /images/app/sounding_interpretation.png
   :alt: A sounding with its layers, the column of its ground and the tab Interpretation.
   :align: center
   :width: 100%
   :figclass: wx-window

   Boundiali SE1: 45 m of clay, then the rock, between 38 and 56 m.

The names change as soon as you move a layer. Layers changed by hand have no interval, so invert again before you write one in a report.

.. warning::

   One resistivity can be several grounds, which the column *Can also be* lists. The limits are for hard rock, and come from south-western
   Nigeria: a borehole nearby must confirm them. :ref:`guide-sounding-interpretation` gives the limits, and your own ones in Python.

4. Check before you drill
-------------------------

- Compare with one layer more, as above.
- The 95% intervals in the :ref:`table of the layers <app-layers>` say how well each number is known, for
  this number of layers.
- **Equivalent** shows other layers that explain the same curve.
- The tab **Interpretation** says how deep the rock can be, at least and at most.

A sounding supposes flat layers under the whole length of AB. Near a fault or a slope, prefer a
:ref:`line of electrodes <app-ert>`. The chapter :ref:`guide-sounding` explains the method and does the
same in Python.
