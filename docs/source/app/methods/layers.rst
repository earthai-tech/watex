.. _app-layers:

Layer editor
============

What if the rock were at 30 m, as a borehole nearby says? Change the layers yourself, and the
curve answers at once: it still explains the measurements, or it does not.

Table of the layers
-------------------

.. figure:: /images/app/layers_table.png
   :alt: The resistivity, thickness and depth of three layers, with their intervals.
   :align: center
   :width: 60%
   :figclass: wx-window

   The layers of Boundiali SE1, at the bottom of the settings.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Column
     - What it holds
   * - Resistivity
     - In ohm.m. Click to change it
   * - Thickness
     - In metres. The last layer has none, because it goes down without end
   * - Depth
     - The bottom of the layer. A change of it changes the thickness
   * - Resistivity, 95% and Thickness, 95%
     - The interval that the inversion found. It disappears after a change by hand, because it is not
       true any more

In this table, the resistivity of the rock goes from 39 to 35 100 ohm.m: the sounding sees that it
is resistive, and not how much.

With the mouse
--------------

On the figure of the layers:

- drag a **vertical** side to change a resistivity;
- drag a **horizontal** side to change a depth;
- click with the **right button** to split or delete the layer under the mouse.

The mouse changes its shape when it can take a side. The curve and the RMS follow while you drag.

.. figure:: /images/app/sounding_changed_by_hand.png
   :alt: The calculated curve leaves the measurements when the rock is put at 30 m.
   :align: center
   :width: 80%
   :figclass: wx-window

   The rock put at 30 m instead of 46.5 m. The curve leaves the points from AB/2 = 30 m, and the RMS goes from 2.9 to 22%.

So the measurements do not accept this rock at 30 m, if the layer above keeps its 34 ohm.m. Press
**Undo** to go back, or **Invert** to let SBC find the layers again.

``Model > Layers to edit by hand`` gives simple layers without an inversion, to look for the solution
yourself from the start.

Equivalent layers
-----------------

Several grounds can give the same curve. After an inversion, press **Equivalent** to see up to 30 of
them.

.. figure:: /images/app/sounding_equivalent_layers.png
   :alt: Dashed green lines show thirty other models of the same sounding.
   :align: center
   :width: 80%
   :figclass: wx-window

   Other layers for Boundiali SE1, in green, with almost the same RMS.

With three layers, all of them put the rock between 44 and 51 m. Its resistivity goes from about 700
to 10 000 ohm.m, so it is not known. When the green lines are far from each other at the depth
that matters to you, only another measurement can choose: a longer AB, or a borehole.

.. important::

   The equivalent layers all have the same number of layers. With four layers instead of three, the
   rock of this sounding rises to 32 m: see :ref:`app-sounding`.
