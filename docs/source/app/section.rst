.. _app-section:

Section between soundings
=========================

Does the rock go up or down along the village? Put the soundings side by side to see it.

1. Invert the soundings, one by one or all together with F6.
2. Give each one its **Position on the line** in its settings, and its **Elevation** if the ground is
   not flat.
3. Press **Section**. To take only some soundings, select them first in the :ref:`project panel
   <app-project-panel>` with Ctrl.

.. figure:: /images/app/section_between_soundings.png
   :alt: The apparent resistivity between four soundings, above their layers.
   :align: center
   :width: 100%
   :figclass: wx-window

   The four soundings of Boundiali.

The section above shows what was **measured**: the apparent resistivity, with AB/2 going down. The
black points are the measurements, and the colors between them are only drawn. The section
below shows the **layers** of each sounding, with their resistivity. The two scales of colors are
different.

Here the conductive layer is under all the soundings, and the rock is between 30 m (SE4) and
46 m (SE1), when each sounding has three layers. Give all of them the same number of layers before you
compare them.

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - What you give
     - What SBC draws
   * - No position
     - Equal distances. The title says *positions not given*
   * - All the positions
     - The true distances
   * - All the elevations too
     - The layers at their true height

Tick or untick a sounding in the settings to put it in the section or to take it out. If you change
the layers of a sounding, the section follows.

.. note::

   Nothing is measured between two soundings. SBC draws each layer up to the middle of the distance,
   and does not join them. If the ground can change between two points, make a :ref:`line of
   electrodes <app-ert>`.
