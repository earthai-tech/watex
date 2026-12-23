.. _app-fence:

Lines in 3D
===========

With several ERT or IP lines, SBC puts the sections at their places on the map, and you turn them with the mouse. ``File > Examples >
Simulated ERT lines that cross`` shows four lines over a buried channel.

.. figure:: /images/app/lines_in_3d.png
   :alt: Four sections that cross, standing in 3D, with the settings on the right.
   :align: center
   :width: 100%
   :figclass: wx-window

   The channel is the blue part. It goes from the south-west to the north-east.

1. Open the lines and invert them. **Invert all** (F6) does it for all of them.
2. Press **3D**. To take only some lines, select them first in the :ref:`project panel <app-project-panel>` with Ctrl.
3. Give the places of the lines, as explained below. Until then, SBC puts them side by side and says so in red.
4. **Drag the figure to turn it**, and use the wheel to enlarge it. The bar at the bottom reads the value under the mouse.

Places of the lines
-------------------

Write the coordinates in the table **Measurements**, in metres: one row for the first electrode of a line and one for the last. If the line turns, add a row. You can also press
**Read the places of the lines**:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - File
     - What it needs
   * - A table (``.csv``, ``.txt``, ``.xlsx``)
     - The columns ``line``, ``easting`` and ``northing``, in the order of the electrodes
   * - Points of a Garmin GPS (``.txt``)
     - The name of each point starts with the name of the line, such as ``L1 start`` and ``L1 end``

If a line is drawn the wrong way round, change the order of its points.

Maps at some depths
-------------------

In the settings, change **Figure** to *Maps at some depths*, and write the depths, such as ``4 8 12``.

.. figure:: /images/app/maps_in_3d.png
   :alt: Three maps one over the other, with the channel in blue.
   :align: center
   :width: 100%
   :figclass: wx-window

   The channel at three depths.

The colors between the lines are calculated, not measured. With only two lines far from each other, do not use them.

Settings of the figure
----------------------

.. sbc-settings:: Lines in 3D

Figure to send
--------------

``File > Save the figure`` gives a picture, a PDF, or a **web page that turns**. The web page is one file. The person who receives it opens it in a browser, on a computer or a phone, and turns it without
SBC and without internet.

Before you use the figure
-------------------------

- Where two lines cross, their colors must agree. If they do not, check the coordinates and the direction of the lines first.
- Each line is inverted alone. A body beside a line can appear under it.
- The figure does not show a bad line. Look at the misfit of each one before.

With Python, :ref:`guide-view3d` also draws faults and roads, and :ref:`tutorial-landslide` is a study with real lines.
