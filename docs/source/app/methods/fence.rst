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

Parallel sections, well spaced
------------------------------

When lines are close, the section in front hides the others. In the settings, **Sections side by side** places them for the figure:

.. figure:: /images/app/spaced_in_3d.png
   :alt: Five parallel sections one behind the other in a box with axes and a scale bar.
   :align: center
   :width: 100%
   :figclass: wx-window

   Five parallel lines with the automatic distance and the box.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Setting
     - What you choose
   * - **Distance between sections**
     - The true one, an automatic one that hides no section, or your own in metres
   * - **Alignment**
     - The lines at their places, or their starts, middles or ends side by side
   * - **Down to**
     - The depth where the sections stop
   * - **Ruler or box**
     - A ruler of the heights, a box with coordinates and a scale bar, or nothing
   * - **Topography**
     - Follow the ground, or start all the lines at 0
   * - **Distances on the lines**
     - Show or hide the distances from the first electrode

If the drawn distance is not the true one, SBC writes both under the figure.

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

Surface, sections and volume
----------------------------

In the settings, change **Figure** to *Surface, sections and volume*. The ground is on top, the sections stand under it at their places, and the volume between the lines is at the bottom.

.. figure:: /images/app/site_in_3d.png
   :alt: Ground surface with contours, four sections under it, and the volume with an open corner.
   :align: center
   :width: 100%
   :figclass: wx-window

   Lines that cross, with the ground over them.

- To see the hills, add the column ``elevation`` to the table of the places, for all the points.
- The front corner of the volume is open. When you turn the figure, the corner in front opens.
- After **Invert in 3D**, the sections and the volume come from that inversion.

Block of the ground, inverted in 3D
-----------------------------------

With lines close to each other, SBC can invert them all together. The ground then changes in all directions, and the figure is a block with an open corner. ``File > Examples > Simulated ERT lines in
parallel`` has five lines to try.

.. figure:: /images/app/block_in_3d.png
   :alt: Block of the ground with an open corner, and the settings of the inversion on the right.
   :align: center
   :width: 100%
   :figclass: wx-window

   Gravel in red under clay in blue, from five parallel lines.

1. Open the lines, press **3D** and give their places. The lines do not need an inversion of their own.
2. Press **Invert in 3D** (F5). Five lines take some seconds, and 13 lines of 53 electrodes some minutes. **Stop** works after each iteration.
3. Drag the block to turn it. When you release the mouse, the corner in front of you opens. Untick **Open the front corner of the block** to close it.
4. ``File > Export results`` writes the block for ParaView (``.vtk``), or as a table.

When all the lines have IP, the inversion gives the resistivity and the chargeability. Choose one of them in **Quantity to show**. :ref:`tutorial-ore` does it on nine lines.

The lines must be at most 4 times the electrode spacing apart. With more, SBC says it, and the ground between them is not known. If the table of the places has an ``elevation``, it gives the hills.

:ref:`tutorial-gravel` shows the whole work, from the plan of the lines to the volume.

.. _app-bodies:

Bodies to drill
---------------

After the inversion in 3D, SBC finds the bodies inside your limits, such as an ore, a clay or an aquifer:

1. Read **Middle of the block** in **Bodies to drill**. It is the usual value of the ground.
2. Write at least one limit. For a disseminated ore, begin with a chargeability about three times the middle one. For an aquifer, use a low resistivity and a low chargeability.
3. Press **Find the bodies**. It takes some seconds.

.. figure:: /images/tutorials/ore/sbc_bodies.png
   :alt: SBC with two bodies in the ground, a borehole in the first one, and their table below.
   :align: center
   :width: 100%
   :figclass: wx-window

   Two bodies of the tutorial :ref:`tutorial-ore`. The black line is the proposed borehole.

The tab **Interpretation** has the volume of each body, its tonnage if you write a density, and the place, the direction and the length of a borehole. ``Measured`` is the part of a body that the
measurements reach. Under 50%, the body can be false, and SBC proposes no borehole.

.. warning::

   The volume changes a lot with the limits and with the style of the inversion. Try several before you give a number, and correct them with the first boreholes.

.. sbc-settings:: Bodies to drill

Settings of the figure
----------------------

.. sbc-settings:: Lines in 3D

Figure to send
--------------

``File > Print or save the figure`` gives a picture, a PDF, or a **web page that turns**. The web page is one file. The person who receives it opens it in a browser, on a computer or a phone, and turns it without
SBC and without internet.

Before you use the figure
-------------------------

- Where two lines cross, their colors must agree. If they do not, check the coordinates and the direction of the lines first.
- In *Sections* and *Maps*, each line is inverted alone. A body beside a line can appear under it.
- The figure does not show a bad line. Look at the misfit of each one before.

With Python, :ref:`guide-view3d` also draws faults and roads, and :ref:`tutorial-landslide` is a study with real lines.
