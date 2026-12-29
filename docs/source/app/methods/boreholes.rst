.. _app-boreholes:

Boreholes, for water and for ore
================================

What did the boreholes find? SBC reads their tables, lists what is wrong, and draws them. A borehole for water and a borehole for ore
are read in the same way.

.. figure:: /images/app/boreholes_water.png
   :alt: The technical sheet of a water borehole, with its rocks, its screens and its inflows.
   :align: center
   :width: 100%
   :figclass: wx-window

   An invented borehole for water. The two inflows are in front of the screen.

To try it, choose ``File > Examples > Invented boreholes for water``, ``Invented boreholes for ore`` or ``Invented cores of a quarry``.

Open the tables
---------------

1. Press ``Boreholes > Open boreholes``, and choose all the files together. A workbook of Excel can have one table in each sheet.
2. Read the tab **Interpretation**. It lists what is wrong, with the borehole and the depth.
3. Correct it in the tab **Measurements**. SBC never corrects a value alone, and your file does not change.

If a borehole has an error that you can not correct now, untick it in **Boreholes in use**.

SBC knows what a table holds from its columns. Only the name of the borehole and one table with depths are needed.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Table
     - Its columns
   * - Places
     - ``hole``, ``easting``, ``northing``, ``elevation``, ``length``, ``static_level``, and ``azimuth`` and ``dip`` if it is inclined
   * - Directions
     - ``hole``, ``depth``, ``azimuth`` and ``dip``, when they were measured in the borehole
   * - Rocks
     - ``hole``, ``from``, ``to``, ``rock``, and other words such as the alteration
   * - Tubes
     - ``hole``, ``from``, ``to``, ``part`` (such as casing or screen) and ``diameter`` (mm)
   * - Around the tubes
     - ``hole``, ``from``, ``to`` and ``fill``, such as gravel or cement
   * - Inflows
     - ``hole``, ``depth`` and ``flow``
   * - Assays
     - ``hole``, ``from``, ``to``, and one column for each metal
   * - Core
     - ``hole``, ``from``, ``to``, ``recovery`` and ``RQD`` (percent, or metres of core), and ``fractures``: their number in the run
   * - Strength of the rock
     - ``hole``, ``depth``, and ``UCS`` or ``Is50`` (MPa)
   * - Laboratory tests
     - ``hole``, ``from``, ``to``, ``LA`` and ``MDE`` (%)
   * - Measured logs
     - ``hole``, ``depth``, and one column for each log
   * - Control samples
     - ``kind``, ``value``, ``expected`` and ``deviation``

Usual names of other programs, such as ``BHID`` or ``XCOLLAR``, are found too. Depths are in metres, along the borehole.

Choose the figure
-----------------

The settings change the columns, the depths, the unit and the names. ``Colors and patterns`` gives your look to each rock, the same in
all the boreholes. ``Next`` (Ctrl+Right) goes to the next borehole.

.. figure:: /images/app/boreholes_line.png
   :alt: Three inclined boreholes that cross a vein of quartz.
   :align: center
   :width: 80%

   *Boreholes along a line*: three inclined boreholes of the ore example, where they really are.

For water
---------

The technical sheet has the rocks, the tubes, the screens, the static level and the inflows. The tab **Interpretation** says which
inflows have no screen in front of them, and which part of the flow the screens receive.

For ore
-------

.. figure:: /images/app/boreholes_ore.png
   :alt: The log of an ore borehole with its rocks, its grades and its core, and the table of the rich intervals.
   :align: center
   :width: 100%
   :figclass: wx-window

   The log of an invented ore. The copper over the cut-off is red, and the rich intervals are in the table.

1. Choose the metal, its unit and the **cut-off grade**. The rich intervals come in the tab **Interpretation**.
2. Write the **strike** and the **dip** of the body for the true thickness. Without them, the metres are along the borehole.
3. Look at the quality of the core: a grade is less sure where a part of the rock is lost.
4. With the **detection limit**, ``Control`` shows if the laboratory can be trusted.

.. _app-boreholes-quarry:

For a quarry
------------

The rock of a quarry is cored before it opens (*carottage géotechnique* in French). A granite can be broken over its first metres, so its name does not say where the good stone begins.

.. figure:: /images/app/boreholes_quarry.png
   :alt: The log of a cored borehole with its recovery, its RQD, its strength and its Los Angeles value, and the table of the good rock.
   :align: center
   :width: 100%
   :figclass: wx-window

   Invented cores. In SC5, the granite begins at 3 m and the good rock at 9 m. The stone of SC4 wears too much.

1. Open the cores with the places, or choose ``File > Examples > Invented cores of a quarry``.
2. Tick **Find the good rock**, and say if the recovery and the RQD are in percent or in metres of core.
3. Write your limits: the lowest RQD, recovery and strength, and the highest Los Angeles and Micro-Deval. Take them from the rules of your project.
4. Read the depth of the good rock and the poor part under it in the tab **Interpretation**.
5. In **Use in another study**, choose the quarry and ``Good rock of the cores``. The quarry then says how much poor rock to count in the rock that can not be sold.

Do not use the recovery alone: crushed rock can come up complete, in small pieces. See :ref:`guide-borehole-quarry` for the method and its test on a real quarry project.

Use them in another study
-------------------------

**Use in another study** gives the boreholes to what is in the project:

- a line of electrodes receives the depth of a rock, for its next inversion. The line needs its :ref:`coordinates <app-coordinates>`;
- a :ref:`quarry <app-quarry>` and :ref:`lines in 3D <app-fence>` receive the rocks, or the good rock of the cores;
- an :ref:`ore <app-ore-grade>` receives the places, the directions and the assays.

The boreholes are on the :ref:`map of the project <app-space>` too, once the project knows the system of its coordinates.

.. note::

   SBC finds what the tables say against themselves. It can not see a wrong rock or a wrong grade. An SBC before 0.46 does not open a
   project that has boreholes.

The chapter :ref:`guide-boreholes` explains the methods.
