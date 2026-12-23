.. _cli-erp-map:

watex erp-map: map of parallel lines
====================================

.. rst-class:: wx-app-lead

Find the conductive zones that continue from one line to the next, and one place to check on each of them.

First run
---------

.. code-block:: console

   $ watex example erp-map map.csv
   Written: map.csv
   $ watex erp-map map.csv --figure axes.png --table axes.csv
   Map of parallel lines
     line         -100 m
     station      150 m
     resistivity  941.2 ohm.m
     n_axes       2
    axis   line  station  resistivity  chargeability polarization  contrast  chance  easting  northing
       0 -100.0    150.0       941.20           4.30       medium      4.23    0.01 300019.0  799820.5
       1  500.0   -310.0       962.41           4.33       medium      4.03    0.03 300186.6  800558.7
   Written: axes.csv
   Written: axes.png

The example is **simulated**: eleven lines cross a fracture zone, and a pocket of clay in the north. There is one row for
each conductive axis.

.. figure:: /images/cli/erp_map_axes.png
   :alt: Map of eleven lines with two conductive axes and two triangles.
   :align: center
   :width: 75%

   The axes, and the places to check first.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Result
     - Meaning
   * - ``line``, ``station``
     - Place to check on this axis (m)
   * - ``resistivity``, ``chargeability``
     - Smooth values at this place
   * - ``polarization``
     - Chargeability in the range of the map. With ``high``, think of clay.
   * - ``contrast``
     - How many times the sides are more resistive
   * - ``chance``
     - Part of random maps with an axis as strong. Above 0.2, the axis can be luck.

What the command does
---------------------

1. It smooths each line, and finds its lows.
2. It joins the lows that follow each other on the next lines.
3. It compares each axis with those of random maps.
4. On each conductive axis, it takes the strongest low where the chargeability is not high.

The file
--------

One row for each station: ``line`` and ``station`` (m), then ``resistivity``, or the voltage and the current of a gradient
survey. Then give the distances between the electrodes:

.. code-block:: bash

   watex erp-map field.csv --ab 2000 --mn 20 --figure axes.png

``chargeability`` and the coordinates are optional. Lines need a distance, not a name: write 100 and not ``L100``.

Places without drilling
-----------------------

Give the line and the station of a cemetery or of a sacred wood, and the distance to keep:

.. code-block:: console

   $ watex erp-map map.csv --constraints=-100,150=cemetery --buffer 60
   Map of parallel lines
     line         -300 m
     station      290 m
     resistivity  968.3 ohm.m
     n_axes       2
    axis   line  station  resistivity  chargeability polarization  contrast  chance  easting  northing
       0 -300.0    290.0       968.30           4.19       medium      4.15    0.01 299954.6  799584.7
       1  500.0   -310.0       962.41           4.33       medium      4.03    0.03 300186.6  800558.7

The equal sign after ``--constraints`` is needed when the line is negative.

Options
-------

.. cli-options:: erp-map

The same in Python
------------------

.. code-block:: python

   import watex as wx

   model = wx.ResistivityMap(
       constraints={(-100, 150): "cemetery"}, buffer=60
   )
   model.fit("map.csv")
   print(model.axes_)
   print(model.sites_)
   model.plot()

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``The lines need numbers``
     - Replace the names of the lines with their distances in metres.
   * - ``is at the end of its lines``
     - The zone can continue outside the map. Measure longer lines.
   * - ``No conductive axis can be drilled``
     - Study each line with :ref:`watex erp <cli-erp>`.

.. seealso::

   :ref:`guide-profiling-map` explains the method, and how to draw the map.
