.. _cli-ves:

watex ves
=========

.. rst-class:: wx-app-lead

Find the layers under a vertical electrical sounding: their resistivity, their thickness, and how
sure each value is.

First run
---------

.. code-block:: console

   $ watex example boundiali sounding.csv --sounding SE4
   Written: sounding.csv
   $ watex ves sounding.csv --figure layers.png
   Vertical electrical sounding
     resistivity  123.7, 34.83, 936.2 ohm.m
     thickness    0.8327, 29.25 m
     depth        0.8327, 30.08 m
     misfit       2.331 %
     ohmic_area   571 ohm.m2
     ohmic_ratio  0.09438
     (layer 1: 95% interval 108 to 142 ohm.m, 0.746 to 0.929 m thick)
     (layer 2: 95% interval 32.4 to 37.5 ohm.m, 24.7 to 34.7 m thick)
     (layer 3: 95% interval 160 to 5490 ohm.m)
   Written: layers.png

.. figure:: /images/cli/ves_layers.png
   :alt: A sounding curve with its model, beside the layers.
   :align: center
   :width: 100%

   Sounding SE4 of Boundiali, with its three layers.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Result
     - Meaning
   * - ``resistivity``
     - One value for each layer, from the top
   * - ``thickness``, ``depth``
     - Thickness of each layer, and depth of its base. The last layer has none.
   * - ``misfit``
     - Distance between the curve and the model
   * - ``ohmic_area``, ``ohmic_ratio``
     - How far the curve stays under that of a perfectly resistive basement, after ``--search-depth``. A larger ratio can mean fractures.
   * - Lines in brackets
     - The 95% interval of each layer

Read the intervals before the values. Here the basement is resistive, but its resistivity can be
anything in a wide interval, because the longest AB/2 hardly reaches it.

The file
--------

One row for each spacing, with ``AB/2`` (m) and the resistivity (ohm.m). ``MN/2`` is optional. A
column named only ``AB`` stops the command, because it could be AB or AB/2. For the full spacings,
write ``--columns AB=ab --columns MN=mn``.

A file with one column for each sounding needs the name of the column: ``--sounding SE2``.

Number of layers
----------------

Three layers suit most places on basement: soil or clay, weathered rock, fresh rock. Try one
more, and keep it only if the misfit falls:

.. code-block:: console

   $ watex ves sounding.csv --n-layers 4
   Vertical electrical sounding
     resistivity  124.5, 35.24, 34.09, 882.9 ohm.m
     thickness    0.8211, 6.296, 22.35 m
     depth        0.8211, 7.117, 29.47 m
     misfit       2.323 %
     ohmic_area   559.6 ohm.m2
     ohmic_ratio  0.09268
     (layer 1: 95% interval 108 to 144 ohm.m, 0.711 to 0.948 m thick)
     (layer 2: 95% interval 31.8 to 39 ohm.m, 0.106 to 373 m thick)
     (layer 3: 95% interval 28 to 41.5 ohm.m, 6.06 to 82.4 m thick)
     (layer 4: 95% interval 154 to 5060 ohm.m)
     (note: The thickness of layer 2 is uncertain by more than a factor 2. The
      thickness of layer 3 is uncertain by more than a factor 2.)

The misfit is the same, and the two layers in the middle have almost the same resistivity. Three
layers are enough.

Axes of the figure
------------------

AB/2 is linear by default. ``--xscale log`` gives the usual paper of the soundings, where the line
of the resistive basement is straight:

.. code-block:: console

   $ watex ves sounding.csv --xscale log --figure log.png
   Vertical electrical sounding
     resistivity  123.7, 34.83, 936.2 ohm.m
     thickness    0.8327, 29.25 m
     depth        0.8327, 30.08 m
     misfit       2.331 %
     ohmic_area   571 ohm.m2
     ohmic_ratio  0.09438
     (layer 1: 95% interval 108 to 142 ohm.m, 0.746 to 0.929 m thick)
     (layer 2: 95% interval 32.4 to 37.5 ohm.m, 24.7 to 34.7 m thick)
     (layer 3: 95% interval 160 to 5490 ohm.m)
   Written: log.png

.. figure:: /images/cli/ves_log.png
   :alt: The same sounding with two logarithmic axes.
   :align: center
   :width: 100%

   The same sounding on two logarithmic axes.

Options
-------

.. cli-options:: ves

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``The thickness of layer 2 is uncertain``
     - Use fewer layers, or fix the depth with a borehole nearby.
   * - ``The curve jumps where MN changes``
     - Check these readings. A bad contact of M or N does this.
   * - The misfit is much larger than ``--error``
     - Look at the figure for a bad reading, or try one more layer.

.. seealso::

   :ref:`guide-sounding` explains the method, and :ref:`guide-sounding-layers` the choice of the
   layers.
