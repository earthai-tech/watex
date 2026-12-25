.. _cli-ves:

watex ves: vertical sounding
============================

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

What the command does
---------------------

1. It sorts the readings by AB/2, and joins the parts that were measured with different MN.
2. It looks for the layers whose curve is the closest to the readings, from several first guesses, so the
   result does not depend on one of them.
3. It finds the 95% interval of each value: all the layers inside these intervals explain the readings
   almost as well.
4. It compares the curve with that of a perfectly resistive basement, for the ``ohmic_area``.

The file
--------

One row for each spacing, with ``AB/2`` (m) and the resistivity (ohm.m). ``MN/2`` is optional. A
column named only ``AB`` stops the command, because it could be AB or AB/2. For the full spacings,
write ``--columns AB=ab --columns MN=mn``.

A file with one column for each sounding needs the name of the column: ``--sounding SE2``.

Number of layers
----------------

``--n-layers auto`` chooses the number for you. Three layers suit most places on basement: soil or clay, weathered rock, fresh rock. Try one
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

Interpretation
--------------

``--interpret`` names the ground of each layer, and draws it beside the curve:

.. code-block:: console

   $ watex ves sounding.csv --interpret --figure ground.png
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

   Interpretation of a sounding, type H
     1. 0 m to 0.833 m: Soil, 124 ohm.m
     2. 0.833 m to 30.1 m: Clay, 34.8 ohm.m, poor prospect
     3. 30.1 m and below: Slightly weathered rock, 936 ohm.m, moderate prospect
     - The rock starts at 30.1 m, between 25.5 and 35.5 m.
     - The cover has a conductance of 0.85 S: good protection from the surface.
     - Layer 3 can also be: fractured rock, fresh rock.
   Written: ground.png

.. figure:: /images/cli/ves_ground.png
   :alt: The curve, the equivalent models and the column of the ground.
   :align: center
   :width: 100%

   The curve, the models that explain it as well, and the ground.

The names come from usual resistivities in hard rock, so confirm them with a borehole.
:ref:`guide-sounding-interpretation` gives the limits.

Axes of the figure
------------------

Both axes are logarithmic by default, so the line of the resistive basement is straight. ``--shape equal`` gives the
same length to the decades of both axes, and :ref:`figures-shapes` shows the other shapes. ``--xscale linear``
gives more room to the large spacings, and ``--grid paper`` draws the brown paper of the soundings:

.. code-block:: console

   $ watex ves sounding.csv --xscale linear --grid paper --figure linear.png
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
   Written: linear.png

.. figure:: /images/cli/ves_linear.png
   :alt: The same sounding with a linear AB/2 axis.
   :align: center
   :width: 100%

   The same sounding with a linear AB/2 axis, on brown paper.

Too few layers
--------------

A model that is too simple misses the curve, and the command says so:

.. code-block:: console

   $ watex ves sounding.csv --n-layers 2 --figure two.png
   Vertical electrical sounding
     resistivity  44.3, 1583 ohm.m
     thickness    37.47 m
     depth        37.47 m
     misfit       15.24 %
     ohmic_area   989.1 ohm.m2
     ohmic_ratio  0.146
     (layer 1: 95% interval 40 to 49.1 ohm.m, 28 to 50.1 m thick)
     (layer 2: 95% interval 25.2 to 99500 ohm.m)
     (note: The model misses the data by 15 percent, more than the 5 percent
      expected. Try --n-layers 3.)
   Written: two.png

.. figure:: /images/cli/ves_two.png
   :alt: A sounding curve that a model of two layers does not follow.
   :align: center
   :width: 100%

   Two layers cannot follow the fall of the curve at the first spacings.

The misfit is 15% in place of 2%. This is much more than the 5% that ``--error`` expects, so the first layer
is real.

.. list-table::
   :header-rows: 1
   :widths: 14 14 72

   * - Layers
     - Misfit
     - What it means here
   * - 2
     - 15.2%
     - Too simple: the curve is not explained.
   * - 3
     - 2.3%
     - Enough
   * - 4
     - 2.3%
     - No better, and two layers have almost the same resistivity.
   * - 5
     - 2.0%
     - A little better, but the thickness of two layers can be almost anything.

Depth of the search
-------------------

``--search-depth`` is the AB/2 where you expect the fractured rock to start. The ``ohmic_area`` begins there, so it
changes with this choice, and the layers do not:

.. code-block:: console

   $ watex ves sounding.csv --search-depth 20
   Vertical electrical sounding
     resistivity  123.7, 34.83, 936.2 ohm.m
     thickness    0.8327, 29.25 m
     depth        0.8327, 30.08 m
     misfit       2.331 %
     ohmic_area   4091 ohm.m2
     ohmic_ratio  0.3827
     (layer 1: 95% interval 108 to 142 ohm.m, 0.746 to 0.929 m thick)
     (layer 2: 95% interval 32.4 to 37.5 ohm.m, 24.7 to 34.7 m thick)
     (layer 3: 95% interval 160 to 5490 ohm.m)

.. important::

   Compare the ``ohmic_area`` of two places only when they have the same ``--search-depth`` and the same longest
   AB/2. ``ohmic_ratio`` is the better number to compare, because it does not depend on the size of the area.

Error of the readings
---------------------

``--error`` says how much a reading can be wrong. The default, 5%, suits a sounding with good contacts. It does not move
the layers much, but it changes their intervals: a larger error gives wider ones. If the misfit is far above
it, raise the error or remove the bad reading. Do not lower it to get narrow intervals.

The table of layers
-------------------

``--table`` writes one row for each layer:

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Column
     - Meaning
   * - ``resistivity``
     - Resistivity of the layer (ohm.m)
   * - ``resistivity_low``, ``resistivity_high``
     - Its 95% interval
   * - ``thickness``
     - Thickness (m), empty for the last layer
   * - ``thickness_low``, ``thickness_high``
     - Its 95% interval

Options
-------

.. cli-options:: ves

The same in Python
------------------

.. code-block:: python

   import watex as wx

   ves = wx.VerticalSounding(n_layers=3, search_depth=45)
   ves.fit("sounding.csv")
   print(ves.summary())
   ves.resistivity_, ves.thickness_, ves.ohmic_ratio_
   ves.plot(xscale="linear", grid="paper").figure.savefig("linear.png")
   print(ves.interpret())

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
   * - ``The model misses the data``
     - Do what the message proposes: one more layer. If that does not help, a reading is wrong.
   * - ``This table holds 2 soundings``
     - Choose one with ``--sounding``.

.. seealso::

   :ref:`guide-sounding` explains the method, and :ref:`guide-sounding-layers` the choice of the
   layers.
