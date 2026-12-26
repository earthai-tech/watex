.. _guide-block:

3D block of the ground
======================

A section shows the ground under one line. When several lines cross, or when they are parallel and close, :func:`~watex.make_block`
joins them into one volume, and :class:`~watex.TargetBodies` finds the target inside it: the rock of a quarry, the place of
the water, or an ore. The result has a volume, a doubt and a place to drill.

.. figure:: /images/user_guide/block_ore.png
   :alt: Lines that cross, standing as a fence, and the ore body found between them with the best place to drill.
   :align: center
   :width: 100%

   Left: three of the six lines, standing in the ground. Right: the body between the lines.

Lines and their places
----------------------

Each line needs two things: its section, and its place on the map. The place is the coordinates of both ends in metres, or
more points if the line turns. A table of GPS points with ``easting`` and ``northing`` works too.

On this page, the ground is simulated: an ore body of 20 ohm.m and 80 mV/V, in a rock of 300 ohm.m and 5 mV/V. Its top is at 5 m.

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=24, spacing=5)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> def in_ore(x, y, depth):
   ...     part = ((x - 60) / 28) ** 2 + ((y - 40) / 18) ** 2
   ...     return part + ((depth - 13) / 8) ** 2 < 1
   >>> def measure(start, end):
   ...     cells = mesh.centers
   ...     part = cells["x"].clip(0, 115) / 115
   ...     x = start[0] + part * (end[0] - start[0])
   ...     y = start[1] + part * (end[1] - start[1])
   ...     ore = in_ore(x, y, cells["depth"])
   ...     ground = wx.Ground2D(
   ...         mesh, np.where(ore, 20, 300), chargeability=np.where(ore, 80, 5)
   ...     )
   ...     return wx.IP().fit(ground.simulate(plan, random_state=0))
   >>> places = {f"L{y}": [(0, y), (115, y)] for y in (0, 20, 40, 60, 80)}
   >>> places["C60"] = [(60, -15), (60, 100)]
   >>> lines = {name: (measure(*ends), ends) for name, ends in places.items()}

``ERT`` and ``IP`` objects can be used. The lines can have different arrays and lengths, but they must be fitted before.

Volume between the lines
------------------------

.. code-block:: pycon

   >>> block = wx.make_block(lines)
   >>> block
   GroundBlock(36720 cells of 2.5 x 2.5 x 1.11 m, 6 lines, 0 soundings)
   >>> block.crossings[["line", "other", "factor"]].round(2)
     line other  factor
   0   L0   C60    1.05
   1  L20   C60    1.35
   2  L40   C60    1.21
   3  L60   C60    1.40
   4  L80   C60    1.04

First look at ``crossings``. Two lines that cross measured the same ground, so they must agree. ``factor`` is their usual
difference: 1.2 is good, and over 2 something is wrong. Then check the coordinates, the direction of the line, and the electrodes.
Here the largest factor is at the edge of the ore, where the ground changes across the lines. A section supposes that it does not.

Between the lines, the values are estimated with :term:`kriging`. WATex hides each line in turn, finds it again from the others, and
learns from this how wrong a value can be away from the lines:

.. code-block:: pycon

   >>> round(block.factor, 2)
   1.5
   >>> block.at(60, 30).iloc[[2, 9, 16], :3].round(1)
       depth  resistivity  resistivity_low
   2     2.8        309.9            261.6
   9    10.5         39.0             32.9
   16   18.3         44.8             37.8

``factor`` is the usual error on a line that was hidden. ``block.distance`` is the distance to the nearest line. WATex does not
calculate outside of the lines.

``plot("fence")`` draws the lines, as :ref:`guide-view3d` explains, and ``plot()`` the volume with its front corner taken out. When a line hides the others, choose the
ones to draw:

.. code-block:: pycon

   >>> ax = block.plot(
   ...     "fence", name="chargeability", lines=["L40", "L80", "C60"]
   ... )

Soundings and topography are options of :func:`~watex.make_block`. A sounding is given like a line, with one point. The topography comes from the lines, or
from a table of points with ``easting``, ``northing`` and ``elevation``.

Rule of the target
------------------

You say what the target is, and the same class finds it:

.. list-table::
   :header-rows: 1
   :widths: 24 40 36

   * - Target
     - Rule, for example
     - Why
   * - Hard rock for a quarry
     - ``resistivity=(1000, None)``
     - Few fractures, little water. For a volume, use :ref:`QuarryEstimate <guide-quarry>`
   * - Water in fractured rock
     - ``resistivity=(80, 300), chargeability=(None, 10)``
     - More conductive than the rock, and not polarized as clay is
   * - Water in sand or gravel
     - ``resistivity=(60, 400), depth=(5, None)``
     - More resistive than clay, under the water table
   * - Ore with sulfides
     - ``resistivity=(None, 150), chargeability=(20, None)``
     - Conductive and polarized together

These numbers are examples. Take yours from a borehole, an outcrop or a sample of the site.

.. code-block:: pycon

   >>> ore = wx.TargetBodies(
   ...     resistivity=(None, 150), chargeability=(20, None), density=3
   ... )
   >>> ore = ore.fit(block)
   >>> print(ore.summary())
   Bodies in a block
     n_bodies     1
     volume       1.801e+04 m3
     volume_low   1.374e+04 m3
     volume_high  4.288e+04 m3
     easting      60 m
     northing     37.5 m
     (note: The limits were used as you gave them. A section makes limits gradual, so the volume can be far from the true one. The interval supposes that they are right within a factor 1.5. Correct them with `boreholes` in `fit`. Body 1 goes down to the bottom of the block, so it can be larger than its volume says.)
   >>> ore.sites_[["easting", "northing", "top", "bottom"]].round()
         easting  northing  top  bottom
   body
   1        60.0      38.0  6.0    22.0

``bodies_`` has one row for each body, with its volume, its depth, its tonnage when ``density`` is given, and the volume of the ground above it. ``sites_`` has the best place to drill in each body.

Boreholes for the volume
------------------------

An inversion makes every limit gradual. So the volume depends much on the numbers of the rule, and it can be two times too small or too large. The interval supposes
that your limits are right within a factor of 1.5: change it with ``limit_factor``. Boreholes correct the limit of the resistivity: give the depth where each one met the target, and leave it empty where the target was not met.

.. code-block:: pycon

   >>> holes = pd.DataFrame(
   ...     {
   ...         "easting": [60, 45, 95],
   ...         "northing": [40, 30, 70],
   ...         "top": [5, 8, np.nan],
   ...         "bottom": [25, 25, 25],
   ...     }
   ... )
   >>> ore = ore.fit(block, boreholes=holes)
   >>> ore.boreholes_[["top", "found"]].round(1)
      top  found
   0  5.0    4.9
   1  8.0    8.0
   2  NaN    NaN
   >>> volumes = ore.volume_low_, ore.volume_, ore.volume_high_
   >>> [round(volume, -2) for volume in volumes]
   [14400.0, 16300.0, 29000.0]

The ground is simulated, so the answer is known:

.. code-block:: pycon

   >>> x, y = np.meshgrid(block.easting, block.northing)
   >>> depth = block.depth[:, None, None]
   >>> true = in_ore(x, y, depth).sum() * block.cell_volume
   >>> float(round(true, -2))
   16900.0

Use three boreholes or more, and drill one of them outside of the body. One borehole alone can give a very wrong volume.

.. admonition:: Limits of the method

   - Each line is inverted in two dimensions, and the block is made from the sections. It is not an inversion in three dimensions. A body
     beside a line can appear under it.
   - The doubt has two parts: the space between the lines, and your limits or the depths of the boreholes. A limit that is wrong by more than
     ``limit_factor`` is not in it.
   - The resistivity does not give the quality of a stone, the flow of a well or the content of an ore. Only a drilling does.

Files for other programs
------------------------

``save`` writes a table, or a ``.vtk`` file that ParaView and other 3D programs open:

.. code-block:: pycon

   >>> file = block.save("block.vtk")
   >>> file = block.save("block.csv")

The tutorial :ref:`tutorial-quarry-block` uses a block with topography, GPS points and boreholes.

.. code-dropdown:: /../scripts/generate_user_guide_block.py
   :language: python
   :title: View the script of the figures on this page
