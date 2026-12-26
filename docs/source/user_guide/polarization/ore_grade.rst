.. _guide-ore:

Tonnes and grade of an ore body
===============================

:term:`IP` shows where the ground is polarized, and :class:`~watex.TargetBodies` gives its volume. But a mine sells metal, and the lines do not measure it: pyrite without copper is polarized too. The grade comes from
boreholes, with the :term:`assays <assay>` of their cores. :class:`~watex.OreEstimate` joins both, and gives the tonnes, the grade and the metal as ranges.

.. figure:: /images/user_guide/ore_map.png
   :alt: Map of the expected thickness of ore, with five lines, five boreholes and three proposed ones.
   :align: center
   :width: 85%

   Thickness of ore expected in a simulated site. The dots are the pieces of the boreholes, and the red lines are the boreholes to drill next.

.. warning::

   This is an estimate to plan the exploration. The words *mineral resource* and *ore reserve* are defined by codes such as JORC and NI 43-101. Only a competent person can use them, and a reserve also needs a
   mining and economic study.

What you need
-------------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Data
     - Why
   * - Three lines or more, with resistivity and chargeability or phase
     - They show the shape of the polarized ground. :class:`~watex.IP3D` and :func:`~watex.make_block` give the block
   * - Four boreholes or more, through the strongest polarization
     - They give the grade. The first ones can come from :meth:`TargetBodies.plan_holes <watex.TargetBodies.plan_holes>`
   * - The assays of all the core, with the poor parts
     - A table with the rich samples only makes the ore too large and too rich
   * - The density of the ore, measured on cores
     - It turns the volume into tonnes

On this page, the ground is simulated. The body goes down to the east, and its copper is highest in the middle:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> def find_copper(x, y, depth):
   ...     away = np.abs(x - 210 - 0.6 * depth) / 30
   ...     body = (away < 1) & (depth > 15) & (depth < 90)
   ...     body &= (y > 20) & (y < 170)
   ...     rich = 1.1 - 0.7 * away + 0.25 * np.sin(y / 25)
   ...     return np.where(body, rich, 0.02)
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=24, spacing=20)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> def measure(y):
   ...     x, depth = mesh.centers["x"], mesh.centers["depth"]
   ...     copper = find_copper(x, y, depth)
   ...     rho = np.where(copper > 0.1, 500, 1200)
   ...     rho = np.where(depth < 8, 150, rho)
   ...     ground = wx.Ground2D(mesh, rho, chargeability=6 + 70 * copper)
   ...     return wx.IP().fit(ground.simulate(plan, random_state=y))
   >>> lines = {
   ...     f"L{y}": (measure(y), [(0, y), (460, y)])
   ...     for y in range(0, 201, 50)
   ... }
   >>> block = wx.make_block(lines, cell=20)

Read the boreholes
------------------

Two tables are enough. ``collars`` says where each borehole starts and where it goes, and ``assays`` has one row for each sample. A path to a CSV file works too:

.. code-block:: pycon

   >>> collars = pd.DataFrame(
   ...     {
   ...         "hole": ["D1", "D2", "D3", "D4", "D5"],
   ...         "easting": [290, 320, 270, 310, 150],
   ...         "northing": [50, 100, 150, 150, 100],
   ...         "azimuth": 270.0,
   ...         "dip": 60.0,
   ...         "length": 114.0,
   ...     }
   ... )
   >>> def drill(collars):
   ...     rows = []
   ...     for hole in collars.itertuples():
   ...         side, fall = np.radians([hole.azimuth, hole.dip])
   ...         for start in range(0, int(hole.length), 3):
   ...             along = start + 1.5
   ...             copper = find_copper(
   ...                 hole.easting + along * np.cos(fall) * np.sin(side),
   ...                 hole.northing + along * np.cos(fall) * np.cos(side),
   ...                 along * np.sin(fall),
   ...             )
   ...             row = (hole.hole, start, start + 3, round(float(copper), 2))
   ...             rows.append(row)
   ...     return pd.DataFrame(rows, columns=["hole", "from", "to", "Cu"])
   >>> assays = drill(collars)
   >>> holes = wx.make_drillholes(collars, assays, grade="Cu")
   >>> holes
   Drillholes(5 boreholes, 190 samples of Cu, 570 m)
   >>> holes.intervals(cutoff=0.3).round(2)
     hole  from     to  metres  grade
   0   D1  48.0  105.0    57.0   0.99
   1   D2  81.0  105.0    24.0   0.56
   2   D3  30.0   87.0    57.0   0.69
   3   D4  69.0  105.0    36.0   0.74

:func:`~watex.make_drillholes` checks what changes a tonnage in silence:

- samples that overlap, a borehole without collar, or an end over its start stop the reading, with the name of the borehole;
- ``<0.01`` or ``-0.01``, a value under the limit of the laboratory, becomes half of this limit;
- a sample without grade is left out. If the core was not sent because it had no ore, use ``missing="zero"``, or the mean grade is too high;
- ``directions=`` takes the azimuth and the dip measured down the borehole, for a borehole that bends.

``D5`` met no ore. Keep it: it says where the body ends.

Estimate and its range
----------------------

Give the cut-off grade, the lowest grade that is worth mining, and the density as its lowest and highest value:

.. code-block:: pycon

   >>> ore = wx.OreEstimate(cutoff=0.3, density=(2.75, 2.85))
   >>> ore = ore.fit(block, holes)
   >>> list(ore.ranges_.index)
   ['tonnage', 'grade', 'metal']

.. list-table::
   :header-rows: 1
   :widths: 28 18 18 18 18

   * - 
     - P95
     - P50
     - P5
     - Truth
   * - Ore (Mt)
     - 0.94
     - 1.6
     - 2.9
     - 1.5
   * - Mean grade (% Cu)
     - 0.55
     - 0.72
     - 0.99
     - 0.76
   * - Copper (t)
     - 5,300
     - 11,600
     - 25,600
     - 11,700

- ``P95``: 95 chances in 100 to have at least this. It is the careful number.
- ``P50``: the middle.
- ``P5``: only 5 chances in 100 to have more.

Each row has its own order. The deposit with the most tonnes is often the poorest one, so do not multiply the numbers of a column. The truth is known here, and it is inside the three ranges:

.. code-block:: pycon

   >>> z, y, x = np.meshgrid(
   ...     block.depth, block.northing, block.easting, indexing="ij"
   ... )
   >>> copper = find_copper(x, y, z)[np.isfinite(ore.grades_)]
   >>> copper = copper[copper >= 0.3]
   >>> true = block.cell_volume * 2.8 * len(copper)
   >>> low, high = ore.tonnage_low_, ore.tonnage_high_
   >>> bool(low < true < high)
   True

``grades_`` and ``chance_`` have the expected grade and the chance of ore of each cell. ``ore.plot("body")`` draws the cells that are ore with one chance in two or more, and
``block.save("ore.vtk", grade=ore.grades_, chance=ore.chance_)`` opens in ParaView and in the programs of mine planning that read this format.

.. figure:: /images/user_guide/ore_body.png
   :alt: Cells of ore under five lines, colored by their grade, with the boreholes.
   :align: center
   :width: 90%

   ``ore.plot("body", holes=ore.plan_boreholes(3))``: the likely ore, colored by its expected grade.

Test before the tonnage
-----------------------

:meth:`~watex.OreEstimate.hide_boreholes` hides each borehole and finds its mean grade from the others:

.. code-block:: pycon

   >>> hidden = ore.hide_boreholes()
   >>> inside = hidden["grade"].between(hidden["low"], hidden["high"])
   >>> int(inside.sum()), len(hidden)
   (5, 5)

If several boreholes are out of their range, do not use the tonnage. Look for two kinds of ore, or for a fault between them. ``link_`` says how the grade follows the chargeability. Near 1, twice the polarization is twice the grade.
Near 0, the lines do not help between the boreholes: the polarization is that of pyrite or graphite. A few boreholes do not move ``link_`` far from 1, the value that WATex expects before them.

Cut-off grade
-------------

The cut-off depends on the price of the metal and on the costs, and both change. :meth:`~watex.OreEstimate.cut` counts the same deposits again, and :meth:`~watex.OreEstimate.curve` does it for many values:

.. code-block:: pycon

   >>> rich = ore.cut(0.6)
   >>> bool(rich.tonnage_ < ore.tonnage_), bool(rich.grade_ > ore.grade_)
   (True, True)
   >>> ax = ore.plot("curve")

.. figure:: /images/user_guide/ore_curve.png
   :alt: The tonnes fall and the mean grade rises when the cut-off grade rises.
   :align: center
   :width: 80%

   Tonnes and mean grade against the cut-off grade.

A simple first value is :math:`g_c = C / (R \, P)`, with the cost :math:`C` of the plant and of the offices for one tonne of ore, the part :math:`R` of the metal that the plant recovers, and the price :math:`P` of the metal.

Where to drill next
-------------------

:meth:`~watex.OreEstimate.plan_boreholes` chooses boreholes that cross the most expected metal that no borehole has reached, at a right angle to a long body:

.. code-block:: pycon

   >>> new = ore.plan_boreholes(3, dip=60)
   >>> list(new)
   ['easting', 'northing', 'elevation', 'azimuth', 'dip', 'length', 'chance', 'metres']
   >>> ax = ore.plot("map", holes=new)

Also drill one or two boreholes at the edges of the body. Boreholes in the best ground only do not show where the ore stops.

.. figure:: /images/user_guide/ore_range.png
   :alt: The range of the tonnes becomes narrower with the number of boreholes.
   :align: center
   :width: 80%

   ``ore.plot("range")``: the tonnes after each borehole, in the order of the table. When a new borehole changes little, stop and decide.

How the numbers are made
------------------------

1. The chargeability over that of the ground without ore, and the resistivity, are read in each cell.
2. The logarithm of the grade :math:`g` is a trend that follows both readings :math:`m_1` and :math:`m_2`, plus a rest :math:`e` that is linked in space:

   .. math::

      \log(g + g_0) = a + b_1 m_1 + b_2 m_2 + e, \qquad \operatorname{cov}(e_i, e_j) = \sigma^2 \exp(-h_{ij} / r)

   This is kriging with an external drift. The small :math:`g_0` is 5 percent of the cut-off.
3. Nobody knows :math:`b`, :math:`\sigma`, :math:`r` and the part that changes from one sample to the next. WATex tries many values and keeps each one as often as the boreholes support it. A few boreholes start from what sulfides usually do: a grade in proportion to the chargeability.
4. Two hundred possible deposits are drawn. All agree with the boreholes. The ranges are those of their tonnes, grades and metal.

Test on simulated deposits
--------------------------

The settings were chosen on one group of simulated copper deposits. These numbers come from 100 others, with five lines of 32 electrodes each. In 40 of them, there is also graphite, or a cover of clay that polarizes. The table is for the tonnes, and the range should hold the truth in 90% of the deposits:

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Boreholes
     - Usual ground, mean error
     - Usual ground, truth in the range
     - Graphite or clay, mean error
     - Graphite or clay, truth in the range
   * - 4, on the strongest IP
     - 28%
     - 97%
     - 34%
     - 95%
   * - 8, on the strongest IP
     - 24%
     - 95%
     - 32%
     - 90%
   * - 20, on the strongest IP
     - 25%
     - 92%
     - 26%
     - 80%
   * - 4 on the strongest IP, then 8 from ``plan_boreholes``
     - 20%
     - 92%
     - 25%
     - 80%
   * - 8, on a blind grid
     - 60%
     - 57%
     - 65%
     - 52%
   * - 20, on a blind grid
     - 42%
     - 23%
     - 47%
     - 18%

- **Where the boreholes are matters more than their number.** On a blind grid, few of them meet the ore, and the tonnage is far too low with a range that is far too narrow. ``fit_log_`` says when the strongest polarization has no borehole near it.
- **With graphite or clay, the range is a little too narrow**: with 8 boreholes or more, it holds the truth in 80 to 90% of the deposits.
- More boreholes in the same strong ground change little after the first 8. Those of ``plan_boreholes`` bring more.
- The mean error is a part of the mean deposit. It is that of a usual site, not of the worst one.
- Real ground is harder: folds, faults, two kinds of ore, bad contacts. No real deposit was compared yet.

What the estimate does not say
------------------------------

- **What is under the lines.** Only the cells that the measurements reach are counted. Ore that goes deeper is not in the tonnes.
- **Massive ore.** It hides its own polarization: see :ref:`guide-ip-ore`.
- **Gold and other metals without sulfides.** IP sees the sulfides that come with the gold, if there are any. Use ``unit="g/t"``, and ``top_cut`` for the few very rich samples.
- **What a mine recovers.** The losses, the dilution, the water, the permits and the price are not here.

.. code-dropdown:: /../scripts/generate_user_guide_ore.py
   :language: python
   :title: View the script that draws the figures of this page
