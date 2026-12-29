.. _guide-borehole-tables:

Tables of boreholes
===================

A borehole for water and a borehole for ore are described in the same way: a place, a direction, and tables with depths.
:class:`~watex.Boreholes` holds all of it in one object. It checks the tables, draws them, and gives them to the other
methods of WATex, so you type each borehole only once.

Files to prepare
----------------

One table gives the places, one row for each borehole. The others are yours, with the names that you choose:

.. list-table::
   :header-rows: 1
   :widths: 26 40 34

   * - Table
     - Columns
     - Note
   * - Collars, the tops of the boreholes
     - ``hole``, ``easting``, ``northing``, ``elevation``, ``length``, ``azimuth``, ``dip``
     - Only ``hole`` is needed. Without ``dip``, the borehole is vertical.
   * - Directions
     - ``hole``, ``depth``, ``azimuth``, ``dip``
     - Only for boreholes that were measured down the hole.
   * - Layers: rocks, samples, tubes
     - ``hole``, ``from``, ``to``, then your columns
     - Depths in metres, along the borehole.
   * - Readings: gamma, water inflows
     - ``hole``, ``depth``, then your columns
     - One depth for each value.

A dip of 90 is vertical, and an azimuth counts from the north. Usual names such as ``BHID``, ``XCOLLAR`` or ``Depth_From`` are
understood, and ``columns={"Sondage": "hole"}`` gives the others.

The files of this page are invented: four water boreholes of a village, in :download:`water_collars.csv <data/water_collars.csv>`,
:download:`water_rocks.csv <data/water_rocks.csv>`, :download:`water_construction.csv <data/water_construction.csv>`,
:download:`water_fill.csv <data/water_fill.csv>` and :download:`water_inflows.csv <data/water_inflows.csv>`.

.. code-block:: pycon

   >>> import watex as wx
   >>> holes = wx.Boreholes(
   ...     {
   ...         "rocks": "water_rocks.csv",
   ...         "inflows": "water_inflows.csv",
   ...     },
   ...     "water_collars.csv",
   ... )
   >>> holes
   Boreholes(4 boreholes, 265 m, tables: rocks, inflows)

.. _guide-borehole-check:

Errors in the tables
--------------------

Tables of boreholes are typed by hand, and one wrong depth moves a rock or an ore. :meth:`~watex.Boreholes.check` lists every problem, with its
borehole and its depth. Here, three errors are put in the rocks on purpose:

.. code-block:: pycon

   >>> import pandas as pd
   >>> rocks = pd.read_csv("water_rocks.csv")
   >>> rocks.loc[3, "from"] = 20
   >>> rocks.loc[7, "to"] = 700
   >>> rocks.loc[9, "rock"] = "Granite"
   >>> wrong = wx.Boreholes({"rocks": rocks}, "water_collars.csv")
   >>> problems = wrong.check()
   >>> problems[["hole", "depth", "level"]]
     hole  depth    level
   0   F1   20.0    error
   1   F2   33.0  warning
   2   F3    NaN  warning
   >>> print(problems["problem"][2])
   rock: 'Granite' and 'granite' count as two names. Join them with rename()

- An **error** must be corrected: layers that overlap, a depth that ends before it begins, a borehole without a collar, a text in place of a number. The methods that
  need the table refuse it until then.
- A **warning** is probably a mistake: a layer under the end of the borehole, a value of -999, a direction that bends too fast.
- A **note** is for information, such as a gap between two layers.

WATex never corrects a value silently. What it decided when it read the files, such as the names of the columns, is in ``holes.log``.
:meth:`~watex.Boreholes.rename` joins two names of the same rock, and :meth:`~watex.Boreholes.select` keeps some of the boreholes.

.. _guide-borehole-log:

Log of a borehole
-----------------

:meth:`~watex.Boreholes.plot` draws the columns that you name, side by side. This borehole is real: H604 of the Hongliu coal mine, which comes with WATex.

.. code-block:: pycon

   >>> mine = wx.Boreholes({"logs": wx.datasets.load_hongliu()})
   >>> mine
   Boreholes(11 boreholes, 6824 m, tables: logs)
   >>> figure = mine.plot(
   ...     "H604",
   ...     ["strata", "aquifer_group", "resistivity", "natural_gamma"],
   ...     limits=(400, 700),
   ... )

.. figure:: /images/user_guide/borehole_log_hongliu.png
   :alt: Log of the borehole H604 with the rocks, the aquifer groups, the resistivity and the natural gamma

   Borehole H604 between 400 and 700 m. The coal layers, in black, have a high resistivity and a low natural gamma, so the two curves confirm the
   depths of the driller.

A column of words becomes layers, and a column of numbers becomes a curve. Known rocks get their usual color and pattern. Everything can be changed:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Option
     - What it does
   * - ``colors``, ``patterns``
     - Your color and pattern for a rock: ``{"granite": "#e7b8ad"}``. ``patterns=False`` removes the patterns.
   * - ``names``
     - Names of the rocks in the legend, inside the layers, or both.
   * - ``log``, ``bars``
     - Columns with a logarithmic scale, and columns drawn as bars.
   * - ``cutoffs``, ``units``
     - A line at a value, with the higher values in red, and the unit under each title.
   * - ``limits``, ``step``
     - The depths to show, and the distance between two numbers.
   * - ``widths``, ``height``, ``title``
     - The size of each column, the height of the figure and its title.
   * - ``vertical=True``
     - Vertical depths, for an inclined borehole.

.. _guide-borehole-line:

Boreholes along a line
----------------------

:meth:`~watex.Boreholes.find_top` finds a rock in all the boreholes. With the two ends of a line, it also gives the distance along this line:

.. code-block:: pycon

   >>> line = [(950, 2000), (1250, 2000)]
   >>> tops = holes.find_top("granite", line=line, max_distance=20)
   >>> tops[["hole", "x", "distance", "rock_depth"]]
     hole      x  distance  rock_depth
   0   F1   60.0       4.0        21.0
   1   F2  115.0       3.0        33.0
   2   F3  180.0       6.0        46.0
   3   F4  240.0       0.0        23.0

This table is what :meth:`ERT.refine <watex.ERT.refine>` needs, so the boreholes guide the section:

.. code-block:: python

   refined = ert.refine(boreholes=tops, rock=2500)
   holes.plot_line(line, max_distance=20, flat=True)

.. figure:: /images/user_guide/boreholes_along_a_line.png
   :alt: Four boreholes along a line, over the resistivity section of the same line

   The four boreholes, and the section of a simulated line that they guide. The fresh granite, in red, begins where each borehole found it. Between
   the boreholes, its depth comes from the measurements.

.. _guide-borehole-links:

Same boreholes in other methods
-------------------------------

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - You want to
     - Use
   * - Guide an ERT section
     - ``find_top(...)``, then ``ert.refine(boreholes=...)``
   * - Estimate a quarry
     - ``find_top(...)``, then ``QuarryEstimate.fit(block, boreholes=...)``
   * - See the boreholes in 3D
     - ``to_layers()``, then ``View3D(..., boreholes=...)``
   * - Estimate ore
     - ``to_drillholes("Cu")``, then :class:`~watex.OreEstimate`
   * - Compare a value with a rock
     - ``summarize("Cu", "rock")``
   * - Put two tables on the same depths
     - ``join("rocks", "inflows")``

For example, :meth:`~watex.Boreholes.summarize` says in which rock of the mine the resistivity is high:

.. code-block:: pycon

   >>> found = mine.summarize("resistivity", "strata")
   >>> found[["strata", "metres", "mean"]].head(4).round(1)
                        strata  metres  mean
   0                 siltstone  2249.8  20.3
   1    fine-grained sandstone  1271.1  22.5
   2  coarse-grained sandstone   899.9  24.4
   3  medium-grained sandstone   874.0  21.5

.. _guide-borehole-tests:

Tests with published data
-------------------------

- **Hongliu**, 11 real boreholes with 1,148 layers: no problem was found in the tables.
- **GeoMet**, real boreholes of a mine, down to 714 m. For 117 of them, WATex calculated the places of the samples from the directions. Half of them are less than 0.02 m from the
  published places, 95% less than 0.24 m, and the farthest is at 0.56 m. With straight boreholes, the farthest would be 75 m away. The directions were taken from the published places, so
  this tests the calculation and not the instruments.
- **Orebit**, 103 generated boreholes of a gold vein: five kinds of errors put in on purpose were all found.

.. paper:: Hoffimann et al. (2022)
   :doi: 10.5281/zenodo.6587598
   :kind: data

   Hoffimann, J., Augusto, J., Resende, L., et al. (2022). GeoMet dataset. *Zenodo*. License CC BY 4.0.

The generated boreholes come from the `Orebit datasets <https://github.com/ghoziankarami/orebit-datasets>`__ (CC BY 4.0).

.. code-dropdown:: /../scripts/generate_user_guide_boreholes.py
   :language: python
   :title: View the script that draws the figures of this page
