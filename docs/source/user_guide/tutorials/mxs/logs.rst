.. _tutorial-mxs-logs:

Boreholes and logs
==================

A model believes everything that it reads. So this first page looks at the boreholes, at one complete log, and at what differs from one borehole to another.

Table of layers
---------------

Each row is one layer, with its rock, its depth and the usual value of each log in it:

.. code-block:: pycon

   >>> import watex as wx
   >>> layers = wx.datasets.load_hongliu()
   >>> layers.shape, layers["borehole"].nunique()
   ((1148, 12), 11)
   >>> layers.columns.tolist()
   ['borehole', 'depth_top', 'depth_bottom', 'strata', 'thickness', 'resistivity', 'gamma_gamma', 'natural_gamma', 'sp', 'short_distance_gamma', 'aquifer_group', 'k']
   >>> layers["strata"].value_counts().head(6)
   strata
   siltstone                   327
   fine-grained sandstone      224
   coal                        191
   mudstone                    173
   medium-grained sandstone     82
   coarse-grained sandstone     69
   Name: count, dtype: int64

The table has two kinds of columns. ``strata``, ``thickness`` and the five logs describe the layer. ``aquifer_group`` and ``k`` come from the hydrogeologist, after the pumping tests. The last ones
are the answer, so the model must never learn from ``aquifer_group``: in a new borehole, nobody knows it yet.

.. figure:: /images/tutorials/mxs/boreholes.png
   :alt: Columns of rocks of the eleven boreholes, with the pumped sections beside them.
   :align: center
   :width: 100%

   The eleven boreholes. The blue band at the right of a column is a section that was pumped.

The ground is the same everywhere in its style: soils, then thick layers of siltstone and sandstone, then many thin layers with coal. Two boreholes, H2003 and H2601, stop near 300 m, and the others go down to about 700 m.
In every borehole, most of the column was never pumped.

Logs of one borehole
--------------------

.. figure:: /images/tutorials/mxs/h502_logs.png
   :alt: Rocks, five logs and K of borehole H502 against depth.
   :align: center
   :width: 100%

   Borehole H502. The blue zone was pumped in three sections. Below it, nobody measured K.

Read this figure from the top to the bottom, as a geologist does:

- **From 0 to 370 m** the layers are thick and the logs are quiet. Resistivity rises slowly, from 25 to 38, when the sandstone becomes coarser.
- **Below 370 m** the logs jump at each coal seam. The coal is resistive, has a very high gamma-gamma because it is light, and a very low natural gamma because it holds almost no clay.
- **Between the seams** the sandstones come back, with the same logs as in the pumped zone. The question of this tutorial is there: do they also have the same K?

Missing values
--------------

.. code-block:: pycon

   >>> logs = ["resistivity", "gamma_gamma", "natural_gamma", "sp", "short_distance_gamma"]
   >>> layers[["thickness", *logs]].isna().sum()
   thickness               26
   resistivity              3
   gamma_gamma             96
   natural_gamma            0
   sp                       1
   short_distance_gamma     7
   dtype: int64
   >>> layers.loc[layers["gamma_gamma"].isna(), "borehole"].unique().tolist()
   ['H1104']

The logs are almost complete. The 96 missing values of gamma-gamma are all in one borehole, H1104, where this log does not exist. The first layers, mostly soils, have no thickness. :class:`~watex.MXS`
replaces a missing value by the usual one, so these layers are kept.

.. _tutorial-mxs-levels:

Level of the logs
-----------------

A log is useful for a model if the same number means the same thing in all the boreholes. Compare the usual values:

.. code-block:: pycon

   >>> layers.groupby("borehole")[["resistivity", "sp", "short_distance_gamma"]].median().round(1)
             resistivity    sp  short_distance_gamma
   borehole
   H1102            18.4  -4.1                 585.7
   H1104            22.8  -0.8                3802.5
   H1405            22.7 -12.4                 662.0
   H1602            21.0  -7.8                8917.5
   H2003            19.7  -6.6                 844.8
   H2601            23.8  -7.5                4923.2
   H2602            26.9 -10.4                4788.1
   H502             38.3  -2.8                6912.4
   H604             15.8  -2.9                6356.4
   H803             17.4 -24.0                 831.1
   H805             15.7 -10.3                4421.3

.. figure:: /images/tutorials/mxs/levels.png
   :alt: Range of the SP and of the short-distance gamma in each borehole.
   :align: center
   :width: 90%

   Half of the layers are inside each box, and 90 percent between the ends of its line. Orange: boreholes whose level is far from the others.

The rocks are the same in all the boreholes, but the SP of H803 is near -24, when the others are between -1 and -12. The short-distance gamma has two families: below 1000 in four boreholes, and above 3500 in the seven others. Such steps
usually come from the tool, its settings or the mud, not from the ground.

Keep this in mind for the rest of the study. With these logs, a model can recognize **the borehole** before it recognizes the rock. This is good to fill the gaps of a borehole that has a test, and useless in a
borehole that it has never seen. :doc:`prediction` measures both cases.

.. tip::

   For a new campaign, ask for the calibration of each tool, and use the same tool in all the boreholes. It costs nothing, and it decides what a model can do later.

Next: :ref:`tutorial-mxs-permeability`.
