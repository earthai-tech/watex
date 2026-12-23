.. _tutorial-bagoue-boreholes:

Boreholes of the region
=======================

Gbalo has no borehole in our files. The region has 431, with the anomaly on which each one was placed and the flow that it gave. They can
teach a model what a good anomaly looks like. This page looks at them first, because a model never repairs a bad table.

Table
-----

The table comes with WATex:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> known = wx.datasets.load_bagoue()
   >>> known.shape
   (431, 12)
   >>> known.columns.tolist()
   ['borehole', 'easting', 'northing', 'power', 'magnitude', 'shape', 'type', 'sfi', 'ohmic_area', 'lwi', 'geology', 'flow']

The columns ``power``, ``magnitude``, ``shape``, ``type`` and ``sfi`` come from the profile, ``ohmic_area`` from the sounding, and
``lwi`` (level of the water inflow, m) and ``flow`` (m3/h) from the drilling.

Classes of flow
---------------

A village with a hand pump needs about 1 m3/h, an improved village system 3 m3/h, and a town 10 m3/h. The paper cuts
the flows at these needs:

.. code-block:: pycon

   >>> classes = wx.flow_classes(known["flow"])
   >>> pd.Series(classes).value_counts().sort_index().to_dict()
   {'FR0': 61, 'FR1': 153, 'FR2': 154, 'FR3': 63}

FR0 is dry, FR1 gives up to 1 m3/h, FR2 up to 3 and FR3 more. Half of the boreholes are in the two first classes: **one borehole out of two did
not give enough water for a village**. This is the reason of the whole study.

What a good anomaly looks like
------------------------------

.. code-block:: pycon

   >>> known.groupby(classes)[["power", "magnitude"]].median()
        power  magnitude
   FR0   50.0       33.0
   FR1   70.0       79.0
   FR2   99.0      138.5
   FR3  180.0      425.0

.. figure:: /images/tutorials/bagoue/boreholes.png
   :alt: Flow against the width of the anomaly, and the classes of flow by geology.
   :align: center
   :width: 100%

   Left: flow against the width of the anomaly, for the 431 boreholes. Right: share of each class in the four
   geologies.

The flow grows with the width and the height of the anomaly. The boreholes above 3 m3/h were placed on anomalies of 180 m, and the dry ones on
anomalies of 50 m. The geology counts too:

.. code-block:: pycon

   >>> share = pd.crosstab(known["geology"], classes, normalize="index")
   >>> share.round(2)
   col_0                    FR0   FR1   FR2   FR3
   geology
   GEOSYN. GRANITES        0.12  0.32  0.38  0.18
   GNEISS-MIGMATITES       0.11  0.31  0.47  0.11
   GRANITES                0.18  0.42  0.32  0.07
   VOLCANO-SEDIM. SCHISTS  0.05  0.21  0.39  0.35

In the volcano-sedimentary schists, 35 percent of the boreholes give more than 3 m3/h, and 5 percent are dry. In the granites, it is 7 and 18 percent.

Zeros that give the answer
--------------------------

Look at ``sfi`` and ``ohmic_area`` at the dry boreholes:

.. code-block:: pycon

   >>> dry = known["flow"] == 0
   >>> zero = known["sfi"] == 0
   >>> int(dry.sum()), int((dry & zero).sum()), int((~dry & zero).sum())
   (61, 60, 0)

Of the 61 dry boreholes, 60 have an ``sfi`` of exactly 0, and no other borehole has one. A profile measured before the drilling cannot know this. These zeros
were probably written after the drilling. A model that sees them does not predict a dry borehole: it reads the answer.

WATex warns about such a column when it learns from it. The next page trains the models with and without these two columns, and shows how much of the score
they explain.

Positions
---------

The authors changed the coordinates of the boreholes in the published files, to protect the villages. The table shows it:

.. code-block:: pycon

   >>> places = known.groupby(["easting", "northing"])
   >>> len(places), int(places.size().max())
   (294, 11)

There are 431 boreholes but only 294 places, and one place holds up to 11 boreholes with different anomalies. So a map of this
table is an illustration, and a distance between two boreholes means nothing. For the same reason, no borehole near Gbalo can be used to check our choice.

Next: :ref:`a model that learns from these boreholes <tutorial-bagoue-prediction>`.
