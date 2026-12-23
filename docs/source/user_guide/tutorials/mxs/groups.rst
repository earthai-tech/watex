.. _tutorial-mxs-groups:

Naive groups of aquifers
========================

Two layers in three have no K, but they have logs. The first half of MXS uses them all: it sorts the 1148 layers in groups that look alike, without looking at K. The paper calls them naive groups of aquifers (NGA).

Groups with K-Means
-------------------

:class:`~watex.MXS` makes the groups when it is fitted. ``min_agreement=0`` follows the paper in all cases:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> logs, k = wx.datasets.load_hongliu(return_X_y=True)
   >>> classes = wx.permeability_classes(k)
   >>> model = wx.MXS(n_groups=3, min_agreement=0, random_state=0).fit(logs, classes)
   >>> pd.Series(model.groups_).value_counts()
   1    622
   2    369
   3    157
   Name: count, dtype: int64
   >>> model.feature_names_in_.tolist()
   ['depth_top', 'strata', 'thickness', 'resistivity', 'gamma_gamma', 'natural_gamma', 'sp', 'short_distance_gamma']

``load_hongliu(return_X_y=True)`` already leaves out ``aquifer_group``, and the model leaves out the name of the borehole. Each log is put on the same scale before K-Means, or the gamma-gamma, with its thousands, would decide alone.

Number of groups
----------------

The geologists see five groups of aquifers at Hongliu. The paper tries five, looks at the curve below, and keeps three.

.. figure:: /images/tutorials/mxs/groups.png
   :alt: Scatter inside the groups against their number, and the layers on two principal components.
   :align: center
   :width: 100%

   A: the scatter inside the groups always falls when there are more of them. The circle is the choice of the paper. B: each point is a layer, on the two directions that show the most differences.

The curve bends slowly, without a sharp corner, so the number is a choice and not a result. Three has a practical advantage: with three classes of K, each group can be compared with a class. In B, group 3 is clearly apart. Groups 1 and 2
touch each other, and their limit is less certain.

Meaning of each group
---------------------

A group is only a number. It becomes useful when it has a geological name, so compare it with the rocks, which come from the cores:

.. code-block:: pycon

   >>> pd.crosstab(logs["strata"], model.groups_).loc[
   ...     ["coal", "mudstone", "siltstone", "fine-grained sandstone", "coarse-grained sandstone"]
   ... ]
   col_0                       1    2    3
   strata
   coal                       36    9  146
   mudstone                  101   68    4
   siltstone                 214  113    0
   fine-grained sandstone    141   81    2
   coarse-grained sandstone   37   32    0
   >>> columns = ["depth_top", "thickness", "resistivity", "gamma_gamma", "natural_gamma"]
   >>> logs[columns].groupby(model.groups_).median().round(1)
      depth_top  thickness  resistivity  gamma_gamma  natural_gamma
   1      565.9        1.7         22.5       1031.9           14.5
   2      203.4        7.4         18.6       1141.1           13.2
   3      527.6        1.0         31.4       5234.1            5.2

.. figure:: /images/tutorials/mxs/meaning.png
   :alt: Share of each rock in the groups, and usual logs of each group.
   :align: center
   :width: 100%

   A: where the layers of each rock go. B: the usual logs of the groups, compared with those of all the layers.

.. list-table::
   :header-rows: 1
   :widths: 14 30 56

   * - Group
     - Name
     - Reasons
   * - 1
     - Deep and thin layers
     - Near 570 m, less than 2 m thick, all the rocks except the coal
   * - 2
     - Shallow and thick layers
     - Near 200 m, more than 7 m thick, all the soils
   * - 3
     - Coal
     - 146 of its 157 layers are coal; very high gamma-gamma, very low natural gamma

K-Means found the coal without being told what coal is. This is a real success, and a good check of the logs. But it did not separate the sandstones from the siltstones, because their logs are too close. Groups 1 and 2 are
separated by depth and thickness first.

.. tip::

   Always do this table before using the groups. If no group has a name, change the features or the number of groups before going further.

Next: :ref:`tutorial-mxs-mixture`.
