.. _tutorial-mxs-permeability:

Pumped sections and classes of K
================================

K is what we want to predict. This page looks at how it was measured, because this decides how a prediction must be tested.

One value for a whole section
-----------------------------

A pumping test gives one K for all the layers between two depths. Group the layers by this value:

.. code-block:: pycon

   >>> import watex as wx
   >>> layers = wx.datasets.load_hongliu()
   >>> known = layers[layers["k"].notna()]
   >>> sections = known.groupby(["borehole", "k"], as_index=False).agg(
   ...     layers=("k", "size"),
   ...     top=("depth_top", "min"),
   ...     bottom=("depth_bottom", "max"),
   ... )
   >>> len(layers), len(known), len(sections)
   (1148, 382, 22)
   >>> sections[sections["borehole"].isin(["H502", "H604", "H803"])]
      borehole       k  layers     top  bottom
   10     H502  0.0310       3  327.57  369.71
   11     H502  0.0370       4  264.80  327.57
   12     H502  0.0540       6  197.12  264.80
   13     H604  0.0370      14  565.87  618.03
   14     H604  0.0410      16  529.25  565.87
   15     H604  0.0550      18  459.39  529.25
   16     H803  0.0955      14  662.37  705.12
   17     H803  0.1047      16  621.65  662.37
   18     H803  0.1440      18  577.61  621.65

One layer in three has a K. But there are only 22 different sections, so the model has 22 results to learn from, and not 382. A section also holds layers of coal and mudstone: their K in the table is the K of
the section, not the one of the coal.

Three classes
-------------

The paper predicts a class, and not a number. :func:`~watex.permeability_classes` uses its limits:

- **K1**, up to 0.01 m/d: very little water;
- **K2**, from 0.01 to 0.07 m/d;
- **K3**, above 0.07 m/d: the most permeable layers of the mine, where water can come in.

.. code-block:: pycon

   >>> sections["class"] = wx.permeability_classes(sections["k"])
   >>> sections["class"].value_counts().sort_index()
   class
   K1    5
   K2    9
   K3    8
   Name: count, dtype: int64
   >>> sections.groupby("borehole")["class"].unique()
   borehole
   H1102        [K2]
   H1104        [K3]
   H1405        [K1]
   H1602        [K1]
   H2003        [K1]
   H2601        [K1]
   H2602        [K1]
   H502         [K2]
   H604         [K2]
   H803         [K3]
   H805     [K2, K3]
   Name: class, dtype: object

.. figure:: /images/tutorials/mxs/permeability.png
   :alt: Permeability of each pumped section against its depth, with the three classes.
   :align: center
   :width: 85%

   Each bar is a pumped section, from its top to its bottom. The borehole is written beside its first section.

The figure teaches three things.

**K changes more between boreholes than inside one.** The values go from 0.0002 to 0.17 m/d, almost a thousand times more. But in one borehole, the sections are close. In ten boreholes out of eleven, all of them are in the same class. Only H805
has two classes, 0.060 m/d for its deepest section and 0.077 to 0.106 m/d above it.

**K decreases with depth inside a borehole.** In the six boreholes with several sections, the deepest one is always the least permeable. This is normal: the weight of the rocks closes the pores and the fractures.

**The depth alone does not give the class.** At 600 m, H2602 is in K1, H604 in K2 and H803 in K3.

.. code-block:: pycon

   >>> several = sections.groupby("borehole").filter(lambda s: len(s) > 1)
   >>> several.sort_values("top").groupby("borehole")["k"].agg(list)
   borehole
   H1102              [0.069, 0.058]
   H1104     [0.1731, 0.117, 0.1011]
   H502        [0.054, 0.037, 0.031]
   H604        [0.055, 0.041, 0.037]
   H803      [0.144, 0.1047, 0.0955]
   H805     [0.1064, 0.0769, 0.0598]
   Name: k, dtype: object

Consequence for the study
-------------------------

A borehole with one good test already says much about its other layers. A borehole without a test must be compared with eleven others, which is little. We will ask the model both questions, and we expect a better answer to the first one.

Next: :ref:`tutorial-mxs-groups`.
