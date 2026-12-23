.. _tutorial-agnibilekrou-soundings:

Soundings and depth of the rock
===============================

The maps do not give any depth. The team made ten soundings in the three villages, with AB/2 up to 200 or 300 m, and four in other places.

Curves
------

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> soundings = wx.read_soundings("soundings.csv")
   >>> len(soundings)
   14

.. figure:: /images/tutorials/agnibilekrou/soundings.png
   :alt: Ten sounding curves with the models of WATex.
   :align: center
   :width: 100%

   The ten soundings of the three villages (points), with the curves of WATex for three layers (orange) and four layers (blue).

Most curves go down or stay flat, then rise: solid rock is under a weathered zone. The points do not lie on one smooth curve. At some AB/2, the
team changed MN and measured twice, and the two values differ by 10% or more. So the models use an error of 10%.

Depth of the solid rock
-----------------------

Several models give the same curve. To see what is really known, change the number of layers, and look at the depth of the
last one:

.. code-block:: pycon

   >>> villages = ("Siakakro", "N'guessankro", "Mossikro")
   >>> rows = {}
   >>> for name, curve in soundings.items():
   ...     if name.startswith(villages):
   ...         models = {n: wx.VerticalSounding(n_layers=n, error=0.1).fit(curve) for n in (3, 4)}
   ...         rows[name] = {
   ...             **{f"rock_{n}": m.thickness_.sum() for n, m in models.items()},
   ...             **{f"misfit_{n}": m.misfit_ for n, m in models.items()},
   ...         }
   >>> pd.DataFrame(rows).T.round(0).astype(int)
                     rock_3  rock_4  misfit_3  misfit_4
   Mossikro SE1          16      12         9         8
   Mossikro SE2          16      41         9         6
   Mossikro SE3           8      85        11        10
   Mossikro SE4          10      56        15        12
   N'guessankro SE1     120      64        10         9
   N'guessankro SE2      82      29         8         7
   N'guessankro SE3      85      36        12        10
   Siakakro SE1          31      16        15        13
   Siakakro SE2          38      39        13         9
   Siakakro SE3          39      23         7         7

The columns ``rock_3`` and ``rock_4`` are the depths in metres with three and four layers, and the two others are the misfits in percent. The
depth can change by a factor of up to ten, with almost the same misfit. **These curves do not fix the depth of the rock by themselves.**

Help of the boreholes
---------------------

The third paper of :doc:`overview` joins the soundings and the logs of the boreholes. It gives a weathered zone of about 33 m at Siakakro, 45 m at N'guessankro and 50 m at
Mossikro. The nearest boreholes agree:

.. code-block:: pycon

   >>> boreholes = wx.read_boreholes("boreholes.csv", west=True).set_index("site")
   >>> boreholes.loc[["SIAKAKRO F1", "SIAKAKRO F2", "BROUKRO F1"], ["weathered", "depth", "flow"]]
                weathered  depth  flow
   site
   SIAKAKRO F1       27.0  91.38  0.46
   SIAKAKRO F2       32.0  86.00  0.50
   BROUKRO F1        42.0  74.91  0.80

At Siakakro, the weathered zone of the two boreholes is 27 and 32 m thick. BROUKRO F1 is at the edge of the map of Mossikro, with 42 m. So the last
page uses the depths of the paper, with a margin of 10 m.

This is a good habit: a borehole beside a sounding is worth more than one more layer in the model.

.. seealso::

   :ref:`guide-sounding` explains the layers, their intervals and their equivalence.
