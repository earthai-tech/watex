.. _tutorial-agnibilekrou-axes:

Conductive axes and places to check
===================================

A fracture zone crosses several lines. :class:`~watex.ResistivityMap` finds the lows of each line, joins those that follow each
other, and compares each axis with random maps.

N'guessankro
------------

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> model = wx.ResistivityMap().fit("nguessankro_map.csv", ab=3000, mn=20)
   >>> columns = ["n_lines", "first_line", "last_line", "contrast", "chance", "direction"]
   >>> model.axes_[model.axes_["kind"] == "conductive"][columns].head(3).round(2)
      n_lines  first_line  last_line  contrast  chance  direction
   0        6      -500.0        0.0      1.80    0.05      75.64
   1        4       200.0      500.0      2.02    0.17      50.00
   2        3         0.0      200.0      2.41    0.25      50.00

The first axis crosses six lines, with a chance of 0.05: only 5 random maps out of 100 have an axis as strong. The two others have a chance of
0.17 and 0.25, so they are ideas to check.

.. code-block:: pycon

   >>> places = ["line", "station", "resistivity", "chargeability", "polarization", "chance"]
   >>> model.sites_[places].head(3).round(2)
       line  station  resistivity  chargeability polarization  chance
   0 -500.0    -30.0      2546.93           5.33       medium    0.05
   1  300.0   -490.0      1394.84           7.42       medium    0.17
   2    0.0    490.0      2452.99           3.86          low    0.25

The place on the first axis is almost twice as conductive as its sides, and its chargeability is medium for this map. On three of its
six lines, the axis follows the edge of the cemetery, where the stations stop. Its lines -500 and -400 are complete, so the place on line
-500 is the best known part of it.

Siakakro and Mossikro
---------------------

.. code-block:: pycon

   >>> siakakro = wx.ResistivityMap().fit("siakakro_map.csv", ab=3000, mn=20)
   >>> siakakro.sites_[places].head(3).round(2)
       line  station  resistivity  chargeability polarization  chance
   0 -400.0   -490.0     10444.93           1.21          low    0.18
   1 -400.0   -110.0     11248.97           3.76          low    0.19
   2 -500.0    390.0     11876.42           8.89         high    0.65
   >>> mossikro = wx.ResistivityMap().fit("mossikro_map.csv", ab=3000, mn=20)
   >>> mossikro.sites_[places].head(3).round(2)
       line  station  resistivity  chargeability polarization  chance
   0 -500.0   -410.0      4885.52           4.19       medium    0.28
   1  200.0     50.0      5843.48           3.74       medium    0.71
   2  500.0   -410.0      3892.89           2.74          low    0.84

No axis has a chance below 0.15. One is still useful: at Siakakro, the second axis crosses eight lines in the middle of the map, and it
polarizes little at line -400, station -110. **These two maps do not justify a borehole alone.** They say where to
measure next.

.. figure:: /images/tutorials/agnibilekrou/axes.png
   :alt: Three maps with their conductive and polarizable axes, the soundings and the boreholes.
   :align: center
   :width: 100%

   Conductive axes (dark) and polarizable axes (pink). The solid ones have a chance below 0.3, and the dashed ones can be luck. The orange triangles are the places to check. White squares: soundings. Black circles: boreholes.

Effect of the distance AB
-------------------------

Find the axes again with a shorter and with a longer distance:

.. code-block:: pycon

   >>> rows = {}
   >>> for village in ("nguessankro", "mossikro", "siakakro"):
   ...     for ab in (2000, 3000, 4000):
   ...         found = wx.ResistivityMap().fit(f"{village}_map.csv", ab=ab, mn=20)
   ...         rows[village, ab] = found.sites_.iloc[0][["line", "station", "chance"]]
   >>> pd.DataFrame(rows).T.astype(float).round(2)
                      line  station  chance
   nguessankro 2000    0.0    490.0    0.00
               3000 -500.0    -30.0    0.05
               4000 -500.0    -30.0    0.03
   mossikro    2000  500.0   -410.0    0.01
               3000 -500.0   -410.0    0.28
               4000 -500.0   -410.0    0.27
   siakakro    2000 -500.0   -390.0    0.06
               3000 -400.0   -490.0    0.18
               4000 -200.0   -190.0    0.17

With AB = 2000 m, two maps have an almost certain axis, and all three have their best place near the end of the lines. With 3000 m these axes
lose their certainty. They came mostly from the geometric factor, which makes both ends of each line too conductive when AB is too
short. Without this check, the program would have started with boreholes at the ends of the lines.

The axis in the south-west of N'guessankro is different. It is the best one with 3000 and with 4000 m, and it is the third one with 2000 m. It depends little
on this choice.

Comparison with the papers
--------------------------

- The paper of 2020 finds axes that go mostly from north-north-east to south-south-west. Those of WATex with a chance below 0.3 have directions of
  41 to 76 degrees, so a little more to the east.
- In its maps, the south-east of N'guessankro is the most conductive part. It is conductive here too, at the ends of lines 0 to 400.
- The papers also show many fractures from north-west to south-east, on satellite images and from the air. They run almost along the lines, and a
  survey sees badly what is parallel to its lines. So WATex does not draw them here, but they can exist.
