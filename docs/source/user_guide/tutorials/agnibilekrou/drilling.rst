.. _tutorial-agnibilekrou-drilling:

Places and depths to drill
==========================

The last page joins the maps, the soundings and the boreholes in one program.

Places
------

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> villages = {"N'guessankro": "nguessankro", "Siakakro": "siakakro", "Mossikro": "mossikro"}
   >>> rows = []
   >>> for name, file in villages.items():
   ...     model = wx.ResistivityMap().fit(f"{file}_map.csv", ab=3000, mn=20)
   ...     rows.append(model.sites_.assign(village=name))
   >>> places = pd.concat(rows)
   >>> places = places[places["chance"] <= 0.3].reset_index(drop=True)
   >>> columns = ["village", "line", "station", "contrast", "polarization", "chance"]
   >>> places[columns].round(2)
           village   line  station  contrast polarization  chance
   0  N'guessankro -500.0    -30.0      1.87       medium    0.05
   1  N'guessankro  300.0   -490.0      2.41       medium    0.17
   2  N'guessankro    0.0    490.0      2.41          low    0.25
   3      Siakakro -400.0   -490.0      1.55          low    0.18
   4      Siakakro -400.0   -110.0      1.37          low    0.19
   5      Mossikro -500.0   -410.0      1.38       medium    0.28

One place has a chance of 0.05. The others are ideas, and four of them are at the ends of the lines.

Depths
------

The depth is that of the solid rock, on the page :doc:`soundings`, plus the part of the rock where 80% of the boreholes in schist found water:

.. code-block:: pycon

   >>> boreholes = wx.read_boreholes("boreholes.csv", west=True)
   >>> schist = boreholes[boreholes["formation"].str.contains("SCHISTE")]
   >>> below = wx.InflowDepth(below="weathered").fit(schist)
   >>> rock = pd.Series({"N'guessankro": 45, "Siakakro": 33, "Mossikro": 50})
   >>> (rock + below.depth_).round().astype(int)
   N'guessankro    83
   Siakakro        71
   Mossikro        88
   dtype: int64

Plan 80 to 90 m at N'guessankro and at Mossikro, and 70 to 75 m at Siakakro. Half of the boreholes would already have water 16 m higher, so the team can stop
earlier if the flow is enough.

Program
-------

.. figure:: /images/tutorials/agnibilekrou/decision.png
   :alt: Satellite map of N'guessankro with its lines, its conductive axes and the numbered places.
   :align: center
   :width: 85%

   N'guessankro. The first place is on line -500. The two others are at the ends of the lines.

.. list-table::
   :header-rows: 1
   :widths: 8 30 34 28

   * - Order
     - Place
     - Reason
     - Work
   * - 1
     - N'guessankro, line -500, station -30
     - Its axis crosses six lines, and it is the best with AB = 3000 and 4000 m
     - One sounding on the place, then a borehole of 80 to 90 m
   * - 2
     - Siakakro, line -400, station -110
     - Eight lines in the middle of the map, also with AB = 4000 m, and little polarization. The contrast is small.
     - A line of electrodes across the axis, with IP. Drill only if it shows the zone.
   * - 3
     - N'guessankro, line 0, station 490, and line 300, station -490
     - The most conductive places of the village, but at the ends of the lines
     - Lines 0 to 400 longer by 200 m on both sides
   * - 4
     - Mossikro, lines -500 to 0, near station -450
     - Conductive, but at the ends of the lines, and the map is noisy
     - Longer lines to the north-west, with a stronger current

What can be promised
--------------------

- **The flow is not predicted.** In this schist, one borehole out of two gives more than 1 m³/h. No old borehole stands on one of the
  proposed places, so the data cannot say how much better they are.
- **The depth has a margin of 10 m at least.** It uses soundings made several hundred metres from the places. A sounding on the place itself
  replaces this number.
- **A conductive zone can be clay.** The chargeability of the first place is medium, so clay is possible. The sounding will help to know.

Then test the borehole: :ref:`a pumping test <guide-pumping>` says which flow it can keep. With the first results, start this page again: each new borehole on
an axis makes the next choice better.

Complete study
--------------

This script does all the steps, and writes the tables. Change the names of the files to use it on your own survey.

.. literalinclude:: /../scripts/study_agnibilekrou.py
   :language: python
