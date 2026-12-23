.. _tutorial-bagoue-drilling:

Points to drill
===============

Everything is ready: the anomalies, the layers and a model of the flow. This page ranks the candidate points of Gbalo, checks if the ranking resists our doubts, and writes a proposal that a drilling team can use.

Candidates
----------

Five points come out of the previous pages: three of the soundings, and the two lows of the profiles that a second line confirms. SE3 is not in the list, because the low of line 10
is only 10 m beside it.

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> lines = pd.read_csv("gbalo_profiles.csv")
   >>> points = {
   ...     "SE1": (11, 60),
   ...     "SE2": (9, 120),
   ...     "SE4": (10, 80),
   ...     "Low of line 9": (9, 140),
   ...     "Low of line 10": (10, 170),
   ... }
   >>> surveys = {
   ...     name: [
   ...         wx.ResistivityProfiling(station=station).fit(
   ...             lines[lines["line"] == number]
   ...         )
   ...     ]
   ...     for name, (number, station) in points.items()
   ... }
   >>> sites = wx.collect_features(surveys)
   >>> sites[["power", "magnitude", "shape", "type"]]
                   power  magnitude shape type
   SE1              40.0      113.0     V   NC
   SE2              70.0       95.0     K   CP
   SE4              30.0       80.0     V   NC
   Low of line 9   100.0      122.0     W   EC
   Low of line 10   40.0      113.0     V   NC

:func:`~watex.collect_features` writes one row for each point, with the columns that the model knows.

Ranking
-------

The model also needs the geology, and our files do not give the one of Gbalo. Take the most frequent one of the region, granite, and test the others after:

.. code-block:: pycon

   >>> known = wx.datasets.load_bagoue()
   >>> study = wx.GroundwaterExploration(
   ...     features=["power", "magnitude", "shape", "type", "geology"],
   ...     minimum_flow=1.0,
   ...     random_state=0,
   ... ).fit(known)
   >>> ranking = study.predict(sites.assign(geology="GRANITES"))
   >>> ranking[["rank", "chance", "flow", "low", "high"]].round(2)
                   rank  chance  flow   low  high
   site
   Low of line 9      1    0.66  1.54  0.54  2.54
   SE2                2    0.41  1.11  0.28  1.95
   SE1                3    0.20  0.80  0.08  1.52
   Low of line 10     4    0.20  0.80  0.08  1.52
   SE4                5    0.00  0.11  0.00  0.57

.. figure:: /images/tutorials/bagoue/ranking.png
   :alt: Expected flow of the five points in four geologies.
   :align: center
   :width: 95%

   Expected flow of each point, in the four geologies of the region. The bar is the 90 percent interval for granite. The dashed line is the need of a village, 1 m3/h.

The low of line 9 is first, because its anomaly is the widest. It is also the first choice with the rules of the paper, without any model: shape W and type EC. The three
narrow lows have at most one chance out of five.

Unknown geology
---------------

A choice that depends on something unknown is weak. So ask the same question with each geology:

.. code-block:: pycon

   >>> chances = pd.DataFrame(
   ...     {
   ...         name: study.predict(sites.assign(geology=name))["chance"]
   ...         for name in known["geology"].unique()
   ...     }
   ... )
   >>> chances.agg(["min", "max"], axis=1).loc[ranking.index].round(2)
                    min   max
   site
   Low of line 9   0.66  0.78
   SE2             0.41  0.47
   SE1             0.15  0.20
   Low of line 10  0.15  0.20
   SE4             0.00  0.00

The first point stays first in the four geologies, and its chance goes from 66 to 78 percent. The geology changes the numbers, and not the choice.

Second model
------------

A different kind of model should give the same first point:

.. code-block:: pycon

   >>> other = wx.GroundwaterExploration(
   ...     "ridge",
   ...     features=["power", "magnitude", "shape", "type", "geology"],
   ...     minimum_flow=1.0,
   ...     random_state=0,
   ... ).fit(known)
   >>> second = other.predict(sites.assign(geology="GRANITES"))
   >>> second[["rank", "chance", "flow"]].round(2)
                   rank  chance  flow
   site
   Low of line 9      1    0.61  1.42
   SE2                2    0.42  1.01
   SE1                3    0.03  0.20
   Low of line 10     4    0.03  0.20
   SE4                5    0.00  0.00

The order is the same with a simple linear model. The narrow lows, SE1, SE4 and line 10, get an even smaller chance.

Decision
--------

The model sees only the profile. The decision joins it with the soundings and the crossings:

.. list-table::
   :header-rows: 1
   :widths: 22 26 26 26

   * - Point
     - Profile and crossing
     - Sounding
     - Decision
   * - **1. Line 9, station 140**
     - Widest anomaly, 100 m. Line 11 crosses it 2 m away and is low too (93 ohm.m)
     - SE2, 18 m away: conductive to 37 m
     - Drill first
   * - **2. Line 10, station 170**
     - Low of 80 ohm.m, confirmed by line 6 (88 ohm.m at 4 m)
     - SE3, 9 m away: conductive to 36 m, largest ohmic area
     - Measure again, then decide
   * - Line 9, station 120 (SE2)
     - Same anomaly as point 1
     - Thickest conductive layer
     - Use instead of point 1 if the access is bad
   * - Line 10, station 80 (SE4)
     - Low of 95 ohm.m, narrow
     - Thin conductive layer
     - Reserve
   * - Line 11, station 60 (SE1)
     - Low of 50 ohm.m that nothing confirms
     - Thin conductive layer
     - Do not drill

.. figure:: /images/tutorials/bagoue/decision.png
   :alt: Map of the west of Gbalo with the two proposed points.
   :align: center
   :width: 85%

   The west of the site. The two stars are the proposed points, about 100 m apart. The circles are the points that were left.

The coordinates of the two points, in the system of the files:

.. code-block:: pycon

   >>> for number, station in [(9, 140), (10, 170)]:
   ...     here = lines[(lines["line"] == number) & (lines["station"] == station)]
   ...     print(number, station, here["easting"].iloc[0], here["northing"].iloc[0])
   9 140 790249 1093099.0
   10 170 790187 1093022.0

The two points test two different zones. But the model gives only 20 percent to the second one, because its low is narrow. The sounding is better than the profile there, so the
point deserves a new measurement, and not yet a borehole. A borehole at SE2 after a failure at point 1 would test the same zone again.

Depth
-----

At both points, the conductive zone ends near 37 m, with an interval from about 20 to 60 m at SE2. The water of a hard rock is often at the base of the weathered zone and in the first
fractures under it. A borehole must therefore pass this base and enter the rock. We propose:

- **a planned depth of 65 m**: 37 m of weathered zone and about 30 m of rock. These 30 m are our choice, and not a result of the soundings;
- the change from soft to hard rock noted by the driller, because it corrects the depth of the soundings;
- a stop at 65 m if there is no water inflow, and no second borehole before the measurements below.

What the proposal is worth
--------------------------

.. code-block:: pycon

   >>> first = ranking.iloc[0]
   >>> print(f"{first['chance']:.0%} chance, {first['flow']:.1f} m3/h")
   66% chance, 1.5 m3/h

About two chances out of three to pass the need of a village, and one out of three to miss it. This is better than the average of the region, where one borehole out of two passes. It is not a promise.

Before the machine comes, one day in the field improves the choice:

1. make a sounding at station 140 of line 9 and another at station 170 of line 10, with AB/2 up to 150 m, so that the rock is really seen;
2. measure station 60 of line 11 again;
3. ask the geology of the village, and look for a fracture in the outcrops along the direction from point 1 to point 2;
4. test the water of the first borehole, and make a :ref:`pumping test <guide-pumping>`. One borehole gives a flow. A test gives the flow that can be kept.

.. important::

   This tutorial shows a method on real measurements. The result of a borehole at these points is not known to us, and the published
   coordinates are not the real ones. Do not use this page to place a borehole.

Complete study in one script
----------------------------

The script below repeats the study, from the two files to the ranking, and writes the table of the points. Change the names of the files and the list ``POINTS`` to use it on your own site:

.. code-dropdown:: /../scripts/study_bagoue.py
   :language: python
   :title: View the complete script

.. code-dropdown:: /../scripts/generate_tutorial_bagoue.py
   :language: python
   :title: View the script of the figures of this tutorial
