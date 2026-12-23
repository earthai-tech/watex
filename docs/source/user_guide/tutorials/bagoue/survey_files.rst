.. _tutorial-bagoue-files:

Files and checks
================

A study does not start with a model. It starts with the files of the field, and with a doubt: are the
values and the positions right? This page reads the two files of Gbalo, draws the lines on a map, and
uses the places where two lines meet to check the measurements.

Put the two files in your working folder:

- :download:`gbalo_profiles.csv <data/gbalo_profiles.csv>`: eleven resistivity profiles, one row for
  each station;
- :download:`gbalo_soundings.csv <data/gbalo_soundings.csv>`: four vertical soundings, one column for
  each.

Profiles
--------

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> lines = pd.read_csv("gbalo_profiles.csv")
   >>> lines.head(3)
      line  station  easting   northing  resistivity
   0     1        0   790599  1092762.0         1401
   1     1       10   790606  1092763.0         1326
   2     1       20   790616  1092763.0         1251

Each station has its line, its distance along the line (m), its coordinates (m) and its apparent
resistivity (ohm.m). The profiles were measured with a Schlumberger array: AB = 200 m and MN = 20 m. Such an
array mixes the ground from the surface to a few tens of metres. A low value is therefore a sign, and not
yet a depth.

One line of summary for each profile shows what the site looks like:

.. code-block:: pycon

   >>> lines.groupby("line")["resistivity"].agg(["size", "min", "median", "max"])
         size   min  median   max
   line
   1       19  1101  1443.0  4889
   2       10  1101  1443.0  1754
   3       16   825  1273.0  1591
   4       16  1055  1152.5  1325
   5       16   274   308.0   342
   6       32    80   200.0   331
   7       18   109   173.0   523
   8       25   129   190.0   373
   9       23   128   188.0   263
   10      20    80   138.0   193
   11      15    50   138.0   168

There are three groups. Lines 6 to 11 are between 50 and 523 ohm.m. Line 5 is close to 300 ohm.m
everywhere. Lines 1 to 4 are above 800 ohm.m, as over rock that is close to the surface. The map says
where they are:

.. figure:: /images/tutorials/bagoue/map_of_lines.png
   :alt: Map of the eleven profiles, colored by their resistivity, with the four soundings.
   :align: center
   :width: 100%

   Top: all the lines, 700 m from west to east. Bottom: the west of the site, where lines 6 to 11 cross
   each other. Violet and blue are the low resistivities, and yellow the high ones. The triangles are the four soundings.

The resistive lines are all in the east, and the conductive ones in the west. The team measured six
lines there, and only five on the rest of the site. One station of line 4 is far from the others, so its position is wrong.

Values that were not measured
-----------------------------

Look at the first line station by station:

.. code-block:: pycon

   >>> first = lines[lines["line"] == 1]["resistivity"]
   >>> first.diff().iloc[1:14].astype(int).tolist()
   [-75, -75, -75, -75, 46, -2, 224, 37, 37, 37, 37, 37, 37]

A real ground does not go up by exactly 37 ohm.m seven times. Most of these values are on a straight line between a few
points, so they were probably filled in, and not measured. The function below counts such equal steps in
each line:

.. code-block:: pycon

   >>> def equal_steps(values):
   ...     """Count the steps that repeat the one before."""
   ...     steps = values.diff().dropna()
   ...     return int((steps == steps.shift()).sum())
   >>> lines.groupby("line")["resistivity"].apply(equal_steps).to_dict()
   {1: 8, 2: 0, 3: 4, 4: 1, 5: 3, 6: 0, 7: 0, 8: 1, 9: 0, 10: 0, 11: 0}

Lines 6 to 11 have almost none: they look like real measurements. Lines 1, 3 and 5 have several. Line 5 has
small whole steps, so three of them can be chance. Lines 1 to 4 are both resistive and
doubtful, so this study does not choose a point on them.

.. tip::

   Do this test on every old file. A profile that was completed by hand has a smooth anomaly, and a
   smooth anomaly looks very convincing.

Lines that meet
---------------

In the west, the lines cross. At a crossing, two lines measure almost the same ground, in two directions.
Their values should be close. The next lines find all the stations of two different lines that are less than
2.5 m apart:

.. code-block:: pycon

   >>> west = lines[lines["line"] >= 6]
   >>> pairs = west.merge(west, how="cross", suffixes=("", "_b"))
   >>> east = pairs["easting"] - pairs["easting_b"]
   >>> north = pairs["northing"] - pairs["northing_b"]
   >>> near = (east**2 + north**2) ** 0.5 < 2.5
   >>> pairs = pairs[near & (pairs["line"] < pairs["line_b"])]
   >>> pairs = pairs.reset_index(drop=True)
   >>> pairs[["line", "station", "line_b", "station_b"]].assign(
   ...     first=pairs["resistivity"], second=pairs["resistivity_b"]
   ... )
      line  station  line_b  station_b  first  second
   0     6      240       7         30     99     160
   1     6      280      10        160     80     140
   2     7       40      11         30    148     146
   3     8      160      11         70    137     130
   4     9      120      10         40    135     110
   5     9      140      11        120    128      93

Three crossings agree within 25 percent, and the others within a factor of 1.8. This is normal: the array
sees 200 m of ground, and each line sees it in its own direction. So a difference
below a factor of two between two stations of different lines says little here. The same table
is used at the end of the study, to confirm the drilling points.

.. note::

   The crossings also check the units. In WATex, :func:`~watex.datasets.load_gbalo` gives lines 2
   and 3, which are lines 10 and 11 of this file, with values ten times higher from station 100 to station
   440. The crossings and the soundings agree with the values of this file. Use this file for a study of
   the site. The dataset of the package stays as it was published, because old results depend on it.

Next: :ref:`the anomalies of each line <tutorial-bagoue-profiles>`.

.. code-dropdown:: /../scripts/prepare_tutorial_bagoue.py
   :language: python
   :title: View the script that makes the two files from the archive
