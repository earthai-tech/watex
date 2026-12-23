.. _tutorial-bagoue-profiles:

Profiles and anomalies
======================

A borehole in hard rock gives water where the rock is fractured. A fractured and weathered zone holds water and
clay, so it conducts better than the rock beside it. On a profile, it is a low between two highs. This page finds
the best low of each line, and describes it with the numbers that the prediction needs. The method is explained in
:ref:`the chapter on profiles <guide-profiling>`.

One profile
-----------

Line 9 goes from east to west, across the conductive zone:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> lines = pd.read_csv("gbalo_profiles.csv")
   >>> line = lines[lines["line"] == 9]
   >>> erp = wx.ResistivityProfiling().fit(line)
   >>> print(erp.summary())
   Electrical resistivity profiling
     station      140 m
     resistivity  128 ohm.m
     power        100 m
     magnitude    122 ohm.m
     shape        W
     type         EC
     sfi          1.286

Without any option, WATex takes the lowest station that is inside the line, and follows the curve on both
sides up to the shoulders. The zone goes from station 60 to station 160:

.. code-block:: pycon

   >>> ax = erp.plot()

.. figure:: /images/tutorials/bagoue/line_9.png
   :alt: Resistivity along line 9, with the anomaly around station 140.
   :align: center
   :width: 85%

   Line 9. The vertical line is the station that was chosen, and the colored band is the anomaly.

Read the numbers one by one:

- ``power`` is the width of the anomaly. A width of 100 m is large: half of the boreholes of the region were
  placed on an anomaly of 80 m or less.
- ``magnitude`` is its height, from the lowest to the highest value (ohm.m).
- ``shape`` is W because there are two lows, at stations 120 and 140, with a small high between them. In the paper, W is
  the first choice among seven shapes.
- ``type`` is EC, a wide conductive zone of more than four times the distance between the electrodes MN. In
  the paper, it is the first choice among four types.
- ``sfi`` compares the width and the height of the anomaly with those of its lowest part. It is an
  index of fracturing.

All the profiles
----------------

The same treatment is applied to the seven lines that passed the checks:

.. code-block:: pycon

   >>> kept = lines[lines["line"] >= 5]
   >>> anomalies = {
   ...     f"L{number}": wx.ResistivityProfiling().fit(line)
   ...     for number, line in kept.groupby("line")
   ... }
   >>> table = pd.DataFrame(
   ...     {
   ...         name: [a.station_, a.resistivity_, a.power_, a.magnitude_, a.shape_, a.type_]
   ...         for name, a in anomalies.items()
   ...     },
   ...     index=["station", "resistivity", "power", "magnitude", "shape", "type"],
   ... ).T
   >>> table
       station resistivity  power magnitude shape  type
   L5     50.0       274.0   70.0      43.0     V    CP
   L6    280.0        80.0   40.0     121.0     C  CB2P
   L7     60.0       109.0   20.0     214.0     V    NC
   L8     20.0       129.0   30.0     150.0     V    NC
   L9    140.0       128.0  100.0     122.0     W    EC
   L10   170.0        80.0   40.0     113.0     V    NC
   L11    60.0        50.0   40.0     113.0     V    NC

.. figure:: /images/tutorials/bagoue/profiles.png
   :alt: The seven profiles with their anomalies.
   :align: center
   :width: 100%

   Lines 5 to 11 with the same vertical scale. The band is the anomaly that WATex found. The
   triangles are the soundings that the team made.

Three things are visible:

- **Line 5** is flat. Its low is only 43 ohm.m deep over 300 ohm.m, about 15 percent, close to the noise of a
  profile. Its numbers look good, but there is no real anomaly.
- **Lines 7 and 8** have very narrow lows of 20 and 30 m: one or two stations. A single station is
  easily wrong.
- **Lines 6, 9, 10 and 11** have clear lows of several stations. Line 9 has the widest one, and the only one with the first
  shape and the first type of the paper.

The lowest value is not always the best
---------------------------------------

Station 60 of line 11 is the lowest of the whole site: 50 ohm.m. The team made its first sounding there. But line 11 crosses line 10 and
line 8 at this place:

.. code-block:: pycon

   >>> def value(line, station):
   ...     """Read one station."""
   ...     here = (lines["line"] == line) & (lines["station"] == station)
   ...     return int(lines.loc[here, "resistivity"].iloc[0])
   >>> value(11, 60), value(10, 100), value(8, 160)
   (50, 132, 137)

The three stations are within 6 m, and the two others give more than twice as much. The sounding on
:ref:`the next page <tutorial-bagoue-soundings>` can decide, because its last electrodes repeat the
profile exactly.

Now look at the west end of lines 6 and 10:

.. code-block:: pycon

   >>> [value(6, station) for station in (270, 280, 290, 300)]
   [201, 80, 88, 102]
   >>> [value(10, station) for station in (150, 160, 170, 180)]
   [148, 140, 80, 166]

Station 290 of line 6 and station 170 of line 10 are 4 m apart. Both are low, 88 and 80 ohm.m, on two lines measured in two
directions. This low is real.

Your own station
----------------

A geophysicist often knows better than the lowest value: a village, a road or a sacred wood is in the way. ``station`` describes the
anomaly at your own choice:

.. code-block:: pycon

   >>> sounded = {"SE1": (11, 60), "SE2": (9, 120), "SE3": (10, 160), "SE4": (10, 80)}
   >>> for name, (number, station) in sounded.items():
   ...     line = lines[lines["line"] == number]
   ...     a = wx.ResistivityProfiling(station=station).fit(line)
   ...     print(name, f"line {number}", a.power_, a.magnitude_, a.shape_, a.type_)
   SE1 line 11 40.0 113.0 V NC
   SE2 line 9 70.0 95.0 K CP
   SE3 line 10 10.0 8.0 C NC
   SE4 line 10 30.0 80.0 V NC

These are the four places of the soundings. SE3 is not in the low itself but 10 m beside it: its width falls to 10 m. This matters
for the prediction, because the model learned from boreholes placed in the anomalies.

Next: :ref:`what is under these points <tutorial-bagoue-soundings>`.
