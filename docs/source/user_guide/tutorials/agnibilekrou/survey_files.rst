.. _tutorial-agnibilekrou-files:

Survey files and checks
=======================

The three maps were measured with the rectangle gradient array. A and B stay far away, and only M and N move along eleven
parallel lines, 100 m apart, with a station every 20 m.

One map
-------

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> raw = pd.read_csv("nguessankro_map.csv")
   >>> raw.columns.tolist()
   ['Profils', 'Stations', 'Vp', 'I', 'Sp', 'Chg', 'ResCalc', 'Easting', 'Northing']
   >>> survey = wx.read_gradient(raw, ab=3000, mn=20)
   >>> survey[["line", "station", "resistivity", "chargeability"]].head(3).round(1)
      line  station  resistivity  chargeability
   0  -500   -490.0       5700.1            9.7
   1  -500   -470.0       5809.3            6.8
   2  -500   -450.0       8492.4            3.0
   >>> len(raw), len(survey)
   (595, 490)

WATex found the French names of the columns by itself. The file has 595 rows and the survey 490 stations: the log says why.

.. code-block:: pycon

   >>> notes = [n for n in survey.attrs["log"] if not n.startswith("Column")]
   >>> for note in notes[:2]:
   ...     print("-", note)
   - 96 row(s) written twice were removed.
   - 9 station(s) have several different readings, and the first one was kept. Line and station: -500, -410; -500, -290; -500, -110....

These notes explain the missing rows. Most of them were simply written twice, so nothing is lost. Nine stations have two
*different* readings. WATex kept the first one, but only the field book can say which one is right.

Distance AB
-----------

The resistivity depends strongly on AB, so it is the first thing to check. The paper gives AB/2 = 1500 m, so AB = 3000 m. The file also has a column of
resistivities, ``ResCalc``. Which distance does it fit?

.. code-block:: pycon

   >>> for ab in (2000, 3000):
   ...     log = wx.read_gradient(raw, ab=ab, mn=20).attrs["log"]
   ...     print(ab, next(n for n in log if "computed again" in n))
   2000 The resistivity was computed again. It is 1 times the one of the file, in the median.
   3000 The resistivity was computed again. It is 2.2 times the one of the file, in the median.

This column fits a shorter AB, of 2000 m. The voltages can say which distance is right. Over an even ground, the voltage must grow towards the ends of a line, near A and B. With
AB = 2000 m, it should be 2.1 times higher at 490 m than in the middle, and 1.4 times higher with 3000 m. Look at the three maps:

.. code-block:: pycon

   >>> villages = ["siakakro", "nguessankro", "mossikro"]
   >>> surveys = {v: wx.read_gradient(f"{v}_map.csv", ab=3000, mn=20) for v in villages}
   >>> growth = {}
   >>> for v, s in surveys.items():
   ...     size = s["voltage"].abs() / s["current"]
   ...     away = s["station"].abs()
   ...     growth[v] = size[away >= 400].median() / size[away <= 100].median()
   >>> pd.Series(growth).round(2).to_dict()
   {'siakakro': 1.08, 'nguessankro': 1.29, 'mossikro': 1.29}

The voltage grows by a factor of 1.1 to 1.3 on the three maps, and never doubles. So they confirm the distance of the paper. WATex makes this check too, and writes it
in the log of two of them when it reads them with AB = 2000 m:

.. code-block:: pycon

   >>> short = wx.read_gradient("mossikro_map.csv", ab=2000, mn=20)
   >>> print(short.attrs["log"][-1])
   The voltage does not grow towards the ends of the lines as AB = 2000 m needs, so the resistivity falls there. This can be the ground, or a real AB that is longer. Check `ab` before you trust a low at the ends.

This tutorial therefore computes the resistivities again with **AB = 3000 m**. :doc:`axes` shows how much this matters.

Negative voltages
-----------------

.. code-block:: pycon

   >>> rows = {
   ...     v: {
   ...         "stations": len(s),
   ...         "negative": int((s["voltage"] < 0).sum()),
   ...         "low_mV": s["voltage"].abs().quantile(0.05),
   ...     }
   ...     for v, s in surveys.items()
   ... }
   >>> pd.DataFrame(rows).T.round(1)
                stations  negative  low_mV
   siakakro        509.0       8.0    10.5
   nguessankro     490.0      17.0     1.3
   mossikro        544.0     176.0     5.0

At Mossikro, one voltage out of three is negative. M and N were probably exchanged at these stations, because the size of the
voltage follows that of the neighbours:

.. code-block:: pycon

   >>> field = pd.read_csv("mossikro_map.csv")
   >>> field["size"] = field["Vp"].abs() / field["I"]
   >>> field.groupby(field["Vp"] < 0)["size"].median().round(1)
   Vp
   False    18.3
   True     22.3
   Name: size, dtype: float64

The two groups have almost the same median, so WATex uses the size and keeps the stations. The sign should still be asked to
the team: an instrument also writes a wrong sign when its signal is weak.

Missing stations
----------------

Eleven lines of 50 stations should give 550 of them. At N'guessankro, sixty are missing in one block:

.. code-block:: pycon

   >>> {int(n): len(s) for n, s in survey.groupby("line")}
   {-500: 50, -400: 50, -300: 29, -200: 32, -100: 30, 0: 50, 100: 49, 200: 50, 300: 50, 400: 50, 500: 50}

A cemetery and a sacred wood lie there, so the team could not measure. The maps leave this place empty, and nobody will drill there.

.. seealso::

   :ref:`guide-profiling-map` explains the geometric factor, and how to read a gradient file.
