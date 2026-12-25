.. _example-errors:

Errors in a field file
======================

The profiles of Tankesse, in Ivory Coast, were published as one table of 100 stations. It has a typing error, and nothing says that it
joins three lines. This study finds both, corrects the file, and shows what changes.

Reading as it is
----------------

WATex has the corrected table, with a ``line`` column. Go back to the published file: leave out this column, and put the wrong
number in its place again:

.. code-block:: pycon

   >>> import warnings
   >>> import numpy as np
   >>> import watex as wx
   >>> table = wx.datasets.load_tankesse()
   >>> raw = table.drop(columns="line")
   >>> raw.loc[raw["station"] == 980, "northing"] = 894887
   >>> with warnings.catch_warnings(record=True) as caught:
   ...     warnings.simplefilter("always")
   ...     erp = wx.ResistivityProfiling().fit(raw)
   >>> print(erp.station_, erp.resistivity_, erp.shape_, erp.type_)
   220.0 34.0 K EC
   >>> print(caught[0].message)
   The coordinates jump 4 time(s). The first jump is 131 m between stations 180 and 190. If the file joins several lines, read them one by one. An anomaly that crosses a jump is not real.

Always read a warning of a file. This one says that the coordinates jump, and a line on the ground cannot jump.

Steps between the stations
--------------------------

The stations are 10 m apart. Calculate the distance between the coordinates of each pair of neighbours:

.. code-block:: pycon

   >>> step = np.hypot(raw["easting"].diff(), raw["northing"].diff())
   >>> jumps = raw.assign(step=step.round())[step > 100]
   >>> jumps[["station", "easting", "northing", "step"]]
       station  easting  northing    step
   19      190   382805    896170   131.0
   68      680   382761    896178   282.0
   98      980   382705    894887  1012.0
   99      990   382704    895879   992.0

There are two kinds of jumps. At 190 and 680 m, the coordinates move once and stay: a new line starts there. At 980 m, they
move by 1 km and come back at the next station: this is one wrong number.

.. figure:: /images/examples/tankesse_errors.png
   :alt: A map of the stations with one of them far away, and the profile cut in three lines.
   :align: center
   :width: 100%

   Left: the stations on a map, with the wrong one alone at the bottom. Right: the resistivity, with the limits of the three
   lines and their best stations.

.. figure:: /images/examples/tankesse_steps.png
   :alt: Distance between neighbours along the file, with four high values.
   :align: center
   :width: 85%

   The distance to the station before. A new line makes one peak, and a wrong number makes two, one
   beside the other.

Correction
----------

The map shows one more thing: the second line turns sharply near 420 m. An anomaly that lies on both sides of this corner would not be real
either, but the best station, at 220 m, is far from it.

Compare the wrong station with its neighbours:

.. code-block:: pycon

   >>> raw.loc[raw["station"].between(960, 990), ["station", "northing"]]
       station  northing
   96      960    895908
   97      970    895899
   98      980    894887
   99      990    895879

The value is about 1000 m less than its neighbours: 894887 was written for 895887, which
is halfway between them. The author of the data confirmed it. Correct a copy, and keep the first
file as it is, with a note:

.. code-block:: pycon

   >>> clean = raw.copy()
   >>> clean.loc[clean["station"] == 980, "northing"] += 1000
   >>> step = np.hypot(clean["easting"].diff(), clean["northing"].diff())
   >>> clean["line"] = 1 + (step > 100).cumsum()
   >>> clean.groupby("line")["station"].agg(["min", "max", "size"])
         min  max  size
   line
   1       0  180    19
   2     190  670    49
   3     680  990    32

Best station of each line
-------------------------

.. code-block:: pycon

   >>> for name, line in clean.groupby("line"):
   ...     erp = wx.ResistivityProfiling().fit(line)
   ...     print(name, erp.station_, erp.resistivity_, erp.power_, erp.shape_, erp.type_)
   1 50.0 36.0 100.0 V EC
   2 220.0 34.0 80.0 C EC
   3 930.0 41.0 30.0 V NC

Read as one line, the file gave one place, 220 m. Cut in three, it gives a place for each line. The shape of the anomaly
at 220 m changes too, because its left side was on another line.

.. figure:: /images/examples/tankesse_anomaly.png
   :alt: The anomaly at 220 m, read in the whole file and in its own line.
   :align: center
   :width: 100%

   The anomaly at 220 m. The dashed line is the limit between two lines of the field. The band is the
   same, but the stations at its left belong to another line, and they change the shape from C to K.

Decision
--------

Measure a :ref:`sounding <guide-sounding>` at 50 m and at 220 m, which have the lowest resistivities. The station at 930 m is a single low value between two
normal ones: measure it again before you believe it.

.. tip::

   Three checks take five minutes on any file: the distance between neighbours, the smallest and the largest value, and the
   notes in ``fit_log_``.

:ref:`guide-profiling` explains the shapes and the types.

.. code-dropdown:: /../scripts/generate_example_errors_in_a_file.py
   :language: python
   :title: View the script of the figures on this page
