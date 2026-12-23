.. _quickstart:

A first study
=============

A village needs a borehole. The team has measured a line of 15 stations near the
houses, then a sounding. This page goes from these two surveys to the decision, and
every object that you meet works in the same way: create it, call ``fit``, read the
results.

Place of the borehole
---------------------

The line belongs to the example data of WATex. With your own file, write its path
instead:

.. code-block:: pycon

   >>> import watex as wx
   >>> line = wx.datasets.load_gbalo(line=3)
   >>> erp = wx.ResistivityProfiling().fit(line)
   >>> print(erp.summary())
   Electrical resistivity profiling
     station      360 m
     resistivity  50 ohm.m
     power        40 m
     magnitude    113 ohm.m
     shape        V
     type         NC
     sfi          1.205

The most conductive station is at 360 m. The resistivity falls there to 50 ohm.m,
in a ground that is mostly above 130. This is what a fracture with water looks like,
though clay can look the same.

.. code-block:: pycon

   >>> ax = erp.plot()

.. figure:: /images/erp_gbalo_line3.png
   :alt: A resistivity profile with its anomaly and the drilling station.
   :align: center
   :width: 80%

   The anomaly is the shaded band, and the triangle is the station to drill.

Depth of the borehole
---------------------

The sounding tells what the drill will cross:

.. code-block:: pycon

   >>> sounding = wx.datasets.load_gbalo("ves", sounding="SE1")
   >>> ves = wx.VerticalSounding(n_layers=3).fit(sounding)
   >>> print(ves.summary())
   Vertical electrical sounding
     resistivity  993.7, 43.27, 4416 ohm.m
     thickness    5.493, 25.93 m
     depth        5.493, 31.42 m
     misfit       13.83 %
     ohmic_area   454.6 ohm.m2
     ohmic_ratio  0.06556
     (layer 1: 95% interval 874 to 1130 ohm.m, 4.94 to 6.11 m thick)
     (layer 2: 95% interval 24.3 to 77 ohm.m, 13.3 to 50.7 m thick)
     (layer 3: 95% interval 53.5 to 365000 ohm.m)
     (note: The model misses the data by 14 percent, more than the 5 percent expected. Try n_layers=4.)

Under 5 m of dry ground, a conductive one goes down to about 31 m, and a resistive
rock follows. Look at the misfit too. At 14 percent, three flat layers do not explain
this sounding well, so the depths are only indicative. WATex says so in the note.

Flow of the borehole
--------------------

Known boreholes of the region answer better than the two surveys alone. Bagoue has
431, with the same measurements. A model learns from those that gave water, and
gives a chance to pass 1 m3/h at a new site:

.. code-block:: pycon

   >>> known = wx.datasets.load_bagoue()
   >>> known = known[known["flow"] > 0]
   >>> study = wx.GroundwaterExploration(
   ...     features=["power", "magnitude", "shape", "type"],
   ...     minimum_flow=1.0,
   ...     random_state=0,
   ... ).fit(known)
   >>> site = wx.collect_features({"our village": [erp]})
   >>> site = site.rename_axis("site").reset_index()
   >>> study.predict(site)[["chance", "flow", "low", "high"]].round(2)
                chance  flow   low  high
   site
   our village    0.11   0.7  0.06  1.33

The model expects about 0.7 m3/h, between 0.1 and 1.3, and only 11 chances out of 100 to
pass 1 m3/h. The anomaly is sharp but small: boreholes on such a ``magnitude`` gave little. Read this with its condition: every borehole of the lesson gave water. The
model says how much to expect if the fracture holds water, not whether it does. It
also knows nothing of the sounding, because the last call used the profile only.

The decision depends on the need. For a hand pump, this flow can be enough: drill at 360 m, expect
the hard rock near 30 m, and plan a :ref:`pumping test <guide-pumping>`, because the flow of the first
hour is not the flow of the year. For more people, measure other lines before you drill.

The same pattern everywhere
---------------------------

You have now used the whole interface:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - You write
     - You get
   * - ``method.fit(data)``
     - The fitted object. ``data`` is a path or a table
   * - ``method.summary()``
     - The results with their units, their intervals and the notes
   * - ``method.station_``
     - One result. All of them end with an underscore
   * - ``method.fit_log_``
     - What WATex decided for you, and what to check
   * - ``method.plot()``
     - A matplotlib figure that you can change
   * - ``method.to_frame()``
     - The results as a row of a table

Continue with :ref:`your own files <field-files>`, or with the chapter of your
method in the :ref:`user guide <user-guide>`.
