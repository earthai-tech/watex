.. _guide-borehole-ore:

Boreholes for ore
=================

Boreholes for ore are often inclined, and their samples go to a laboratory. Before a tonnage, four questions come: is the sample in the right place, where are the rich parts, was the core
complete, and is the laboratory right?

The files are invented: nine boreholes through a vein of quartz with copper and gold, in :download:`ore_collars.csv <data/ore_collars.csv>`,
:download:`ore_directions.csv <data/ore_directions.csv>`, :download:`ore_rocks.csv <data/ore_rocks.csv>`, :download:`ore_assays.csv <data/ore_assays.csv>`,
:download:`ore_core.csv <data/ore_core.csv>` and :download:`ore_controls.csv <data/ore_controls.csv>`.

.. code-block:: pycon

   >>> import watex as wx
   >>> holes = wx.Boreholes(
   ...     {
   ...         "rocks": "ore_rocks.csv",
   ...         "assays": "ore_assays.csv",
   ...         "core": "ore_core.csv",
   ...     },
   ...     collars="ore_collars.csv",
   ...     directions="ore_directions.csv",
   ... )
   >>> holes
   Boreholes(9 boreholes, 1710 m, tables: rocks, assays, core)
   >>> print(holes.log[6])
   assays: 111 values of 'Au' under a limit, such as '<0.05', became half of it. The limits are in 'Au_limit'.

A laboratory writes ``<0.05`` when a grade is too low to measure. WATex uses half of the limit, says it, and keeps the limit in its own column.

.. _guide-borehole-place:

Places of the samples
---------------------

A long borehole bends. With the directions measured down the hole, :meth:`~watex.Boreholes.locate` follows it by arcs of a circle, the usual "minimum curvature":

.. code-block:: pycon

   >>> holes.locate("D9", [0, 100, 230]).round(1)
      depth  easting  northing  elevation   down
   0    0.0    660.0     350.0      381.0    0.0
   1  100.0    608.9     350.8      295.0   86.0
   2  230.0    540.5     354.3      184.6  196.4

At 230 m along the borehole, the sample is only 196.4 m under the ground. :meth:`~watex.Boreholes.place` does it for all the samples of a table.

.. _guide-borehole-ore-log:

Log and section
---------------

.. code-block:: pycon

   >>> figure = holes.plot(
   ...     "D9",
   ...     ["rock", "alteration", "Cu", "Au", "recovery"],
   ...     bars=["Cu"],
   ...     log=["Au"],
   ...     cutoffs={"Cu": 0.5, "Au": 1},
   ...     units={"Cu": "%", "Au": "g/t", "recovery": "%"},
   ... )

.. figure:: /images/user_guide/borehole_log_ore.png
   :alt: Log of the borehole D9 with the rock, the alteration, the copper, the gold and the core recovery

   Borehole D9. The grades over the cutoffs are in red. They are in the vein, and the core recovery falls at the same depths.

.. code-block:: pycon

   >>> line = [(400, 290), (700, 290)]
   >>> ax = holes.plot_line(line, max_distance=5, stretch=1)

.. figure:: /images/user_guide/borehole_section_ore.png
   :alt: Section with three inclined boreholes that cross a vein

   Section through D4, D5 and D6. D5 and D6 meet the vein, and D4 stops before it. ``stretch=1`` keeps the true angles.

.. _guide-borehole-intervals:

Rich intervals
--------------

:meth:`~watex.Boreholes.intervals` joins the rich samples that follow each other. ``max_gap`` accepts a few poor metres between them, and counts these metres in the mean:

.. code-block:: pycon

   >>> rich = holes.intervals(
   ...     "Cu", 0.5, max_gap=2, min_length=4, strike=10, dip=65
   ... )
   >>> rich[["hole", "from", "to", "metres", "true_thickness", "Cu"]].round(2)
     hole   from     to  metres  true_thickness    Cu
   0   D3  244.0  256.0    12.0           10.08  1.44
   1   D5  176.0  190.0    14.0           12.04  1.54
   2   D6  232.0  244.0    12.0           10.36  1.23
   3   D7  114.0  120.0     6.0            5.01  1.20
   4   D8  168.0  182.0    14.0           11.67  1.48
   5   D9  222.0  238.0    16.0           13.51  1.63

The length in the borehole is longer than the vein is thick, because the borehole crosses it at an angle. With the ``strike`` and the ``dip`` of the vein,
``true_thickness`` corrects it. The strike follows the right-hand rule: the vein goes down on the right when you look along it.

.. _guide-borehole-core:

Quality of the core
-------------------

A part of the core is sometimes lost, and the soft and rich parts are often the first ones to go. The RQD is the part of the core in pieces longer than 10 cm:

.. code-block:: pycon

   >>> core = holes.core_quality("recovery", "RQD", grade="Cu")
   >>> core[["hole", "recovery", "grade_good", "grade_poor"]].round(2).tail(3)
     hole  recovery  grade_good  grade_poor
   7   D8     96.61        0.32        0.98
   8   D9     97.48        0.33        0.78
   9  all     97.23        0.18        0.92

Here the grade is higher where the recovery is under 90%. So the richest rock is the one that was lost in part, and its grade is less sure. Say it with the results, and change the drilling method if you can.

.. _guide-assay-control:

Control samples
---------------

With the real samples, a campaign sends samples whose answer is known: **standards** with a certified grade, **blanks** without metal, and **duplicates** of the same sample.
:class:`~watex.AssayControl` reads them all. The limit is the lowest grade that the laboratory measures:

.. code-block:: pycon

   >>> control = wx.AssayControl("ore_controls.csv", limit=0.01)
   >>> control.summary["failed"].to_dict()
   {'standard': 4, 'blank': 1, 'duplicate': 0}
   >>> figure = control.plot()

.. figure:: /images/user_guide/borehole_control_samples.png
   :alt: Three charts with the standards, the blanks and the duplicates, and the failed samples in red

   The last standards are all too high: the laboratory drifts. One blank contains metal, so a sample dirtied the next one. The duplicates agree.

Ask the laboratory to analyse again the samples around each red point. ``max_sigma``, ``blank_factor`` and ``max_error`` change the rules.

To the tonnage
--------------

.. code-block:: pycon

   >>> drillholes = holes.to_drillholes("Cu")
   >>> type(drillholes).__name__
   'Drillholes'

These boreholes go to :class:`~watex.OreEstimate`, alone or with sections of IP: see :ref:`guide-ore`.

What to keep in mind
--------------------

- **A true thickness needs a true direction.** Take the strike and the dip from several boreholes, not from one.
- **An interval depends on its rules.** Always give the cutoff, ``max_gap`` and ``min_length`` with it.
- These tools help to check and to show the data. They do not replace the qualified person that a public report of resources asks for.

.. code-dropdown:: /../scripts/generate_user_guide_boreholes_ore.py
   :language: python
   :title: View the script that draws the figures of this page
