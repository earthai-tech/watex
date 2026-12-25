.. _example-three-lines:

Best station of three lines
===========================

At Gbalo, in the north of Ivory Coast, three resistivity lines were measured around the
village. Each one has its own best station. Which of the three deserves the borehole?

Start with the best station of each line:

.. code-block:: pycon

   >>> import watex as wx
   >>> lines = {
   ...     f"line {i}": wx.ResistivityProfiling().fit(
   ...         wx.datasets.load_gbalo(line=i)
   ...     )
   ...     for i in (1, 2, 3)
   ... }
   >>> for name, erp in lines.items():
   ...     print(name, erp.station_, erp.resistivity_, erp.shape_, erp.type_)
   line 1 0.0 1101.0 C CP
   line 2 270.0 80.0 V NC
   line 3 360.0 50.0 V NC
   >>> lines["line 1"].fit_log_
   ['The drilling station is at the end of the line, so the anomaly may continue. Extend the line.']

Line 1 is a doubtful choice. Its best station is the first one, so nobody knows where
the anomaly ends: the line should be longer. Its resistivity is also twenty times
that of line 3.

.. figure:: /images/examples/gbalo_three_lines.png
   :alt: Three profiles, each with its anomaly and its drilling station.
   :align: center
   :width: 100%

   The three lines with the same logarithmic scale. The band is the anomaly, and the triangle is
   the station to drill.

The lowest resistivity is not enough to choose. The boreholes of the Bagoue region say
what such anomalies gave in the past:

.. code-block:: pycon

   >>> known = wx.datasets.load_bagoue()
   >>> known = known[known["flow"] > 0]
   >>> study = wx.GroundwaterExploration(
   ...     features=["power", "magnitude", "shape", "type"],
   ...     minimum_flow=1.0,
   ...     random_state=0,
   ... ).fit(known)
   >>> sites = wx.collect_features(lines)
   >>> sites = sites.rename_axis("site").reset_index()
   >>> ranking = study.predict(sites)
   >>> ranking[["rank", "chance", "flow", "low", "high"]].round(2)
           rank  chance  flow   low  high
   site
   line 1     1    0.91  2.51  1.27  3.76
   line 2     2    0.11  0.70  0.06  1.33
   line 3     3    0.11  0.70  0.06  1.33

.. figure:: /images/examples/gbalo_ranking.png
   :alt: Chance of enough water for the three lines, 91 percent for line 1 and 11 percent for the others.
   :align: center
   :width: 85%

   The chance of more than 1 m3/h for each line, from the model alone.

The ranking puts line 1 first, and this is a trap. Its anomaly was cut by the end of the line, so its width, magnitude
and shape are not those of the ground. The model cannot know this. The note of ``fit_log_`` does, so read the notes before the
ranks.

.. figure:: /images/examples/gbalo_among_boreholes.png
   :alt: Width and magnitude of the anomalies of Bagoue, with the three lines of Gbalo.
   :align: center
   :width: 85%

   The anomalies of the region. No known borehole has an anomaly as narrow as that of line 1 with
   such a large magnitude, so the model has no example of it.

Lines 2 and 3 have complete anomalies. They get the same prediction, near 0.7 m3/h, because they have the same width,
magnitude, shape and type, and the model knows nothing else. The profiles separate them: 50 ohm.m on line 3, and 80 on
line 2.

So the work is not finished:

1. extend line 1 beyond its first station, then rank the three lines again;
2. if this is not possible, go to line 3, at 360 m, and expect a small flow, enough for a hand pump at best;
3. keep line 2, at 270 m, for a second borehole.

.. warning::

   The model learned from boreholes that gave water. It says how much to expect if the
   place has water, not whether it has. It never saw Gbalo either. Measure a
   :ref:`sounding <guide-sounding>` at the chosen station before you drill.

:ref:`guide-profiling` explains the numbers of a profile, and :ref:`guide-exploration`
the ranking.

.. code-dropdown:: /../scripts/generate_example_three_lines.py
   :language: python
   :title: View the script of the figures on this page
