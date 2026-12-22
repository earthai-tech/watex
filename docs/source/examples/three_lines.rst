.. _example-three-lines:

Which of three lines should we drill?
=====================================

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
   line 2 270.0 800.0 V NC
   line 3 360.0 500.0 V NC
   >>> lines["line 1"].fit_log_
   ['The drilling station is at the end of the line, so the anomaly may continue. Extend the line.']

Line 1 is a doubtful choice. Its best station is the first one, so nobody knows where
the anomaly ends: the line should be longer. Its resistivity is also twice that of
line 3.

.. figure:: /images/examples/gbalo_three_lines.png
   :alt: Three profiles, each with its anomaly and its drilling station.
   :align: center
   :width: 100%

   The three lines with the same scale. The band is the anomaly, and the triangle is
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
   line 2     1    0.94  2.83  1.48  4.19
   line 3     2    0.94  2.83  1.48  4.19
   line 1     3    0.91  2.51  1.27  3.76

Lines 2 and 3 get the same prediction, near 2.8 m3/h. Their anomalies have the same width,
magnitude, shape and type, and the model knows nothing else. Line 1 comes last.

The model cannot separate the first two, but the profiles can. The rock is at 500 ohm.m on
line 3 and at 800 on line 2. With everything else equal, the more conductive one has the
better chance of an open and wet fracture. Go first to line 3, at 360 m, and keep line 2,
at 270 m, for a second borehole.

.. warning::

   The model learned from boreholes that gave water. It says how much to expect if the
   place has water, not whether it has. It never saw Gbalo either. Measure a
   :ref:`sounding <guide-sounding>` at the chosen station before you drill.

:ref:`guide-profiling` explains the numbers of a profile, and :ref:`guide-exploration`
the ranking.

.. code-dropdown:: /../scripts/generate_example_three_lines.py
   :language: python
   :title: View the script of the figure on this page
