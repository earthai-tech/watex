.. _tutorial-ssip-files:

Survey files and ground
=======================

A line of this survey is a folder of ``.SRS`` files, one for each recording, and an Excel workbook from the topographers. This page reads both, and makes the table of the ground that
the inversion needs.

Layout of the survey
--------------------

The current enters the ground at one electrode of the line, A, and leaves at a second one, B, about 6 km away. This is a pole-dipole survey. Nearly sixty pairs of potential electrodes, 40 m
apart, measure the voltage at the same time. Then A moves, and all of them measure again.

.. figure:: /images/tutorials/ssip/ground.png
   :alt: Elevation of the three lines and electrodes of L22.
   :align: center
   :width: 90%

   Top: the ground of the three lines, with a hill at 1500 m. Bottom: the electrodes of L22. The current goes 640 m before the first potential electrode, and 780 m after the last one. These far positions give
   the depth.

Reading the recordings
----------------------

.. code-block:: pycon

   >>> import watex as wx
   >>> survey = wx.read_srs("L22/*.SRS")  # doctest: +SKIP
   >>> survey  # doctest: +SKIP
   SpreadSpectrumSurvey(60 shots, 3475 measurements, 16 frequencies from 0.0625 to 1 Hz)
   >>> survey.summary().head(3)  # doctest: +SKIP
                name      a  channels  repeats   current
   0  BHS22F16N160S1 -160.0        58       40  1.273670
   1   BHS22F16N20S1  -20.0        58       40  1.499107
   2  BHS22F16N320S1 -320.0        58       40  1.100987

The name of a file holds the line, the place of A (``N160`` is -160 m, ``P540`` is 540 m), and the number of the recording. An ending in ``J`` is a check: the team came back and measured the same place again. The
:ref:`next page <tutorial-ssip-signals>` uses these checks.

Always read what WATex decided:

.. code-block:: pycon

   >>> print(survey.log[0])  # doctest: +SKIP
   The second current electrode was taken as infinitely far. The files say -270 m. If this is its real place, give it with `b`.

The files say that B is at -270 m, but the topographers measured it about 6 km from the line. The value in the files is only a default. The real distance decides what to do: up to 1500 m
from A, B changes a voltage by less than 1.5%, and by 6% in the worst case. This is close to the error of the measurements, so B is taken as infinitely far.

.. warning::

   A wrong position of B is a silent error: the inversion runs, and gives a wrong ground. Compare the files with the field book before anything else.

Table of the ground
-------------------

The workbook has one sheet for the potential electrodes and one for A. A line needs both, because A goes much farther than the potential electrodes. With the columns renamed to ``x`` and ``elevation``:

.. code-block:: pycon

   >>> import pandas as pd
   >>> sheets = pd.read_excel("L22_survey.xlsx", sheet_name=["receivers", "sources"])  # doctest: +SKIP
   >>> ground = pd.concat(sheets.values())[["x", "elevation"]]  # doctest: +SKIP
   >>> ground = ground.dropna().sort_values("x").drop_duplicates("x")  # doctest: +SKIP
   >>> ground.to_csv("L22_ground.csv", index=False)  # doctest: +SKIP
   >>> survey = wx.read_srs("L22/*.SRS", topography="L22_ground.csv")  # doctest: +SKIP

The elevations go from 40 to 170 m. Without them, the hill at 1500 m would appear in the section as a change of the rock.

Three lines, one quick check
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 14 18 24 22 22

   * - Line
     - Recordings
     - Measurements
     - Places of A
     - Stopped too early
   * - L22
     - 60
     - 3475
     - 52
     - 0
   * - L24
     - 68
     - 4080
     - 52
     - 1
   * - L26
     - 83
     - 4731
     - 52
     - 2

Three recordings were stopped in the middle of a repeat: the current has one repeat more or less than the voltages. WATex keeps their complete repeats, and says so in ``survey.log``.

What the files do not say
-------------------------

- Some electrodes were moved to the side of the line, by up to 42 m, because of a pond, a house or a dense forest. The section is a vertical plane, so it does not know it. Near these stations,
  do not read small details.
- The lines go from the south, at 0 m, to the north.

Next: :doc:`signals`.
