.. _guide-profiling:

Resistivity profiling (ERP)
===========================

In hard rock, water is found where the rock is weathered or fractured. These
places conduct the current better than the fresh rock around them, so a line of
resistivity measurements crosses them as a low. An electrical resistivity
profile (:term:`ERP`) moves the same four electrodes along the line. The depth
that they see stays nearly the same, and only the position changes.

:class:`~watex.ResistivityProfiling` finds the most conductive station and
describes the :term:`conductive anomaly` around it. The example is the third
line of Gbalo, in the north of Ivory Coast: 15 stations, one every 10 metres.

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

The Gbalo lines were measured with a Schlumberger array for the National
Drinking Water Supply Program of Ivory Coast (PNAEP), 2012-2014. They are
used in this paper:

.. paper:: Kouadio et al. (2022)
   :doi: 10.1029/2021WR031623

   Kouadio, K. L., Kouame, L. N., Drissa, C., Mi, B., Kouamelan, K. S., Gnoleba, S. P. D., Zhang, H., Xia, J. (2022). Groundwater flow rate prediction from
   geo-electrical features using support vector machines. *Water Resources Research*, **58**, e2021WR031623.

The resistivity falls to 50 ohm.m at 360 m, while half of the stations are above
138 ohm.m. The other lines describe this low:

- ``power`` is its width, here 40 m. A wide low is a wide weathered zone.
- ``magnitude`` is the difference between its highest and lowest resistivity.
- ``shape`` compares it with letters. A ``V`` has one sharp minimum.
- ``type`` puts it in its place on the line. ``NC`` is a narrow conductive zone,
  no wider than four times the distance between two electrodes. :ref:`guide-profiling-shapes`
  explains every letter.
- ``sfi``, the :term:`pseudo-fracturing index`, goes from 0 to 1.41. The largest
  value belongs to an anomaly with two equal sides.

These five numbers are the features that later predict a flow, in
:ref:`guide-learning`. :eq:`eq-sfi` gives the formula of ``sfi``.

Places where drilling is not possible
-------------------------------------

The best station of the curve may be under a road, a house or a waste site.
Give these places in ``constraints``. WATex keeps a distance from them, three
times the distance between two stations unless you set ``buffer``:

.. code-block:: pycon

   >>> erp = wx.ResistivityProfiling(constraints={360: "waste site"})
   >>> erp = erp.fit(line)
   >>> erp.station_, erp.resistivity_
   (320.0, 93.0)
   >>> print(erp.fit_log_[0])
   Station 360 is more conductive, but it is within 30 m of a constraint.

.. figure:: /images/user_guide/profiling_gbalo_constraint.png
   :alt: The profile of Gbalo twice. The drilling station is 360 m, then 320 m.
   :align: center
   :width: 85%

   The same line without a constraint (top) and with a waste site at 360 m
   (bottom). The band is the anomaly, and the triangle is the station to drill.

The second choice has a higher resistivity, 93 against 50 ohm.m, and a
smaller magnitude. It is the best place that is left, not a place as good as the
first one. ``fit_log_`` keeps the reason, so that you can put it in a report.

Fixed station and your own file
-------------------------------

If the drilling point is already decided, give it with ``station``. WATex then
describes the anomaly around it, even if a better one exists elsewhere. A file
is read in the same call, and the usual names of the columns are recognized:

.. code-block:: pycon

   >>> import pandas as pd
   >>> field = pd.DataFrame(
   ...     {"pk": line["station"], "rho": line["resistivity"]}
   ... )
   >>> erp = wx.ResistivityProfiling(station=420).fit(field)
   >>> erp.shape_, erp.power_
   ('V', 40.0)
   >>> erp.fit_log_
   ["Column 'rho' was read as 'resistivity'.", "Column 'pk' was read as 'station'."]

Instead of ``field``, write the path of a CSV or Excel file. The log tells which
columns were used. Check it once for each new kind of file.

.. note::

   Results made with WATex 0.3 use another way to measure the anomaly, always
   60 m wide with stations every 10 m. ``method="watex1"`` gives the same
   numbers again, for a model that was trained on them.

.. warning::

   A profile sees one depth only. A low can be a wet fracture, but also a
   pocket of clay near the surface. Follow it with a
   :ref:`sounding <guide-sounding>` at the chosen station, or with a
   :ref:`section <guide-ert>` across it, before you drill.

Resistivity from the voltage
----------------------------

The instrument gives a current and a voltage. The resistivity comes from both, with the
:term:`geometric factor` of the electrodes. For a Schlumberger array, whose four electrodes share one
center,

.. math::
   :label: eq-profiling-factor

   \rho_a = K \, \frac{\Delta V}{I},
   \qquad
   K = \pi \, \frac{(AB/2)^2 - (MN/2)^2}{MN}

with the distances in metres, :math:`\Delta V` in volts and :math:`I` in amperes. If your instrument
writes only :math:`\Delta V` and :math:`I`, calculate the column before you call WATex. Three stations
measured with AB = 200 m and MN = 20 m give:

.. code-block:: pycon

   >>> import numpy as np
   >>> notes = pd.DataFrame(
   ...     {
   ...         "station": [0, 10, 20],
   ...         "millivolt": [310.0, 124.0, 265.0],
   ...         "milliampere": [100.0, 98.0, 101.0],
   ...     }
   ... )
   >>> ab2, mn2 = 100, 10
   >>> K = np.pi * (ab2**2 - mn2**2) / (2 * mn2)
   >>> notes["resistivity"] = K * notes["millivolt"] / notes["milliampere"]
   >>> notes.round(0)
      station  millivolt  milliampere  resistivity
   0        0      310.0        100.0       4821.0
   1       10      124.0         98.0       1968.0
   2       20      265.0        101.0       4080.0

Keep AB and MN the same from the first station to the last. A change of AB changes the depth that is
measured, and the curve then shows two grounds at once.

Meaning of each result
----------------------

The attributes that end with an underscore hold the results. ``to_frame`` puts them in a table with one
row, ready for a spreadsheet, and ``zone_`` holds the stations of the anomaly:

.. code-block:: pycon

   >>> erp = wx.ResistivityProfiling().fit(line)
   >>> erp.to_frame().round(2)
      station  resistivity  power  magnitude shape type   sfi
   0    360.0         50.0   40.0      113.0     V   NC  1.21
   >>> erp.zone_[["station", "resistivity"]]
      station  resistivity
   0    340.0        145.0
   1    350.0         95.0
   2    360.0         50.0
   3    370.0        130.0
   4    380.0        163.0

.. figure:: /images/user_guide/profiling_anatomy.png
   :alt: The anomaly of Gbalo with its power, its magnitude and the two parts of sfi.
   :align: center
   :width: 85%

   The anomaly of line 3. The dashed line starts from the lower shoulder and stops on the other flank. ``sfi``
   compares the part under this line with the whole anomaly.

The figure shows where the numbers come from, and they can be calculated by hand. The low shoulder is at
340 m, with 145 ohm.m. On the other side, the curve reaches 145 ohm.m between 370 and 380 m:

.. code-block:: pycon

   >>> crossing = 370 + 10 * (145 - 130) / (163 - 130)
   >>> width = (crossing - 340) / erp.power_
   >>> depth = (145 - 50) / erp.magnitude_
   >>> round(crossing, 1), round(width, 2), round(depth, 2)
   (374.5, 0.86, 0.84)
   >>> round(float(np.hypot(width, depth)), 3), round(erp.sfi_, 3)
   (1.205, 1.205)

Both parts are above 0.8, so the two sides are almost equal. When one shoulder is half as high as the other,
``sfi`` falls: the low is then more a step than a fracture.

.. list-table:: The results of a profile
   :header-rows: 1
   :widths: 22 14 64

   * - Attribute
     - Unit
     - What it is
   * - ``station_``
     - m
     - The place to drill
   * - ``resistivity_``
     - ohm.m
     - The apparent resistivity there
   * - ``power_``
     - m
     - Width of the anomaly, from shoulder to shoulder
   * - ``magnitude_``
     - ohm.m
     - Its highest value minus its lowest
   * - ``shape_``, ``type_``
     -
     - The letters of :ref:`guide-profiling-shapes`
   * - ``sfi_``
     -
     - From 0 to 1.41
   * - ``zone_``, ``data_``
     -
     - The stations of the anomaly, and the whole line as it was read
   * - ``coordinates_``
     - m
     - Easting and northing of the station, when the file has them
   * - ``fit_log_``
     -
     - What WATex decided

Several lines in one file
-------------------------

The village of Tankesse has three lines. Fit them in a loop and compare them in one table:

.. code-block:: pycon

   >>> lines = {}
   >>> for number in (1, 2, 3):
   ...     data = wx.datasets.load_tankesse(line=number)
   ...     lines[number] = wx.ResistivityProfiling().fit(data)
   >>> table = pd.concat(
   ...     {number: erp.to_frame() for number, erp in lines.items()}
   ... ).droplevel(1)
   >>> table[["station", "resistivity", "power", "shape", "type"]]
      station  resistivity  power shape type
   1     50.0         36.0  100.0     V   EC
   2    220.0         34.0   80.0     C   EC
   3    930.0         41.0   30.0     V   NC

.. figure:: /images/user_guide/profiling_tankesse.png
   :alt: Three profiles of Tankesse with their anomalies.
   :align: center
   :width: 95%

   The three lines of Tankesse on the same scale. The lowest values are close to each other, but the anomalies
   are not.

The three lowest resistivities differ by a few ohm.m only, so the resistivity alone cannot choose. Line 1 has a ``V``
with two sides. Line 2 is a step, and line 3 has a narrow zone with a small magnitude. The first line is a good
place to start with a sounding.

A file that joins several lines gives a warning when it is read as one:

.. code-block:: pycon

   >>> import warnings
   >>> with warnings.catch_warnings(record=True) as caught:
   ...     warnings.simplefilter("always")
   ...     together = wx.ResistivityProfiling().fit(wx.datasets.load_tankesse())
   >>> print(str(caught[0].message)[:93])
   The coordinates jump 2 time(s). The first jump is 131 m between stations 180 and 190. If the

The distances of the file say 10 m and the coordinates say much more. An anomaly that crosses such a
jump is not real. Cut the file at the jumps, and read each line alone. :ref:`example-errors` shows how.

Map of the line
---------------

A station is a distance along a line, and the driller needs a place. When the file has the columns
``easting`` and ``northing``, the coordinates of the station come with the result:

.. code-block:: pycon

   >>> erp = wx.ResistivityProfiling().fit(line)
   >>> erp.coordinates_
   {'easting': 790232.0, 'northing': 1093057.0}

.. figure:: /images/user_guide/profiling_map.png
   :alt: A map of the Gbalo lines, colored by resistivity.
   :align: center
   :width: 75%

   The three lines of Gbalo on a map. The color is the resistivity, and the triangles are the stations to
   drill.

With longitude and latitude, :func:`watex.utils.geo.to_utm` gives metres. Write the coordinates in the report together with
their UTM zone, and put a peg in the ground on the day of the survey: a GPS of a phone can miss the
station by one or two times the distance between stations.

Distance to an obstacle
-----------------------

The distance around a constraint changes the answer, so it is worth a test. The waste site is at 360 m:

.. code-block:: pycon

   >>> for buffer in (0, 30, 60):
   ...     erp = wx.ResistivityProfiling(constraints=[360], buffer=buffer)
   ...     erp = erp.fit(line)
   ...     print(f"{buffer} m away: {erp.station_:g} m, {erp.resistivity_:g} ohm.m")
   0 m away: 320 m, 93 ohm.m
   30 m away: 320 m, 93 ohm.m
   60 m away: 430 m, 113 ohm.m

Up to 30 m, the second low of the line is chosen. At 60 m it is lost too, and the station that remains is a poor one.
The right distance is a question of health, not of geophysics: ask the water service for the rule
of your country, and give it in ``buffer``.

Comparison with version 0.3
---------------------------

WATex 0.3 always took three stations on each side of the lowest one. Version 2.0 climbs to the shoulders. Compare them on the
three lines of Gbalo:

.. code-block:: pycon

   >>> for number in (1, 2, 3):
   ...     data = wx.datasets.load_gbalo(line=number)
   ...     for method in ("shoulders", "watex1"):
   ...         erp = wx.ResistivityProfiling(method=method).fit(data)
   ...         print(
   ...             f"line {number} {method:9} {erp.power_:g} m {erp.shape_} "
   ...             f"{erp.type_:4} {erp.sfi_:.2f}"
   ...         )
   line 1 shoulders 50 m C CP   0.00
   line 1 watex1    30 m C EC   0.04
   line 2 shoulders 40 m V NC   0.92
   line 2 watex1    50 m C CB2P 1.05
   line 3 shoulders 40 m V NC   1.21
   line 3 watex1    60 m V CB2P 0.08

The station does not change, but the width, the type and ``sfi`` do. Never mix the two in one table: a model that learned
with one definition would read the other as a different ground. For a new study, use the default. To continue a study
made with 0.3, use ``"watex1"`` for all the lines.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Option
     - Default
     - When to change it
   * - ``station``
     - lowest value
     - The place is already decided
   * - ``constraints``
     - none
     - A road, a house, a latrine, a waste site
   * - ``buffer``
     - 3 dipoles
     - The rule of your country says another distance
   * - ``dipole``
     - from the stations
     - The stations are not one dipole apart
   * - ``method``
     - ``"shoulders"``
     - ``"watex1"`` to continue a study made with 0.3

Complete script for your data
-----------------------------

This script reads all the profiles of a folder, writes one table and draws one figure for each line. Copy it,
and give it your folder: ``python study_erp.py my_folder``. Without a folder, it uses the lines of Gbalo.

.. code-dropdown:: /../scripts/study_erp.py
   :language: python
   :title: View the script: study_erp.py

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   profiling_shapes
   profiling_line
   profiling_map
   profiling_several_lines
   profiling_interpretation

.. code-dropdown:: /../scripts/generate_user_guide_profiling.py
   :language: python
   :title: View the script of the figures on this page
