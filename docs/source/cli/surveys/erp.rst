.. _cli-erp:

watex erp: resistivity profile
==============================

.. rst-class:: wx-app-lead

Find the best place to drill on an electrical resistivity profile, and describe the anomaly there.

First run
---------

.. code-block:: console

   $ watex example gbalo line.csv --line 3
   Written: line.csv
   $ watex erp line.csv --figure best.png
   Electrical resistivity profiling
     station      360 m
     resistivity  50 ohm.m
     power        40 m
     magnitude    113 ohm.m
     shape        V
     type         NC
     sfi          1.205
   Written: best.png

The first command writes a line of Gbalo, in Côte d'Ivoire. The second one proposes station 360,
where the resistivity is the lowest.

.. figure:: /images/cli/erp_best.png
   :alt: A resistivity profile with its lowest station marked.
   :align: center
   :width: 100%

   Line 3 of Gbalo. The coloured part is the anomaly that the command describes.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Result
     - Meaning
   * - ``station``
     - Where to drill (m)
   * - ``resistivity``
     - Resistivity at this station
   * - ``power``
     - Width of the anomaly
   * - ``magnitude``
     - Contrast of the anomaly with its sides
   * - ``shape``, ``type``
     - Form of the curve, as in the :ref:`table of shapes <guide-profiling-shapes>`
   * - ``sfi``
     - Fracturing index, between 0 and 1.41

What the command does
---------------------

1. It takes the station with the lowest resistivity, because water and fractures make the rock more
   conductive. Stations beside a constraint are left out.
2. It follows the curve from this station to the shoulder on each side, where the resistivity stops
   rising. The distance between the two shoulders is the ``power``.
3. It compares the bottom with the shoulders for the ``magnitude``, and names the form of the curve.
4. It calculates ``sfi`` from the two sides: a deep anomaly with regular sides gives a value near 1.41.

A low resistivity can also be clay. The profile shows where to look, and a sounding at that station
(:ref:`watex ves <cli-ves>`) shows what is below.

The file
--------

One row for each station, with a ``station`` (m) and a ``resistivity`` (ohm.m). Without a station
column, WATex takes the distances along the coordinates. Common names such as ``pk`` and ``rho``
are found. ``watex check`` shows what was read:

.. code-block:: console

   $ watex check erp line.csv
   15 rows, read as erp
    station  resistivity  easting  northing
      300.0        168.0 790210.0 1093010.0
      310.0        130.0 790214.0 1093016.0
      320.0         93.0 790218.0 1093026.0
      330.0        146.0 790221.0 1093033.0
      340.0        145.0 790224.0 1093040.0

Places where you cannot drill
-----------------------------

Repeat ``--constraints`` for each place, with the reason if you want. WATex keeps three dipole
lengths around it, or the distance of ``--buffer``:

.. code-block:: console

   $ watex erp line.csv --constraints 360=road --buffer 15 --figure road.png
   Electrical resistivity profiling
     station      320 m
     resistivity  93 ohm.m
     power        30 m
     magnitude    75 ohm.m
     shape        V
     type         NC
     sfi          1.073
     (note: Station 360 is more conductive, but it is within 15 m of a
      constraint.)
   Written: road.png

.. figure:: /images/cli/erp_road.png
   :alt: The same profile, with a road at 360 m and another station marked.
   :align: center
   :width: 100%

   The road takes the best station, so the command proposes the next one.

A station of your choice
------------------------

When the place is already decided, ``--station`` describes the anomaly there:

.. code-block:: console

   $ watex erp line.csv --station 320
   Electrical resistivity profiling
     station      320 m
     resistivity  93 ohm.m
     power        30 m
     magnitude    75 ohm.m
     shape        V
     type         NC
     sfi          1.073

Numbers of watex 0.3
--------------------

A model trained with version 0.3 needs the parameters of that version. ``--method watex1`` gives
them:

.. code-block:: console

   $ watex erp line.csv --method watex1 --table old.csv
   Electrical resistivity profiling
     station      360 m
     resistivity  50 ohm.m
     power        60 m
     magnitude    113 ohm.m
     shape        V
     type         CB2P
     sfi          0.07639
   Written: old.csv

``--table`` writes one row, ready for the table of a campaign.

A wide anomaly
--------------

The example above has a narrow anomaly. A line of Tankesse has a wide one:

.. code-block:: console

   $ watex example tankesse wide.csv --line 1
   Written: wide.csv
   $ watex erp wide.csv --figure wide.png
   Electrical resistivity profiling
     station      50 m
     resistivity  36 ohm.m
     power        100 m
     magnitude    43 ohm.m
     shape        V
     type         EC
     sfi          1.313
   Written: wide.png

.. figure:: /images/cli/erp_wide.png
   :alt: A resistivity profile with a wide anomaly around 50 m.
   :align: center
   :width: 100%

   A line of Tankesse. The anomaly covers 100 m, so its type is EC, for a wide conductive zone.

Compare the two results. The resistivity is much lower here, but the ``magnitude`` is small, because all the
line is conductive. A low value alone does not make a good station: look at its contrast with the sides.

Several constraints
-------------------

Give each place with its own option. When the first choices are all taken, the command moves further along the
line, and the anomaly that it finds is often weaker:

.. code-block:: console

   $ watex erp line.csv --constraints 360=road --constraints 320=house
   Electrical resistivity profiling
     station      420 m
     resistivity  93 ohm.m
     power        40 m
     magnitude    74 ohm.m
     shape        V
     type         NC
     sfi          0.9156
     (note: Station 360 is more conductive, but it is within 30 m of a
      constraint.)

The new station has 93 ohm.m instead of 50. When the result falls that much, ask first if the road or the house
really forbids the place, or measure a second line.

An anomaly at the end of the line
---------------------------------

The best station of this line is the first one, so nobody knows what is on its other side:

.. code-block:: console

   $ watex example gbalo short.csv --line 1
   Written: short.csv
   $ watex erp short.csv
   Electrical resistivity profiling
     station      0 m
     resistivity  1101 ohm.m
     power        50 m
     magnitude    442 ohm.m
     shape        C
     type         CP
     sfi          0
     (note: The drilling station is at the end of the line, so the anomaly may
      continue. Extend the line.)

The shape is ``C`` and ``sfi`` is 0, because the anomaly has only one side. Do as the note says: extend the line
before you choose.

The table of results
--------------------

``--table`` writes one row, with the same names as on the screen: ``station``, ``resistivity``, ``power``,
``magnitude``, ``shape``, ``type`` and ``sfi``. For many profiles, :ref:`watex collect <cli-collect>` puts them in one
table.

All the anomalies
-----------------

``--interpret`` ranks all the anomalies of the line, and numbers them on the figure:

.. code-block:: console

   $ watex erp line.csv --interpret --figure all.png
   Electrical resistivity profiling
     station      360 m
     resistivity  50 ohm.m
     power        40 m
     magnitude    113 ohm.m
     shape        V
     type         NC
     sfi          1.205

   Interpretation of a profile, 3 anomalies
     1. 360 m: 50 ohm.m, 2.8 times under the background, 40 m wide, shape V, type NC
     2. 320 m: 93 ohm.m, 1.5 times under the background, 30 m wide, shape V, type NC
     3. 420 m: 93 ohm.m, 1.5 times under the background, 40 m wide, shape V, type NC
     - Start with a sounding at 360 m: it can be a narrow conductive zone, such as a fracture.
     - A low can be a wet fracture or only clay. The profile cannot tell them apart.
   Written: all.png

.. figure:: /images/cli/erp_all.png
   :alt: The line with three numbered anomalies.
   :align: center
   :width: 100%

   The three anomalies of the line. The first one is the most conductive.

:ref:`guide-profiling-interpretation` explains the columns and the zones.

A smooth line
-------------

``--smooth`` joins the stations with a smooth curve. ``--smooth 5`` averages five stations first. The color and the style of the line are yours too, and the
results do not change:

.. code-block:: console

   $ watex erp line.csv --smooth 5 --line-color darkgreen --line-style dashed --figure smooth.png
   Electrical resistivity profiling
     station      360 m
     resistivity  50 ohm.m
     power        40 m
     magnitude    113 ohm.m
     shape        V
     type         NC
     sfi          1.205
   Written: smooth.png

.. figure:: /images/cli/erp_smooth.png
   :alt: The line with a dashed green average of five stations.
   :align: center
   :width: 100%

   The points are the measurements, and the dashed line is the average of five stations.

``--yscale log`` draws the resistivity on a logarithmic axis. The distance stays linear: see :ref:`guide-profile-log`.

Options
-------

.. cli-options:: erp

The same in Python
------------------

.. code-block:: python

   import watex as wx

   erp = wx.ResistivityProfiling(constraints={360: "road"}, buffer=15)
   erp.fit("line.csv")
   print(erp.summary())
   erp.station_, erp.power_, erp.sfi_
   erp.plot().figure.savefig("road.png")

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``Column 'resistivity' not found``
     - Name your column: ``--columns "Rho a=resistivity"``. The quotes are needed when a name has a space.
   * - ``The coordinates jump``
     - The file joins several lines, or a coordinate is wrong. Keep one line in each file, because the lowest station of one line says nothing about another.
   * - ``'road' is not a distance along the line``
     - Put the distance first, then the reason: ``--constraints 360=road``.
   * - ``The drilling station is at the end of the line``
     - Extend the line on that side, then run the command again.
   * - ``is within 30 m of a constraint``
     - A better station exists beside the constraint. Change ``--buffer`` if a smaller distance is enough.

.. seealso::

   :ref:`guide-profiling` explains the method, and :ref:`watex rank <cli-rank>` compares the sites of a campaign.
