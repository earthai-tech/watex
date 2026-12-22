.. _cli-erp:

watex erp
=========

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
     resistivity  500 ohm.m
     power        40 m
     magnitude    1130 ohm.m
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

The file
--------

One row for each station, with a ``station`` (m) and a ``resistivity`` (ohm.m). Without a station
column, WATex takes the distances along the coordinates. Common names such as ``pk`` and ``rho``
are found. ``watex check`` shows what was read:

.. code-block:: console

   $ watex check erp line.csv
   15 rows, read as erp
    station  resistivity  easting  northing
      300.0       1680.0 790210.0 1093010.0
      310.0       1300.0 790214.0 1093016.0
      320.0        930.0 790218.0 1093026.0
      330.0       1460.0 790221.0 1093033.0
      340.0       1450.0 790224.0 1093040.0

Places where you cannot drill
-----------------------------

Repeat ``--constraints`` for each place, with the reason if you want. WATex keeps three dipole
lengths around it, or the distance of ``--buffer``:

.. code-block:: console

   $ watex erp line.csv --constraints 360=road --buffer 15 --figure road.png
   Electrical resistivity profiling
     station      320 m
     resistivity  930 ohm.m
     power        30 m
     magnitude    750 ohm.m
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
     resistivity  930 ohm.m
     power        30 m
     magnitude    750 ohm.m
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
     resistivity  500 ohm.m
     power        60 m
     magnitude    1130 ohm.m
     shape        V
     type         CB2P
     sfi          0.07639
   Written: old.csv

``--table`` writes one row, ready for the table of a campaign.

Options
-------

.. cli-options:: erp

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

.. seealso::

   :ref:`guide-profiling` explains the method, and :ref:`cli-rank` compares the sites of a campaign.
