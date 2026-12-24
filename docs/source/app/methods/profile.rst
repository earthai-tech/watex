.. _app-profile:

Profiles (ERP)
==============

Where on the line should you drill? A profile measures the resistivity at each station with a fixed
distance between the electrodes, and SBC looks for the low that is the most like a fracture.

Open a table with the stations and their apparent resistivity, then press **Find the station**.

.. figure:: /images/app/profile_and_station.png
   :alt: A resistivity profile, its anomaly in blue and the drilling station.
   :align: center
   :width: 100%
   :figclass: wx-window

   Line 3 of Gbalo. The blue band is the anomaly, and the triangle is the station.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Result
     - What it means
   * - Station
     - The place to drill, on the line
   * - Resistivity
     - The apparent resistivity at this place
   * - Width
     - The size of the low along the line
   * - Magnitude
     - The difference between the low and its sides
   * - Shape and type
     - The form of the low and its place on the line, with the letters of the method
   * - Pseudo-fracturing index
     - One number for the anomaly, to compare lines

The chapter :ref:`guide-profiling` explains the shapes, the types and the index.

Compare several lines
---------------------

The example has three lines around the same village. Find the station of each one, and compare:

.. list-table::
   :header-rows: 1
   :widths: 16 16 24 16 14 14

   * - Line
     - Station
     - Resistivity
     - Magnitude
     - Width
     - Index
   * - Line 1
     - 0 m
     - 1101 ohm.m
     - 442
     - 50 m
     - 0
   * - Line 2
     - 270 m
     - 80 ohm.m
     - 113
     - 40 m
     - 0.92
   * - Line 3
     - 360 m
     - 50 ohm.m
     - 113
     - 40 m
     - 1.21

Line 3 is the first to check: its low is the most conductive, and as deep as the one of line 2. On line 1
the low is at the first station, so nobody knows how it continues. Measure further on that side before
you give up the line.

Places where nobody can drill
-----------------------------

A cemetery, a road or a waste site can be on the best station. Write these places in **No drilling
at**, each with its reason: ``360 cemetery; 420 road``.

.. figure:: /images/app/profile_with_constraint.png
   :alt: The best station at 360 m, then at 320 m when 360 m is forbidden.
   :align: center
   :width: 100%
   :figclass: wx-window

   Left: the best station is at 360 m. Right: with a cemetery there, SBC proposes 320 m.

SBC also keeps a distance around each place: three times the length of the dipole, unless you write
another one in **Distance to keep**. To study a station of your own choice, write it in **Station**.

All the anomalies of the line
-----------------------------

The best station is not always free, or its owner says no. The tab **Interpretation**, under the figure, ranks all the lows of the line, the most
conductive first, and says where drilling is possible. It also cuts the line into zones where its level changes, which can be a contact between
two rocks. Tick **All the anomalies and zones** to draw them.

.. figure:: /images/app/profile_interpretation.png
   :alt: A profile with three numbered anomalies and the tab Interpretation.
   :align: center
   :width: 100%
   :figclass: wx-window

   Line 3 of Gbalo has three anomalies and one zone.

An anomaly must fall by 20% from both sides. On a noisy line, ask for more in **Smallest drop**. :ref:`guide-profiling-interpretation` explains the
ranks and the zones.

A smooth line
-------------

*Look of the line* changes the figure. **Line** joins the stations with straight lines or with a smooth curve, or draws the average of 3 to 9 stations.
**Color of the line** and **Style of the line** do the rest, and the project keeps them.

.. figure:: /images/app/profile_smooth.png
   :alt: The same profile with a smooth curve, and with a dashed green average of five stations.
   :align: center
   :width: 100%
   :figclass: wx-window

   Left: a smooth curve through all the stations. Right: the average of five stations.

The points are always the measurements, and the station does not change. An average shows the trend of a noisy line, but it can hide a narrow low: do not choose
a station with it.

The numbers of WATex 0.3
------------------------

*Measure of the anomaly* has two choices. *Shoulders* measures the low from one side to the other.
*WATex 0.3* gives the numbers of the old version, to compare with your older reports.

.. warning::

   A low resistivity can be water in a fracture, and also clay. Check the station with a
   :ref:`sounding <app-sounding>`, or with an :ref:`IP line <app-ert>`, which separates the two.
