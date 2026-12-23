.. _tutorial-crossing-overview:

Question, files and steps
=========================

A town on hard rock needs a borehole. In such ground the water is in the fractures, and a place where two fractures cross is often better than one alone. The team measured four lines that cross each other, then three soundings.
One of the lows on the lines is only clay, and it is the strongest one.

.. figure:: /images/tutorials/crossing/overview.png
   :alt: Four profiles with their lows, a plan where the lows make two fractures that cross at SE1, and the layers under three soundings.
   :align: center
   :width: 100%

   The end of the study. Two fractures cross at SE1, between the lines. SE3, over the strongest low, finds hard rock at 13 m.

Files
-----

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - File
     - What it is
     - Function
   * - ``L1.bin``, ``L2.bin``
     - Two parallel profiles of a Syscal Pro, AB = 200 m and MN = 10 m
     - :func:`~watex.read_erp`
   * - ``T1.bin``, ``T2.bin``
     - Two profiles that cross them
     - :func:`~watex.read_erp`
   * - ``L1_gps.txt`` to ``T2_gps.txt``
     - Points of each line, from a Garmin GPS
     - :func:`~watex.read_waypoints`
   * - ``SE1.bin`` to ``SE3.bin``
     - Three Schlumberger soundings
     - :func:`~watex.read_ves`
   * - ``soundings_gps.txt``
     - Points of the soundings
     - :func:`~watex.read_waypoints`

.. admonition:: Simulated files

   The formats are those of the instruments, but the town, the values and the coordinates do not exist. Each file is computed over a known ground, with 1.5 to 2 percent of noise.

:download:`L1.bin <data/L1.bin>`, :download:`L2.bin <data/L2.bin>`, :download:`T1.bin <data/T1.bin>`, :download:`T2.bin <data/T2.bin>`,
:download:`L1_gps.txt <data/L1_gps.txt>`, :download:`L2_gps.txt <data/L2_gps.txt>`, :download:`T1_gps.txt <data/T1_gps.txt>`, :download:`T2_gps.txt <data/T2_gps.txt>`,
:download:`SE1.bin <data/SE1.bin>`, :download:`SE2.bin <data/SE2.bin>`, :download:`SE3.bin <data/SE3.bin>`, :download:`soundings_gps.txt <data/soundings_gps.txt>`

Put them in one folder, and start Python there. Wrong readings and files of WinSev are in :ref:`another tutorial <tutorial-field-files>`.

Steps
-----

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Page
     - Result
   * - :doc:`lines`
     - Six lows, with their coordinates
   * - :doc:`fractures`
     - Two fractures, their directions and the point where they cross
   * - :doc:`soundings`
     - The rock is fractured at SE1 and hard at SE3
   * - :doc:`export`
     - The drilling place, and files for the GPS, ArcGIS and Geosoft
   * - :doc:`in_sbc`
     - The same files in the application
