.. _tutorial-field-files-overview:

Files of the campaign and steps
===============================

A field team comes back with the memory of its resistivity meter and of its GPS. The files end with ``.bin``, ``.ws3`` or ``.txt``, and a spreadsheet does not open them well. This tutorial starts
from these files, without any change by hand, and ends with a place to drill and its coordinates.

.. figure:: /images/tutorials/field_files/overview.png
   :alt: Three profiles with a low that moves from line to line, the sounding on the first line, and the map of five gradient lines.
   :align: center
   :width: 100%

   The end of the study. The same fracture appears in the profiles, in the sounding and in the map.

Files
-----

.. list-table::
   :header-rows: 1
   :widths: 26 40 34

   * - File
     - What it is
     - Function
   * - ``L1.bin``, ``L2.bin``, ``L3.bin``
     - Three profiles of a Syscal Pro, AB = 200 m
     - :func:`~watex.read_erp`
   * - ``SE1.bin``
     - One Schlumberger sounding of a Syscal Pro
     - :func:`~watex.read_ves`
   * - ``SE1.ws3``
     - The same sounding, in WinSev
     - :func:`~watex.read_ves`
   * - ``G-80.bin`` to ``G80.bin``
     - Five lines of a gradient array, AB = 400 m
     - :func:`~watex.read_gradient`
   * - ``L1_gps.txt`` to ``L3_gps.txt``
     - Points of a Garmin GPS, exported by MapSource
     - :func:`~watex.read_waypoints`

.. admonition:: Simulated files

   The formats are those of the instruments, but the village, the values and the coordinates do not exist. The profiles and the sounding are computed over a known ground, with noise and one bad
   reading. The map is drawn along the same fracture.

:download:`L1.bin <data/L1.bin>`, :download:`L2.bin <data/L2.bin>`, :download:`L3.bin <data/L3.bin>`,
:download:`SE1.bin <data/SE1.bin>`, :download:`SE1.ws3 <data/SE1.ws3>`,
:download:`G-80.bin <data/G-80.bin>`, :download:`G-40.bin <data/G-40.bin>`, :download:`G0.bin <data/G0.bin>`,
:download:`G40.bin <data/G40.bin>`, :download:`G80.bin <data/G80.bin>`,
:download:`L1_gps.txt <data/L1_gps.txt>`, :download:`L2_gps.txt <data/L2_gps.txt>`, :download:`L3_gps.txt <data/L3_gps.txt>`

Put them in one folder, and start Python there. With your own files, only the names change.

What you will learn
-------------------

- open the files of the instrument, and know what survey they hold;
- find the readings that are wrong before they choose the drilling place;
- join the stations of a profile and the points of the GPS;
- compare a sounding with its interpretation in WinSev;
- make a map from gradient lines;
- do the same work in SBC, without code.

Steps
-----

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Page
     - Result
   * - :doc:`open_files`
     - One reading of L1 is wrong
   * - :doc:`profiles`
     - Without this reading, L1 gives 190 m and not 130 m
   * - :doc:`sounding`
     - Hard rock at about 22 m, as in WinSev
   * - :doc:`map`
     - The fracture crosses the five lines
   * - :doc:`in_sbc`
     - The same files in the application
