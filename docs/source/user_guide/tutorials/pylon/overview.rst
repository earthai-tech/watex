.. _tutorial-pylon-overview:

Question, files and steps
=========================

A pylon must send the current of a lightning stroke or of a fault into the ground. It does this through metal rods, and their resistance must stay low. The rods cost little, but the wrong length costs a lot:
too short, they stay in dry ground, and too long, they stop on the rock. A sounding with the Wenner array gives the layers, and the layers give the length.

Here a company builds two pylons, P1 and P2. The project asks for at most 10 ohms at each one. The limit of your project is in its own rules.

.. figure:: /images/tutorials/pylon/overview.png
   :alt: The curves of the two soundings, the layers with a rod in each, and the resistance of a rod against its length.
   :align: center
   :width: 100%

   The end of the study. At P1, the rod must cross the gravel and go deep into the clay. At P2, the clay is near the surface, and a rod in the rock gains almost nothing.

Files
-----

.. list-table::
   :header-rows: 1
   :widths: 28 42 30

   * - File
     - What it is
     - Function
   * - ``P1.bin``, ``P2.bin``
     - One Wenner sounding at each pylon, from a Syscal Pro
     - :func:`~watex.read_ves`
   * - ``pylons_gps.txt``
     - Points of a Garmin GPS
     - :func:`~watex.read_waypoints`

.. admonition:: Simulated files

   The formats are those of the instruments, but the places, the values and the coordinates do not exist. The soundings are computed over known layers, with 2 percent of noise.

:download:`P1.bin <data/P1.bin>`, :download:`P2.bin <data/P2.bin>`, :download:`pylons_gps.txt <data/pylons_gps.txt>`

Put them in one folder, and start Python there.

Steps
-----

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Page
     - Result
   * - :doc:`measurements`
     - The readings, and the ones that were repeated
   * - :doc:`layers`
     - Gravel over clay at P1, clay over rock at P2
   * - :doc:`rods`
     - The length of one rod, or of four rods
   * - :doc:`season`
     - The same rods in the dry season, and with the doubt on the layers
   * - :doc:`report`
     - The table for the engineer, and a file for the map
   * - :doc:`in_sbc`
     - The soundings in the application
