.. _tutorial-gravel-plan:

Number of lines to measure
==========================

The normal equipment for one line is enough. Measure a line, move all the electrodes to the next line, and begin again.

.. list-table:: Plan of this site, the same as at Marfield Quarry
   :header-rows: 1
   :widths: 40 24 36

   * - Choice
     - Here
     - Reason
   * - Distance between electrodes
     - 5 m
     - About the size of the smallest thing to see near the surface
   * - Distance between lines
     - 10 m, 2 times the electrode spacing
     - Not more than 4 times
   * - Length of a line
     - 260 m, 53 electrodes
     - The deepest measurement is at 34 m in the middle, and less at the ends
   * - Number of lines
     - 13
     - They cover 120 m
   * - Array
     - Dipole-dipole, dipoles of 5 to 20 m
     - It sees the changes from side to side

The limit of 4 comes from the report on Marfield Quarry. It adds that one direction of lines is usually enough for gravel. Two directions are for narrow things, such as a wall or a pipe. One or two lines across
the others help at the ends, where the lines see less.

What is lost with fewer lines
-----------------------------

The site is simulated, so each plan can be compared with the true ground. The inversion was done again with every second line, every fourth and every sixth:

.. list-table::
   :header-rows: 1
   :widths: 24 16 28 32

   * - Distance between lines
     - Lines
     - Error of the top of the gravel
     - Usual error of the resistivity, down to 20 m
   * - 10 m
     - 13
     - 0.6 m
     - Factor 2.1
   * - 20 m
     - 7
     - 1.6 m
     - Factor 2.5
   * - 40 m
     - 4
     - 2.7 m
     - Factor 2.7
   * - 60 m
     - 3
     - 3.3 m
     - Factor 3.0

The clay is only 3.5 m thick on average, so an error of 2.7 m says almost nothing about it. All four inversions explain their data within 3 percent. **A good misfit does not say that there are enough lines.**

A factor of 2 looks large. Most of it is at the limits: the true ground jumps from clay to gravel, and the inversion makes a gradual change.

One inversion or 13
-------------------

The same 13 files were also inverted one by one in 2D, and joined with :func:`~watex.make_block`:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Method
     - Error of the top of the gravel
     - Usual error of the resistivity
   * - 13 sections, joined
     - 1.6 m
     - Factor 2.6
   * - One inversion in 3D
     - 0.6 m
     - Factor 2.1

The sections see the gravel beside their line as if it were under it. The inversion in 3D puts it at its place.

Before the field
----------------

- Mark the first and the last electrode of each line with the GPS, and give the lines a direction: all begin on the same side.
- Measure the elevation where the ground is not flat.
- Keep money for two boreholes at least, through the whole gravel. The page :doc:`model` shows why.
