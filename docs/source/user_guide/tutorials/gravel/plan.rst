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

Fewer lines
-----------

The site is simulated, so each plan can be compared with the true ground. The inversion was done again with every second line, every fourth and every sixth. The same files were also inverted one by one in 2D
with :class:`~watex.ERT`, and joined with :func:`~watex.make_block`:

.. list-table:: Error of the top of the gravel, and usual error of the resistivity down to 20 m
   :header-rows: 1
   :widths: 24 12 34 30

   * - Distance between lines
     - Lines
     - One inversion in 3D
     - Sections in 2D, joined
   * - 10 m
     - 13
     - 0.5 m, factor 2.0
     - 0.6 m, factor 2.2
   * - 20 m
     - 7
     - 1.6 m, factor 2.5
     - 0.7 m, factor 2.2
   * - 40 m
     - 4
     - 2.5 m, factor 2.7
     - 0.8 m, factor 2.2
   * - 60 m
     - 3
     - 2.4 m, factor 3.0
     - 0.7 m, factor 2.2

With 4 lines, the inversion in 3D finds no gravel at all under 27 percent of the site, and with 3 lines under 47 percent. Yet all four inversions explain their data within about 3 percent.
**A good misfit does not say that there are enough lines.**

A factor of 2 looks large. Most of it is at the limits: the true ground jumps from clay to gravel, and the inversion makes a gradual change.

Choice of the method
--------------------

- **Lines at most 2 electrode spacings apart:** use the inversion in 3D. It was the best here.
- **Lines farther apart:** join the sections with :func:`~watex.make_block`, and compare with the inversion in 3D. Between far lines the measurements see nothing, so the inversion in 3D makes a very gradual ground there, while the
  joined sections draw a straight passage from one line to the next.

The joined sections do well on this site because its layers change slowly from one line to the next. They miss a thing that lies between two lines, and a section shows a thing beside its line as if it were under it.
Only a line across the others, or a borehole, tells which block is right.

Before the field
----------------

- Mark the first and the last electrode of each line with the GPS, and give the lines a direction: all begin on the same side.
- Measure the elevation where the ground is not flat.
- Keep money for two boreholes at least, through the whole gravel. The page :doc:`model` shows why.
