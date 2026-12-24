.. _tutorial-ore-overview:

Site, files and steps
=====================

A company looks for disseminated sulfides under a hill. The ore is less resistive than the rock around it, but not by much, so the resistivity alone is not enough. The small sulfide
grains keep an electrical charge for a moment after the current stops: this is the induced polarization (IP), and its size is the chargeability, in mV/V. The team measures both at the same
time, on nine parallel lines.

.. figure:: /images/tutorials/ore/block.png
   :alt: Block of the ground with an open corner. A red body of high chargeability lies inside blue rock.
   :align: center
   :width: 90%

   The result: the chargeability in 3D. The ore is the red body in the middle. The colors at the east side are a trap, explained in :doc:`model`.

The site is simulated, so the true answer is known:

.. list-table::
   :header-rows: 1
   :widths: 34 20 20 26

   * - Ground
     - Resistivity (ohm.m)
     - Chargeability (mV/V)
     - Place
   * - Weathered cover
     - 130
     - 8
     - At the top
   * - Rock
     - 1500
     - 5
     - Everywhere else
   * - Ore, dipping 60° to the east
     - 600
     - 70
     - 28 to 150 m deep
   * - Graphite, without ore
     - 40
     - 45
     - 18 to 90 m deep, in the north-east

Files
-----

- One file for each line, from :download:`L1.csv <data/L1.csv>` to ``L9.csv``: the places of the electrodes ``a``, ``b``, ``m`` and ``n`` on the line (m), the ``resistance`` (ohm) and the
  ``chargeability`` (mV/V). The others: :download:`L2 <data/L2.csv>`, :download:`L3 <data/L3.csv>`, :download:`L4 <data/L4.csv>`, :download:`L5 <data/L5.csv>`,
  :download:`L6 <data/L6.csv>`, :download:`L7 <data/L7.csv>`, :download:`L8 <data/L8.csv>`, :download:`L9 <data/L9.csv>`.
- :download:`electrodes.csv <data/electrodes.csv>`: the ``easting``, ``northing`` and ``elevation`` of each electrode (m).

Each line has 32 electrodes, one every 20 m, and the lines are 40 m apart. The array is the dipole-dipole. Put the files in one folder, and start Python there.

Steps
-----

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Page
     - Result
   * - :doc:`one_line`
     - One line cleaned, then its resistivity, its chargeability and its kinds of ground
   * - :doc:`model`
     - The nine lines in one block, then the body, its tonnage, one false body, and an inclined borehole
   * - :doc:`in_sbc`
     - The same block, bodies and boreholes without Python
