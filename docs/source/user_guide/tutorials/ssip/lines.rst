.. _tutorial-ssip-lines:

Three lines together
====================

One section can always hold a false anomaly. Lines L24 and L26 are 100 and 200 m to the west of L22, and were measured on other days, with other electrodes. A body of rock of some size must
appear on its neighbors. A false one has no reason to.

Same treatment for each line
----------------------------

.. code-block:: pycon

   >>> import watex as wx
   >>> lines = {
   ...     name: wx.SSIP().fit(f"{name}/*.SRS", topography=f"{name}_ground.csv")
   ...     for name in ("L22", "L24", "L26")
   ... }  # doctest: +SKIP

.. list-table::
   :header-rows: 1
   :widths: 14 20 22 22 22

   * - Line
     - Measurements
     - Error of a phase
     - Misfit
     - Misfit of the phase
   * - L22
     - 2845
     - 2.8 mrad
     - 5.8%
     - 2.1 mrad
   * - L24
     - 3044
     - 1.4 mrad
     - 3.4%
     - 1.7 mrad
   * - L26
     - 2918
     - 1.5 mrad
     - 5.3%
     - 2.4 mrad

L24 and L26 have better signals than L22, although about a third of their recordings had to be turned first. On L24, WATex warns that the section still changed a little after its 10 iterations. More iterations, with ``max_iter=20``, take twice the time.

Resistivity
-----------

.. figure:: /images/tutorials/ssip/lines_resistivity.png
   :alt: Resistivity sections of L22, L24 and L26.
   :align: center
   :width: 90%

   Resistivity of the three lines, with the same colors.

The thin conductive cover from 0 to 700 m, the resistive hill at 1500 m, and the conductor around 2000 to 2100 m are on all the lines. The conductor could be a fault that crosses the area from east to west. The strong
resistive block under 2000 m is on L22 and L24, but not on L26, and it is at the limit of what the lines see: do not explain it.

Phase
-----

.. figure:: /images/tutorials/ssip/lines_phase.png
   :alt: Phase sections of L22, L24 and L26.
   :align: center
   :width: 90%

   Minus the phase of the three lines, with the same colors.

- **From 600 to 1400 m**, all the lines have a polarized zone. Its strongest part is at 1300 m on L22, about 70 m deep. On the two others, it is a band between 200 and 400 m deep, which rises toward 1350 m on L26. It is much stronger there: about 85 mrad on L24, and more than 100 mrad on L26.
- **Near 1400 m** it stops, on the three lines, at the foot of the hill.
- **The dark red corners** at the lower left of L24 and L26 are not targets. They are outside the part that the measurements see, and only a few long measurements decide their value. L22 does not have them.

.. warning::

   The values above 100 mrad are not exact. The strength and the size of a small zone replace each other: a smaller body with a
   stronger phase explains the data as well. Compare positions between lines, and not amplitudes.

What to propose
---------------

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Target
     - Confidence
     - Reason
   * - 1150 to 1400 m, from 50 to 400 m deep, on L24 and L26
     - High
     - On three lines, near the current electrodes, in the part that is well seen, and beside boreholes that found copper on L22
   * - 650 to 1150 m, around 400 m deep, on L22
     - Medium
     - Also on L24 and L26, but shallower there. The top is not well known
   * - 1650 to 2050 m, the M3 zone of the paper
     - Not proven
     - 14 to 22 mrad on the three lines, as the rock around it

A borehole near 1250 m on L26 would test the first target 200 m from the known ones. If it finds sulfides, the zone continues to the west. If it does not, the polarization has another
cause, such as pyrite without copper or some clays. IP sees sulfides, not copper: only a borehole gives the grade.

.. note::

   This proposal comes from the electrical data alone, for the tutorial. A real one also needs the geology, the access and the boreholes that
   were drilled since.

Before you use this on your line
--------------------------------

#. Compare the electrodes of the files with the field book, B first.
#. Look at the sign of the nearest voltages.
#. Compare the phase with its error at each distance.
#. Look at one near and one far measurement, and at the coupling on both sides.
#. Run the inversion with and without the correction. A zone that is only in the first one is made by the cables.
#. Believe a zone if it is on two lines, and in the part that is well seen.

This script does the steps of one line for your own ``.SRS`` files: ``python study_ssip.py L22 --topography L22_ground.csv``.

.. code-dropdown:: /../scripts/study_ssip.py
   :language: python
   :title: View the script: study_ssip.py

.. code-dropdown:: /../scripts/generate_tutorial_ssip.py
   :language: python
   :title: View the script of the figures of this tutorial
