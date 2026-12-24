.. _tutorial-ssip-paper:

Comparison with the paper
=========================

The paper inverted the same line with other programs: the phases come from SipProc, the program of the instrument, and the section from ZondRes2D. A comparison is the best test of both, so this page looks for what agrees
first, then for what does not.

Zones and boreholes
-------------------

The paper gives two polarized zones on L22: M3, the stronger one, and M4. It also gives three boreholes:

.. figure:: /images/tutorials/ssip/paper.png
   :alt: Phase section of WATex with the zones M3 and M4 and three boreholes.
   :align: center
   :width: 90%

   Section of WATex, with the zones and the boreholes of the paper. Their places were read from its Figures 12 and 13, so they are known within about 50 m, or 100 m for ZK221 and ZK222.

In ZK221, 73.7 m of the core between 69 and 314 m have 0.36% of copper, and 168.9 m between 346 and 523 m have 0.28%. In ZK222, there is copper between 171 and 413 m. Both boreholes
cross the shallow zone of WATex, and the edge of the deep one.

.. list-table::
   :header-rows: 1
   :widths: 26 37 37

   * -
     - Paper
     - WATex
   * - Resistivity
     - Resistive at depth and under the hill, conductor at the end of the line
     - The same
   * - Zone M4, from 650 to 1280 m
     - Weaker zone, 3 to 7%
     - The strongest deep zone, 35 to 52 mrad
   * - Shallow zone, from 1100 to 1350 m
     - Weak
     - 70 mrad
   * - Zone M3, west part, near 1450 m
     - More than 7%
     - 23 mrad, as the rock around it
   * - Zone M3, east part, from 1640 to 2060 m
     - 7 to 10%, the strongest
     - 22 mrad, as the rock around it

To compare, 1% of the paper is close to 10 mrad. So the two studies agree on the resistivity and on the place of M4, and not on M3.

Test of zone M3
---------------

A smooth section hides what it does not need, so the absence of M3 in it proves nothing. The good test is to impose it. The phase of the block from 1640 to 2060 m is fixed at a value, all the rest of the section is free to change, and the
inversion runs again. Then only the 1013 measurements that see this block well are compared:

.. figure:: /images/tutorials/ssip/required.png
   :alt: Misfit against the phase imposed in the east part of M3.
   :align: center
   :width: 65%

   Usual misfit of the measurements that see the east part of M3, for each phase imposed there. The value 1 means that they are explained within their errors.

Around 20 mrad, the data are explained. At 40 mrad they are explained a little less well, and this could still be true if the errors are a bit too small. At 90 mrad, the strength in the paper, the misfit is
2.9 times the error, more than three times the best value. So a moderate zone is possible there, and a strong one does not agree with these phases.

This test depends on the phases of WATex, after its own correction of the cables, and on its errors. With the constant error of the paper, a strong M3 is allowed.

Reasons for the difference
--------------------------

- **Cables.** SipProc removes the part of the coupling that grows in proportion to the frequency. At long distances the rest is not small. On the :ref:`page of the cables <tutorial-ssip-cables>`, the section with the
  coupling left in has false zones near 1400 and 1750 m, which is where M3 is. This does not prove that M3 comes from the cables, but it is a reason to doubt.
- **Errors.** The paper gives at least 10 mV/V, about 10 mrad, to every phase. With it, a near measurement known within 0.5 mrad and a far one known within 20 mrad count almost the same.
- **Depth.** M3 is mostly between 200 and 900 m deep. The paper itself says that its bottom is not known, and that its own tests recover less than half of the strength of such a zone.

.. note::

   The borehole ZK2203 goes through the west part of M3 and found copper at 809 m and molybdenum at 963 m, on a few meters each. So the ore exists there. But a few meters
   at such a depth are too thin for a survey from the surface. They neither prove M3 nor exclude it.

What this page does not say
---------------------------

WATex is not right because it is another program. Both sections explain their data within the errors that they chose. The next page uses something stronger than an opinion on one line: two other lines.

Next: :doc:`lines`.
