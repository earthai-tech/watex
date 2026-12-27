.. _guide-real-boreholes:

ERT: Proof with real boreholes
==============================

A simulated line shows that a method can work. Only real ground shows that it does. Here the sections of WATex are compared with the resistivity that a probe
measured **inside the ground**, at 13 places of two sites. Anybody can repeat it: the data are free, and the script is at the end of the page.

In short:

- WATex is usually within a factor of **1.2 to 1.25** of the probe, and within a factor of 2 for 82 to 88 percent of the blocks.
- It finds the place and the order of the layers. It **draws a sharp limit as a gradual one**, and so gives too small a contrast below 15 m.
- The range of :meth:`~watex.ERT.explore` holds the probe in **96 percent** of the blocks at one site and **79 percent** at the other, for a goal of 90.

How the test was done
---------------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Belgium
     - Spiekeroog, an island of Germany
   * - ERT line
     - 72 electrodes, 5 m apart, 1806 measurements
     - 88 electrodes, about 5.4 m apart, 356 measurements
   * - Probes
     - 7, down to 21 to 35 m
     - 6, down to 23 to 25 m, 1 to 3 m beside the line
   * - Ground
     - Salt water and less salt water in sediments
     - Beach sand with salt, brackish and fresh water

A probe pushed in the ground (*direct push*) measures the resistivity each 1 or 2 cm. The rules were fixed before the comparison:

1. The section is that of ``wx.ERT()``, with no option changed and without the probes.
2. A block of the section is compared with the mean of the probe over the thickness of this block, in logarithm.
3. All the blocks that a probe crosses count, also where the line sees almost nothing.

.. code-block:: python

   ert = wx.ERT().fit("line.data").explore(random_state=0)
   ert.section_[["x", "depth", "resistivity", "low", "high"]]

Results
-------

.. figure:: /images/user_guide/real_boreholes.png
   :alt: Two sections with the probes drawn on them in the same colors, and three curves of the resistivity with the depth, with the range of WATex.
   :align: center
   :width: 100%

   Above, the sections, with the probes in the black boxes and in the same colors. Below, the probe in gray, WATex in blue, and its range.

.. list-table::
   :header-rows: 1
   :widths: 22 16 20 20 22

   * - Depth
     - Blocks
     - Usual factor
     - Within a factor of 2
     - Inside the range
   * - **Belgium**
     - 51
     - 1.25
     - 82%
     - 96%
   * - 0 to 5 m
     - 14
     - 1.17
     - 100%
     - 86%
   * - 5 to 10 m
     - 14
     - 1.16
     - 86%
     - 100%
   * - 10 to 20 m
     - 14
     - 1.44
     - 71%
     - 100%
   * - 20 to 35 m
     - 9
     - 1.38
     - 67%
     - 100%
   * - **Spiekeroog**
     - 42
     - 1.21
     - 88%
     - 79%
   * - 0 to 5 m
     - 18
     - 1.25
     - 78%
     - 72%
   * - 5 to 10 m
     - 6
     - 1.18
     - 100%
     - 100%
   * - 10 to 20 m
     - 18
     - 1.23
     - 94%
     - 78%

The *usual factor* is the median: 1.25 means that half of the blocks are less than 25 percent away from the probe.

What does not agree
-------------------

**A sharp limit becomes a slope.** At 250 m in Belgium, the resistivity goes from 2 to 16 ohm.m between 14.5 and 16.5 m deep. WATex rises too,
but reaches only 3 ohm.m at 18 m. The conductive salt water above keeps most of the current. So do not read the depth of a limit from one color. If a borehole gives
this depth, let the section jump there: see :ref:`guide-ert-rock-depth`.

**The dry sand at the surface is missed.** At Spiekeroog, the first 0.7 m reach 80 ohm.m under two probes, and WATex says 1 to 2. The electrodes are more than 5 m apart, too far
to see such a thin layer. If the first metre matters, for a road or a pipe, put the electrodes 1 m apart or less.

**The range was too sure, and it is corrected.** This comparison found a defect of WATex that no simulation had shown. Before, the range held the probe in 63 percent of the blocks
in Belgium and in 33 percent at Spiekeroog. The cause was found at Spiekeroog, and Belgium then served to check the correction. :ref:`The theory page <theory-two-beliefs>` explains it. If you
gave intervals of ``explore`` in a report, calculate them again.

What this proves, and what it does not
--------------------------------------

These two sites have sediments with salt and fresh water, on nearly flat ground. They say nothing yet about hard rock, laterite, a steep hill or the depth of a bedrock. If you have
a line with boreholes on it, please send them: a site that does not agree is as useful as one that does.

In a report, write the range and not only the section, and say how far your own boreholes are from it. With SBC, :ref:`app-report-write` keeps the settings and the history
that another engineer needs to check the work.

The data
--------

.. paper:: Vrancken et al. (2026)
   :doi: 10.5281/zenodo.20792093

   Vrancken, E., Paepen, M., and Hermans, T. (2026). Uncertainty analysis of deterministic ensemble inversions from electrical resistivity tomography and direct push
   resistivity data - Supporting dataset. *Zenodo*. Licence CC BY 4.0.

.. paper:: Grünenbaum et al. (2023)
   :doi: 10.1016/j.jhydrol.2023.129074

   Grünenbaum, N., Günther, T., Greskowiak, J., Vienken, T., Müller-Petke, M., and Massmann, G. (2023). Salinity distribution in the subterranean estuary of a meso-tidal
   high-energy beach characterized by Electrical Resistivity Tomography and direct push technology. *Journal of Hydrology*, **617**, 129074. Data:
   `doi.org/10.5281/zenodo.7531155 <https://doi.org/10.5281/zenodo.7531155>`__.

.. code-dropdown:: /../scripts/check_real_boreholes.py
   :language: python
   :title: View the script of the comparison

.. code-dropdown:: /../scripts/check_section_ranges.py
   :language: python
   :title: View the script of the test on 24 simulated grounds
