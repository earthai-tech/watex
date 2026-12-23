.. _tutorial-ssip:

Copper under the hills of Baohuashan
====================================

Baohuashan is in Jurong City, in the east of China. Copper and molybdenum are there in an old intrusion of granodiorite, as small grains of sulfide in the fractures of the rock. Almost nothing shows at the surface, and the ore does not conduct
better than the rock around it. But sulfide grains polarize the rock, so a survey of spread-spectrum induced polarization (SSIP) was made.

This tutorial starts with the raw recordings of three lines, and ends with a place to drill. On the way it finds a current cable that was reversed, cables that make false anomalies, and a zone that the data cannot
prove.

.. figure:: /images/tutorials/ssip/lines_phase.png
   :alt: Phase sections of the three lines.
   :align: center
   :width: 80%

   The end of the study: the same polarized zone on three lines.

Paper and data
--------------

The survey and the drilling are published in an open-access paper, which this tutorial follows and compares with:

   Kouabena, K. A. W., Zhou, J., Chen, R., Yin, L., Cai, H., Lu, Z., Gu, J., Yu, W., Cheng, S., Ahmad, J., Bah, G. K. C., Biabak Indrick, A. A. (2026). Laboratory SIP petrophysics and spread-spectrum IP
   imaging of the concealed Baohuashan Cu–Mo porphyry system, eastern China. *Ore Geology Reviews*, **199**, 107690.
   `doi:10.1016/j.oregeorev.2026.107690 <https://doi.org/10.1016/j.oregeorev.2026.107690>`__, license CC BY 4.0.

The method of processing comes from:

   Liu, W., Chen, R., Cai, H., Luo, W., Revil, A. (2017). Correlation analysis for spread-spectrum induced-polarization signal processing in electromagnetically noisy environments. *Geophysics*, **82** (5), E243–E256.
   `doi:10.1190/geo2016-0109.1 <https://doi.org/10.1190/geo2016-0109.1>`__

.. important::

   The recordings are not public. The paper gives them on request to its corresponding author. So the pages show the code, the real results and the figures, but you cannot run
   them on the same files. To try each step now, use your own ``.SRS`` files, or the simulated line of :ref:`the chapter on SSIP <guide-ssip>`.

What you will learn
-------------------

- read ``.SRS`` recordings with their topography, and check the electrodes;
- find recordings with a reversed current, and know the real error of a phase;
- see the effect of the cables, remove it, and know where it still hides the ground;
- read a resistivity and a phase section, and say how deep they can be believed;
- test if the data really need a zone;
- use three lines to choose a target.

Steps
-----

.. list-table::
   :header-rows: 1
   :widths: 8 40 52

   * - Step
     - Page
     - Result
   * - 1
     - :doc:`survey_files`
     - 211 recordings and the ground of three lines
   * - 2
     - :doc:`signals`
     - 52 recordings had a reversed current
   * - 3
     - :doc:`cables`
     - Beyond 1 km, the cables can give fifty times the phase of the rock
   * - 4
     - :doc:`sections`
     - Two polarized zones on L22, which the resistivity does not show
   * - 5
     - :doc:`paper`
     - One zone of the paper is confirmed, and the other is not proven
   * - 6
     - :doc:`lines`
     - The same zone on three lines, and a proposal

.. toctree::
   :hidden:

   survey_files
   signals
   cables
   sections
   paper
   lines
