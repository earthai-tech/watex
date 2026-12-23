.. _tutorial-landslide-overview:

Site, paper and steps
=====================

Water makes a slope slide, so the first question on a landslide is where the water flows. At Fengjiaping, in the north-west of China, a team measured one long line up the slope and three
short ones across it, then the natural voltage of the ground at 86 points. This tutorial takes their files, puts the four lines in one figure in 3D, and looks for the water.

.. figure:: /images/tutorials/landslide/sections.png
   :alt: Four resistivity sections standing on a slope. One goes up, and three cross it.
   :align: center
   :width: 100%

   The four lines at their places on the slope. The dashed line is the place where the water goes down, from the self-potential.

Paper and data
--------------

.. paper:: Hu et al. (2026)
   :doi: 10.5802/crgeos.327

   Hu, K., et al. (2026). *Comptes Rendus. Géoscience*, **358**, 139–156. The paper joins the self-potential with ERT to follow the water in the landslide.

.. paper:: Fengjiaping dataset, Hu et al. (2025)
   :doi: 10.5281/zenodo.17010708
   :kind: data

   Hu, K., Huang, Q., Han, P., Tao, T., Li, S., Mo, S., et al. (2025). Dataset for Mapping Water Flow Pathways in the Fengjiaping Landslide Using Self-Potential and Electrical
   Resistivity Tomography. Zenodo. License CC BY 4.0.

For this tutorial, the values are the same, in small files with names for the columns:

- :download:`L1.csv <data/L1.csv>`, :download:`L2.csv <data/L2.csv>`, :download:`L3.csv <data/L3.csv>`, :download:`L4.csv <data/L4.csv>`, the measurements of each line;
- :download:`electrodes.csv <data/electrodes.csv>`, the surveyed place of each electrode;
- :download:`potential.csv <data/potential.csv>`, the self-potential (mV) at 86 points.

Put them in one folder, and start Python there.

What you will learn
-------------------

- put the electrodes at their surveyed places, when the instrument supposed equal distances;
- see several lines together, turn them, and send them to someone as one web page;
- check the lines where they cross;
- draw maps at some depths, and know where they are only an estimate;
- separate what the resistivity says from what it can not say about water.

Steps
-----

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Page
     - Result
   * - :doc:`lines`
     - Four sections, with the electrodes at their true places
   * - :doc:`sections`
     - The four sections in 3D, one crossing that does not agree, and maps from 1 to 4 m deep
   * - :doc:`water`
     - The place where the water goes down, and what the paper found
