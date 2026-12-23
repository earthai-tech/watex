.. _tutorial-mxs-overview:

Mine, paper and steps
=====================

Hongliu is a very large coal mine in China. The sandstones between the coal seams hold water, and their permeability coefficient K says how fast this water can move. K comes from
pumping tests, which are slow, expensive, and often fail: of 106 boreholes, only 11 have complete tests. The logs, on the other hand, were recorded from the top to the bottom of each borehole.

The mixture learning strategy (:term:`MXS`) was made for this case. It learns from the few layers with a measured K and from the many layers without it. This tutorial does the complete work on the real data of the mine:
check the logs, read the pumping tests, find the groups of layers, predict K, test the prediction, and choose the next sections to pump.

.. figure:: /images/tutorials/mxs/decision.png
   :alt: Column of borehole H502 with its rocks, groups, pumped sections, risk, and the sandstones to pump next.
   :align: center
   :width: 95%

   The end of the study, in borehole H502. Three sandstones below the pumped section have a class of K with a low risk (dark blue).

Paper and data
--------------

The tutorial follows the paper that created the method, with the same boreholes:

.. paper:: Kouadio et al. (2025)
   :doi: 10.1016/j.cageo.2024.105819

   Kouadio, K. L., Liu, J., Liu, W., Liu, R. (2025). A mixture learning strategy for predicting aquifer permeability coefficient K.
   *Computers & Geosciences*, **196**, 105819.

There is nothing to download. The 1148 layers of the 11 boreholes come with WATex, in :func:`~watex.datasets.load_hongliu`.

What you will learn
-------------------

- check the logs of many boreholes, and see if they can be compared;
- read a pumping test in a table of layers, and make classes of K;
- find what each group of layers is, with the rocks and the logs;
- join the groups and the measured K, and know when this helps;
- reproduce the scores of the paper;
- know where a prediction can be used, with its risk;
- choose the next sections to pump in a borehole.

Steps
-----

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Page
     - Result
   * - :doc:`logs`
     - The logs are complete, but their level changes from borehole to borehole
   * - :doc:`permeability`
     - 382 layers have a K, from only 22 pumped sections
   * - :doc:`groups`
     - Three groups: the coal, the shallow layers and the deep layers
   * - :doc:`mixture`
     - One group follows the least permeable class, the others mix the classes
   * - :doc:`prediction`
     - 87 to 93 percent of right labels, as in the paper; the risk is reliable in a tested borehole
   * - :doc:`next_sections`
     - Three sandstones to pump next in H502

You need WATex and about one hour. The method itself is explained in :ref:`the chapter on permeability <guide-permeability>`.
