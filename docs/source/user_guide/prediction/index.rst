.. _guide-prediction:

Machine learning and choice of sites
====================================

The boreholes that were drilled teach where to drill the next ones. These chapters train a model, test it in new areas, give the uncertainty of each prediction, and rank the sites.

.. list-table::
   :header-rows: 1
   :widths: 40 32 28
   :class: wx-choose

   * - You want to
     - You have
     - Read
   * - Predict the flow or its class
     - A table of known boreholes
     - :doc:`learning`
   * - Give an interval and a chance
     - The same table
     - :doc:`uncertainty`
   * - Rank the sites to drill
     - Known boreholes, and surveys of new sites
     - :doc:`exploration`

.. toctree::
   :maxdepth: 3
   :class: wx-outline

   learning
   uncertainty
   exploration
