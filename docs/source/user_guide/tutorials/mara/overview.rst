.. _tutorial-mara-overview:

River, paper and steps
======================

The Mara River leaves the forests of Kenya, crosses dry grassland, and goes on to Tanzania. Its water is often brown with soil. For years, people thought that this soil came from the forest upstream,
where trees were cut. A team put a sensor at two bridges to check. This tutorial takes their measurements, turns them into tonnes of soil, and finds where the soil enters the river.

.. figure:: /images/tutorials/mara/stations.png
   :alt: Flow and suspended matter at Emarti and at the New Mara Bridge from October to December 2014.
   :align: center
   :width: 100%

   Three months at the two stations. The flood of October is much browner downstream: its soil came from the land between the two bridges.

Paper and data
--------------

.. paper:: Dutton et al. (2018)
   :doi: 10.1371/journal.pone.0192828

   Dutton, C. L., Subalusky, A. L., Anisfeld, S. C., Njoroge, L., Rosi, E. J., Post, D. M. (2018). The influence of a semi-arid sub-catchment on suspended sediments in the Mara River, Kenya.
   *PLOS ONE*, **13**, e0192828.

.. paper:: Mara River dataset, Dutton et al. (2018)
   :doi: 10.5061/dryad.d0397
   :kind: data

   Data from: The influence of a semi-arid sub-catchment on suspended sediments in the Mara River, Kenya. Dryad. Public domain (CC0).

WATex has these data, as means of each hour. There is nothing to download:

.. list-table::
   :header-rows: 1
   :widths: 24 30 46

   * - Station
     - Land above it
     - Data
   * - Emarti
     - 2,450 km², with the forest
     - Flow and turbidity each hour, 16 samples
   * - New Mara Bridge
     - 6,500 km², with the dry grassland
     - Flow and turbidity each hour, 28 samples

What you will learn
-------------------

- change the turbidity of a sensor into suspended matter, with samples;
- calculate the load of a river, and see how much of the time it covers;
- compare two stations, to find where the matter enters;
- complete a gap, and test the answer on values that you know;
- do the same work in SBC, without code.

Steps
-----

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Page
     - Result
   * - :doc:`turbidity`
     - One line that changes the turbidity into mg/L, wrong by a factor of about 1.3
   * - :doc:`flux`
     - 733 t each day at the New Mara Bridge, where the paper has 710
   * - :doc:`budget`
     - A third of the matter comes from upstream, and two thirds from the grassland
   * - :doc:`gaps`
     - A flood that the sensor lost, estimated, then compared with the true load
   * - :doc:`in_sbc`
     - The same results in the window of SBC
