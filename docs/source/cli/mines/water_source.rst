.. _cli-water-source:

watex water-source: values to plan for
======================================

.. rst-class:: wx-app-lead

Find the value of each substance that a treatment must be built for, from some samples.

First run
---------

``watex example mine-water`` writes the files of an invented mine: its samples, its flow, its batches and its costs:

.. code-block:: console

   $ watex example mine-water mine
   Written: 4 files in mine
   $ watex water-source mine/samples.csv --wet-months 5,6,7,10,11 --table plan.csv --figure source.png
   Water source
     samples     13
     above       5
     not_proved  4
     (note: Never measured, so nobody knows: aluminium, ammonium, hardness, tds,
      zinc, antimony, barium, boron, chromium, copper, mercury, nickel, nitrite,
      selenium, uranium.)
      substance  samples  below  median  highest  design  limit          status  samples_needed
         e_coli       13      0      12       45      45      0 above the limit
      turbidity       13      0      24     93.8     267      4 above the limit
           iron       13      0    0.85     1.37    2.02    0.3 above the limit
      manganese       13      0   0.107    0.253   0.519   0.08 above the limit
        arsenic       13      0  0.0271   0.0457  0.0629   0.01 above the limit
        cadmium       13      9 0.00025  0.00098 0.00389  0.003      not proved              17
        nitrate       13      0    29.9     41.9    58.7     50      not proved              59
           lead       13      2  0.0022    0.006  0.0109   0.01      not proved              17
             ph       13      0     6.8      7.1     6.2    6.5      not proved
        sulfate       13      0     112      151     181    250 under the limit
       fluoride       13      0    0.37     0.48   0.531    1.5 under the limit
         sodium       13      0    27.3     34.1    36.1    200 under the limit
       chloride       13      0    16.4     19.4    21.8    250 under the limit
        calcium       13      0    50.6       68    77.8               no limit
      magnesium       13      0    16.5     19.7    22.2               no limit
    bicarbonate       13      0     133      155     170               no limit
        cyanide       13      8  0.0025     0.01  0.0187               no limit
   conductivity       13      0     502      643     705               no limit
   Written: plan.csv
   Written: source.png

.. figure:: /images/cli/water_source_source.png
   :alt: Usual, highest and design value of each substance, divided by its limit.
   :align: center
   :width: 85%

   The green value is the one to plan for, and not the highest sample.

``not proved`` means that no sample passed the limit, and that a worse day is likely. ``samples_needed`` is about how many samples could prove the contrary.

Options
-------

.. cli-options:: water-source

The same in Python
------------------

.. code-block:: python

   import watex as wx

   source = wx.WaterSource(wet_months=[5, 6, 7, 10, 11])
   source.fit("mine/samples.csv")
   source.table_

.. seealso::

   :ref:`guide-water-source` explains the law and the seasons.
