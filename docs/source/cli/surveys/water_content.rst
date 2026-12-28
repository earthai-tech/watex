.. _cli-water-content:

watex water-content: water of a waste
=====================================

.. rst-class:: wx-app-lead

Find how much water a waste or a soil holds, with a range, from its resistivity and from that of its leachate.

First run
---------

.. code-block:: console

   $ watex example water-content line.csv
   Written: line.csv
   $ watex water-content line.csv --water-resistivity 0.4,0.7 --random-state 0 --view all --figure water.png
   Water content
     water_content  0.3106
     n_blocks       410
     n_samples      0
     (note: The section was found with the usual settings of ERT, with a misfit
      of 3.0 %. Give a fitted ERT to choose them. The range holds the error of
      the law, and not that of the section. Call explore() on the ERT first. No
      sample checks the law. A few water contents from one borehole make the
      range much smaller.)
   Water of the whole section:
               low   median      high
   mean      0.234    0.311     0.400
   height    4.384    5.809     7.477
   volume  701.435  929.511  1196.385
   Written: water.png

The example is **simulated**: 22 % of water in the waste, 48 % below 12 m, and 40 % between 50 and 80 m, from 4 to 9 m deep.

.. figure:: /images/cli/water_content_water.png
   :alt: Resistivity, then the low end, the median and the high end of the water content.
   :align: center
   :width: 100%

   The resistivity, then the low end, the median and the high end of the water content.

``mean`` is the mean water content of the section, ``height`` the same water as a layer (m), and ``volume`` that of each meter across the line (m3).

The leachate
------------

``--water-resistivity`` must be given, because it changes most between sites. Measure the conductivity of the leachate at 25 °C: 10 000 divided by the µS/cm is its resistivity in ohm.m. Write one value, or the lowest and the highest one with a comma.

``--temperature`` is that of the ground, such as ``--temperature 20,45``.

With samples
------------

The table has one row for each sample: ``site``, ``x`` and ``depth`` (m), and ``water_content``, a fraction of the volume:

.. code-block:: console

   $ watex example water-content samples.csv --part samples
   Written: samples.csv
   $ watex water-content line.csv --water-resistivity 0.4,0.7 --random-state 0 --samples samples.csv --table blocks.csv
   Water content
     water_content  0.3434
     n_blocks       410
     n_samples      10
     (note: The section was found with the usual settings of ERT, with a misfit
      of 3.0 %. Give a fitted ERT to choose them. The range holds the error of
      the law, and not that of the section. Call explore() on the ERT first. No
      law explains the samples better than 0.07, so this error is used. Clay,
      metal, or a water that changes from place to place can be the reason.)
   Water of the whole section:
               low    median      high
   mean      0.291     0.343     0.393
   height    5.442     6.423     7.349
   volume  870.681  1027.681  1175.801
   Each borehole, predicted by the others:
         samples  measured  found  error  inside
   site
   B1          5      0.33   0.27   0.09    80.0
   B2          5      0.36   0.39   0.07    80.0
   Written: blocks.csv

The last table hides each borehole in turn, and the others predict it. ``error`` is the usual difference for one sample, and ``inside`` the part of the samples inside of the range (%).

Options
-------

.. cli-options:: water-content

The same in Python
------------------

.. code-block:: python

   import watex as wx

   ert = wx.ERT().fit("line.csv").explore(40)
   water = wx.WaterContent((0.4, 0.7)).fit(ert, samples="samples.csv")
   print(water.zone())
   water.plot("all")

``explore`` adds the error of the section to the range. It needs Python: see :ref:`guide-water-content`.
