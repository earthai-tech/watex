.. _cli-batches:

watex batches: water that can leave the plant
=============================================

.. rst-class:: wx-app-lead

Release, hold or reject each batch of treated water.

First run
---------

Name what each batch needs, with one ``--needed`` for each. A missing value holds the batch:

.. code-block:: console

   $ watex example mine-water mine
   Written: 4 files in mine
   $ watex batches mine/batches.csv --needed e_coli --needed turbidity --needed chlorine --needed arsenic --table decisions.csv --figure batches.png
   Release of batches
     released  351
     held      8
     rejected  6
     in_a_row  72
     worst     0.0329
        batch decision                                           reason
   2026-01-16   reject                          e_coli 6, chlorine 0.05
   2026-03-25   reject                                    arsenic 0.014
   2026-04-21   reject                                    chlorine 0.05
   2026-04-24     hold                                       no arsenic
   2026-06-02     hold                                       no arsenic
   2026-06-07     hold turbidity 0.82 is close to its limit, no arsenic
   2026-06-14     hold                                       no arsenic
   2026-06-21     hold             turbidity 0.96 is close to its limit
   2026-06-23   reject                                    arsenic 0.021
   2026-07-18   reject                                    arsenic 0.012
   2026-08-04     hold                                       no arsenic
   2026-08-06   reject                                    chlorine 0.05
   2026-09-15     hold                                       no arsenic
   2026-10-20     hold             turbidity 0.85 is close to its limit
   Written: decisions.csv
   Written: batches.png

.. figure:: /images/cli/batches_batches.png
   :alt: The batches that were held or rejected, with their reason.
   :align: center
   :width: 85%

   What stopped the batches of one year.

``worst`` is the part of bad batches that these results still allow. ``--table`` writes the decision of every batch.

Options
-------

.. cli-options:: batches

The same in Python
------------------

.. code-block:: python

   import watex as wx

   gate = wx.BatchRelease(["e_coli", "turbidity", "chlorine", "arsenic"])
   gate.fit("mine/batches.csv").table_

.. seealso::

   :ref:`guide-batch-release` explains the three decisions.
