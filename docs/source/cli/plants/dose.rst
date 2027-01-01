.. _cli-dose:

watex dose: dose for a new water
================================

.. rst-class:: wx-app-lead

Learn from the jar tests of a plant, and advise a dose of coagulant with its range.

First run
---------

``watex example plant`` writes the files of an invented plant: its records, its jar tests and its hand samples. ``--water`` is the water that needs a dose:

.. code-block:: console

   $ watex example plant plant
   Written: 3 files in plant
   $ watex dose plant/jar_tests.csv --features ph --water plant/records.csv --table advice.csv --figure advice.png
   Dose advisor
     features  turbidity, ph
     effects   82.99, 2.739 %
     error     6.328 %
     covered   0.92
     (note: 14 jar test(s) without a clear best dose were not used.)
   Tests that the model did not know:
                  error  bias  too_low
   advisor         6.33  5.17     0.03
   curve alone     6.73  5.57     0.03
   last jar test  40.55  5.15     0.34
   Doses for the new water, the last rows:
                  date  dose  low  high        decision                                     reason
   2026-10-27 19:00:00   NaN  NaN   NaN jar test needed The pH is higher than in all the jar tests
   2026-10-27 20:00:00   NaN  NaN   NaN jar test needed The pH is higher than in all the jar tests
   2026-10-27 21:00:00   NaN  NaN   NaN jar test needed The pH is higher than in all the jar tests
   2026-10-27 22:00:00   NaN  NaN   NaN jar test needed The pH is higher than in all the jar tests
   2026-10-27 23:00:00   NaN  NaN   NaN jar test needed The pH is higher than in all the jar tests
   Written: advice.csv
   Written: advice.png


.. figure:: /images/cli/dose_advice.png
   :alt: Advised doses against the best doses of later jar tests.
   :align: center
   :width: 75%

   Each dose was advised by a model that knew only the earlier tests.

Use the command only if the error of the ``advisor`` is smaller than that of the ``last jar test``. Clean the records first with
:ref:`watex plant-sensors <cli-plant-sensors>`.

Options
-------

.. cli-options:: dose

The same in Python
------------------

.. code-block:: python

   import watex as wx

   jars = wx.JarTest(goal=5).fit("plant/jar_tests.csv")
   advisor = wx.DoseAdvisor(features=["ph"]).fit(jars)
   advisor.advise("plant/records.csv")

.. seealso::

   :ref:`guide-dose-advice` explains the range and the refusals.
