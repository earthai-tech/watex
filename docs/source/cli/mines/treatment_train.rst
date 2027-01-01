.. _cli-treatment-train:

watex treatment-train: several treatments in a row
==================================================

.. rst-class:: wx-app-lead

Calculate the water after several treatments, or let WATex propose them.

First run
---------

Without ``--steps``, WATex compares the trains that it knows. With several samples, it treats the :ref:`values to plan for <cli-water-source>`:

.. code-block:: console

   $ watex example mine-water mine
   Written: 4 files in mine
   $ watex treatment-train mine/samples.csv --wet-months 5,6,7,10,11
   Values to plan for, from 13 samples.
                                                                                                             steps  chance not_enough                        to_test  effort
          aeration and filtration + limestone filter + coagulation and filtration + reverse osmosis + chlorination       0       lead            iron, ph, turbidity       8
           aeration and filtration + limestone filter + coagulation and filtration + anion exchange + chlorination       0       lead iron, manganese, ph, turbidity       8
                             aeration and filtration + coagulation and filtration + reverse osmosis + chlorination       0   lead, ph                iron, turbidity       7
                                    limestone filter + coagulation and filtration + reverse osmosis + chlorination       0 iron, lead                  ph, turbidity       7
   settling and filtration + aeration and filtration + coagulation and filtration + reverse osmosis + chlorination       0   lead, ph                iron, turbidity       8
   Note: No step of WATex removes lead. Measure it on a pilot, and give it with
   `removals`.
   $ watex treatment-train mine/samples.csv --steps 'coagulation and filtration' --steps 'reverse osmosis' --steps chlorination --recovery 'reverse osmosis=0.75' --wet-months 5,6,7,10,11 --figure train.png
   Values to plan for, from 13 samples.
   Treatment train
     site      value to plan for
     status    not enough
     recovery  0.75
     (note: No step of WATex removes lead. Measure it on a pilot, and give it
      with `removals`.)
                site substance     raw  treated     low    high  limit  chance  enough
   value to plan for    e_coli      45    0.045   0.045   0.045      0       1     yes
   value to plan for turbidity     191      191     191     191      4         to test
   value to plan for   arsenic  0.0906    0.005   0.005 0.00722   0.01       1     yes
   value to plan for      iron    2.02     2.02    2.02    2.02    0.3       0      no
   value to plan for manganese    0.31   0.0382  0.0178  0.0597   0.08       1     yes
   value to plan for      lead  0.0134   0.0134  0.0134  0.0134   0.01       0      no
   value to plan for   nitrate    58.7       13      13      13     50       1     yes
   value to plan for        ph     6.2      6.2     6.2     6.2    6.5       0      no
   value to plan for   sulfate     175      175     175     175    250       1     yes
   value to plan for   cadmium 0.00133  0.00133 0.00133 0.00133  0.003       1     yes
   value to plan for  fluoride   0.531    0.184   0.115   0.257    1.5       1     yes
   value to plan for    sodium    36.1     36.1    36.1    36.1    200       1     yes
   value to plan for  chloride    21.8     21.8    21.8    21.8    250       1     yes
   Written: train.png

.. figure:: /images/cli/treatment_train_train.png
   :alt: Each substance divided by its limit, after each step.
   :align: center
   :width: 85%

   A flat line above the limit is a problem that no step solves.

``to test`` means that the step acts, but that nobody published how much. The removals of a pilot need Python, with the option ``removals``.

Options
-------

.. cli-options:: treatment-train

The same in Python
------------------

.. code-block:: python

   import watex as wx

   steps = ["coagulation and filtration", "reverse osmosis", "chlorination"]
   source = wx.WaterSource(wet_months=[5, 6, 7, 10, 11]).fit("mine/samples.csv")
   train = wx.TreatmentTrain(steps, recovery={"reverse osmosis": 0.75})
   train.fit(source).table_

.. seealso::

   :ref:`guide-treatment-train` explains the removals and the order of the steps.
