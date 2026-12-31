.. _cli-plant-sensors:

watex plant-sensors: wrong values of the sensors
================================================

.. rst-class:: wx-app-lead

Find the stuck, saturated, jumping and drifting sensors of a plant, and write a clean table.

First run
---------

``watex example plant`` writes the files of an invented plant: its records, its jar tests and its hand samples.

.. code-block:: console

   $ watex example plant plant
   Written: 3 files in plant
   $ watex plant-sensors plant/records.csv --samples plant/samples.csv --limits turbidity=0,1000 --table clean.csv --figure sensor.png
   Check of the sensors
     rejected  103
     share     0.4769 %
     (note: `turbidity`: 49 saturated, 48 stuck, 6 jump value(s) were removed.
      `ph` rises by 0.1 each month against the hand samples. Clean and calibrate
      the sensor. At the top of its range, a sensor hides the worst of a flood.
      Do a jar test: do not calculate a dose from it.)
    quantity   problem               start                 end  values                                                                                 detail
          ph     drift 2026-05-01 09:00:00 2026-10-25 09:00:00      60 `ph` rises by 0.1 each month against the hand samples. Clean and calibrate the sensor.
   turbidity      jump 2026-05-02 09:00:00 2026-05-02 09:00:00       1                                                                                    311
   turbidity      jump 2026-05-04 11:00:00 2026-05-04 11:00:00       1                                                                                    308
   turbidity      jump 2026-05-19 17:00:00 2026-05-19 17:00:00       1                                                                                    795
   turbidity      jump 2026-05-24 13:00:00 2026-05-24 13:00:00       1                                                                                    302
   turbidity saturated 2026-05-26 15:00:00 2026-05-27 06:00:00      16                                                         at 1000, the top of the sensor
   turbidity      jump 2026-06-12 15:00:00 2026-06-12 15:00:00       1                                                                                    183
   turbidity      jump 2026-06-17 01:00:00 2026-06-17 01:00:00       1                                                                                    338
   turbidity     stuck 2026-07-03 00:00:00 2026-07-04 23:00:00      48                                                                      148 for 48 values
   turbidity saturated 2026-07-22 04:00:00 2026-07-23 07:00:00      28                                                         at 1000, the top of the sensor
   turbidity saturated 2026-08-21 13:00:00 2026-08-21 17:00:00       5                                                         at 1000, the top of the sensor
   Written: clean.csv
   Written: sensor.png


.. figure:: /images/cli/plant_sensors_sensor.png
   :alt: Turbidity of six months, with the wrong values.
   :align: center
   :width: 95%

   The turbidity of the plant. ``--sensor ph`` draws another one.

``--samples`` is the water measured by hand. Without it, a slow drift stays hidden. In ``clean.csv``, the wrong values are empty.

Options
-------

.. cli-options:: plant-sensors

The same in Python
------------------

.. code-block:: python

   import watex as wx

   check = wx.SensorCheck(limits={"turbidity": (0, 1000)})
   check.fit("plant/records.csv", samples="plant/samples.csv")
   check.problems_
   check.clean_

.. seealso::

   :ref:`guide-plant-sensors` explains each problem.
