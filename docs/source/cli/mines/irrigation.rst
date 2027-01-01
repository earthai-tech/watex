.. _cli-irrigation:

watex irrigation: area, salt and metals
=======================================

.. rst-class:: wx-app-lead

Plan the irrigation of a field with a difficult water.

First run
---------

Here 100 m3/day go to 2 hectares of maize during 150 dry days:

.. code-block:: console

   $ watex example mine-water mine
   Written: 4 files in mine
   $ watex irrigation mine/samples.csv --flow 100 --area 2 --days 150 --crop maize --figure field.png
   Irrigation plan
     area      2 ha
     enough    1.285 ha
     depth     750 mm/year
     leaching  0.08184
     status    above a limit
     (note: Columns that were not read: date. Values below a detection limit were
      replaced with half the limit: cadmium, cyanide, lead. The highest of 13
      samples is taken for each substance. The flow is enough for 1.3 ha, not for
      2 ha. Not measured: nickel. Measure them before you irrigate with the water
      of a mine.)
   substance   value  limit  adjusted           status    gain
     arsenic  0.0457    0.1       0.1 within the limit   0.132
     cadmium 0.00098   0.01      0.01 within the limit 0.00283
    fluoride    0.48      1         1 within the limit    1.38
        iron    1.37      5         5 within the limit    3.95
        lead   0.006      5         5 within the limit  0.0173
   manganese   0.253    0.2       0.2  above the limit    0.73
   Written: field.png

.. figure:: /images/cli/irrigation_field.png
   :alt: Each metal divided by its limit for irrigation.
   :align: center
   :width: 85%

   The manganese is above its limit, the others are not.

``enough`` is the area that the flow can irrigate. ``gain`` is what the soil receives in a year, in mg/kg.

Options
-------

.. cli-options:: irrigation

The same in Python
------------------

.. code-block:: python

   import watex as wx

   plan = wx.IrrigationPlan(100, area=2, days=150, crop="maize")
   plan.fit("mine/samples.csv").table_

.. seealso::

   :ref:`guide-water-shares` explains the salt and the soil.
