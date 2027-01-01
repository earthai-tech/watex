.. _cli-flood-forecast:

watex flood-forecast: turbidity some hours ahead
================================================

.. rst-class:: wx-app-lead

Announce a flood of mud some hours before it reaches the plant, from the rain upstream.

First run
---------

``watex example plant`` writes the files of an invented plant: its records, its jar tests and its hand samples.

.. code-block:: console

   $ watex example plant plant
   Written: 3 files in plant
   $ watex flood-forecast plant/records.csv --ahead 4h --table tested.csv --figure flood.png
   Turbidity forecast
     delay   5 h
     alert   171.7 NTU
     floods  20
   Tests that the model did not know:
                 error  floods_seen  false_alerts
   forecast       4.85         0.55           0.0
   stays as now  13.74         0.00           0.0
   After the last row of the file:
                  date  now  forecast   low  high  chance  warning
   2026-10-28 03:00:00 75.6     69.52 63.32 77.13     0.0    False
   Written: tested.csv
   Written: flood.png


.. figure:: /images/cli/flood_forecast_flood.png
   :alt: Measured and forecast turbidity in the largest flood.
   :align: center
   :width: 95%

   The largest flood of the tested part.

The file needs one value each hour or more often, with a date, the turbidity and one column for each rain gauge.

Options
-------

.. cli-options:: flood-forecast

The same in Python
------------------

.. code-block:: python

   import watex as wx

   forecast = wx.TurbidityForecast("4h").fit("plant/records.csv")
   forecast.predict()

.. seealso::

   :ref:`guide-flood-forecast` explains the delay and the false alerts.
