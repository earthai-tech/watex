.. _cli-station-network:

watex station-network: where a pollution came in
================================================

.. rst-class:: wx-app-lead

Join the alerts of several stations, and name the part of the river where the pollution came in.

First run
---------

.. code-block:: console

   $ watex example station st
   Written: 7 files in st
   $ watex station-network st/river.csv --order S1 --order S2 --order S3 --visits st/river_visits.csv --figure river.png
   Network of stations
     hours  6.25 h
     (note: 3 message(s) come from a clock that started again, and were removed.
      Their true date is not known. 15 value(s) such as -127 mean that a probe
      did not answer (temperature), and are missing. 60 message(s) came more than
      once, and were joined.)
   from to  hours  link
     S1 S2   3.25 0.463
     S2 S3      3 0.489
   Where each pollution came in:
                 start    reach    seen_by silent  state     quantity  value
   2026-06-09 11:45:00 above S1 S1, S2, S3        orange    turbidity    164
   2026-06-19 12:00:00 above S1 S1, S2, S3        orange           ph    5.3
   2026-06-27 18:15:00 S1 to S2     S2, S3        orange conductivity    307
   2026-06-28 21:30:00 above S1 S1, S2, S3        orange    turbidity   36.6
   2026-07-09 07:15:00 S1 to S2     S2, S3        orange conductivity    303
   2026-07-09 08:30:00 above S1         S1     S2 orange    turbidity    102
   2026-07-16 21:15:00 above S1 S1, S2, S3        orange    turbidity   39.9
   2026-07-31 09:45:00 above S1 S1, S2, S3        orange    turbidity    174
   2026-08-19 00:30:00 S1 to S2     S2, S3        orange conductivity    306
   2026-08-22 15:00:00 S2 to S3         S3        orange           ph    5.3
   2026-08-27 22:45:00 above S1 S1, S2, S3        orange    turbidity   50.4
   Written: river.png

.. figure:: /images/cli/station_network_river.png
   :alt: The same flood at three stations, moved by the time of the water.
   :align: center
   :width: 85%

   The same water at the three stations.

Give ``--order`` once for each station, from upstream to downstream.

Options
-------

.. cli-options:: station-network

The same in Python
------------------

.. code-block:: python

   import watex as wx

   network = wx.StationNetwork(["S1", "S2", "S3"]).fit("st/river.csv")
   network.locate(visits="st/river_visits.csv")

.. seealso::

   :ref:`guide-station-network` explains the time of the water.
