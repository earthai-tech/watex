.. _cli-water-watch:

watex water-watch: alerts of a station
======================================

.. rst-class:: wx-app-lead

Say when the water of a station changes more than usual, or passes your limits.

First run
---------

``watex example station`` writes the files of an invented station: its records, the visits, the pollutions and the samples:

.. code-block:: console

   $ watex example station st
   Written: 7 files in st
   $ watex water-watch st/records.csv --limits turbidity=400 --limits ph=6,9 --visits st/visits.csv --events st/events.csv --samples st/samples.csv --rules rules.json --figure watch.png
   Watch of a water
     state        green
     orange       4
     red          5
     grey         2
     green_share  85.68 %
     received     98.55 %
     (note: 1 message(s) come from a clock that started again, and were removed.
      Their true date is not known. 4 value(s) such as -127 mean that a probe did
      not answer (temperature), and are missing. 20 message(s) came more than
      once, and were joined. WATex needed 5.0 days to learn what is usual here.)
                 start                 end  state                                               reason
   2026-06-26 21:30:00 2026-06-27 01:00:00    red                                     pH 5.11, limit 6
   2026-06-29 03:15:00 2026-06-30 11:15:00    red                        turbidity 1030 NTU, limit 400
   2026-07-09 15:15:00 2026-07-10 03:15:00 orange                   turbidity 383 NTU, was 20.8 before
   2026-07-10 03:30:00 2026-07-11 15:00:00    red                         turbidity 482 NTU, limit 400
   2026-07-11 11:15:00 2026-07-12 08:30:00   grey                                conductivity is stuck
   2026-07-22 09:45:00 2026-07-22 22:15:00 orange                   turbidity 126 NTU, was 21.2 before
   2026-07-25 06:45:00 2026-07-25 16:30:00   grey no turbidity, no pH, no conductivity, no temperature
   2026-07-29 15:45:00 2026-07-30 04:15:00    red                                     pH 5.01, limit 6
   2026-08-06 13:00:00 2026-08-06 21:30:00 orange                   turbidity 200 NTU, was 34.8 before
   2026-08-13 03:15:00 2026-08-13 15:45:00    red                                     pH 5.15, limit 6
   2026-08-22 00:00:00 2026-08-22 12:30:00 orange               conductivity 361 µS/cm, was 184 before
   Written: rules.json

   Review of the alerts
     seen          6
     missed        0
     false_alerts  3
     per_month     1
     delay         0.25 h
     seen_low      0.5407
     seen_high     1
     confirmed     0.8333
     (note: 3 alert(s) have no sample in the 6h that followed. There are 6
      event(s). Look at the range: the part that is seen is not well known.)
   Written: watch.png

.. figure:: /images/cli/water_watch_watch.png
   :alt: Turbidity of three months, with its alerts.
   :align: center
   :width: 85%

   The alerts on the turbidity of the station.

``--events`` are the pollutions that really happened. Without them, WATex cannot count the false alerts.

Texts to send
-------------

``--sms`` prints one text for each alert, instead of the table. Your own program sends them:

.. code-block:: console

   $ watex water-watch st/records.csv --limits turbidity=400 --limits ph=6,9 --visits st/visits.csv --sms
   Watch of a water
     state        green
     orange       4
     red          5
     grey         2
     green_share  85.68 %
     received     98.55 %
     (note: 1 message(s) come from a clock that started again, and were removed.
      Their true date is not known. 4 value(s) such as -127 mean that a probe did
      not answer (temperature), and are missing. 20 message(s) came more than
      once, and were joined. WATex needed 5.0 days to learn what is usual here.)
   RED 26/06 21:30: pH 5.11, limit 6. Take a sample now.
   RED 29/06 03:15: turbidity 1030 NTU, limit 400. Take a sample now.
   ORANGE 09/07 15:15: turbidity 383 NTU, was 20.8 before. Look at the site, take a sample.
   RED 10/07 03:30: turbidity 482 NTU, limit 400. Take a sample now.
   GREY 11/07 11:15: conductivity is stuck. Check the station.
   ORANGE 22/07 09:45: turbidity 126 NTU, was 21.2 before. Look at the site, take a sample.
   GREY 25/07 06:45: no turbidity, no pH, no conductivity, no temperature. Check the station.
   RED 29/07 15:45: pH 5.01, limit 6. Take a sample now.
   ORANGE 06/08 13:00: turbidity 200 NTU, was 34.8 before. Look at the site, take a sample.
   RED 13/08 03:15: pH 5.15, limit 6. Take a sample now.
   ORANGE 22/08 00:00: conductivity 361 uS/cm, was 184 before. Look at the site, take a sample.

``--rules`` writes the limits for the board of the station. :ref:`guide-water-alerts-board` explains this file.

Options
-------

.. cli-options:: water-watch

The same in Python
------------------

.. code-block:: python

   import watex as wx

   watch = wx.WaterWatch({"turbidity": 400, "ph": (6, 9)})
   watch.fit("st/records.csv", visits="st/visits.csv")
   watch.messages()

.. seealso::

   :ref:`guide-water-alerts` explains the states, and tests them on real rivers.
