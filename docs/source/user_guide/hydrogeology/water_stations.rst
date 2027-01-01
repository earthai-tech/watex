.. _guide-water-stations:

Stations that measure a water
=============================

A small station in a river sends the turbidity, the pH, the conductivity and the temperature every few minutes. To measure is the easy part. Then the probes get dirty, messages
are lost, the battery empties, and somebody must decide if a change is a pollution. These tools start where the message arrives:

.. list-table::
   :header-rows: 1
   :widths: 46 24 30

   * - Question
     - Tool
     - What you need
   * - What did the station really send?
     - :func:`~watex.io.read_station`
     - Its file or its messages
   * - Which probe is broken?
     - :class:`~watex.SensorCheck`
     - The same table
   * - How wrong is a dirty probe?
     - :class:`~watex.ProbeCorrection`
     - The readings of each visit
   * - Is this change a pollution?
     - :class:`~watex.WaterWatch`
     - Some weeks of records
   * - Can we trust the alerts?
     - :class:`~watex.AlertReview`
     - What really happened
   * - Where did it enter the river?
     - :class:`~watex.StationNetwork`
     - Two stations or more
   * - Does the station live without sun?
     - :class:`~watex.StationPower`
     - The current of each part
   * - What does a station cost for a month?
     - :class:`~watex.ServiceCost`
     - Prices, with their ranges

They work with any station, from a cheap board to a professional probe, because they read a table. They do not program the board, host a server or send a message: they give the rules and the texts to do it.

The pages below use an invented station, whose true water and pollutions are known:

.. code-block:: pycon

   >>> import watex as wx
   >>> station = wx.simulate_station()
   >>> [table for table in station._fields]
   ['records', 'visits', 'events', 'samples', 'truth']
   >>> print(station.records.head(3).to_string())
                    date  turbidity    ph  conductivity  temperature  level  rain  battery
   0 2026-06-01 00:00:00       13.9  6.97         179.0         26.2    0.8   0.0     3.86
   1 2026-06-01 00:15:00       14.7  6.98         178.0         26.1    0.8   0.0     3.85
   2 2026-06-01 00:30:00       14.1  6.97         178.0         26.1    0.8   0.0     3.84

:ref:`guide-water-alerts` also tests the alerts on measurements of real rivers.

.. warning::

   These probes do not see germs, arsenic or pesticides. A green station does not mean that people can drink the water. An alert says where and when to take a sample,
   and the laboratory answers.

.. toctree::
   :maxdepth: 1

   station_files
   probe_correction
   water_alerts
   station_network
   station_power
