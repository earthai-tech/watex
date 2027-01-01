.. _guide-station-network:

Water stations: Several on one river
====================================

One station says that a pollution passed. Several say where it came in. The same water passes each of them, some hours later, and :class:`~watex.StationNetwork` finds these hours in the records:

.. code-block:: pycon

   >>> import watex as wx
   >>> river = wx.simulate_station(60, sites=3)
   >>> network = wx.StationNetwork(["S1", "S2", "S3"]).fit(river.records)
   >>> print(network.reaches_.round(2).to_string())
     from  to  hours  link
   0   S1  S2    3.0  0.97
   1   S2  S3    3.0  0.85

The names go from upstream to downstream. ``link`` is how much both stations look alike at this time. Under 0.3, WATex does not trust the hours: give yours with ``hours``. Dirty probes lower it, so correct them first.

``locate`` follows the water of each station, joins their alerts, and names the reach:

.. code-block:: pycon

   >>> found = network.locate(visits=river.visits)
   >>> print(found[["start", "reach", "seen_by", "quantity"]].to_string())
                   start     reach     seen_by      quantity
   0 2026-06-16 06:00:00  S2 to S3          S3  conductivity
   1 2026-06-24 11:30:00  S2 to S3          S3            ph
   2 2026-06-24 22:45:00  above S1  S1, S2, S3     turbidity
   3 2026-07-09 04:30:00  above S1  S1, S2, S3     turbidity
   4 2026-07-25 22:45:00  above S1  S1, S2, S3     turbidity
   5 2026-07-26 18:15:00  above S1  S1, S2, S3     turbidity
   >>> print(river.events[["start", "kind", "site"]].to_string())
                   start  kind site
   0 2026-06-16 04:45:00  salt   S3
   1 2026-06-24 11:15:00  acid   S3
   2 2026-07-09 04:15:00   mud   S1
   3 2026-07-26 18:00:00   mud   S1

The salt and the acid came in between S2 and S3, and only S3 saw them. The mud came in above S1, and all three saw it. So each of the four pollutions is at its true place. The two others, on 24 June and in the night of 25 July, are false: small
rises of the river that moved the mud.

.. figure:: /images/user_guide/station_network.png
   :alt: Turbidity of three stations around a flood, moved by the time of the water.
   :align: center
   :width: 95%

   ``network.plot()``. Once moved by 3 and 6 hours, the three records show the same water.

The reach tells the team where to walk. The time tells the people downstream how long they have: here three hours between two stations.

Limits
------

- A station that is grey cannot say that it saw nothing. Its name is then in ``silent``, and the reach can be wrong.
- The water is faster in a flood. The hours are those of the usual days.
- A pollution that mixes with the river can be too weak for the next station.

In a terminal, use :ref:`watex station-network <cli-station-network>`.

.. code-dropdown:: /../scripts/generate_user_guide_water_stations.py
   :language: python
   :title: View the script of the figures on this page
