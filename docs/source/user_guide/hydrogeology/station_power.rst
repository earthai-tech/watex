.. _guide-station-power:

Water stations: Energy and cost
===============================

Many stations stop in the rainy season, when the sun is low and the river is interesting. :class:`~watex.StationPower` adds the energy of each part. Measure the currents yourself with a meter, because the
notice of a board is often too good:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> parts = pd.DataFrame(
   ...     [
   ...         ("board asleep", 3.7, 0.5, None, "always"),
   ...         ("board awake", 3.7, 80, 40, "measure"),
   ...         ("probes", 5.0, 120, 30, "measure"),
   ...         ("network", 3.7, 250, 40, "message"),
   ...     ],
   ...     columns=["name", "volts", "current", "seconds", "per"],
   ... )
   >>> power = wx.StationPower(battery=22, panel=6).fit(parts)
   >>> print(power.table_.round(2).to_string(index=False))
           name  volts  current  seconds     per  daily  share
   board asleep    3.7      0.5      NaN  always   0.04   4.09
    board awake    3.7     80.0     40.0 measure   0.32  29.05
         probes    5.0    120.0     30.0 measure   0.48  44.17
        network    3.7    250.0     40.0 message   0.25  22.70
   >>> print(round(power.lasts_, 1), round(power.battery_needed_, 1), round(power.panel_needed_, 2), power.enough_)
   16.2 6.8 0.39 True

``current`` is in mA, and ``seconds`` is the time that the part works for each measurement or each message. The battery has 22 Wh, as two common cells of 3000 mAh, and the panel 6 W.

Measure every 15 minutes, or every 5?
-------------------------------------

.. code-block:: pycon

   >>> for every in ("5min", "15min", "1h"):
   ...     trial = wx.StationPower(22, 6, every=every).fit(parts)
   ...     print(every, round(trial.daily_, 2), round(trial.lasts_, 1))
   5min 2.68 6.6
   15min 1.09 16.2
   1h 0.49 35.9

With the real sun
-----------------

``simulate`` follows the battery day after day, with the sun of each day in kWh/m². Here two weeks with nearly no sun:

.. code-block:: pycon

   >>> days = power.simulate([4.5] * 5 + [0.05] * 14 + [4.5] * 5)
   >>> print(days.iloc[[0, 4, 11, 18, 19, 23]].round(2).to_string(index=False))
    day  sun  charge  works
      1 4.50    1.00   True
      5 4.50    1.00   True
     12 0.05    0.72   True
     19 0.05    0.44   True
     20 4.50    1.00   True
     24 4.50    1.00   True
   >>> bool(days["works"].all())
   True

The battery is at 44 percent after two weeks, and the station never stopped.

.. figure:: /images/user_guide/station_power.png
   :alt: Share of each part in the energy of a day.
   :align: center
   :width: 85%

   ``power.plot()``: the first thing to make smaller is the longest bar.

Cost of a station
-----------------

:class:`~watex.ServiceCost` counts stations with ``unit="station"``. The basis ``station`` is one station for one month. The amounts are invented, in francs:

.. code-block:: pycon

   >>> lines = pd.DataFrame(
   ...     [
   ...         ("subscription", "income", "station", 90e3, 80e3, 100e3, None),
   ...         ("network", "cost", "station", 5e3, 4e3, 8e3, None),
   ...         ("visits", "cost", "station", 20e3, 15e3, 35e3, None),
   ...         ("staff", "cost", "year", 6e6, 5e6, 8e6, None),
   ...         ("probes", "investment", None, 18e6, 14e6, 26e6, 3),
   ...     ],
   ...     columns=["name", "kind", "basis", "amount", "low", "high", "life"],
   ... )
   >>> cost = wx.ServiceCost(20, unit="station").fit(lines)
   >>> print(round(cost.cost_), round(cost.break_even_, 1), round(cost.loss_chance_, 2))
   75000 15.4 0.15

Do not forget that probes wear out. Here they cost as much as the visits and the network together.

Limits
------

- A cold or old battery holds less. Keep a reserve.
- A weak network makes the board try again and again, and its energy can double. Test the place before you build.

In a terminal, use :ref:`watex station-power <cli-station-power>`, and :ref:`watex service-cost <cli-service-cost>` for the price.

.. code-dropdown:: /../scripts/generate_user_guide_water_stations.py
   :language: python
   :title: View the script of the figures on this page
