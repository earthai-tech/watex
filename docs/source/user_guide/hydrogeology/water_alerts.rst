.. _guide-water-alerts:

Water stations: Alerts
======================

A station that cries every week is switched off after a month. :class:`~watex.WaterWatch` gives one of four states to each measurement:

.. list-table::
   :header-rows: 1
   :widths: 14 46 40

   * - State
     - Meaning
     - What to do
   * - Green
     - Nothing is unusual
     - Nothing
   * - Orange
     - The water changed much more than usual here, twice in a row
     - Look at the site, take a sample
   * - Red
     - A value is outside your limits
     - Take a sample now
   * - Grey
     - A probe or the messages stopped
     - Check the station. It is not a green

Give the limits that fit the use of the water. WATex has none for a river:

.. code-block:: pycon

   >>> import watex as wx
   >>> station = wx.simulate_station()
   >>> watch = wx.WaterWatch({"turbidity": 400, "ph": (6, 9)})
   >>> watch = watch.fit(station.records, visits=station.visits)
   >>> print(watch.orange_, watch.red_, watch.grey_, round(watch.green_share_))
   4 5 2 86
   >>> print(*watch.messages(), sep="\n")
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

Each state uses only what was known at its date, so the three months show what the station would have said. ``visits`` are the dates when somebody cleaned the probes, because a clean
probe jumps and this is not a pollution. Each text fits in one SMS, with the most unusual value of the alert.

.. figure:: /images/user_guide/water_watch.png
   :alt: Turbidity of three months, with the alerts in orange, red and grey.
   :align: center
   :width: 95%

   ``watch.plot("turbidity")``. The floods of the river are not orange, because the station also measures the level.

Count the false alerts
----------------------

:class:`~watex.AlertReview` compares the alerts with what happened:

.. code-block:: pycon

   >>> review = wx.AlertReview()
   >>> review = review.fit(watch, station.events, samples=station.samples)
   >>> print(review.seen_, review.missed_, review.false_alerts_, review.delay_)
   6 0 3 0.25
   >>> print(round(review.seen_low_, 2), round(review.seen_high_, 2))
   0.54 1.0

All six pollutions were seen after 15 minutes, with three false alerts in three months: two floods passed the limit of 400 NTU, and one of them was told twice, when it began and when it passed the limit. Six of six is not 100 percent. With so few events, the true part could be as low as 54 percent, so keep
writing what you find at each alert.

On real rivers
--------------

WATex has the real turbidity of the Mara River, in Kenya and Tanzania, every hour. No pollution is known in this record. Three months of it:

.. code-block:: pycon

   >>> from watex.datasets import load_mara
   >>> mara = load_mara()
   >>> mara.columns.tolist()
   ['date', 'flow', 'turbidity']

Two other rivers, in Australia, have the conductivity, the turbidity and the level (Leigh and others, 2019). The five series last 9 to 12 months. In each one, 100 pollutions were added by calculation, one by one and outside the floods, and three
rules looked for them:

.. list-table:: Mean of five real series. The turbidity is multiplied by 4, or the conductivity by 1.4
   :header-rows: 1
   :widths: 37 21 21 21

   * - Rule
     - False alerts in a month
     - Sudden pollution seen
     - Slow one seen
   * - Three standard deviations
     - 2.1
     - 72 %
     - 73 %
   * - ``slow=None``
     - 0.3
     - 94 %
     - 5 %
   * - :class:`~watex.WaterWatch`
     - 0.5
     - 95 %
     - 58 %
   * - ``sensitivity=2``
     - 1.2
     - 97 %
     - 68 %
   * - ``sensitivity=4``
     - 0.3
     - 88 %
     - 46 %

A sudden pollution lasts 12 hours. A slow one takes a day to arrive, and has two days to be seen. The rule of three standard deviations is the usual one: a value is unusual when it is far from the mean of the last 14 days. It gives four times more false alerts, sees fewer sudden
pollutions, and more slow ones.

.. figure:: /images/user_guide/water_watch_real.png
   :alt: False alerts in a month against the part of the pollutions that is seen, for both rules on five real series.
   :align: center
   :width: 85%

   Each point is one series. The best place is at the top left.

This table tests each rule alone. The same test with the complete :class:`~watex.WaterWatch`, on copies of the records with a pollution every 20 days, sees 94 percent of 299 sudden pollutions and 55 percent of 299 slow ones. The script runs it on your own record.

.. code-dropdown:: /../scripts/test_water_alerts.py
   :language: python
   :title: View the script: test_water_alerts.py

The Mara is the hardest river: 77 percent of the sudden pollutions, with one false alert in a month. An alert that looks false may also be a real event that nobody noted. And nobody knows how a real pollution
would look at your site.

.. _guide-water-alerts-board:

Put the rules in the station
----------------------------

A network can be down on the day of the pollution. ``write_rules`` writes the limits of today in a small file, and a board can apply them alone:

.. code-block:: pycon

   >>> rules = watch.rules()
   >>> for name, rule in rules["quantities"].items():
   ...     print(name, rule)
   turbidity {'low': None, 'high': 400.0, 'relative': True, 'before': 24, 'change': 1.5, 'slow_before': 192, 'slow_change': 3.12966}
   ph {'low': 6.0, 'high': 9.0, 'relative': False, 'before': 24, 'change': 0.315, 'slow_before': 192, 'slow_change': 0.48}
   conductivity {'low': None, 'high': None, 'relative': True, 'before': 24, 'change': 1.1, 'slow_before': 192, 'slow_change': 1.331}
   temperature {'low': None, 'high': None, 'relative': False, 'before': 24, 'change': 2.1, 'slow_before': 192, 'slow_change': 2.7}

For the turbidity, the board keeps its last 24 values. When the new one is more than 1.5 times their median, or less than the median divided by 1.5, twice in a row, it is an orange. When ``relative`` is false, as for the pH, the change is a difference. The ``slow`` numbers work in the same way, with the last 192 values. Write this file again every month, because the
usual changes follow the season.

How it works
------------

The value is compared with the median of the last 6 hours, and with the one of the last 2 days. Both changes are compared with the usual changes of the last 14 days at this place. So a river that moves a lot gets a larger limit
than a quiet one, without any setting. :ref:`theory-water-alerts` gives the equations.

In a flood, all the values change fast. If the station measures the level, the flow or the rain, WATex does not call this an orange. Without them, it says so in ``fit_log_``, and each flood can be an alert.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 24 18 58

   * - Option
     - Default
     - When to change it
   * - ``limits``
     - none
     - Always, with the numbers of your authority or of your plant
   * - ``sensitivity``
     - 3
     - 2 if a missed pollution is worse than a useless trip, 4 if nobody can go often
   * - ``slow``
     - ``"2D"``
     - ``None`` when only sudden pollutions matter
   * - ``confirm``
     - 2
     - 3 with a probe that jumps often. Each one costs the time of a measurement
   * - ``window``
     - ``"14D"``
     - Longer for a quiet lake

Limits of the method
--------------------

- A pollution during a flood is seen only if it passes your limits. After a flood, a slow one is not looked for during two days.
- A leak that grows for weeks becomes the usual water. Only your limits and the samples see it.
- A change that stays for more than two days becomes the usual water too, and its alert ends.
- The probes do not say what the pollution is.
- The first 5 days are grey, because WATex does not know the place yet.

In a terminal, use :ref:`watex water-watch <cli-water-watch>`.

.. dropdown:: Citation of the data
   :animate: fade-in
   :color: secondary

   Sandy Creek and Pioneer River, Queensland: Leigh, C., Alsibai, O., Hyndman, R. J., Kandanaarachchi, S., King, O. C., McGree, J. M., Neelamraju, C., Strauss, J., Talagala, P. D., Turner, R. D. R., Mengersen, K., Peterson, E. E. (2019).
   A framework for automated anomaly detection in high frequency water-quality data from in situ sensors. *Science of the Total Environment*, **664**, 885-898, https://doi.org/10.1016/j.scitotenv.2019.02.085. The values that the authors marked as wrong were taken out first.

.. code-dropdown:: /../scripts/generate_user_guide_water_stations.py
   :language: python
   :title: View the script of the figures on this page
