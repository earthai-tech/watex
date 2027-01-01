.. _example-water-station:

An alert in the night
=====================

Three stations watch a river, 3 hours of water apart. A town takes its water 12 hours below the last one. On 24 June, one of them turns orange. Is it a pollution, where did it come in, and what must the
town do?

The river is invented, so the truth is known at the end. Each step uses only what the stations had sent at 12:30:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> river = wx.simulate_station(60, sites=3)
   >>> now = pd.Timestamp("2026-06-24 12:30")
   >>> records = wx.read_station(river.records)
   >>> records = records[records["date"] <= now]
   >>> visits = river.visits[river.visits["date"] <= now]

State of each station
---------------------

.. code-block:: pycon

   >>> limits = {"turbidity": 400, "ph": (4.5, 9.5)}
   >>> watches = {}
   >>> for site in ("S1", "S2", "S3"):
   ...     watches[site] = wx.WaterWatch(limits).fit(records, visits=visits, site=site)
   ...     print(site, watches[site].state_, round(watches[site].received_, 1))
   S1 green 98.9
   S2 green 98.9
   S3 orange 98.9
   >>> print(watches["S3"].messages()[-1])
   ORANGE S3 24/06 11:30: pH 5.46, was 7 before, conductivity 261 uS/cm, was 160 before. Look at the site, take a sample.

S1 and S2 are green, and not grey: they work, and they saw nothing. So the alert is not a flood, which would pass all three.

Is the probe wrong?
-------------------

Three checks take a minute. Did somebody clean the probe today? Did the value stay stuck? Did the other probes of the station move?

.. code-block:: pycon

   >>> print(visits.loc[visits["site"] == "S3", "date"].max())
   2026-06-15 23:45:00
   >>> check = wx.SensorCheck().fit(records, site="S3")
   >>> print(len(check.problems_))
   0
   >>> last = watches["S3"].data_.set_index("date")
   >>> names = ["turbidity", "ph", "conductivity", "level"]
   >>> print(last.loc["2026-06-24 10:45":"2026-06-24 12:30", names].to_string())
                        turbidity    ph  conductivity  level
   date
   2026-06-24 10:45:00       18.8  7.02         160.0    0.8
   2026-06-24 11:00:00       16.7  7.04         159.0    0.8
   2026-06-24 11:15:00       20.5  6.52         195.0    0.8
   2026-06-24 11:30:00       22.1  5.96         227.0    0.8
   2026-06-24 11:45:00       22.6  5.43         258.0    0.8
   2026-06-24 12:00:00       25.1  5.45         259.0    0.8
   2026-06-24 12:15:00       24.6  5.43         260.0    0.8
   2026-06-24 12:30:00       25.9  5.46         261.0    0.8

The last cleaning was nine days ago, and no value is stuck. The pH fell by 1.5 in half an hour and stays there, and the conductivity rose at the same minute. Two probes do not fail together. The level did not move.

.. figure:: /images/examples/water_station_ph.png
   :alt: pH of the third station, with the orange alert at the end.
   :align: center
   :width: 95%

   The pH of S3 until 12:30. Nothing like this happened before.

Where did it come in?
---------------------

.. code-block:: pycon

   >>> network = wx.StationNetwork(["S1", "S2", "S3"]).fit(records)
   >>> print(network.reaches_.round(2).to_string(index=False))
   from to  hours  link
     S1 S2   2.75  0.62
     S2 S3   3.25  0.59
   >>> found = network.locate(watches)
   >>> print(found[["start", "reach", "seen_by", "value"]].tail(1).to_string(index=False))
                 start    reach seen_by  value
   2026-06-24 11:30:00 S2 to S3      S3  261.0

Between S2 and S3. The water takes 3 hours to cross this reach, and it was still normal at S2 three hours before. The team goes to this bank, not to the whole river.

What to do now
--------------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - When
     - What
   * - 12:30
     - Take a sample at S3, and keep it cold. The probe says "acid", and the laboratory will say which one
   * - 12:45
     - Call the town. The water of 11:15 arrives at its intake about 23:15, so it has more than ten hours to fill its tanks and close the intake
   * - 13:30
     - Walk the bank from S3 up to S2: a pipe, a truck, dead fish
   * - Each hour
     - Look at S3. The alert ends when the pH is back, and the town opens 12 hours later, after its own analysis

WATex gives the time and the place. It does not decide to close an intake.

Two months later
----------------

Each alert was checked on the site, so the stations can be judged:

.. code-block:: pycon

   >>> rows = []
   >>> for site in ("S1", "S2", "S3"):
   ...     watch = wx.WaterWatch(limits).fit(river.records, visits=river.visits, site=site)
   ...     here = river.events[river.events["site"] <= site]
   ...     review = wx.AlertReview(within="12h").fit(watch, here)
   ...     rows.append((site, review.seen_, review.missed_, review.false_alerts_))
   >>> print(pd.DataFrame(rows, columns=["site", "seen", "missed", "false"]).to_string(index=False))
   site  seen  missed  false
     S1     2       0      1
     S2     2       0      1
     S3     4       0      0

An event that came in at S1 passes S2 and S3 too, so each station counts those above it. Nothing was missed, and the acid of 24 June was real:

.. code-block:: pycon

   >>> print(river.events.iloc[[1]].to_string(index=False))
                 start                 end kind site
   2026-06-24 11:15:00 2026-06-24 23:00:00 acid   S3

Your own station
----------------

The script below does these steps with your files:
``python study_water_station.py records.csv --limits turbidity=400 ph=6,9 --visits visits.csv --events events.csv``. Without files, it uses an invented station.

.. code-dropdown:: /../scripts/study_water_station.py
   :language: python
   :title: View the script: study_water_station.py

:ref:`guide-water-stations` explains each tool, and :ref:`theory-water-alerts` its equations.

.. code-dropdown:: /../scripts/generate_example_water_station.py
   :language: python
   :title: View the script of the figures on this page
