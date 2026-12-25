.. _guide-water-trend:

Water supply: Follow a flow or a water level
============================================

The forecast of a village needs the loss of flow of its boreholes, and few people know it. :class:`~watex.WaterTrend` measures it from repeated visits,
and says when the data cannot tell.

Loss of flow each year
----------------------

The file :download:`visits.csv <data/visits.csv>` has two invented boreholes, visited twice a year for seven years:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> visits = pd.read_csv("visits.csv")
   >>> trend = wx.WaterTrend().fit(visits)
   >>> names = ["site", "visits", "change", "low", "high", "trend"]
   >>> trend.changes_[names].round(1)
     site  visits  change  low  high            trend
   0   F1      14    -4.9 -6.7  -3.5            falls
   1   F2      14     0.5 -1.3   1.6  no clear change

``change`` is in percent each year, with its 90 percent interval. F1 was made with a loss of 4.9 percent, and F2 with none.

.. figure:: /images/user_guide/water_trend.png
   :alt: Flow of borehole F1 at fourteen visits, with a falling line.
   :align: center
   :width: 85%

   ``trend.plot("F1")``. The flow changes with the season, but only values of the same season are compared.

Loss of flow in the forecast
----------------------------

.. code-block:: pycon

   >>> trend.sites_.round(1)
     site  decline  decline_error
   0   F1      4.9            1.0
   1   F2      0.0            0.9
   >>> villages = pd.DataFrame(
   ...     {"site": ["F1", "F2"], "population": [1500, 900], "flow": [4.6, 4]}
   ... )
   >>> table = villages.merge(trend.sites_, on="site")
   >>> supply = wx.SupplyForecast(growth=3).fit(table)
   >>> before = wx.SupplyForecast(growth=3).fit(villages)
   >>> before.deficit_chance_.round(2).tolist()
   [0.45, 0.06]
   >>> supply.deficit_chance_.round(2).tolist()
   [0.76, 0.06]

In village F1, the chance of a deficit in five years goes from 45 to 76 percent when the loss of flow is known. Here each village has one borehole with its name. ``decline_error`` replaces the usual error of the forecast.

Fall of the water level
-----------------------

With ``value="static_level"``, the change is in metres each year, and ``years_to_depth`` gives the time before the water reaches a depth:

.. code-block:: pycon

   >>> levels = pd.DataFrame(
   ...     {
   ...         "site": "F1",
   ...         "date": [f"{year}-03-01" for year in range(2019, 2026)],
   ...         "static_level": [12.1, 12.6, 12.8, 13.4, 13.5, 14.1, 14.4],
   ...     }
   ... )
   >>> water = wx.WaterTrend(value="static_level").fit(levels)
   >>> water.years_to_depth({"F1": 18}).round(1)
     site  depth  level  years  soonest  latest
   0   F1     18   14.4    9.6      8.3    10.5

Give the depth of the pump less the drawdown when it works. A time much longer than the visits is only a direction, not a date.

Visits that are enough
----------------------

- At least 4 visits during 2 years. Below this, the trend is ``"not enough data"``.
- The same season each year, or several seasons every year. With few visits in mixed seasons, the log warns you.
- The same way to measure: the same pump, after the same time of pumping, and a level at rest.
- A flow of zero is a failure. It is left out, and belongs to ``outage_days``.

On simulated boreholes, the 90 percent interval held the true change in 90 to 94 percent of them.

Method of the calculation
-------------------------

When there are at least three years for a season, WATex compares only the visits of the same season, and joins the seasons:

.. paper:: Hirsch et al. (1982)
   :doi: 10.1029/WR018i001p00107

   Hirsch, R. M., Slack, J. R., Smith, R. A. (1982). Techniques of trend analysis for monthly water quality data. *Water Resources
   Research*, **18**, 107-121.

With fewer, it takes the middle of all the slopes between two visits. In both cases, one wrong visit changes little.
