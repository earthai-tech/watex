.. _guide-uncertainty-limits:

Uncertainty: when an interval cannot be trusted
===============================================

An interval keeps its promise for sites that look like the known ones. This page shows how to choose its size,
then breaks the promise on purpose, to see what the failure looks like.

Choose the coverage
-------------------

A higher :term:`coverage` costs a wider interval. Compare four of them on all the boreholes of Bagoue:

.. code-block:: pycon

   >>> import watex as wx
   >>> from watex.uncertainty import ConformalRegressor, check_coverage
   >>> X, flow = wx.datasets.load_bagoue(return_X_y=True)
   >>> places = X[["easting", "northing"]]
   >>> features = ["power", "magnitude", "shape", "type"]
   >>> blocks = wx.SpatialBlockKFold(block_size=20_000)
   >>> def make(coverage):
   ...     model = wx.GroundwaterRegressor("ridge", features=features)
   ...     return ConformalRegressor(model, coverage=coverage, cv=blocks)
   >>> for coverage in (0.5, 0.8, 0.9, 0.95):
   ...     table = check_coverage(make(coverage), X, flow, cv=blocks, groups=places)
   ...     real, size = table.loc["all", ["coverage", "size"]]
   ...     low = table.loc["low", "coverage"]
   ...     print(f"{coverage:.0%}: real {real:.0%}, low flows {low:.0%}, {size:.1f} m3/h wide")
   50%: real 52%, low flows 39%, 0.8 m3/h wide
   80%: real 80%, low flows 74%, 1.6 m3/h wide
   90%: real 91%, low flows 90%, 2.1 m3/h wide
   95%: real 96%, low flows 94%, 2.4 m3/h wide

The real coverage follows the one that was asked. The low flows are below it, mostly when the coverage is
small. For a village pump, ask for
0.95 rather than 0.9: the interval grows by a few tenths of m³/h only.

Sites that do not look alike
----------------------------

Now learn from the narrow anomalies only, and predict the wide ones. This is what happens when a model of one campaign is
used in a place with larger structures:

.. code-block:: pycon

   >>> narrow = X["power"] < X["power"].quantile(0.6)
   >>> model = make(0.9).fit(X[narrow], flow[narrow], groups=places[narrow])
   >>> band = model.predict_interval(X[~narrow])
   >>> real = flow[~narrow]
   >>> inside = (real >= band["low"]) & (real <= band["high"])
   >>> print(f"{inside.mean():.0%} inside, instead of 90%")
   80% inside, instead of 90%
   >>> print(f"above: {(real > band['high']).mean():.0%}, below: {(real < band['low']).mean():.0%}")
   above: 15%, below: 6%

The interval is wrong more often than promised, and nothing in the numbers warns you: they look like the others.
The mistakes also have a direction: most of these flows are higher than the interval.

Change of rock
--------------

A new geology is the usual fear. Hide one rock after the other, learn from the rest, and count:

.. code-block:: pycon

   >>> for rock in X["geology"].value_counts().index:
   ...     here = X["geology"] == rock
   ...     model = make(0.9).fit(X[~here], flow[~here], groups=places[~here])
   ...     band = model.predict_interval(X[here])
   ...     inside = (flow[here] >= band["low"]) & (flow[here] <= band["high"])
   ...     print(f"{rock}: {inside.mean():.0%} of {here.sum()}")
   GRANITES: 88% of 239
   VOLCANO-SEDIM. SCHISTS: 88% of 82
   GEOSYN. GRANITES: 84% of 74
   GNEISS-MIGMATITES: 89% of 36

In Bagoue the promise nearly holds from one rock to another. It could have failed, and only this
test can say so. Do it on your own data before you use a model on a rock that it does not know.

A check before each prediction
------------------------------

Compare the new sites with the known ones. A value outside the known range is a guess:

.. code-block:: pycon

   >>> known, new = X[narrow], X[~narrow]
   >>> for name in ("power", "magnitude"):
   ...     low, high = known[name].min(), known[name].max()
   ...     outside = ~new[name].between(low, high)
   ...     print(f"{name}: {outside.mean():.0%} of the new sites are outside")
   power: 100% of the new sites are outside
   magnitude: 25% of the new sites are outside

:class:`~watex.GroundwaterExploration` does this for you: its column ``caution`` names these features.

.. important::

   When a check fails, do not widen the interval by hand. Drill or find a few boreholes in the new place, add them to the
   table, and fit again.
