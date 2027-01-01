.. _guide-uncertainty:

Uncertainty of a prediction
===========================

A model that announces 2.1 m3/h does not say if 0.5 is possible. The person who
pays for the borehole needs to know. :mod:`watex.uncertainty` adds an interval to
any model, by looking at its errors at boreholes that it did not see. This method
is called :term:`conformal prediction`.

Interval of a flow
------------------

The model learns from Bagoue, without the two features that are doubtful for dry
boreholes (:ref:`guide-learning` explains why). ``cv`` gives whole squares of
20 km to the test, so the errors are those of a new area:

.. code-block:: pycon

   >>> import watex as wx
   >>> from watex.uncertainty import ConformalRegressor
   >>> X, flow = wx.datasets.load_bagoue(return_X_y=True)
   >>> places = X[["easting", "northing"]]
   >>> features = ["power", "magnitude", "shape", "type", "geology"]
   >>> model = ConformalRegressor(
   ...     wx.GroundwaterRegressor(features=features, random_state=0),
   ...     coverage=0.9,
   ...     cv=wx.SpatialBlockKFold(block_size=20_000),
   ... )
   >>> model = model.fit(X, flow, groups=places)
   >>> model.predict_interval(X[:3]).round(1)
      prediction  low  high
   0         2.1  0.9   3.4
   1         0.9  0.2   1.7
   2         0.7  0.0   1.5

With a :term:`coverage` of 0.9, nine boreholes out of ten should fall inside. The
intervals are wide because the flow is hard to predict. A narrow one that is
wrong would be worse. Large flows have wider intervals, since their errors are
larger.

``predict_chance`` answers the question of the driller directly: what is the
chance to pass 1 m3/h?

.. code-block:: pycon

   >>> model.predict_chance(X[:3], 1).round(2)
   array([0.85, 0.28, 0.16])

Control of the coverage
-----------------------

:func:`~watex.uncertainty.check_coverage` hides areas one after the other and
counts how often the interval held the real flow:

.. code-block:: pycon

   >>> from watex.uncertainty import check_coverage
   >>> simple = ConformalRegressor(
   ...     wx.GroundwaterRegressor("ridge", features=features),
   ...     cv=wx.SpatialBlockKFold(block_size=20_000),
   ... )
   >>> check_coverage(
   ...     simple,
   ...     X,
   ...     flow,
   ...     cv=wx.SpatialBlockKFold(block_size=20_000),
   ...     groups=places,
   ... ).round(2)
           sites  coverage  size
   all       431      0.91  2.05
   low       143      0.88  0.96
   middle    144      0.93  2.05
   high      144      0.91  3.71

Read more than the first line. A model can keep its promise on average and break
it for the low flows, which matter most in a village. ``size`` is the usual width
of the intervals: between two models with a good coverage, take the one with the
narrower intervals.

Sets of possible classes
------------------------

For classes, :class:`~watex.uncertainty.ConformalClassifier` gives all those that
remain possible:

.. code-block:: pycon

   >>> from watex.uncertainty import ConformalClassifier
   >>> classes = ConformalClassifier(
   ...     wx.GroundwaterClassifier("logistic", features=features)
   ... )
   >>> classes = classes.fit(X, wx.flow_classes(flow))
   >>> classes.predict_set(X[:3])
        FR0    FR1   FR2    FR3
   0  False  False  True   True
   1  False   True  True  False
   2  False   True  True  False

One ``True`` means that the model is sure. Two or three mean that the geophysics
cannot separate these classes at this site, and that another survey would help
more than another model.

.. note::

   The coverage is an average over sites like those that the model knows. It is
   not a promise for one borehole, and not for another geology.

Calculation of the interval
---------------------------

The method has three steps, and :ref:`theory-validation` gives the reasons:

1. Hide a part of the boreholes, train on the others, and predict the hidden ones. Do it until each borehole was hidden once.
2. Divide each error by the size of the prediction, :eq:`eq-conformal-error`.
3. Take the value that 90 percent of the errors do not pass, and put it around each new prediction, :eq:`eq-conformal-interval`.

``errors_`` keeps the values of the second step, so you can make the interval of the first borehole by hand:

.. code-block:: pycon

   >>> import numpy as np
   >>> usual = np.abs(model.errors_)
   >>> print(f"half of the errors: under {np.median(usual):.2f}, nine of ten: under {np.quantile(usual, 0.9):.2f}")
   half of the errors: under 0.15, nine of ten: under 0.38

.. figure:: /images/user_guide/uncertainty_intervals.png
   :alt: Intervals of forty boreholes with their real flows, and the errors against the prediction.
   :align: center
   :width: 95%

   Left: forty boreholes in the order of their prediction, each hidden with its area. The interval is orange when it
   misses the real flow. Right: the errors grow with the prediction, and the interval with them.

Constant or growing width
-------------------------

``scaled=False`` gives the same width everywhere. On average it keeps the promise as well:

.. code-block:: pycon

   >>> equal = ConformalRegressor(
   ...     wx.GroundwaterRegressor("ridge", features=features),
   ...     cv=wx.SpatialBlockKFold(block_size=20_000),
   ...     scaled=False,
   ... )
   >>> check_coverage(
   ...     equal,
   ...     X,
   ...     flow,
   ...     cv=wx.SpatialBlockKFold(block_size=20_000),
   ...     groups=places,
   ... ).round(2)
           sites  coverage  size
   all       431      0.90  2.28
   low       143      0.99  1.59
   middle    144      0.97  2.33
   high      144      0.72  2.52

But the average hides two opposite errors. For the low flows the interval is too wide, and holds nearly everything. For the high flows
it holds only seven out of ten. Keep the default for flows, and use ``scaled=False`` for a result whose errors do not grow, such as a
depth.

Other coverage with the same model
----------------------------------

``coverage`` can change after the fit, for one table:

.. code-block:: pycon

   >>> for coverage in (0.5, 0.8, 0.95):
   ...     low, high = model.predict_interval(X[:1], coverage=coverage)[["low", "high"]].iloc[0]
   ...     print(f"{coverage:.0%}: from {low:.1f} to {high:.1f} m3/h")
   50%: from 1.6 to 2.6 m3/h
   80%: from 1.2 to 3.0 m3/h
   95%: from 0.6 to 3.7 m3/h

Say the coverage each time that you write an interval. "Between 1.6 and 2.6" and "between 0.6 and 3.7" are the same borehole.

Correction with new boreholes
-----------------------------

A few boreholes of a new season are not enough to train a model, but they can check the promise and correct it.
``model.calibrate(X_new, flow_new)`` keeps the model and takes the errors of the new sites only. Give it 30 sites or more: with ten errors, nobody knows
which value nine out of ten do not pass. :ref:`guide-uncertainty-limits` uses it when the rock changes.

When results arrive one after the other, ``model.update(X_new, flow_new)`` adds their errors to the known ones. With ``recent=60``, only the last 60
errors count, so the interval follows a change.

Coverage of each class
----------------------

A rare class is easily sacrificed: the average stays good. By default WATex keeps the promise in each class. Compare with
``by_class=False``:

.. code-block:: pycon

   >>> y = wx.flow_classes(flow)
   >>> simple = wx.GroundwaterClassifier("logistic", features=features)
   >>> for by_class in (True, False):
   ...     sets = ConformalClassifier(simple, by_class=by_class)
   ...     table = check_coverage(sets, X, y)
   ...     print(by_class, table["coverage"].round(2).to_dict())
   True {'all': 0.92, 'FR0': 0.95, 'FR1': 0.92, 'FR2': 0.9, 'FR3': 0.95}
   False {'all': 0.91, 'FR0': 0.85, 'FR1': 0.94, 'FR2': 0.93, 'FR3': 0.83}

Without it, the dry boreholes, FR0, and the best ones, FR3, are missed more often than one time out of ten. These are the two classes that a
project asks about.

The number of possible classes also says how much the survey is worth:

.. code-block:: pycon

   >>> classes.predict_set(X).sum(axis=1).value_counts().sort_index()
   1    104
   2    320
   3      7
   Name: count, dtype: int64

For one borehole out of four, the profile is enough to name one class. For most of the others, two remain. They are the sites where a
sounding is worth its price.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 24 20 56

   * - Option
     - Default
     - When to change it
   * - ``coverage``
     - 0.9
     - 0.8 for a first choice of sites, 0.95 for an expensive borehole
   * - ``cv``
     - 5 random parts
     - ``SpatialBlockKFold``, when the new sites are in another area
   * - ``scaled``
     - ``True``
     - ``False`` when the errors do not grow with the result
   * - ``by_class``
     - ``True``
     - ``False`` if only the average counts
   * - ``fit(groups=)``
     - none
     - The coordinates, with ``SpatialBlockKFold``

Complete script for your data
-----------------------------

This script learns from a table of boreholes, checks the promise in new areas, and writes the interval and the chance of each new
site: ``python study_uncertainty.py boreholes.csv sites.csv --minimum 1``. Without files, it uses Bagoue.

.. code-dropdown:: /../scripts/study_uncertainty.py
   :language: python
   :title: View the script: study_uncertainty.py

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   uncertainty_limits

.. code-dropdown:: /../scripts/generate_user_guide_uncertainty.py
   :language: python
   :title: View the script of the figure on this page
