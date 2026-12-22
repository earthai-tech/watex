.. _guide-uncertainty:

Say how sure a prediction is
============================

A model that announces 2.1 m3/h does not say if 0.5 is possible. The person who
pays for the borehole needs to know. :mod:`watex.uncertainty` adds an interval to
any model, by looking at its errors at boreholes that it did not see. This method
is called :term:`conformal prediction`.

An interval for a flow
----------------------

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

Is the promise kept?
--------------------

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

Several possible classes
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

Go further
----------

.. toctree::
   :maxdepth: 1

   uncertainty_limits
