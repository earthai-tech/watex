.. _guide-learning:

Machine learning for the flow
=============================

A region where many boreholes were drilled holds a lesson: which anomalies gave
water, and which did not. A model can learn it from the geophysics that was
measured before the drilling. The difficult part is not to train the model. It is
to know if it will still be right at a place where nobody drilled.

The example is the Bagoue region, in the north of Ivory Coast, with 431
boreholes. Each row has the features of the profile, the ``ohmic_area`` of the
sounding, the geology and the flow (m3/h):

.. code-block:: pycon

   >>> import watex as wx
   >>> X, flow = wx.datasets.load_bagoue(return_X_y=True)
   >>> X[["power", "magnitude", "shape", "type", "geology"]].head(3)
      power  magnitude shape type                 geology
   0    110        136     W   CP  VOLCANO-SEDIM. SCHISTS
   1     70        142     V   EC                GRANITES
   2     80         87     V   EC                GRANITES

The boreholes come from this paper:

.. paper:: Kouadio et al. (2022)
   :doi: 10.1029/2021WR031623

   Kouadio, K. L., Kouame, L. N., Drissa, C., Mi, B., Kouamelan, K. S., Gnoleba, S. P. D., Zhang, H., Xia, J. (2022). Groundwater flow rate prediction from
   geo-electrical features using support vector machines. *Water Resources Research*, **58**, e2021WR031623.

Check of the training data
--------------------------

The first question to ask is dry or not. The model answers with a warning:

.. code-block:: pycon

   >>> import warnings
   >>> with warnings.catch_warnings(record=True) as caught:
   ...     warnings.simplefilter("always")
   ...     model = wx.GroundwaterClassifier(random_state=0)
   ...     model = model.fit(X, flow > 0)
   >>> print(caught[0].message)
   'sfi' is 0 at 60 sites, and the result is False at 60 of them. If this value was filled in after drilling, the model learns the answer. Correct these sites, or leave out the feature.

The index ``sfi`` is exactly 0 at 60 of the 61 dry boreholes and nowhere else. It
looks as if it was filled in after the drilling. A model that sees it knows the
answer, and will know nothing in the field. The rest of this page therefore uses
the productive boreholes only.

Classes of flow
---------------

:func:`~watex.flow_classes` uses the limits of the 2022 paper: up to 1 m3/h, up
to 3 and more. :class:`~watex.GroundwaterClassifier` takes the table as it is,
with its text columns and missing values:

.. code-block:: pycon

   >>> wet = flow > 0
   >>> X, y = X[wet], wx.flow_classes(flow[wet])
   >>> model = wx.GroundwaterClassifier(random_state=0).fit(X, y)
   >>> model.features_
   ['power', 'magnitude', 'shape', 'type', 'sfi', 'ohmic_area', 'geology']
   >>> for line in model.fit_log_:
   ...     print(line)
   'borehole' was left out: it is a name.
   'easting' was left out: it is a position.
   'northing' was left out: it is a position.
   'lwi' was left out: it is known only after drilling.

Names and positions are left out, because the model would learn where the good
boreholes are instead of why. The level of water inrush, ``lwi``, is known only
after drilling. ``features=[...]`` replaces this choice. ``"random_forest"``,
``"svm"``, ``"logistic"`` or any model of scikit-learn can take the place of the
default one, and :class:`~watex.GroundwaterRegressor` predicts the flow itself.

Score in a new area
-------------------

A model that is tested on boreholes beside those that it knows gets a score that
is too good: neighbours look alike. :func:`~watex.validate_spatially` compares
three situations. The last one keeps whole squares of 10 km for the test:

.. code-block:: pycon

   >>> scores = wx.validate_spatially(
   ...     wx.GroundwaterClassifier(random_state=0),
   ...     X,
   ...     y,
   ...     places=X[["easting", "northing"]],
   ...     block_size=10_000,
   ... )
   >>> scores.round(2)
                 score  spread
   simple guess   0.33    0.00
   random sites   0.75    0.04
   new areas      0.76    0.05

The score is the :term:`balanced accuracy`: the part of right answers, where each
class counts the same. A guess gets 0.33 with three classes. The model gets 0.76
in new areas, the same as at random places, so it does not rely on the
neighbours. Had it fallen, only the last line would tell what to expect.

.. warning::

   In this table, ``power`` alone explains most of the flow, which is unusually
   strong. It should be checked in another region. A model of Bagoue also knows
   only the rocks of Bagoue: elsewhere, train it again with local boreholes.

Table of features from field files
----------------------------------

Your own table starts from surveys. :func:`~watex.collect_features` joins the
fitted surveys of each site, with one row for each:

.. code-block:: pycon

   >>> data = wx.datasets
   >>> sites = {
   ...     f"line {i}": wx.ResistivityProfiling().fit(data.load_gbalo(line=i))
   ...     for i in (2, 3)
   ... }
   >>> table = wx.collect_features({k: [v] for k, v in sites.items()})
   >>> table[["power", "magnitude", "shape", "sfi"]].round(2)
           power  magnitude shape   sfi
   line 2   40.0      113.0     V  0.92
   line 3   40.0      113.0     V  1.21

For many sites, :ref:`guide-pipeline` does it in one step. If you compare
boreholes by their :ref:`performance <guide-pumping>`, the target can be the
specific capacity instead of the flow.

Confusion between classes
-------------------------

One score hides the kind of errors. Predict each borehole while its square of 10 km is hidden, and count:

.. code-block:: pycon

   >>> import pandas as pd
   >>> from sklearn.model_selection import cross_val_predict
   >>> places = X[["easting", "northing"]]
   >>> blocks = wx.SpatialBlockKFold(block_size=10_000)
   >>> seen = cross_val_predict(
   ...     wx.GroundwaterClassifier(random_state=0), X, y, cv=blocks, groups=places
   ... )
   >>> pd.crosstab(pd.Series(y, name="real"), pd.Series(seen, name="predicted"))
   predicted  FR1  FR2  FR3
   real
   FR1        122   31    0
   FR2         27  121    6
   FR3          0   20   43

.. figure:: /images/user_guide/learning_map_and_classes.png
   :alt: A map of the boreholes with their test squares, and the table of the classes.
   :align: center
   :width: 95%

   Left: the boreholes of Bagoue, each color a group of squares that is hidden together. Right: the real class
   against the predicted one, in areas that the model did not see.

The errors fall in the class beside the right one. The model never takes a poor borehole for one above 3 m3/h, and this is what matters
to somebody who pays for it. A third of the best boreholes are announced as average.

Choice of the model
-------------------

.. code-block:: pycon

   >>> for name in ("random_forest", "svm", "logistic"):
   ...     table = wx.validate_spatially(
   ...         wx.GroundwaterClassifier(name, random_state=0),
   ...         X,
   ...         y,
   ...         places=places,
   ...         block_size=10_000,
   ...     )
   ...     score, spread = table.loc["new areas"]
   ...     print(f"{name:14} {score:.2f} +/- {spread:.2f}")
   random_forest  0.76 +/- 0.05
   svm            0.77 +/- 0.02
   logistic       0.78 +/- 0.04

The three are within their spread, so this table does not choose between them. Take the simplest, ``"logistic"``, unless
another one is clearly better on your data. Time spent on better soundings usually brings more than time spent on models.

Importance of the features
--------------------------

Leave one out, and look at how much the score falls. ``sfi`` stays out of this comparison, because it is doubtful in this table:

.. code-block:: pycon

   >>> features = ["power", "magnitude", "shape", "type", "ohmic_area", "geology"]
   >>> def score(names):
   ...     model = wx.GroundwaterClassifier("logistic", features=names)
   ...     table = wx.validate_spatially(
   ...         model, X, y, places=places, block_size=10_000
   ...     )
   ...     return table.loc["new areas", "score"]
   >>> print(f"all six: {score(features):.2f}")
   all six: 0.72
   >>> for name in features:
   ...     others = [one for one in features if one != name]
   ...     print(f"without {name}: {score(others):.2f}")
   without power: 0.63
   without magnitude: 0.66
   without shape: 0.74
   without type: 0.72
   without ohmic_area: 0.70
   without geology: 0.69

.. figure:: /images/user_guide/learning_features.png
   :alt: The score without each feature, and the flow against the power.
   :align: center
   :width: 95%

   Left: the score in new areas without each feature. Right: the flow against ``power``, the width of the anomaly,
   on logarithmic axes.

``power`` and ``magnitude`` carry most of the answer. The others change the score by a few points, which is the size of the spread.
They are cheap to keep, because the profile gives them, but do not explain a borehole with them.

Prediction of the flow value
----------------------------

A class loses information: 1.1 and 2.9 m3/h are the same for it. :class:`~watex.GroundwaterRegressor` gives a number, with the
:term:`R2` as its score:

.. code-block:: pycon

   >>> wx.validate_spatially(
   ...     wx.GroundwaterRegressor(random_state=0),
   ...     X,
   ...     flow[wet],
   ...     places=places,
   ...     block_size=10_000,
   ... ).round(2)
                 score  spread
   simple guess  -0.06    0.09
   random sites   0.90    0.05
   new areas      0.89    0.06

This is high for a flow in fractured rock, and comes from the strong link of the figure above. Expect less in your region, and
:ref:`add an interval <guide-uncertainty>` to each number.

Size of the test areas
----------------------

``block_size`` is the distance at which you want to predict. For a village 10 km away from the known boreholes, use 10 km. With
squares smaller than the distance between neighbours, the test becomes the random one again. When the squares are so large that only
five of them have boreholes, each score depends on one area: look at ``spread``.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 36 20 44

   * - Option
     - Default
     - When to change it
   * - ``estimator``
     - ``"random_forest"``
     - ``"logistic"`` or ``"ridge"`` with less than about 100 boreholes, or your own model
   * - ``features``
     - chosen
     - To leave out a doubtful column, such as ``sfi`` here
   * - ``random_state``
     - none
     - A number, so that two runs give the same model
   * - ``flow_classes(limits=)``
     - 0, 1 and 3
     - The needs of your project, for example 0.7 m3/h for a hand pump
   * - ``validate_spatially(block_size=)``
     - needed
     - The distance at which you will predict
   * - ``validate_spatially(buffer=)``
     - 0
     - To leave an empty strip around the hidden squares
   * - ``validate_spatially(scoring=)``
     - by the target
     - Any score of scikit-learn

Complete script for your data
-----------------------------

This script reads a table of boreholes, compares the models in new areas, and writes the scores, the table of the classes and the
value of each feature: ``python study_learning.py boreholes.csv --flow flow --block 10000``. Without a file, it uses Bagoue.

.. code-dropdown:: /../scripts/study_learning.py
   :language: python
   :title: View the script: study_learning.py

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   learning_surveys
   learning_tuning

.. code-dropdown:: /../scripts/generate_user_guide_learning.py
   :language: python
   :title: View the script of the figures on this page
