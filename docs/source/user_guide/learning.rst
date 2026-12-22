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

.. dropdown:: Origin of the data
   :animate: fade-in
   :color: secondary

   Kouadio, K. L., et al. (2022). Groundwater flow rate prediction from
   geo-electrical features using support vector machines. *Water Resources
   Research*, `doi:10.1029/2021WR031623
   <https://doi.org/10.1029/2021WR031623>`__.

Look at the data first
----------------------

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

The score in a new area
-----------------------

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

From field files to the table
-----------------------------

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
   line 2   40.0     1130.0     V  0.92
   line 3   40.0     1130.0     V  1.21

For many sites, :ref:`guide-pipeline` does it in one step. If you compare
boreholes by their :ref:`performance <guide-pumping>`, the target can be the
specific capacity instead of the flow.

Go further
----------

.. toctree::
   :maxdepth: 1

   learning_surveys
