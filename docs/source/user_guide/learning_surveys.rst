.. _guide-learning-surveys:

Learning: which survey teaches the most?
========================================

A profile, a sounding and a geological map do not cost the same. When the boreholes are known, a model
can tell what each of them adds, and how many boreholes are needed before it learns anything. This page asks these two
questions to the data of Bagoue.

What each survey adds
---------------------

Use the productive boreholes, for the reason given in :ref:`guide-learning`. Train the same model with the features of each
survey, and test it in areas that it did not see:

.. code-block:: pycon

   >>> import watex as wx
   >>> X, flow = wx.datasets.load_bagoue(return_X_y=True)
   >>> wet = flow > 0
   >>> X, y = X[wet], wx.flow_classes(flow[wet])
   >>> places = X[["easting", "northing"]]
   >>> def score(features, X=X, y=y, places=places):
   ...     model = wx.GroundwaterClassifier(features=features, random_state=0)
   ...     table = wx.validate_spatially(
   ...         model, X, y, places=places, block_size=10_000
   ...     )
   ...     return table.loc["new areas"]
   >>> profile = ["power", "magnitude", "shape", "type", "sfi"]
   >>> surveys = {
   ...     "geology": ["geology"],
   ...     "sounding": ["ohmic_area"],
   ...     "profile": profile,
   ...     "profile, sounding": [*profile, "ohmic_area"],
   ...     "all": [*profile, "ohmic_area", "geology"],
   ... }
   >>> for name, features in surveys.items():
   ...     result = score(features)
   ...     print(f"{name:18} {result['score']:.2f} +/- {result['spread']:.2f}")
   geology            0.41 +/- 0.05
   sounding           0.47 +/- 0.06
   profile            0.73 +/- 0.07
   profile, sounding  0.75 +/- 0.05
   all                0.76 +/- 0.05

A guess gets 0.33. The map alone does little better, and the profile alone gives almost the whole score. What the sounding
adds to it is smaller than the ``spread``, the difference between one test area and another, so it is not proved.

.. figure:: /images/user_guide/learning_surveys.png
   :alt: Scores of five sets of features, and scores against the number of boreholes.
   :align: center
   :width: 95%

   Left: the score with each survey. Right: the score with more and more boreholes. The dashed line is a
   guess.

This does not say that soundings are useless. It says that they add little to *this question*, which is a class of
flow in Bagoue. A sounding also gives the depth of the rock, which the borehole needs and
the flow does not show.

How many boreholes?
-------------------

Take a part of the boreholes at random, three times for each size:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> y = pd.Series(np.asarray(y), index=X.index)
   >>> for count in (40, 80, 160, 320):
   ...     results = []
   ...     for seed in range(3):
   ...         some = X.sample(count, random_state=seed).index
   ...         part = score(None, X.loc[some], y[some], places.loc[some])
   ...         results.append(part["score"])
   ...     print(count, "boreholes:", np.round(results, 2))
   40 boreholes: [0.57 0.63 0.54]
   80 boreholes: [0.61 0.56 0.65]
   160 boreholes: [0.72 0.66 0.67]
   320 boreholes: [0.71 0.75 0.75]

With 40 boreholes, the score changes by almost 0.1 from one draw to another, so one good test proves nothing. It grows up to
320, the largest size here. More boreholes would perhaps still help.

This gives a rule for a campaign. Below about a hundred boreholes, use the model to compare sites, not to
promise a flow. Look also for the records of old boreholes in the offices of the water service: each one with a
profile and a flow adds a line to the table.

.. warning::

   These numbers belong to Bagoue. There, ``power`` explains more of the flow than is usual, and it should be checked in
   another region. Run the same lines on your own table before you decide what to pay for.

.. code-dropdown:: /../scripts/generate_user_guide_learning_surveys.py
   :language: python
   :title: View the script of the figure on this page
