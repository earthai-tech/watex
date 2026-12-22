.. _guide-learning-tuning:

Learning: Tuning and storage of a model
=======================================

:ref:`guide-learning` compares models with their usual settings. This page changes the settings, checks that the gain is real in a new area, and
saves the model for the field. The data are the boreholes of Bagoue that gave water.

Model of your choice
--------------------

:class:`~watex.GroundwaterClassifier` takes the name of a model, or any classifier of scikit-learn. It prepares the columns for both: numbers
are scaled, words become columns, and empty cells are filled.

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> from sklearn.svm import SVC
   >>> X, flow = wx.datasets.load_bagoue(return_X_y=True)
   >>> wet = flow > 0
   >>> X, y = X[wet], wx.flow_classes(flow[wet])
   >>> features = ["power", "magnitude", "shape", "type", "ohmic_area", "geology"]
   >>> model = wx.GroundwaterClassifier(SVC(), features=features)

Search of the settings
----------------------

A support vector machine has two settings that matter: ``C``, the price of an error, and ``gamma``, how far the effect of a borehole goes. Their names in
the search begin with ``estimator__``. The boreholes of one square of 10 km stay together, as in
:func:`~watex.validate_spatially`:

.. code-block:: pycon

   >>> from sklearn.model_selection import GridSearchCV
   >>> places = X[["easting", "northing"]]
   >>> search = GridSearchCV(
   ...     model,
   ...     {
   ...         "estimator__C": [0.1, 1, 10, 100],
   ...         "estimator__gamma": [0.01, 0.1, 1],
   ...     },
   ...     scoring="balanced_accuracy",
   ...     cv=wx.SpatialBlockKFold(block_size=10_000),
   ... ).fit(X, y, groups=places)
   >>> results = pd.DataFrame(search.cv_results_)
   >>> results.pivot(
   ...     index="param_estimator__C",
   ...     columns="param_estimator__gamma",
   ...     values="mean_test_score",
   ... ).round(2)
   param_estimator__gamma  0.01  0.10  1.00
   param_estimator__C
   0.1                     0.34  0.59  0.35
   1.0                     0.62  0.72  0.60
   10.0                    0.73  0.71  0.62
   100.0                   0.72  0.72  0.58

.. figure:: /images/user_guide/learning_tuning.png
   :alt: The score for each pair of settings, and the score of the usual and of the chosen model.
   :align: center
   :width: 95%

   Left: the score of each pair of settings, in areas that the model did not see. Right: the usual and the chosen settings, in each of the five
   parts of the test.

Look at the shape of the table before the best cell. A wide zone of scores near 0.72 means that the choice is easy and safe. A single good cell between bad ones is luck. Here
``gamma=1`` is bad everywhere: the model learns each borehole by heart.

Fair score of the chosen model
------------------------------

The best score of a search is a little too good, because the same boreholes chose the settings and gave the score. A second loop around the search is
fair: each part of the region is predicted by a model that was tuned without it.

.. code-block:: pycon

   >>> from sklearn.metrics import balanced_accuracy_score
   >>> import numpy as np
   >>> blocks = wx.SpatialBlockKFold(block_size=10_000)
   >>> X, y = X.reset_index(drop=True), np.asarray(y)
   >>> fair, usual = [], []
   >>> for train, test in blocks.split(X, y, groups=places):
   ...     inside = search.fit(X.iloc[train], y[train], groups=places.iloc[train])
   ...     plain = model.fit(X.iloc[train], y[train])
   ...     for one, scores in ((inside, fair), (plain, usual)):
   ...         answer = one.predict(X.iloc[test])
   ...         scores.append(balanced_accuracy_score(y[test], answer))
   >>> print(f"usual settings {np.mean(usual):.2f}, tuned {np.mean(fair):.2f}, spread {np.std(fair):.2f}")
   usual settings 0.70, tuned 0.73, spread 0.03

The gain is 0.03, the same as the spread between the parts of the region. It is a small help, not a new model. The best score of the first search
was already fair here, because the table is flat around its best cell. With more settings and fewer boreholes, the two can be very different.

Storage of the model
--------------------

Fit the model on all the boreholes, then save it with ``joblib``, which comes with scikit-learn. Write beside it what a reader needs in two
years:

.. code-block:: pycon

   >>> import json
   >>> import tempfile
   >>> from pathlib import Path
   >>> import joblib
   >>> final = search.fit(X, y, groups=places).best_estimator_
   >>> folder = Path(tempfile.mkdtemp())
   >>> size = len(joblib.dump(final, folder / "bagoue.joblib"))
   >>> note = {
   ...     "watex": wx.__version__,
   ...     "region": "Bagoue, Ivory Coast",
   ...     "boreholes": len(X),
   ...     "features": final.features_,
   ...     "settings": search.best_params_,
   ...     "score in new areas": round(float(np.mean(fair)), 2),
   ... }
   >>> text = json.dumps(note, indent=2)
   >>> characters = (folder / "bagoue.json").write_text(text, encoding="utf-8")

Use ``Path("models")`` in place of the temporary folder. In the field, load the model and give it a table with the same columns:

.. code-block:: pycon

   >>> loaded = joblib.load(folder / "bagoue.joblib")
   >>> new = pd.DataFrame(
   ...     {
   ...         "power": [60, 40],
   ...         "magnitude": [150, 30],
   ...         "shape": ["V", "C"],
   ...         "type": ["EC", "NC"],
   ...         "ohmic_area": [900.0, 100.0],
   ...         "geology": ["GRANITES", "GRANITES"],
   ...     },
   ...     index=["site 1", "site 2"],
   ... )
   >>> loaded.predict(new).tolist()
   ['FR1', 'FR1']

.. warning::

   Load only the files that you or your team wrote. A ``joblib`` file can run any program when it is opened. It also needs the same versions
   of scikit-learn and WATex, so keep the table of the boreholes: a model can be trained again, the data cannot.

Limits of the tuning
--------------------

- With less than about 100 boreholes, keep the usual settings. The search would follow the noise.
- Write the list of values before you look at the scores, and do not add values until the score pleases you.
- More boreholes, or a better sounding, bring more than a finer grid: see :ref:`guide-learning-surveys`.

.. code-dropdown:: /../scripts/generate_user_guide_learning_tuning.py
   :language: python
   :title: View the script of the figure on this page
