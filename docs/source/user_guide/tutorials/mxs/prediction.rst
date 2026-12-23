.. _tutorial-mxs-prediction:

Prediction of K and its tests
=============================

This page reproduces the scores of the paper, then asks the two questions of the field: deeper in a borehole that was pumped, and in a new borehole.

Logs that matter
----------------

.. figure:: /images/tutorials/mxs/importance.png
   :alt: Share of each log in the decisions of a random forest.
   :align: center
   :width: 75%

   Share of each column in the decisions of a random forest, for the layers with a measured K.

The SP, the depth and the short-distance gamma come first, and the rock is among the last. The paper finds the same three columns first. The reason was seen in :ref:`the levels of the logs <tutorial-mxs-levels>`: SP and short-distance gamma change a lot from borehole to
borehole, as K does.

Scores of the paper
-------------------

The paper hides 20 percent of the layers, after joining the upper ones that nobody pumped, and predicts their mixed labels, with support vector machines (SVM) and boosted trees. Here is the same test with scikit-learn, on all the layers:

.. code-block:: pycon

   >>> import warnings
   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> from sklearn.ensemble import HistGradientBoostingClassifier
   >>> from sklearn.model_selection import train_test_split
   >>> from sklearn.svm import SVC
   >>> warnings.simplefilter("ignore")
   >>> logs, k = wx.datasets.load_hongliu(return_X_y=True)
   >>> classes = pd.Series(wx.permeability_classes(k))
   >>> mixed = wx.MXS(n_groups=3, min_agreement=0, random_state=0).fit(logs, classes)
   >>> labels = mixed.labels_.astype(str)
   >>> train, test = train_test_split(
   ...     np.arange(len(logs)), test_size=0.2, stratify=labels, random_state=0
   ... )
   >>> def score(machine, target):
   ...     """Share of the hidden layers with the right label."""
   ...     one = wx.GroundwaterClassifier(machine, random_state=0)
   ...     one.fit(logs.iloc[train], target[train])
   ...     return round(float(np.mean(one.predict(logs.iloc[test]) == target[test])), 2)
   >>> score(SVC(C=32), labels)
   0.87
   >>> score(HistGradientBoostingClassifier(random_state=0), labels)
   0.93

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Model
     - Paper
     - This page
   * - SVM, Gaussian kernel
     - 0.86
     - 0.87
   * - Boosted trees
     - 0.87, with XGBoost
     - 0.93, with scikit-learn

The result of the paper is reproduced: the labels are found again for more than 80 percent of the hidden layers.

.. figure:: /images/tutorials/mxs/confusion.png
   :alt: Right labels against predicted labels, for a support vector machine and for boosted trees.
   :align: center
   :width: 100%

   Each row is a right label, and adds up to 100 percent. Dark cells on the diagonal are right answers.

The errors have a meaning. The SVM mixes K1 and ``K12*`` in both directions, but these labels are similar, so this is not a serious error for a well. The class K2 is the hardest, because it has the fewest layers.

Benefit of the mixed labels
---------------------------

The older way gives a zero to each layer without a K. The paper shows that a simple model then learns the zeros, and forgets the classes. Test it with a linear SVM, on the layers with a measured K only:

.. code-block:: pycon

   >>> def find_known(target):
   ...     """Mean share of K1, K2 and K3 found, over five splits."""
   ...     found = []
   ...     for seed in range(5):
   ...         learn, hide = train_test_split(
   ...             np.arange(len(logs)), test_size=0.2, stratify=target, random_state=seed
   ...         )
   ...         one = wx.GroundwaterClassifier(SVC(kernel="linear"), random_state=0)
   ...         one.fit(logs.iloc[learn], target[learn])
   ...         right = pd.Series(one.predict(logs.iloc[hide]) == target[hide])
   ...         shares = right.groupby(target[hide]).mean()
   ...         found.append(shares[["K1", "K2", "K3"]].mean())
   ...     return round(float(np.mean(found)), 2)
   >>> zeros = classes.fillna("K0").to_numpy(dtype=str)
   >>> find_known(zeros), find_known(labels)
   (0.12, 0.43)

With zeros, the linear model finds 12 percent of the measured classes. With the mixed labels, it finds 43 percent. A flexible model, such as the boosted trees, gains little, because it already copes with the zeros.

Tests for the field
-------------------

The hidden layers above are neighbours of layers that the model has seen, in the same pumped section. A field team asks harder questions, so we hide more:

- **Deeper in a tested borehole**: hide the deepest third of the pumped layers of each borehole.
- **In a new borehole**: hide a whole borehole, and learn from the ten others.

.. code-block:: pycon

   >>> known = logs[classes.notna()]
   >>> limit = known.groupby("borehole")["depth_top"].transform(lambda d: d.quantile(2 / 3))
   >>> hidden = known.index[known["depth_top"] >= limit]
   >>> seen = classes.copy()
   >>> seen[hidden] = None
   >>> model = wx.MXS(random_state=0).fit(logs, seen)
   >>> right = model.predict(logs.loc[hidden]) == classes[hidden]
   >>> risk = model.predict_risk(logs.loc[hidden])
   >>> len(hidden), round(float(right.mean()), 2)
   (131, 0.78)
   >>> right.groupby(pd.cut(risk, [0, 0.2, 0.4, 1])).agg(["mean", "size"]).round(2)
               mean  size
   (0.0, 0.2]  1.00    81
   (0.2, 0.4]  0.50    36
   (0.4, 1.0]  0.21    14

The function :func:`~watex.validate_boreholes` does the second test:

.. code-block:: pycon

   >>> wx.validate_boreholes(
   ...     wx.MXS(random_state=0), logs, classes, boreholes=logs["borehole"]
   ... ).round(2)
                  score
   simple guess    0.33
   random layers   0.96
   new boreholes   0.29

.. figure:: /images/tutorials/mxs/tests.png
   :alt: Share of right classes against the risk given by the model, in the two tests.
   :align: center
   :width: 100%

   Share of right classes for the layers with a low, medium and high risk. The dashed line is the share for all the layers.

**Deeper in a tested borehole, the model can be used, with its risk.** Its class is right for 78 percent of the layers. Better, the risk says which ones: below 0.2, all the 81 layers are right, and above 0.4 only one in five.

A simple rule does well here too: to give each deep layer the class of the pumped layers just above it is right for 95 percent. This is why one test in a borehole is worth so much. The rule gives no risk, however,
and the model says where to doubt.

**In a new borehole, it cannot.** The class is right for 41 percent of the layers, and a low risk does not protect. The score of :func:`~watex.validate_boreholes`, which counts the three classes equally, is near the simple guess. This was
expected from :ref:`the pumped sections <tutorial-mxs-permeability>`: a new borehole has its own K, and its own level of the logs.

.. important::

   Pump one section in each new borehole first. This single test moves the borehole from the right side of the figure to the left side.

The paper gives the same advice in its discussion: another site needs its own data, and the model must be trained again.

Next: :ref:`tutorial-mxs-next`.
