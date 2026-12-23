.. _guide-permeability:

Permeability between boreholes (MXS)
====================================

Pumping tests are expensive, so the :term:`permeability coefficient` K is measured
in a few layers and unknown in the others. The logs, on the other hand, exist for
all of them. The mixture learning strategy (:term:`MXS`) tries to use both. It
sorts all the layers in groups that look alike, and lets these groups help where
K is missing.

The data are the logs of 11 boreholes of the Hongliu coal mine in China: 1148
layers, of which 382 have a measured K.

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> X, k = wx.datasets.load_hongliu(return_X_y=True)
   >>> y = wx.permeability_classes(k)
   >>> with warnings.catch_warnings(record=True) as caught:
   ...     warnings.simplefilter("always")
   ...     model = wx.MXS(random_state=0).fit(X, y)
   >>> round(float(model.agreement_), 2), model.uses_groups_
   (0.24, False)

The data and the method come from this paper:

.. paper:: Kouadio et al. (2025)
   :doi: 10.1016/j.cageo.2024.105819

   Kouadio, K. L., Liu, J., Liu, W., Liu, R. (2025). A mixture learning strategy for predicting aquifer permeability coefficient K.
   *Computers & Geosciences*, **196**, 105819.

:func:`~watex.permeability_classes` makes three classes, with limits at 0.01 and
0.07 m/d. ``agreement_`` then asks if the groups follow them, from 0 for chance
to 1. It is only 0.24 here. The table shows why:

.. code-block:: pycon

   >>> model.counts_
   group   1   2   3
   class
   K1     80  96  27
   K2     42  18  13
   K3     92   0  14

Group 1 holds the most and the least permeable layers together. To give its name
to the other layers would mislead the model, so MXS left the groups out, learned
from the measured layers only, and gave a warning. ``min_agreement=0`` uses the
groups anyway, as in the paper.

Test in new boreholes
---------------------

:func:`~watex.validate_boreholes` compares two tests. In the first, random layers
are hidden. In the second, a whole borehole is hidden, as when you drill a new
one:

.. code-block:: pycon

   >>> scores = wx.validate_boreholes(
   ...     wx.GroundwaterClassifier("logistic"),
   ...     X,
   ...     y,
   ...     boreholes=X["borehole"],
   ... )
   >>> scores.round(2)
                  score
   simple guess    0.33
   random layers   0.83
   new boreholes   0.24

The first score looks excellent, and it is an illusion. One pumping test gives the
same K to all the layers of its section, so the model finds the hidden layers
through their neighbours. In a new borehole it does no better than a guess. Eleven
boreholes are not enough to predict K at this mine, and no model of WATex changes
that.

Cases where the groups help
---------------------------

The strategy works when the logs separate the aquifers and few K are known. In
this simulation, three rocks have clearly different logs, and K is measured in
one layer of each:

.. code-block:: pycon

   >>> import numpy as np
   >>> rng = np.random.default_rng(0)
   >>> rock = np.repeat([0, 1, 2], 50)
   >>> logs = rng.normal(size=(150, 2)) + 6 * np.c_[rock, rock % 2]
   >>> names = np.array(["K1", "K2", "K3"])
   >>> known = np.full(150, None, dtype=object)
   >>> known[[0, 50, 100]] = names
   >>> model = wx.MXS(random_state=0).fit(logs, known)
   >>> model.uses_groups_, float(np.mean(model.predict(logs) == names[rock]))
   (True, 1.0)
   >>> model.predict_risk(logs[:3]).round(2)
   array([0.27, 0.33, 0.33])

Three measurements are enough to name 150 layers. ``predict_risk`` gives the risk
that a class is wrong. It stays near 0.3 here, although every answer is right,
because a single measurement in each rock proves little.

Contrast needed between the rocks
---------------------------------

The next simulation repeats this with four measured layers for each rock, and brings the rocks closer and closer. ``distance`` is the space between
two rocks, divided by the scatter inside one rock:

.. code-block:: pycon

   >>> def simulate(distance, seed):
   ...     rng = np.random.default_rng(seed)
   ...     logs = rng.normal(size=(150, 2)) + distance * np.c_[rock, rock % 2]
   ...     known = np.full(150, None, dtype=object)
   ...     rows = [start + rng.choice(50, 4, replace=False) for start in (0, 50, 100)]
   ...     rows = np.concatenate(rows)
   ...     known[rows] = names[rock[rows]]
   ...     return logs, known, rows
   >>> def compare(distance, seed):
   ...     logs, known, rows = simulate(distance, seed)
   ...     mixed = wx.MXS(random_state=0).fit(logs, known)
   ...     alone = wx.GroundwaterClassifier(random_state=0)
   ...     alone = alone.fit(logs[rows], known[rows].astype(str))
   ...     right = [np.mean(one.predict(logs) == names[rock]) for one in (mixed, alone)]
   ...     return [mixed.agreement_, *right]
   >>> for distance in (1, 2, 4):
   ...     with warnings.catch_warnings():
   ...         warnings.simplefilter("ignore")
   ...         runs = [compare(distance, seed) for seed in range(5)]
   ...     agreement, mixed, alone = np.mean(runs, axis=0)
   ...     print(f"{distance}: agreement {agreement:.2f}, MXS {mixed:.2f}, alone {alone:.2f}")
   1: agreement 0.53, MXS 0.63, alone 0.60
   2: agreement 0.92, MXS 0.89, alone 0.86
   4: agreement 1.00, MXS 0.99, alone 0.98

.. figure:: /images/user_guide/permeability_groups.png
   :alt: The groups of Hongliu, and the gain of MXS against the distance of the rocks.
   :align: center
   :width: 95%

   Left: the measured layers of Hongliu, by class and by group. Right: the part of right answers
   when the rocks become more different, over ten simulations.

The gain is real and modest: a few points when the rocks can be told apart at all. When they overlap, no
strategy finds them. When they are far apart, a few measurements are enough for any model.

Interpretation of the groups
----------------------------

``similarity_`` is :eq:`eq-mxs-similarity`, and ``labels_`` the target that the model learned from:

.. code-block:: pycon

   >>> hongliu = wx.MXS(random_state=0, min_agreement=1e-9).fit(X, y)
   >>> hongliu.similarity_.round(2)
   group     1     2     3
   class
   K1     0.37  0.84  0.50
   K2     0.20  0.16  0.24
   K3     0.43  0.00  0.26
   >>> import pandas as pd
   >>> pd.Series(hongliu.labels_).value_counts()
   1*      408
   K12*    255
   K1      203
   K3      106
   K13*    103
   K2       73
   Name: count, dtype: int64

``K12*`` is group 2, whose measured layers are mostly of class K1. ``1*`` is group 1, in which no class has more than half of the
layers, so it gets no name. A geologist can check such a table against the cores: a group that is a coal, or a clay, should have one class
only.

Another number of groups does not repair Hongliu:

.. code-block:: pycon

   >>> for count in (2, 5, "auto"):
   ...     with warnings.catch_warnings():
   ...         warnings.simplefilter("ignore")
   ...         other = wx.MXS(n_groups=count, random_state=0).fit(X, y)
   ...     print(count, round(float(other.agreement_), 2))
   2 0.0
   5 0.2
   auto 0.0

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 34 20 46

   * - Option
     - Default
     - When to change it
   * - ``estimator``
     - ``"random_forest"``
     - ``"logistic"`` or ``"svm"``, or your own model
   * - ``n_groups``
     - 3
     - The number of rocks that the geologist sees, or ``"auto"``
   * - ``threshold``
     - 0.5
     - Only changes the names in ``labels_``
   * - ``min_agreement``
     - 0.4
     - 0 to follow the paper in all cases
   * - ``features``
     - chosen
     - To leave out a log that is not reliable
   * - ``permeability_classes(limits=)``
     - 0.01 and 0.07
     - The limits of your project, in the unit of K

Complete script for your data
-----------------------------

This script reads a table of layers, compares MXS with a simple model in new boreholes, and writes the classes with their risk:
``python study_permeability.py logs.csv --k k --borehole borehole``. Without a file, it uses Hongliu.

.. code-dropdown:: /../scripts/study_permeability.py
   :language: python
   :title: View the script: study_permeability.py

Summary
-------

So look at ``agreement_`` first, then at the score in new
boreholes, and use the predictions only if both are good. In a borehole that already has a pumping test, the answer is better:
:ref:`the tutorial on Hongliu <tutorial-mxs>` measures it, and chooses the next sections to pump.

.. code-dropdown:: /../scripts/generate_user_guide_permeability.py
   :language: python
   :title: View the script of the figure on this page
