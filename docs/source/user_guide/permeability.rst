.. _guide-permeability:

Predict the permeability between boreholes
==========================================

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

.. dropdown:: Origin of the data
   :animate: fade-in
   :color: secondary

   Kouadio, K. L., et al. (2025). *Computers & Geosciences*,
   `doi:10.1016/j.cageo.2024.105819
   <https://doi.org/10.1016/j.cageo.2024.105819>`__.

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

The test that counts
--------------------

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

When the groups do help
-----------------------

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

So look at ``agreement_`` first, then at the score in new
boreholes, and use the predictions only if both are good.
