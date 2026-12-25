.. _guide-exploration:

Ranking of drilling sites
=========================

A campaign often ends with this question: 20 villages were surveyed, there is
money for five boreholes, where do we go first?
:class:`~watex.GroundwaterExploration` joins the prediction and its uncertainty in one object.
It learns from known boreholes, tests itself in areas that it did not see, and
puts the new sites in order.

The example uses 320 productive boreholes of Bagoue to learn, and ranks the 50
others as if they were not drilled yet:

.. code-block:: pycon

   >>> import watex as wx
   >>> known = wx.datasets.load_bagoue()
   >>> known = known[known["flow"] > 0]
   >>> learn = known.sample(320, random_state=0)
   >>> hidden = known.drop(learn.index)
   >>> study = wx.GroundwaterExploration(
   ...     features=["power", "magnitude", "shape", "type", "geology"],
   ...     minimum_flow=1.0,
   ...     random_state=0,
   ... )
   >>> study = study.fit(learn)
   >>> print(study.summary())
   Groundwater exploration
     n_boreholes     320
     score           0.8538
     real_coverage   0.9062
     interval_width  1.92
     (note: Column 'borehole' was read as 'site'. The model was tested in areas of 16 km.)

Read the summary before the ranking. ``score`` is the :term:`R2` in areas that
the model did not see: with 0 it would be no better than the mean flow, and the
ranking would mean nothing. ``real_coverage`` should be close to the 0.9 that was
asked.

.. code-block:: pycon

   >>> sites = study.predict(hidden.drop(columns="flow"))
   >>> columns = ["rank", "chance", "flow", "low", "high"]
   >>> sites[columns].head(3).round(2)
         rank  chance   flow   low   high
   site
   b392     1     1.0  10.68  6.49  14.87
   b421     2     1.0  10.02  6.06  13.97
   b245     3     1.0   9.31  5.60  13.01

.. figure:: /images/user_guide/exploration_bagoue_ranking.png
   :alt: Fifteen sites with their expected flows and intervals.
   :align: center
   :width: 85%

   The 15 best sites. The bar is the 90 percent interval, and the orange line is
   the minimum flow that was asked.

``chance`` is the chance to pass the minimum flow, and it gives the order. In
this example the flows are known, so the ranking can be checked:

.. code-block:: pycon

   >>> truth = hidden.set_index("borehole")["flow"][sites.index]
   >>> wet = truth > 1
   >>> int(wet[:15].sum()), int(wet[-15:].sum())
   (14, 5)

These are the numbers of boreholes above 1 m3/h among the first 15 sites and
among the last 15. The column ``caution`` names the features that are outside
those of the known boreholes. Such a site is a guess, whatever its rank.

Study from field files
----------------------

In a real study, the surveys and the boreholes are in files. They are joined by
the name of the site:

.. code-block:: pycon

   >>> study.fit("surveys.csv", "boreholes.csv")  # doctest: +SKIP
   >>> study.fit(
   ...     {
   ...         "S1": {"erp": "s1_erp.csv", "ves": "s1_ves.csv"},
   ...         "S2": {"erp": "s2_erp.csv", "ves": "s2_ves.csv"},
   ...     },
   ...     "boreholes.csv",
   ... )  # doctest: +SKIP

In the second form, WATex measures the features itself, with any method of
:func:`~watex.show_plugins`. At least 20 known boreholes are needed, and many
more are better.

.. warning::

   The boreholes of this example are all productive, so the chance is that of a
   good flow at a place that has water. A model that never saw a dry borehole
   cannot predict one. Keep the records of your dry boreholes: they teach as much
   as the others.

Quality of the model
--------------------

``validation_`` has the three lines of :ref:`the chapter on learning <guide-learning>`, and ``plot`` without sites draws each known
borehole against the prediction that was made without it:

.. code-block:: pycon

   >>> study.validation_.round(2)
                 score  spread
   simple guess  -0.07    0.08
   random sites   0.83    0.03
   new areas      0.83    0.06
   >>> ax = study.plot()

.. figure:: /images/user_guide/exploration_quality.png
   :alt: Known flows against predicted flows.
   :align: center
   :width: 70%

   Each point is a known borehole, predicted while its area was hidden. On the orange line, the prediction is
   right.

The green line y = ax + b is the one that fits the points best. Here its slope is less than 1: the model gives too little for the
strongest boreholes. The two R² answer two questions. That of the predictions says how near the predicted flows are to the measured
ones, and it is the one to report. That of the fitted line only says how well the points follow a line, even a wrong one.

``study.plot(fit=False)`` removes the line, ``study.plot(fit={"r2": False, "color": "purple"})`` changes it, and
``study.plot(points={"marker": "s", "color": "teal"})`` changes the points. See :ref:`figures-look`.

If ``new areas`` is near the simple guess, stop here. No ranking is better than an honest answer: "the surveys do not tell yet". The
usual reasons are too few boreholes, several geologies in one table, or features measured in different ways.

Reliability of the chance
-------------------------

A chance of 80 percent must be right four times out of five. The 50 hidden boreholes can check it. Put them in three groups of chance,
and count the good ones:

.. code-block:: pycon

   >>> import pandas as pd
   >>> group = pd.cut(sites["chance"], [-0.01, 0.33, 0.66, 1])
   >>> check = pd.DataFrame({"announced": sites["chance"], "found": wet, "sites": 1})
   >>> check.groupby(group, observed=True).agg(
   ...     {"announced": "mean", "found": "mean", "sites": "sum"}
   ... ).round(2)
                  announced  found  sites
   chance
   (-0.01, 0.33]       0.21   0.27     11
   (0.33, 0.66]        0.46   0.33     12
   (0.66, 1.0]         0.90   0.89     27

The high chances are right. The others are within what a dozen sites can show: with 11 or 12 boreholes, one more or one less changes the
result by 8 points.

Map of the ranking
------------------

The table keeps the coordinates, so the first sites can be seen among the others:

.. code-block:: pycon

   >>> ax = sites.plot.scatter("easting", "northing", c="chance", cmap="viridis")

.. figure:: /images/user_guide/exploration_map.png
   :alt: The 50 sites on a map, colored by their chance.
   :align: center
   :width: 75%

   Small points: the known boreholes. Large ones: the 50 sites, colored by their chance to pass 1 m3/h. The
   numbers are the ranks of the first ten.

Two good sites beside each other often test the same fracture. If the first borehole fails, the second probably fails too. Choose the
first five boreholes in different places, even if you go a little lower in the ranking.

Sites outside the known range
-----------------------------

A profile gave an anomaly of 700 m, wider than all the known ones:

.. code-block:: pycon

   >>> strange = hidden.drop(columns="flow").head(1).assign(power=700)
   >>> study.predict(strange)[["chance", "flow", "caution"]].round(2)
         chance  flow caution
   site
   b13      1.0  13.3   power

The chance is excellent, and it means nothing. ``caution`` says why. Go back to the profile first: such a width can be an error in the
positions, or a large zone of clay.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 24 24 52

   * - Option
     - Default
     - When to change it
   * - ``estimator``
     - ``"random_forest"``
     - ``"ridge"`` with few boreholes
   * - ``minimum_flow``
     - 1
     - What the village needs, in the unit of your table
   * - ``coverage``
     - 0.9
     - 0.8 for shorter intervals that fail more often
   * - ``features``
     - chosen
     - To leave out a doubtful column
   * - ``block_size``
     - a tenth of the region
     - The distance between the known boreholes and the new sites
   * - ``random_state``
     - none
     - A number, to get the same ranking each time
   * - ``plot(n_sites=)``
     - 20
     - To draw more or fewer sites

Complete script for your data
-----------------------------

This script learns from the known boreholes, refuses to rank when the model is no better than a guess, and writes the ranking and its
figures: ``python study_exploration.py boreholes.csv sites.csv --minimum 1``. Without files, it uses Bagoue.

.. code-dropdown:: /../scripts/study_exploration.py
   :language: python
   :title: View the script: study_exploration.py

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   exploration_budget

.. code-dropdown:: /../scripts/generate_user_guide_exploration.py
   :language: python
   :title: View the script of the figure on this page
