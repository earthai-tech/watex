.. _guide-exploration:

Ranking of drilling sites
=========================

A campaign often ends with this question: 20 villages were surveyed, there is
money for five boreholes, where do we go first?
:class:`~watex.GroundwaterExploration` joins the last two chapters in one object.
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

From files
----------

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

Go further
----------

.. toctree::
   :maxdepth: 1

   exploration_budget

.. code-dropdown:: /../scripts/generate_user_guide_exploration.py
   :language: python
   :title: View the script of the figure on this page
