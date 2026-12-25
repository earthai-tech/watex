.. _example-map:

Map of the best sites of a region
=================================

A programme has surveyed fifty new sites in the Bagoue region, and must choose where the
drilling machine goes first. A ranking gives the order. A map says more: whether the
best sites are close together, and whether known boreholes are near.

The region has 370 productive boreholes in the data of WATex. Fifty of them play the
new sites here, so the choice can be checked at the end:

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
   ... ).fit(learn)
   >>> round(float(study.score_), 2), round(float(study.real_coverage_), 2)
   (0.85, 0.91)

The model explains most of the differences in areas that it did not see, and its
intervals hold the true flow about nine times out of ten, as asked. The ranking is worth
drawing:

.. code-block:: pycon

   >>> sites = study.predict(hidden.drop(columns="flow"))
   >>> places = hidden.set_index("borehole")[["easting", "northing", "flow"]]
   >>> places = places.rename(columns={"flow": "measured"})
   >>> table = sites[["rank", "chance", "flow", "low"]].join(places)
   >>> table[["chance", "flow", "low", "measured"]].head(5).round(1)
         chance  flow  low  measured
   site
   b392     1.0  10.7  6.5      10.0
   b421     1.0  10.0  6.1      10.0
   b245     1.0   9.3  5.6      10.0
   b295     1.0   7.9  4.7       8.4
   b78      1.0   7.2  4.2       8.0

.. figure:: /images/examples/bagoue_map.png
   :alt: Known boreholes in grey and fifty sites colored by their expected flow.
   :align: center
   :width: 100%

   Left: the known boreholes (grey) and the fifty sites, colored by the expected flow.
   Right: the ten best sites with their intervals, and the measured flows as crosses.

The best sites are not all in one place, so the order of the visits matters for the
cost of the transport. What is gained by following the ranking? Compare the ten first
sites with the average of the fifty:

.. code-block:: pycon

   >>> first = table["measured"].head(10).mean()
   >>> round(float(first), 1), round(float(table["measured"].mean()), 1)
   (7.4, 2.7)

.. figure:: /images/examples/bagoue_gain.png
   :alt: Total flow against the number of boreholes, in the order of the ranking and in any order.
   :align: center
   :width: 85%

   The water found with each new borehole. The curve rises fast at first, because the best sites
   come first.

The machine finds much more water with the same ten boreholes. The comparison
is fair, because the model never saw these flows.

.. figure:: /images/examples/bagoue_check.png
   :alt: Measured flow against expected flow for the fifty sites, with the fitted line.
   :align: center
   :width: 70%

   The fifty sites, expected and measured. The green line is fitted to the points, and stays close
   to the exact forecast.

.. warning::

   These boreholes are all productive. A real list of sites has places without water,
   which this model has not learned to recognize.

:ref:`guide-exploration` explains the options, and :ref:`theory-validation` why the
score is measured in areas and not at random.

.. code-dropdown:: /../scripts/generate_example_map_of_sites.py
   :language: python
   :title: View the script of the figures on this page
