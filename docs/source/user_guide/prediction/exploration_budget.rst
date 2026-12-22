.. _guide-exploration-budget:

Ranking: Number of boreholes for a budget
=========================================

A ranking says where to start. A budget asks another question: if we drill the first ten sites, how many will
give enough water? The column ``chance`` answers it, because chances can be added.

Expected number of good boreholes
---------------------------------

Prepare the study of :ref:`guide-exploration`, with a village that needs 3 m³/h. The 50 last sites are known but
hidden, so that the promise can be checked:

.. code-block:: pycon

   >>> import watex as wx
   >>> known = wx.datasets.load_bagoue()
   >>> known = known[known["flow"] > 0]
   >>> learn = known.sample(320, random_state=0)
   >>> hidden = known.drop(learn.index)
   >>> study = wx.GroundwaterExploration(
   ...     features=["power", "magnitude", "shape", "type", "geology"],
   ...     minimum_flow=3.0,
   ...     random_state=0,
   ... )
   >>> sites = study.fit(learn).predict(hidden.drop(columns="flow"))
   >>> truth = hidden.set_index("borehole")["flow"][sites.index] > 3
   >>> for count in (5, 10, 20, 50):
   ...     expected = sites["chance"][:count].sum()
   ...     print(f"{count:2} sites: {expected:.1f} expected, {truth[:count].sum()} real")
    5 sites: 4.9 expected, 5 real
   10 sites: 8.7 expected, 9 real
   20 sites: 11.0 expected, 12 real
   50 sites: 11.6 expected, 13 real

The sum of the chances is the number of good boreholes to expect, and it is close to the real one each time.
Between the 10th and the 20th site, only about two more are expected. After the 20th, almost none.

.. figure:: /images/user_guide/exploration_budget.png
   :alt: Expected and real numbers of good boreholes against the number of sites drilled.
   :align: center
   :width: 85%

   The number of boreholes above 3 m³/h, when the sites are drilled in the order of the ranking. The line
   bends where the good sites end.

Limit of the program
--------------------

A borehole is worth drilling when its chance times its value is more than its cost. If a good borehole is worth
three times what it costs to drill, stop where the chance falls below one third:

.. code-block:: pycon

   >>> value = 3
   >>> worth = sites[sites["chance"] > 1 / value]
   >>> len(worth), round(float(worth["chance"].sum()), 1), int(truth[worth.index].sum())
   (12, 9.6, 9)

The three numbers are the sites to drill, the good boreholes to expect, and the real ones. Change ``value`` with the people who pay.
For a village without any water, a success is worth much more, and the list becomes longer.

Effect of the minimum flow
--------------------------

The minimum flow is a choice, and it moves everything. A hand pump needs about 1 m³/h, and a small network 5:

.. code-block:: pycon

   >>> for flow in (1.0, 5.0):
   ...     study = study.set_params(minimum_flow=flow).fit(learn)
   ...     sites = study.predict(hidden.drop(columns="flow"))
   ...     print(f"{flow:.0f} m3/h: {(sites['chance'] > 0.5).sum()} sites above one chance in two")
   1 m3/h: 31 sites above one chance in two
   5 m3/h: 6 sites above one chance in two

Ask what the water is for before you rank the sites. For many small villages, several boreholes with hand pumps can serve more
people than one large one.

.. warning::

   The sum is right on average, for sites like those that the model knows. For five boreholes the real number can be one or two away
   from it. As in :ref:`guide-exploration`, these boreholes are all productive, so real chances are lower
   where dry ones exist.

.. code-dropdown:: /../scripts/generate_user_guide_exploration_budget.py
   :language: python
   :title: View the script of the figure on this page
