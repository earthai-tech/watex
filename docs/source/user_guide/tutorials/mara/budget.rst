.. _tutorial-mara-budget:

Where the soil enters
=====================

Two stations on the same river are a small budget: what leaves at the bridge, minus what enters at Emarti, came from the land between them. WATex compares only the days that both stations have.

.. code-block:: pycon

   >>> import watex as wx
   >>> curve = wx.TurbidityCurve().fit(wx.datasets.load_mara_samples())
   >>> at_bridge = wx.SedimentFlux().fit(curve.transform(wx.datasets.load_mara("New Mara Bridge")))
   >>> at_emarti = wx.SedimentFlux().fit(curve.transform(wx.datasets.load_mara("Emarti")))
   >>> budget = wx.FluxBudget().fit(at_bridge, {"Emarti": at_emarti}, name="New Mara Bridge")
   >>> budget.status_, budget.days_
   ('other inputs', 315)
   >>> round(budget.table_.loc["Emarti", "share"])
   33

.. figure:: /images/tutorials/mara/budget.png
   :alt: Load of Emarti beside the load of the New Mara Bridge, for each year.
   :align: center
   :width: 100%

   ``budget.plot("years")``. The bar is what comes from upstream. The diamond is what leaves at the bridge.

A third comes from upstream, and two thirds enter between the bridges. The paper has the same shares. The land upstream, with its forest, is therefore not the main source.

.. figure:: /_static/home/paper-mara.webp
   :alt: Figure of the paper: the soil carried each month at two bridges. The bridge after the grassland is higher in almost every month.
   :align: center
   :width: 85%

   The same in the paper, month by month. Emarti is after the forest, NMB after the grassland. Figure 7 of `Dutton et al., 2018 <https://doi.org/10.1371/journal.pone.0192828>`__,
   `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`__.

Compare the lands
-----------------

A large land gives more soil than a small one. Divide by the area to compare them:

.. code-block:: pycon

   >>> upstream = at_emarti.daily_ * 365 / 2450
   >>> between = (at_bridge.daily_ - at_emarti.daily_) * 365 / 4050
   >>> round(upstream), round(between)
   (36, 44)

The dry land loses 44 t from each km² in a year, and the land upstream 36. The paper gives 44 and 33. The difference is small next to the errors: the grassland gives twice the soil mostly because it is
larger.

Check month by month
--------------------

.. code-block:: pycon

   >>> months = budget.by("month")
   >>> months["status"].value_counts().to_dict()
   {'other inputs': 18, 'balanced': 1, 'storage': 1}
   >>> months.loc[["2014-11", "2014-12"], ["Emarti", "New Mara Bridge"]].round(-2).astype(int)
            Emarti  New Mara Bridge
   month
   2014-11    9800            10900
   2014-12    8800             3800

In 18 months of 20, soil enters between the bridges. December 2014 is the opposite: 8,800 t at Emarti and only 3,800 t at the bridge. Before you conclude that soil settled on the way, look at the
:ref:`first figure <tutorial-mara-overview>`. From the middle of November, the concentration at Emarti jumps from one hour to the next while the flow hardly moves. Soil from the land does not do that. A dirty
sensor can, and so can hippos: the paper saw them stir the bottom of their pools.

.. tip::

   When a month disagrees with all the others, draw its hours before you explain it. If the sensor is the reason, remove these hours, and calculate again.
