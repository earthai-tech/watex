.. _guide-river-report:

Report of a station
===================

This page joins the methods of the section, from two files to the tables and the figure of a report. Replace the two files by yours to do the same for your river.

.. code-block:: pycon

   >>> import watex as wx
   >>> from watex.cli import main
   >>> done = main(["example", "river", "river.csv"])
   Written: river.csv
   >>> done = main(["example", "contaminants", "trap.csv"])
   Written: trap.csv

Check of the file
-----------------

.. code-block:: pycon

   >>> river = wx.read_river("river.csv")
   >>> len(river), int(river["concentration"].isna().sum())
   (1095, 75)
   >>> river["flow"].describe()[["min", "50%", "max"]].round().tolist()
   [7.0, 14.0, 84.0]

Three years of days, with 75 days without concentration. Compare the smallest and the largest flow with what you know of the river: a wrong unit is visible here.

Missing days
------------

.. code-block:: pycon

   >>> filler = wx.GapFiller().fit(river)
   >>> filler.gaps_["days"].round().astype(int).tolist()
   [25, 20, 30]
   >>> filler.method_
   'trees'

.. code-block:: pycon

   >>> without = wx.SedimentFlux().fit(river)
   >>> flux = wx.SedimentFlux().fit(filler)
   >>> [int(round(f.total_, -4)) for f in (without, flux)]
   [110000, 130000]

Without the estimate, the report would lose about 20,000 t: the gaps are short, but there were floods in them. Write both numbers, so that the reader knows what was measured.

Load of each year
-----------------

.. code-block:: pycon

   >>> table = flux.by("year")
   >>> (table["load"] / 1000).round().astype(int).to_dict()
   {'2021': 46, '2022': 40, '2023': 41}

The unit is thousand tonnes. The columns ``low`` and ``high`` give the 90 percent interval: 37 to 57 in 2021, and 32 to 49 in 2022. The intervals of the three years overlap, so do not write that the river carried less soil in 2022.

Contaminants of the river
-------------------------

.. code-block:: pycon

   >>> samples = wx.read_contaminants("trap.csv")
   >>> quality = wx.SedimentQuality().fit(samples)
   >>> quality.table_["status"].value_counts().to_dict()
   {'between the limits': 5, 'below the first limit': 3}
   >>> metals = wx.ContaminantFlux().fit(filler, samples)
   >>> int(round(metals.table_.loc["lead", "yearly"], -2))
   1200

The median of five substances is between the two limits, and none is above the second one. The river carries about 1.2 t of lead in a year.

Figure of the report
--------------------

Set the look once, then give one axis to each view:

.. code-block:: pycon

   >>> import matplotlib.pyplot as plt
   >>> figure, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
   >>> look = dict(font_size=9)
   >>> a = flux.plot("years", ax=axes[0, 0], title="Load of each year", **look)
   >>> b = flux.plot("regime", ax=axes[0, 1], title="Mean year", **look)
   >>> c = filler.plot("methods", ax=axes[1, 0], title="Test of the estimates", **look)
   >>> d = quality.plot(ax=axes[1, 1], title="Limits of toxicity", **look)
   >>> figure.savefig("report.png", dpi=300)

.. figure:: /images/user_guide/river_report.png
   :alt: Four panels: load of each year, mean year, test of the estimates, and limits of toxicity.
   :align: center
   :width: 100%

   One page that says how much passes, when, how sure it is, and if it is dangerous.

Add ``language="fr"`` for a report in French. The other options are in :ref:`guide-river-look`.

Tables of the report
--------------------

Every result is a table of pandas:

.. code-block:: pycon

   >>> flux.by("year").to_csv("load_years.csv")
   >>> flux.series_.to_csv("load_days.csv", index=False)
   >>> metals.table_.to_csv("contaminants.csv")

Sentences of the report
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Number
     - Write
   * - Load
     - 130,000 t in three years, with its 90 percent interval
   * - Estimated part
     - About 16 percent of the load passed while the sensor was stopped, and was estimated
   * - Method
     - Name of the method, and its error on hidden periods, from ``filler.scores_``
   * - Contaminants
     - The table of limits that you used, because each country has its own
