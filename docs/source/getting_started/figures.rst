.. _figures-for-a-report:

Figures and tables for a report
===============================

Every fitted object of WATex has the same three tools: ``summary()`` for the text, ``to_frame()`` for the table and ``plot()`` for the figure.
This page takes them from the screen to a report.

One figure in a file
--------------------

``plot`` returns the axes of Matplotlib. Change what you want on them, then save the figure:

.. code-block:: pycon

   >>> import tempfile
   >>> from pathlib import Path
   >>> import watex as wx
   >>> folder = Path(tempfile.mkdtemp())  # use Path("report") for yours
   >>> data = wx.datasets.load_gbalo(line=3)
   >>> erp = wx.ResistivityProfiling().fit(data)
   >>> ax = erp.plot()
   >>> text = ax.set_title("Gbalo, line 3")
   >>> ax.figure.savefig(folder / "line3.png", dpi=300, bbox_inches="tight")

``dpi=300`` is what most journals ask. Write ``"line3.pdf"`` instead for a drawing that stays sharp at any size.

Several results on one page
---------------------------

Prepare the axes yourself, and give one to each ``plot``:

.. code-block:: pycon

   >>> import matplotlib.pyplot as plt
   >>> ves = wx.VerticalSounding().fit(wx.datasets.load_boundiali())
   >>> figure, (left, right) = plt.subplots(
   ...     1, 2, figsize=(12, 5), layout="constrained", width_ratios=[1.2, 1]
   ... )
   >>> ax = erp.plot(ax=left)
   >>> ax = ves.plot(ax=right)
   >>> for one, letter in zip((left, right), "ab"):
   ...     text = one.set_title(f"({letter})", loc="left")
   >>> figure.savefig(folder / "report.png", dpi=300)

.. figure:: /images/getting_started/report_figure.png
   :alt: A profile and a sounding side by side, with the letters a and b.
   :align: center
   :width: 100%

   Two methods in one figure. ``layout="constrained"`` keeps the texts from touching.

The two data sets come from two places of Ivory Coast. In your report, use the line and the sounding of the same site.

Same colors for two sections
----------------------------

Two sections can be compared only with the same colors. ``levels`` fixes them, as shown in :ref:`guide-ert`. Give the same list to all the lines of a project,
and write it in the report.

Tables
------

``to_frame()`` gives a table of pandas, which writes Excel, CSV and text:

.. code-block:: pycon

   >>> lines = {
   ...     f"line {i}": wx.ResistivityProfiling().fit(wx.datasets.load_gbalo(line=i))
   ...     for i in (1, 2, 3)
   ... }
   >>> table = wx.collect_features(lines)
   >>> table.to_csv(folder / "features.csv")
   >>> table.round(2)
            easting   northing  resistivity  power  magnitude shape type   sfi
   line 1  790752.0  1092750.0       1101.0   50.0      442.0     C   CP  0.00
   line 2  790187.0  1093022.0        800.0   40.0     1130.0     V   NC  0.92
   line 3  790232.0  1093057.0        500.0   40.0     1130.0     V   NC  1.21

For Excel, write ``table.to_excel("features.xlsx")``.

Method and decisions
--------------------

A result can be checked only if the settings are written. Three lines keep them:

.. code-block:: pycon

   >>> print("WATex", wx.__version__.split(".")[0])
   WATex 2
   >>> ves.get_params()
   {'area_method': 'basement', 'array': 'schlumberger', 'error': 0.05, 'initial_model': None, 'max_iter': 100, 'n_layers': 3, 'search_depth': 45.0, 'verbose': None}
   >>> for note in lines["line 1"].fit_log_:
   ...     print("-", note)
   - The drilling station is at the end of the line, so the anomaly may continue. Extend the line.

``fit_log_`` has the decisions that WATex took and the doubts that it has. Copy the doubts too: a reader who finds them alone trusts the rest less.
:ref:`resources` says how to cite the package.

Checks before sending
---------------------

- Each axis has a name and a unit, also after the figure was made smaller.
- The text of the figure is as large as the text of the page.
- The caption says what to see, and if the data are measured or simulated.
- An uncertain value has its interval, not only its middle.

.. code-dropdown:: /../scripts/generate_getting_started_figures.py
   :language: python
   :title: View the script of the figure on this page
