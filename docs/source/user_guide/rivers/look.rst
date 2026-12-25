.. _guide-river-look:

Look of the figures
===================

All the figures about rivers share the same options. Give them to ``plot``, whatever the view:

.. code-block:: pycon

   >>> import watex as wx
   >>> from watex.cli import main
   >>> main(["example", "river", "river.csv"])
   Written: river.csv
   0
   >>> filler = wx.GapFiller().fit("river.csv")
   >>> flux = wx.SedimentFlux().fit(filler)
   >>> ax = flux.plot(
   ...     "years",
   ...     language="fr",
   ...     title="Flux de MES de la rivière",
   ...     colors={"matter": "#33506b", "estimated": "#c9d3dc"},
   ...     frame="box",
   ...     letters=True,
   ...     size=(8, 5.4),
   ... )
   >>> ax.figure.savefig("flux.png", dpi=300)

.. figure:: /images/user_guide/river_look.png
   :alt: Water and suspended matter of each year, with French texts, a closed frame and other colors.
   :align: center
   :width: 75%

   The figure of these lines, for a report in French.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 20 24 56

   * - Option
     - Default
     - Use
   * - ``title``
     - the result
     - Your own title, or ``False`` for none
   * - ``language``
     - ``"en"``
     - ``"fr"`` writes the texts, months and common substances in French
   * - ``size``
     - fits the data
     - Width and height in inches
   * - ``font_size``, ``line_width``
     - 10, 1.4
     - Larger for slides, smaller for a column of a journal
   * - ``colors``
     - see below
     - A color for what you name
   * - ``labels``
     - none
     - Your own words, such as ``{"Flow": "Discharge"}``
   * - ``legend``
     - ``"below"``
     - Or ``"right"``, ``"inside"``, ``"none"``
   * - ``grid``
     - ``"full"``
     - ``"light"`` without the minor lines, or ``"none"``
   * - ``frame``
     - ``"auto"``
     - ``"box"`` closes the axes, as many journals do, and ``"open"`` does not. ``"auto"`` follows :ref:`the look of WATex <figures-look>`
   * - ``scale``
     - ``"auto"``
     - ``"log"`` or ``"linear"``, for the concentrations and fluxes
   * - ``date_format``
     - fits the dates
     - Such as ``"%d/%m/%Y"``
   * - ``numbers``
     - ``True``
     - Values on the bars
   * - ``notes``
     - ``True``
     - Equations, scores, dates of the floods
   * - ``letters``
     - ``False``
     - (a), (b), (c) on the panels

In the terminal, the same options start with two hyphens: ``--language fr --frame box --colors matter=navy``.

Colors
------

``colors`` takes the name of a role: ``"water"``, ``"matter"``, ``"flux"``, ``"estimated"``, ``"outlet"``, ``"limit"`` or
``"none"``, the periods without data. It also takes the name of a tributary, a substance or a method, as you wrote it:

.. code-block:: pycon

   >>> own = {"trees": "crimson", "season": "0.7"}
   >>> ax = filler.plot("methods", colors=own)

One look for a whole report
---------------------------

:func:`~watex.set_plot_style` chooses the options once. Those of ``plot`` still win for one figure. Without any option, it
brings the first look back:

.. code-block:: pycon

   >>> wx.set_plot_style(language="fr", frame="box", font_size=11)
   >>> flux.plot("total").get_title(loc="left")
   'MES transportées depuis le début'
   >>> wx.set_plot_style()

Several views in one figure
---------------------------

Give your own axes with ``ax``. The view then draws only its main panel. ``plot`` also returns the axes, so you can add what
you want with matplotlib:

.. code-block:: pycon

   >>> import matplotlib.pyplot as plt
   >>> figure, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
   >>> left = flux.plot("regime", ax=axes[0])
   >>> right = flux.plot("time", ax=axes[1])
   >>> line = left.axvline(3.5, color="black")

If you write a program with its own windows, give the empty figure of a window with ``figure``. The view then draws all its
panels in it: ``flux.plot("series", figure=figure)``.
