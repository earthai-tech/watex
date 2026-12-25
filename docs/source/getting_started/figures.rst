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

.. _figures-look:

The look of WATex
-----------------

All the figures have the same look, with letters that are the same on every computer:

- two black axes with arrows and ticks inside. If both begin at zero, they cross there as a plus sign;
- closed axes with ticks inside on the four sides for a logarithmic paper, such as that of a sounding.

.. figure:: /images/getting_started/look.png
   :alt: Predicted flows, a profile and a map with open black axes, and a sounding with closed ones.
   :align: center
   :width: 100%

   Four methods with the usual look.

``look="x1d"`` closes all the axes in blue, with ticks on the four sides, as in the programs that interpret soundings:

.. code-block:: pycon

   >>> wx.set_options(look="x1d")

.. figure:: /images/getting_started/look_x1d.png
   :alt: The same four figures with closed blue axes.
   :align: center
   :width: 100%

   The same figures with ``look="x1d"``.

A dict changes a part of it, and ``axis_color`` the color of the axes:

.. code-block:: pycon

   >>> wx.set_options(
   ...     look={"style": "watex", "ticks": "out", "grid": "none", "font_size": 11},
   ...     axis_color="darkgreen",
   ... )

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Key of ``look``
     - Use
   * - ``style``
     - ``"watex"``, ``"x1d"``, or ``"plain"`` for the axes of Matplotlib
   * - ``font``, ``font_size``
     - A font of your computer such as ``"Arial"``, and its size
   * - ``title_color``, ``title_weight``
     - Such as ``"black"`` and ``"normal"``
   * - ``frame``
     - ``"box"`` or ``"open"``
   * - ``arrows``, ``cross``
     - ``False`` for no arrows, or for axes that do not cross at zero
   * - ``ticks``, ``minor_ticks``
     - ``"in"`` or ``"out"``, and ``False`` for no small ticks
   * - ``grid``, ``grid_color``
     - ``"full"``, ``"light"`` without the small lines, or ``"none"``

``line_color`` is the color of the lines and of the measured points, the dark blue ``"#15458f"`` by default:

.. code-block:: pycon

   >>> wx.set_options(line_color="darkgreen")

``points`` changes the measured points, and ``fit_line`` the line y = ax + b of the predicted flows:

.. code-block:: pycon

   >>> wx.set_options(points={"marker": "s", "size": 6, "color": "teal"})
   >>> wx.set_options(fit_line={"color": "purple", "place": "lower right"})

``points`` knows ``marker``, ``size``, ``color``, ``edge``, ``edge_width`` and ``alpha``. ``fit_line`` knows ``color``, ``width``, ``line``,
``equation``, ``r2`` and ``place``, and ``False`` removes the line. Points that already show something with their color or their shape,
such as those of several soundings, keep it.

A figure that you made with Matplotlib can have the same look, once it is complete:

.. code-block:: pycon

   >>> wx.set_options(look="watex", axis_color=None, points=None, fit_line=True, line_color="#15458f")
   >>> _, ax = plt.subplots()
   >>> line = ax.plot([0, 10, 20], [3, 5, 4])
   >>> ax = wx.apply_look(ax)

The usual look comes back with:

.. code-block:: pycon

   >>> wx.set_options(look="watex")

.. _figures-grids:

Grids and colors of the axes
----------------------------

A sounding curve is read on a logarithmic grid, and you can choose its look:

.. code-block:: pycon

   >>> for grid in ("dotted", "paper", "gray", "light", "none"):
   ...     ax = ves.plot(grid=grid)
   ...     plt.close(ax.figure)

.. figure:: /images/getting_started/grids.png
   :alt: One sounding with five grids, and with colored axes.
   :align: center
   :width: 100%

   ``"dotted"`` is the default. ``"paper"`` looks like the brown logarithmic paper. The last one has ``axis_color="navy"``.

Only sounding curves use these grids. A profile, the layers of a model and the column of the ground keep a plain light look, because their values are not read on
logarithmic paper. ``axis_color`` works for all of them.

A dict changes one part of a grid, or of the axes:

.. code-block:: pycon

   >>> ax = ves.plot(
   ...     grid={"style": "paper", "minor": "tan", "frame": "open"},
   ...     axis_color={"x": "navy", "y": "darkred"},
   ... )

``major`` and ``minor`` are the colors of the lines, ``layers`` is the color of the layers of the model (purple on ``"paper"``, so that they do not look like the brown lines), ``major_width`` and ``minor_width`` their widths in points, ``major_line`` and ``minor_line`` their styles in
Matplotlib, and ``frame`` is ``"box"``, ``"corner"`` or ``"open"``. ``axis_color`` knows ``frame``, ``x`` and ``y``. To use one look for all the soundings of a report,
set it once at the start:

.. code-block:: pycon

   >>> wx.set_options(curve_grid="paper", axis_color="navy")
   >>> wx.set_options(curve_grid="dotted", axis_color=None)

The second line brings back the first look.

.. _figures-shapes:

Axes of a sounding curve
------------------------

A curve looks flat or steep, depending on the length of the decades on its two axes. ``shape`` chooses it:

.. code-block:: pycon

   >>> for shape in ("tall", "equal", "paper", "fill"):
   ...     ax = ves.plot(shape=shape)
   ...     plt.close(ax.figure)

.. figure:: /images/getting_started/sounding_shapes.png
   :alt: One sounding with the four shapes. The curve is the steepest with tall, and small on the whole decades of paper.
   :align: center
   :width: 100%

   The same sounding with the four shapes. Only the drawing changes.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - ``shape``
     - Axes
   * - ``"tall"``
     - The default. A decade of resistivity is 1.5 times as long as a decade of AB/2, and each axis starts at its own power of ten. For AB/2, it is the one of the first measurement
   * - ``"equal"``
     - The decades have the same length, and AB/2 starts near the first measurement. The line of a resistive basement rises at 45 degrees
   * - ``"paper"``
     - The same on whole decades, from 0.1 m and 1 ohm.m or less, as printed logarithmic paper. Several figures have the same axes
   * - ``"fill"``
     - The curve takes all the room, so its slope depends on the size of the figure
   * - A number
     - Your own ratio of the decades, such as ``shape=2``

The first measurement is often at 1 m, so the curve begins at the corner of the axes. The legend gives the limit of a layer
that is less deep than this corner. ``xscale="linear"`` shows all the layers, because AB/2 then starts at 0.

The results never depend on the drawing. The ohmic area comes from the measurements, so its value is the same with each shape:

.. code-block:: pycon

   >>> for shape in ("tall", "equal", "paper", 2):
   ...     ax = ves.plot(shape=shape)
   ...     plt.close(ax.figure)
   ...     print(round(ves.ohmic_ratio_, 2))
   0.16
   0.16
   0.16
   0.16

To use one shape for all the soundings of a report, set it once:

.. code-block:: pycon

   >>> wx.set_options(curve_shape="equal")
   >>> wx.set_options(curve_shape="tall")

The second line brings back the default. ``shape`` works with ``xscale="log"`` only. A logarithmic axis can not start at 0: for
this, use ``xscale="linear"``.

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
   line 2  790187.0  1093022.0         80.0   40.0      113.0     V   NC  0.92
   line 3  790232.0  1093057.0         50.0   40.0      113.0     V   NC  1.21

For Excel, write ``table.to_excel("features.xlsx")``.

Method and decisions
--------------------

A result can be checked only if the settings are written. Three lines keep them:

.. code-block:: pycon

   >>> print("WATex", wx.__version__.split(".")[0])
   WATex 2
   >>> ves.get_params()
   {'area_method': 'basement', 'array': 'schlumberger', 'error': 0.05, 'fixed': None, 'initial_model': None, 'max_iter': 100, 'n_layers': 3, 'robust': False, 'search_depth': 45.0, 'verbose': None}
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
