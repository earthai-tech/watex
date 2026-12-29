.. _app-results:

Figures and tables of results
=============================

The work ends in a report. SBC gives the figure as you see it, and the numbers behind it.
:ref:`app-report` says what to do with them, and ``File > Write the report`` makes :ref:`the whole document <app-report-write>`.

Save the figure
---------------

``File > Save the figure`` writes the open figure:

.. list-table::
   :header-rows: 1
   :widths: 16 84

   * - Format
     - Use it for
   * - PNG
     - Word, PowerPoint and the web. SBC writes 300 dots per inch
   * - PDF
     - A document to print
   * - Web page (``.html``)
     - Lines in 3D: a figure that turns in a browser. The block and the bodies are saved as pictures only
   * - SVG
     - A drawing program such as Inkscape, to add geology or names

Prepare the figure first: choose the ``Sections to show``, press F11 for a wide figure, and rename the
item with F2, because its name is in the title.

Export the results
------------------

``File > Export results`` writes a table in CSV or Excel. What it holds depends on the item:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Item
     - Rows and columns
   * - Sounding
     - One row for each layer: resistivity, thickness, depth, and the 95% intervals if the layers come
       from an inversion
   * - Profile
     - One row: the station, the resistivity, and the numbers of the anomaly
   * - ERT and IP line
     - One row for each block of the ground: its place, its depth and its values
   * - SIP and SSIP line
     - The same, with one column of phase for each frequency
   * - Lines in 3D
     - The block of the ground, with one row for each cell, or for `ParaView <https://www.paraview.org/>`__ (``.vtk``). After **Find
       the bodies**, the boreholes in CSV, or the bodies, the boreholes and the notes in Excel
   * - Map of parallel lines
     - One row for each station. A map can also go to Geosoft (``.xyz`` table, ``.grd`` grid) and to
       ArcGIS (``.shp`` points, ``.asc`` grid). See :ref:`tutorial-quarry-export`

In the table of a line, the column ``in_figure`` is false for the blocks that the figure leaves white: the
calculation needs them, but no measurement sees them. Remove these rows before you use the
numbers.

For a sounding or a profile, the Excel file also has the interpretation: *Ground*, or *Anomalies* and *Zones*, and the *Notes*.
The tab :ref:`Interpretation <app-interpretation>` shows the same tables.

The last sheet of the Excel file is *Method*. It holds what a report must say about the calculation:
the number of measurements in use, the settings, the RMS, and the versions of SBC and WATex.

A line can also go to Surfer and to other programs that make grids. Choose *Points for Surfer* (``.dat``): one row for
each block of the figure, with ``x``, the height ``z``, the resistivity, the conductivity (mS/m) and the polarization if
there is one. Without topography, ``z`` is minus the depth. *Grid for Surfer* (``.grd``) has the resistivity at regular places,
ready to draw.

In the table of a line, ``x`` is the distance along the line. To put several lines on a map, add the
coordinates of each line first. In Python, ``pandas.read_csv`` reads these tables.
