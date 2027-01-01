.. _app-results:

Figures and tables of results
=============================

The work ends in a report. SBC gives the figure as you see it, and the numbers behind it.
:ref:`app-report` says what to do with them, and ``File > Write the report`` makes :ref:`the whole document <app-report-write>`.

.. _app-print-sheet:

Print or save the figure
------------------------

``File > Print or save the figure`` (``Ctrl+P``), or the disk over the figure, puts the open figure on a sheet of paper that you can
give to a client. You see the sheet while you change it.

.. figure:: /images/app/print_window.png
   :alt: The window that prepares a sheet: two sections over their title block, and at the right the paper, the texts and the file.
   :align: center
   :width: 100%

   Two sections of a simulated line at 1:4 000. The heights have the same scale as the distances.

**The title block** is at the bottom right. SBC writes what it knows: the line, the method, the scale, the coordinates and the date.
You add the contractor, the client, the area, the names, a number and a logo. A text that is empty is not on the sheet, and one click
takes the whole block away. The project keeps your texts, and SBC proposes the contractor and the logo again in the next project.

**The scale** is a round one, such as 1:2 500, so that a ruler on the paper gives metres. SBC chooses it, or you write yours. If the drawing
would be larger than the paper, SBC says which scale fits. *Larger heights* draws a thin section taller, and the block then
says ``heights ×2``. The bar beside the block stays right when the sheet is copied smaller.

**A long line** goes up the paper, along its tall side, so that it is drawn as large as possible. The title block stays upright. SBC does it alone
for a profile of 40 stations, a line of 100 electrodes, or any line of 400 m or more: ERP, ERT, IP and SP. Choose *Across the paper* or *Up the paper* in
*Line* to decide yourself. A map is never turned, so that its north stays at the top.

**Smooth colors and topography** draws curves in place of corners. It changes the drawing, not the values: the ground still goes through
each electrode, and no color appears that its neighbors do not have.

.. list-table::
   :header-rows: 1
   :widths: 16 84

   * - Format
     - Use it for
   * - PDF
     - A document to print. The lines and the texts are sharp at any size
   * - SVG
     - A drawing program such as Inkscape, to add geology or names
   * - EPS
     - Journals that ask for it. EPS has no transparent colors: a figure that has some is saved as a picture, and SBC says it
   * - TIFF
     - Journals that ask for pixels, often 300 or 600 dots per inch
   * - PNG, JPEG
     - Word, PowerPoint and the web
   * - BMP
     - Old programs. The files are very large
   * - Web page (``.html``)
     - Lines in 3D: a figure that turns in a browser. The block and the bodies are saved as pictures only

If you zoomed in the figure, the sheet has the part that you see. For a figure in an article, choose *The figure alone* in *Size*: it has no frame
and no block. ``Print...`` sends the sheet to a printer. A printer that leaves a margin can make the sheet a little smaller: choose
the real size (100%) in its settings, and check the bar with a ruler.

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

.. _app-export-to:

Give a line to another program
------------------------------

``File > Export to`` writes the **measurements in use** of the open line, for a colleague who has another program or to compare two inversions. The
measurements that you rejected are not in the file, and the topography that you gave to the line is.

.. figure:: /images/app/export_menu.png
   :alt: The File menu of SBC with Export to open, and its five kinds of files.
   :align: center
   :width: 90%

   For one line, RES3DINV is gray: it needs several lines.

.. list-table::
   :header-rows: 1
   :widths: 28 14 58

   * - Program
     - File
     - What to know
   * - RES2DINV
     - ``.dat``
     - The most complete: also the polarization, the water, the known zones and the electrodes in boreholes
   * - RES3DINV
     - ``.dat``
     - All the lines of a view of :ref:`Lines in 3D <app-fence>` in one file. Give their places first
   * - pyGIMLi and BERT
     - ``.ohm``
     - The polarization too
   * - SimPEG and UBC-GIF
     - ``.obs``
     - The resistivity only
   * - Table of the measurements
     - ``.csv``
     - The electrodes and the values, without the topography of a line

When a file can not hold something, SBC writes the rest and says what is missing. A SIP line gives one file for each frequency, such as
``line_F1.dat`` and ``line_F2.dat``. Select them together to open them again.

To give the **section** and not the measurements, use ``File > Export results``. In Python, :ref:`guide-exchange` sends both.
