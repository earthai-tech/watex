.. _app-menus:

Menus and keys
==============

Where is an action that has no button? The menus hold all of them. An action in gray does not fit
what is open: ``Split a layer``, for example, waits for a sounding with layers.

The logo at the left of ``File`` opens :ref:`About SBC <app-help>`.

.. figure:: /images/app/file_menu.png
   :alt: The menu File of SBC, with its keys.
   :align: center
   :width: 45%
   :figclass: wx-window

   The menu ``File``. The keys are on the right.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Menu
     - What it holds
   * - File
     - Projects, data, examples, the figure and the results
   * - Edit
     - Undo and redo, rename, remove from the project
   * - View
     - The :ref:`map of the project <app-space>`, the look of the figures, :ref:`below <app-menu-view>`, then the actions that fold each panel, and *Figure alone*
   * - Data
     - :ref:`Process the data <app-processing>` before the inversion, and the statistics of their quality. The :ref:`coordinates
       <app-coordinates>` of the project
   * - Calculate
     - Invert, invert all the soundings or all the lines, stop
   * - Model
     - Layers to edit by hand, split, delete, equivalent models
   * - Line
     - Topography, :ref:`water over the electrodes <app-water>`, :ref:`blocks, known zones and limits <app-line-settings>`, :ref:`compare kinds of sections <app-compare-kinds>`, :ref:`errors of the measurements and RMS after
       each iteration <app-line-checks>`, :ref:`join the parts of a line <app-join-parts>`
   * - Section
     - Section between soundings, :ref:`map of several profiles <app-map-profiles>`, :ref:`several lines on one page <app-compare>`, and lines in 3D
   * - Boreholes
     - :ref:`Open the tables of boreholes <app-boreholes>`, choose the figure, and the colors of the rocks
   * - Window
     - Tabs or separate windows, tile, cascade, previous and next item
   * - Help
     - Each page of the help, :ref:`Check for updates <app-update>`, *What is new* and *About SBC*

.. figure:: /images/app/all_the_menus.png
   :alt: The menus Edit, View, Calculate, Model, Line, Section, Boreholes, Window and Help.
   :align: center
   :width: 100%
   :figclass: wx-window

   The other menus, with a line open. The menu ``Model`` is gray, because a line has no layers.

File
----

.. list-table::
   :header-rows: 1
   :widths: 34 20 46

   * - Action
     - Key
     - What it does
   * - New project
     - Ctrl+N
     - Closes all, after a question if something is not saved
   * - Open project
     -
     - Opens a file ``.sbc``
   * - Save project
     - Ctrl+S
     - Writes the project
   * - Save project as
     - Ctrl+Shift+S
     - Writes it with another name
   * - Open data
     - Ctrl+O
     - Opens one or more files of the field
   * - Open data as
     -
     - The same, when you want to say yourself what the files hold
   * - New sounding
     -
     - An empty table, to write a sounding by hand
   * - Examples
     -
     - Eleven sets of data to try
   * - Print or save the figure
     - Ctrl+P
     - :ref:`A sheet with a scale and a title block <app-print-sheet>`, on a printer or in PDF, SVG, EPS, TIFF, PNG, JPEG or BMP
   * - Export results
     -
     - CSV or Excel; points or a grid for Surfer for a line
   * - Export to
     -
     - The measurements for :ref:`another program <app-export-to>`: RES2DINV, RES3DINV, pyGIMLi, SimPEG
   * - Write the report
     -
     - A :ref:`complete report <app-report-write>` in Word or PDF, with the results that you choose
   * - Quit
     - Ctrl+Q
     - Closes SBC, after a question if something is not saved

*Open data as* has six kinds: a sounding, a profile, a line of ERT, IP or SIP, a map of parallel lines, a table of boreholes,
and SSIP recordings.

.. _app-menu-view:

View
----

The grid, the shapes, the colors and the space are kept on your computer, for all the projects. :ref:`app-display` shows what they
change.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Action
     - What you choose
   * - Map of the project (Ctrl+M)
     - All the items :ref:`on the Earth <app-space>`
   * - Show on the map
     - The same map, which flies to the open item
   * - Logarithmic AB/2
     - The axis of the distances of a sounding: logarithmic, or linear without the check
   * - Grid of the soundings
     - Dotted, brown paper, gray, light or none
   * - Shape of the soundings
     - Taller resistivity, equal decades, logarithmic paper or the whole window
   * - Resistivity of the profiles
     - Linear or logarithmic
   * - Axes of soundings and profiles
     - Black, navy, green, red or gray
   * - Space under the distances
     - Between the line of the distances and a section: none, small, medium or large
   * - Misfit of the inversions
     - The :ref:`curve of the messages <app-misfit-look>`: line and points, shade and goal, logarithmic, or with the change of the model
   * - History of the project
     - :ref:`What was done <app-history>`, when, and with which file and settings
   * - Holiday look
     - The :ref:`snow and the hat <app-holiday>` of Christmas. It is in the menu from 15 December to 6 January
   * - Fold the project, Fold the settings, Fold the data and the messages
     - More place for the figure. The same action opens the panel again
   * - Figure alone
     - Folds the three panels together

.. _app-holiday:

From 15 December to 6 January, it snows on the opening picture, and the cube at the left of the menus wears a Christmas hat. Press the
cube for a little snow over the window. It goes away after 8 seconds. Your figures, reports and files never have it. Without the check
of ``Holiday look``, SBC keeps its usual look, also in the next years.

Model
-----

These actions change the :ref:`layers of a sounding <app-layers>`:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Action
     - What it does
   * - Layers to edit by hand
     - Gives simple layers, without an inversion
   * - Split a layer
     - Cuts the selected layer in two, at its middle
   * - Delete a layer
     - Gives its place to the layer above
   * - Equivalent models
     - Draws other layers that explain the sounding almost as well

All the other keys
------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Key
     - Action
   * - F1
     - Help on what is open
   * - F2
     - Rename
   * - F5
     - Invert
   * - F6
     - Invert all the soundings, or all the lines if one is open
   * - F7
     - Process the data
   * - F8
     - Statistics of the data
   * - F9
     - Blocks, known zones and limits of a line
   * - F11
     - Figure alone, or all the panels again
   * - Ctrl+Z
     - Undo the last change of the data or of the layers
   * - Ctrl+Y
     - *Redo the change of the data*, after an undo
   * - Ctrl+1, Ctrl+2, Ctrl+3
     - Fold or open the project, the settings, the data
   * - Ctrl+Up, Ctrl+Down
     - Previous or next item of the project

In a menu, press Alt and the letter that is underlined: Alt+F opens ``File``.
