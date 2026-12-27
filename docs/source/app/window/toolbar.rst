.. _app-toolbar:

Toolbar
=======

The toolbar has the actions of every day, in the order of the work: open, process the data, calculate,
change the layers, then complete the line.

.. figure:: /images/app/menus_and_toolbar.png
   :alt: The toolbar of SBC under its menus.
   :align: center
   :width: 100%
   :figclass: wx-window

   The toolbar with a line open. The buttons for the layers are gray, because a line has none.

.. list-table::
   :header-rows: 1
   :widths: 20 52 28

   * - Button
     - What it does
     - When it works
   * - Open
     - Opens files of the field
     - Always
   * - New
     - Opens an empty sounding, to write it by hand
     - Always
   * - Save
     - Saves the project
     - Always
   * - Undo
     - Takes back the last change of the data or of the layers
     - After a change
   * - Process
     - Corrects the data :ref:`step by step <app-processing>`
     - Sounding, profile or line
   * - Statistics
     - Measures the quality of the data
     - Sounding, profile or line
   * - Invert
     - Finds the layers, the station or the section
     - Sounding, profile or line
   * - Stop
     - Ends the calculation at its next step. Nothing is changed
     - During a calculation
   * - Split layer
     - Cuts the selected layer in two
     - Sounding with layers
   * - Delete layer
     - Gives the place of the selected layer to the one above it
     - Sounding with 2 layers or more
   * - Equivalent
     - Draws other layers that explain the sounding almost as well
     - Right after an inversion
   * - Section
     - Puts soundings side by side
     - 2 soundings or more
   * - Compare
     - Puts the sections of several lines :ref:`on one page <app-compare>`, with the same colors
     - 1 line or more
   * - 3D
     - Puts lines at their places, in :ref:`one figure that turns <app-fence>`
     - 1 line or more
   * - Quarry
     - Estimates the rock of a :ref:`quarry <app-quarry>` as a range
     - 1 line or more
   * - Ore
     - Estimates the tonnes and the grade of an :ref:`ore <app-ore-grade>`
     - 1 line or more
   * - Monitor
     - Follows a line at :ref:`several dates <app-monitoring>`, with alarms
     - 2 lines or more
   * - Map
     - Shows all the project :ref:`on the Earth <app-space>`
     - Always
   * - Topography
     - Opens the elevations of the line
     - Line
   * - Figure alone
     - Folds all the panels, or brings them back
     - Always
   * - Help
     - Explains what is open
     - Always

.. figure:: /images/app/toolbar_of_a_sounding.png
   :alt: The toolbar with the buttons for the layers in color.
   :align: center
   :width: 100%
   :figclass: wx-window

   With a sounding open, the buttons for the layers are ready, and *Topography* is gray.

During a calculation, the buttons that change the data are gray, so that the result belongs to the
data that you see.

In a narrow window, the last buttons on the left go behind a small arrow. *Figure alone* and
*Help* stay at the right end, whatever the width.

The selected layer is the one that you clicked in the :ref:`table of the layers <app-layers>`.
Without a choice, *Split layer* and *Delete layer* take the last one.
