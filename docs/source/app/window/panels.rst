.. _app-panels:

Panels and status bar
=====================

The figure needs room, above all on the small screen of a field computer. Each panel can fold, move
or close, and SBC remembers your choice for the next time.

.. list-table::
   :header-rows: 1
   :widths: 40 22 38

   * - You want to
     - Key
     - With the mouse
   * - Fold or open the project
     - Ctrl+1
     - Double arrow or name at the left edge
   * - Fold or open the settings
     - Ctrl+2
     - Double arrow or name at the right edge
   * - Fold or open the data
     - Ctrl+3
     - Double arrow at the bottom right
   * - Keep only the figure
     - F11
     - Button *Figure alone*

The double arrows stay at the edges when the panels are folded, so there is always a way back. F11
brings back the panels that were open before.

.. figure:: /images/app/line_figure_alone.png
   :alt: The window of SBC with all its panels folded.
   :align: center
   :width: 100%
   :figclass: wx-window

   All the panels are folded, and the double arrows are still at the edges.

Move a panel
------------

Two symbols are at the top right of each panel:

- the **two small squares** take the panel out of the window. Put it on a second screen, and press
  them again to bring it back;
- the **cross** closes the panel. The double arrow opens it again.

You can also drag a panel by its title to another side of the window, or over another panel to put
both in tabs. Drag the line between two panels to change their size.

Status bar
----------

.. figure:: /images/app/status_bar.png
   :alt: The bottom of the window, with the number of measurements and the RMS.
   :align: center
   :width: 100%
   :figclass: wx-window

   The status bar after the inversion of a line.

On the left, it gives the place under the mouse, or the current step of a calculation. On the right,
it gives the numbers of the open item:

- how many measurements are in use;
- the number of layers of a sounding;
- the **RMS**, the difference between the measured and the calculated values, in percent. For SIP and
  SSIP, the misfit of the phase follows, in mrad.

A star after the name of the project, in the title of the window, means that something is not saved.
