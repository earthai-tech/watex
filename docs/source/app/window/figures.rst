.. _app-figures:

Figure area
===========

The figure is the reason to open SBC, so it takes the middle of the window. Each item has its own
figure, in a tab.

.. figure:: /images/app/line_figure_alone.png
   :alt: Two sections of a line in a window without panels.
   :align: center
   :width: 100%
   :figclass: wx-window

   A line with *Figure alone* (F11).

Buttons above the figure
------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Button
     - What it does
   * - House
     - Shows the whole figure again
   * - Arrows
     - Previous and next view, after a zoom
   * - Cross with arrows
     - Moves the figure with the left button of the mouse, and changes its scale with the right one
   * - Lens
     - Zooms on the rectangle that you draw
   * - Disk
     - Opens :ref:`the sheet to print or save <app-print-sheet>`, as ``File > Print or save the figure``

Press the cross or the lens again when you have finished. While one of them is active, the mouse
does not move the layers of a sounding, and the right button opens no menu.

What the mouse shows
--------------------

Move the mouse over a figure, and the :ref:`status bar <app-panels>` gives the place and the value:
the distance and the depth on a section, AB/2 and the resistivity on a sounding.

The right button opens a menu where the figure offers more:

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - Place
     - Menu
   * - Layers of a sounding
     - Split or delete the layer under the mouse
   * - Section of the ground, any line
     - Write a :ref:`known zone <app-known-zones>` at this place
   * - Section of the ground, SIP or SSIP
     - Spectrum at this place
   * - Measured section, SSIP
     - Signal of the nearest measurement

Read the colors
---------------

- **Resistivity**: blue is conductive, red and purple are resistive. Each color is a constant number
  of times the one before, because resistivities change by factors.
- **Polarization**: blue is weak, red and purple are strong.
- The scale follows the values of each section. The same color can be another number in the next
  figure, so read the numbers under it before you compare two lines.
- The measured and the calculated sections of a line have the same scale, to be compared by eye.
- The section has no color where no measurement passes: below the last ones, and at both ends. *All the blocks* draws
  them too: see :ref:`app-line-look`.

To choose another figure, or to change its look, see :ref:`app-display`.

Several figures at the same time
--------------------------------

``Window > Separate windows`` changes the tabs into windows. ``Tile`` puts them side by side, and
``Cascade`` one over the other.

.. figure:: /images/app/figures_side_by_side.png
   :alt: Four soundings in four windows side by side.
   :align: center
   :width: 100%
   :figclass: wx-window

   The four soundings of Boundiali with ``Window > Tile``. They have the same shape, and the rock is the least deep under SE4.

Close a tab with its cross: the item stays in the :ref:`project panel <app-project-panel>`, and a
click opens it again. When a line has more sections than the window can show, the figure gets a
scroll bar.
