.. _app-compare:

Several lines on one page
=========================

**Compare** puts the inverted sections of several lines in one figure, with the same colors and the same distances. A layer
that has the same color on two lines has the same resistivity.

.. figure:: /images/app/lines_on_one_page.png
   :alt: Six sections in three rows of two, with one scale of colors, and the settings on the right.
   :align: center
   :width: 100%
   :figclass: wx-window

   Six simulated lines, two in each row.

1. Open the lines and invert them. **Invert all** (F6) does it for all of them.
2. Press **Compare**. To take only some lines, select them first in the :ref:`project panel <app-project-panel>` with Ctrl.
3. In the settings, choose the **Arrangement**, the lines to show and their order.
4. ``File > Print or save the figure`` gives a picture, a PDF or an SVG for the report.

The coordinates of the lines are not needed. **Double-click a section** to open its line.

Arrangement
-----------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Choice
     - Six lines give
   * - **Automatic, fits the window**
     - As few columns as possible to see all the lines at once. If the window is too small, there is a scroll bar
   * - **One under the other**
     - 6 rows, for the largest sections
   * - **Two in each row**
     - 3 rows of 2
   * - **Three in each row**
     - 2 rows of 3
   * - **Four in each row**
     - A row of 4 and a row of 2

**Figure alone** folds the panels, and gives all the window to the sections.

Legend
------

**Under each section** is the usual choice: each section can be read alone. **Only one, at the bottom** brings the sections closer
to each other, so they are larger and more of them fit in the window.

Settings
--------

.. sbc-settings:: Sections on one page

Before you compare
------------------

- With **Colors of each line**, two lines can have the same color for different values. Use it to look for details, not to
  compare.
- SBC names in red, under the figure, the lines that are not inverted.
- Two sections with very different errors do not deserve the same trust. The RMS is over each one.
- To see where the lines are and where they cross, change **Figure** to *Sections at their places*: this is the figure of
  :ref:`app-fence`, with the same lines.

All the ways to change a figure are on :ref:`app-display`. With Python, :ref:`guide-ert-lines` draws the same page.
