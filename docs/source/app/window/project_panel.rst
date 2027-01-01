.. _app-project-panel:

Project panel
=============

A day in the field gives many files. The panel on the left lists all that is open, in groups,
and one click shows an item with its settings and its data.

.. figure:: /images/app/project_panel.png
   :alt: The project panel with soundings, a section, profiles and lines.
   :align: center
   :width: 40%
   :figclass: wx-window

   All the examples of SBC in one project.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Group
     - What it holds
   * - Soundings
     - :ref:`Vertical electrical soundings <app-sounding>`
   * - Sections between soundings
     - :ref:`Sections <app-section>` that you made with several soundings
   * - Profiles
     - :ref:`Resistivity profiles <app-profile>`
   * - ERT, IP, SIP and SSIP lines
     - :ref:`Lines of electrodes <app-ert>`
   * - Several lines together
     - :ref:`Figures of several lines <app-fence>`
   * - Maps
     - :ref:`Maps of parallel lines, and tables of boreholes <app-map>`

What you can do
---------------

- **Look at an item.** Click on it. Ctrl+Up and Ctrl+Down go to the previous and to the next one.
- **Select several soundings.** Click with Ctrl or Shift, then press **Section**. SBC takes only
  these soundings. If fewer than two are selected, it takes all of them.
- **Select several lines.** In the same way, then press **Compare** or **3D**.
- **Rename.** Press F2, or use the right button. The name is also the title of the figure and the
  name that SBC proposes for its file. Two items cannot have the same name.
- **Remove.** Use the right button, then ``Remove from the project``. SBC asks first. Your field file
  stays on the disk.

.. figure:: /images/app/project_menu.png
   :alt: The menu Invert, Section between soundings, Map of the profiles, Rename, Remove from the project.
   :align: center
   :width: 32%
   :figclass: wx-window

   The menu of the right button.

This menu acts on the item that is open in the middle of the window, so click on an item first.

Keep a survey in order
----------------------

- Make one project for each village or site, with its soundings, its profiles and its lines.
- Give each item the name that you wrote in the field book, such as ``L2 north``. SBC takes the first
  name from the file, and instruments often write names that say nothing.
- To compare two inversions of the same line, open its file twice. SBC gives the second one another
  name, and each keeps its own settings.

A section only refers to its soundings, and a figure in 3D to its lines. If you change the layers of a sounding, the section
follows. If you remove a sounding, it leaves the section too.
