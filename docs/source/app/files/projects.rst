.. _app-projects:

Projects and safety copies
==========================

A project is one file, ``.sbc``, with all your work. Give it to a colleague, and they see the same
thing as you.

What a project holds
--------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Item
     - What is saved
   * - Soundings
     - The data, the steps of the processing, the settings, the layers and their intervals
   * - Sections between soundings
     - The names of the soundings
   * - Profiles
     - The data, the steps and the settings. Press **Find the station** again after you open it: it takes less
       than a second
   * - Lines
     - The data, the steps, the settings with the known zones, the topography, and the inverted sections with their
       iterations
   * - Several lines together
     - The places of the lines, the boreholes, the settings, the order and the angle

The field files are not needed any more, so a project opens on another computer. A project of an SSIP
line can be large, because it holds the recordings.

.. note::

   A project contains your measurements. Send it only to the people who may see them.

Save
----

Press **Save**, or Ctrl+S. A star in the title of the window means that something is not saved, and
SBC asks before it closes.

Safety copies
-------------

While you work, SBC keeps a copy of what is not saved, every two minutes. If the computer stops or if
SBC closes by accident, the next start asks if you want this copy:

- **Yes** opens your work. Save it at once, with the name that you want.
- **No** deletes the copy.

A copy is deleted when you save, or when you close SBC in the usual way. It does not replace a
saved project: at worst, you lose the last two minutes.

Versions
--------

SBC opens the projects of all the versions before it. An older SBC does not open a project of a newer one, and says so: give the
same :ref:`version <app-versions>` to all the people who share a project.
