.. _app-problems:

Messages and problems
=====================

When something is not possible, SBC says why and stays open. This page helps with the most frequent
cases.

Files
-----

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - What you see
     - What to do
   * - *SBC did not recognize* a file
     - :ref:`Choose the columns <app-open>` in the window that opens, or use ``File > Open data as``
   * - A profile opens as a sounding
     - ``File > Open data as > Profile``
   * - The files of an SSIP line make several items
     - Select them together, or drop their folder
   * - The files of a SIP line make several items
     - Look if each file has the same measurements and says its frequency
   * - *Has no .SRS file*
     - The folder that you dropped is not the one of the recordings

Calculations
------------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - What you see
     - What to do
   * - The RMS stays above 15%
     - Look for a bad electrode with **Statistics**, reject it, and invert again: see :ref:`app-noisy-line`
   * - The section still changed
     - Increase *Iterations*
   * - Many small spots near the surface
     - Increase *Error of the data*, or give the :ref:`topography <app-topography>`
   * - The section changes a lot when you change a setting
     - The data do not decide there. Look at *What the measurements see*, and keep only what all the
       sections show
   * - The calculation is too long
     - Press **Stop**, and choose *Fast* in *Detail of the blocks*. For SSIP, use fewer groups of frequencies
   * - *There is not enough memory*
     - Choose *Fast* in *Detail of the blocks*, or close other programs
   * - **OK** is gray in the window of the blocks
     - Read the line of text under its figure: it names the value that is not possible
   * - A known zone does not appear in the section
     - Reduce its *Error*, and look if the zone is inside the blocks of the figure
   * - The lines in 3D are side by side, with a text in red
     - Give their :ref:`places <app-fence>`

Processing
----------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - What you see
     - What to do
   * - A step is not in the list
     - The data do not have what it needs, such as a phase or reciprocals
   * - A good zone was rejected as a spike
     - **Undo**, then a larger *Limit*. Or take the points back with the mouse
   * - The score falls after a good step
     - One point or two is usual, because each rejected measurement costs a little. If it falls more, read the advice
   * - *Do the same on the others* leaves out a line
     - The text says why. This line stays as it was

The program
-----------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - What you see
     - What to do
   * - Windows does not want to open ``SBC.exe``
     - See :ref:`app-install`
   * - *Was saved by a newer SBC*
     - Install the :ref:`newest version <app-versions>`
   * - A panel is missing
     - Press F11, or the double arrow at the edge: see :ref:`app-panels`
   * - *SBC met a problem that it did not expect*
     - Save your project, then tell us, as explained below

Tell us
-------

Open an `issue <https://github.com/earthai-tech/watex/issues>`__ on GitHub, with:

1. what you did, and what you saw;
2. the versions: ``Help > About SBC``, then ``Copy the versions``;
3. the file ``sbc.log``. On Windows it is in ``%LOCALAPPDATA%\SBC``: paste this name in the bar of
   the file explorer.

An issue is public. Do not join data that are private, and look for private names of files in the
log first.

.. code-dropdown:: /../scripts/generate_app_figures.py
   :language: python
   :title: View the script of the pictures of SBC
