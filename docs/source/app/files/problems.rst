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
     - Show *Misfit of the resistivity*, untick the measurements of a bad electrode, and invert again
   * - The section still changed
     - Increase *Iterations*
   * - Many small spots near the surface
     - Increase *Error of the data*, or give the :ref:`topography <app-topography>`
   * - The section changes a lot when you change a setting
     - The data do not decide there. Look at *What the measurements see*, and keep only what all the
       sections show
   * - The calculation is too long
     - Press **Stop**. For SSIP, use fewer groups of frequencies
   * - *There is not enough memory*
     - Close other programs, or leave out some measurements

The program
-----------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - What you see
     - What to do
   * - Windows does not want to open ``SBC.exe``
     - See :ref:`app-install`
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
