.. _app-files:

Files, projects and problems
============================

SBC reads the usual files of the field and never changes them. Your work is in a project, a
single file that you can give to a colleague.

Files that SBC reads
--------------------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Data
     - Formats
   * - Soundings
     - CSV, text or Excel, with AB/2 and the resistivity, and MN/2 if you have it
   * - Profiles
     - CSV, text or Excel, with the station and the resistivity
   * - ERT and IP lines
     - Res2dinv ``.dat``, ``.WDA``, or a table with the positions A, B, M, N and a resistance or a
       resistivity
   * - SIP lines
     - One Res2dinv ``.dat`` for each frequency, or a table with a column ``frequency``
   * - SSIP lines
     - ``.SRS`` recordings
   * - Topography
     - CSV, text or Excel, with a distance and an elevation

If SBC does not recognize the columns of a table, it asks you for them. If it takes a file for the
wrong kind of data, use ``File > Open data as``.

Projects
--------

A project (``.sbc``) keeps the data, the settings, the layers and the sections. It does not need the
field files any more, so it opens on another computer.

While you work, SBC keeps a copy of an unsaved project every two minutes. If it closes by
accident, it offers this copy at the next start.

Results
-------

- ``File > Save the figure``: PNG, PDF or SVG.
- ``File > Export results``: the layers, the station or the blocks of the section, in CSV or Excel.

If something goes wrong
-----------------------

A message says what happened, and SBC stays open. The details are in a file named ``sbc.log``, whose
place is in the message.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - What you see
     - What to do
   * - The RMS stays above 15%
     - Look at **Misfit of the resistivity**. Untick the measurements of a bad electrode, then
       invert again.
   * - A message says that the section still changed
     - Increase **Iterations**.
   * - Many small spots near the surface
     - Increase **Error of the data**, or give the topography.
   * - The files of an SSIP line make several items
     - Select them together, or drop their folder.
   * - The calculation is too long
     - Press **Stop**. For SSIP, use fewer groups of frequencies.

If it does not help, open an `issue <https://github.com/earthai-tech/watex/issues>`__ with
``sbc.log`` and the text of ``Help > About SBC > Copy the versions``. An issue is public, so do not
join data that are private.
