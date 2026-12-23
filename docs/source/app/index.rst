.. _app:

SBC, the desktop application
============================

.. image:: /images/app/sbc_logo.svg
   :alt: SBC, Geophysical Imaging
   :width: 340px
   :align: center
   :class: wx-app-logo

.. rst-class:: wx-app-lead

SBC inverts resistivity and polarization surveys in a window, without any code. Open the
files of the field, press **Invert**, and read the layers or the section of the ground. The
calculations are those of WATex.

.. container:: wx-app-actions

   .. button-ref:: app-install
      :color: primary

      Download for Windows

   .. button-ref:: app-first-line
      :color: primary
      :outline:

      First inversion

The components of SBC are listed below, and each one has its own page. New to SBC? Do the
:ref:`first inversion <app-first-line>` before you read them. Then the :ref:`complete study <app-study>`
takes several surveys to one drilling place, with files to download, and :ref:`app-report` writes the
result for a client. If you know IPI2Win, IX1D or
RES2DINV, :ref:`app-other-software` says where to find the same things.

Parts of the window
-------------------

.. figure:: /images/app/window_parts.png
   :alt: The window of SBC, with a number from 1 to 9 on each part.
   :align: center
   :width: 100%
   :figclass: wx-window

   The numbers are those of the table.

.. list-table::
   :header-rows: 1
   :widths: 6 32 62
   :class: wx-components

   * - No.
     - Component
     - What it is for
   * - 1
     - :ref:`app-menus`
     - All the actions, and the keys that do the same
   * - 2
     - :ref:`app-toolbar`
     - The actions of every day, in one click
   * - 3
     - :ref:`app-project-panel`
     - What is open: soundings, sections, profiles and lines
   * - 4
     - :ref:`app-figures`
     - The curves and the sections, with zoom, tabs and separate windows
   * - 5
     - :ref:`app-settings`
     - What the calculation needs, and the explanation of each setting
   * - 6
     - :ref:`app-measurements`
     - The data: look at them, correct them, leave some out
   * - 7
     - :ref:`app-messages`
     - The progress of a calculation, its log and the curve of the misfit
   * - 8
     - :ref:`app-panels`
     - Fold, move or close the panels, and read the status bar
   * - 9
     - :ref:`app-help`
     - The pages of the help, the **?** and the versions

Methods
-------

.. list-table::
   :header-rows: 1
   :widths: 6 32 62
   :class: wx-components

   * - No.
     - Component
     - What it is for
   * - 10
     - :ref:`app-sounding`
     - The layers under one point
   * - 11
     - :ref:`app-layers`
     - Change the layers with the mouse or in a table, and see the equivalent ones
   * - 12
     - :ref:`app-section`
     - Several soundings side by side
   * - 13
     - :ref:`app-profile`
     - The best station to drill on a line
   * - 14
     - :ref:`app-ert`
     - Sections of the resistivity and of the polarization
   * - 15
     - :ref:`app-sip`
     - The polarization at several frequencies
   * - 16
     - :ref:`app-ssip`
     - The recordings of a spread-spectrum current
   * - 17
     - :ref:`app-topography`
     - The hills and the valleys of a line

Files
-----

.. list-table::
   :header-rows: 1
   :widths: 6 32 62
   :class: wx-components

   * - No.
     - Component
     - What it is for
   * - 18
     - :ref:`app-open`
     - The formats, and the choice of the columns
   * - 19
     - :ref:`app-projects`
     - Save your work, and find it again after an accident
   * - 20
     - :ref:`app-results`
     - Figures for a report, and tables for Excel
   * - 21
     - :ref:`app-problems`
     - What a message means, and what to do
   * - 22
     - :ref:`app-license`
     - The free month, and the key that comes after it

SBC or Python
-------------

Both give the same numbers, because SBC asks WATex for each of them. You can start in one and
continue in the other: SBC exports its results as tables.

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - You want to
     - SBC
     - WATex in Python
   * - Look at a line on the day of the survey
     - Yes
     - Yes
   * - Change the layers with the mouse
     - Yes
     - No
   * - Treat many sites in the same way
     - No
     - :ref:`Pipelines <guide-automation>`
   * - Self-potential, pumping tests, water quality
     - Not yet
     - Yes
   * - Predict the flow and rank the sites
     - No
     - Yes

In memory of Professor Sombo Boko Célestin
------------------------------------------

SBC carries the initials of Professor **Sombo Boko Célestin**, an eminent professor of geophysics in
Côte d'Ivoire, who died on 5 October 2026.

At the Université Félix Houphouët-Boigny, in Abidjan, he founded and directed the Laboratory of Applied
Geophysics. He trained generations of Ivorian geophysicists, and the author of SBC is one of them.

His laboratory, part of the LGRME since 2022, and his students carry on his work. This software is
dedicated to him, with respect and gratitude.

.. admonition:: A young application
   :class: note

   SBC is at version 0.4. Compare its results with the program that you know before an
   important decision, and `tell us
   <https://github.com/earthai-tech/watex/issues>`__ what differs.

.. toctree::
   :hidden:
   :caption: Start

   install
   first_line
   study
   report
   other_software

.. toctree::
   :hidden:
   :caption: Parts of the window

   menus
   toolbar
   project_panel
   figures
   settings
   measurements
   messages
   panels
   help

.. toctree::
   :hidden:
   :caption: Methods

   sounding
   layers
   section
   profile
   ert
   sip
   ssip
   topography

.. toctree::
   :hidden:
   :caption: Files

   open_data
   projects
   results
   problems
   license
