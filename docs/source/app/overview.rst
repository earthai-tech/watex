.. _app-overview:

What SBC does
=============

.. image:: /_static/sbc/sbc-cube-logo.svg
   :alt: SBC, Geophysical Imaging
   :width: 340px
   :align: center
   :class: wx-app-logo

.. rst-class:: wx-app-lead

SBC inverts resistivity and polarization surveys in a window, without any code. Open the
files of the field, press **Invert**, and read the layers or the section of the ground. The
calculations are those of WATex. You can try SBC for 30 days, then it needs a :ref:`license key <app-license>`.

.. container:: wx-app-actions

   .. button-ref:: app-install
      :color: primary

      Download for Windows or Linux

   .. button-ref:: app-first-line
      :color: primary
      :outline:

      First inversion

The components of SBC are listed below, and each one has its own page. New to SBC? Do the
:ref:`first inversion <app-first-line>` before you read them. Then the :ref:`complete study <app-study>`
takes several surveys to one drilling place, with files to download, :ref:`app-noisy-line` cleans difficult
data, and :ref:`app-report` writes the result for a client. :ref:`app-versions` lists what each version brought. If you know IPI2Win, IX1D or
RES2DINV, :ref:`app-other-software` says where to find the same things.

Parts of the window
-------------------

.. figure:: /images/app/window_parts.png
   :alt: The window of SBC, with a number from 1 to 9 on each part.
   :align: center
   :width: 100%
   :figclass: wx-window

   The numbers are those of the table, and of the pages: number 4 is page 2.4.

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
   * - 10
     - :ref:`app-display`
     - The figure to choose, and how to make it clear
   * - 11
     - :ref:`app-interpretation`
     - What the result can mean, in words and tables, in the last tab under the figure

Methods
-------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Component
     - What it is for
   * - :ref:`app-processing`
     - Correct the data before the inversion, and undo each step
   * - :ref:`app-statistics`
     - The quality of the data, with a score and advice
   * - :ref:`app-sounding`
     - The layers under one point
   * - :ref:`app-layers`
     - Change the layers with the mouse or in a table, and see the equivalent ones
   * - :ref:`app-section`
     - Several soundings side by side
   * - :ref:`app-profile`
     - The best station to drill on a line
   * - :ref:`app-map`
     - Resistivity and chargeability of a whole zone, or a table of boreholes
   * - :ref:`app-ert`
     - Sections of the resistivity
   * - :ref:`app-ip`
     - Sections of the polarization, to tell clay from water and to find ore
   * - :ref:`app-line-settings`
     - The blocks of the section, and what a borehole or the geology says
   * - :ref:`app-line-checks`
     - Which measurements the section does not explain, and how it changed at each iteration
   * - :ref:`app-compare`
     - Several sections on one page, with the same colors
   * - :ref:`app-fence`
     - Several lines at their places, or inverted together, in one figure that turns
   * - :ref:`app-ore`
     - From several IP lines to the volume of an ore, its tonnage and the first borehole
   * - :ref:`app-ore-grade`
     - The tonnes, the grade and the metal of an ore as ranges, from IP lines and boreholes with assays
   * - :ref:`app-quarry`
     - The rock of a quarry as a range, and where to drill next
   * - :ref:`app-boreholes`
     - Logs, technical sheets and rich intervals, from the tables of boreholes for water or for ore
   * - :ref:`app-landfill`
     - The leachate and the water of a landfill, from the resistivity and the polarization
   * - :ref:`app-monitoring`
     - The same line at several dates, on a dam, with an alarm when a zone changes
   * - :ref:`app-space`
     - All the project on the Earth, over a satellite image, streets or the relief
   * - :ref:`app-sip`
     - The polarization at several frequencies
   * - :ref:`app-ssip`
     - The recordings of a spread-spectrum current
   * - :ref:`app-topography`
     - The hills and the valleys of a line

Files
-----

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Component
     - What it is for
   * - :ref:`app-open`
     - The formats, and the choice of the columns
   * - :ref:`app-projects`
     - Save your work, see its history, and find it again after an accident
   * - :ref:`app-results`
     - Figures, tables for Excel, and a complete report
   * - :ref:`app-problems`
     - What a message means, and what to do
   * - :ref:`app-license`
     - The free month, the academic license and the company license

SBC or Python
-------------

Both give the same numbers, because SBC asks WATex for each of them. WATex is free and open, and SBC
is a paid program with a free month. You can start in one and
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
   * - Correct the data, and take a step back
     - Yes
     - :ref:`Yes <guide-processing>`
   * - Do the same steps on all the lines of a project
     - Yes
     - Yes
   * - Find an ore body, its tonnage and a borehole
     - Yes
     - :ref:`Yes <tutorial-ore>`
   * - Estimate the tonnes and the grade of an ore, as ranges
     - :ref:`Yes <app-ore-grade>`
     - :ref:`Yes <guide-ore>`
   * - Estimate a quarry of hard rock, as a range
     - :ref:`Yes <app-quarry>`
     - :ref:`Yes <guide-quarry>`
   * - Find the leachate and the water of a landfill
     - :ref:`Yes <app-landfill>`
     - :ref:`Yes <guide-target>`
   * - Follow a dam in time, with alarms
     - :ref:`Yes <app-monitoring>`
     - :ref:`Yes <guide-monitoring-alarms>`
   * - Treat many sites in the same way
     - No
     - :ref:`Pipelines <guide-automation>`
   * - Find where water leaves or arrives, with the self-potential
     - :ref:`Yes <app-sp>`
     - :ref:`Yes <guide-self-potential>`
   * - Pumping tests, water quality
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
Geophysics. He trained generations of Ivorian geophysicists, and the lead developer of SBC is one of them.

His laboratory, part of the LGRME since 2022, and his students carry on his work. This software is
dedicated to him, with respect and gratitude.

.. admonition:: A young application
   :class: note

   SBC is a young program. Compare its results with the program that you know before an
   important decision, and `tell us
   <https://github.com/earthai-tech/watex/issues>`__ what differs.
