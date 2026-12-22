.. _app:

SBC, the desktop application
============================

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

.. figure:: /images/app/ssip_line_on_a_hill.png
   :alt: The window of SBC with two sections under a hill, and the settings on the right.
   :align: center
   :width: 100%
   :figclass: wx-window

   An SSIP line on a hill, from the examples of SBC. The same zone is conductive (above)
   and polarized (below).

What it does
------------

.. grid:: 1 2 2 2
   :gutter: 4
   :class-container: wx-gallery wx-screens

   .. grid-item-card:: Soundings (VES)
      :img-top: /images/app/sounding_equivalent_layers.png
      :img-alt: The curve of a sounding beside its layers.
      :link: soundings
      :link-type: doc

      The layers under a point. Drag them with the mouse, and see which other layers
      explain the same curve.

   .. grid-item-card:: Profiles (ERP)
      :img-top: /images/app/profile_and_station.png
      :img-alt: A resistivity profile with its drilling station.
      :link: app-profiles
      :link-type: ref

      The lows of a line, and the best station to drill away from the places that are
      forbidden.

   .. grid-item-card:: ERT, IP, SIP and SSIP lines
      :img-top: /images/app/line_result.png
      :img-alt: The sections of the resistivity and of the chargeability of a line.
      :link: lines
      :link-type: doc

      Sections of the resistivity and of the polarization, with the colors of Res2dinv.

   .. grid-item-card:: Topography
      :img-top: /images/app/topography_window.png
      :img-alt: A table of elevations and the drawing of a hill.
      :link: app-topography
      :link-type: ref

      Open, paste or write the elevations. The section and the calculation follow the
      ground.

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

.. admonition:: A young application
   :class: note

   SBC is at version 0.2. Compare its results with the program that you know before an
   important decision, and `tell us
   <https://github.com/earthai-tech/watex/issues>`__ what differs.

Pages of this section
---------------------

.. toctree::
   :maxdepth: 1
   :class: wx-outline

   install
   first_line
   window
   soundings
   lines
   settings
   files
