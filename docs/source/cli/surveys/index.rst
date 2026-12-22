.. _cli-surveys:

Commands for surveys
====================

These commands read what you measured at the surface. The first two need a profile or one point, the others a line of electrodes.

.. list-table::
   :header-rows: 1
   :widths: 6 32 62
   :class: wx-components

   * - No.
     - Command
     - What it finds
   * - 1
     - :ref:`watex erp <cli-erp>`
     - The best place to drill on a :ref:`resistivity profile <guide-profiling>`
   * - 2
     - :ref:`watex ves <cli-ves>`
     - The layers under a :ref:`vertical electrical sounding <guide-sounding>`
   * - 3
     - :ref:`watex ert <cli-ert>`
     - The :ref:`section of the resistivity <guide-ert>` under a line
   * - 4
     - :ref:`watex timelapse <cli-timelapse>`
     - What :ref:`changed under a line <guide-monitoring>` between two dates or more
   * - 5
     - :ref:`watex ip <cli-ip>`
     - The :ref:`section of the polarization <guide-ip>`, to separate clay from water
   * - 6
     - :ref:`watex sip <cli-sip>`
     - The :ref:`phase at several frequencies <guide-sip>`
   * - 7
     - :ref:`watex ssip <cli-ssip>`
     - The same, from :ref:`raw .SRS recordings <guide-ssip>`
   * - 8
     - :ref:`watex sp <cli-sp>`
     - The sources of a :ref:`self-potential profile <guide-self-potential>`
   * - 9
     - :ref:`watex sp-section <cli-sp-section>`
     - Where :ref:`water leaves and arrives <guide-sp-resistivity>` under this profile

.. toctree::
   :maxdepth: 2
   :class: wx-outline

   erp
   ves
   ert
   timelapse
   ip
   sip
   ssip
   sp
   sp_section
