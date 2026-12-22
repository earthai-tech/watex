.. _cli-boreholes:

Commands for boreholes and water
================================

These commands read what you measured in a borehole or in a laboratory, and compare the sites with each other.

.. list-table::
   :header-rows: 1
   :widths: 6 32 62
   :class: wx-components

   * - No.
     - Command
     - What it finds
   * - 10
     - :ref:`watex pumping <cli-pumping>`
     - The properties of an aquifer, from a :ref:`pumping test <guide-pumping>`, and the flow
       that the borehole can keep for years
   * - 11
     - :ref:`watex step-test <cli-step-test>`
     - The losses and the efficiency of a borehole, from a :ref:`step test
       <guide-pumping-steps>`
   * - 12
     - :ref:`watex hydraulic-section <cli-hydraulic-section>`
     - How easily water moves :ref:`between the boreholes <guide-between-boreholes>` of a line
   * - 13
     - :ref:`watex water <cli-water>`
     - The :ref:`quality of water samples <guide-water>`, and the treatments that they need
   * - 14
     - :ref:`watex collect <cli-collect>`
     - One table with the surveys of many sites
   * - 15
     - :ref:`watex rank <cli-rank>`
     - The :ref:`order in which to drill <guide-exploration>` the sites of a campaign

.. toctree::
   :maxdepth: 2
   :class: wx-outline

   pumping
   step_test
   hydraulic_section
   water
   collect
   rank
