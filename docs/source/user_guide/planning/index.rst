.. _guide-modelling:

Survey planning and rock physics
================================

A simulation says before the field work if a target can be seen. Rock physics says after it what the resistivity means: porosity, clay or water.

.. list-table::
   :header-rows: 1
   :widths: 40 32 28
   :class: wx-choose

   * - You want to
     - You have
     - Read
   * - Choose the array and the spacing
     - An idea of the target
     - :doc:`survey_design`
   * - Turn a resistivity into porosity or clay
     - Samples, or a law of your area
     - :doc:`petrophysics`
   * - Replace a slow simulator by a fast one
     - A simulator written in Python
     - :doc:`surrogate`
   * - Check a section with pyGIMLi or SimPEG
     - A line of measurements
     - :doc:`solvers`

.. toctree::
   :maxdepth: 3
   :class: wx-outline

   survey_design
   petrophysics
   surrogate
   solvers
