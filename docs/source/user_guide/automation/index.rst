.. _guide-automation:

Pipelines and plug-ins
======================

A study with many lines needs the same treatment for each of them. A pipeline writes the treatment down, and a plug-in adds your own method to WATex.

.. list-table::
   :header-rows: 1
   :widths: 40 32 28
   :class: wx-choose

   * - You want to
     - You have
     - Read
   * - Treat many surveys in the same way
     - The files of the field
     - :doc:`pipeline`
   * - Add your own method or correction
     - A Python function or class
     - :doc:`plugins`

.. toctree::
   :maxdepth: 3
   :class: wx-outline

   pipeline
   plugins
