.. _cli-sp:

watex sp
========

.. rst-class:: wx-app-lead

Find the sources of a self-potential profile: their position, their depth and their shape.

First run
---------

.. code-block:: console

   $ watex example sp line.csv
   Written: line.csv
   $ watex sp line.csv --figure source.png
   Self-potential
     n_sources  1
     position   90.57 m
     depth      14.99 m
     peak       -59.34 mV
     misfit     1.456 mV
     (note: Several shapes explain source 1 almost as well: sphere at 15.0 m,
      horizontal cylinder at 11.1 m.)
   Written: source.png

The example is **simulated**: one sphere at 90 m, 15 m deep, with -60 mV, under a slow drift.

.. figure:: /images/cli/sp_source.png
   :alt: Self-potential profile with one negative anomaly and its source.
   :align: center
   :width: 100%

   The profile, and the source that explains it.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Result
     - Meaning
   * - ``position``, ``depth``
     - Place of each source (m)
   * - ``peak``
     - Potential right above it. A negative one often means that water goes down there.
   * - ``misfit``
     - Distance between the profile and the sources (mV)
   * - Note
     - Other shapes that fit almost as well, with their depth

The depth depends on the shape. The note says it here: 15 m for a sphere, but 11 m for a horizontal
cylinder.

The file
--------

One row for each station, with a ``station`` (m) and a ``potential`` (mV). Several readings at one
station are averaged.

A shape that you know
---------------------

Water that follows a fracture across the line is close to a horizontal cylinder. Give the shape
when the geology tells it:

.. code-block:: console

   $ watex sp line.csv --shape "horizontal cylinder" --table source.csv
   Self-potential
     n_sources  1
     position   90.53 m
     depth      11.15 m
     peak       -61.82 mV
     misfit     1.568 mV
   Written: source.csv

Options
-------

.. cli-options:: sp

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``Column 'potential' not found``
     - Name your column: ``--columns "V=potential"``.
   * - A source under a pipe or a metal fence
     - Metal in the ground makes a potential too. Look at the place before you explain it with water.

.. seealso::

   :ref:`guide-self-potential` explains the method. :ref:`cli-sp-section` finds where the water leaves
   and arrives, with the resistivity of the ground.
