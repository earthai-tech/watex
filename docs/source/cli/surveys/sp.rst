.. _cli-sp:

watex sp: self-potential profile
================================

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

What the command does
---------------------

1. It removes a slow drift along the line.
2. It places one source, in the shape and at the depth that explain the profile best.
3. It adds another one only if the profile really needs it, and stops there.
4. It tries the other shapes for each source, and the note lists those that do almost as well.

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

Depth and shape
---------------

The three shapes give three depths for the same profile, and the misfit hardly changes:

.. list-table::
   :header-rows: 1
   :widths: 26 40 18 16

   * - ``--shape``
     - Meaning
     - Depth
     - Misfit
   * - ``sphere``
     - A body of the same size in all directions
     - 15.0 m
     - 1.46 mV
   * - ``horizontal cylinder``
     - A channel or a fracture that the line crosses
     - 11.2 m
     - 1.57 mV
   * - ``vertical cylinder``
     - A pipe or a borehole. Two sources are needed here.
     - 11.7 and 15.8 m
     - 1.47 mV

So a depth without its shape means nothing. Write both in a report, with the other shapes of the note.

Number of sources
-----------------

By default, the command decides. ``--n-sources`` fixes the number. Here a second one does not exist:

.. code-block:: console

   $ watex sp line.csv --n-sources 2
   Self-potential
     n_sources  2
     position   90.52, 1.072e-11 m
     depth      15.09, 5 m
     peak       -59.47, -3.015 mV
     misfit     1.354 mV
     (note: Several shapes explain source 1 almost as well: sphere at 15.1 m,
      horizontal cylinder at 11.3 m, vertical cylinder at 10.6 m. Several shapes
      explain source 2 almost as well: sphere at 5.0 m, horizontal cylinder at
      5.0 m, vertical cylinder at 5.0 m. The depth of a source is the smallest
      one that these stations can show: their spacing. It can be less.)

The second source is at the end of the line, weak, and any shape explains it. It is only noise. Trust ``auto`` unless the
geology tells you how many there are.

The table of sources
--------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Column
     - Meaning
   * - ``x``, ``depth``
     - Position and depth (m)
   * - ``shape``
     - Shape of the source
   * - ``peak``
     - Potential right above it (mV)
   * - ``angle``
     - Direction of the source, in degrees. -90 is straight down.
   * - ``x_error``, ``depth_error``
     - Error of the place for this shape (m). The choice of the shape adds more.

Options
-------

.. cli-options:: sp

The same in Python
------------------

.. code-block:: python

   import watex as wx

   sp = wx.SelfPotential(shape="auto")
   sp.fit("line.csv")
   print(sp.summary())
   sp.sources_           # the table of sources
   sp.alternatives_      # the other shapes
   sp.plot()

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
   * - ``The depth of a source is the largest one allowed``
     - The line is too short, or ``--max-depth`` too small. Extend the line.
   * - ``The depth of a source is the smallest one``
     - The stations are too far from each other to know it. Measure between them.

.. seealso::

   :ref:`guide-self-potential` explains the method. :ref:`watex sp-section <cli-sp-section>` finds where the water leaves
   and arrives, with the resistivity of the ground.
