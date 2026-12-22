.. _cli-sp-section:

watex sp-section: flow under a line
===================================

.. rst-class:: wx-app-lead

Find where water leaves and where it arrives under a self-potential profile, with the help of the
resistivity of the ground.

First run
---------

.. code-block:: console

   $ watex example sp-section potential.csv
   Written: potential.csv
   $ watex example ert line.csv
   Written: line.csv
   $ watex sp-section potential.csv --ert line.csv --figure flow.png
   ERT of line.csv: misfit 3.07 %
   Self-potential section
     n_zones  2
     misfit   1.913 mV
     n_data   32
     (note: Water arrives where the source is positive and leaves where it is
      negative. This is the usual sign with fresh water. Metal in the ground,
      such as pipes or ore, also makes a self-potential.)
     water      x  depth  current
   arrives 105.89  18.07     0.86
    leaves  49.45  18.20    -0.85
   Written: flow.png

The example is **simulated**. Water leaves at 48 m and arrives at 107 m, 8 m deep, in the ground of
:ref:`watex ert <cli-ert>`, which has two conductors at these places. The command finds the resistivity section
first, then the flow.

.. figure:: /images/cli/sp_section_flow.png
   :alt: Measured potential, above a section with one blue zone and one red zone.
   :align: center
   :width: 100%

   The potential, and the places where the water leaves (blue) and arrives (red).

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Result
     - Meaning
   * - ``water``
     - Whether the water leaves or arrives
   * - ``x``
     - Position of the zone. Here it is right within 2 m.
   * - ``depth``
     - Middle of the zone. It is not precise: a profile on the ground says little about the depth.
   * - ``current``
     - Strength of the zone, to compare the zones with each other. It is not a flow of water.

Without a resistivity line
--------------------------

``--resistivity`` gives one value to all the ground:

.. code-block:: console

   $ watex sp-section potential.csv --resistivity 200
   Self-potential section
     n_zones  2
     misfit   1.916 mV
     n_data   32
     (note: Water arrives where the source is positive and leaves where it is
      negative. This is the usual sign with fresh water. Metal in the ground,
      such as pipes or ore, also makes a self-potential.)
     water      x  depth  current
    leaves  53.73  12.27    -0.75
   arrives 101.92  12.71     0.75

The zones are now 5 to 6 m from the right places, because the conductors change the potential. Use a
line when you have one.

What the command does
---------------------

1. It finds the resistivity section of the line, as :ref:`watex ert <cli-ert>` does, or takes one value.
2. It looks for the currents in the ground that explain the potential, through this resistivity.
3. It groups them in zones. Where the source is negative, water leaves. Where it is positive, water arrives.

The files
---------

- The potential, as for :ref:`watex sp <cli-sp>`: ``station`` (m) and ``potential`` (mV).
- The resistivity line, as for :ref:`watex ert <cli-ert>`. Its distances must start at the same point as those of
  the potential. ``--topography`` gives its elevations.

Depth of the zones
------------------

A profile on the ground fixes the position well and the depth badly. ``--depth`` limits the section, and the zones move with
it:

.. code-block:: console

   $ watex sp-section potential.csv --resistivity 200 --depth 15
   Self-potential section
     n_zones  2
     misfit   1.824 mV
     n_data   32
     (note: Water arrives where the source is positive and leaves where it is
      negative. This is the usual sign with fresh water. Metal in the ground,
      such as pipes or ore, also makes a self-potential.)
     water      x  depth  current
    leaves  51.98   7.28    -0.56
   arrives 103.59   7.23     0.56

The zones are now at 7 m instead of 12 m, and the misfit is as good as before. Use the depth only with another
proof, such as the resistivity section or a borehole.

Strength of the zones
---------------------

``current`` follows the resistivity that you give. With ``--resistivity 20`` in place of 200, the same profile gives currents ten
times larger at the same places. So compare the zones of one line with each other, not those of two lines with
a different ``--resistivity``.

Views of the figure
-------------------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - View
     - What it shows
   * - ``all``
     - The profile and the section. This is the default.
   * - ``profile``
     - The measured and the calculated potential
   * - ``section``
     - The sources in the ground

Options
-------

.. cli-options:: sp-section

The same in Python
------------------

.. code-block:: python

   import watex as wx

   ert = wx.ERT().fit("line.csv")
   flow = wx.SPSection(error=2.0)
   flow.fit("potential.csv", resistivity=ert)
   flow.zones_           # where the water leaves and arrives
   flow.plot()

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``one of the arguments --ert --resistivity is required``
     - Give the line, or one value for the ground.
   * - ``At least 6 are needed``
     - The profile has too few stations.
   * - A zone under a pipe or a metal fence
     - Metal makes a potential too. Look at the place first.

.. seealso::

   :ref:`guide-self-potential` explains the method, and :ref:`guide-sp-resistivity` why the resistivity
   matters.
