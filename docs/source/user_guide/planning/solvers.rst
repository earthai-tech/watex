.. _guide-solvers:

Other solvers: pyGIMLi and SimPEG
=================================

A section says that a fracture zone is 75 m along the line, and a borehole will be drilled
there. Can the program itself be wrong? One good answer is to do the calculation again with
a program that other people wrote.

A :term:`solver` is the part that computes the voltages over a known ground. An inversion calls it
at each iteration. WATex has its own, which needs no other package and is the fastest of the
three on this page. :class:`~watex.ERT`, :class:`~watex.IP`, :class:`~watex.SIP` and
:class:`~watex.SSIP` also accept the solvers of `pyGIMLi <https://www.pygimli.org>`_ and
`SimPEG <https://simpeg.xyz>`_, two well-known open programs of geophysics.

Installation
------------

Both are optional. Install the one that you want:

.. code-block:: bash

   pip install pygimli
   pip install simpeg

Use Python 3.12 or later. SimPEG requires it, and so does pyGIMLi on Windows. Begin with
pyGIMLi: it is faster, and one independent check is enough for most lines.

What changes and what stays
---------------------------

Only the calculation of the voltages changes. The mesh, the smoothing, the choice of the
section and the figures stay those of WATex:

.. list-table::
   :header-rows: 1
   :widths: 46 27 27

   * - Step
     - ``solver="watex"``
     - Another solver
   * - Reading of the file, topography, errors
     - WATex
     - WATex
   * - Cells of the ground (:class:`~watex.Mesh2D`)
     - WATex
     - WATex
   * - Voltages over these cells
     - WATex
     - pyGIMLi or SimPEG
   * - Change of the voltages with each block
     - WATex
     - pyGIMLi or SimPEG
   * - Smoothing, and weight of doubtful data
     - WATex
     - WATex
   * - Figures and tables
     - WATex
     - WATex

This is an advantage: when two sections differ, the calculation is the only possible cause.
It is also a limit, which the end of this page comes back to.

A line with a known answer
--------------------------

To compare the programs, we need a ground that we know. This one is simulated: 6 m of
weathered soil at 60 ohm.m over a rock at 800 ohm.m, with a fracture zone at 100 ohm.m from 70
to 85 m. The line has 32 electrodes and goes over a hill of 10 m:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
   >>> x = plan.electrodes["x"]
   >>> hill = pd.DataFrame({"x": x, "elevation": 10 * np.sin(x / 50)})
   >>> plan = wx.ElectricalSurvey(plan.to_frame(), topography=hill)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(800.0)
   >>> rho[mesh.box(x=(70, 85))] = 100
   >>> rho[mesh.box(depth=(0, 6))] = 60
   >>> ground = wx.Ground2D(mesh, rho)
   >>> line = ground.simulate(plan, noise=0.03, random_state=0)
   >>> line
   ElectricalSurvey(378 measurements, 32 electrodes from 0 to 155 m)

.. figure:: /images/user_guide/solvers_ground_and_data.png
   :alt: The simulated ground on a hill, and the measured pseudosection.
   :align: center
   :width: 85%

   Top: the true ground. Bottom: its 378 measurements, with 3 percent of noise.

The top of the figure is the answer that a good program must find. The bottom is all that it
receives: the :term:`apparent resistivity` of each measurement, at its pseudo-depth. The
contours go down between 60 and 100 m, because the current passes easily through the zone. But the zone looks
more than twice as wide as it is, and the resistivity of the rock, 800 ohm.m, is nowhere. An inversion
has to undo this mixture, and it needs correct voltages to do so.

The voltages of the three programs
----------------------------------

:meth:`Ground2D.response <watex.Ground2D.response>` gives the measurements without noise, and
accepts ``solver`` too. So the programs can be compared before any inversion:

.. code-block:: pycon

   >>> usual = ground.response(plan)
   >>> for name in ("pygimli", "simpeg"):
   ...     other = ground.response(plan, solver=name)
   ...     apart = 100 * np.abs(other / usual - 1)
   ...     print(f"{name}: largest difference {apart.max():.1f}%")
   pygimli: largest difference 0.7%
   simpeg: largest difference 0.6%

The usual difference is 0.30 percent with pyGIMLi and 0.25 percent with SimPEG.
The next figure shows where it comes from:

.. figure:: /images/user_guide/solvers_voltages.png
   :alt: Difference of each measurement for pyGIMLi and SimPEG, on the line and as a histogram.
   :align: center
   :width: 100%

   Left and middle: one point for each measurement, white when both programs agree, red when
   the other program gives more than WATex, and blue when it gives less. Right: the same differences, counted.

Look at the scale first: it stops at 0.8 percent, and a careful field measurement has an
error of 1 to 3 percent. Then look at the pattern:

- **pyGIMLi** differs most in two groups, near 60 and 95 m. These are the measurements that cross a side of the
  fracture zone, where the resistivity jumps from 800 to 100 ohm.m. A cell cannot follow such a
  jump exactly, and each program has its own small error there.
- **SimPEG** has horizontal bands: the difference depends on the distance between the
  electrodes, and not on the place. It comes from the calculation across the line, which
  :ref:`guide-solvers-precision` explains.

A real problem would look different. A group of points at several percent, or a difference
that grows from one end of the line to the other, would mean that an electrode or the
topography was not read in the same way by the two programs.

The same line with three solvers
--------------------------------

For an inversion, one word changes:

.. code-block:: pycon

   >>> ert = wx.ERT().fit(line)
   >>> check = wx.ERT(solver="pygimli").fit(line)
   >>> print(f"{ert.misfit_:.1f}% and {check.misfit_:.1f}%")
   3.0% and 3.0%

Both sections explain the data within 3 percent, which is the noise that we added. The figure
adds SimPEG:

.. figure:: /images/user_guide/solvers_same_line.png
   :alt: Three sections of the same line, with WATex, pyGIMLi and SimPEG.
   :align: center
   :width: 85%

   The same measurements, inverted with the three solvers and drawn with the same colors.

Read each section from top to bottom, as you would for a drilling decision:

- **In blue, the weathered soil.** It follows the hill, with about the same thickness everywhere, in the
  three sections.
- **In light blue, under 80 m, the fracture zone.** It goes from the soil to the bottom of the
  section, at the same place in the three.
- **In orange, the rock on both sides.** It stays under its true 800 ohm.m in most places,
  because the smoothing mixes it with the soil and the zone. This is an effect of the
  inversion, so changing the solver does not remove it.
- **In red, a small spot near 110 m.** Its size changes from one section to the other. The
  value there is close to 700 ohm.m, the limit between two colors, so a change of a few percent
  moves the limit. Do not read a small spot as a structure.

The place of the borehole is the same with the three programs.

Differences between the sections
--------------------------------

Colors hide small differences, so compare the numbers too. ``section_`` has the same blocks
for each solver, in the same order:

.. code-block:: pycon

   >>> ratio = check.section_["resistivity"] / ert.section_["resistivity"]
   >>> apart = 100 * (ratio - 1).abs()
   >>> seen = ert.section_["coverage"] > 0.05
   >>> bool(apart[seen].median() < 1), bool(apart[seen].max() < 5)
   (True, True)

.. figure:: /images/user_guide/solvers_section_differences.png
   :alt: Maps of the difference of the resistivity for pyGIMLi and SimPEG, and map of the coverage.
   :align: center
   :width: 85%

   Top and middle: the difference of each block. Bottom: the coverage. The black line is where the
   coverage falls to 0.05.

The black line separates two parts. Above it the data say much about each block, and below it
little: ``coverage`` compares each block with the best one. In
the upper part, the usual difference is 0.5 percent with pyGIMLi and 2 percent with
SimPEG, and the largest is 4 and 9 percent.

With SimPEG, the differences form large areas, red on the sides and blue in the middle, and
grow with the depth. A difference of 0.25 percent in the voltages became 2 percent or more in the
section. This is normal: at depth, a large change of the ground changes the voltages very
little, so the opposite is also true. The noise of the field does the same, and it is ten
times larger. The intervals of :meth:`ERT.explore <watex.ERT.explore>` say how much. On this
line, above the black line, the high end of an interval is usually 55 percent more than its low
end, and never less than 25 percent. So the choice of the solver matters much less than the
noise.

Induced polarization with another solver
----------------------------------------

:class:`~watex.IP` works in the same way. Here the fracture zone holds clay, with a
:term:`chargeability` of 60 mV/V, and the rest has 5 mV/V:

.. code-block:: pycon

   >>> clay = np.where(rho == 100, 60, 5)
   >>> ground = wx.Ground2D(mesh, rho, chargeability=clay)
   >>> line = ground.simulate(plan, random_state=0)
   >>> ip = wx.IP(solver="pygimli").fit(line)
   >>> table = ip.section_
   >>> zone = table["x"].between(70, 85) & table["depth"].between(8, 15)
   >>> print(f"{table.loc[zone, 'chargeability'].mean():.0f} mV/V")
   61 mV/V

The other solver gives the resistivity and the change of the voltages with each block, and WATex finds
the polarization from them, as :ref:`theory-inversion` explains. :class:`~watex.SIP` and :class:`~watex.SSIP` take
``solver`` in the same way.

Time-lapse with another solver
------------------------------

:class:`~watex.TimeLapse` has no such option. It uses the solver of the
:class:`~watex.ERT` that it receives:

.. code-block:: python

   lapse = wx.TimeLapse(wx.ERT(solver="pygimli"))
   lapse.fit({"March": "march.dat", "June": "june.dat"})

Choice of the solver
--------------------

.. list-table::
   :header-rows: 1
   :widths: 16 18 20 46

   * - Solver
     - Time of this line
     - Usual difference of the section
     - When to use it
   * - ``"watex"``
     - 4 s
     -
     - Always first. Also for :meth:`~watex.ERT.explore`, which needs many calculations
   * - ``"pygimli"``
     - 20 s
     - 0.5%
     - To check a section before a decision, a report or a paper
   * - ``"simpeg"``
     - 59 s
     - 2.0%
     - For a third opinion, or if your team already works with SimPEG

The times are those of one computer. They change with yours, but the order stays the same for
usual lines. :ref:`guide-solvers-precision` measures the time and the error of each program.

Messages
--------

Without the package, WATex says how to install it. A name that does not exist gives the list
of those that do:

.. code-block:: pycon

   >>> wx.ERT(solver="res2dinv").fit(line)
   Traceback (most recent call last):
   ...
   watex.exceptions.ValidationError: `solver` must be one of 'watex', 'pygimli', 'simpeg', got 'res2dinv'.

The phase of a simulated ground is computed by WATex only, so ``response`` refuses another
solver for a :class:`~watex.Ground2D` with a ``phase``. An inversion of the phase works with the
three.

What the check proves
---------------------

When two solvers agree, the voltages are computed correctly for this mesh and this
topography. That removes one cause of error. The others stay, because the three sections
share them:

- **Bad data.** The same wrong measurement goes into the three inversions. Look at
  ``ert.plot("misfit")``.
- **The smoothing.** Other sections explain the data as well. ``ERT(style="blocky")`` and
  :meth:`~watex.ERT.explore` show some of them.
- **A ground that changes across the line.** The three programs work in 2D here, and suppose that it
  does not.

.. important::

   Three equal sections are not three proofs of water. They are one measurement, computed
   three times.

ResIPy is not in the list. Its engine, R2, is a separate Windows program that makes its own
inversion and exchanges files, so it cannot serve as a solver inside WATex.

Complete script for your data
-----------------------------

This script inverts your line with WATex and with the other solvers, prints where they differ
most, and saves the sections with the same colors and a table of the differences:

.. code-block:: bash

   python study_solvers.py line.dat --topography hill.csv --solvers pygimli simpeg

Without a file, it uses a simulated line.

.. code-dropdown:: /../scripts/study_solvers.py
   :language: python
   :title: View the script: study_solvers.py

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   solvers_precision

.. code-dropdown:: /../scripts/generate_user_guide_solvers.py
   :language: python
   :title: View the script of the figures on this page
