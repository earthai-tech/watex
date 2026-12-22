.. _guide-solvers-precision:

Solvers: Precision and time
===========================

:ref:`guide-solvers` shows that WATex, pyGIMLi and SimPEG agree with each other. They could still
share an error. This page compares them with an exact answer, says where their small errors
come from, and measures the time that they need.

One equation, two methods
-------------------------

The three programs solve :eq:`eq-section-potential`, the equation of the potential under a
line. They cut the ground in the same cells, but they do not use them in the same way:

- WATex and pyGIMLi use finite elements: the potential is a simple function inside each
  cell. The two programs were written separately, and cut the cells in different ways.
- SimPEG uses finite volumes: the current that enters a cell must leave it.

The ground does not change across the line, so this direction is replaced by a sum over a few
wavenumbers :math:`k`:

.. math::
   :label: eq-solver-sum

   \phi(x, z) \approx \sum_{j=1}^{J} w_j \, \tilde\phi(x, z, k_j)

:math:`\phi` is the potential on the line (V), :math:`\tilde\phi` the solution for one
wavenumber :math:`k_j` (1/m), and :math:`w_j` its weight. Each program chooses its own
wavenumbers. So there are two causes of error: the size of the cells, and the number
:math:`J` of terms.

An inversion also needs to know how the data change with each block. For the measurement
:math:`d_i` and the resistivity :math:`\rho_j` of a block, both in ohm.m, it is

.. math::
   :label: eq-solver-sensitivity

   J_{ij} = \frac{\partial \log d_i}{\partial \log \rho_j},
   \qquad \sum_j J_{ij} = 1

If all the ground becomes 10 percent more resistive, so do all the data: that is why the sum is
1. WATex tests this sum for the three solvers, because a wrong unit or a forgotten block
changes it at once.

Comparison with an exact curve
------------------------------

Over horizontal layers, the exact answer is known. The ground has 5 m at 100 ohm.m, 10 m of
clay at 20 ohm.m, and a rock at 1000 ohm.m. :class:`~watex.forward.LayeredEarth` gives the exact curve of a
Wenner array, with a distance :math:`a` between electrodes:

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> from watex.forward import LayeredEarth
   >>> a = np.arange(5, 55, 5)
   >>> layers = LayeredEarth([100, 20, 1000], [5, 10])
   >>> exact = layers.response(1.5 * a, a / 2)
   >>> print(exact.round())
   [ 79.  50.  45.  51.  60.  71.  82.  92. 103. 113.]

The curve falls in the clay, then climbs with the rock. Now the same ground, in cells. The
limits of the layers, 5 and 15 m, must also be limits of cells:

.. code-block:: pycon

   >>> plan = wx.make_survey(
   ...     "wenner", n_electrodes=31, spacing=5, dipoles=range(1, 11)
   ... )
   >>> mesh = wx.Mesh2D.from_survey(plan, depth=75)
   >>> mesh = wx.Mesh2D(mesh.x, np.union1d(mesh.depth, [5, 15]))
   >>> depth = mesh.centers["depth"]
   >>> rho = np.select([depth < 5, depth < 15], [100, 20], 1000)
   >>> ground = wx.Ground2D(mesh, rho)
   >>> table = plan.to_frame()
   >>> space = (table["n"] - table["m"]).abs()
   >>> for name in ("watex", "pygimli", "simpeg"):
   ...     response = ground.response(plan, solver=name)
   ...     curve = np.array(
   ...         [response[np.isclose(space, size)].mean() for size in a]
   ...     )
   ...     print(name, bool(np.abs(curve / exact - 1).max() < 0.01))
   watex True
   pygimli True
   simpeg True

Each program stays within 1 percent of the exact answer:

.. figure:: /images/user_guide/solvers_exact_layers.png
   :alt: Wenner curve of the three solvers on the exact curve, and their errors.
   :align: center
   :width: 95%

   Left: the marks of the three programs on the exact curve. Right: their errors.

On the left, the three marks cover each other, and only the enlarged errors on the right
separate them. For WATex and pyGIMLi the largest are at 10 m, where the curve falls fast: the
electrodes begin to see the clay, and the potential changes quickly near its top. The errors have
different signs there, more for WATex and less for the two others. This is why two programs can differ
by a little more than the error of each one.

Beyond 20 m, WATex and pyGIMLi stay within 0.3 percent. SimPEG goes up to 0.5 percent at 30 m
and comes back: this wave comes from the sum :eq:`eq-solver-sum`, and not from the cells.

Finer cells and longer lines
----------------------------

A finer mesh shows which part of an error comes from the cells. ``cells`` of
:meth:`Mesh2D.from_survey <watex.Mesh2D.from_survey>` is the number of cells between two electrodes, 4 by
default:

.. figure:: /images/user_guide/solvers_cells_and_time.png
   :alt: Error against the number of cells, and time against the number of electrodes.
   :align: center
   :width: 95%

   Left: the usual error against the exact curve. Right: the time of one iteration of an inversion,
   on a logarithmic scale.

.. list-table::
   :header-rows: 1

   * - Solver
     - 2 cells
     - 4 cells
     - 8 cells
     - 32 electrodes
     - 48 electrodes
   * - WATex
     - 0.53%
     - 0.23%
     - 0.15%
     - 0.6 s
     - 0.7 s
   * - pyGIMLi
     - 2.4%
     - 0.35%
     - 0.11%
     - 2.1 s
     - 5.4 s
   * - SimPEG
     - 0.84%
     - 0.32%
     - 0.32%
     - 5.6 s
     - 22 s

**On the left,** two cells are too few, above all for pyGIMLi. With 4 cells, the three errors
are already ten times smaller than the noise of a usual line, so finer cells only cost time in an
inversion. With 8 cells, WATex and pyGIMLi improve again. SimPEG does not, because its error no longer comes from the
cells: it uses 11 terms in the sum :eq:`eq-solver-sum`. With 15 terms and 8 cells, its error
falls to 0.16 percent, like the others.

**On the right,** the time grows with the electrodes for all, but faster for
SimPEG. An inversion makes 5 to 10 iterations, so a line of 48 electrodes takes seconds with
WATex and minutes with SimPEG. The times were measured with 4 processors and with the direct solver that ``pip``
installs with SimPEG. It accepts faster ones, such as Pardiso.

Practical advice
----------------

- Keep the 4 cells that :class:`~watex.ERT` uses. An error of 0.3 percent disappears behind the 3 percent
  of the field.
- To simulate a survey without noise, for a paper or a test, take ``cells=8``.
- Expect the largest differences where the resistivity jumps by a factor of ten or more, near
  the surface. Two solvers can differ by 1 percent there, and both can be right.
- If the voltages of two solvers differ by more than 2 percent, this is more than in all our tests with 4 cells.
  Check the places of the electrodes and the topography before you trust either section.

These numbers come from simulated grounds, where the truth is known. On field data nobody knows the
exact answer, and the agreement of the programs is the only check of this kind.

.. code-dropdown:: /../scripts/generate_user_guide_solvers_precision.py
   :language: python
   :title: View the script of the figures on this page
