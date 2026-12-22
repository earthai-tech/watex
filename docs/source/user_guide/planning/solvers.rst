.. _guide-solvers:

Other solvers: pyGIMLi and SimPEG
=================================

A resistivity section needs a solver: a program that computes the voltages over a known
ground. WATex has its own. It needs no other package, and it is the fastest of the three
here. :class:`~watex.ERT`, :class:`~watex.IP`, :class:`~watex.SIP` and
:class:`~watex.SSIP` also accept the solvers of `pyGIMLi <https://www.pygimli.org>`_ and
`SimPEG <https://simpeg.xyz>`_, to check a result that matters with an independent program.

Installation
------------

.. code-block:: bash

   pip install "watex[pygimli]"
   pip install "watex[simpeg]"

Use Python 3.12 or later. SimPEG requires it, and so does pyGIMLi on Windows.

Choice of the solver
--------------------

Only one word changes:

.. code-block:: python

   import watex as wx

   ert = wx.ERT(solver="pygimli").fit("line.dat")
   ert.plot("all")

   ip = wx.IP(solver="simpeg").fit("line.dat")

:class:`~watex.TimeLapse` takes the solver of its first section:
``wx.TimeLapse(wx.ERT(solver="pygimli"))``. To compare the measurements that the programs
predict over a ground that you know, use :meth:`Ground2D.response <watex.Ground2D.response>`:

.. code-block:: python

   ground.response(survey, solver="pygimli")

The mesh, the smoothing and the figures stay those of WATex. Only the voltages, and how
they change with the ground, come from the other program. So this checks the calculation,
not the choices of the inversion.

Comparison of the three
-----------------------

We simulated a fracture zone under a weathered layer, on a hill, with 32 electrodes and 3
percent of noise. The three programs give the same section:

.. figure:: /images/user_guide/solvers_same_line.png
   :alt: Three sections of the same line, with WATex, pyGIMLi and SimPEG.
   :align: center
   :width: 85%

   The same measurements, inverted with the three solvers.

.. list-table::
   :header-rows: 1

   * - Solver
     - Difference of the voltages
     - Difference of the section
     - Time
   * - WATex
     -
     -
     - 4 s
   * - pyGIMLi
     - 0.30%
     - 0.5%
     - 20 s
   * - SimPEG
     - 0.25%
     - 2.0%
     - 59 s

The differences are the usual ones, against WATex. They are smaller than the noise of a good
field line. They come from the size of the cells: each program has an error up to 1 percent
where the ground changes suddenly, and with finer cells they become equal. The times are
those of one computer with SimPEG as ``pip`` installs it. It has faster options.

Limits
------

- The phase of a ground that you simulate is computed by WATex only.
- These solvers work in 2D here, like that of WATex.
- ResIPy is not in the list. Its engine, R2, is a separate Windows program that makes its own
  inversion and exchanges files, so it can not serve as a solver inside WATex.

.. code-dropdown:: /../scripts/generate_user_guide_solvers.py
   :language: python
   :title: View the script of the figure on this page
