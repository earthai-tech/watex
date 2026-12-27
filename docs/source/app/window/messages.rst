.. _app-messages:

Messages and progress
=====================

Is the calculation going well, and how long will it take? The tab ``Messages`` opens alone when a
calculation lasts more than a second, and shows each of its steps.

.. figure:: /images/app/messages_during_inversion.png
   :alt: The bar, the log and the curve of the misfit during an inversion.
   :align: center
   :width: 100%
   :figclass: wx-window

   The fourth iteration of a line. The misfit goes from 16 to 2.1.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Part
     - What it shows
   * - Bar
     - The current iteration, and the largest number allowed. The calculation often ends before
   * - Clock
     - The time since the start
   * - Stop
     - Ends after the current step, and changes nothing
   * - Log
     - One line for each iteration, then the result and its remarks
   * - Curve
     - The misfit of each iteration, with the last value. The green line is the goal, 1. The last point turns green when it is there

Read a line of the log
----------------------

``inversion 4/10   misfit 2.08   change 0.154   1.1 s`` says four things:

- **4/10**: the fourth iteration, of 10 at most.
- **misfit**: the difference between the measured and the calculated values, divided by the error
  of the data. At 1, the section explains the data as well as their error allows.
- **change**: how much the section moved. The inversion ends when it is small.
- the time of this iteration.

An IP, SIP or SSIP line has two parts: the resistivity (``inversion``), then the ``polarization``.
The curve begins again with the second part.

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - What you see
     - What to do
   * - The misfit goes down, then stays near 1
     - Nothing: this is a good inversion
   * - It stays at 3 or more
     - Look for :ref:`bad measurements <app-line-checks>`, or increase the error of the data
   * - It is far below 1
     - The error of the data is too large: reduce it to see more detail
   * - The last iteration still changes a lot
     - Increase *Iterations*

.. _app-misfit-look:

Choose the look of the curve
----------------------------

.. figure:: /images/app/misfit_looks.png
   :alt: The same inversion with the four looks of the curve.
   :align: center
   :width: 100%

   The same inversion with the four looks of ``View > Misfit of the inversions``.

- **Line and points**: the simplest.
- **Shade and goal**: the usual one, with the goal at 1.
- **Logarithmic, with a goal zone**: the last iterations are easier to tell apart.
- **With the change of the model**: bars under the curve say if the section still moves.

SBC keeps your choice. A calculation that tries several models, and does not improve one, has no goal: its axis says *Model tried*.

After the calculation
---------------------

The log keeps the result, such as ``RMS 3.01%``, and the remarks. If one says that some values do
not fit the others, it also names the section to look at. For an IP line, it also warns when the strongest polarization is
under a conductor, where a :ref:`massive ore <app-ip>` can hide. The log also says what SBC did when it
opened a file, and which measurements it had to leave out. It is not saved in the project.

``Line > RMS after each iteration`` draws the curve again when you want it, also in a project that you open another day.
