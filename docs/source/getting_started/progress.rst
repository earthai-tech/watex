.. _progress:

Progress of a calculation
=========================

Some fits take a tenth of a second, others some minutes. Every object with a ``fit`` has the option ``verbose``, which chooses how much you see while it works. It never changes a result.

.. list-table:: Levels of ``verbose``
   :header-rows: 1
   :widths: 14 40 46

   * - Level
     - What you see
     - When to use it
   * - ``0``
     - Nothing. This is the usual value
     - Many lines, or a script that you trust
   * - ``1``
     - A progress bar, then one line with the time and the main results
     - Daily work with long inversions
   * - ``2``
     - Each iteration, each stage and each decision of the method
     - To understand a result, or a fit that is slow
   * - ``3``
     - The details too: size of the problem, length of each step
     - To find an error, or to develop a method

``True`` is the same as ``1``.

Progress bar
------------

With ``verbose=1``, a bar moves while the inversion runs. It shows the iteration, the misfit and the time:

.. code-block:: text

   ERT: inversion [######..............] 3/10   misfit 1.99   0.4 s

The bar goes away at the end, and one line stays:

.. code-block:: text

   ERT: done in 0.8 s: misfit 3.04 %, abs_error 2.66 %, n_data 42, n_doubtful 0

An inversion often stops before the last iteration, because the section does not change any more. This is a good end, not an error.

The bar needs a terminal or a notebook. When the output goes to a file, WATex writes a normal line at most every 10 seconds instead, so ``python study.py > study.log`` gives a file that you can read.

Iterations and decisions
------------------------

With ``verbose=2``, the same line gives one row for each iteration. The times depend on the computer:

.. code-block:: text

   ERT: mesh and solver: 0.1 s
   ERT: 42 measurements, 190 blocks
   ERT: inversion
   ERT:      1/10   misfit 6.45   change 0.19   smoothing 1.55e+03   0.1 s
   ERT:      2/10   misfit 3.97   change 0.168   smoothing 390   0.3 s
   ERT:      3/10   misfit 1.99   change 0.162   smoothing 97.9   0.4 s
   ERT:      4/10   misfit 0.98   change 0.117   smoothing 24.6   0.6 s
   ERT:      5/10   misfit 1.01   change 0.021   smoothing 24.4   0.7 s
   ERT:   converged
   ERT: done in 0.8 s: misfit 3.04 %, abs_error 2.66 %, n_data 42, n_doubtful 0

- ``misfit`` is counted here in errors of the data: 1 means that the section explains the measurements as well as their errors allow. The last line gives it in percent.
- ``change`` is how much the section moved, as a logarithm: 0.02 is about 2 percent.
- ``smoothing`` starts high, for a simple section, and goes down as detail is added.

Lines that begin with ``note:`` are the decisions of the method, such as a column that was renamed or measurements that were left out. They are also in ``fit_log_``.

History of the fit
------------------

The steps are kept in ``fit_history_``, with any level, even 0. So you can look at an inversion after it, without running it again:

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey("wenner", n_electrodes=20)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(300)
   >>> rho[mesh.box(depth=(0, 5))] = 50
   >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
   >>> ert = wx.ERT().fit(line)
   >>> steps = ert.fit_history_.query("stage == 'inversion'")
   >>> steps[["step", "misfit"]].round(1)
      step  misfit
   1     1     6.4
   2     2     4.0
   3     3     2.0
   4     4     1.0
   5     5     0.9

The column ``seconds`` gives the time of each step, and shows which stage is slow.

.. figure:: /images/getting_started/misfit_of_two_lines.png
   :alt: Misfit against iteration for two lines. One reaches 1, the other stops at 2.5.
   :align: center
   :width: 80%

   Two simulated lines over the same ground, inverted with ``error=0.03``.

The blue line comes down to 1: the section explains the data. The orange one stops at 2.5, because its measurements have more noise than the 3 percent that was announced. More iterations do not help there. Look at ``ert.plot("misfit")``, then remove the bad measurements or give a larger ``error``. A curve that still goes down at the last iteration needs a larger ``max_iter``.

One level for a whole script
----------------------------

:func:`~watex.set_options` changes the level of every object that has none of its own:

.. code-block:: pycon

   >>> wx.set_options(verbose=1)
   >>> quiet = wx.ERT(verbose=0).fit(line)
   >>> wx.set_options(verbose=0)

Here ``quiet`` stays silent, because its own ``verbose`` comes first. :func:`~watex.option_context` does the same for a few lines of code only.

A method that uses another one shows it too, one level lower and with an indent. For example, ``wx.TimeLapse(verbose=3)`` shows the details of the changes, and the iterations of its first section. To follow only the inner one, give it its own level: ``wx.TimeLapse(wx.ERT(verbose=2))``.

Search for an error
-------------------

When a fit stops, the last line says where, from level 1:

.. code-block:: text

   Surrogate: stopped after 0.0 s by ZeroDivisionError in 'simulations', 7/16 done

This simulator failed at its eighth simulation. ``fit_history_`` keeps what was done before the error. Run the fit again with ``verbose=3`` for the details, and add this output to your message if you :ref:`report a problem <contributing>`.

To show the progress of your own method, see :ref:`new-method-progress`.

.. code-dropdown:: /../scripts/generate_getting_started_progress.py
   :language: python
   :title: View the script of the figure on this page
