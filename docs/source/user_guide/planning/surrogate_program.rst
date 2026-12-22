.. _guide-surrogate-program:

Surrogate: Connection of an external program
============================================

Many simulators are programs that read a file and write another one. A short Python function
is enough to connect them to :class:`~watex.Surrogate`.

Function around the program
---------------------------

The program of this page is small, so that you can run it. It reads the
:term:`transmissivity` and the :term:`storativity` of an aquifer, and writes the
:term:`drawdown` of a pumping test of 6 m3/h, 25 m from the borehole:

.. code-block:: pycon

   >>> import subprocess, sys, tempfile
   >>> from pathlib import Path
   >>> home = tempfile.TemporaryDirectory()
   >>> program = Path(home.name) / "aquifer.py"
   >>> _ = program.write_text('''
   ... import math
   ... T, S = map(float, open("input.txt").read().split())
   ... with open("output.txt", "w") as out:
   ...     for minutes in (5, 15, 40, 90, 200, 480, 1000):
   ...         u = 25**2 * S / (4 * T * minutes * 60)
   ...         well, term = -0.5772156649 - math.log(u), u
   ...         for n in range(1, 60):
   ...             well += term
   ...             term *= -u * n / (n + 1) ** 2
   ...         print(6 / 3600 * well / (4 * math.pi * T), file=out)
   ... ''')

The function writes the input, runs the program, and reads the output. Each run has its own
folder, or two runs at the same time would mix their files:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> def aquifer(T, S):
   ...     with tempfile.TemporaryDirectory() as folder:
   ...         (Path(folder) / "input.txt").write_text(f"{T} {S}")
   ...         subprocess.run(
   ...             [sys.executable, str(program)],
   ...             cwd=folder,
   ...             check=True,
   ...             timeout=600,
   ...         )
   ...         return np.loadtxt(Path(folder) / "output.txt")
   >>> print(aquifer(T=4e-4, S=3e-4).round(2))
   [0.24 0.53 0.83 1.09 1.35 1.64 1.88]

``check=True`` stops the study when the program fails, and ``timeout`` when it never ends. For
your program, replace the command, and the lines that write and read the files.

Learning and use
----------------

.. code-block:: pycon

   >>> fast = wx.Surrogate(
   ...     {"T": (1e-4, 2e-3), "S": (5e-5, 2e-3)},
   ...     n_simulations=40,
   ...     random_state=0,
   ... ).fit(aquifer)
   >>> fast.error_ < 0.03
   True
   >>> rng = np.random.default_rng(0)
   >>> measured = aquifer(T=4e-4, S=3e-4)
   >>> measured = measured * np.exp(rng.normal(0, 0.02, 7))
   >>> found = fast.match(measured, error=0.02, n_new=20)
   >>> truth = np.array([4e-4, 3e-4])
   >>> bool(((found["low"] < truth) & (found["high"] > truth)).all())
   True

The two ranges are wide, so the copy learns them as logarithms by itself.

For a real pumping test, :class:`~watex.PumpingTest` is simpler. This page is for a program
that WATex does not have, such as a flow model in 3D.

Time of a study
---------------

Count the runs before you start. ``fit`` needs ``n_simulations``, and ``match`` at most
``max_rounds`` times ``n_new``. For a program of 2 minutes, 100 first simulations and 5 rounds
of 20 on 4 processors:

.. code-block:: pycon

   >>> runs = 100 + 5 * 20
   >>> hours = runs * 2 / 60 / 4
   >>> print(f"{runs} runs, {hours:.1f} hours at most")
   200 runs, 1.7 hours at most

``fit`` is needed once only: the same copy can then explain many measurements, if the
electrodes or the times of the measurement stay the same.

Saving the copy
---------------

``simulations_`` and ``results_`` hold every run of ``fit``. Save them as soon as it ends:

.. code-block:: pycon

   >>> file = Path(home.name) / "runs.csv"
   >>> runs = fast.simulations_.join(
   ...     pd.DataFrame(fast.results_).add_prefix("result_")
   ... )
   >>> runs.to_csv(file, index=False)
   >>> runs.shape
   (40, 9)

To keep the whole copy, put your function in a module, such as ``my_program.py``, and use
``joblib.dump(fast, "copy.joblib")``. ``joblib.load`` opens it again if this module is
beside it. Open only files that you made yourself.

.. code-block:: pycon

   >>> home.cleanup()

.. seealso::

   :ref:`guide-surrogate`, and :ref:`guide-pumping` for the pumping tests.
