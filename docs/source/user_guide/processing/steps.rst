.. _guide-processing-steps:

Edit the data step by step
==========================

The inversion believes the data. A bad electrode or a wrong reading becomes a false body in the ground, so the
data are checked and corrected first. :class:`~watex.DataProcessor` does it in steps. Each step says what it
changed, and can be taken back. The file never changes.

Read the data and see the steps
-------------------------------

The processor takes what the methods take: a table, a file, or a line that was read before. ``available`` lists the
steps for this kind of data.

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=20)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> ground = wx.Ground2D(mesh, 100)
   >>> line = ground.simulate(plan, random_state=0)
   >>> work = wx.DataProcessor().fit(line)
   >>> "geometry" in work.available().index
   True

Apply, undo and redo
--------------------

``apply`` does a step. A rejected measurement stays in the table, but the inversion does not see it.

.. code-block:: pycon

   >>> work = work.apply("geometry", most=2000)
   >>> work.n_data_, work.n_rejected_
   (117, 50)
   >>> work = work.undo()
   >>> work.n_rejected_
   0
   >>> work = work.redo()

``preview`` shows what a step would give without doing it, and ``reset`` returns to the data of the file.

Change values by hand
---------------------

Three steps change chosen rows: ``reject``, ``restore`` and ``write``. The rows have the numbers of ``table_``, from 0.

.. code-block:: pycon

   >>> work = work.apply("reject", rows=[4, 5])
   >>> work = work.apply("write", rows=3, value=104.0)
   >>> work.history_["note"].tolist()[1]
   '2 measurement(s) rejected by hand.'

When the resistivity changes, the resistance follows, so both always agree.

Compare and invert
------------------

``plot`` draws the data before and after. ``data_`` goes to the method.

.. code-block:: pycon

   >>> axes = work.plot()
   >>> work.data_
   ElectricalSurvey(115 measurements, 20 electrodes from 0 to 95 m)
   >>> model = wx.ERT().fit(work.data_)  # doctest: +SKIP

Same steps on another line
--------------------------

``recipe`` gives the steps with their options. Changes by hand are left out, because they have row numbers, which
mean something else on another line.

.. code-block:: pycon

   >>> work.recipe()
   [('geometry', {'most': 2000})]
   >>> other = wx.DataProcessor(work.recipe()).fit(line)
   >>> other.n_data_
   117
