.. _guide-processing-spectra:

Spectra and recordings
======================

The coupling between the cables is strongest at the highest frequencies. The first correction is to leave them out.

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=16)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> ground = wx.SpectralGround2D(mesh, 100, 0.1, 1.0, 0.5)
   >>> line = ground.simulate(plan, [0.1, 1, 10], random_state=0)
   >>> work = wx.DataProcessor().fit(line)
   >>> work = work.apply("frequencies", high=5)
   >>> len(work.data_.frequency)
   2
