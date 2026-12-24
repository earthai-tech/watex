.. _guide-processing-lines:

Lines of resistivity and IP
===========================

The voltage is small when the electrodes are far apart. The geometric factor is then large, and so is the noise.

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=20)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> line = wx.Ground2D(mesh, 100).simulate(plan, random_state=0)
   >>> work = wx.DataProcessor().fit(line)
   >>> work.apply("geometry", most=2000).n_rejected_
   50
