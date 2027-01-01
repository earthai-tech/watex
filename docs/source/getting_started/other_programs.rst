.. _guide-exchange:

Exchange with pyGIMLi, SimPEG, RES2DINV and RES3DINV
====================================================

A line that WATex holds can go to another program, and what the other program holds can come to WATex. Two ways exist:

- **An object**, for pyGIMLi and SimPEG, which are Python packages. Nothing is written on the disk.
- **A file**, for all the programs, also those that are not in Python.

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Program
     - Send
     - Read
   * - pyGIMLi, BERT
     - :func:`~watex.to_pygimli`, or a ``.ohm`` file
     - :func:`~watex.from_pygimli`, or a ``.ohm`` or ``.data`` file
   * - SimPEG, UBC-GIF
     - :func:`~watex.to_simpeg`, or a ``.obs`` file
     - :func:`~watex.from_simpeg`, or a ``.obs`` file
   * - RES2DINV
     - a ``.dat`` file
     - a ``.dat`` file
   * - RES3DINV
     - a ``.dat`` file, from a site
     - a ``.dat`` file, with :func:`~watex.read_ert3d`

:func:`~watex.write_ert` writes all these files, and :func:`~watex.read_ert` reads them.

pyGIMLi and SimPEG are optional:

.. code-block:: bash

   pip install "watex[pygimli,simpeg]"

This page is about measurements and models. For the results that go to a mine or to an engineer, such as sections, blocks, ore and
boreholes, see :ref:`guide-mining`. WATex also :ref:`opens the files of these programs <guide-read-mining>`.

A line to try
-------------

This line is simulated over a hill. Its rock has 500 ohm.m, with a conductive zone of 60 ohm.m from 45 to 60 m:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=20, spacing=5)
   >>> x = np.linspace(0, 95, 20)
   >>> hill = pd.DataFrame({"x": x, "elevation": 60 + 5 * np.sin(x / 25)})
   >>> plan = plan.with_topography(hill)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(500)
   >>> rho[mesh.box(x=(45, 60))] = 60
   >>> rho[mesh.box(depth=(0, 3))] = 150
   >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)

With your own line, write ``line = wx.read_ert("line.dat")`` instead.

Files for the other programs
----------------------------

The end of the name chooses the format:

.. code-block:: python

   wx.write_ert(line, "line.dat")  # RES2DINV
   wx.write_ert(line, "line.ohm")  # pyGIMLi and BERT
   wx.write_ert(line, "line.obs")  # SimPEG and UBC-GIF
   wx.write_ert(line, "line.csv")  # a table

A :class:`~watex.SiteSurvey` is written in the same way, and its ``.dat`` file is for RES3DINV. In a terminal,
:ref:`watex convert <cli-convert>` does it without Python:

.. code-block:: bash

   watex convert line.dat line.ohm

.. list-table:: What each file holds
   :header-rows: 1
   :widths: 36 16 16 16 16

   * - Part of the survey
     - ``.dat``
     - ``.ohm``
     - ``.obs``
     - ``.csv``
   * - Electrodes and resistances
     - yes
     - yes
     - yes
     - yes
   * - Elevation of the electrodes
     - yes
     - yes
     - yes
     - sites only
   * - Ground between the electrodes
     - yes
     - yes
     - no
     - no
   * - Errors of the measurements
     - yes
     - yes
     - yes
     - yes
   * - Chargeability or phase
     - yes
     - yes
     - no
     - yes
   * - Boreholes
     - yes
     - yes
     - yes
     - yes
   * - Water, known zones and limits
     - yes
     - no
     - no
     - no

When a file can not hold water, zones or a polarization that your survey has, a warning says so.

pyGIMLi
-------

:func:`~watex.to_pygimli` gives the container that ``ERTManager`` takes:

.. code-block:: pycon

   >>> from pygimli.physics import ert
   >>> data = wx.to_pygimli(line)
   >>> manager = ert.ERTManager(data)
   >>> model = manager.invert(verbose=False)

The result comes back as a :class:`~watex.Ground2D`. ``like`` gives the cells, here those of ``line``:

.. code-block:: pycon

   >>> ground = wx.from_pygimli(manager, like=line)
   >>> zone = ground.mesh.box(x=(47, 58), depth=(5, 12))
   >>> bool(40 < np.median(ground.resistivity[zone]) < 80)
   True

A container of pyGIMLi works everywhere, because :func:`~watex.read_ert` accepts it too:

.. code-block:: pycon

   >>> found = wx.ERT().fit(data)
   >>> found.survey_
   ElectricalSurvey(167 measurements, 20 electrodes from 0 to 95 m)

And the section of WATex becomes a mesh of pyGIMLi, with the ``resistivity`` of each cell:

.. code-block:: pycon

   >>> grid = wx.to_pygimli(found)
   >>> "resistivity" in grid.dataKeys()
   True

SimPEG
------

:func:`~watex.to_simpeg` gives a ``Data`` object, with its ``survey``, the voltages for a current of 1 A and their errors:

.. code-block:: pycon

   >>> data = wx.to_simpeg(line)
   >>> int(data.survey.nD)
   167
   >>> wx.from_simpeg(data)
   ElectricalSurvey(167 measurements, 20 electrodes from 0 to 95 m)

For a section, it gives a mesh and the resistivity of its cells. A simulation of SimPEG takes both:

.. code-block:: pycon

   >>> grid, rho = wx.to_simpeg(found)
   >>> back = wx.from_simpeg(grid, rho, like=line)
   >>> bool(back.resistivity.min() > 0)
   True

SimPEG often works with the logarithm of the resistivity. Give ``np.exp(model)`` to :func:`~watex.from_simpeg`, and the
cells under the ground with ``active`` if the model has only those.

SimPEG keeps the polarization in a second object. Ask for it with ``value="chargeability"``, and give it back with ``ip``:

.. code-block:: python

   volts = wx.to_simpeg(line)
   polar = wx.to_simpeg(line, value="chargeability")
   line = wx.from_simpeg(volts, ip=polar)

RES2DINV and RES3DINV
---------------------

These two programs have no Python object, so they only exchange files. The ``.dat`` file has the general format of their
manuals, which accepts any position of the electrodes.

.. important::

   pyGIMLi has its own reader of ``.dat`` files. It does not read the errors as RES2DINV writes them, and it does not put the
   electrodes on the hill. For pyGIMLi, write a ``.ohm`` file.

One line in three programs
--------------------------

Here each program made its own inversion of the line above, with its own mesh and its own smoothing. This is more than
:ref:`another solver <guide-solvers>`, which changes only the calculation of the voltages.

.. figure:: /images/user_guide/exchange_three_programs.png
   :alt: Three sections of the same line, inverted by WATex, pyGIMLi and SimPEG.
   :align: center
   :width: 85%

   The same measurements. Top: WATex. Middle and bottom: the results of pyGIMLi and SimPEG, read by WATex.

The three find the conductive zone at the same place, between 45 and 60 m. In the middle of the zone, whose true value is
60 ohm.m, pyGIMLi gives 48 and SimPEG 61. In the rock on the left, whose true value is 500 ohm.m, they give 468 and 551.

The details near the surface change from one program to the other. Do not read them as structures.

The result of another program is copied to the cells of WATex, so it loses some detail. Calculated again on these cells, the
sections of pyGIMLi and SimPEG explain the measurements within 8 and 9 percent, and that of WATex within 3 percent. Look at the misfit in
the program that made the inversion, not here.

Signs and units
---------------

WATex changes them for you:

.. list-table::
   :header-rows: 1
   :widths: 28 24 24 24

   * - Value
     - WATex
     - pyGIMLi
     - SimPEG
   * - Phase of a polarized ground
     - negative (mrad)
     - positive (mrad)
     - not used
   * - Chargeability
     - mV/V
     - mV/V, in the same place as the phase
     - V/V
   * - Error
     - part of the value
     - part of the value
     - volts

pyGIMLi does not say if ``ip`` is a phase or a chargeability. :func:`~watex.from_pygimli` takes it for a phase. Write
``ip="chargeability"`` if it is one. The files of WATex say it, so they are read without this option.

Limits
------

- The volumes of the other programs are not read. Send the site, and invert it with :class:`~watex.ERT3D`. The volume
  of WATex can go to pyGIMLi and to SimPEG.
- Electrodes beside the line, and metal casings, go only to a table or to RES3DINV.
- The files were read again by pyGIMLi and by SimPEG. Those for RES2DINV and RES3DINV follow their manuals and WATex reads
  them again, but the two programs themselves were not run.

Complete script for your data
-----------------------------

This script inverts your line in the three programs, draws the figure above, and writes the files:

.. code-block:: bash

   python study_exchange.py line.dat --programs pygimli simpeg

Without a file, it uses the line of this page.

.. code-dropdown:: /../scripts/study_exchange.py
   :language: python
   :title: View the script: study_exchange.py
