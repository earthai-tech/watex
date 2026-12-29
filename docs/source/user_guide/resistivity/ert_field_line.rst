.. _guide-ert-field:

ERT: Preparation of a field file
================================

A section is as good as its measurements. Three problems of the field make structures
that do not exist: columns that are read wrongly, a hill that is forgotten, and an
electrode with a bad contact. This page takes them one after the other.

File formats
------------

:func:`~watex.read_ert` accepts these files, and ``ERT().fit`` calls it for you:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - File
     - What it must contain
   * - Res2dinv, ``.dat``
     - The usual arrays or the general format, with the topography, the IP and the other
       parts of :ref:`guide-ert-res2dinv-file`
   * - WDA resistivity meter, ``.WDA``
     - A Wenner line
   * - pyGIMLi and BERT, ``.data`` or ``.ohm``
     - A resistance, or a resistivity
   * - CSV or Excel table
     - The positions of A, B, M and N in metres, and the resistance or the apparent
       resistivity

A table can have any names if you say what they mean. For this page, the line is
simulated: a uniform rock of 300 ohm.m under 3 m of soil at 100 ohm.m, on a hill 12 m
high.

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> x = np.arange(0, 156, 5)
   >>> hill = pd.DataFrame(
   ...     {"x": x, "elevation": 100 + 12 * np.exp(-(((x - 75) / 22) ** 2))}
   ... )
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=32)
   >>> plan = wx.ElectricalSurvey(plan.to_frame(), topography=hill)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(300)
   >>> rho[mesh.box(depth=(0, 3))] = 100
   >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
   >>> field = line.to_frame()[["a", "b", "m", "n", "resistance"]]
   >>> field.columns = ["C1", "C2", "P1", "P2", "R"]
   >>> names = {"C1": "a", "C2": "b", "P1": "m", "P2": "n", "R": "resistance"}
   >>> wx.read_ert(field, columns=names)
   ElectricalSurvey(378 measurements, 32 electrodes from 0 to 155 m)

Give the resistance when you have it. The apparent resistivity of the instrument was
calculated with a :term:`geometric factor` for the distances that somebody typed, and
WATex cannot see if they were wrong.

.. _guide-ert-res2dinv-file:

Parts of a Res2dinv file
------------------------

After its measurements, a Res2dinv file can say what is known of the ground. WATex reads
these parts, and ``ERT().fit`` uses them:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Part of the file
     - What WATex does with it
   * - Fixed regions, rectangles or triangles
     - The section stays near their resistivity. A large weight in the file gives a small
       ``error`` of the :class:`~watex.KnownZone`
   * - "Sharp layers present"
     - Nothing is smoothed across these limits, as with ``borders`` of
       :class:`~watex.SectionSettings`
   * - Floating electrodes
     - The water keeps its resistivity down to the bottom, and the ground begins there
   * - Electrodes on the bottom of the water
     - The calculation counts the water: see :ref:`guide-ert-water`
   * - Topography
     - With the number 2, all the distances follow the slope. With 1, only those of the
       electrodes do. Both become horizontal
   * - Global coordinates
     - They are in ``survey.coordinates``
   * - Remote electrodes B and N
     - The apparent resistivity is corrected for their places. The section is then
       calculated as if they were infinitely far
   * - "Time sequence data"
     - :class:`~watex.TimeLapse` takes the file, and :func:`~watex.read_ert_dates` gives
       one survey for each date
   * - IP as a percent frequency effect
     - It becomes a chargeability in mV/V

This line has a borehole at 25 m, where the rock was measured from 6 to 9 m deep:

.. code-block:: pycon

   >>> from pathlib import Path
   >>> from tempfile import mkdtemp
   >>> plan = wx.make_survey("wenner", n_electrodes=24, spacing=2, dipoles=range(1, 8))
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(1000)
   >>> rho[mesh.box(depth=(0, 4))] = 100
   >>> line = wx.Ground2D(mesh, rho).simulate(plan, noise=0.01, random_state=0)
   >>> table = line.to_frame()
   >>> table["spacing"] = table["m"] - table["a"]
   >>> values = table[["a", "spacing", "resistivity"]].to_string(header=False, index=False)
   >>> start = ["Village line", "2", "1", str(len(line)), "0", "0"]
   >>> region = ["0", "1", "R", "22,6", "28,9", "1000", "5", "0", "0"]
   >>> file = Path(mkdtemp()) / "village.dat"
   >>> _ = file.write_text("\n".join([*start, values, *region]))
   >>> survey = wx.read_ert(file)
   >>> survey.known["zones"]
   [{'x': (22.0, 28.0), 'depth': (6.0, 9.0), 'resistivity': 1000.0, 'error': 0.1}]
   >>> def rock(ert):
   ...     table = ert.section_
   ...     part = table["x"].between(18, 32) & table["depth"].between(6, 9)
   ...     return round(table[part]["resistivity"].median(), -1)
   >>> known, usual = wx.ERT().fit(survey), wx.ERT().fit(line)
   >>> print(f"with the borehole {rock(known):.0f}, without it {rock(usual):.0f} ohm.m")
   with the borehole 730, without it 500 ohm.m

The true rock has 1000 ohm.m. To see the section without what the file says, write
``survey.known = {}`` before the fit.

.. warning::

   Files with electrodes in boreholes (arrays 12 and 13) are read too. See :ref:`guide-ert-electrodes-in-boreholes`.

Effect of the topography
------------------------

A hill changes the way of the current. If the calculation supposes a flat ground, this
effect becomes a false structure. Compare the rock under the slopes and
under the top, first without and then with the elevations:

.. code-block:: pycon

   >>> def rock(ert, left, right):
   ...     table = ert.section_
   ...     part = table["x"].between(left, right)
   ...     part &= table["depth"].between(6, 12)
   ...     return round(table[part]["resistivity"].median(), -1)
   >>> for name, topography in {"flat": None, "hill": hill}.items():
   ...     ert = wx.ERT().fit(field, columns=names, topography=topography)
   ...     slope, top = rock(ert, 30, 50), rock(ert, 65, 85)
   ...     misfit = f"misfit {ert.misfit_:.1f} %"
   ...     print(f"{name}: slope {slope:.0f}, top {top:.0f} ohm.m, {misfit}")
   flat: slope 300, top 450 ohm.m, misfit 3.0 %
   hill: slope 290, top 310 ohm.m, misfit 3.0 %

.. figure:: /images/user_guide/ert_with_and_without_topography.png
   :alt: Two sections of the same line, without and with the hill.
   :align: center
   :width: 95%

   The same measurements. Top: a flat ground is supposed. A resistive block and, below it, a
   conductive one appear under the top of the hill. Bottom: with the elevations, both are
   gone.

The upper block is one and a half times as resistive as the rock, and somebody could
drill into the lower one. The misfit says nothing: 3 percent in both cases. The elevations are a table with ``x`` and
``elevation``, measured at the electrodes. Take them when the slope is more than about 10
degrees, or when the ground has a clear top or a valley.

Detection of a bad electrode
----------------------------

Now take a flat line, the fracture zone of :ref:`guide-ert`, and spoil one electrode: at
60 m, a dry contact multiplies the resistances by 1.5 to 4.

.. code-block:: pycon

   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=32)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(600)
   >>> rho[mesh.box(depth=(0, 4))] = 120
   >>> rho[mesh.box(x=(70, 85), depth=(4, 40))] = 60
   >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
   >>> field = line.to_frame()[["a", "b", "m", "n", "resistance"]]
   >>> bad = (field[["a", "b", "m", "n"]] == 60).any(axis=1)
   >>> spoiled = np.random.default_rng(1).uniform(1.5, 4, bad.sum())
   >>> field.loc[bad, "resistance"] *= spoiled
   >>> ert = wx.ERT().fit(field)
   >>> print(ert.summary())
   Electrical resistivity tomography
     misfit      5.936 %
     abs_error   13.33 %
     n_data      378
     n_doubtful  64
     n_iter      9
     (note: 17% of the measurements do not fit the others. Look at them with plot('misfit').)

Two signs show the problem. ``n_doubtful`` is high, and ``abs_error``, which counts all the
measurements equally, is far above the misfit. ``plot("misfit")`` shows where: the bad
measurements draw two diagonals that meet at the electrode. The weights give its name:

.. code-block:: pycon

   >>> survey = ert.survey_
   >>> electrodes = survey.data[["a", "b", "m", "n"]]
   >>> weight = {
   ...     position: ert.weight_[(electrodes == number).any(axis=1)].mean()
   ...     for number, position in survey.electrodes["x"].items()
   ... }
   >>> pd.Series(weight).sort_values().head(3).round(1)
   60.0    0.3
   55.0    0.6
   65.0    0.6
   dtype: float64

The electrode at 60 m has by far the lowest weight. Its neighbors are lower than the rest
only because they share measurements with it. Leave out this electrode, and fit
again:

.. code-block:: pycon

   >>> number = survey.electrodes.index[survey.electrodes["x"] == 60][0]
   >>> good = ~(electrodes == number).any(axis=1)
   >>> clean = wx.ERT().fit(survey.select(good))
   >>> clean.n_data_, clean.n_doubtful_, round(clean.abs_error_, 1)
   (319, 0, 2.4)

.. figure:: /images/user_guide/ert_bad_electrode.png
   :alt: The misfit of each measurement, and the sections before and after the cleaning.
   :align: center
   :width: 95%

   Top: the misfit points to the electrode at 60 m. Middle: the section with
   ``robust=False``, which believes every measurement. Bottom: the section without this
   electrode.

``robust=True``, the default, already protects the section: it gives the bad measurements
less weight. With ``robust=False`` they draw a resistive column
that reaches the surface at 60 m. Remove an
electrode when you know which one is bad, and let ``robust`` take care of the isolated
errors.

.. warning::

   Do not remove measurements only to lower the misfit. If the doubtful ones do not share
   an electrode and are together at one depth, they may be the target, or a sign that the
   ground changes across the line.

With a clean line, :ref:`guide-ert-settings` says which options to change.

.. code-dropdown:: /../scripts/generate_user_guide_ert_field_line.py
   :language: python
   :title: View the script of the figures on this page
