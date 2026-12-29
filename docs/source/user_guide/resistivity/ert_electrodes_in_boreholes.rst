.. _guide-ert-electrodes-in-boreholes:

ERT: Put electrodes in boreholes
================================

A line on the ground sees less and less with the depth. Electrodes in two boreholes are close to the deep ground, so the section stays clear between them:

.. code-block:: python

   line = wx.read_ert("boreholes.xlsx")
   ert = wx.ERT(error="auto").fit(line)
   ert.plot()

.. figure:: /images/user_guide/ert_electrodes_in_boreholes.png
   :alt: Two sections. The line on the ground stops at 7.5 m. With two boreholes, the wet zone from 12 to 16 m appears at its place.
   :align: center
   :width: 100%

   Simulated line, with 4 m of soil at 120 ohm.m over a rock of 600 ohm.m. The dashed box is a wet zone of 40 ohm.m, from 12 to 16 m deep. Top: 51 electrodes on the
   ground, the section stops at 7.5 m. Bottom: 26 electrodes on the ground and 40 in two boreholes.

The zone is at the right place, but it comes out at 140 ohm.m and not 40. The section finds **where** a small zone is better than **how much** it conducts.

Prepare the measurements
------------------------

:func:`~watex.make_borehole_survey` takes the depths of the electrodes of each borehole, and the places of those on the ground:

.. code-block:: pycon

   >>> import watex as wx
   >>> depths = range(1, 11)
   >>> plan = wx.make_borehole_survey({0: depths, 6: depths}, stations=range(-4, 11, 2))
   >>> plan
   ElectricalSurvey(148 measurements, 28 electrodes from -4 to 10 m)
   >>> plan.arrays
   {'borehole': 133, 'dipole-dipole': 15}

Simulate your own ground before you go, to see if two boreholes are enough:

.. code-block:: pycon

   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(300)
   >>> rho[mesh.box(x=(1, 5), depth=(5, 8))] = 30
   >>> line = wx.Ground2D(mesh, rho).simulate(plan, noise=0.02, random_state=0)
   >>> ert = wx.ERT(error="auto").fit(line)
   >>> table = ert.section_
   >>> lowest = table.loc[table["resistivity"].idxmin()]
   >>> print(f"most conductive at {lowest['x']:.0f} m, {lowest['depth']:.0f} m deep")
   most conductive at 3 m, 6 m deep

Read your file
--------------

In a table, give the depth of each electrode under the ground (m), beside its distance along the line. An empty depth is an electrode on the ground:

.. code-block:: pycon

   >>> import pandas as pd
   >>> field = pd.DataFrame(
   ...     {
   ...         "a": [0, 0, 0],
   ...         "b": [6, 6, 6],
   ...         "m": [0, 0, 2],
   ...         "n": [6, 6, 4],
   ...         "a_depth": [2, 2, 3],
   ...         "b_depth": [2, 2, 3],
   ...         "m_depth": [3, 4, 0],
   ...         "n_depth": [3, 4, 0],
   ...         "resistance": [9.1, 5.2, 0.4],
   ...     }
   ... )
   >>> read = wx.read_ert(field)
   >>> read.electrodes
   x  elevation  depth
   0  0.0       -2.0    2.0
   1  0.0       -3.0    3.0
   2  0.0       -4.0    4.0
   3  2.0        0.0    0.0
   4  4.0        0.0    0.0
   5  6.0       -2.0    2.0
   6  6.0       -3.0    3.0
   7  6.0       -4.0    4.0

WATex also reads:

- the files of **Res2dinv** for boreholes: arrays 12 (resistivity) and 13 (resistance), with several boreholes, inclined ones, IP and dates;
- the files of **pyGIMLi and BERT**, when several electrodes have the same ``x``.

Give the topography as for any line. The depths are then counted from the ground. On slopes of 10 to 25 degrees, the voltages over a uniform ground were within 1.5
percent of the exact ones. This needs a finer calculation once, at the start: with two boreholes and 40 electrodes on hills, the whole section took 2 minutes.

Know the limits
---------------

- **The boreholes must be close.** Keep the distance between them under their depth. Farther, the middle is guessed.
- **No metal casing.** The current follows the metal, and the section is false. A plastic casing needs holes at the electrodes.
- **The hole is not counted.** Its water conducts, and with a wide hole and salt water, false zones appear along the electrodes.
- **One borehole alone is refused.** The section would not know the left from the right. Add electrodes on the ground.
- **Two sides, one section.** The boreholes and the line are in one vertical plane, and the ground is the same before and behind it.
- **Check the bad electrodes with reciprocals.** The steps that compare neighbours do not work here. Leave out an electrode with its distance and its depth:
  ``work.apply("bad_electrodes", places="10:3")``.
- SimPEG refuses these lines. pyGIMLi calculates them. For three boreholes or more that are not on one line, use :class:`~watex.ERT3D`: see :ref:`guide-volume-boreholes`.

Compare on real boreholes
-------------------------

The authors of pyGIMLi share a line of nine boreholes, 0.5 m apart, with 16 electrodes each and 1256 measurements:

.. figure:: /images/user_guide/ert_real_boreholes.png
   :alt: Section between nine boreholes, 1.6 m deep, with a resistive layer at the top left.
   :align: center
   :width: 100%

   Real measurements between nine boreholes. The dots are the electrodes. The small spots along them come from the hole and the contacts, or from errors: do not read them as layers.

The misfit is 3.2 percent, for an error of 3 percent in the file. pyGIMLi, with the same measurements, gives a close section: the correlation is 0.93, and the resistivities
usually differ by 12 percent. We do not know the true ground there, so this shows that two programs agree, not more.

How it was tested
-----------------

Over two flat layers, the response has an exact solution. With electrodes in both layers, the usual difference was under 0.3 percent, and the largest 2 percent, without the
measurements whose voltage is nearly 0. For the section of the real boreholes, pyGIMLi calculated the same values within 0.2 percent for most measurements.

.. seealso::

   The data of the boreholes: ``crosshole2d.dat`` in the `example data of pyGIMLi <https://github.com/gimli-org/example-data>`__, CC BY 4.0.

.. code-dropdown:: /../scripts/check_real_crosshole.py
   :language: python
   :title: View the script of the real boreholes

.. code-dropdown:: /../scripts/generate_user_guide_ert_electrodes_in_boreholes.py
   :language: python
   :title: View the script of the figure on this page
