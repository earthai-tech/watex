.. _guide-ip:

Separate clay from salt water
=============================

A low resistivity is good news only if it comes from water. Clay is as
conductive as many aquifers and gives nothing to a borehole, and salt water is
of no use. The three can have the same resistivity, so the resistivity alone
cannot separate them.

Induced polarization (:term:`IP`) measures one more property. Clay stores
electric charges for a short time and gives them back when the current stops:
this is its :term:`chargeability`. Clean sand, with fresh or salt water, stores
little. The example has two bodies of 30 ohm.m in a ground of 200 ohm.m. The
left one is clay, with 60 mV/V, and the right one is salt water, with the same
5 mV/V as the ground:

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey(
   ...     "dipole_dipole", n_electrodes=32, spacing=5
   ... )
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> clay = mesh.box(x=(35, 60), depth=(3, 14))
   >>> salt = mesh.box(x=(95, 120), depth=(3, 14))
   >>> rho, m = mesh.fill(200), mesh.fill(5)
   >>> rho[clay | salt] = 30
   >>> m[clay] = 60
   >>> ground = wx.Ground2D(mesh, rho, chargeability=m)
   >>> line = ground.simulate(plan, random_state=0)
   >>> ip = wx.IP().fit(line)
   >>> print(ip.summary())
   Induced polarization
     misfit         3.071 %
     abs_error      3.615 %
     ip_misfit      0.5396
     n_data         378
     n_doubtful     20
     n_ip_doubtful  14
     n_iter         8

:class:`~watex.IP` finds the resistivity first, then the polarization that
explains the second set of data. A field file needs only one more column than for
ERT, the chargeability (mV/V) or the phase (mrad). :ref:`guide-ip-field` explains
the units and the noise.

.. figure:: /images/user_guide/ip_clay_salt_water.png
   :alt: Two equal conductive bodies, of which only the left one is polarized.
   :align: center
   :width: 95%

   Resistivity, chargeability, and chargeability divided by the resistivity. The
   two bodies look the same in the first view. Only the clay appears in the
   second one.

The last view, the :term:`normalized chargeability`, answers another question.
The chargeability depends on the resistivity as well as on the grains. Divided by
the resistivity, it follows the surface of the grains, and so the amount of
clay. :ref:`guide-ip-clay` shows why this matters. The table gives the numbers:

.. code-block:: pycon

   >>> section = ip.section_
   >>> deep = section["depth"].between(3, 14)
   >>> columns = ["resistivity", "chargeability", "normalized"]
   >>> for name, x in {"clay": (35, 60), "salt": (95, 120)}.items():
   ...     body = section[deep & section["x"].between(*x)]
   ...     print(name, body[columns].median().round(2).tolist())
   clay [40.57, 46.06, 1.16]
   salt [42.11, 5.02, 0.12]

The two resistivities are equal, near 41 ohm.m instead of 30 because the limits
are gradual. The chargeabilities differ by a factor of 9. The clay has 46 mV/V
in the middle of the values instead of 60, for the same reason.

.. note::

   ``ip.plot("all")`` draws the measured and calculated values with the
   sections. The resistivity views keep the names that they have in
   :ref:`ERT <guide-ert>`, and the measured resistivity is
   ``"measured_resistivity"``.

``ip.explore()`` gives intervals for both, as for :ref:`ERT <guide-ert-explore>`. Ask
for the polarization with ``ip.zone(..., value="chargeability")``, and draw it with
``ip.plot(["ip_low", "ip_high"])``. Its intervals leave out the error of the
resistivity, so they are a little too narrow.

.. warning::

   Metal polarizes too: pipes, fences and sulphide ore give strong values that
   are not clay. The signal is small, so good contacts matter more than for the
   resistivity. When many measurements are doubtful, look at
   ``ip.plot("ip_misfit")`` before the section.

Go further
----------

.. toctree::
   :maxdepth: 1

   ip_field_data
   ip_clay_or_rock

.. code-dropdown:: /../scripts/generate_user_guide_ip.py
   :language: python
   :title: View the script of the figure on this page
