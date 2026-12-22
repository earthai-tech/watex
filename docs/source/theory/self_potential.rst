.. _theory-self-potential:

Self-potential of moving water
==============================

The surface of most minerals holds a thin layer of positive charges in the water
beside it. Water that moves takes a part of them along. This is a small electric
current, and the ground has to close the circuit: the return current makes the
voltages that are measured on the surface.

Sources and potential
---------------------

Where the flow is steady and the rock uniform, the current that comes in goes out
and nothing is seen. A potential appears only where the current of the water begins
or ends. With :math:`s` the current that starts in each cubic metre (A/m³):

.. math::
   :label: eq-sp-source

   - \nabla \cdot \left( \sigma \, \nabla \phi \right) = s

This is the equation of :ref:`ERT <theory-inversion>`, with unknown sources instead
of electrodes. So the same section solves it, and the resistivity must be known. A
conductive layer above a source hides most of its potential.

:class:`~watex.SPSection` looks for the sources :math:`s` that explain the profile.
A shallow source always explains a profile more easily than a deep one, so the
calculation gives more freedom to the deep ones to compensate. The balance was set
on simulated sources: with 2 mV of noise, positions come out within a few metres
and depths between half and one and a half times the true one.

With fresh water of usual acidity, the source is positive where the water arrives:
a spring, or a borehole. Metal that rusts also makes a source, often stronger, and
the equation cannot tell them apart.

Simple bodies
-------------

Without a resistivity section, a compact source is a good first model. For a body
at the position :math:`x_0` and the depth :math:`z`, polarized with an angle
:math:`\theta`:

.. math::
   :label: eq-sp-body

   \phi(x) = p \,
   \frac{(x - x_0)/z \, \cos\theta + \sin\theta}
        {\left[ \left((x - x_0)/z\right)^2 + 1 \right]^q}

:math:`q` is the shape: 1.5 for a sphere, 1 for a horizontal cylinder and 0.5 for a
vertical one. :math:`p` is the strength (mV). Half of the width of the curve gives
the depth, but the factor between them depends on :math:`q`. One profile therefore
gives several pairs of a shape and a depth. A horizontal cylinder at 11 m looks like
a sphere at 15 m, and a few percent of noise hides the difference.

:class:`~watex.SelfPotential` tries all the shapes and keeps the simplest answer:
another source is added only if the data become much better for it. Read
``alternatives_`` before you write a depth in a report, and use what you know of the
place to choose the shape.
