.. _theory-resistivity:

Resistivity on a line and with the depth
========================================

The resistivity of a rock follows its water much more than its minerals. Dry
granite is almost an insulator. The same granite, fractured and full of water, is
a hundred times more conductive. All the electrical methods of WATex rest on this
contrast.

Apparent resistivity
--------------------

A current :math:`I` enters the ground through the electrode A and leaves through
B. Two other electrodes, M and N, measure a voltage :math:`\Delta V`. In a uniform
ground, the potential falls as the inverse of the distance to each electrode, so
the resistivity comes directly from the measurement:

.. math::
   :label: eq-geometric-factor

   \rho_a = K \, \frac{\Delta V}{I},
   \qquad
   K = \frac{2 \pi}{\dfrac{1}{AM} - \dfrac{1}{BM} - \dfrac{1}{AN} + \dfrac{1}{BN}}

:math:`AM` is the distance between A and M, and so on. The :term:`geometric
factor` :math:`K` depends only on the places of the electrodes. The real ground is
not uniform. The formula still gives a number, the :term:`apparent resistivity`
:math:`\rho_a`: the resistivity of the uniform ground that would give the same
voltage. It is a mean over the ground that the current crosses, and every method
below is a way to read this mean.

.. _theory-anomaly:

The anomaly of a profile
------------------------

On a profile, the electrodes keep their distances and move together. The mean
always covers about the same depth, so a low of :math:`\rho_a` marks a more
conductive place. :class:`~watex.ResistivityProfiling` goes from the lowest station
up to the shoulder on each side: the first peak that reaches the median of the
line. Dips smaller than 10 percent of the depth of the anomaly are taken as noise.

A fracture zone that is simple and symmetrical is a better sign than half a low
beside a contact. The :term:`pseudo-fracturing index` measures this. Take the lower
of the two shoulders and draw a horizontal line to the other side of the low. The
part of the anomaly under this line has a width :math:`P_a^*` and a depth
:math:`M_a^*`, and the whole anomaly has a width :math:`P_a` (``power_``) and a
depth :math:`M_a` (``magnitude_``):

.. math::
   :label: eq-sfi

   \mathrm{sfi} =
   \sqrt{\left(\frac{P_a^*}{P_a}\right)^2 + \left(\frac{M_a^*}{M_a}\right)^2}

It is :math:`\sqrt 2` when both shoulders are equal, and falls to 0 when the lowest
station is at the edge. Kouadio et al. (2022) introduced the index. WATex 2.0
measures the two parts with straight segments between the stations, which makes
the value less sensitive to noise than in version 0.3.

.. _theory-layers:

The curve of a sounding
-----------------------

In a sounding, the center stays and the distance AB grows. Suppose that the ground
is made of flat, uniform layers, with resistivities :math:`\rho_i` and thicknesses
:math:`h_i`. The potential then has an exact form. Its main piece, the resistivity
transform :math:`T(\lambda)`, starts from the last layer, where it is
:math:`\rho_n`, and goes up:

.. math::
   :label: eq-transform

   T_i(\lambda) =
   \frac{T_{i+1}(\lambda) + \rho_i \tanh(\lambda h_i)}
        {1 + T_{i+1}(\lambda) \tanh(\lambda h_i) / \rho_i}

:math:`\lambda` has the unit of an inverse length: small values see deep. For a
Schlumberger array with a very short MN, the apparent resistivity at the half
distance :math:`s = AB/2` is an integral of this transform (Koefoed, 1970):

.. math::
   :label: eq-schlumberger

   \rho_a(s) = s^2 \int_0^\infty T_1(\lambda) \, J_1(\lambda s) \,
   \lambda \, d\lambda

with :math:`J_1` the Bessel function of order one. MN is never very short in the
field, so WATex calculates the potential at M and at N separately. You can call the
calculation yourself:

.. code-block:: pycon

   >>> from watex.forward import LayeredEarth
   >>> ground = LayeredEarth(resistivity=[100, 20, 500], thickness=[2, 15])
   >>> ground.response([1, 10, 100]).round(1)
   array([ 98.2,  25.5, 105.7])

At 1 m, the curve shows the first layer. At 10 m it comes near the second one
without reaching it. At 100 m it is still far from 500 ohm.m. An apparent
resistivity is never the resistivity of a layer, and AB/2 is never a depth.

Very different layers can give the same curve. If a conductive layer is thin
between two resistive ones, only its thickness divided by its resistivity counts:
twice as thick and twice as resistive changes nothing. This is the
:term:`equivalence`, and no computer removes it. It is the reason for the 95
percent intervals of :class:`~watex.VerticalSounding`.

.. _theory-ohmic-area:

The ohmic area
--------------

Over an insulating basement, all the current stays in the layers above. When AB
grows, it crosses the same layers on a longer way, and :math:`\rho_a` grows in
proportion to :math:`s`. On logarithmic axes this is a line at 45 degrees, and no
layered ground can rise faster. Fractures with water let a part of the current
into the basement, so the curve falls below the line.

Let the line start at the point of the curve where the fractured rock is expected,
:math:`s_0` (``search_depth``). The :term:`ohmic area` is what separates them:

.. math::
   :label: eq-ohmic-area

   A = \int_{s_0}^{s_{\max}} \max\!\left(b(s) - \rho_a(s),\, 0\right) ds,
   \qquad b(s) = \rho_a(s_0) \, \frac{s}{s_0}

.. figure:: /images/theory/sounding_ohmic_area.png
   :alt: Two sounding curves. The one with a fractured layer stays lower.
   :align: center
   :width: 90%

   Two grounds that differ by one layer of fractured rock between 20 and 45 m. The
   dashed line starts at 20 m.

The fresh rock stays close to the line, and the fractured rock leaves a large
area. The area also grows with the resistivity of the ground, which says nothing
about fractures. ``ohmic_ratio_`` divides it by the area under the line and removes
this effect. In simulations with 3 percent of noise and a search from 20 m, the
ratio put a fractured ground above a fresh one 84 times out of 100, and the area
67 times.

Both depend on the largest AB/2, so compare soundings with the same distances. They
come from simulated grounds, and still have to be compared with boreholes.

.. code-dropdown:: /../scripts/generate_theory_resistivity.py
   :language: python
   :title: View the script of the figure on this page
