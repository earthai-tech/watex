.. _theory-validation:

What a score really measures
============================

A model that learned by heart gives perfect answers to the questions that it has
seen. A test needs new ones. In geology it is easy to believe that a question is new
when it is not, because two boreholes 200 m apart often share their rock, their
team and their year.

Tests that keep the distance
----------------------------

A usual cross-validation puts boreholes in groups at random. Almost every tested
borehole then has a known neighbour, and the score answers this question: how good is
the model between boreholes that exist? A new village is rarely between them.

:class:`~watex.SpatialBlockKFold` cuts the region in squares, and a square goes as a
whole to one side or the other:

.. figure:: /images/theory/spatial_blocks_bagoue.png
   :alt: The boreholes of Bagoue twice, with random groups and with square groups.
   :align: center
   :width: 75%

   The boreholes of Bagoue. Each color is hidden in turn. At random, a hidden
   borehole has neighbours of all the other colors. With squares, it is alone with
   its own.

Choose the side of the square as the distance at which you want to predict.
``buffer`` also removes the known sites near the limits. The two scores together are
the most useful result: if the second is much lower, the model knows the places and
not the geophysics.

The same trap exists inside a borehole. All the layers of one pumping test share one
value of K, so layers must be hidden borehole by borehole.
:ref:`guide-permeability` shows a score that falls from 0.83 to 0.24 for this reason.

.. _theory-conformal:

Intervals that count the errors
-------------------------------

The intervals of :mod:`watex.uncertainty` suppose nothing about the shape of the
errors. They count them. Each known site :math:`i` is hidden in turn and predicted by
a model that did not see it, which gives an error :math:`r_i` between the flow
:math:`y_i` and the prediction :math:`\hat y_i`:

.. math::
   :label: eq-conformal-error

   r_i = \frac{\left| y_i - \hat y_i \right|}{\left| \hat y_i \right| + y_0}

:math:`y_0` is the usual flow. The division is there because the errors of large
flows are larger. For a :term:`coverage` of 90 percent, take the value :math:`q` that
90 percent of the errors do not pass. The interval of a new site is:

.. math::
   :label: eq-conformal-interval

   \hat y \pm q \left( \left| \hat y \right| + y_0 \right)

If the new site is like the known ones, its error passes :math:`q` one time out of
ten, whatever the model. A bad model gives wide intervals, not wrong ones. Barber et
al. (2021) study this construction. With cross-validation, the coverage is close to
the target without being guaranteed, so
:func:`~watex.uncertainty.check_coverage` measures it.

The condition "like the known ones" does all the work. Hidden squares make it more
honest. Nothing makes it true in another geology.

.. _theory-mxs:

Learning from layers without an answer
--------------------------------------

The mixture learning strategy (Kouadio et al., 2025) sorts all the layers in groups
from their logs alone, then asks how the measured classes of K fall in these groups.
For the class :math:`K_j` and the group :math:`g`, with :math:`n_{jg}` layers in both:

.. math::
   :label: eq-mxs-similarity

   P(K_j \mid g) = \frac{n_{jg}}{\sum_l n_{lg}}

This is ``similarity_``. A layer without a measurement gets its group as an answer,
and when the model later predicts this group, its probability is shared between the
classes with the numbers above. If each group holds one class, a few measurements
name all the layers. If the classes are mixed in every group, the groups teach
something false. ``agreement_`` measures which case is yours, and below
``min_agreement`` the groups are not used. This limit of 0.4 comes from simulations,
not from the paper.

.. code-dropdown:: /../scripts/generate_theory_validation.py
   :language: python
   :title: View the script of the figure on this page
