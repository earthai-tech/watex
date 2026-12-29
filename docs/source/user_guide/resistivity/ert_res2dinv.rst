.. _guide-ert-res2dinv:

ERT: Compare with published RES2DINV sections
=============================================

The same measurements can give several sections. Here, five lines of Toumbakro, near Bouaké (Côte d'Ivoire), are inverted with WATex
and placed beside the RES2DINV sections of :ref:`the paper <guide-ert-res2dinv-paper>`. You will see which options of WATex give each
kind of section, and how to choose one for your own line.

Three kinds of sections
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 30 34 36

   * - What you want
     - Options of :class:`~watex.ERT`
     - What the section looks like
   * - A first, simple view
     - ``error=0.05``
     - Rounded shapes, few details. A deep rock is too weak
   * - A section close to these RES2DINV ones
     - ``style="blocky", flatness=2``
     - Flat layers with clear sides
   * - More detail, and a strong rock at depth
     - ``style="sharp", error="auto", flatness=2``
     - Clear limits, a strong rock, and more small spots near the surface

- ``error`` says how close the section must come to the measurements. The usual value is 0.03, and ``"auto"`` finds it.
- ``style`` says how the resistivity may change: little by little, or at limits.
- ``flatness`` above 1 prefers horizontal layers.

The five lines
--------------

.. figure:: /images/user_guide/ert_five_lines.png
   :alt: Five lines in three columns: the simple view of WATex, its detailed section, and the published RES2DINV section.
   :align: center
   :width: 100%

   Left and middle: WATex. Right: RES2DINV, cut out of Loukou, Kouamé and Kouadio (2026), CC BY 4.0, with their marks: R1, C and R2 are
   their layers, and F1, F2 and so on their fractures. The scale and the colors are the same everywhere. The line above each section is the
   ground surface.

The middle column finds a strong rock at the bottom, as the paper does, without being given its depth. In the left column, the
same rock is weak or missing, because the inversion was told that the measurements have an error of 5 percent, and it stopped too early.

.. figure:: /images/user_guide/ert_five_lines_blocky.png
   :alt: Five lines in two columns: the blocky sections of WATex, and the published RES2DINV sections.
   :align: center
   :width: 100%

   The options that come closest to the published sections. The conductive layer has the same shape. On L200, L400 and L600, the rock
   below stays weaker than in the paper.

The absolute error is the mean difference between the measurements and what the section predicts:

.. list-table::
   :header-rows: 1

   * - Line
     - ``error=0.05``
     - ``style="blocky", flatness=2``
     - ``style="sharp", error="auto", flatness=2``
     - RES2DINV, published
   * - L200
     - 4.6 %
     - 3.1 %
     - 1.9 %
     - 3.1 %
   * - L400
     - 4.1 %
     - 2.4 %
     - 1.2 %
     - 3.9 %
   * - L600
     - 4.1 %
     - 2.5 %
     - 1.2 %
     - 5.3 %
   * - L800
     - 5.5 %
     - 6.9 %
     - 3.6 %
     - 5.8 %
   * - L1000
     - 4.4 %
     - 3.6 %
     - 3.0 %
     - 4.1 %

A smaller error means that the section explains the measurements better. It does not mean that it is closer to the ground.

A harder test
-------------

:meth:`~watex.ERT.hide_measurements` hides 12 percent of the measurements, inverts the others, and predicts the hidden ones. The table
gives the median difference:

.. list-table::
   :header-rows: 1

   * - Line
     - ``error=0.05``
     - ``style="blocky", flatness=2``
     - ``style="sharp", error="auto", flatness=2``
   * - L200
     - 4.5 %
     - 2.3 %
     - 1.1 %
   * - L400
     - 4.6 %
     - 2.5 %
     - 1.3 %
   * - L600
     - 3.8 %
     - 2.3 %
     - 1.0 %
   * - L800
     - 3.9 %
     - 4.5 %
     - 2.2 %
   * - L1000
     - 3.2 %
     - 2.2 %
     - 1.8 %

The detailed section predicts the hidden measurements best on the five lines, so its details are not only noise. L800 is the hardest line for
all the options. We cannot do this test with RES2DINV, because the published sections do not give it.

Do it on your line
------------------

The measurements of Toumbakro are not published. With your own file:

.. code-block:: python

   import watex as wx

   line = wx.read_ert("my_line.dat")
   choices = {
       "simple": {"error": 0.05},
       "flat layers": {"style": "blocky", "flatness": 2},
       "detailed": {
           "style": "sharp",
           "error": "auto",
           "flatness": 2,
       },
   }
   for name, options in choices.items():
       ert = wx.ERT(**options).fit(line)
       hidden = ert.hide_measurements(0.12)["difference"].abs()
       print(
           f"{name}: error {ert.abs_error_:.1f} %, "
           f"hidden {hidden.median():.1f} %"
       )
       ert.plot("section")

Then choose:

1. Keep the options with the smallest difference on the hidden measurements.
2. Believe first the structures that are in all three sections.
3. If a layer has steps that you do not believe, lower ``flatness`` or try ``style="smooth"``.
4. If the surface is full of small spots, clean the measurements first (:ref:`guide-ert-field`).

To read an elevation or a depth on the section, add rows of points: :ref:`guide-ert-dots`. The meaning of ``"sharp"`` and ``"auto"`` is
in :ref:`guide-ert-strong-rock`.

What this comparison does not prove
-----------------------------------

- **Nobody drilled on these lines.** We cannot say which section is closest to the ground.
- **We did not run RES2DINV.** We used the published sections and their errors, after 5 iterations. Other options of RES2DINV could
  fit the measurements better.
- **The resistivity of the rock is uncertain.** Its top is better known than its value.
- **A fracture in the rock, under a conductive layer, is mostly hidden** in our simulations. Check the fractures F1, F2 and so on with another method before
  a borehole.
- **Some small spots near the surface may be noise**, above all on L800.
- **One elevation was corrected.** On L400, the table gives 265 m at 575 m, between 287 and 285 m. We used 285 m.

.. _guide-ert-res2dinv-paper:

Reference
---------

.. paper:: Loukou, Kouamé and Kouadio (2026)
   :doi: 10.7494/geol.2026.52.1.5

   Loukou, K. G. H., Kouamé, L. N., Kouadio, K. L. (2026). Electrical imaging and 3D modeling of a discontinuous aquifer: Insights from
   Toumbakro, Bouaké, Côte d'Ivoire. *Geology, Geophysics and Environment*, **52** (1), 5–20.

The paper is under the `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`__ licence. We cut its sections out of the figures and put them at
one scale.
