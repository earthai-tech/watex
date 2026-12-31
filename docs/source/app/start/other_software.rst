.. _app-other-software:

Coming from IPI2Win, IX1D or RES2DINV
=====================================

You know another program well, and you do not want to learn everything again. This page says where
its actions are in SBC, which of its files SBC opens, and what has the same name but another meaning.

.. list-table::
   :header-rows: 1
   :widths: 24 34 42

   * - You used
     - For
     - Read
   * - IPI2Win, IX1D
     - Soundings
     - :ref:`app-from-ipi2win`, :ref:`app-from-ix1d`
   * - RES2DINV
     - ERT and IP lines
     - :ref:`app-from-res2dinv`

The three programs exist in several versions, so a menu can have a slightly different name in yours.

.. _app-from-ipi2win:

From IPI2Win
------------

In IPI2Win the curve and the layers are in one graph, and the table of the model is beside it. In SBC
the layers have their own graph, on the right of the curve, with the depth going down.

.. figure:: /images/app/sounding_and_layers.png
   :alt: A sounding in SBC, with the curve, the layers and the tables.
   :align: center
   :width: 100%
   :figclass: wx-window

   Blue squares are the measurements, the orange curve is calculated. IPI2Win draws them in black and in red.

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - In IPI2Win
     - In SBC
   * - ``File > New VES point``
     - ``File > New sounding``, or the button **New**
   * - ``Point > Inversion``
     - **Invert** (F5). F6 inverts all the soundings, or all the lines if one is open
   * - Table of the model: ρ, h, d
     - :ref:`Table of the layers <app-layers>`: *Resistivity*, *Thickness*, *Depth*
   * - Alt, the height of each limit
     - Give the *Elevation* of the sounding. The :ref:`section <app-section>` uses it
   * - Split a layer, join two layers
     - **Split layer**, **Delete layer**, or the right button on the graph
   * - Undo
     - **Undo** (Ctrl+Z), up to 50 changes
   * - The error, in the title of the table
     - The RMS, in the title of the figure and at the bottom right
   * - Limits of the equivalence
     - **Equivalent**, and the 95% intervals of the table
   * - Pseudo cross-section and resistivity section
     - **Section**: the measured one above, the layers below

IPI2Win looks for the least number of layers by itself. In SBC you choose it: start with 3, and compare as
in :ref:`app-sounding`.

**Your files.** Export or save the sounding as text, with a first line of names. IPI2Win usually writes AB/2
beside the *full* MN. SBC sees it, and asks once to be sure:

.. figure:: /images/app/table_of_ipi2win.png
   :alt: The window that asks for the columns, with AB/2 and MN chosen.
   :align: center
   :width: 65%
   :figclass: wx-window

   The columns and *AB/2 and MN* are already chosen. Look at them, then press **Open**.

.. warning::

   With a wrong choice here, the curve looks normal. But if AB was taken for AB/2, all the depths are
   twice too large, and if MN was taken for MN/2, the small spacings are wrong. Look at the first
   values of the table before you invert.

.. _app-from-ix1d:

From IX1D
---------

The mouse works in the same way: drag a vertical side for a resistivity, a horizontal one for a depth, and
click with the right button to split or delete a layer.

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - In IX1D
     - In SBC
   * - ``File > Import > Import Data``
     - **Open**, or drop the file
   * - ``Calculate > Calculate Inverse``, one or several iterations
     - **Invert**. It always goes to the end
   * - ``Calculate > Calculate Forward``
     - Nothing to press: the curve follows each change
   * - Dialog *Edit Model*
     - :ref:`Table of the layers <app-layers>`, always open
   * - Mask of a data point
     - Untick **Use** in the :ref:`table of measurements <app-measurements>`
   * - ``Edit Shift Data Segments``, for each MN
     - Automatic. The curve is in one part for each MN
   * - Equivalence analysis, up to 1.2 times the best error
     - **Equivalent**, up to 1.1 times the best RMS, or half a percent more
   * - Profile window
     - **Section**

**Your files.** Export the data as text (``.DAT``), and see that the first line has the names of the columns, such as
``AB/2, MN/2, Rho``. SBC does not read the ``.IXR`` files, nor the models in ``.MDL``: write the layers in
the table after ``Model > Layers to edit by hand``.

.. _app-from-res2dinv:

From RES2DINV
-------------

SBC opens the ``.dat`` files as they are, with their IP, their errors and their topography. The colors of the
sections are the same.

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - In RES2DINV
     - In SBC
   * - ``File > Read data file``
     - **Open**, or drop the file
   * - ``Edit data > Exterminate bad datum points``
     - Untick **Use**. The point stays in the project, and you can take it back
   * - ``Edit data > RMS error statistics``
     - ``Line > Errors of the measurements``, with a limit and a button to leave out the worst ones: :ref:`app-line-checks`
   * - ``Inversion > Least-squares inversion``
     - **Invert** (F5)
   * - *Select robust inversion*, for the data
     - *Less weight to doubtful data*, on from the start
   * - *Select robust inversion*, for the model
     - *Limits of the zones*: *Blocky, flat zones*. :ref:`app-section-kinds` has the nearest choice to its sections
   * - *Vertical to horizontal flatness filter ratio*
     - *Flatness*, **in the other direction**: see below
   * - *Number of iterations*
     - *Iterations*, 10 at most. SBC stops before if nothing changes
   * - Model blocks: arrangement, width, thickness of the layers
     - ``Line > Blocks, known zones and limits`` (F9), which draws them before the inversion: :ref:`app-line-settings`
   * - *Model refinement*, half the width of the blocks
     - Always on. *Fine* goes to a quarter of the spacing
   * - *Limit range of model resistivity*
     - *Limits of the resistivity*, in ohm.m and not as a factor
   * - *Fix resistivity of model*, with rectangles
     - *Known zones*
   * - *Sharp boundary* between two parts
     - *Borders*
   * - *Damping factors*, first and smallest
     - Nothing to choose: SBC finds the smoothing from the data. *Smoothing* makes it larger or smaller
   * - *Increase of damping factor with depth*
     - *Smoothing with depth*
   * - Type of the topography: uniform or damped grid
     - *Rows under a hill*
   * - Trend of the topography to remove
     - Not needed: the calculation follows the true ground surface
   * - Save the inversion parameters (``.ivp``)
     - ``Save settings...``, for other lines and projects
   * - ``Display > Display data and model sections``
     - *Sections to show*
   * - Number of the iteration to display
     - The list of iterations, under *Sections to show*
   * - Display as blocks, and data points as white dots
     - *Look of the sections*: *Blocks*, and *Points on the section*: *As in RES2DINV*
   * - Save in XYZ or Surfer format
     - ``File > Export results``, *Points for Surfer* or *Grid for Surfer*
   * - Data file (``.dat``)
     - Open it with ``File > Open data``, and write it with ``File > Export to > RES2DINV``: see :ref:`app-export-to`
   * - Electrodes under water
     - ``Line > Water over the electrodes``: see :ref:`app-water`
   * - Electrodes in boreholes
     - Open the file: see :ref:`app-borehole-electrodes`
   * - Join several files of one line
     - ``Line > Join the parts of a line``: see :ref:`app-join-parts`
   * - *Model sensitivity*
     - *What the measurements see*
   * - *Topography options*
     - **Topography**

.. warning::

   The two numbers of the flatness are opposite. In RES2DINV, a ratio of 2 favors **vertical**
   structures. In SBC, a flatness above 1 favors **horizontal** ones, so a dyke or a fracture needs a
   flatness below 1, such as 0.5.

**Your files.** SBC reads these arrays, by their number in the file:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Number
     - Array
   * - 1
     - Wenner (alpha)
   * - 2
     - Pole-pole
   * - 3
     - Dipole-dipole
   * - 6
     - Pole-dipole
   * - 7
     - Wenner-Schlumberger
   * - 11
     - General array, with the position of each electrode

For another array, save the data as a general array. The results (``.inv``) are not read: open the
``.dat`` and invert it again, which takes from a few seconds to some minutes.

The phases of IP have the opposite sign in both programs. SBC changes it when it opens the file, as
:ref:`app-sip` explains.

The same line, another number
-----------------------------

Two programs do not give the same section, even with the same data. They cut the ground into different
blocks, and stop at different moments. Compare them in this order:

1. The **measured** section must be the same. If it is not, the array or the distances were not read in the
   same way.
2. The **places** of the zones must be the same.
3. The **resistivity** of a zone can differ, above all at depth, where the data see little.

Do not compare the RMS alone. That of a line in SBC gives less weight to doubtful measurements, so it is
often smaller. The title of the figure has a second number, ``abs. error``, that uses all of them.

If a difference surprises you, `tell us <https://github.com/earthai-tech/watex/issues>`__ with both
figures. It is the best way to test SBC.

What SBC does not have
----------------------

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - You are used to
     - Today
   * - Fix a layer of a sounding before the inversion
     - Not in SBC. Change it by hand after the inversion, and look at the RMS
   * - Smooth model with many layers for a sounding (Occam)
     - Not in SBC
   * - IP, MT or TEM soundings
     - Not in SBC. For MT, see `pyCSAMT <https://github.com/earthai-tech/pycsamt>`__
   * - Two dates of the same line
     - In Python: :ref:`guide-monitoring`
   * - Many parallel lines (RES3DINV)
     - **Lines in 3D**, then **Invert in 3D**, with the IP too: see :ref:`app-fence`
   * - A square grid of electrodes that are measured together
     - Not in WATex
   * - Many files without the mouse
     - In Python: :ref:`guide-automation`

.. note::

   The names of the menus come from the `manual of IX1D
   <https://pages.mtu.edu/~jdiehl/Homework/IX1DV2Manual.pdf>`__ (version 2), the `manual of RES2DINV
   <https://epsc.wustl.edu/~epsc454/instruction-sheets/Res2dinv03.59.pdf>`__ (version 3.59), and IPI2Win of 2016.
   These programs belong to their authors, who have no link with SBC.
