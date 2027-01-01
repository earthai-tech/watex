.. _app-display:

Display options
===============

SBC can draw the same result in many ways. This page helps you to choose the figure, then to make it clear. None of these options
changes the result: the resistivities stay the same.

Choose the figure
-----------------

.. list-table::
   :header-rows: 1
   :widths: 40 34 26

   * - You want to
     - Figure
     - Where
   * - Study one line
     - Its sections, one under the other
     - *Sections to show*
   * - Compare several lines
     - Sections on one page
     - **Compare**
   * - See where the lines are, and where they cross
     - Sections at their places
     - **3D**
   * - See parallel lines that hide each other
     - The same, with *Automatic, well spaced*
     - **3D**
   * - Follow a zone at one depth
     - Maps at some depths
     - **3D**
   * - Show the hills, the sections and the volume together
     - Surface, sections and volume
     - **3D**
   * - See the inside of the ground, from close lines
     - Block of the ground
     - **3D**, then **Invert in 3D**
   * - See an ore, a clay or an aquifer, and where to drill it
     - Bodies and boreholes
     - **Find the bodies**, after **Invert in 3D**
   * - See an ore with its grade, and where to drill next
     - The four figures *Ore*
     - **Ore**, then **Estimate the ore**
   * - See the rock of a quarry, its pit and where to drill
     - The four figures *Quarry*
     - **Quarry**, then **Estimate the quarry**

After **Compare** or **3D**, the setting **Figure** changes from one of these figures to another, with the same lines.

One section
-----------

With a topography, the distances are on the ground and also under the section. **Distances at the top only** removes the second
axis and moves the colors up. **Small ticks on the elevations** helps to read the height of a limit.

.. figure:: /images/app/display_one_line.png
   :alt: The same section with two axes of distances, then with the distances on the ground only and small ticks.
   :align: center
   :width: 100%
   :figclass: wx-window

   The usual section, then the same one with both options.

The other options are in *Look of the sections*, at the bottom of the settings:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - To
     - Choose
   * - See the exact result of the calculation
     - Colors: *Blocks*
   * - Show where the measurements are
     - *Points on the section*: *At the measurements*. :ref:`app-points` has the others
   * - Warn the reader about the zones that are little known
     - *Pale where the data see little*
   * - Find an electrode in the field
     - *Names of the electrodes*

:ref:`app-line-look` shows them on a line.

Several sections on one page
----------------------------

**Arrangement** puts the sections one under the other, or two, three or four in each row. **Legend** writes the scale of colors
under each section, or only once at the bottom. With one legend, the sections are larger in the same window.

.. figure:: /images/app/display_legends.png
   :alt: Three sections with a scale of colors under each one, and the same sections with one scale at the bottom.
   :align: center
   :width: 100%
   :figclass: wx-window

   Three lines in the same window: a legend under each section on the left, only one on the right.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Lines
     - A good start
   * - 2 to 4
     - One under the other, with a legend under each section
   * - 5 or 6
     - Two in each row, with one legend
   * - 7 or more
     - Three in each row, with one legend and **Figure alone**

:ref:`app-compare` explains each setting.

Sections in 3D
--------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - To
     - Change
   * - Keep the true distances between the lines
     - **Distance between sections**: *True distance*
   * - See each section whole
     - *Automatic, well spaced*, or *Chosen below* with your own distance
   * - Compare lines that do not start at the same place
     - **Alignment**: starts, middles or ends side by side
   * - Read heights and coordinates
     - **Ruler or box**
   * - Remove the hills
     - Untick **Follow the topography**

The figures and all the settings are in :ref:`app-fence`.

Space for the figure
--------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - To
     - Use
   * - Give all the window to the figure
     - **Figure alone** (F11). Press it again to bring the panels back
   * - See several figures at once
     - ``Window > Separate windows``, then ``Tile``
   * - Move the distances away from the ground, or closer
     - ``View > Space under the distances``
   * - Draw AB/2 on a linear axis
     - Untick ``View > Logarithmic AB/2``

.. _app-curve-look:

Soundings and profiles
----------------------

The curve of a sounding has five grids in ``View > Grid of the soundings``: *Dotted*, *Brown paper*, *Gray*, *Light* and *None*. The layers and the profiles
keep a plain light grid. On the brown paper, the layers and the calculated curve are purple, because orange is too close to the lines of the paper.
``View > Axes of soundings and profiles`` changes the color of the axes.

``View > Shape of the soundings`` says how long the decades are. *Taller resistivity* is the usual one, *Equal decades* gives the
same length on both axes, *Logarithmic paper* does the same on whole decades, and *Whole window* takes all the room. The layers and
the results do not change: see :ref:`figures-shapes`. The axis of AB/2 starts at the power of ten of the first measurement.

``View > Resistivity of the profiles`` draws the resistivity of the profiles on a linear axis, or on a *Logarithmic* one. The
distance is always linear.

.. figure:: /images/app/display_sounding_grids.png
   :alt: The same sounding on the dotted grid, and on the brown paper with navy axes.
   :align: center
   :width: 100%
   :figclass: wx-window

   Top: the usual grid. Bottom: the brown paper, with navy axes.

A profile has its own *Look of the line* in the settings: see :ref:`app-profile`.

What SBC remembers
------------------

The options of a figure are saved in the project, for each item. The space under the distances, the grid and the color of the axes are kept on your computer, for all
the projects. ``File > Print or save the figure`` writes the figure with the options that you see.

.. warning::

   With **Colors of each line**, the same color is not the same resistivity on two lines. Say it under the figure if you put it in
   a report.
