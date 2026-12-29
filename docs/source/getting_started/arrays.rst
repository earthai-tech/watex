.. _arrays:

Electrode arrays
================

An array is the way the four electrodes are placed. The current goes in at A and out at B, and the
instrument measures the voltage between M and N. WATex reads all the usual arrays along a line. It
recognizes them from the places of the electrodes, so you never have to say which one you used.

.. figure:: /images/getting_started/arrays.png
   :alt: Places of A, B, M and N in the eight arrays.
   :align: center
   :width: 85%

   The eight arrays. A white arrow means that the electrode is very far away.

Choice of an array
------------------

.. list-table::
   :header-rows: 1
   :widths: 20 22 34 24

   * - Array
     - Name in ``make_survey``
     - Use it for
     - Limit
   * - Wenner
     - ``"wenner"``
     - A noisy place, flat layers
     - Narrow zones look wide
   * - Wenner beta
     - ``"wenner_beta"``
     - Vertical limits
     - Weak signal
   * - Wenner gamma
     - ``"wenner_gamma"``
     - A control of the two others
     - Rarely used alone
   * - Schlumberger
     - ``"schlumberger"``
     - Soundings, and lines with layers and zones together
     - Weaker than Wenner
   * - Gradient
     - ``"gradient"``
     - Instruments with many channels, and maps
     - Many measurements that repeat others
   * - Dipole-dipole
     - ``"dipole_dipole"``
     - Fractures and other vertical zones
     - Weak signal at depth
   * - Pole-dipole
     - ``"pole_dipole"``
     - More depth with the same cable
     - A far electrode to place
   * - Pole-pole
     - ``"pole_pole"``
     - The greatest depth
     - Two far electrodes, more noise

Names of the arrays in a file
-----------------------------

``arrays`` counts the measurements of each array. Here the line mixes two of them:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> field = pd.DataFrame(
   ...     {
   ...         "A": [0, 5, 10, 15],
   ...         "B": [15, 20, 5, 10],
   ...         "M": [5, 10, 20, 25],
   ...         "N": [10, 15, 25, 30],
   ...         "R": [1.1, 1.0, 0.4, 0.5],
   ...     }
   ... )
   >>> line = wx.read_ert(field, columns={"R": "resistance"})
   >>> line.arrays
   {'Wenner': 2, 'dipole-dipole': 2}

The inversion uses the true place of each electrode, so a line with several arrays needs nothing more.

Files that can be read
----------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - File
     - Arrays
   * - Table with A, B, M and N
     - All
   * - Res2dinv ``.dat``
     - All those of the figure. The gradient array uses the general format of Res2dinv, number 11.
   * - Syscal ``.bin`` and Prosys text
     - All those of the figure
   * - Sounding table with AB/2
     - Schlumberger, half Schlumberger, and Wenner when MN is one third of AB
   * - Sounding table with only ``a``
     - Wenner

The electrodes must be on one line. The equatorial dipole-dipole array, with two parallel dipoles, is not
read. Neither are electrodes in boreholes, nor a current electrode beside the line. A dipole-dipole sounding is read as a short line, with :func:`~watex.read_ert`.

Electrodes that are far away
----------------------------

In a pole-dipole array, B is hundreds of metres away. A table can leave B empty. But many
instruments ask for a place, and write it in the file. When an electrode never moves, and is ten times
farther than the others are long, WATex takes the distance as infinite and says so:

.. code-block:: pycon

   >>> field = pd.DataFrame(
   ...     {
   ...         "A": [0, 5, 10],
   ...         "B": [2000, 2000, 2000],
   ...         "M": [10, 15, 20],
   ...         "N": [15, 20, 25],
   ...         "R": [0.5, 0.6, 0.4],
   ...     }
   ... )
   >>> line = wx.read_ert(field, columns={"R": "resistance"})
   >>> line.arrays
   {'pole-dipole': 3}
   >>> print(line.log[-1])
   B never moved and stayed very far from the line, so WATex takes the distance as infinite.

Soundings with one far electrode
--------------------------------

When there is no room for a long line, B stays far away and only A moves. Over layers, this half
Schlumberger sounding gives the same resistivity as a complete one, with AB/2 equal to the distance from
the center to A. :func:`~watex.read_ves` does it for the files of a Syscal.

A Wenner field sheet often has one distance, ``a``. It is enough:

.. code-block:: pycon

   >>> sheet = pd.DataFrame({"a": [1, 2, 4], "rho": [90, 80, 50]})
   >>> wx.read_ves(sheet)
      ab2  mn2  resistivity
   0  1.5  0.5         90.0
   1  3.0  1.0         80.0
   2  6.0  2.0         50.0
