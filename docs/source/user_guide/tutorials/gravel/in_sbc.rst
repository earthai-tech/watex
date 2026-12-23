.. _tutorial-gravel-sbc:

Same block in SBC
=================

1. Press **Open**, and select the 13 files ``L01.csv`` to ``L13.csv``.
2. Press **3D**. Then press **Read the places of the lines** in the settings, and choose ``electrodes.csv``. The elevations of the file are used too.
3. In **One inversion of all the lines**, choose *Sharp (blocky)* and press **Invert in 3D**. The bar shows each iteration.
4. Drag the block to turn it. When you release the mouse, the corner in front of you opens.

.. figure:: /images/tutorials/gravel/sbc.png
   :alt: SBC with the 13 lines on the left, the block with an open corner, and the settings on the right.
   :align: center
   :width: 100%
   :figclass: wx-window

   The 13 lines and their block. The settings of the inversion are on the right.

``File > Save the figure`` writes a picture or a PDF. ``File > Export results`` writes the block for ParaView (``.vtk``), or as a table with the place and the resistivity of each cell.

The volume needs Python: see :doc:`model`. More about this window is in :ref:`app-fence`.
