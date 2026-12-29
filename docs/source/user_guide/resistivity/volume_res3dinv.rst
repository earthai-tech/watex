.. _guide-volume-res3dinv:

3D ERT: Beside RES3DINV
=======================

You have files of RES3DINV, and you want to know what WATex makes of them. Yuan et al. (2026) published such a file, with the volume that RES3DINV itself found. So the two programs can be compared on the same real site.

.. figure:: /images/user_guide/volume_res3dinv.png
   :alt: Eight maps in two rows. For each of the four depths, the map of RES3DINV and that of WATex show resistive and conductive spots at the same places.
   :align: center
   :width: 100%

   The same measurements, inverted by RES3DINV 3.14 (top, published by the authors) and by WATex (bottom). Data of Yuan and Yin (2026), CC BY 4.0.

The site
--------

It is at the Waste Isolation Pilot Plant, in New Mexico: six lines of 26 electrodes, 3 m apart along the lines and 9 m between them, with 2276 measurements. Get ``Numerical.zip`` from
`Zenodo <https://doi.org/10.5281/zenodo.20349858>`__. The file is in the folder ``WIPP/3D``:

.. code-block:: python

   site = wx.read_ert3d("WIPP-3D.dat")
   model = wx.ERT3D(style="blocky", error=0.02).fit(site)
   model.block_.plot_depths([0.7, 2.4, 4.2, 6.3])

The authors used the robust options of RES3DINV, for the data and for the model. ``style="blocky"`` is their equivalent, because ``robust`` is already the usual choice.

What the two volumes share
--------------------------

.. list-table:: The two volumes, read at the same places
   :header-rows: 1

   * - Depth (m)
     - RES3DINV, middle value (ohm.m)
     - WATex, middle value (ohm.m)
     - Correlation
     - Usual difference
   * - 0 to 1.5
     - 136
     - 138
     - 0.82
     - 14 %
   * - 1.5 to 3.2
     - 164
     - 156
     - 0.86
     - 9 %
   * - 3.2 to 5.2
     - 116
     - 117
     - 0.91
     - 11 %
   * - 5.2 to 7.5
     - 56
     - 67
     - 0.92
     - 18 %
   * - 7.5 to 10.1
     - 46
     - 48
     - 0.90
     - 7 %
   * - 10.1 to 13.1
     - 42
     - 43
     - 0.70
     - 13 %

Both explain the measurements well: the mean difference is 1.3 % for RES3DINV, on the 2218 measurements that it kept, and 1.8 % for WATex on all of them. The conductive ground begins under 5 m in both, and the
strong spots of the second layer are at the same places.

Where they differ
-----------------

- **RES3DINV draws stronger spots**, up to 1660 ohm.m in one block. WATex keeps them weaker. The measurements do not say which is right.
- **From 5 to 7.5 m, WATex is less conductive.** The change is sharper in the volume of RES3DINV.
- **The calculation itself differs a little.** With the volume of RES3DINV in the solver of WATex, the measurements differ usually by 3.6 %, and one of twenty by more than 15 %. Blocks with very different values touch at the
  electrodes, and there both meshes are coarse.

Nobody drilled to check these volumes, so neither is the reference. Trust what both show, and check the rest.

Your own files
--------------

- The other public file of the authors, with the general array (number 11) and 7579 simulated measurements, is read too.
- Both files are on flat ground, without IP. The topography, the water, the boreholes and the IP of these files were tested against the RES3DINV manual only: look at ``site.log``.
- WATex reads the data files, not the result files. The script of this page shows how to read a result.
- For other options, see the table in :ref:`guide-volume-settings`.

.. paper:: Yuan et al. (2026)
   :doi: 10.1029/2026jh001316

   Yuan, Y., Carroll, K. C., Yin, H., Dahal, P. R., Rucker, D. F., Jamil, A., Ward, A., Lepchitz, Z., and Lu, D. (2026). Implicit neural representation to improve the resolution of 3D electrical resistivity.
   *Journal of Geophysical Research: Machine Learning and Computation*, **3**, e2026JH001316.

.. code-dropdown:: /../scripts/check_res3dinv.py
   :language: python
   :title: View the script of this page
