.. _app-install:

Download and start SBC
======================

Can you try SBC on the computer that you have, today and without help? On Windows and on Linux,
yes: one file is enough, without Python. If you already use Python, install it like a package.

Choose your way
---------------

.. list-table::
   :header-rows: 1
   :widths: 19 26 28 27

   * -
     - The Windows program
     - The Linux program
     - The Python package
   * - Computer
     - Windows 10 or 11, 64 bits
     - Ubuntu 22.04, Debian 12, Mint 21, Fedora 36 or later, 64 bits (Intel or AMD)
     - Windows or Linux. macOS should work, but nobody tested it yet
   * - You need first
     - Nothing
     - Nothing
     - Python 3.11 or later, and Git
   * - Size
     - About 90 MB to download
     - 110 to 150 MB to download
     - About 600 MB on the disk, with the libraries
   * - Good for
     - Field work, a class, a colleague
     - The same, on Linux
     - People who also write scripts with WATex

All have the same window and give the same numbers. After the download, SBC works without
internet, and your data stay on your computer. It only :ref:`looks for a new version <app-update>` once a day, if you let it.

.. _app-install-windows:

The Windows program
-------------------

1. Press `Download SBC for Windows`_. The download starts at once, and needs no account.
2. In your folder of downloads, open the file |sbc-file|.

GitHub builds this file. Before it is published, GitHub installs it, calculates each example, and
removes it. The `list of the versions <https://github.com/earthai-tech/watex/releases?q=sbc-v>`__
says what is new in each one, and keeps the older ones.

The installation
~~~~~~~~~~~~~~~~

.. figure:: /images/app/installer.png
   :alt: Four pages of the installer: welcome, license, installation with the list of the files, and end.
   :align: center
   :width: 100%

   The pages of the installer. The borders and the letters are a little different on each version
   of Windows.

1. After a picture and the welcome page, read the **license**. Choose *I accept the agreement*,
   then **Next**. SBC is free for 30 days, then it needs a key: see :ref:`app-license`.
2. Choose the **folder**, or keep the one that is proposed. It is in your own account, so Windows
   does not ask for an administrator.
3. Choose if you want an **icon on the desktop**, and if a double click on a project (``.sbc``)
   opens SBC.
4. Press **Install**. The bar advances, and each file is written in the list under it.
5. Press **Finish**. SBC opens.

.. note::

   Where you can not install a program, there is also **SBC without installation**. This one still
   needs a free `GitHub account <https://github.com/login>`__. Sign in, open the first line of the
   `list of the builds
   <https://github.com/earthai-tech/watex/actions/workflows/sbc.yml?query=branch%3Av2+is%3Asuccess>`__,
   and take it under **Artifacts**. Extract the whole folder and open ``SBC.exe`` in it. Keep its
   files together: the program does not start from inside the ``.zip`` file, or if you move it
   alone.

The warning of Windows
~~~~~~~~~~~~~~~~~~~~~~

SBC is not signed yet, so Windows can say "Windows protected your PC" the first time. Press
**More info**, then **Run anyway**. Do this only for a copy that comes from the link above. If a
colleague gives you SBC on a USB key, ask where it comes from.

.. _app-install-linux:

The Linux program
-----------------

From version 0.26, the `list of the versions
<https://github.com/earthai-tech/watex/releases?q=sbc-v>`__ has two files for Linux, under
*Assets*. Open the newest version and take one of them:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - File
     - Take it if
   * - ``SBC-0.26.0-amd64.deb``
     - You have Ubuntu, Debian or Linux Mint. SBC is in the menu of the programs, and a double click
       opens a project. It needs the password of an administrator
   * - ``SBC-x86_64.AppImage``
     - You have another system, such as Fedora, or you can not install a program. It is only one file,
       and it updates itself

.. tab-set::

   .. tab-item:: Ubuntu, Debian, Mint

      In the folder of your downloads:

      .. code-block:: bash

         sudo apt install ./SBC-0.26.0-amd64.deb

      Then open SBC from the menu, or write ``sbc`` in a terminal.

   .. tab-item:: One file

      Allow the file to run, then open it:

      .. code-block:: bash

         chmod +x SBC-x86_64.AppImage
         ./SBC-x86_64.AppImage

      You can also do it with the mouse: in the properties of the file, allow it to run as a program.
      Then a double click opens SBC. Keep the file where you want, for example in ``~/Applications``.

GitHub tries both files on Ubuntu, Debian and Fedora before they are published. SBC is free for 30
days on Linux too, and then needs a key: see :ref:`app-license`.

The Python package
------------------

Make an environment for SBC, so that it does not change your other tools. In a terminal:

.. tab-set::

   .. tab-item:: Windows, Git Bash

      .. code-block:: bash

         python -m venv sbc-env
         source sbc-env/Scripts/activate

   .. tab-item:: Linux and macOS

      .. code-block:: bash

         python3 -m venv sbc-env
         source sbc-env/bin/activate

   .. tab-item:: Anaconda

      .. code-block:: bash

         conda create -n sbc python=3.12
         conda activate sbc

Then install WATex and SBC, and open the window:

.. code-block:: bash

   pip install "watex @ git+https://github.com/earthai-tech/watex@v2" \
       "sbc @ git+https://github.com/earthai-tech/watex@v2#subdirectory=sbc"
   sbc

Next time, activate the environment and write ``sbc``. To change the code of SBC, install it from
a copy of the repository:

.. code-block:: bash

   git clone -b v2 https://github.com/earthai-tech/watex
   cd watex
   pip install -e . -e ./sbc

The first start
---------------

.. figure:: /images/app/splash.png
   :alt: The first picture of SBC, with a block of ground, a borehole and a bar at the bottom.
   :align: center
   :width: 80%

   SBC while it starts. The bar at the bottom says what it is loading.

The picture stays a few seconds, and longer the first time. If you do not want it, start SBC with
``sbc --no-splash``. Then the window opens:

.. figure:: /images/app/first_start.png
   :alt: The window of SBC at its first start, without data.
   :align: center
   :width: 100%
   :figclass: wx-window

   SBC at its first start. Many buttons are gray, because nothing is open yet.

Check in one minute that all is well:

1. Choose ``File > Examples > Simulated ERT and IP line``. Two sections of the measurements appear.
2. Press **Invert**. The bar advances, and the sections of the ground replace those of the
   measurements after a few seconds.

If you see them, SBC is ready. :ref:`app-first-line` explains what these sections say.

Open a file directly
--------------------

You do not need the menu to open your own data:

- **Drop** the files, or a folder of SSIP recordings, on the window of SBC.
- **Drop** them on the icon of SBC on the desktop: SBC starts with them.
- **Double click** on a project (``.sbc``), if you chose it in the installer.
- In a terminal, write their names after the command:

  .. code-block:: bash

     sbc my_line.dat
     sbc my_project.sbc

:ref:`app-open` lists the formats.

Which version you have
----------------------

.. figure:: /images/app/about_window.png
   :alt: The page About SBC, with the versions of SBC, watex and the libraries.
   :align: center
   :width: 75%
   :figclass: wx-window

   ``Help > About SBC``, here on Linux.

.. _app-update:

Update SBC
----------

Once a day, when it opens, SBC looks for a new version. If there is one, a line above your work says so, and you can close it or
press **See what is new**. The window shows all that changed since your version, with three choices:

.. figure:: /images/app/update_bar.png
   :alt: The window of SBC with a blue line above the work: SBC 0.26.0 is available, See what is new.
   :align: center
   :width: 100%
   :figclass: wx-window

   The line of a new version. It stops nothing: go on working, and look at it when you want.

.. figure:: /images/app/update_window.png
   :alt: The window of the updates, with what is new and the buttons Skip this version, At the next start and Update now.
   :align: center
   :width: 75%
   :figclass: wx-window

   The window of the updates, with an example of text.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Choice
     - What happens
   * - **Update now**
     - SBC downloads the new version, asks to save your project, closes, and opens again with the new version
   * - **At the next start**
     - SBC downloads it while you work, and installs it the next time that you open SBC. If you open a project with a double
       click, it waits for the time after
   * - **Skip this version**
     - SBC says nothing more until the version after this one

After an update, ``Help > What is new`` opens once. ``Help > Check for updates`` looks at once, and has the box that turns off the
daily check.

SBC works without internet: it then says nothing, and looks again the next time. It reads the public list of the versions on
GitHub and sends nothing about you or your data. As for any website, GitHub sees the address of your connection. SBC compares the
installer with the sum that GitHub publishes beside it, and deletes a file that is different.

.. note::

   These buttons need SBC 0.25 or later installed with the Windows installer, or the single file for Linux. The versions before 0.25
   do not look for new ones.

In the other cases, do it yourself:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - You use
     - To update
   * - The Windows program before 0.25
     - Close SBC, then open the new installer. It replaces the old version, and it does not touch
       your projects
   * - The package ``.deb``
     - SBC tells you about the new version, and **How to update** opens its page. Take the new file and
       repeat ``sudo apt install`` with it
   * - SBC without installation
     - Take the new folder, and delete the old one
   * - The Python package
     - Repeat the ``pip install`` above with ``--force-reinstall --no-deps`` after ``install``.
       Without these words, ``pip`` can keep the old code when the version has the same number
   * - A copy of the repository
     - ``git pull`` in the folder ``watex``

What SBC writes on your computer
--------------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - What
     - Where
   * - Your projects
     - Where you save them, and nowhere else
   * - The log and the :ref:`safety copies <app-projects>`
     - ``%LOCALAPPDATA%\SBC`` on Windows, ``~/.local/share/SBC`` on Linux
   * - An update that waits for the next start
     - The folder ``updates`` beside the log
   * - The place of the panels, the last folder, the first day and your license key
     - The settings of your Windows or Linux account

To remove SBC, use ``Settings > Apps`` of Windows, or ``sudo apt remove sbc-geophysics`` for the
package ``.deb``. Delete the file if you have the single one, or the environment ``sbc-env`` if you
used Python. Delete the folder of the log too if you want nothing left. Look first that no safety copy in it is still useful.

If SBC does not start
---------------------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - What you see
     - What to do
   * - The download does not start
     - Take the file ``setup.exe`` in the `list of the versions
       <https://github.com/earthai-tech/watex/releases?q=sbc-v>`__, under *Assets*
   * - *SBC without installation* can not be pressed on GitHub
     - Sign in, then open the page again
   * - A message about a missing file or ``.dll``
     - Open the installer again. Without installation, extract the whole ``.zip`` file again
   * - The antivirus removes ``SBC.exe``
     - Ask the person who manages the computer, or use the Python package
   * - The single file for Linux says that it needs FUSE
     - ``sudo apt install fuse3``, or start it with ``--appimage-extract-and-run``
   * - ``apt`` says that ``libc6`` is too old
     - Your system is older than Ubuntu 22.04 or Debian 12. Use the Python package
   * - ``sbc`` is not a known command
     - Activate the environment first
   * - ``pip`` says that it requires a different Python
     - Your Python is older than 3.11. Install a newer one, or use Anaconda as above
   * - On Linux, a message about ``libEGL`` or the ``xcb`` plugin
     - ``sudo apt install libegl1 libgl1 libxcb-cursor0``, on Ubuntu and Debian

For any other message, :ref:`app-problems` says how to tell us.

Next step: :ref:`app-first-line`.
