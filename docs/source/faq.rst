.. _faq:

Frequently asked questions
==========================

Short answers about WATex, the Python package, and SBC, the desktop application. Each one has a link to the page that says more.

.. _faq-choose:

Choice of the software
----------------------

.. question:: What is the difference between WATex and SBC?
   :name: faq-watex-or-sbc
   :words: compare python window program code choose choisir logiciel application

   **WATex** is a Python package: you write a few lines of code, or commands in a terminal. **SBC** is a program with a window: you open the
   file, press **Invert** and read the section, without any code. Both give the same numbers, because SBC asks WATex for each of them.

   Take SBC to look at soundings, profiles and lines with the mouse. Take WATex for many sites at once, pumping tests, water quality or
   the prediction of the flow. :ref:`app-overview` compares them task by task.

.. question:: Are WATex and SBC free?
   :name: faq-free
   :words: price cost buy pay paid open source licence license BSD prix gratuit payant cout acheter

   WATex is free and open, with the BSD 3-Clause license, also for paid work. SBC is free for 30 days, then it needs an academic or a company
   key. See :ref:`app-license`.

.. question:: Do I need to know Python?
   :name: faq-python
   :words: programming code beginner learn apprendre programmer debutant

   Not for :ref:`SBC <app>`. For WATex, a few lines are enough to begin: :ref:`quickstart` goes from a profile to the flow of a
   borehole. The :ref:`command line <cli>` needs no Python code, only one command for each file.

.. question:: Which method answers my question?
   :name: faq-method
   :words: choose survey ERP VES ERT IP sounding profile electrical choisir methode profil sondage trainee

   .. list-table::
      :header-rows: 1
      :widths: 56 44

      * - Question
        - Method
      * - Where to drill along a line?
        - Profile (ERP): :ref:`guide-profiling`
      * - How deep is the rock at one point?
        - Sounding (VES): :ref:`guide-sounding`
      * - What does the ground look like under a line?
        - Many electrodes (ERT): :ref:`guide-ert`
      * - Is this conductive zone water or clay?
        - Induced polarization (IP): :ref:`guide-ip`
      * - Where does the water leave or arrive?
        - Self-potential (SP): :ref:`guide-self-potential`
      * - How much can the borehole give?
        - Pumping test: :ref:`guide-pumping`

.. question:: On which computers do they work?
   :name: faq-systems
   :words: Windows Linux macOS mac apple Ubuntu Debian phone android system ordinateur telephone

   WATex works on Windows, Linux and macOS, with Python 3.11 or later. SBC works on Windows 10 or 11 and on Linux, 64 bits, without
   Python. There is no SBC for macOS or for phones. See :ref:`installation` and :ref:`app-install`.

.. question:: Do they work without internet?
   :name: faq-offline
   :words: offline network field connection hors ligne reseau terrain connexion

   Yes. After the installation, the calculations need no internet. SBC even has its own help and accepts its key without it. Only a few
   things need a connection: the updates, and the satellite images behind a map. SBC can :ref:`prepare a map before the field
   <app-space-field>`.

.. question:: Are my data sent somewhere?
   :name: faq-privacy
   :words: private privacy confidential cloud secret upload donnees confidentiel securite

   No. The calculations are made on your computer, and your files stay there. SBC reads the public list of its versions once a day, if you
   let it, and sends nothing about you or your data. See :ref:`app-update`.

.. _faq-install:

Installation and updates
------------------------

.. question:: Why do I get version 0.3, or "module 'watex' has no attribute 'ERT'"?
   :name: faq-old-version
   :for: watex
   :words: AttributeError old anaconda conda-forge python 3.9 3.10 pip install wrong ancienne

   Your Python is too old, so ``pip`` took the last version that accepts it. Make an environment with a newer Python:

   .. code-block:: bash

      conda create -n watex python=3.12
      conda activate watex
      pip install watex

   ``python --version`` gives the version of your Python. ``conda install -c conda-forge watex`` also takes version 0.3, so use
   ``pip`` in the environment. See :ref:`installation`.

.. question:: Python says "No module named 'watex'". What can I do?
   :name: faq-no-module
   :for: watex
   :words: ModuleNotFoundError import environment jupyter notebook activate introuvable

   WATex is not in the Python that runs. Activate the environment where you installed it, for example with ``conda activate watex``. In a
   notebook, choose the kernel of this environment.

.. question:: The terminal does not find the command watex. What can I do?
   :name: faq-no-command
   :for: watex
   :words: command not found cli recognized terminal commande introuvable

   Activate the environment of WATex first. ``python -m watex`` does the same as ``watex``, and works also when the terminal does not
   find the command. See :ref:`cli-overview`.

.. question:: How do I update WATex or SBC?
   :name: faq-update
   :words: upgrade new version latest mise jour nouvelle

   For WATex: ``pip install --upgrade watex``. SBC tells you when a new version is out, and ``Help > Check for updates`` looks at once.
   With the package ``.deb`` or without installation, take the new file yourself: see :ref:`app-update`. The :ref:`changelog` can show
   everything that changed since the version that you have.

.. question:: Windows says "Windows protected your PC". Is SBC safe?
   :name: faq-windows-warning
   :for: sbc
   :words: SmartScreen virus antivirus blocked unknown publisher danger bloque inconnu

   SBC is not signed yet, so Windows does not know it. If you took it from the link of :ref:`app-install`, press **More info**, then **Run
   anyway**. Do not do it for a copy that comes from somewhere else.

.. question:: Can I use SBC without being an administrator?
   :name: faq-administrator
   :for: sbc
   :words: admin rights portable usb zip install password installer droits administrateur

   Yes. On Windows, the installer writes in your own account. If you can not install any program, take **SBC without installation**, a
   ``.zip`` file. On Linux, take the single file ``.AppImage``. See :ref:`app-install`.

.. question:: SBC does not start. What can I do?
   :name: faq-sbc-start
   :for: sbc
   :words: crash dll FUSE libEGL xcb open nothing happens demarre ouvre plante

   Open the installer again, or extract the whole ``.zip`` file again. If the antivirus removed ``SBC.exe``, ask the person who manages the
   computer to allow it. The end of :ref:`app-install` has a line for each message, also for Linux.

.. question:: Do my scripts of WATex 0.3 still work?
   :name: faq-migration
   :for: watex
   :words: DCProfiling old code migrate ancien migration

   Not without changes: the names are new, and the messages give the new ones. :ref:`migration` says what to replace. For an old study, keep an
   environment with ``pip install "watex==0.3.3"``, on Python 3.9 to 3.11.

.. _faq-license:

License key of SBC
------------------

.. question:: How do I get a key?
   :name: faq-key
   :for: sbc
   :words: license licence buy price activate student company cle prix acheter obtenir activer

   Open ``Help > License``, press **Ask for a key**, choose academic or company, and send the message that SBC writes for you. The answer brings the
   key: paste it in the same window. The price for a company is not on this site, so ask for it in the message. See :ref:`app-license`.

.. question:: I am a student. Which key do I need?
   :name: faq-student
   :for: sbc
   :words: cle licence license academic university thesis teacher research etudiant universite memoire these enseignant

   The academic one, for one year. It is for courses, theses, papers and research at any institution, not for paid work. The figures have no
   mark. In Africa, a student card or a list signed by the department is enough if you have no e-mail address of your institution.

.. question:: What happens to my projects after the 30 days?
   :name: faq-trial-end
   :for: sbc
   :words: trial expired end lost month essai expire fin perdu

   They stay on your computer, and nothing is deleted. SBC needs a key to open them again. The tables and figures that you exported do not need
   SBC.

.. question:: Can one key work on several computers?
   :name: faq-computers
   :for: sbc
   :words: cle laptop office machine second transfer plusieurs ordinateurs

   Yes. When you ask for the key, choose *Other computers* and write their codes. ``Help > License`` shows the code of each computer.

.. question:: SBC refuses my key. Why?
   :name: faq-key-refused
   :for: sbc
   :words: cle invalid incorrect another computer replaced windows reinstalled refuse invalide

   The key was often copied without its first or last letters: copy it again. If the message says *for another computer*, the computer or its
   Windows changed: press **Ask for a key** to send the new code. :ref:`app-license` explains the other messages.

.. _faq-files:

Field files
-----------

.. question:: Which files can I open?
   :name: faq-formats
   :words: format import Res2dinv RES2DINV dat Syscal ABEM Excel csv pygimli srs bin instrument fichier ouvrir

   Tables in CSV or Excel for all the methods. For lines, also Res2dinv ``.dat``, ``.WDA``, pyGIMLi ``.data`` and ``.ohm``, SimPEG ``.obs``, and
   the ``.bin`` and ``.binx`` files of a Syscal. For SSIP, the ``.SRS`` recordings. The complete lists are in :ref:`field-files` for WATex, and in
   :ref:`app-open` for SBC.

.. question:: My columns are not recognized. What can I do?
   :name: faq-columns
   :words: header names table missing column error colonnes titre tableau reconnu

   In SBC, choose them in the window that opens. In WATex, say which one is which:

   .. code-block:: pycon

      >>> import pandas as pd
      >>> import watex as wx
      >>> field = pd.DataFrame({"no": [0, 10, 20], "value": [120, 80, 95]})
      >>> names = {"no": "station", "value": "resistivity"}
      >>> wx.read_erp(field, columns=names)["resistivity"].tolist()
      [120.0, 80.0, 95.0]

   Usual names, in English or in French, are found without help. See :ref:`field-files`.

.. question:: My depths are twice too large. Why?
   :name: faq-ab2
   :words: AB/2 AB MN double sounding spacing VES IPI2Win profondeur sondage

   Your file probably has the whole distance AB, and it was read as AB/2. In SBC, open the file again and choose *AB and MN* in ``Distances of the
   table``. In WATex, name the column: ``columns={"AB": "ab", "MN": "mn"}``. See :ref:`field-files`.

.. question:: Can I use a French file, with decimal commas?
   :name: faq-comma
   :words: semicolon separator Excel locale virgule point-virgule francais separateur

   Yes. Files with ``;`` between the columns and commas in the numbers are read as they are.

.. question:: How do I add the topography?
   :name: faq-topography
   :words: elevation hill slope altitude GPS relief pente colline topographie

   Prepare a table with the distance and the elevation. In SBC, press **Topography** and open or paste it. In WATex, write
   ``fit("line.dat", topography="elevation.csv")``, with the columns ``x`` and ``elevation``. If your distances come from a tape on the ground,
   read :ref:`app-topography`, because they are longer than on a map.

.. question:: I have no data yet. Can I try?
   :name: faq-examples
   :words: example demo sample dataset tutorial test exemple essayer

   Yes. SBC has ``File > Examples``. In a terminal, :ref:`watex example <cli-example>` writes a file for each command. In Python,
   ``wx.datasets`` has real soundings, profiles and boreholes. The :ref:`examples` show complete studies.

.. question:: Do the programs change my field file?
   :name: faq-original
   :words: overwrite modify raw correct modifier original brut

   No, they only read it. A correction is a step that you choose, and SBC can undo it. Keep the field file all the same.

.. _faq-results:

Results and how sure they are
-----------------------------

.. question:: Can geophysics guarantee water?
   :name: faq-guarantee
   :words: sure certain dry borehole success flow drill garantie eau forage sec debit reussite

   No. It finds the places where water is more likely, and says how sure this is. Only the borehole tells the flow. Compare several places, use two
   methods where you can, and keep the records of the dry boreholes too. :ref:`guide-exploration` ranks sites with the chance of each one.

.. question:: Is a conductive zone water or clay?
   :name: faq-clay
   :words: low resistivity IP chargeability salt argile eau conducteur resistivite polarisation

   The resistivity alone can not say. Measure the chargeability too: clay is usually conductive *and* polarized, and water in sand or in a
   fracture is not. Salt water, metal and leachate can also confuse, so read :ref:`guide-ip-clay` before you decide.

.. question:: How deep does my line or my sounding see?
   :name: faq-depth
   :words: investigation penetration length cable AB depth ERT VES profondeur investigation longueur

   As a first idea, about a fifth of the distance between the two outer electrodes of the longest measurement: some 40 m for 200 m. A
   conductive ground reduces it. For your own line, look at *What the measurements see* in SBC, or the ``coverage`` of
   the section in :ref:`WATex <guide-ert>`. Before the field, :ref:`simulate the survey <guide-survey-design>`.

.. question:: Which RMS is good?
   :name: faq-rms
   :words: misfit error percent fit erreur ajustement pourcentage

   One that is close to the error of the measurements, often 3 to 5%. A smaller one is not always better: the section then follows the noise. Two
   different sections can have the same RMS, so keep only what they both show. See :ref:`guide-ert` and :ref:`app-messages`.

.. question:: My RMS is too high. What can I do?
   :name: faq-rms-high
   :words: misfit bad electrode noise spikes contact clean reject electrode mauvaise bruit nettoyer eleve

   #. Look for bad measurements. They often share one electrode: ``Line > Errors of the measurements`` in SBC, ``ert.plot("misfit")`` in WATex.
   #. Check the topography and the distances.
   #. Correct the data, then invert again: :ref:`app-noisy-line` in SBC, :ref:`guide-processing` in WATex.

   Do not reject good measurements only to lower the number.

.. question:: Why is my section different from the one of RES2DINV?
   :name: faq-res2dinv
   :words: compare software other program different comparer logiciel difference

   Many sections explain the same data, and each program has its own way to choose one. The measured section must be the same, and the main zones must be at the
   same places. The values can differ, above all at depth. :ref:`app-other-software` says how to compare, and :ref:`guide-ert-res2dinv`
   gives the options that come closest.

.. question:: How many layers should I choose for a sounding?
   :name: faq-layers
   :words: VES n_layers number equivalence couches nombre sondage

   Start with 3, then try one more. Keep the smallest number that explains the curve. In WATex, ``VerticalSounding(n_layers="auto")`` chooses it.
   If 3 and 4 layers give two depths for the rock, the data do not decide: see :ref:`app-sounding`.

.. question:: Which array should I use?
   :name: faq-array
   :words: Wenner Schlumberger dipole-dipole pole gradient electrodes dispositif

   Wenner for a noisy place and flat layers, dipole-dipole for fractures and other vertical zones, Schlumberger when you expect both.
   :ref:`arrays` compares all of them.

.. question:: How many boreholes do I need to predict a flow?
   :name: faq-boreholes
   :for: watex
   :words: machine learning training data model classifier forages apprentissage prediction debit

   At least 20, and many more are better. Below about a hundred, use the model to compare sites, not to promise a flow. In the test of
   :ref:`guide-learning-surveys`, the score still grew up to 320 boreholes.

.. question:: Why did my results change after an update?
   :name: faq-changed
   :words: version different old new section resultats changer mise jour

   A new version can improve a calculation. The :ref:`changelog` says it: choose *Since* your version there, and the badge *Enhancement* or *API
   Change*. Write the version in each report. A saved project of SBC keeps its sections until you invert again.

.. _faq-speed:

Speed and memory
----------------

.. question:: The inversion is slow. How can I make it faster?
   :name: faq-slow
   :words: time long wait speed blocks stop lent vite duree attendre

   In SBC, choose *Fast* in *Detail of the blocks*. In WATex, use larger blocks with ``ERT(settings=wx.SectionSettings(block_width=1, cells=2))``: the
   section is a little less exact. ``verbose=1`` shows the progress. For SSIP, use fewer groups of frequencies.

.. question:: There is not enough memory. What can I do?
   :name: faq-memory
   :words: MemoryError RAM crash large long line 3D memoire

   Close the other programs, and choose larger blocks, as in the question above. An inversion in 3D needs the most: see
   :ref:`guide-volume-large`.

.. _faq-figures:

Figures, reports and projects
-----------------------------

.. question:: How do I save a figure for a report or a paper?
   :name: faq-figure
   :words: export image png pdf svg dpi resolution print enregistrer imprimer rapport

   In SBC: ``File > Save the figure``, with 300 dots per inch in PNG, or PDF and SVG. In WATex, ``plot`` returns the axes of Matplotlib:

   .. code-block:: python

      ax = ert.plot()
      ax.figure.savefig("line1.png", dpi=300, bbox_inches="tight")

   See :ref:`app-results` and :ref:`figures-for-a-report`.

.. question:: How do I give the same colors to several sections?
   :name: faq-colors
   :words: scale legend levels compare colorbar couleurs echelle legende

   In SBC, the button **Compare** puts several lines on one page with the same colors: see :ref:`app-compare`. In WATex, use
   :func:`~watex.plot_lines`, or give the same ``levels`` to each ``plot``.

.. question:: Can I export to Excel, Surfer or a GIS?
   :name: faq-export
   :words: QGIS ArcGIS grid csv table Geosoft Paraview exporter tableau SIG

   Yes. In SBC, ``File > Export results`` writes Excel, CSV and files for Surfer, and maps for ArcGIS and Geosoft. In WATex, ``to_frame()`` gives a table
   for Excel or CSV, and :meth:`ERT.save_section <watex.ERT.save_section>` a grid for Surfer. See :ref:`app-results` and
   :ref:`guide-ert-export`.

.. question:: Can SBC write my report?
   :name: faq-report
   :for: sbc
   :words: word docx pdf client document rapport rediger

   Yes: ``File > Write the report`` makes a Word or PDF document with the figures, the tables and the settings. Read it and add your own
   conclusion: :ref:`app-report` says what a client needs.

.. question:: SBC closed by accident. Is my work lost?
   :name: faq-recover
   :for: sbc
   :words: crash recover backup power cut save perdu recuperer sauvegarde panne

   At worst, you lose the last two minutes. Open SBC again and answer **Yes** when it proposes the safety copy, then save it at once. See
   :ref:`app-projects`.

.. question:: A colleague can not open my project. Why?
   :name: faq-share-project
   :for: sbc
   :words: sbc file newer version share send collegue partager envoyer ouvrir

   Their SBC is probably older than yours, and it says *Was saved by a newer SBC*. Give the same version to everybody. The file ``.sbc`` holds all the
   data, so nothing else must be sent.

.. _faq-help:

Help and citation
-----------------

.. question:: How do I cite WATex?
   :name: faq-cite
   :words: citation reference paper bibtex doi article thesis citer

   Kouadio, K. L., Liu, J., Liu, R. (2023). watex: machine learning research in water exploration. *SoftwareX*, 22, 101367.
   https://doi.org/10.1016/j.softx.2023.101367

   ``wx.cite(format="bibtex")`` gives it for BibTeX, and ``wx.cite("erp.anomaly")`` the reference of a method. See :ref:`references`.

.. question:: Where can I ask a question about my code?
   :name: faq-ask
   :words: stackoverflow stack overflow forum community help python question demander poser aide

   Look first on `Stack Overflow <https://stackoverflow.com/search?q=watex>`__, where the answers stay public and help the next person. If yours
   is not there, `ask it <https://stackoverflow.com/questions/ask>`__ with the tag ``python`` and the word *watex* in the title. Give your version, a few
   lines that show the problem, and the whole message.

   Stack Overflow is for code. For a bug, an idea or SBC, use GitHub: see the next question.

.. question:: How do I report a problem or ask for something new?
   :name: faq-report-problem
   :words: bug issue error support contact feature request email aide probleme signaler contacter

   Open an `issue on GitHub <https://github.com/earthai-tech/watex/issues>`__ with what you did, the whole message and your version:
   ``wx.__version__`` for WATex, ``Help > About SBC`` then ``Copy the versions`` for SBC. An issue is public, so leave out private data.
   For the key of SBC, use the address in :ref:`app-license`.

.. question:: Can I add my own method or help with the code?
   :name: faq-contribute
   :for: watex
   :words: contribute plugin plug-in pull request develop contribuer developper

   Yes. A :ref:`plug-in <guide-plugins>` adds your method without a change in WATex. To change WATex itself, read :ref:`contributing`.

.. question:: I used WATex in a paper. Can it be on this site?
   :name: faq-publication
   :words: publication list add article ajouter

   Yes, with pleasure. Open an `issue <https://github.com/earthai-tech/watex/issues>`__ with the DOI, and it will be added to the
   :ref:`publications`.
