# WATex documentation guidelines

These rules say how the documentation of WATex 2.0 is written, illustrated and kept up to date. They are adapted from the pyCSAMT v2 guidelines. The goal is a documentation that is rigorous and reproducible, and that a hydrogeologist, a geophysicist or a student can follow without help.

## 1. Writing style

A page reads as one story. It starts from a question of the field ("How deep is the rock?"), shows the method, gives a result, and says what the result means.

- Explain **why** a method is used, **what** it computes, **how** it works, and **how to read the result**.
- Write titles as short names of what they hold, such as "Choice of the settings". A title is never a question: the question goes in the first sentence. A page under a chapter begins with the short name of its method, such as "ERT: Settings of the inversion".
- Put a new chapter in one of the parts of the user guide (`resistivity_methods`, `polarization_methods`, `modelling`, `hydrogeology`, `prediction`, `automation`), with a row in its table "You want to" in `user_guide/overview.rst`, and add its card to "Methods in pictures" in `examples/index.rst`.
- Link each idea to the next one. Do not create a section for each small idea.
- Do not create sections such as "Mathematical formulation", "Analysis", "Interpretation", "Output" or "Discussion" by habit. Put this content in the text, where the reader needs it.
- Use short sentences and common words. Many readers do not have English as a first language.
- Write the name of the package `WATex` in the text and `watex` in code.

## 2. Terms and glossary

A term used with `` :term:`...` `` must exist in `docs/source/glossary.rst`, with a definition that is clear alone. Link the definition to the page that explains the subject.

Use the glossary for terms that a reader may look up:

- field quantities: apparent resistivity, chargeability, self-potential, drawdown;
- terms of WATex: conductive anomaly, sfi, ohmic area;
- inversion, statistics and machine learning: balanced accuracy, coverage.

Do not add a link only for decoration.

## 3. Equations

Give enough detail for a reader to calculate the result again. Place an equation where the explanation needs it:

1. say which quantity it represents;
2. write the equation;
3. define each symbol, with its unit;
4. say what it means in practice;
5. name the option or the result of WATex that it corresponds to.

A symbol keeps one meaning in a page and, if possible, in all the pages. Leave out an equation that does not help to understand the method.

## 4. Labels of equations

An equation that another page may use has a label. Labels are unique, stable, and start with `eq-`:

```rst
.. math::
   :label: eq-specific-capacity

   C_s = \frac{Q}{s}

The flow for each metre of drawdown, :eq:`eq-specific-capacity`, falls
when the pump runs longer.
```

Write `eq-theis` or `eq-ionic-balance`, not `eq1` or `formula2`. Sphinx numbers the equations.

## 5. Code examples

Write examples as `pycon` sessions, with only the public API:

```rst
.. code-block:: pycon

   >>> import watex as wx
   >>> line = wx.datasets.load_gbalo(line=3)
   >>> erp = wx.ResistivityProfiling(constraints={360: "waste site"}).fit(line)
```

- Follow the pattern of the package: create, `fit`, read the results that end with an underscore.
- Do not use private functions, test helpers, or paths of the repository.
- Use ordinary `python` blocks only for complete scripts, and `bash` for commands.

## 6. Outputs are real, and tested

Show the output of each example, and say what it means in the text after it. Never write an output by hand.

`pytest` runs every `pycon` example of the documentation, and fails if an output is different:

```bash
pytest docs/source/user_guide/hydrogeology/pumping.rst
```

- Round the numbers. This is easier to read, and the same on all computers.
- Use `# doctest: +SKIP` only if an example needs a file or a package that the reader does not have.

## 7. Figures

Save the figures of a page in the folder of its section:

```text
docs/source/images/user_guide/
docs/source/images/theory/
docs/source/images/examples/
```

Show the figure near its example, with a text for readers who cannot see it:

```rst
.. figure:: /images/user_guide/pumping_and_step_tests.png
   :alt: Drawdown against time, and drawdown against flow.
   :align: center
   :width: 95%

   Left: the pumping test and the Theis model. Right: the step test.
```

Follow the plot styles of WATex:

- soundings: AB/2 and resistivity on logarithmic axes, with the grid `"dotted"`; profiles, layer models and columns of the ground: linear axes or a plain light grid, never the grid of the soundings;
- ERT, IP and SIP sections: the style of Res2dinv, with the measured, calculated and model views;
- colors that color-blind readers can separate, except for the usual Res2dinv scale.

## 8. Explain each figure

Say what the reader must see: the pattern, its cause, the quantity behind the colors, and what a problem would look like. Do not write "The results are shown below". Write, for example:

> At 2 m3/h, 82 percent of the drawdown comes from the aquifer. At 8 m3/h only 53 percent does, and the rest is lost in the borehole.

## 9. When WATex has no plot for it

If a drawing helps, write it with Matplotlib. Keep short code in the page and put long code in `docs/scripts/`. This code stays out of the public API, unless it is useful to all users.

## 10. Several figures

Put related views in one figure with `plt.subplots`. The `plot` methods accept `ax`, so they can share a figure. Do not make the reader scroll between images that must be compared.

## 11. Long code

Long code must not fill a page. Put it in `docs/scripts/` and show it with `code-dropdown`, which has the options of `literalinclude` and a `title`:

```rst
.. code-dropdown:: /../scripts/generate_user_guide_pumping.py
   :language: python
   :title: View the script of the figure on this page
```

The path starts from `docs/source`, so `/../scripts/` is `docs/scripts/`.

## 11b. References

A complete reference takes four lines. Show it closed with `paper`, which writes the short name and the DOI, and the rest after a click. `:kind: data` is for a dataset, and `:open:` leaves it open:

```rst
.. paper:: Kouadio et al. (2022)
   :doi: 10.1029/2021WR031623

   Kouadio, K. L., Kouame, L. N., ... (2022). Groundwater flow rate prediction ... *Water Resources Research*, **58**, e2021WR031623.
```

The link to the publication is added by the directive. Say before it, in one sentence, why the reader needs this paper.

The page `resources/publications.rst` uses `publication` instead (`_ext/publication.py`): a card with a picture of WATex or an icon, one sentence, and a button that copies the BibTeX entry. Take the title, the authors and the volume from the DOI. A paper "uses WATex" only when its text names it. Never use a figure of the paper.

## 12. Do not import these scripts

An example must work when it is copied into a notebook, outside the repository. It never imports a file of `docs/scripts/`.

## 13. Data

Say where the data come from, and what they contain.

- **Data of WATex:** use the loaders of `watex.datasets`, and name the place and the survey.
- **Simulated data:** say how they are made and what the true answer is. Fix the seed with `np.random.default_rng(0)` or `random_state=0`.
- **Private data:** field data that are not published in `watex.datasets` never go in the documentation, and neither do figures made from them. A figure can give away a place or a result before its paper is published.

If a method was tested on simulated data only, say so.

## 14. Numbers

A number has a name, a unit and a meaning. Write "misfit of 3.1 percent, close to the error of the measurements", not "3.1". Give the range or the threshold that makes it good or bad, and no more digits than the measurement allows.

A score needs its test. Say if the areas of the test were new to the model, because a random split of close boreholes gives scores that are too good.

## 15. Theory pages

A theory page goes from the physical reason to the assumptions, the equations, their meaning, the options of WATex and the limits of the method. These steps do not need separate headings.

State each assumption that changes the validity of the result, for example:

- horizontal layers (soundings), or a ground that does not change across the line (sections);
- a smooth ground, or one with sharp limits;
- a weak polarization that does not change the current;
- a confined and uniform aquifer without limits (Theis);
- boreholes that are like those the model has seen (prediction).

## 16. Units

| Quantity | Unit |
| --- | --- |
| Distance, depth, AB/2, drawdown | m |
| Resistivity | ohm.m |
| Chargeability | mV/V |
| Phase | mrad, negative when the ground is polarized |
| Self-potential | mV |
| Conductivity of a rock | S/m or mS/m, as the page says |
| Frequency | Hz |
| Flow | m3/h |
| Transmissivity | m2/s |
| Permeability coefficient K | m/s |
| Ions and metals in water | mg/L |

If an argument accepts another unit, give the unit of the input and of the result. The name of a symbol and the name of an option can be different, but say how they are linked.

## 17. Parameters

Do not only list the parameters. For each important one, say what it controls, what happens when it is larger or smaller, its default, and when to change it. For example, `flatness` of `ERT` is 1 by default. More favors horizontal layers, and less favors dikes and fractures.

## 18. Limits and warnings

Write a limit near the method that it concerns. Use `note`, `important` or `warning` for real risks: a sounding over a ground that is not layered, a pumping test in fractured rock, a yield above the tested flow, a prediction far from the known boreholes, a water that was not tested for germs. Do not use them for what is obvious.

## 19. Order of an example

Question, method, example, result, meaning, advice. This order comes from the text, and not from the same headings on each page.

## 20. Use what exists

Before you make an output or a figure, look for one that is still correct. Do not make galleries only to collect figures: a figure stays with its explanation.

## 21. One script for each page

Each page with figures has its own script, named after its section and its page:

```text
docs/scripts/
├── generate_user_guide_ert.py
├── generate_user_guide_pumping.py
├── generate_example_map_of_sites.py
└── generate_theory_polarization.py
```

A script stands alone, even if a few lines are repeated in others: a user who downloads one gets all that the page shows, and nothing else. It has a docstring, uses the public API, fixes its seeds, has functions with clear names, creates its folders, and has no path of your computer. Its `code-dropdown` is at the end of the page.

## 22. Names of images

The name says what the image shows: `pumping_and_step_tests.png`, not `fig1.png` or `new_plot.png`.

## 23. Links

Link instead of repeating: `:term:` for the glossary, `:eq:` for equations, `:ref:` for sections, and `:class:`, `:func:` and `:meth:` for the API. Labels of pages start with `guide-` or `theory-`.

## 24. No code blocks back to back

Two blocks of code never follow each other without text. Join them, or write a sentence that says why the second one comes.

## 25. Citations

- The publication of a method is written once, in its `@register(...)`. The table of the methods, the list of references and `wx.cite("ves.inversion")` all come from it.
- The citation of a dataset is in a `.. dropdown::`, where the data are first used:

```rst
.. dropdown:: Citation of the data
   :animate: fade-in
   :color: secondary

   Kouadio, K. L., Liu, J., Liu, R. (2023). *SoftwareX*, **22**, 101367.
```

Do not cite a paper for something that it does not say.

## 26. Show each capability

A page is not a list of functions. Each capability that it describes has an example that runs. The links to the API are an addition, and never replace the example.

## 27. A new method

A new method is in the documentation in the same pull request as its code:

1. a chapter in `user_guide/`, or a section in an existing one;
2. its script and its figure;
3. its name in `api/index.rst`;
4. its terms in the glossary, and its command: a line in `watex/cli/_main.py`, an example file in `watex/cli/_examples.py`, and a page in one of the parts of `cli/`, with what the command does, how to choose its options, its table and the same in Python. Write only the commands in its `console` blocks: `docs/scripts/generate_cli.py` adds the answers and the figures, and `cli-options` the options;
5. a page or a section in `theory/` if its assumptions need one;
6. a line in `changelog.rst`, that starts with its badge: `|Feature|`, `|New|`, `|Enhancement|`, `|Fix|`, `|API Change|`, `|Deprecated|`, `|Breaking|`, `|Security|`, `|Docs|`, `|Build|` or `|Tests|`. The search and the badges of the page find only the lines that have one, and a test checks it;
7. a few words in the page of the version, in `release_notes/`, if users must know it. A function that replaces one of 0.3 is also in the migration table of the changelog.

The options of a method have their rules in `_parameter_constraints`, and the arguments of a function in `@validate_params` (both from `watex.compat.sklearn`). Do not write these checks by hand. A test fails if an option has no rule.

The code of a method reports its progress with `current_tracker()`, and `verbose` is the last option of its `__init__`. A test checks it for every estimator.

For a new version, also add it to `VERSIONS` in `conf.py`: this is the menu beside the logo. Its `release` and `date` also make the banner at the top of the pages, which links to this version in the changelog and disappears when the reader closes it, or after 60 days. A correction, such as 2.1.1, changes them too. Write the new version at the top of `index.rst` too: a test compares them. On the day of a release, the date replaces "Not released yet" in both pages, and a new page `release_notes/vX.Y.Z.rst` opens for the next version.

When users often ask the same thing, or a message surprises them, add it to `faq.rst` with the directive `question`: a short answer that links to the page with the details. `:words:` has the words that a reader may type and that the text lacks, in English and in French. `:for:` is `watex` or `sbc`, only when the answer is for one of them. Never change the `:name:` of a question, because people share its address.

## 28. Examples and home page

- Each new chapter of the user guide needs its line in `CHAPTERS` of `docs/source/_ext/guide_search.py`: the data that it uses, for the buttons "I have", and its usual words in English and French. Without it, the build stops and names the chapter.
- A chapter of the user guide teaches one method. A page of `examples/` is a complete study that joins several methods, ends with a decision, and has a card in `examples/index.rst`, with two or three figures.
- The cards of `examples/index.rst` come from the directive `example-cards` (`_ext/example_cards.py`): write the title, the page and one sentence. The pictures are the figures of the page and of the pages below it, at most eight, so never list them by hand. The first figure of the page is the cover: choose it well. Each tutorial needs its card too.
- A page of `user_guide/tutorials/` is one step of a complete study with real data that are public. Each tutorial is a folder, with an `index.rst`, an `overview.rst` (paper and data with their license, what you will learn, the steps), one page for each step, and its files in `data/` with a `LICENSE.txt`. The tests run its examples beside a copy of these files. Its figures are in `images/tutorials/<name>/`, and its scripts are `generate_tutorial_<name>.py` and `study_<name>.py`. If the files are not public, as for `ssip` and `chaling`, the overview says it, no page or figure gives a coordinate, and `.gitignore` and `conftest.py` leave the files out.
- The picture at the top of the home page is a landscape, drawn by `docs/source/_static/js/watex-hero.js`: the field, its section, the ranked sites, the borehole and the pump, each one above its step. The step under the mouse gets the light, and the places follow each other when nobody chooses. One model of the ground gives the rock, the section and the water, so change that model and not one drawing alone. Each place must be complete without motion, and its numbers are not those of a real site. The colors of the sky are the `--wx-hero-*` colors of `watex.css`, and the text above stays short.
- The README shows only the name and the logo, in the center: `images/readme/logo-light.webp` and `logo-dark.webp`, from `docs/design/readme-logo.html`. The older `banner-*.webp` stay, because the pages of WATex 2.0 to 2.3 on PyPI load them from here.
- The older banner keeps the surface of `docs/design/watex-2.0-docs-hero.svg`. `docs/scripts/generate_banner.py` cuts it into the layers of `docs/design/banner/`, for `docs/design/readme-banner.html`. The orange line is a real gradient descent from the hill to the lowest point: never draw it by hand.
- The home page shows and links. It does not explain: explanations go to the user guide.
- The five steps of the home page come from `docs/scripts/generate_home_figures.py`. They tell one story, the search for water in the simulated village of "A complete study", and use its files. The first four share one distance axis, and each step has one sentence in `index.rst`. Its numbers are those of "A complete study" and of the drawing: change them together. They are computed by WATex, so run it again when a method changes. An animation must show something of the method, such as the iterations of an inversion. Each drawing must be complete without its animation, for the readers whose system asks for less motion.
- The twenty plots of "Methods Gallery" come from `docs/scripts/generate_home_gallery.py`, and from `docs/scripts/generate_home_gallery_field.py` for those made with open field data. They stay still until the reader chooses one, and only one moves at a time. Each has the label "Field data" or "Simulated", and the reference of open data. For a new plot, take field data that may be public when they exist, and keep five plots in each row.
- Little moves on the home page: the landscape at the top plays once, then stays still. A step of the borehole moves only when the reader chooses it.
- "All the tools" has nine blocks. A block shows its name and one short line, and its links appear when the reader opens it. Put a new tool in the block where a reader would look for it, and keep at most ten links in a block.
- "Proven in the field" and "See it in ten lines" come from `docs/scripts/generate_home_places.py`. A place needs real data, a number that its page also gives, and the reference of the data. Each place is one small card: a picture without axes, one number, one sentence, the link to the study and the one to the paper. The details belong to the study. `save_small` draws `small-<place>.webp`, the answer of WATex, and `small-<place>-check.webp`, the same with what the field showed: under the mouse, the second one comes down over the first. The large pictures `place-<place>*.webp` are in the pages of the studies. So are the figures of the papers, `paper-<place>.webp`, only when their license allows it, such as CC BY: write the number of the figure, the paper and the license under it. The code of "See it in ten lines" runs alone, and `tests/test_home_page.py` checks it. The logos of "Who uses WATex" stay as their institutions made them, on white: add one only when the author confirms the use.

- The section `app/`, named SBC in the menu, is for users of SBC, who may not know Python: no code in it, except to install. Each component of SBC has its own page, in one of the four parts of `app/`, and a row in `app/overview.rst`: a new component needs both. Such a page says what the component is for, shows only this part of the window, lists all that it holds, then explains how to use it. The code of SBC is in the private repository `earthai-tech/sbc`, and its pages stay here: change them for each version of SBC. The scripts of its folder `website` write what comes from SBC, so never edit these files by hand: the pictures of `images/app/`, the picture `sbc.png` of each tutorial, `app/settings.json` for the directive `sbc-settings`, `app/files/license_sbc.txt`, and the logos of `_static/sbc/`. The tests of SBC compare them.

## 29. Sections and themes

Each section is a folder with an `index.rst`, and each part of the user guide too. The `index.rst` holds only its title and its `toctree` with the class `wx-outline`, as in pyCSAMT and scikit-learn: no text, no table and no picture. The `toctree` of a section is numbered, and that of a part inside a section is not, because it takes its numbers from the section. The list stops at the third level, such as 7.2.1: `_ext/guide_outline.py` leaves out the sections below, and keeps the pages of "Detailed guides". Text that explains how a section is organized goes to its `overview.rst`, in a first `toctree` without numbers. The index of the examples is the exception: it shows cards with pictures, and its `toctree` is hidden. The index of the API keeps its tables of names; its search box finds names, descriptions and methods by itself, and `_ext/api_search.py` holds the usual words that a description lacks, such as VES. The index of the user guide also has a video: a link with the class `wx-video` just below the title, which `watex.js` opens in a box over the page. A video stays on YouTube, never in the repository, and nothing is loaded from YouTube before the click. No other page stays at the top of `docs/source`, except the home page. Link to a page with `:ref:` and its label, so that a page can move.

The site uses the PyData theme with the colors of WATex: deep blue `#0a3d56`, water blue `#0b6f94`, aqua `#1b9fd4`, and the orange of the logo `#f7931e`. They are at the top of `docs/source/_static/css/watex.css`, for the light and the dark theme. Do not write a color anywhere else. The right sidebar has the contents of the page and the link to edit it. The card `docs/source/_templates/support-card.html` is only on the `index.rst` of each section; the pages of the API have no right sidebar and use the whole width (`set_right_sidebar` in `conf.py`). Check a new page in both themes and on a phone.

## 30. Last check of a page

- The page starts from a question and reads without a break.
- Terms are defined, and symbols have a unit.
- Equations that are used elsewhere have a label.
- Examples use the public API, show real outputs, and pass `pytest`.
- No two blocks of code follow each other without text.
- Figures are explained, joined when they must be compared, and have a text for `:alt:`.
- The page has its own script, shown at its end.
- Data are named, seeds are fixed, and nothing is private.
- Assumptions, units and limits are written.
- The site builds without a warning: `sphinx-build -W docs/source docs/_build/html`.
