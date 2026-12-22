:html_theme.sidebar_secondary.remove: true

WATex: water exploration in Python
==================================

.. raw:: html

   <div class="wx-home">
   <section class="wx-hero">
     <div class="wx-art" aria-hidden="true">
       <img class="wx-layer wx-map" src="_static/hero/hero-map.svg" alt="">

.. raw:: html
   :file: _static/hero/hero-sites.svg

.. raw:: html

       <div class="wx-lift">
         <img class="wx-layer" src="_static/hero/hero-surface.webp" alt="">

.. raw:: html
   :file: _static/hero/hero-lines.svg

.. raw:: html

       </div>

.. raw:: html
   :file: _static/hero/hero-loose.svg

.. raw:: html

     </div>
     <div class="wx-wrap wx-hero-body">
       <div class="wx-hero-copy">
         <ul class="wx-badges">
           <li>v2.0 in development</li>
           <li>Python 3.11+</li>
           <li>Open source, BSD-3</li>
         </ul>
         <p class="wx-hero-title"><em>Water</em> exploration<br>
           in Python</p>
         <p class="wx-hero-text">Geophysics, machine learning and
           hydrogeology, from field data to decisions, with their
           uncertainty.</p>
         <p class="wx-actions">
           <a class="wx-btn" href="getting_started/quickstart.html">Get
             started <i class="fa-solid fa-arrow-right"
             aria-hidden="true"></i></a>
           <a class="wx-btn wx-btn--plain wx-btn--app"
              href="app/install.html"><img alt=""
              src="_static/logo/sbc-symbol.svg">Download SBC <i
              class="fa-solid fa-download" aria-hidden="true"></i></a>
           <a class="wx-btn wx-btn--plain"
              href="user_guide/index.html"><i class="fa-solid
              fa-book-open" aria-hidden="true"></i> User guide</a>
         </p>
         <div class="wx-install">
           <p class="wx-command"><span aria-hidden="true">$</span>
             <code>pip install <b>watex</b></code>
             <button type="button" data-copy="pip install watex"
                     aria-label="Copy the install command" hidden>Copy</button></p>
           <p class="wx-command-note">This installs version 0.3 until
             2.0 is released. To try 2.0 today:
             <button type="button" data-copy='pip install "git+https://github.com/earthai-tech/watex@v2"'
                     hidden>Copy the 2.0 command</button>
             <a href="install/index.html">or see how</a></p>
         </div>
       </div>
       <nav class="wx-path" aria-label="From the survey to the pump">
         <a class="wx-to-line" href="user_guide/resistivity/profiling.html"><i
            class="fa-solid fa-wave-square" aria-hidden="true"></i><b>Measure</b>
            <span>the field</span></a>
         <a class="wx-to-image" href="user_guide/resistivity/ert.html"><i
            class="fa-solid fa-layer-group" aria-hidden="true"></i><b>Image</b>
            <span>the ground</span></a>
         <a class="wx-to-sites" href="user_guide/prediction/exploration.html"><i
            class="fa-solid fa-location-dot" aria-hidden="true"></i><b>Predict</b>
            <span>the best sites</span></a>
         <a class="wx-to-depth" href="user_guide/resistivity/sounding.html"><i
            class="fa-solid fa-ruler-vertical" aria-hidden="true"></i><b>Drill</b>
            <span>to the right depth</span></a>
         <a class="wx-to-map" href="user_guide/hydrogeology/pumping.html"><i
            class="fa-solid fa-faucet-drip" aria-hidden="true"></i><b>Pump</b>
            <span>and test the yield</span></a>
       </nav>
       <ul class="wx-points">
         <li>
           <div class="wx-mini wx-mini--chips" aria-hidden="true">
             <span>ERT</span><span>VES</span><span>IP</span><span>Learning</span><span>Pumping</span><span>Quality</span></div>
           <b>From the first survey to the water</b>
           <p>Images of the ground, predictions, pumping tests and water
             quality live in one package, and pass their results to each
             other.</p></li>
         <li>
           <div class="wx-mini wx-mini--code" aria-hidden="true"><code>ert
             = wx.<em>ERT</em>()</code><code>ert.<em>fit</em>(line)</code><code>ert.<em>plot</em>()</code></div>
           <b>Learn it once, use it everywhere</b>
           <p>Create, fit, read. Every method follows the same three steps,
             as in scikit-learn.</p></li>
         <li>
           <div class="wx-mini" aria-hidden="true"><svg viewBox="0 0 240 64"
             class="wx-doubt"><path class="wx-doubt-area" d="M20 54C70 54
             82 10 120 10S170 54 220 54Z"/><path class="wx-doubt-axis"
             d="M12 54H228"/><path class="wx-doubt-range" d="M74 54H166M74
             48V60M166 48V60"/><circle cx="120" cy="54" r="5"/></svg></div>
           <b>Results that say how sure they are</b>
           <p>Depths come with their interval, and predictions are tested
             in areas that the model never saw.</p></li>
       </ul>
     </div>
     <button class="wx-still" type="button" hidden>Pause</button>
   </section>

   <section class="wx-band">
     <div class="wx-wrap">
       <h2>What you can do with it</h2>
       <div class="wx-tools">
         <article class="wx-tool">
           <svg viewBox="0 0 260 110" aria-hidden="true">
             <path class="wx-t-soft" d="M0 40Q65 28 130 40T260 38V110H0Z"/>
             <path class="wx-t-fill" d="M0 72Q60 58 118 74L140 110H0ZM150
               110L134 74Q200 60 260 72V110Z"/>
             <path class="wx-t-line" d="M40 34V22M85 32V20M130 38V26M175
               44V32M220 43V31M40 22Q130 2 220 31"/>
             <path class="wx-t-mark" d="M118 74L134 74 150 110H140Z"/>
           </svg>
           <h3>See the ground</h3>
           <p><a href="user_guide/resistivity/profiling.html">Profiles</a>
             <a href="user_guide/resistivity/sounding.html">Soundings</a>
             <a href="user_guide/resistivity/ert.html">ERT</a>
             <a href="user_guide/polarization/ip.html">IP</a>
             <a href="user_guide/polarization/sip.html">SIP</a>
             <a href="user_guide/polarization/self_potential.html">Self-potential</a>
             <a href="user_guide/planning/survey_design.html">Simulation</a>
             <a href="user_guide/planning/petrophysics.html">Rock physics</a></p>
         </article>
         <article class="wx-tool">
           <svg viewBox="0 0 260 110" aria-hidden="true">
             <path class="wx-t-soft" d="M20 92L78 18 246 30 190 100Z"/>
             <path class="wx-t-line" d="M66 78Q88 38 130 42T196 70Q160 92
               118 88T66 78ZM96 74Q108 54 132 56T166 70Q140 80 96 74Z"/>
             <circle class="wx-t-dot" cx="62" cy="54" r="5"/>
             <circle class="wx-t-dot" cx="206" cy="46" r="5"/>
             <circle class="wx-t-dot" cx="180" cy="86" r="5"/>
             <path class="wx-t-mark" d="M132 68C122 52 117 46 117 38A15 15 0
               0 1 147 38C147 46 142 52 132 68Z"/>
           </svg>
           <h3>Learn and predict</h3>
           <p><a href="user_guide/prediction/learning.html">Machine learning</a>
             <a href="user_guide/prediction/uncertainty.html">Uncertainty</a>
             <a href="user_guide/hydrogeology/permeability.html">Permeability</a>
             <a href="user_guide/prediction/exploration.html">Ranked sites</a></p>
         </article>
         <article class="wx-tool">
           <svg viewBox="0 0 260 110" aria-hidden="true">
             <path class="wx-t-soft" d="M0 24H260V110H0Z"/>
             <path class="wx-t-fill" d="M0 48C70 50 112 60 124 92H136C148 60
               190 50 260 48V110H0Z"/>
             <path class="wx-t-line" d="M0 48C70 50 112 60 124 92M136 92C148
               60 190 50 260 48"/>
             <path class="wx-t-mark" d="M124 8H136V104H124Z"/>
           </svg>
           <h3>Manage the water</h3>
           <p><a href="user_guide/hydrogeology/pumping.html">Pumping tests</a>
             <a href="user_guide/hydrogeology/pumping.html#long-term-yield">Safe yield</a>
             <a href="user_guide/hydrogeology/water_quality.html">Water quality</a></p>
         </article>
         <article class="wx-tool">
           <svg viewBox="0 0 260 110" aria-hidden="true">
             <path class="wx-t-line" d="M62 55H100M160 55H198M130 32V14"/>
             <rect class="wx-t-soft" x="14" y="32" width="50" height="46"
                   rx="9"/>
             <rect class="wx-t-fill" x="100" y="32" width="60" height="46"
                   rx="9"/>
             <rect class="wx-t-soft" x="196" y="32" width="50" height="46"
                   rx="9"/>
             <rect class="wx-t-mark" x="117" y="4" width="26" height="22"
                   rx="6"/>
           </svg>
           <h3>Make it yours</h3>
           <p><a href="user_guide/automation/pipeline.html">Pipelines</a>
             <a href="user_guide/automation/plugins.html">Plug-ins</a>
             <a href="api/index.html">API</a></p>
         </article>
       </div>
     </div>
   </section>

   <section class="wx-band wx-band--wash">
     <div class="wx-wrap">
       <h2>From the field to the borehole</h2>
       <p class="wx-lead">Five steps, each computed by WATex and drawn from
         its results.</p>
       <div class="wx-story">
         <div class="wx-steps" role="tablist" aria-orientation="vertical"
              aria-label="From the field to the borehole">
           <button class="wx-step" type="button" role="tab" id="step-profile"
                   aria-controls="scene-profile">
             <b>Choose a station</b>
             <span>The most conductive place of the line is where the rock
              may be broken.</span>
             <i class="wx-progress"></i></button>
           <button class="wx-step" type="button" role="tab" id="step-section"
                   aria-controls="scene-section">
             <b>See under the hill</b>
             <span>The section takes shape from 666 measurements, one
              iteration after the other.</span>
             <i class="wx-progress"></i></button>
           <button class="wx-step" type="button" role="tab" id="step-polarization"
                   aria-controls="scene-polarization">
             <b>Reject the clay</b>
             <span>Both zones conduct the current. Only the clay stores
              charges, so drill the other one.</span>
             <i class="wx-progress"></i></button>
           <button class="wx-step" type="button" role="tab" id="step-map"
                   aria-controls="scene-map">
             <b>Rank the villages</b>
             <span>A model learns from 320 boreholes and gives the order of
              fifty new sites.</span>
             <i class="wx-progress"></i></button>
           <button class="wx-step" type="button" role="tab" id="step-pumping"
                   aria-controls="scene-pumping">
             <b>Set the pump</b>
             <span>The flow of the test empties the borehole too early. A
              smaller one lasts ten years.</span>
             <i class="wx-progress"></i></button>
         </div>
         <div class="wx-stage">
           <figure class="wx-scene" role="tabpanel" id="scene-profile"
                   aria-labelledby="step-profile">

.. raw:: html
   :file: _static/home/story-profile.svg

.. raw:: html

             <figcaption><span>Measured at Gbalo, line 3</span>
               <a href="user_guide/resistivity/profiling.html">Profiles</a></figcaption>
           </figure>
           <figure class="wx-scene" role="tabpanel" id="scene-section"
                   aria-labelledby="step-section">

.. raw:: html
   :file: _static/home/story-section.svg

.. raw:: html

             <figcaption><span>Simulated ground, <code>ERT</code></span>
               <a href="user_guide/resistivity/ert.html">Sections</a></figcaption>
           </figure>
           <figure class="wx-scene" role="tabpanel" id="scene-polarization"
                   aria-labelledby="step-polarization">

.. raw:: html
   :file: _static/home/story-polarization.svg

.. raw:: html

             <figcaption><span>The same ground, <code>IP</code></span>
               <a href="examples/water_or_clay.html">This study</a></figcaption>
           </figure>
           <figure class="wx-scene" role="tabpanel" id="scene-map"
                   aria-labelledby="step-map">

.. raw:: html
   :file: _static/home/story-map.svg

.. raw:: html

             <figcaption><span>Boreholes of Bagoue</span>
               <a href="examples/map_of_sites.html">This study</a></figcaption>
           </figure>
           <figure class="wx-scene" role="tabpanel" id="scene-pumping"
                   aria-labelledby="step-pumping">

.. raw:: html
   :file: _static/home/story-pumping.svg

.. raw:: html

             <figcaption><span>Example test, <code>PumpingTest</code></span>
               <a href="examples/supply_a_village.html">This study</a></figcaption>
           </figure>
           <button class="wx-pause" type="button" hidden>Pause</button>
         </div>
       </div>
     </div>
   </section>

   <section class="wx-band">
     <div class="wx-wrap">
       <h2>One pattern for every method</h2>
       <p class="wx-lead">Create, <code>fit</code>, read the results. The
         outputs below are real: the documentation is run as a test at each
         change of the code.</p>
     </div>

.. container:: wx-try

   .. tab-set::

      .. tab-item:: Choose a station

         .. code-block:: pycon

            >>> import watex as wx
            >>> line = wx.datasets.load_gbalo(line=3)
            >>> erp = wx.ResistivityProfiling(constraints={360: "waste site"})
            >>> print(erp.fit(line).summary())
            Electrical resistivity profiling
              station      320 m
              resistivity  930 ohm.m
              power        30 m
              magnitude    750 ohm.m
              shape        V
              type         NC
              sfi          1.073
              (note: Station 360 is more conductive, but it is within 30 m of a constraint.)

      .. tab-item:: Find the layers

         .. code-block:: pycon

            >>> sounding = wx.datasets.load_boundiali(sounding="SE4")
            >>> ves = wx.VerticalSounding(n_layers=3).fit(sounding)
            >>> print(ves.summary())
            Vertical electrical sounding
              resistivity  123.7, 34.83, 936.2 ohm.m
              thickness    0.8327, 29.25 m
              depth        0.8327, 30.08 m
              misfit       2.331 %
              ohmic_area   571 ohm.m2
              ohmic_ratio  0.09438
              (layer 1: 95% interval 108 to 142 ohm.m, 0.746 to 0.929 m thick)
              (layer 2: 95% interval 32.4 to 37.5 ohm.m, 24.7 to 34.7 m thick)
              (layer 3: 95% interval 160 to 5490 ohm.m)

      .. tab-item:: Test a survey

         .. code-block:: pycon

            >>> plan = wx.make_survey("wenner", n_electrodes=24, spacing=5)
            >>> mesh = wx.Mesh2D.from_survey(plan)
            >>> rho = mesh.fill(300)
            >>> rho[mesh.box(depth=(0, 5))] = 50
            >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
            >>> print(wx.ERT().fit(line).summary())
            Electrical resistivity tomography
              misfit      2.765 %
              abs_error   2.407 %
              n_data      54
              n_doubtful  2
              n_iter      6

      .. tab-item:: Chain the steps

         .. code-block:: pycon

            >>> def cut_peaks(profile):
            ...     rho = profile["resistivity"]
            ...     profile["resistivity"] = rho.clip(upper=1500)
            ...     return profile
            >>> line = wx.datasets.load_gbalo(line=3)
            >>> pipeline = wx.SurveyPipeline([cut_peaks, "erp"]).fit(line)
            >>> pipeline.station_, pipeline.fit_log_
            (360.0, ["Step 'cut_peaks' was applied."])

.. raw:: html

   </section>

   <section class="wx-band wx-band--wash">
     <div class="wx-wrap">
       <div class="wx-columns">
         <div><h3>Learn</h3><ul>
           <li><a href="getting_started/quickstart.html">A first
             study</a></li>
           <li><a href="getting_started/field_files.html">Read your
             files</a></li>
           <li><a href="examples/index.html">Examples</a></li></ul></div>
         <div><h3>Understand</h3><ul>
           <li><a href="theory/index.html">Scientific background</a></li>
           <li><a href="resources/glossary.html">Glossary</a></li>
           <li><a href="resources/references.html">References</a></li></ul></div>
         <div><h3>Look up</h3><ul>
           <li><a href="api/index.html">API reference</a></li>
           <li><a href="theory/methods.html">Assumptions of
             each method</a></li>
           <li><a href="release_notes/index.html">Release notes</a></li>
           <li><a href="release_notes/changelog.html">Changelog</a></li>
           </ul></div>
         <div><h3>Extend</h3><ul>
           <li><a href="user_guide/automation/pipeline.html">Pipelines</a></li>
           <li><a href="user_guide/automation/plugins.html">Plug-ins</a></li>
           <li><a href="development/index.html">Development</a></li>
           </ul></div>
       </div>
       <p class="wx-cite">WATex in your research? Cite Kouadio, Liu and Liu
         (2023), <em>SoftwareX</em>,
         <a href="https://doi.org/10.1016/j.softx.2023.101367">doi:10.1016/j.softx.2023.101367</a>.
         Version 2.0 is in development and can still change.</p>
     </div>
   </section>
   </div>

.. toctree::
   :hidden:
   :maxdepth: 2

   Install <install/index>
   API <api/index>
   User Guide <user_guide/index>
   Examples <examples/index>
   CLI <cli/index>
   App <app/index>
   Theory <theory/index>
   Development <development/index>
   Release notes <release_notes/index>
   Resources <resources/index>
