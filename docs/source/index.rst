:html_theme.sidebar_secondary.remove: true

WATex: water exploration in Python
==================================

.. raw:: html

   <div class="wx-home">
   <section class="wx-hero">
     <div class="wx-wrap wx-hero-body">
       <div class="wx-hero-copy">
         <ul class="wx-badges">
           <li>Version 2.3</li>
           <li>Python 3.11+</li>
           <li>Open source, BSD-3</li>
         </ul>
         <p class="wx-hero-title"><em>water</em> exploration in
           Python</p>
         <p class="wx-hero-text">Geophysics, machine learning and
           hydrogeology, from field data to decisions, with their
           uncertainty.</p>
         <div class="wx-start">
         <p class="wx-actions">
           <a class="wx-btn" href="getting_started/quickstart.html">Get
             started <i class="fa-solid fa-arrow-right"
             aria-hidden="true"></i></a>
           <a class="wx-btn wx-btn--plain wx-btn--app"
              href="app/start/install.html#app-install-windows"><img alt=""
              src="_static/sbc/sbc-cube.svg">Download SBC <i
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
         </div>
         </div>
       </div>
       <canvas class="wx-land" aria-hidden="true"></canvas>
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
         <li><i class="fa-solid fa-droplet" aria-hidden="true"></i>
           <div><b>From the first survey to the water</b>
           <p>Images, predictions, pumping tests and water quality work
             together.</p></div></li>
         <li><i class="fa-solid fa-repeat" aria-hidden="true"></i>
           <div><b>Learn it once, use it everywhere</b>
           <p>Create, fit, read: every method works like
             scikit-learn.</p></div></li>
         <li><i class="fa-solid fa-bullseye" aria-hidden="true"></i>
           <div><b>Results that say how sure they are</b>
           <p>Depths have intervals, and predictions are tested in new
             areas.</p></div></li>
       </ul>
     </div>
     <button class="wx-still" type="button" hidden>Pause</button>
   </section>

   <section class="wx-band">
     <div class="wx-wrap">
       <h2>All the tools for a water study</h2>
       <div class="wx-tools">
         <article class="wx-tool">
           <svg preserveAspectRatio="xMidYMid slice" viewBox="0 0 100 200"
                aria-hidden="true">
             <path class="wx-t-soft" d="M0 62H100V200H0Z"/>
             <path class="wx-t-line" d="M0 62H100M14 62V46M38 62V46M62
               62V46M86 62V46"/>
             <circle class="wx-t-dot" cx="26" cy="86" r="5"/>
             <circle class="wx-t-dot" cx="50" cy="86" r="5"/>
             <circle class="wx-t-dot" cx="74" cy="86" r="5"/>
             <circle class="wx-t-dot" cx="38" cy="112" r="5"/>
             <circle class="wx-t-dot" cx="62" cy="112" r="5"/>
             <circle class="wx-t-mark" cx="50" cy="138" r="7"/>
           </svg>
           <h3>Plan the survey</h3>
           <p class="wx-tool-line">Try a line before the field.</p>
           <p><a href="user_guide/planning/survey_design.html">Simulation</a>
             <a href="user_guide/planning/petrophysics.html">Rock physics</a>
             <a href="user_guide/planning/solvers.html">Solvers</a></p>
         </article>
         <article class="wx-tool">
           <svg preserveAspectRatio="xMidYMid slice" viewBox="0 0 100 200"
                aria-hidden="true">
             <path class="wx-t-soft" d="M0 120C24 116 34 92 52 98S80 134 100
               124V200H0Z"/>
             <path class="wx-t-line" d="M0 120C24 116 34 92 52 98S80 134 100
               124M66 62V94"/>
             <circle class="wx-t-dot" cx="14" cy="117" r="5"/>
             <circle class="wx-t-dot" cx="40" cy="98" r="5"/>
             <circle class="wx-t-dot" cx="90" cy="126" r="5"/>
             <circle class="wx-t-mark" cx="66" cy="50" r="7"/>
           </svg>
           <h3>Prepare the data</h3>
           <p class="wx-tool-line">Correct and check the readings.</p>
           <p><a href="user_guide/processing/index.html">Processing</a>
             <a href="user_guide/processing/statistics.html">Statistics</a>
             <a href="user_guide/processing/decays.html">Decay curves</a></p>
         </article>
         <article class="wx-tool">
           <svg preserveAspectRatio="xMidYMid slice" viewBox="0 0 100 200"
                aria-hidden="true">
             <path class="wx-t-soft" d="M0 62Q30 50 60 60T100 58V200H0Z"/>
             <path class="wx-t-fill" d="M0 112Q24 98 46 110L62 200H0ZM74
               200L58 110Q80 98 100 108V200Z"/>
             <path class="wx-t-line" d="M14 57V42M38 53V38M62 60V44M86
               61V45M14 42Q50 14 86 45"/>
             <path class="wx-t-mark" d="M46 110L58 110 74 200H62Z"/>
           </svg>
           <h3>See the ground</h3>
           <p class="wx-tool-line">Layers, sections and bodies.</p>
           <p><a href="user_guide/resistivity/profiling.html">Profiles</a>
             <a href="user_guide/resistivity/sounding.html">Soundings</a>
             <a href="user_guide/resistivity/ert.html">ERT</a>
             <a href="user_guide/polarization/ip.html">IP</a>
             <a href="user_guide/polarization/sip.html">SIP</a>
             <a href="user_guide/polarization/ssip.html">SSIP</a>
             <a href="user_guide/polarization/self_potential.html">SP</a>
             <a href="user_guide/resistivity/view3d.html">3D</a></p>
         </article>
         <article class="wx-tool">
           <svg preserveAspectRatio="xMidYMid slice" viewBox="0 0 260 110" aria-hidden="true">
             <path class="wx-t-soft" d="M20 92L78 18 246 30 190 100Z"/>
             <path class="wx-t-line" d="M66 78Q88 38 130 42T196 70Q160 92
               118 88T66 78ZM96 74Q108 54 132 56T166 70Q140 80 96 74Z"/>
             <circle class="wx-t-dot" cx="62" cy="54" r="5"/>
             <circle class="wx-t-dot" cx="206" cy="46" r="5"/>
             <circle class="wx-t-dot" cx="180" cy="86" r="5"/>
             <path class="wx-t-mark" d="M132 68C122 52 117 46 117 38A15 15 0
               0 1 147 38C147 46 142 52 132 68Z"/>
           </svg>
           <h3>Choose the site</h3>
           <p class="wx-tool-line">Rank the places before you drill.</p>
           <p><a href="user_guide/prediction/learning.html">Machine learning</a>
             <a href="user_guide/prediction/uncertainty.html">Uncertainty</a>
             <a href="user_guide/prediction/exploration.html">Ranked sites</a></p>
         </article>
         <article class="wx-tool">
           <svg preserveAspectRatio="xMidYMid slice" viewBox="0 0 260 110" aria-hidden="true">
             <path class="wx-t-soft" d="M0 24H260V110H0Z"/>
             <path class="wx-t-fill" d="M0 48C70 50 112 60 124 92H136C148 60
               190 50 260 48V110H0Z"/>
             <path class="wx-t-line" d="M0 48C70 50 112 60 124 92M136 92C148
               60 190 50 260 48"/>
             <path class="wx-t-mark" d="M124 8H136V104H124Z"/>
           </svg>
           <h3>Manage the water</h3>
           <p class="wx-tool-line">From the test to the village.</p>
           <p><a href="user_guide/hydrogeology/pumping.html">Pumping tests</a>
             <a href="user_guide/hydrogeology/pumping.html#long-term-yield">Safe yield</a>
             <a href="user_guide/hydrogeology/permeability.html">Permeability</a>
             <a href="user_guide/hydrogeology/water_quality.html">Quality</a>
             <a href="user_guide/hydrogeology/supply.html">Supply</a></p>
         </article>
         <article class="wx-tool">
           <svg preserveAspectRatio="xMidYMid slice" viewBox="0 0 260 110" aria-hidden="true">
             <path class="wx-t-soft" d="M0 0H260V110H0Z"/>
             <path class="wx-t-fill" d="M112 0C100 34 176 44 150 74 138 90
               120 98 116 110H196C200 92 214 84 214 64 214 36 140 26 146
               0Z"/>
             <path class="wx-t-line" d="M30 8C52 34 84 36 128 38M246 20C226
               40 220 42 200 44"/>
             <circle class="wx-t-mark" cx="142" cy="94" r="6"/>
           </svg>
           <h3>Follow the rivers</h3>
           <p class="wx-tool-line">What the water carries.</p>
           <p><a href="user_guide/rivers/suspended_matter.html">Suspended matter</a>
             <a href="user_guide/rivers/contaminants.html">Contaminants</a>
             <a href="user_guide/rivers/budget.html">Budget</a></p>
         </article>
       </div>
       <p class="wx-tools-end"><b>Work your way:</b>
         <a href="user_guide/automation/pipeline.html">Pipelines</a>
         <a href="user_guide/automation/plugins.html">Plug-ins</a>
         <a href="cli/index.html">Terminal</a>
         <a href="app/index.html">SBC, without code</a>
         <a href="api/index.html">API</a></p>
     </div>
   </section>

   <section class="wx-band wx-band--wash">
     <div class="wx-wrap">
       <h2>Turn the ground in 3D</h2>
       <p class="wx-lead">Seven simulated lines at their places. One line of code
         saves such a page: anyone can open it, without internet and without
         WATex.</p>
       <figure class="wx-turn">
         <div class="wx-turn-view">
           <img src="_static/home/view3d.webp" width="1300" height="832"
                loading="lazy" alt="Seven resistivity sections in three
                dimensions. One of them crosses the six others.">
           <button class="wx-turn-start" type="button" hidden><i
             class="fa-solid fa-hand-pointer" aria-hidden="true"></i>
             Turn it yourself</button>
         </div>
         <figcaption>
           <span class="wx-turn-switch" role="group" aria-label="Sections">
             <a href="_static/view3d/parallel_resistivity.html"
                aria-current="true">Resistivity</a>
             <a href="_static/view3d/parallel_chargeability.html">Chargeability</a></span>
           <code>wx.View3D(lines).save("lines.html")</code>
           <span><a href="user_guide/resistivity/view3d.html">How to make it</a>
             <a href="examples/parallel_lines.html">The study of these lines</a></span>
         </figcaption>
       </figure>
     </div>
   </section>

   <section class="wx-band">
     <div class="wx-wrap">
       <h2>From the field to the borehole</h2>
       <p class="wx-lead">One village, money for one borehole. The ground is
         simulated, and WATex computes each step.</p>
       <div class="wx-story">
         <div class="wx-steps" role="tablist" aria-orientation="vertical"
              aria-label="From the field to the borehole">
           <button class="wx-step" type="button" role="tab" id="step-profile"
                   aria-controls="scene-profile">
             <b>Choose a station</b>
             <span>The profile alone chooses its lowest value, at 70 m.</span>
             <i class="wx-progress"></i></button>
           <button class="wx-step" type="button" role="tab" id="step-section"
                   aria-controls="scene-section">
             <b>See under the line</b>
             <span>The section shows a second conductive zone, that the profile had hardly seen.</span>
             <i class="wx-progress"></i></button>
           <button class="wx-step" type="button" role="tab" id="step-polarization"
                   aria-controls="scene-polarization">
             <b>Reject the clay</b>
             <span>Both zones conduct the current. Only the clay stores charges.</span>
             <i class="wx-progress"></i></button>
           <button class="wx-step" type="button" role="tab" id="step-borehole"
                   aria-controls="scene-borehole">
             <b>Drill in the rock</b>
             <span>The borehole meets the fracture, and the water rises. The dashed lines are the true ground.</span>
             <i class="wx-progress"></i></button>
           <button class="wx-step" type="button" role="tab" id="step-pumping"
                   aria-controls="scene-pumping">
             <b>Set the pump</b>
             <span>The flow of the test empties the borehole in days. A smaller one lasts ten years.</span>
             <i class="wx-progress"></i></button>
         </div>
         <div class="wx-stage">
           <figure class="wx-scene" role="tabpanel" id="scene-profile"
                   aria-labelledby="step-profile">

.. raw:: html
   :file: _static/home/story-profile.svg

.. raw:: html

             <figcaption><span>A simulated village</span>
               <a href="app/start/study.html">The whole study</a></figcaption>
           </figure>
           <figure class="wx-scene" role="tabpanel" id="scene-section"
                   aria-labelledby="step-section">

.. raw:: html
   :file: _static/home/story-section.svg

.. raw:: html

             <figcaption><span>666 measurements, <code>ERT</code></span>
               <a href="user_guide/resistivity/ert.html">Sections</a></figcaption>
           </figure>
           <figure class="wx-scene" role="tabpanel" id="scene-polarization"
                   aria-labelledby="step-polarization">

.. raw:: html
   :file: _static/home/story-polarization.svg

.. raw:: html

             <figcaption><span>The same line, <code>IP</code></span>
               <a href="user_guide/polarization/ip.html">Polarization</a></figcaption>
           </figure>
           <figure class="wx-scene" role="tabpanel" id="scene-borehole"
                   aria-labelledby="step-borehole">

.. raw:: html
   :file: _static/home/story-borehole.svg

.. raw:: html

             <figcaption><span>The ground of the simulation</span>
               <a href="app/start/study.html">The whole study</a></figcaption>
           </figure>
           <figure class="wx-scene" role="tabpanel" id="scene-pumping"
                   aria-labelledby="step-pumping">

.. raw:: html
   :file: _static/home/story-pumping.svg

.. raw:: html

             <figcaption><span>Simulated test, <code>PumpingTest</code></span>
               <a href="user_guide/hydrogeology/pumping.html">Pumping tests</a></figcaption>
           </figure>
           <button class="wx-pause" type="button" hidden>Pause</button>
         </div>
       </div>
     </div>
   </section>

   <section class="wx-band wx-band--wash">
     <div class="wx-wrap">
       <h2>Methods Gallery</h2>
       <p class="wx-lead">Twelve plots, computed by WATex. Press the button of a
         plot to see it move, or its title to see how it is made.</p>
       <div class="wx-shows">
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-sounding.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Find the layers"></button>
           <h3><a href="user_guide/resistivity/sounding.html">Find the layers</a></h3>
           <p>Measured at Boundiali. The rock comes with its interval.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-salt.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Follow the salt"></button>
           <h3><a href="examples/salt_near_a_borehole.html">Follow the salt</a></h3>
           <p>Simulated years. The front moves, and the date follows.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-frequencies.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Change the frequency"></button>
           <h3><a href="user_guide/polarization/sip.html">Change the frequency</a></h3>
           <p>Simulated ground. Each zone answers at its own frequency.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-leak.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Locate a leak"></button>
           <h3><a href="examples/leak_of_a_dam.html">Locate a leak</a></h3>
           <p>Simulated dam. The voltage tells the leak from the repair.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-waters.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Compare the waters"></button>
           <h3><a href="user_guide/hydrogeology/water_quality.html">Compare the waters</a></h3>
           <p>Example analyses. Each water finds its place.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-predictions.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Check the predictions"></button>
           <h3><a href="user_guide/prediction/uncertainty.html">Check the predictions</a></h3>
           <p>Boreholes of Bagoue. The dots are the real flows.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-map.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Rank the villages"></button>
           <h3><a href="examples/map_of_sites.html">Rank the villages</a></h3>
           <p>Boreholes of Bagoue. A model gives the order of fifty new sites.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-survey.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Try a survey first"></button>
           <h3><a href="user_guide/planning/survey_design.html">Try a survey first</a></h3>
           <p>Simulated ground. The line sees the zone before you go to the field.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-reserve.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Estimate the reserve"></button>
           <h3><a href="examples/volume_of_water.html">Estimate the reserve</a></h3>
           <p>Simulated valley. The section gives a volume, with its range.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-cleaning.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Clean a bad line"></button>
           <h3><a href="user_guide/processing/lines.html">Clean a bad line</a></h3>
           <p>Simulated line. Most of the false bodies go away with the bad electrode.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-ore.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Aim at the ore"></button>
           <h3><a href="user_guide/tutorials/ore/model.html">Aim at the ore</a></h3>
           <p>Simulated deposit. The borehole meets the ore where the model said.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-river.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Weigh the river"></button>
           <h3><a href="user_guide/tutorials/mara/index.html">Weigh the river</a></h3>
           <p>Mara River, in Kenya. Ten weeks move 40,000 tonnes of soil.</p></article>
       </div>
     </div>
   </section>

   <section class="wx-band">
     <div class="wx-wrap">
       <h2>Proven in the field</h2>
       <p class="wx-lead">Four real places. Each result was compared with
         boreholes, with digging or with a published study.</p>
       <div class="wx-places">
       <div class="wx-place-tabs" role="tablist" aria-label="Places" hidden>
         <button class="wx-place-tab" type="button" role="tab"
                 id="tab-chaling" aria-controls="place-chaling"><b>Chaling</b>
           <span>China</span></button>
         <button class="wx-place-tab" type="button" role="tab"
                 id="tab-bagoue" aria-controls="place-bagoue"><b>Bagoue</b>
           <span>Côte d'Ivoire</span></button>
         <button class="wx-place-tab" type="button" role="tab"
                 id="tab-baohuashan" aria-controls="place-baohuashan"><b>Baohuashan</b>
           <span>China</span></button>
         <button class="wx-place-tab" type="button" role="tab"
                 id="tab-mara" aria-controls="place-mara"><b>Mara River</b>
           <span>Kenya</span></button>
       </div>
       <article class="wx-place" role="tabpanel" id="place-chaling"
                aria-labelledby="tab-chaling">
         <figure class="wx-place-figure">
           <div class="wx-place-views">
             <img src="_static/home/place-chaling.webp" width="1360" height="880"
                  loading="lazy" alt="Section of the unusual ground under a valley, with the torn membrane between two blue zones.">
             <img src="_static/home/place-chaling-3d.webp" width="1360" height="880"
                  loading="lazy" alt="Twelve resistivity sections at their places in a valley, and the volume between them.">
           </div>
           <figcaption>
             <span class="wx-place-switch" role="group" aria-label="Picture" hidden>
               <button type="button" aria-pressed="true">The leak</button>
               <button type="button" aria-pressed="false">In 3D</button></span>
             <span class="wx-place-credits"><span>Line G2010, drawn by WATex with <a
               href="user_guide/resistivity/anomalies.html">MADF</a>. Blue is unusual, gray is usual</span>
             <span>Twelve lines with the hills, joined in one model. Blue is the wet waste</span></span>
           </figcaption>
         </figure>
         <div class="wx-place-text">
           <p class="wx-place-where"><i class="fa-solid fa-location-dot"
              aria-hidden="true"></i> Chaling, China</p>
           <h3>A leak under a landfill</h3>
           <p>Three detectors of machine learning look for what is unusual under the landfill. Digging then found the torn membrane, between the two largest zones.</p>
           <p class="wx-place-number"><b>25 m</b> <span>between the point that the study proposed and the torn membrane, which was then found by digging</span></p>
           <p class="wx-place-end"><a href="user_guide/tutorials/chaling/index.html">Read the study <i
              class="fa-solid fa-arrow-right" aria-hidden="true"></i></a>
             <span>Field data: Liu et al., 2024</span></p>
         </div>
       </article>
       <article class="wx-place" role="tabpanel" id="place-bagoue"
                aria-labelledby="tab-bagoue">
         <img src="_static/home/place-bagoue.webp" width="1360" height="880"
              loading="lazy" alt="Predicted flow against measured flow of 431 boreholes.">
         <div class="wx-place-text">
           <p class="wx-place-where"><i class="fa-solid fa-location-dot"
              aria-hidden="true"></i> Bagoue, Côte d'Ivoire</p>
           <h3>The flow before the drilling</h3>
           <p>Half of the boreholes of this region give too little water. A model learns from them, with only what is measured before the drilling.</p>
           <p class="wx-place-number"><b>8 of 10</b> <span>hidden boreholes in the right class: under or over 1 m³ per hour</span></p>
           <p class="wx-place-end"><a href="user_guide/tutorials/bagoue/index.html">Read the study <i
              class="fa-solid fa-arrow-right" aria-hidden="true"></i></a>
             <span>Field data: Kouadio et al., 2022</span></p>
         </div>
       </article>
       <article class="wx-place" role="tabpanel" id="place-baohuashan"
                aria-labelledby="tab-baohuashan">
         <figure class="wx-place-figure">
           <div class="wx-place-views">
             <img src="_static/home/place-baohuashan.webp" width="1360" height="880"
                  loading="lazy" alt="Section of the polarization, with two boreholes and their copper.">
             <img src="_static/home/paper-baohuashan.webp" width="1657" height="1432"
                  loading="lazy" alt="Figure of the paper: the rocks and the bodies of copper and molybdenum ore along three boreholes.">
           </div>
           <figcaption>
             <span class="wx-place-switch" role="group" aria-label="Picture" hidden>
               <button type="button" aria-pressed="true">WATex</button>
               <button type="button" aria-pressed="false">The paper</button></span>
             <span class="wx-place-credits"><span>Drawn by WATex from the data of the paper</span>
             <span>Figure 14 of <a
               href="https://doi.org/10.1016/j.oregeorev.2026.107690">Kouabena et al., 2026</a>, <a
               href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Red is the rich copper ore</span></span>
           </figcaption>
         </figure>
         <div class="wx-place-text">
           <p class="wx-place-where"><i class="fa-solid fa-location-dot"
              aria-hidden="true"></i> Baohuashan, China</p>
           <h3>Copper under the hills</h3>
           <p>The ore conducts no better than the rock around it, so resistivity misses it. But its small grains of sulfide polarize the rock.</p>
           <p class="wx-place-number"><b>63%</b> <span>of the ground beside the copper of two boreholes is polarized, against 27% elsewhere</span></p>
           <p class="wx-place-end"><a href="user_guide/tutorials/ssip/index.html">Read the study <i
              class="fa-solid fa-arrow-right" aria-hidden="true"></i></a>
             <span>Field data: Kouabena et al., 2026</span></p>
         </div>
       </article>
       <article class="wx-place" role="tabpanel" id="place-mara"
                aria-labelledby="tab-mara">
         <figure class="wx-place-figure">
           <div class="wx-place-views">
             <img src="_static/home/place-mara.webp" width="1360" height="880"
                  loading="lazy" alt="Suspended matter at two bridges: higher after the grassland than after the forest.">
             <img src="_static/home/paper-mara.webp" width="1578" height="1133"
                  loading="lazy" alt="Figure of the paper: the soil carried each month at two bridges, Emarti after the forest and NMB after the grassland. NMB is higher in almost every month.">
           </div>
           <figcaption>
             <span class="wx-place-switch" role="group" aria-label="Picture" hidden>
               <button type="button" aria-pressed="true">WATex</button>
               <button type="button" aria-pressed="false">The paper</button></span>
             <span class="wx-place-credits"><span>Drawn by WATex from the data of the paper</span>
             <span>Figure 7 of <a
               href="https://doi.org/10.1371/journal.pone.0192828">Dutton et al., 2018</a>, <a
               href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Emarti is after the forest, NMB after the grassland</span></span>
           </figcaption>
         </figure>
         <div class="wx-place-text">
           <p class="wx-place-where"><i class="fa-solid fa-location-dot"
              aria-hidden="true"></i> Mara River, Kenya</p>
           <h3>Where the soil comes from</h3>
           <p>The forest upstream was the suspect. Two bridges, with a sensor each, tell another story.</p>
           <p class="wx-place-number"><b>2/3</b> <span>of the soil in the river comes from the dry grassland, as in the published study</span></p>
           <p class="wx-place-end"><a href="user_guide/tutorials/mara/index.html">Read the study <i
              class="fa-solid fa-arrow-right" aria-hidden="true"></i></a>
             <span>Field data: Dutton et al., 2018</span></p>
         </div>
       </article>
       </div>
     </div>
   </section>

   <section class="wx-band wx-band--wash">
     <div class="wx-wrap">
       <h2>See it in ten lines</h2>
       <p class="wx-lead">Hide a fracture in the rock, measure it, and find
         it again. Copy the code: it needs no file.</p>
       <div class="wx-short">
         <div class="wx-short-code">

.. raw:: html
   :file: _static/home/short-code.html

.. raw:: html

         </div>
         <figure class="wx-short-figure">
           <img src="_static/home/short-code.webp" width="1320" height="660"
                loading="lazy" alt="The section of the ten lines: the
                fracture is the blue zone between 70 and 85 m.">
           <figcaption>The fracture comes back at its place, from 70 to
             85 m.</figcaption>
         </figure>
         <p class="wx-short-own"><b>With your own line, two are enough:</b>
           <code>import watex as wx</code>
           <code>wx.ERT().fit("line.dat").plot("section")</code>
           <a href="getting_started/field_files.html">Files that WATex
             reads</a></p>
       </div>
     </div>
   </section>

   <section class="wx-band">
     <div class="wx-wrap">
       <h2>Who uses WATex</h2>
       <p class="wx-lead">Born in a university in China, at work today for
         the water of Africa.</p>
       <ol class="wx-users">
         <li><a class="wx-flip" href="https://www.zju.edu.cn"
           aria-label="Zhejiang University. 2022: The first WATex"><span class="wx-flip-card">
           <span class="wx-flip-front">

.. raw:: html
   :file: _static/home/logos/zju.svg

.. raw:: html

   </span>
     <span class="wx-flip-back"><small>2022</small> The first WATex</span>
     </span></a>
     <a class="wx-user-name" href="https://www.zju.edu.cn">Zhejiang University</a>
     <span class="wx-user-where">Hangzhou, China</span></li>
     <li><a class="wx-flip" href="https://www.csu.edu.cn"
       aria-label="Central South University. 2023: WATex grows"><span class="wx-flip-card">
       <span class="wx-flip-front">

.. raw:: html
   :file: _static/home/logos/csu.svg

.. raw:: html

   </span>
     <span class="wx-flip-back"><small>2023</small> WATex grows</span>
     </span></a>
     <a class="wx-user-name" href="https://www.csu.edu.cn">Central South University</a>
     <span class="wx-user-where">Changsha, China</span></li>
     <li><a class="wx-flip" href="https://univ-fhb.edu.ci/"
       aria-label="Université Félix Houphouët-Boigny. Since 2024: WATex comes to Africa"><span class="wx-flip-card">
       <span class="wx-flip-front">

.. raw:: html
   :file: _static/home/logos/ufhb.svg

.. raw:: html

   </span>
     <span class="wx-flip-back"><small>Since 2024</small> WATex comes to Africa</span>
     </span></a>
     <a class="wx-user-name" href="https://univ-fhb.edu.ci/">Université Félix Houphouët-Boigny</a>
     <span class="wx-user-where">Abidjan, Côte d'Ivoire</span></li>
     <li><a class="wx-flip" href="https://inphb.edu.ci/"
       aria-label="INP-HB. Today: WATex 2 is here"><span class="wx-flip-card">
       <span class="wx-flip-front">

.. raw:: html
   :file: _static/home/logos/inphb.svg

.. raw:: html

   </span>
     <span class="wx-flip-back"><small>Today</small> WATex 2 is here</span>
     </span></a>
     <a class="wx-user-name" href="https://inphb.edu.ci/">INP-HB</a>
     <span class="wx-user-where">Yamoussoukro, Côte d'Ivoire</span></li>
   </ol>
       <div class="wx-uses">
         <article class="wx-use">
           <a class="wx-use-logo" href="https://www.water4all-africa.org/"><img
              src="_static/home/logos/water4all.svg" loading="lazy"
              alt="WATER4ALL-Africa"></a>
           <p>An open platform for the water points of Africa. WATex supports
             it, and its project <a
             href="https://www.water4all-africa.org/en/projects/anticip-eau-ci">ANTICIP-EAU-CI</a>
             in Côte d'Ivoire.
             <a href="user_guide/hydrogeology/water4all.html">See how they
             work together</a></p>
         </article>
         <section class="wx-papers" aria-label="Published research">
           <div class="wx-papers-head">
             <h3>Published research</h3>
             <button type="button" data-paper="-1" hidden
                     aria-label="Previous paper"><i
               class="fa-solid fa-chevron-left"
               aria-hidden="true"></i></button>
             <button type="button" data-paper="0" hidden
                     aria-label="Stop the papers"><i
               class="fa-solid fa-pause" aria-hidden="true"></i></button>
             <button type="button" data-paper="1" hidden
                     aria-label="Next paper"><i
               class="fa-solid fa-chevron-right"
               aria-hidden="true"></i></button>
           </div>
           <div class="wx-papers-window"><ul class="wx-papers-row">
             <li class="wx-paper-card">
               <p class="wx-paper-when"><b>2026</b> <em>Natural Resources Research</em></p>
               <h4><a href="https://doi.org/10.1007/s11053-026-10803-y">Lead and zinc, confirmed by drilling</a></h4>
               <p class="wx-paper-who">Ahmad et al.</p>
               <p>Audio-magnetotellurics at the Shanshulin mine, in
               Guizhou, China. WATex helped to check the field data.</p>
             </li>
             <li class="wx-paper-card">
               <p class="wx-paper-when"><b>2025</b> <em>Ore Geology Reviews</em></p>
               <h4><a href="https://doi.org/10.1016/j.oregeorev.2025.106798">Deep copper and molybdenum</a></h4>
               <p class="wx-paper-who">Kouabena et al.</p>
               <p>A deposit too deep to be seen from the surface. WATex
               processed the electromagnetic data.</p>
             </li>
             <li class="wx-paper-card">
               <p class="wx-paper-when"><b>2024</b> <em>Geophysics</em></p>
               <h4><a href="https://doi.org/10.1190/geo2023-0332.1">Dirty water around a mine</a></h4>
               <p class="wx-paper-who">Kouadio et al.</p>
               <p>Where does the water of the Huayuan mine, in China, go?
               WATex drew the phase tensors.</p>
             </li>
             <li class="wx-paper-card">
               <p class="wx-paper-when"><b>2024</b> <em>Earth Science Informatics</em></p>
               <h4><a href="https://doi.org/10.1007/s12145-024-01236-3">Groups that help a prediction</a></h4>
               <p class="wx-paper-who">Kouadio et al.</p>
               <p>K-Means finds groups in the data, and they make the
               prediction better. The method is in WATex.</p>
             </li>
             <li class="wx-paper-card">
               <p class="wx-paper-when"><b>2023</b> <em>Water Resources Management</em></p>
               <h4><a href="https://doi.org/10.1007/s11269-023-03562-5">Many models, one better flow</a></h4>
               <p class="wx-paper-who">Kouadio et al.</p>
               <p>Several models vote for the flow of a borehole. WATex
               lets anyone do it again.</p>
             </li>
             <li class="wx-paper-card">
               <p class="wx-paper-when"><b>2023</b> <em>SoftwareX</em></p>
               <h4><a href="https://doi.org/10.1016/j.softx.2023.101367">WATex, the software</a></h4>
               <p class="wx-paper-who">Kouadio, Liu and Liu</p>
               <p>The paper that describes WATex. This is the one to
               cite.</p>
             </li>
             <li class="wx-paper-card">
               <p class="wx-paper-when"><b>2022</b> <em>Water Resources Research</em></p>
               <h4><a href="https://doi.org/10.1029/2021WR031623">The flow, before the drilling</a></h4>
               <p class="wx-paper-who">Kouadio et al.</p>
               <p>The study that began WATex: the class of flow of the
               boreholes of Bagoue, from the resistivity.</p>
             </li>
           </ul></div>
           <p class="wx-papers-more"><a
             href="resources/publications.html">All the papers</a>
             <a href="resources/references.html">Cite WATex</a></p>
         </section>
       </div>
     </div>
   </section>

   <dialog class="wx-tale" aria-label="The story of WATex">

.. raw:: html
   :file: _static/home/story.html

.. raw:: html

   <button class="wx-tale-close" type="button"
             aria-label="Close the story"><i class="fa-solid fa-xmark"
             aria-hidden="true"></i></button>
     <nav class="wx-tale-nav" aria-label="Chapters">
       <button type="button" data-step="-1"><i
         class="fa-solid fa-chevron-left" aria-hidden="true"></i>
         <span>Previous chapter</span></button>
       <span class="wx-tale-place" aria-live="polite"></span>
       <button type="button" data-step="1"><span>Next chapter</span> <i
         class="fa-solid fa-chevron-right" aria-hidden="true"></i></button>
     </nav>
   </dialog>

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
       <p class="wx-tale-link"><a href="story.html" data-tale-open>The
         story of WATex</a></p>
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
   SBC <app/index>
   Theory <theory/index>
   Development <development/index>
   Release notes <release_notes/index>
   Resources <resources/index>
