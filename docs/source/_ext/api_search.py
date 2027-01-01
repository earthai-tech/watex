"""Prepare the search box of the API page.

Each row of its tables gets the methods of its class and a few words
that users type but that its description does not hold, such as VES.
``watex.js`` draws the box and filters the rows, so a reader without
JavaScript sees the complete page. The changelog gets the same words,
for ``watex-changelog.js``.
"""

import json

from bs4 import BeautifulSoup

# Usual words, in English and in French, that a description lacks.
WORDS = {
    "watex.ResistivityProfiling": "ERP profile anomaly sfi traine",
    "watex.BlastVibration": "blast explosive PPV charge tir mine",
    "watex.BlastSurroundings": "blast houses distance buffer maison",
    "watex.BlastZones": "flyrock zone report projection tir",
    "watex.MapShift": "georeferencing offset satellite calage GPS",
    "watex.PlantSites": "crusher concasseur stockpile camp haul road",
    "watex.load_places": "OpenStreetMap Overture buildings map",
    "watex.load_relief": "DEM SRTM topography elevation MNT",
    "watex.QuarryEstimate": "quarry carriere reserves tonnage P90",
    "watex.OreEstimate": "resource reserve grade minerai teneur",
    "watex.Boreholes": "drillhole log casing screen forage sondage",
    "watex.AssayControl": "QAQC standard blank duplicate laboratory",
    "watex.make_drillholes": "assay collar borehole sondage teneur",
    "watex.VerticalSounding": "VES sounding layers sondage",
    "watex.plot_soundings": "VES curves compare sondages",
    "watex.ResistivityMap": "gradient carte axes fracture lines",
    "watex.InflowDepth": "drilling depth borehole forage venue eau",
    "watex.SelfPotential": "SP PS",
    "watex.SPSection": "SP PS flow",
    "watex.ERT": "tomography tomographie inversion 2D",
    "watex.IP": "induced chargeability phase PP inversion 2D",
    "watex.SIP": "spectral induced frequency Cole-Cole",
    "watex.SSIP": "spectral induced srs SipProc",
    "watex.TimeLapse": "monitoring ERT",
    "watex.ZoneWatch": "monitoring alarm dam tailings leak seepage",
    "watex.MADF": "anomaly detection leak landfill fuite outlier",
    "watex.TargetSection": "leachate landfill wells IP lixiviat clay",
    "watex.WaterContent": "moisture landfill waste Archie teneur eau",
    "watex.season_temperature": "monitoring summer winter correction",
    "watex.PumpingTest": "Theis Cooper Jacob recovery pompage",
    "watex.StepDrawdownTest": "well loss pompage paliers",
    "watex.specific_capacity": "drawdown yield debit",
    "watex.HydraulicSection": "conductivity permeability",
    "watex.WaterQuality": "WHO piper treatment hardness qualite",
    "watex.SeawaterMixing": "salt intrusion estuary chloride sel",
    "watex.GroupComparison": "Mann Whitney test metals ETM groupes",
    "watex.LabCheck": "detection limit negative metals laboratoire",
    "watex.JarTest": "coagulant alum dose floculation essai",
    "watex.DosePlan": "pump stock cost lime alkalinity chaux pompe",
    "watex.AdviceReview": "operator savings drift operateur",
    "watex.TurbidityForecast": "flood rain warning crue pluie",
    "watex.DoseCurve": "coagulant alum turbidity law courbe",
    "watex.DoseAdvisor": "coagulant alum prediction conseil",
    "watex.validate_in_time": "time series forward backtest temps",
    "watex.read_plant": "treatment SCADA station registre turbidity",
    "watex.read_jar_tests": "coagulant dose essai floculation",
    "watex.SensorCheck": "drift stuck turbidity probe capteur derive",
    "watex.PitInflow": "mine dewatering pit exhaure fosse debit",
    "watex.WaterSource": "design value percentile season mine eau",
    "watex.TreatmentTrain": "arsenic osmosis pilot filiere traitement",
    "watex.BatchRelease": "chlorine safety tank lot conformite",
    "watex.WaterShares": "balance uses waste discharge bilan usages",
    "watex.IrrigationPlan": "crop salt metals soil field cultures",
    "watex.ServiceCost": "price break-even money loss cout seuil",
    "watex.read_station": "IoT probe SMS logger sonde capteur",
    "watex.WaterWatch": "IoT alert pollution anomaly alerte sonde",
    "watex.AlertReview": "false alarm missed event fausse alerte",
    "watex.ProbeCorrection": "fouling drift calibration etalonnage",
    "watex.StationNetwork": "upstream travel time source amont aval",
    "watex.StationPower": "battery solar panel IoT batterie solaire",
    "watex.simulate_station": "IoT probe river sonde riviere",
    "watex.simulate_mine_water": "mine water samples batches exhaure",
    "watex.simulate_plant": "drinking water station traitement",
    "watex.FieldEstimator": "predict probe sonde small sample",
    "watex.GroundwaterExploration": "rank drill site forage",
    "watex.GroundwaterClassifier": "machine learning SVM yield",
    "watex.GroundwaterRegressor": "machine learning yield",
    "watex.MXS": "mixture learning permeability",
    "watex.Surrogate": "Gaussian process fast copy",
    "watex.ERT3D": "volume block res3dinv inversion 3D bloc",
    "watex.TimeLapse3D": "monitoring volume dates leak infiltration",
    "watex.VolumeSettings": "res3dinv smoothing damping filter 3D",
    "watex.KnownVolume": "fixed region borehole constraint zone 3D",
    "watex.SiteSurvey": "grid electrodes tank casing water 3D",
    "watex.make_site_survey": "grid plan roll-along E-SCAN 3D",
    "watex.join_sites": "roll-along merge parts 3D",
    "watex.read_ert3d": "res3dinv dat BERT file 3D",
    "watex.write_ert3d": "res3dinv dat export 3D",
    "watex.write_ert": "export convert res2dinv dat ohm obs pygimli",
    "watex.to_pygimli": "send export BERT container mesh envoyer",
    "watex.from_pygimli": "read import BERT manager mesh lire",
    "watex.to_simpeg": "send export UBC data mesh envoyer",
    "watex.from_simpeg": "read import UBC model mesh lire",
    "watex.View3D": "fence slices sections web page coupe carte",
    "watex.plot_lines": "compare several sections same colors page",
    "watex.plot_map": "satellite basemap coordinates carte",
    "watex.read_profiles": "ERP several lines",
    "watex.read_gradient": "map rectangle gradient IP carte",
    "watex.read_boreholes": "drilling campaign forages DMS",
}


def add_words(app, pagename, templatename, context, doctree):
    """Write the words and the methods of each row in the page."""
    if pagename != "api/index" or not context.get("body"):
        return
    objects = app.env.domaindata["py"]["objects"]
    methods = {}
    for name, entry in objects.items():
        if entry.objtype in ("method", "property"):
            owner, _, short = name.rpartition(".")
            methods.setdefault(owner, []).append(short)
    soup = BeautifulSoup(context["body"], "html.parser")
    known = set()
    for link in soup.select("table.autosummary a[title]"):
        name = link["title"]
        row = link.find_parent("tr")
        known.add(name)
        row["data-words"] = WORDS.get(name, "")
        row["data-methods"] = json.dumps(sorted(methods.get(name, [])))
    # A name that has left the page must leave the words too.
    if missing := sorted(WORDS.keys() - known):
        raise ValueError(f"Not on the API page: {', '.join(missing)}")
    context["body"] = str(soup)


def add_words_to_changelog(
    app, pagename, templatename, context, doctree
):
    """Write the usual words of each class that an entry names."""
    if pagename != "release_notes/changelog":
        return
    soup = BeautifulSoup(context["body"], "html.parser")
    for link in soup.select("li a[title]"):
        # The words of the class are those of its methods too.
        name = ".".join(link["title"].split(".")[:2])
        if name in WORDS:
            link["data-words"] = WORDS[name]
    context["body"] = str(soup)
    app.add_js_file("js/watex-changelog.js", type="module")


def setup(app):
    app.connect("html-page-context", add_words)
    app.connect("html-page-context", add_words_to_changelog)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
