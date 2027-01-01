"""The search of the user guide, by its words or by the data.

``user_guide/index.rst`` holds only its ``toctree``. This extension
gives each chapter the sentence "You want to" of ``overview.rst``, the
data that it needs and its usual words, in English and in French.
``watex-guide.js`` shows them. Without JavaScript, the page is the
complete list.
"""

from bs4 import BeautifulSoup
from docutils import nodes

PAGE = "user_guide/index"
OVERVIEW = "user_guide/overview"

#: The buttons "I have", in their order on the page.
DATA = (
    "ERP",
    "VES",
    "ERT",
    "IP",
    "SIP or SSIP",
    "SP",
    "Boreholes",
    "Pumping test",
    "Water analyses",
    "River data",
)

#: For each chapter: the data that it uses, then its usual words. A
#: chapter without data, such as plug-ins, has only its words.
CHAPTERS = {
    "processing/steps": ("ERP VES ERT IP", "undo filter traitement"),
    "processing/soundings_profiles": (
        "ERP VES",
        "noise sondage traine",
    ),
    "processing/lines": ("ERT IP", "noise spike filter topography"),
    "processing/decays": ("IP", "chargeability chargeabilite"),
    "processing/spectra": ("SIP", "noise phase signal"),
    "processing/statistics": ("ERP VES ERT IP", "noise outlier error"),
    "resistivity/profiling": (
        "ERP",
        "anomaly anomalie fracture traine sfi map carte forage drill",
    ),
    "resistivity/sounding": (
        "VES",
        "sondage layers couches curve aquifer ohmic forage drill",
    ),
    "resistivity/ert": (
        "ERT",
        "tomographie inversion res2dinv topography fracture 2D",
    ),
    "resistivity/view3d": ("ERT IP", "fence res3dinv map 3D"),
    "resistivity/block": ("ERT VES", "volume tonnage forage 3D"),
    "resistivity/quarry": ("ERT VES Boreholes", "carriere reserves"),
    "resistivity/blasting": ("", "explosive tir mine quarry carriere"),
    "resistivity/volume": ("ERT", "res3dinv bloc 3D"),
    "resistivity/monitoring": ("ERT", "dam barrage leak suivi 4D"),
    "resistivity/anomalies": ("ERT", "fuite landfill detection"),
    "polarization/ip": ("IP", "chargeability clay argile phase"),
    "polarization/ore_grade": (
        "IP Boreholes",
        "minerai gold or teneur",
    ),
    "polarization/sip": ("SIP", "Cole-Cole frequency phase"),
    "polarization/ssip": ("SIP", "SRS SipProc instrument"),
    "polarization/self_potential": ("SP", "PS leak fuite spring"),
    "polarization/target": ("ERT IP", "lixiviat decharge pollution"),
    "polarization/water_content": ("ERT", "moisture Archie decharge"),
    "seismic/refraction": (
        "ERT",
        "seismic sismique refraction velocity vitesse hammer",
    ),
    "planning/survey_design": ("", "array electrode spacing Wenner"),
    "planning/petrophysics": ("ERT", "Archie porosity porosite clay"),
    "planning/surrogate": ("", "Gaussian process learning"),
    "planning/solvers": ("ERT", "compare validation"),
    "boreholes/tables": ("Boreholes", "log lithology forage sondage"),
    "boreholes/water": ("Boreholes", "forage crepine screen casing"),
    "boreholes/ore": ("Boreholes", "assay QAQC teneur minerai"),
    "boreholes/quarry": ("Boreholes", "RQD carotte carriere"),
    "hydrogeology/pumping": (
        "Pumping",
        "Theis Jacob transmissivity drawdown debit yield pompage",
    ),
    "hydrogeology/between_boreholes": (
        "Boreholes Pumping",
        "forage K",
    ),
    "hydrogeology/permeability": ("Boreholes", "permeabilite mixture"),
    "hydrogeology/water_quality": (
        "Water",
        "WHO OMS piper qualite treatment metals nitrate",
    ),
    "hydrogeology/supply": ("", "village population pump network"),
    "hydrogeology/inflow_depth": ("Boreholes", "venue eau forage"),
    "hydrogeology/jar_tests": (
        "Water River",
        "coagulant dose alum turbidity traitement capteur crue sensor",
    ),
    "hydrogeology/mine_water": (
        "Water",
        "pit arsenic cost irrigation fosse exhaure cout traitement",
    ),
    "hydrogeology/water_stations": (
        "Water River",
        "IoT probe alert pollution sonde capteur alerte batterie SMS",
    ),
    "rivers/possibilities": ("River", "riviere hydrologie"),
    "rivers/river_files": ("River", "riviere csv units"),
    "rivers/suspended_matter": ("River", "sediment MES turbidite"),
    "rivers/rating_curve": ("River", "sediment debit tarage"),
    "rivers/missing_data": ("River", "gap lacune learning"),
    "rivers/contaminants": ("River Water", "metals pollution PCB"),
    "rivers/budget": ("River", "bilan flux tributary affluent"),
    "rivers/report": ("River", "rapport word"),
    "rivers/look": ("River", "couleur color french"),
    "prediction/learning": ("Boreholes ERP VES", "SVM yield debit"),
    "prediction/uncertainty": (
        "Boreholes",
        "risk interval incertitude",
    ),
    "prediction/exploration": (
        "Boreholes ERP VES",
        "drill site forage choose",
    ),
    "prediction/site_maps": ("ERP VES ERT", "satellite carte GPS"),
    "automation/pipeline": ("ERP VES ERT", "batch many files"),
    "automation/plugins": ("", "extend own method"),
    "tutorials/bagoue/index": ("ERP VES Boreholes", "forage drill"),
    "tutorials/ssip/index": ("SIP", "cuivre minerai China"),
    "tutorials/chaling/index": ("ERT", "fuite decharge MADF"),
    "tutorials/mxs/index": ("Boreholes", "mixture learning China"),
    "tutorials/agnibilekrou/index": ("ERP VES Boreholes", "forage"),
    "tutorials/field_files/index": ("ERP VES", "Syscal WinSev GPS"),
    "tutorials/quarry/index": ("VES", "carriere granite SBC"),
    "tutorials/pylon/index": ("VES", "terre earthing electricity"),
    "tutorials/crossing/index": ("ERP VES", "fracture forage drill"),
    "tutorials/landslide/index": ("ERT", "glissement slope"),
    "tutorials/gravel/index": ("ERT", "gravier volume sand"),
    "tutorials/ip_water/index": ("ERT IP", "argile clay forage"),
    "tutorials/ore/index": ("IP", "minerai forage drill"),
    "tutorials/mara/index": ("River", "sediment turbidity Kenya"),
}


def read_overview(env):
    """Give the sentence "You want to" of each chapter."""
    wishes = {}
    for row in env.get_doctree(OVERVIEW).findall(nodes.row):
        cells = list(row.findall(nodes.entry))
        for link in cells[-1].findall():
            target = link.get("reftarget") if link.children else None
            if target:
                wishes[target] = cells[0].astext()
    return wishes


def add_words(app, pagename, templatename, context, doctree):
    if pagename != PAGE:
        return
    wishes = read_overview(app.env)
    soup = BeautifulSoup(context["body"], "html.parser")
    outline = soup.select_one(".wx-outline-root")
    outline["data-kinds"] = "|".join(DATA)
    known = set()
    for link in outline.select("li.toctree-l2 > a"):
        name = link["href"].removesuffix(".html")
        known.add(name)
        if name not in CHAPTERS:
            raise ValueError(
                f"Add {name} to CHAPTERS, guide_search.py"
            )
        data, words = CHAPTERS[name]
        kinds = [k for k in DATA if k.split()[0] in data.split()]
        item = link.parent
        item["data-kinds"] = "|".join(kinds)
        item["data-words"] = words
        item["data-wish"] = wishes.get(name, "")
    if gone := sorted(CHAPTERS.keys() - known):
        raise ValueError(f"Not in the guide: {', '.join(gone)}")
    context["body"] = str(soup)
    app.add_js_file("js/watex-guide.js", type="module")


def setup(app):
    # After guide_outline, which builds the panels.
    app.connect("html-page-context", add_words, priority=600)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
