"""Vertical packs (Robotics, Agriculture, Mining, Health) and Core STEM Stack Exchange as Library books.

Reads raw files fetched by `backend/scripts/verticals_fetch.py` under `data/sources/verticals/<vertical>/`,
applies `plain_knowledge.scrub` (8-word benchmark-question decontamination), attaches per-volume provenance and
licence headers, and yields ~4M-char `BulkBook` volumes for `thorp gather <key> --set modern`.

Every source carries an explicit `vertical` (`robotics`, `agriculture`, `mining`, `health`, or `core`), `wing`
(`knowledge` or `skills`), and `rights` (`library.licences.id`), cleanly separating `Commercial` (`wall == ""`)
from `Research`-only (`wall != ""`) shelves.
"""

from __future__ import annotations

import csv
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from nothingup.corpus.sources import arxiv_maths
from nothingup.corpus.sources import plain_knowledge as pk
from nothingup.corpus.sources.bulk import BulkBook, register_bulk, safe_id
from nothingup.kernel import paths

SNAPSHOT = "2026-12-06"
TARGET_CHARS = 4_000_000
SEP = "\n<eos>\n<bos>\n"
LAB_ONLY = "non-commercial: lab use only, never the commercial arm's models"


def vert_root() -> Path:
    return paths.data_dir() / "sources" / "verticals"


SOURCES: dict[str, dict[str, Any]] = {
    # ---- Core STEM / Systems Stack Exchange -----------------------------------------------------------------
    "kno-stackexchange-tech": {
        "vertical": "core",
        "wing": "knowledge",
        "prefix": "kno-setech-",
        "name": "Stack Exchange · Engineering, Electronics, CS, Stats & GIS",
        "authors": "Stack Exchange contributors",
        "rights": "cc-by-sa",
        "licence": "CC BY-SA 4.0 (user contributions from engineering, electronics, cs, stats, gis)",
        "url": "https://archive.org/details/stackexchange",
        "holds": "Engineering, Electrical Engineering, Computer Science, Cross Validated (Statistics) and GIS Q&A",
        "wall": "",
    },
    # ---- 1. Robotics Vertical -------------------------------------------------------------------------------
    "vert-robotics-ros2-docs": {
        "vertical": "robotics",
        "wing": "knowledge",
        "prefix": "vrob-ros2doc-",
        "name": "ROS 2 Official Documentation",
        "authors": "Open Robotics and ROS 2 Documentation contributors",
        "rights": "cc-by-4.0",
        "licence": "CC BY 4.0 (ros2/ros2_documentation)",
        "url": "https://github.com/ros2/ros2_documentation",
        "holds": "ROS 2 tutorials, concepts, DDS middleware, nodes, topics, services, actions, TF2 and launch guides",
        "wall": "",
    },
    "vert-robotics-ros2-interfaces": {
        "vertical": "robotics",
        "wing": "skills",
        "prefix": "vrob-ros2if-",
        "name": "ROS 2 Interfaces, rclpy/rclcpp, Nav2 & MoveIt 2",
        "authors": "Open Robotics, Nav2 and MoveIt 2 contributors",
        "rights": "apache-2.0",
        "licence": "Apache-2.0 and BSD-3-Clause (ros2/common_interfaces, ros2/examples, Nav2, MoveIt 2)",
        "url": "https://github.com/ros2/common_interfaces",
        "holds": "Standard .msg/.srv/.action definitions, rclpy/rclcpp node code, Nav2 behavior trees and MoveIt 2 kinematics",
        "wall": "",
    },
    "vert-robotics-px4-docs": {
        "vertical": "robotics",
        "wing": "knowledge",
        "prefix": "vrob-px4-",
        "name": "PX4 Autopilot User & Developer Guide",
        "authors": "Dronecode / PX4 Pro Development Team",
        "rights": "cc-by-4.0",
        "licence": "CC BY 4.0 (PX4/PX4-user_guide)",
        "url": "https://github.com/PX4/PX4-user_guide",
        "holds": "PX4 flight modes, EKF2 state estimation, airframes, sensors, actuators, offboard control and safety failsafes",
        "wall": "",
    },
    "vert-robotics-mavlink": {
        "vertical": "robotics",
        "wing": "skills",
        "prefix": "vrob-mavlink-",
        "name": "MAVLink Protocol Schemas & Developer Guide",
        "authors": "MAVLink Development Team",
        "rights": "mit",
        "licence": "MIT (mavlink XML message definitions) and CC BY 4.0 (mavlink-devguide)",
        "url": "https://github.com/mavlink/mavlink",
        "holds": "MAVLink v1/v2 XML message/command/telemetry definitions (common, ardupilotmega, minimal) and protocol guide",
        "wall": "",
    },
    "vert-robotics-ardupilot-wiki": {
        "vertical": "robotics",
        "wing": "knowledge",
        "prefix": "vrob-arduwiki-",
        "name": "ArduPilot Copter, Plane, Rover & Dev Wiki",
        "authors": "ArduPilot Wiki contributors",
        "rights": "cc-by-sa-3.0",
        "licence": "CC BY-SA 3.0 (ArduPilot/ardupilot_wiki documentation only; GPLv3 firmware excluded)",
        "url": "https://github.com/ArduPilot/ardupilot_wiki",
        "holds": "Autonomous copter, fixed-wing, rover and boat tuning, mission planning, ESC/GPS/compass setup and SITL docs",
        "wall": "",
    },
    "vert-robotics-sim-rtos": {
        "vertical": "robotics",
        "wing": "skills",
        "prefix": "vrob-simrtos-",
        "name": "Gazebo, MuJoCo, Zephyr RTOS & MicroPython Docs",
        "authors": "Open Robotics, Google DeepMind, Zephyr Project & MicroPython contributors",
        "rights": "apache-2.0",
        "licence": "Apache-2.0 (Gazebo, MuJoCo, Zephyr RTOS) and MIT (MicroPython)",
        "url": "https://github.com/gazebosim/docs",
        "holds": "SDF/MJCF physics simulation, contact dynamics, embedded RTOS device trees, CAN/I2C/SPI/UART/GPIO hardware control",
        "wall": "",
    },
    "vert-robotics-stackexchange": {
        "vertical": "robotics",
        "wing": "knowledge",
        "prefix": "vrob-se-",
        "name": "Robotics Stack Exchange",
        "authors": "Robotics Stack Exchange contributors",
        "rights": "cc-by-sa",
        "licence": "CC BY-SA 4.0 (April 2024 dump)",
        "url": "https://robotics.stackexchange.com/",
        "holds": "Kinematics, SLAM, Kalman filters, PID tuning, ROS, actuators and embedded robotics Q&A",
        "wall": "",
    },
    "vert-robotics-arxiv-cc-by": {
        "vertical": "robotics",
        "wing": "knowledge",
        "prefix": "vrob-axby-",
        "name": "arXiv Robotics (cs.RO · CC BY / CC0)",
        "authors": "arXiv cs.RO authors (named per paper)",
        "rights": "cc-by",
        "licence": "CC BY 4.0 / CC BY-SA / CC0 (verified per paper)",
        "url": "https://arxiv.org/list/cs.RO/recent",
        "holds": "Openly licensed robotics manipulation, locomotion, SLAM, motion planning and autonomous control papers",
        "wall": "",
    },
    "vert-robotics-arxiv-nc": {
        "vertical": "robotics",
        "wing": "knowledge",
        "prefix": "vrob-axnc-",
        "name": "arXiv Robotics (cs.RO · CC BY-NC-SA)",
        "authors": "arXiv cs.RO authors (named per paper)",
        "rights": "cc-by-nc-sa",
        "licence": "CC BY-NC-SA 4.0 (non-commercial research only)",
        "url": "https://arxiv.org/list/cs.RO/recent",
        "holds": "Non-commercial openly licensed cs.RO robotics research papers",
        "wall": LAB_ONLY,
    },
    # ---- 2. Agriculture Vertical ----------------------------------------------------------------------------
    "vert-ag-usda-handbooks": {
        "vertical": "agriculture",
        "wing": "knowledge",
        "prefix": "vag-usdahb-",
        "name": "USDA Agriculture Handbooks, NRCS Soil & Irrigation Manuals",
        "authors": "United States Department of Agriculture (ARS / NRCS / SCS)",
        "rights": "public-domain-us-gov",
        "licence": "Public domain (17 U.S.C. § 105 United States Government works)",
        "url": "https://archive.org/details/usda-agriculturehandbook",
        "holds": "Soil taxonomy, irrigation engineering, drainage, crop agronomy, plant pathology and livestock handbooks",
        "wall": "",
    },
    "vert-ag-apvma": {
        "vertical": "agriculture",
        "wing": "skills",
        "prefix": "vag-apvma-",
        "name": "APVMA PubCRIS Australian Agricultural & Veterinary Chemical Register",
        "authors": "Australian Pesticides and Veterinary Medicines Authority",
        "rights": "cc-by-4.0",
        "licence": "CC BY 4.0 (Commonwealth of Australia, data.gov.au)",
        "url": "https://data.gov.au/data/dataset/apvma-pubcris-database",
        "holds": "Registered agricultural & veterinary products, active constituents, target crops, pests and safety classifications",
        "wall": "",
    },
    "vert-ag-epmc-cc-by": {
        "vertical": "agriculture",
        "wing": "knowledge",
        "prefix": "vag-epmcby-",
        "name": "Open-Access Agronomy, Soil, Crop & Livestock Literature (CC BY)",
        "authors": "Europe PMC open-access agronomy & veterinary authors",
        "rights": "cc-by",
        "licence": "CC BY / CC0 (verified in each article's JATS XML permissions)",
        "url": "https://europepmc.org/",
        "holds": "Agronomy, irrigation, soil fertility, plant pathology, IPM, precision agriculture, viticulture and livestock health",
        "wall": "",
    },
    "vert-ag-epmc-nc": {
        "vertical": "agriculture",
        "wing": "knowledge",
        "prefix": "vag-epmcnc-",
        "name": "Open-Access Agronomy, Soil, Crop & Livestock Literature (CC BY-NC)",
        "authors": "Europe PMC open-access agronomy & veterinary authors",
        "rights": "cc-by-nc",
        "licence": "CC BY-NC / CC BY-NC-SA (non-commercial research only)",
        "url": "https://europepmc.org/",
        "holds": "Non-commercial open-access agronomy, crop science and veterinary herd-health full-text papers",
        "wall": LAB_ONLY,
    },
    "vert-ag-stackexchange": {
        "vertical": "agriculture",
        "wing": "knowledge",
        "prefix": "vag-se-",
        "name": "Horticulture, Soil & Land Management Stack Exchange",
        "authors": "Gardening & Landscaping Stack Exchange contributors",
        "rights": "cc-by-sa",
        "licence": "CC BY-SA 4.0 (Stack Exchange dump)",
        "url": "https://gardening.stackexchange.com/",
        "holds": "Soil chemistry, composting, irrigation, crop pests, plant pathology, grafting and horticulture Q&A",
        "wall": "",
    },
    # ---- 3. Mining Vertical ---------------------------------------------------------------------------------
    "vert-mining-usgs": {
        "vertical": "mining",
        "wing": "knowledge",
        "prefix": "vmin-usgs-",
        "name": "USGS Mineral Deposit Models, Economic Geology & Geophysics Bulletins",
        "authors": "United States Geological Survey",
        "rights": "public-domain-us-gov",
        "licence": "Public domain (17 U.S.C. § 105 United States Government works)",
        "url": "https://www.usgs.gov/centers/national-minerals-information-center",
        "holds": "Ore deposit models, critical minerals, exploration geochemistry/geophysics, copper/gold/lithium and hydrogeology",
        "wall": "",
    },
    "vert-mining-usbm-niosh": {
        "vertical": "mining",
        "wing": "knowledge",
        "prefix": "vmin-usbm-",
        "name": "US Bureau of Mines & NIOSH Extractive Metallurgy, Rock Mechanics & Safety",
        "authors": "United States Bureau of Mines & NIOSH Mining Program",
        "rights": "public-domain-us-gov",
        "licence": "Public domain (17 U.S.C. § 105 United States Government works)",
        "url": "https://www.cdc.gov/niosh/mining/",
        "holds": "Comminution, froth flotation, hydrometallurgy/leaching, rock mechanics, ground control, mine ventilation and safety",
        "wall": "",
    },
    "vert-mining-ga-au": {
        "vertical": "mining",
        "wing": "knowledge",
        "prefix": "vmin-gaau-",
        "name": "Geoscience Australia Mineral Systems & Australian Operating Mines",
        "authors": "Geoscience Australia",
        "rights": "cc-by-4.0",
        "licence": "CC BY 4.0 (Commonwealth of Australia, ga.gov.au & data.gov.au)",
        "url": "https://www.ga.gov.au/scientific-topics/minerals",
        "holds": "Australian mineral systems, critical minerals, exploration datasets and operating mines reference data",
        "wall": "",
    },
    "vert-mining-omf": {
        "vertical": "mining",
        "wing": "skills",
        "prefix": "vmin-omf-",
        "name": "OpenMiningFormat (GMG) Geological & Mine Model Schemas",
        "authors": "Global Mining Guidelines Group (GMG)",
        "rights": "mit",
        "licence": "MIT (gmggroup/omf)",
        "url": "https://github.com/gmggroup/omf",
        "holds": "OpenMiningFormat specification for drillholes, block models, surfaces, geological meshes and assay attributes",
        "wall": "",
    },
    "vert-mining-epmc-oa": {
        "vertical": "mining",
        "wing": "knowledge",
        "prefix": "vmin-epmcby-",
        "name": "Open-Access Mineral Processing, Geotech & Mine Safety Papers (CC BY)",
        "authors": "Open-access mining, metallurgy and geotechnical authors",
        "rights": "cc-by",
        "licence": "CC BY / CC0 (verified in each article's JATS XML permissions)",
        "url": "https://europepmc.org/",
        "holds": "Mineral processing, flotation, comminution, bioleaching, slope stability, tailings and underground mine safety",
        "wall": "",
    },
    "vert-mining-epmc-nc": {
        "vertical": "mining",
        "wing": "knowledge",
        "prefix": "vmin-epmcnc-",
        "name": "Open-Access Mineral Processing & Geotech Papers (CC BY-NC)",
        "authors": "Open-access mining, metallurgy and geotechnical authors",
        "rights": "cc-by-nc",
        "licence": "CC BY-NC / CC BY-NC-SA (non-commercial research only)",
        "url": "https://europepmc.org/",
        "holds": "Non-commercial open-access extractive metallurgy, rock mechanics and mine engineering papers",
        "wall": LAB_ONLY,
    },
    "vert-mining-stackexchange": {
        "vertical": "mining",
        "wing": "knowledge",
        "prefix": "vmin-se-",
        "name": "Earth Science, Geology, Geophysics & Mineralogy Stack Exchange",
        "authors": "Earth Science Stack Exchange contributors",
        "rights": "cc-by-sa",
        "licence": "CC BY-SA 4.0 (Stack Exchange dump)",
        "url": "https://earthscience.stackexchange.com/",
        "holds": "Structural geology, mineralogy, geochemistry, seismic geophysics, hydrogeology and ore deposits Q&A",
        "wall": "",
    },
    # ---- 4. Health Vertical ---------------------------------------------------------------------------------
    "vert-health-openfda": {
        "vertical": "health",
        "wing": "knowledge",
        "prefix": "vhlth-fda-",
        "name": "openFDA Structured Drug Labeling & Clinical Pharmacology",
        "authors": "U.S. Food and Drug Administration (openFDA / DailyMed)",
        "rights": "public-domain-us-gov",
        "licence": "Public domain / CC0 (openFDA United States Government dataset)",
        "url": "https://open.fda.gov/apis/drug/label/",
        "holds": "FDA drug monographs: indications, dosage & administration, boxed warnings, contraindications, interactions & pharmacology",
        "wall": "",
    },
    "vert-health-medlineplus": {
        "vertical": "health",
        "wing": "knowledge",
        "prefix": "vhlth-mplus-",
        "name": "NLM MedlinePlus Medical Encyclopedia & Health Topics",
        "authors": "U.S. National Library of Medicine (NIH)",
        "rights": "public-domain-us-gov",
        "licence": "Public domain (U.S. National Library of Medicine / NIH)",
        "url": "https://medlineplus.gov/xml.html",
        "holds": "Comprehensive clinical & patient summaries of diseases, symptoms, diagnostic tests and treatments",
        "wall": "",
    },
    "vert-health-fhir": {
        "vertical": "health",
        "wing": "skills",
        "prefix": "vhlth-fhir-",
        "name": "HL7 FHIR R4 Core Specification, Resource Schemas & ValueSets",
        "authors": "HL7 International",
        "rights": "cc0-1.0",
        "licence": "CC0 1.0 Public Domain Dedication (HL7 FHIR R4)",
        "url": "https://hl7.org/fhir/R4/",
        "holds": "HL7 FHIR R4 resource schemas (Patient, Observation, MedicationRequest, Condition, DiagnosticReport) and terminology",
        "wall": "",
    },
    "vert-health-stackexchange": {
        "vertical": "health",
        "wing": "knowledge",
        "prefix": "vhlth-se-",
        "name": "Medical Sciences & Bioinformatics Stack Exchange",
        "authors": "Stack Exchange Medical Sciences & Bioinformatics contributors",
        "rights": "cc-by-sa",
        "licence": "CC BY-SA 4.0 (April 2024 dump)",
        "url": "https://medicalsciences.stackexchange.com/",
        "holds": "Peer-reviewed medical physiology, pharmacology, pathology, clinical evidence and genomics Q&A",
        "wall": "",
    },
    "vert-health-epmc-cc-by": {
        "vertical": "health",
        "wing": "knowledge",
        "prefix": "vhlth-epmcby-",
        "name": "PubMed Central Open-Access Clinical Medicine (CC BY / CC0)",
        "authors": "PubMed Central open-access clinical authors",
        "rights": "cc-by",
        "licence": "CC BY / CC0 / CC BY-SA (verified per JATS XML; StatPearls & all ND works excluded)",
        "url": "https://europepmc.org/",
        "holds": "Emergency medicine, primary care, internal medicine, pediatrics, clinical pharmacology, rural medicine & nursing",
        "wall": "",
    },
    "vert-health-epmc-nc": {
        "vertical": "health",
        "wing": "knowledge",
        "prefix": "vhlth-epmcnc-",
        "name": "PubMed Central Open-Access Clinical Medicine (CC BY-NC)",
        "authors": "PubMed Central open-access clinical authors",
        "rights": "cc-by-nc",
        "licence": "CC BY-NC / CC BY-NC-SA (non-commercial research only; StatPearls & all ND works excluded)",
        "url": "https://europepmc.org/",
        "holds": "Non-commercial open-access clinical practice guidelines, case reviews and specialty medicine articles",
        "wall": LAB_ONLY,
    },
}

# Mapping from each vertical key to all Library source keys (both newly gathered `vert-*` and existing `land-*`/`tool-*`/`kno-*`).
VERTICAL_SOURCES: dict[str, tuple[str, ...]] = {
    "robotics": (
        "vert-robotics-ros2-docs",
        "vert-robotics-ros2-interfaces",
        "vert-robotics-px4-docs",
        "vert-robotics-mavlink",
        "vert-robotics-ardupilot-wiki",
        "vert-robotics-sim-rtos",
        "vert-robotics-stackexchange",
        "vert-robotics-arxiv-cc-by",
        "vert-robotics-arxiv-nc",
        "tool-raspberry-pi",
        "tool-linux-docs",
        "cyber-arxiv-cc-by",
        "cyber-arxiv-cc-by-sa",
        "cyber-arxiv-cc0",
    ),
    "agriculture": (
        "vert-ag-usda-handbooks",
        "vert-ag-apvma",
        "vert-ag-stackexchange",
        "vert-ag-epmc-cc-by",
        "vert-ag-epmc-nc",
        "land-daff",
        "land-qld",
        "land-usda",
        "land-fao-by",
        "land-fao-nc",
    ),
    "mining": (
        "vert-mining-usgs",
        "vert-mining-usbm-niosh",
        "vert-mining-ga-au",
        "vert-mining-omf",
        "vert-mining-stackexchange",
        "vert-mining-epmc-oa",
        "vert-mining-epmc-nc",
        "land-ga",
    ),
    "health": (
        "vert-health-openfda",
        "vert-health-medlineplus",
        "vert-health-fhir",
        "vert-health-stackexchange",
        "vert-health-epmc-cc-by",
        "vert-health-epmc-nc",
    ),
}


def _header(key: str, vol_title: str) -> str:
    s = SOURCES[key]
    return (
        f"# {vol_title}\n"
        f"Source: {s['name']} ({s['url']})\n"
        f"Licence: {s['licence']}\n"
        f"Converted to plain text by Nothing Up ({SNAPSHOT}), benchmark-decontaminated."
    )


def _pack_volumes(key: str, pieces: Iterable[str], *, published: int = 2026) -> Iterator[BulkBook]:
    s = SOURCES[key]
    buf: list[str] = []
    size = dropped_total = vol_n = 0

    def flush() -> BulkBook:
        nonlocal buf, size, dropped_total, vol_n
        vol_n += 1
        title = f"{s['name']} · volume {vol_n}"
        book = BulkBook(
            ident=safe_id(f"{vol_n:04d}"),
            title=title,
            authors=s["authors"],
            language="en",
            published=published,
            origin=s["url"],
            text=SEP.join([_header(key, title), *buf]) + "\n",
            extra={"pieces": len(buf), "left_out_for_evals": dropped_total, "vertical": s["vertical"]},
        )
        buf, size, dropped_total = [], 0, 0
        return book

    for raw_piece in pieces:
        cleaned, dropped = pk.scrub(raw_piece, min_chars=250)
        dropped_total += dropped
        if not cleaned:
            continue
        if len(cleaned) > TARGET_CHARS:
            # Split extra-long handbooks cleanly on paragraph breaks
            paras = cleaned.split("\n\n")
            chunk: list[str] = []
            csize = 0
            for p in paras:
                if chunk and csize + len(p) > TARGET_CHARS // 2:
                    sub = "\n\n".join(chunk)
                    if buf and size + len(sub) > TARGET_CHARS:
                        yield flush()
                    buf.append(sub)
                    size += len(sub) + len(SEP)
                    chunk, csize = [], 0
                chunk.append(p)
                csize += len(p) + 2
            if chunk:
                sub = "\n\n".join(chunk)
                if buf and size + len(sub) > TARGET_CHARS:
                    yield flush()
                buf.append(sub)
                size += len(sub) + len(SEP)
            continue
        if buf and size + len(cleaned) > TARGET_CHARS:
            yield flush()
        buf.append(cleaned)
        size += len(cleaned) + len(SEP)
    if buf:
        yield flush()


def _repo_text_pieces(repos: list[Path], exts: tuple[str, ...]) -> Iterator[str]:
    for repo_dir in repos:
        if not repo_dir.exists():
            continue
        for p in sorted(repo_dir.rglob("*")):
            if not p.is_file() or ".git" in p.parts:
                continue
            if p.suffix.lower() not in exts or p.stat().st_size > 800_000:
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="replace").strip()
            except Exception:  # noqa: BLE001
                continue
            if len(txt) < 200:
                continue
            rel = p.relative_to(repo_dir)
            yield f"## File: {repo_dir.name}/{rel}\n\n{txt}"


def _jsonl_pieces(jsonl_path: Path, *, commercial_only: bool = False) -> Iterator[str]:
    if not jsonl_path.exists():
        return
    from nothingup.corpus.sources.licence_gates import (
        DISALLOWED_COMMERCIAL_RE,
        is_commercial_licence_allowed,
    )

    with jsonl_path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            title = str(rec.get("title") or rec.get("identifier") or rec.get("id") or "").strip()
            authors = str(rec.get("authors") or "").strip()
            lic = str(rec.get("licence") or rec.get("license") or "").strip()
            if commercial_only:
                if not is_commercial_licence_allowed(lic, allow_sa=True):
                    continue
            elif lic and re.search(r"(?i)\bby[\s_-]*nd\b|no[\s-]*deriv|statpearls|all\s+rights\s+reserved", lic):
                continue
            elif DISALLOWED_COMMERCIAL_RE.search(lic) and not re.search(r"(?i)\bby[\s_-]*nc\b|non[\s-]*commercial", lic):
                continue
            url = str(rec.get("url") or "").strip()
            body = str(rec.get("text") or "").strip()
            if len(body) < 400:
                continue
            meta = " · ".join(x for x in (authors, lic, url) if x)
            yield f"# {title}\n{meta}\n\n{body}"


def _se_pieces(archives: list[Path]) -> Iterator[str]:
    for arch in archives:
        if arch.exists():
            yield from pk.se_threads(pk.se_rows(arch))


def _openfda_pieces(fda_dir: Path) -> Iterator[str]:
    if not fda_dir.exists():
        return
    fields = (
        ("indications_and_usage", "Indications and Usage"),
        ("dosage_and_administration", "Dosage and Administration"),
        ("boxed_warning", "Boxed Warning"),
        ("contraindications", "Contraindications"),
        ("warnings_and_cautions", "Warnings and Cautions"),
        ("warnings", "Warnings"),
        ("adverse_reactions", "Adverse Reactions"),
        ("drug_interactions", "Drug Interactions"),
        ("clinical_pharmacology", "Clinical Pharmacology"),
        ("mechanism_of_action", "Mechanism of Action"),
        ("use_in_specific_populations", "Use in Specific Populations"),
        ("overdosage", "Overdosage"),
    )
    for zpath in sorted(fda_dir.glob("*.zip")):
        try:
            with zipfile.ZipFile(zpath) as zf:
                for name in zf.namelist():
                    if not name.endswith(".json"):
                        continue
                    data = json.loads(zf.read(name).decode("utf-8", errors="replace"))
                    for item in data.get("results") or []:
                        openfda = item.get("openfda") or {}
                        brand = ", ".join((openfda.get("brand_name") or [])[:2])
                        generic = ", ".join((openfda.get("generic_name") or [])[:2])
                        route = ", ".join((openfda.get("route") or [])[:2])
                        drug_title = generic or brand
                        if not drug_title:
                            continue
                        header = f"# {drug_title}" + (f" ({brand})" if brand and brand != drug_title else "")
                        if route:
                            header += f" — Route: {route}"
                        sections: list[str] = [header]
                        for fkey, flabel in fields:
                            vals = item.get(fkey)
                            if isinstance(vals, list) and vals:
                                joined = "\n".join(str(v).strip() for v in vals if str(v).strip())
                                if len(joined) >= 60:
                                    sections.append(f"## {flabel}\n\n{joined}")
                        if len(sections) >= 3:
                            yield "\n\n".join(sections)
        except Exception:  # noqa: BLE001
            continue


def _medlineplus_pieces(xml_path: Path) -> Iterator[str]:
    if not xml_path.exists():
        return
    for _, el in ET.iterparse(xml_path, events=("end",)):
        if el.tag != "health-topic":
            continue
        if el.attrib.get("language", "English") != "English":
            el.clear()
            continue
        title = (el.attrib.get("title") or "").strip()
        summary_el = el.find("full-summary")
        if summary_el is not None and title:
            raw_html = "".join(summary_el.itertext())
            txt = pk.html_text(raw_html)
            also = [a.text.strip() for a in el.findall("also-called") if a.text and a.text.strip()]
            aka = f"Also called: {', '.join(also)}\n\n" if also else ""
            if len(txt) >= 250:
                yield f"# {title}\n\n{aka}{txt}"
        el.clear()


def _fhir_pieces(zip_path: Path) -> Iterator[str]:
    if not zip_path.exists():
        return
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for fname in sorted(zf.namelist()):
                if not fname.endswith(".json"):
                    continue
                data = json.loads(zf.read(fname).decode("utf-8", errors="replace"))
                for entry in data.get("entry") or []:
                    res = entry.get("resource") or {}
                    rtype = res.get("resourceType")
                    name = res.get("name") or res.get("title") or res.get("id")
                    desc = res.get("description") or res.get("purpose") or ""
                    if rtype == "StructureDefinition" and name:
                        lines = [f"# HL7 FHIR {res.get('kind', 'Resource')}: {name}", desc]
                        for elem in ((res.get("snapshot") or {}).get("element") or [])[:80]:
                            epath = elem.get("path") or ""
                            eshort = elem.get("short") or ""
                            edef = elem.get("definition") or ""
                            emin = elem.get("min", 0)
                            emax = elem.get("max", "*")
                            types = ", ".join(t.get("code", "") for t in (elem.get("type") or []) if t.get("code"))
                            lines.append(f"- `{epath}` ({emin}..{emax}{': ' + types if types else ''}): {eshort} {edef}".strip())
                        yield "\n\n".join(x for x in lines if x)
                    elif rtype in ("CodeSystem", "ValueSet") and name and desc:
                        if rtype == "ValueSet":
                            concepts: list[dict[str, Any]] = []
                            for inc in ((res.get("compose") or {}).get("include") or []):
                                concepts.extend(inc.get("concept") or [])
                            if not concepts:
                                concepts.extend((res.get("expansion") or {}).get("contains") or [])
                            concepts = concepts[:60]
                        else:
                            concepts = (res.get("concept") or [])[:60]
                        clines = [f"# HL7 FHIR {rtype}: {name}", desc]
                        for c in concepts:
                            clines.append(f"- `{c.get('code', '')}` ({c.get('display', '')}): {c.get('definition', '')}")
                        if len(clines) >= 4:
                            yield "\n".join(clines)
    except Exception:  # noqa: BLE001
        return


def _apvma_pieces(apvma_dir: Path) -> Iterator[str]:
    if not apvma_dir.exists():
        return
    for csv_path in sorted(apvma_dir.glob("*.csv")):
        try:
            with csv_path.open(encoding="utf-8", errors="replace", newline="") as fh:
                reader = csv.DictReader(fh)
                rows_buf: list[str] = []
                for r in reader:
                    kv = [f"{k}: {v.strip()}" for k, v in r.items() if k and v and str(v).strip()]
                    if kv:
                        rows_buf.append(" | ".join(kv))
                    if len(rows_buf) >= 60:
                        yield f"## APVMA PubCRIS ({csv_path.stem})\n\n" + "\n".join(rows_buf)
                        rows_buf = []
                if rows_buf:
                    yield f"## APVMA PubCRIS ({csv_path.stem})\n\n" + "\n".join(rows_buf)
        except Exception:  # noqa: BLE001
            continue


def _arxiv_robotics_pieces(eprint_dir: Path, *, nc_only: bool) -> Iterator[str]:
    idx = eprint_dir / "papers.jsonl"
    if not idx.exists():
        return
    from nothingup.corpus.sources.licence_gates import classify_arxiv_licence

    with idx.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            lic = str(rec.get("license") or rec.get("licence") or "")
            kind = classify_arxiv_licence(lic)
            if kind is None:
                continue
            is_nc = kind in ("cc-by-nc", "cc-by-nc-sa")
            if is_nc != nc_only:
                continue
            tar_path = eprint_dir / str(rec.get("tar") or "")
            if not tar_path.exists():
                continue
            try:
                files = arxiv_maths.sources_of(tar_path.read_bytes())
                body = arxiv_maths.paper_tex(files) if files else None
                if not body:
                    continue
            except Exception:  # noqa: BLE001
                continue
            if len(body) < 2500:
                continue
            title = re.sub(r"\s+", " ", str(rec.get("title") or "")).strip()
            authors = re.sub(r"\s+", " ", str(rec.get("authors") or "")).strip()
            aid = str(rec.get("id") or "")
            yield f"# {title}\narXiv:{aid} · {authors} · {lic}\n\n{body}"


def _se_dir_pieces(se_dir: Path) -> Iterator[str]:
    if not se_dir.exists():
        return
    yield from _se_pieces(sorted(se_dir.glob("*.7z")))


def _pieces_for_key(key: str) -> Iterator[str]:
    vr = vert_root()
    if key == "kno-stackexchange-tech":
        return _se_dir_pieces(vr / "core" / "stackexchange")
    if key == "vert-robotics-ros2-docs":
        return _repo_text_pieces([vr / "robotics" / "repos" / "ros2-docs"], (".rst", ".md"))
    if key == "vert-robotics-ros2-interfaces":
        r = vr / "robotics" / "repos"
        return _repo_text_pieces(
            [r / "ros2-common-interfaces", r / "ros2-examples", r / "nav2-docs", r / "moveit2-tutorials"],
            (".msg", ".srv", ".action", ".py", ".cpp", ".hpp", ".xml", ".rst", ".md"),
        )
    if key == "vert-robotics-px4-docs":
        return _repo_text_pieces([vr / "robotics" / "repos" / "px4-user-guide"], (".md",))
    if key == "vert-robotics-mavlink":
        r = vr / "robotics" / "repos"
        return _repo_text_pieces([r / "mavlink-defs", r / "mavlink-devguide"], (".xml", ".md"))
    if key == "vert-robotics-ardupilot-wiki":
        return _repo_text_pieces([vr / "robotics" / "repos" / "ardupilot-wiki"], (".rst", ".md"))
    if key == "vert-robotics-sim-rtos":
        r = vr / "robotics" / "repos"
        return _repo_text_pieces(
            [r / "gazebo-docs", r / "mujoco-docs", r / "zephyr-docs", r / "micropython-docs"],
            (".md", ".rst", ".sdf", ".xml"),
        )
    if key == "vert-robotics-stackexchange":
        return _se_dir_pieces(vr / "robotics" / "stackexchange")
    if key == "vert-robotics-arxiv-cc-by":
        return _arxiv_robotics_pieces(vr / "robotics" / "arxiv_cs_ro", nc_only=False)
    if key == "vert-robotics-arxiv-nc":
        return _arxiv_robotics_pieces(vr / "robotics" / "arxiv_cs_ro", nc_only=True)
    if key == "vert-ag-usda-handbooks":
        return _jsonl_pieces(vr / "agriculture" / "usda_handbooks" / "docs.jsonl")
    if key == "vert-ag-apvma":
        return _apvma_pieces(vr / "agriculture" / "apvma")
    if key == "vert-ag-stackexchange":
        return _se_dir_pieces(vr / "agriculture" / "stackexchange")
    if key == "vert-ag-epmc-cc-by":
        return _jsonl_pieces(vr / "agriculture" / "epmc" / "epmc_cc_by.jsonl", commercial_only=True)
    if key == "vert-ag-epmc-nc":
        return _jsonl_pieces(vr / "agriculture" / "epmc" / "epmc_nc.jsonl")
    if key == "vert-mining-usgs":
        return _jsonl_pieces(vr / "mining" / "usgs_minerals" / "docs.jsonl")
    if key == "vert-mining-usbm-niosh":
        return _jsonl_pieces(vr / "mining" / "usbm_niosh" / "docs.jsonl")
    if key == "vert-mining-ga-au":
        return _jsonl_pieces(vr / "mining" / "ga_minerals" / "docs.jsonl")
    if key == "vert-mining-omf":
        return _repo_text_pieces([vr / "mining" / "repos" / "open-mining-format"], (".rst", ".md", ".py"))
    if key == "vert-mining-stackexchange":
        return _se_dir_pieces(vr / "mining" / "stackexchange")
    if key == "vert-mining-epmc-oa":
        return _jsonl_pieces(vr / "mining" / "epmc" / "epmc_cc_by.jsonl", commercial_only=True)
    if key == "vert-mining-epmc-nc":
        return _jsonl_pieces(vr / "mining" / "epmc" / "epmc_nc.jsonl")
    if key == "vert-health-openfda":
        return _openfda_pieces(vr / "health" / "openfda")
    if key == "vert-health-medlineplus":
        return _medlineplus_pieces(vr / "health" / "medlineplus" / "mplus_topics.xml")
    if key == "vert-health-fhir":
        return _fhir_pieces(vr / "health" / "fhir" / "definitions.json.zip")
    if key == "vert-health-stackexchange":
        return _se_dir_pieces(vr / "health" / "stackexchange")
    if key == "vert-health-epmc-cc-by":
        return _jsonl_pieces(vr / "health" / "epmc" / "epmc_cc_by.jsonl", commercial_only=True)
    if key == "vert-health-epmc-nc":
        return _jsonl_pieces(vr / "health" / "epmc" / "epmc_nc.jsonl")
    return iter(())


class VerticalSource:
    unsigned = True

    def __init__(self, key: str, meta: dict[str, Any]):
        self.key = key
        self.meta = meta
        self.prefix = meta["prefix"]
        self.name = meta["name"]

    def books(self, *, limit: int | None = None, offset: int = 0, **_: Any) -> Iterator[BulkBook]:
        if limit is not None and limit <= 0:
            return
        seen = 0
        for idx, book in enumerate(_pack_volumes(self.key, _pieces_for_key(self.key)), 1):
            if idx <= offset:
                continue
            yield book
            seen += 1
            if limit is not None and seen >= limit:
                return


for _k, _m in SOURCES.items():
    register_bulk(VerticalSource(_k, _m))
