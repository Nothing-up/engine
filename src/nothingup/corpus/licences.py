"""Canonical Library licence catalogue, nuances, and licence groupings (`library.licences`, `library.licence_groups`).

Every document in `library.documents` carries a `licence_id` foreign key pointing at `library.licences(id)`.
Higher-level build postures (`commercial`, `commercial_clean`, `research`) are represented as rows in
`library.licence_groups` joined via `library.licence_group_members(group_id, licence_id)` so a single grouping
such as `commercial` explicitly enumerates all ~26 constituent licences and their individual legal nuances
(attribution, ShareAlike, US vs AU public-domain cutoffs, database notices, etc.).

Layer 1 (`nothingup.corpus`): zero upward imports. Database reads go through `protocols.get_hook("store_mod")()`
with deterministic fallback to the canonical seed definitions below when running offline or before migration.
"""

from __future__ import annotations

import time as _time
from dataclasses import dataclass
from typing import Any

from nothingup.kernel import protocols as _protocols


@dataclass(frozen=True, slots=True)
class LicenceDef:
    """One distinct licence row in `library.licences`."""

    id: str
    spdx: str | None
    name: str
    short_label: str
    reader_label: str
    commercial_allowed: bool
    requires_attribution: bool
    share_alike: bool
    no_derivatives: bool
    kindle_redistributable: bool
    readable_on_site: bool
    posture: str  # 'commercial_clean' | 'commercial_attributed' | 'non_commercial' | 'unprovenanced'
    url: str
    nuances: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "spdx": self.spdx,
            "name": self.name,
            "short_label": self.short_label,
            "reader_label": self.reader_label,
            "commercial_allowed": self.commercial_allowed,
            "requires_attribution": self.requires_attribution,
            "share_alike": self.share_alike,
            "no_derivatives": self.no_derivatives,
            "kindle_redistributable": self.kindle_redistributable,
            "readable_on_site": self.readable_on_site,
            "posture": self.posture,
            "url": self.url,
            "nuances": self.nuances,
        }


@dataclass(frozen=True, slots=True)
class LicenceGroupDef:
    """One licence group row in `library.licence_groups`."""

    id: str
    label: str
    badge: str
    commercial_allowed: bool
    summary: str
    description: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "badge": self.badge,
            "commercial_allowed": self.commercial_allowed,
            "summary": self.summary,
            "description": self.description,
        }


LICENCES_SEED: tuple[LicenceDef, ...] = (
    # ---- Unrestricted / Commercial-Clean --------------------------------------------------------------------
    LicenceDef(
        id="public-domain",
        spdx=None,
        name="Public Domain (Worldwide)",
        short_label="Public domain",
        reader_label="Public domain",
        commercial_allowed=True,
        requires_attribution=False,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=True,
        readable_on_site=True,
        posture="commercial_clean",
        url="https://creativecommons.org/public-domain/pdm/",
        nuances="Copyright expired worldwide: unrestricted commercial and research training, adaptation, and EPUB redistribution without notice obligations.",
    ),
    LicenceDef(
        id="public-domain-us",
        spdx=None,
        name="Public Domain in the United States (pre-1929)",
        short_label="Public domain (US)",
        reader_label="Public domain in the United States",
        commercial_allowed=True,
        requires_attribution=False,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=True,
        readable_on_site=True,
        posture="commercial_clean",
        url="https://www.copyright.gov/public-domain/",
        nuances="Published before 1929 or dedicated to the US public domain: unrestricted commercial model training and Kindle EPUB redistribution.",
    ),
    LicenceDef(
        id="public-domain-au",
        spdx=None,
        name="Public Domain in Australia",
        short_label="Public domain (AU)",
        reader_label="Public domain in Australia (US status not checked)",
        commercial_allowed=True,
        requires_attribution=False,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_clean",
        url="https://www.copyright.org.au/",
        nuances="Out of copyright under Australian law: commercial training is unrestricted, but post-1929 works may still carry US copyright so Kindle EPUB copies are held back unless US status is verified.",
    ),
    LicenceDef(
        id="public-domain-ca",
        spdx=None,
        name="Public Domain in Canada (Faded Page pre-2022 life+50)",
        short_label="Public domain (CA)",
        reader_label="Public domain in Canada (US status not checked)",
        commercial_allowed=True,
        requires_attribution=False,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_clean",
        url="https://www.fadedpage.com/",
        nuances="Entered Canadian public domain under life+50 rules prior to 2022: permitted for commercial training; Kindle redistribution held back where US copyright term differs.",
    ),
    LicenceDef(
        id="public-domain-us-gov",
        spdx="CC0-1.0",
        name="United States Government Work (17 U.S.C. § 105)",
        short_label="Public domain (US Gov)",
        reader_label="United States federal government public domain",
        commercial_allowed=True,
        requires_attribution=False,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=True,
        readable_on_site=True,
        posture="commercial_clean",
        url="https://www.usa.gov/government-copyright",
        nuances="Prepared by US federal officers/employees as part of official duties (e.g. USDA): unrestricted commercial and research use.",
    ),
    # Parliaments and transcripts for the Conversation wing (8 December 2026, migration n5c6d7e8f9a0)
    LicenceDef(
        id="public-domain-nz",
        spdx=None,
        name="No copyright: New Zealand Copyright Act 1994, s 27",
        short_label="Public domain (NZ)",
        reader_label="No copyright under New Zealand law (parliamentary debates, Acts, judgments)",
        commercial_allowed=True,
        requires_attribution=False,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=True,
        readable_on_site=True,
        posture="commercial_clean",
        url="https://www.legislation.govt.nz/act/public/1994/0143/latest/whole.html",
        nuances="s 27(1): no copyright exists in the New Zealand Parliamentary Debates, Bills, Acts or judgments.",
    ),
    LicenceDef(
        id="open-parliament-licence-3.0",
        spdx=None,
        name="Open Parliament Licence v3.0",
        short_label="Open Parliament Licence",
        reader_label="UK Parliament: Open Parliament Licence v3.0",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=True,
        readable_on_site=True,
        posture="commercial_attributed",
        url="https://www.parliament.uk/site-information/copyright-parliament/open-parliament-licence/",
        nuances="Copy, adapt and use commercially with attribution; excludes personal data, third-party material "
        "(written evidence) and the Welsh Senedd's records.",
    ),
    LicenceDef(
        id="ogl-3.0",
        spdx="OGL-UK-3.0",
        name="Open Government Licence v3.0",
        short_label="OGL v3",
        reader_label="UK Open Government Licence v3.0",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=True,
        readable_on_site=True,
        posture="commercial_attributed",
        url="https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/",
        nuances="Copy, adapt and use commercially with attribution (e.g. the Northern Ireland Assembly's Official Report).",
    ),
    LicenceDef(
        id="pending-legal-read",
        spdx=None,
        name="Held pending a legal read",
        short_label="Pending legal read",
        reader_label="Held: rights not yet confirmed for commercial use",
        commercial_allowed=False,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=False,
        posture="non_commercial",
        url="",
        nuances="Gathered but kept out of commercial builds until its terms are read: US Supreme Court transcripts "
        "(contractor-made, no notice), NASA JSC oral histories (no rights statement), the Scottish Parliament's "
        "licence (its party-political clause).",
    ),
    LicenceDef(
        id="cc0-1.0",
        spdx="CC0-1.0",
        name="Creative Commons CC0 1.0 Universal",
        short_label="CC0 1.0",
        reader_label="CC0 (no rights reserved)",
        commercial_allowed=True,
        requires_attribution=False,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=True,
        readable_on_site=True,
        posture="commercial_clean",
        url="https://creativecommons.org/publicdomain/zero/1.0/",
        nuances="All copyright and neighbouring database rights waived worldwide (e.g. British Library 19th-century books, arXiv CC0 metadata): no attribution required.",
    ),
    LicenceDef(
        id="own",
        spdx=None,
        name="Nothing Up First-Party Text",
        short_label="Nothing Up own work",
        reader_label="Written by Nothing Up",
        commercial_allowed=True,
        requires_attribution=False,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=True,
        readable_on_site=True,
        posture="commercial_clean",
        url="",
        nuances="Authored directly by Nothing Up with full first-party commercial and research rights.",
    ),
    LicenceDef(
        id="thorp-code-written",
        spdx=None,
        name="Nothing Up Deterministic Code-Generated Text",
        short_label="Code-written (Nothing Up)",
        reader_label="Written by our code",
        commercial_allowed=True,
        requires_attribution=False,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=True,
        readable_on_site=True,
        posture="commercial_clean",
        url="",
        nuances="Generated deterministically by Nothing Up's own code and verifiers without third-party teacher weights: clean for commercial and research use.",
    ),
    LicenceDef(
        id="mit",
        spdx="MIT",
        name="MIT License",
        short_label="MIT",
        reader_label="MIT",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_clean",
        url="https://opensource.org/license/mit",
        nuances="Permissive software/dataset licence (TinyGSM, Node.js, Svelte, MLX, llama.cpp docs): unrestricted commercial training; preserve copyright notice when redistributing source files.",
    ),
    LicenceDef(
        id="apache-2.0",
        spdx="Apache-2.0",
        name="Apache License 2.0",
        short_label="Apache-2.0",
        reader_label="Apache 2.0",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_clean",
        url="https://www.apache.org/licenses/LICENSE-2.0",
        nuances="Permissive licence with explicit patent grant (SmolTalk, Hermes Function Calling, Mathlib4, Swift): commercial training and deployment allowed; preserve attribution/NOTICE in provenance.",
    ),
    LicenceDef(
        id="bsd-3-clause",
        spdx="BSD-3-Clause",
        name="BSD 3-Clause License",
        short_label="BSD-3-Clause",
        reader_label="BSD 3-Clause",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_clean",
        url="https://opensource.org/license/bsd-3-clause",
        nuances="Permissive BSD licence: commercial use allowed; retain copyright notice and do not use contributor names to endorse derived products.",
    ),
    LicenceDef(
        id="psf-2.0",
        spdx="PSF-2.0",
        name="Python Software Foundation License 2.0",
        short_label="PSF-2.0",
        reader_label="Python Software Foundation 2.0",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_clean",
        url="https://docs.python.org/3/license.html",
        nuances="Permissive PSF licence covering official Python documentation: commercial training and derivatives permitted with copyright notice.",
    ),
    LicenceDef(
        id="ecma-alternative-copyright",
        spdx="BSD-2-Clause",
        name="Ecma International Permissive Specification License",
        short_label="Ecma permissive",
        reader_label="Ecma permissive specification licence",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_clean",
        url="https://tc39.es/ecma262/",
        nuances="BSD-style alternative copyright notice on ECMA-262 specification text: allows commercial use and derivative works with copyright notice.",
    ),
    # ---- Commercial with Attribution / ShareAlike -----------------------------------------------------------
    LicenceDef(
        id="cc-by",
        spdx="CC-BY-4.0",
        name="Creative Commons Attribution (multi-version)",
        short_label="CC BY",
        reader_label="CC BY (credit the author)",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_attributed",
        url="https://creativecommons.org/licenses/by/4.0/",
        nuances="Commercial training and deployment permitted; each item's author/source credit travels in the model passport.",
    ),
    LicenceDef(
        id="cc-by-2.5",
        spdx="CC-BY-2.5",
        name="Creative Commons Attribution 2.5 Generic",
        short_label="CC BY 2.5",
        reader_label="CC BY 2.5 (credit the author)",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_attributed",
        url="https://creativecommons.org/licenses/by/2.5/",
        nuances="Commercial use permitted (e.g. Android developer docs) provided attribution is preserved.",
    ),
    LicenceDef(
        id="cc-by-3.0",
        spdx="CC-BY-3.0",
        name="Creative Commons Attribution 3.0 Unported",
        short_label="CC BY 3.0",
        reader_label="CC BY 3.0 (credit the author)",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_attributed",
        url="https://creativecommons.org/licenses/by/3.0/",
        nuances="Commercial use permitted (e.g. V8 and web.dev articles) provided credit and a link to the licence are recorded.",
    ),
    LicenceDef(
        id="cc-by-4.0",
        spdx="CC-BY-4.0",
        name="Creative Commons Attribution 4.0 International",
        short_label="CC BY 4.0",
        reader_label="CC BY 4.0 (credit the author)",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_attributed",
        url="https://creativecommons.org/licenses/by/4.0/",
        nuances="Covers Commonwealth legislation, royal commissions, eSafety, OpenMathReasoning, OpenStax and Australian web crawls: commercial use allowed with source attribution and change notice.",
    ),
    LicenceDef(
        id="cc-by-3.0-igo",
        spdx="CC-BY-3.0-IGO",
        name="Creative Commons Attribution 3.0 Intergovernmental Organization",
        short_label="CC BY 3.0 IGO",
        reader_label="CC BY 3.0 IGO (credit the organisation)",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_attributed",
        url="https://creativecommons.org/licenses/by/3.0/igo/",
        nuances="World Bank Open Knowledge Repository publications: commercial use permitted with credit to the World Bank and a link to the licence.",
    ),
    LicenceDef(
        id="cc-by-sa",
        spdx="CC-BY-SA-4.0",
        name="Creative Commons Attribution-ShareAlike (multi-version)",
        short_label="CC BY-SA",
        reader_label="CC BY-SA (credit, share alike)",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=True,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_attributed",
        url="https://creativecommons.org/licenses/by-sa/4.0/",
        nuances="Covers multi-era StackExchange and arXiv CC BY-SA papers: commercial use permitted; adapted text distributions carry ShareAlike.",
    ),
    LicenceDef(
        id="cc-by-sa-2.5",
        spdx="CC-BY-SA-2.5",
        name="Creative Commons Attribution-ShareAlike 2.5",
        short_label="CC BY-SA 2.5",
        reader_label="CC BY-SA 2.5 (credit, share alike)",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=True,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_attributed",
        url="https://creativecommons.org/licenses/by-sa/2.5/",
        nuances="Covers MDN Web Docs and Hefferon Linear Algebra: commercial use permitted with attribution; adapted text excerpts stay ShareAlike.",
    ),
    LicenceDef(
        id="cc-by-sa-3.0",
        spdx="CC-BY-SA-3.0",
        name="Creative Commons Attribution-ShareAlike 3.0",
        short_label="CC BY-SA 3.0",
        reader_label="CC BY-SA 3.0 (credit, share alike)",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=True,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_attributed",
        url="https://creativecommons.org/licenses/by-sa/3.0/",
        nuances="Covers HoTT Book and Debian Handbook: commercial use permitted with attribution; adapted text stays ShareAlike.",
    ),
    LicenceDef(
        id="cc-by-sa-4.0",
        spdx="CC-BY-SA-4.0",
        name="Creative Commons Attribution-ShareAlike 4.0 International",
        short_label="CC BY-SA 4.0",
        reader_label="CC BY-SA 4.0 (credit, share alike)",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=True,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_attributed",
        url="https://creativecommons.org/licenses/by-sa/4.0/",
        nuances="Covers Wikipedia, Wikisource, Wikibooks and ProofWiki: commercial training permitted; record source credit in passport and keep adapted text excerpts ShareAlike.",
    ),
    LicenceDef(
        id="odc-by-1.0",
        spdx="ODC-By-1.0",
        name="Open Data Commons Attribution License 1.0",
        short_label="ODC-By 1.0",
        reader_label="ODC-By 1.0 (credit the source)",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_attributed",
        url="https://opendatacommons.org/licenses/by/1-0/",
        nuances="Database attribution licence (FineWeb-Edu, FineMath): explicitly permits commercial model training and deployment provided database attribution is published.",
    ),
    LicenceDef(
        id="cdla-sharing-1.0",
        spdx="CDLA-Sharing-1.0",
        name="Community Data License Agreement - Sharing - 1.0",
        short_label="CDLA-Sharing 1.0",
        reader_label="CDLA-Sharing 1.0 (credit, share alike)",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=True,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_attributed",
        url="https://cdla.io/sharing-1-0/",
        nuances="Topical-Chat's Community Data License Agreement: commercial use permitted with credit; shared adaptations stay under CDLA-Sharing 1.0.",
    ),
    LicenceDef(
        id="w3c-software-and-document",
        spdx="W3C-20150513",
        name="W3C Software and Document Notice and License",
        short_label="W3C Document/Software",
        reader_label="W3C Software and Document Licence",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_attributed",
        url="https://www.w3.org/Consortium/Legal/2015/copyright-software-and-document",
        nuances="Permits commercial copying and derivatives with W3C notice; modified specifications may not be represented as official W3C standards.",
    ),
    LicenceDef(
        id="permissive-per-file",
        spdx=None,
        name="Permissive Open-Source Licences (Verified Per File)",
        short_label="Permissive per-file",
        reader_label="A permissive licence, file by file",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_attributed",
        url="",
        nuances="Stack-Edu Python and JavaScript files admitted only when file-level SPDX detection confirms MIT, Apache-2.0, BSD or ISC; copyleft and unlicensed files are filtered out.",
    ),
    LicenceDef(
        id="permissive-per-page",
        spdx=None,
        name="Permissive Documentation Licences (Verified Per Page)",
        short_label="Permissive per-page",
        reader_label="A permissive licence, page by page",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_attributed",
        url="https://www.kernel.org/doc/man-pages/licenses.html",
        nuances="Linux man-pages carrying per-page permissive licences (BSD, MIT, verbatim manual licences) with per-page notices preserved.",
    ),
    LicenceDef(
        id="falcon-llm-licence",
        spdx="Apache-2.0",
        name="Falcon LLM Permissive Licence (Apache-2.0 Based)",
        short_label="Falcon LLM",
        reader_label="Falcon LLM licence",
        commercial_allowed=True,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="commercial_attributed",
        url="https://falconllm.tii.ae/falcon-terms-and-conditions.html",
        nuances="TII Falcon Apache-2.0-based terms: permits commercial fine-tuning, distillation, and deployment with attribution and no naming requirement.",
    ),
    # ---- Non-Commercial / Research Only ---------------------------------------------------------------------
    LicenceDef(
        id="cc-by-nc",
        spdx="CC-BY-NC-4.0",
        name="Creative Commons Attribution-NonCommercial",
        short_label="CC BY-NC",
        reader_label="CC BY-NC (non-commercial, credit the author)",
        commercial_allowed=False,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="non_commercial",
        url="https://creativecommons.org/licenses/by-nc/4.0/",
        nuances="Permits academic and non-commercial research training with author credit; excluded from Commercial builds.",
    ),
    LicenceDef(
        id="cc-by-nc-3.0",
        spdx="CC-BY-NC-3.0",
        name="Creative Commons Attribution-NonCommercial 3.0",
        short_label="CC BY-NC 3.0",
        reader_label="CC BY-NC 3.0 (non-commercial, credit the author)",
        commercial_allowed=False,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="non_commercial",
        url="https://creativecommons.org/licenses/by-nc/3.0/",
        nuances="Covers Eloquent JavaScript: open for non-commercial research and education; held back from Commercial builds.",
    ),
    LicenceDef(
        id="cc-by-nc-4.0",
        spdx="CC-BY-NC-4.0",
        name="Creative Commons Attribution-NonCommercial 4.0 International",
        short_label="CC BY-NC 4.0",
        reader_label="CC BY-NC 4.0 (non-commercial, credit the author)",
        commercial_allowed=False,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="non_commercial",
        url="https://creativecommons.org/licenses/by-nc/4.0/",
        nuances="Covers Nothing Up's released synthetic, Australian-localised, identity and safety corpora: open for research; commercial deployment requires separate Nothing Up licensing.",
    ),
    LicenceDef(
        id="cc-by-nc-sa",
        spdx="CC-BY-NC-SA-4.0",
        name="Creative Commons Attribution-NonCommercial-ShareAlike",
        short_label="CC BY-NC-SA",
        reader_label="CC BY-NC-SA (non-commercial, share alike)",
        commercial_allowed=False,
        requires_attribution=True,
        share_alike=True,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="non_commercial",
        url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        nuances="Non-commercial research use only with attribution and ShareAlike; excluded from Commercial builds.",
    ),
    LicenceDef(
        id="cc-by-nc-sa-4.0",
        spdx="CC-BY-NC-SA-4.0",
        name="Creative Commons Attribution-NonCommercial-ShareAlike 4.0",
        short_label="CC BY-NC-SA 4.0",
        reader_label="CC BY-NC-SA 4.0 (non-commercial, share alike)",
        commercial_allowed=False,
        requires_attribution=True,
        share_alike=True,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="non_commercial",
        url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        nuances="Covers NC-licensed OpenStax textbooks: open for research builds, excluded from Commercial builds.",
    ),
    LicenceDef(
        id="cc-by-nc-sa-3.0-igo",
        spdx="CC-BY-NC-SA-3.0-IGO",
        name="Creative Commons Attribution-NonCommercial-ShareAlike 3.0 IGO",
        short_label="CC BY-NC-SA 3.0 IGO",
        reader_label="CC BY-NC-SA 3.0 IGO (non-commercial, share alike)",
        commercial_allowed=False,
        requires_attribution=True,
        share_alike=True,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="non_commercial",
        url="https://creativecommons.org/licenses/by-nc-sa/3.0/igo/",
        nuances="Covers FAO intergovernmental publications under NC-SA terms: research group only.",
    ),
    LicenceDef(
        id="cc-by-nc-nd",
        spdx="CC-BY-NC-ND-4.0",
        name="Creative Commons Attribution-NonCommercial-NoDerivatives",
        short_label="CC BY-NC-ND",
        reader_label="CC BY-NC-ND",
        commercial_allowed=False,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=True,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="non_commercial",
        url="https://creativecommons.org/licenses/by-nc-nd/4.0/",
        nuances="Parliament of Australia Hansard debates and questions: open for non-commercial research analysis; excluded from Commercial models and derivative text redistribution.",
    ),
    LicenceDef(
        id="commonwealth-au",
        spdx="CC-BY-NC-ND-3.0-AU",
        name="Commonwealth of Australia Parliamentary Terms (CC BY-NC-ND)",
        short_label="Commonwealth AU (NC-ND)",
        reader_label="Commonwealth of Australia: CC BY-NC-ND",
        commercial_allowed=False,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=True,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="non_commercial",
        url="https://www.aph.gov.au/Help/Copyright",
        nuances="Official Parliamentary Hansard copyright notice: permits non-commercial research use; held back from Commercial builds.",
    ),
    LicenceDef(
        id="ashby-estate-noncommercial",
        spdx=None,
        name="W. Ross Ashby Estate Non-Profit Scholarly Notice",
        short_label="Ashby Estate (non-profit)",
        reader_label="Ashby estate: non-profit use only",
        commercial_allowed=False,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="non_commercial",
        url="",
        nuances="Cybernetics archive permission restricted to non-profit scholarly research.",
    ),
    LicenceDef(
        id="ai2-arc-nc",
        spdx=None,
        name="AI2 ARC Non-Commercial Research Terms",
        short_label="AI2 Research (NC)",
        reader_label="AI2 non-commercial research",
        commercial_allowed=False,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="non_commercial",
        url="https://allenai.org/data/arc",
        nuances="Allen Institute for AI research corpus terms: non-commercial research and benchmarking only.",
    ),
    LicenceDef(
        id="ice-academic-nc",
        spdx=None,
        name="ICE-Australia Academic Research Licence",
        short_label="ICE Academic (NC)",
        reader_label="ICE-Australia: academic research only",
        commercial_allowed=False,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="non_commercial",
        url="https://www.ice-corpora.uzh.ch/",
        nuances="International Corpus of English (Macquarie University Australian component): academic research licence, excluded from Commercial builds.",
    ),
    LicenceDef(
        id="mixed-nc",
        spdx=None,
        name="Composite Corpus Including Non-Commercial Schedules",
        short_label="Mixed (includes NC)",
        reader_label="Mixed statutory, court and parliamentary terms (includes NC)",
        commercial_allowed=False,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="non_commercial",
        url="",
        nuances="Composite legal/parliamentary corpora (such as Open Australian Legal Corpus) combining CC BY legislation with NC court/Hansard schedules; conservatively gated to Research until split per document.",
    ),
    LicenceDef(
        id="archive-per-item-nc",
        spdx=None,
        name="Internet Archive Per-Item Research Collection",
        short_label="Archive per-item (NC)",
        reader_label="Internet Archive per-item research terms",
        commercial_allowed=False,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="non_commercial",
        url="https://archive.org/about/terms.php",
        nuances="Scanned archival volumes carrying item-by-item scholarly/non-commercial metadata; held back from Commercial builds unless individually cleared.",
    ),
    LicenceDef(
        id="noncommercial-archive",
        spdx=None,
        name="Non-Commercial Public Technical Archive (Standards & OSS Mailing Lists)",
        short_label="Non-commercial archive",
        reader_label="Public technical archive (non-commercial research only)",
        commercial_allowed=False,
        requires_attribution=True,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="non_commercial",
        url="",
        nuances="Public standards and open-source engineering mailing-list archives (IETF BCP 78/79, W3C, Python core, Linux kernel lore.kernel.org): strictly confined to non-commercial Research builds and never admitted to Commercial builds.",
    ),
    LicenceDef(
        id="gpl-2.0",
        spdx="GPL-2.0-only",
        name="GNU General Public License v2.0",
        short_label="GPL-2.0",
        reader_label="GPL 2.0",
        commercial_allowed=False,
        requires_attribution=True,
        share_alike=True,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="non_commercial",
        url="https://www.gnu.org/licenses/old-licenses/gpl-2.0.html",
        nuances="Strong copyleft licence (Linux kernel docs): house rule restricts copyleft text to the Research group so Commercial models stay free of copyleft claims.",
    ),
    LicenceDef(
        id="gfdl-1.2",
        spdx="GFDL-1.2-only",
        name="GNU Free Documentation License v1.2",
        short_label="GFDL 1.2",
        reader_label="GFDL 1.2",
        commercial_allowed=False,
        requires_attribution=True,
        share_alike=True,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="non_commercial",
        url="https://www.gnu.org/licenses/old-licenses/fdl-1.2.html",
        nuances="Copyleft documentation licence (Stacks Project, Beezer Linear Algebra): assigned to the Research group.",
    ),
    LicenceDef(
        id="gfdl-1.3",
        spdx="GFDL-1.3-only",
        name="GNU Free Documentation License v1.3",
        short_label="GFDL 1.3",
        reader_label="GFDL 1.3",
        commercial_allowed=False,
        requires_attribution=True,
        share_alike=True,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=True,
        posture="non_commercial",
        url="https://www.gnu.org/licenses/fdl-1.3.html",
        nuances="Copyleft documentation licence (ArchWiki, Judson Abstract Algebra): assigned to the Research group.",
    ),
    # ---- Sentinel for unprovenanced rows --------------------------------------------------------------------
    LicenceDef(
        id="unprovenanced",
        spdx=None,
        name="Unprovenanced (Rights Not Recorded)",
        short_label="Unprovenanced",
        reader_label="No rights recorded",
        commercial_allowed=False,
        requires_attribution=False,
        share_alike=False,
        no_derivatives=False,
        kindle_redistributable=False,
        readable_on_site=False,
        posture="unprovenanced",
        url="",
        nuances="Rights not yet verified in the register: excluded from every licence group (both Commercial and Research) until provenanced.",
    ),
)

LICENCES_BY_ID: dict[str, LicenceDef] = {lic.id: lic for lic in LICENCES_SEED}

# Legacy raw strings written into `rights` before `library.licences` normalised them.
LEGACY_ALIASES: dict[str, str] = {
    "Thorp (code-written)": "thorp-code-written",
    "Commonwealth of Australia": "commonwealth-au",
    "public-domain-pre-1929": "public-domain-us",
    "unknown": "unprovenanced",
}

LICENCE_GROUPS_SEED: tuple[LicenceGroupDef, ...] = (
    LicenceGroupDef(
        id="commercial",
        label="Commercial",
        badge="Commercial-permissive",
        commercial_allowed=True,
        summary="Products, customer-facing apps and commercial deployments.",
        description=(
            "Includes every commercial-permissive licence in the Library — unrestricted public domain, CC0, MIT, "
            "Apache-2.0, BSD and PSF, plus attribution and ShareAlike corpora (CC BY, CC BY-SA, ODC-By, W3C). "
            "Excludes all Non-Commercial (NC), copyleft-restricted, and unprovenanced documents."
        ),
    ),
    LicenceGroupDef(
        id="commercial_clean",
        label="Commercial (Unrestricted / Zero Corpus ShareAlike)",
        badge="Unrestricted commercial",
        commercial_allowed=True,
        summary="Public domain, CC0, permissive code licences and Nothing Up first-party text.",
        description=(
            "Strict subset of Commercial containing only public domain, CC0, first-party text, and permissive "
            "software/spec licences (MIT, Apache-2.0, BSD-3-Clause, PSF-2.0, Ecma) with no ShareAlike obligations."
        ),
    ),
    LicenceGroupDef(
        id="research",
        label="Research",
        badge="CC BY-NC 4.0 · Non-commercial",
        commercial_allowed=False,
        summary="Academic study, open benchmarks, classroom learning and non-commercial exploration.",
        description=(
            "Unlocks the full provenanced Library — every Commercial licence plus Non-Commercial research corpora "
            "(CC BY-NC, CC BY-NC-SA, Commonwealth Hansard CC BY-NC-ND, ICE-Australia, AI2 ARC, copyleft docs and "
            "Nothing Up's CC BY-NC 4.0 synthetic reasoning and safety lessons). Excludes unprovenanced rows."
        ),
    ),
)

GROUPS_BY_ID: dict[str, LicenceGroupDef] = {g.id: g for g in LICENCE_GROUPS_SEED}

GROUP_MEMBERS_SEED: dict[str, tuple[str, ...]] = {
    "commercial": tuple(
        lic.id for lic in LICENCES_SEED if lic.posture in ("commercial_clean", "commercial_attributed")
    ),
    "commercial_clean": tuple(lic.id for lic in LICENCES_SEED if lic.posture == "commercial_clean"),
    "research": tuple(
        lic.id for lic in LICENCES_SEED if lic.posture in ("commercial_clean", "commercial_attributed", "non_commercial")
    ),
}

# Default canonical licence for every known Library source (`source` column on `library.documents` and keys in
# `ships/library/library-v1.json`). When a document has its own explicit `rights`, that wins; otherwise its source
# resolves deterministically here.
SOURCE_DEFAULT_LICENCE: dict[str, str] = {
    # Public domain / CC0 / permissive
    "gutenberg": "public-domain-us",
    "gutenberg-australia": "public-domain-au",
    "common-pile-pre-1929": "public-domain-us",
    "common-corpus-english": "public-domain-us",
    "us-pd-news": "public-domain-us",
    "americanstories": "public-domain-us",
    "chronicling-america": "public-domain-us",
    "incunabula": "public-domain",
    "faded-page": "public-domain-ca",
    "blbooks": "cc0-1.0",
    "land-usda": "public-domain-us-gov",
    "tool-arxiv-abstracts": "cc0-1.0",
    "maths-arxiv-cc0": "cc0-1.0",
    "physics-arxiv-cc0": "cc0-1.0",
    "cyber-arxiv-cc0": "cc0-1.0",
    "cyber-papers-cc0": "cc0-1.0",
    "tinygsm": "mit",
    "tool-nodejs": "mit",
    "tool-svelte": "mit",
    "tool-shadcn": "mit",
    "tool-deno": "mit",
    "tool-bun": "mit",
    "tool-vite": "mit",
    "tool-astro": "mit",
    "tool-llama-cpp": "mit",
    "tool-mlx": "mit",
    "smol-smoltalk": "apache-2.0",
    "hermes-function-calling": "apache-2.0",
    "tool-ui-sdk": "apache-2.0",
    "tool-web-almanac": "apache-2.0",
    "tool-transformers-js": "apache-2.0",
    "tool-litert": "apache-2.0",
    "tool-swift": "apache-2.0",
    "maths-mathlib4": "apache-2.0",
    "tool-coremltools": "bsd-3-clause",
    "tool-python-docs": "psf-2.0",
    "tool-ecma262": "ecma-alternative-copyright",
    # Commercial attributed
    "australian-web-1b": "cc-by-4.0",
    "australian-web-5b": "cc-by-4.0",
    "common-pile-loc": "cc-by-4.0",
    "legislation": "cc-by-4.0",
    "legislation-text": "cc-by-4.0",
    "robodebt-hearings": "cc-by-4.0",
    "royal-commissions": "cc-by-4.0",
    # People talking, from Common Pile (8 December): thorp/corpus/sources/common_pile_talk.py
    "common-pile-ubuntu-irc": "public-domain",
    "common-pile-stackexchange": "cc-by-sa",
    "common-pile-github-threads": "permissive-per-file",
    "common-pile-libretexts": "cc-by-sa",
    "common-pile-oercommons": "cc-by-sa",
    "common-pile-pressbooks": "cc-by-sa",
    "common-pile-doab": "cc-by-sa",
    "common-pile-youtube": "cc-by-4.0",
    "common-pile-code-python": "permissive-per-file",
    "common-pile-code-javascript": "permissive-per-file",
    "common-pile-code-typescript": "permissive-per-file",
    "common-pile-code-shell": "permissive-per-file",
    "common-pile-code-c": "permissive-per-file",
    "common-pile-code-cpp": "permissive-per-file",
    "common-pile-code-rust": "permissive-per-file",
    "common-pile-code-go": "permissive-per-file",
    "common-pile-code-java": "permissive-per-file",
    "govinfo-chrg": "public-domain-us-gov",
    "fomc": "public-domain-us-gov",
    "scotus-arguments": "pending-legal-read",
    "nasa-oral-history": "pending-legal-read",
    "pm-transcripts": "cc-by-4.0",
    "rc-hearings": "cc-by-4.0",
    "uk-committee-evidence": "open-parliament-licence-3.0",
    "common-pile-uk-hansard": "open-parliament-licence-3.0",
    "scottish-parliament": "pending-legal-read",
    "ni-assembly": "ogl-3.0",
    "oireachtas": "cc-by-4.0",
    "wikipedia-talk": "cc-by-sa-4.0",
    "pc-hearings": "cc-by-4.0",
    "nt-hansard": "cc-by-4.0",
    "esafety": "cc-by-4.0",
    "childsafety": "cc-by-4.0",
    "openmathreasoning": "cc-by-4.0",
    "function-calling-open": "cc-by-4.0",
    "tool-whatwg": "cc-by-4.0",
    "tool-react": "cc-by-4.0",
    "tool-typescript": "cc-by-4.0",
    "tool-vue": "cc-by-4.0",
    "tool-github-docs": "cc-by-4.0",
    "land-daff": "cc-by-4.0",
    "land-ga": "cc-by-4.0",
    "land-qld": "cc-by-4.0",
    "kno-openstax": "cc-by-4.0",
    "kno-generics": "cc-by-4.0",
    "kno-acara": "cc-by-4.0",
    "maths-arxiv-cc-by": "cc-by",
    "physics-arxiv-cc-by": "cc-by",
    "cyber-arxiv-cc-by": "cc-by",
    "cyber-papers-cc-by": "cc-by",
    "land-fao-by": "cc-by",
    "tool-android": "cc-by-2.5",
    "tool-v8": "cc-by-3.0",
    "tool-webdev": "cc-by-3.0",
    "wikipedia-en": "cc-by-sa-4.0",
    "wikipedia-en-2026": "cc-by-sa-4.0",
    "wikipedia-simple": "cc-by-sa-4.0",
    "wikisource": "cc-by-sa-4.0",
    "perseus-greek": "cc-by-sa-4.0",
    "perseus-latin": "cc-by-sa-4.0",
    "tool-chrome-dev": "cc-by-sa-4.0",
    "tool-raspberry-pi": "cc-by-sa-4.0",
    "tool-ubuntu-desktop": "cc-by-sa-4.0",
    "maths-proofwiki": "cc-by-sa-4.0",
    "kno-wikibooks": "cc-by-sa-4.0",
    "kno-wikiversity": "cc-by-sa-4.0",
    "restraint-taught": "cc-by-sa-4.0",
    "maths-arxiv-cc-by-sa": "cc-by-sa",
    "physics-arxiv-cc-by-sa": "cc-by-sa",
    "cyber-arxiv-cc-by-sa": "cc-by-sa",
    "cyber-papers-cc-by-sa": "cc-by-sa",
    "kno-stackexchange": "cc-by-sa",
    "tool-mdn": "cc-by-sa-2.5",
    "maths-hefferon": "cc-by-sa-2.5",
    "tool-debian-handbook": "cc-by-sa-3.0",
    "maths-hott": "cc-by-sa-3.0",
    "fineweb-edu": "odc-by-1.0",
    "fineweb-full": "odc-by-1.0",
    "fineweb-edu-full": "odc-by-1.0",
    "biorxiv-en-cc-by": "cc-by-4.0",
    "medrxiv-en-cc-by": "cc-by-4.0",
    "wikisource-en-all": "cc-by-sa-4.0",
    "standard-ebooks": "cc0-1.0",
    "us-federal-register": "public-domain-us-gov",
    "us-ecfr": "public-domain-us-gov",
    "oapen-en-cc-by": "cc-by-4.0",
    "epmc-oa-en-cc-by": "cc-by",
    "uk-legislation-en": "ogl-3.0",
    "worldbank-okr-en": "cc-by-3.0-igo",
    "otl-en-cc-by": "cc-by",
    "us-code-en": "public-domain-us-gov",
    "doaj-en-cc-by": "cc-by",
    "eu-regulations-en": "cc-by-4.0",
    "oecd-economic-outlook-en": "cc-by-4.0",
    "abs-cpi-en": "cc-by-4.0",
    "finemath": "odc-by-1.0",
    "finemath-3": "odc-by-1.0",
    "tool-w3c": "w3c-software-and-document",
    "tool-w3c-notes": "w3c-software-and-document",
    "stack-edu-python": "permissive-per-file",
    "stack-edu-javascript": "permissive-per-file",
    "stack-edu-c": "permissive-per-file",
    "stack-edu-cpp": "permissive-per-file",
    "stack-edu-rust": "permissive-per-file",
    "stack-edu-shell": "permissive-per-file",
    "stack-edu-sql": "permissive-per-file",
    "tool-man-pages": "permissive-per-page",
    # Vertical packs — commercial-permissive (6 December)
    "kno-stackexchange-tech": "cc-by-sa",
    "vert-robotics-ros2-docs": "cc-by-4.0",
    "vert-robotics-ros2-interfaces": "apache-2.0",
    "vert-robotics-px4-docs": "cc-by-4.0",
    "vert-robotics-mavlink": "mit",
    "vert-robotics-ardupilot-wiki": "cc-by-sa-3.0",
    "vert-robotics-sim-rtos": "apache-2.0",
    "vert-robotics-stackexchange": "cc-by-sa",
    "vert-robotics-arxiv-cc-by": "cc-by",
    "vert-ag-usda-handbooks": "public-domain-us-gov",
    "vert-ag-apvma": "cc-by-4.0",
    "vert-ag-stackexchange": "cc-by-sa",
    "vert-ag-epmc-cc-by": "cc-by",
    "vert-mining-usgs": "public-domain-us-gov",
    "vert-mining-usbm-niosh": "public-domain-us-gov",
    "vert-mining-ga-au": "cc-by-4.0",
    "vert-mining-omf": "mit",
    "vert-mining-stackexchange": "cc-by-sa",
    "vert-mining-epmc-oa": "cc-by",
    "vert-health-openfda": "public-domain-us-gov",
    "vert-health-medlineplus": "public-domain-us-gov",
    "vert-health-fhir": "cc0-1.0",
    "vert-health-stackexchange": "cc-by-sa",
    "vert-health-epmc-cc-by": "cc-by",
    # Intellectual forums & open peer review — commercial-permissive (15 December)
    "for-se-maths-logic": "cc-by-sa",
    "for-se-sciences": "cc-by-sa",
    "for-se-humanities-gov": "cc-by-sa",
    "for-open-peer-review": "cc-by",
    "for-biostars": "cc-by-4.0",
    # Model Context Protocol (MCP) — commercial-permissive (15 December)
    "tool-mcp-spec": "apache-2.0",
    "tool-mcp-docs": "cc-by-4.0",
    "tool-mcp-extensions": "apache-2.0",
    "tool-mcp-sdks": "permissive-per-file",
    "for-mcp-discussions": "permissive-per-file",
    # Common Pile v0.1 high-value expansion — commercial-permissive (15 December)
    "common-pile-arxiv": "cc-by-sa",
    "common-pile-pubmed": "cc-by",
    "common-pile-pes2o": "cc-by-sa",
    "common-pile-uspto": "public-domain-us-gov",
    "common-pile-caselaw": "public-domain-us",
    "common-pile-usgpo": "public-domain-us-gov",
    "common-pile-regulations": "public-domain-us-gov",
    "common-pile-bhl": "cc-by",
    "common-pile-peps": "cc0-1.0",
    "common-pile-pdr": "cc-by-sa",
    "common-pile-news": "cc-by",
    "common-pile-wikimedia-extra": "cc-by-sa-4.0",
    # Open knowledge, formal proof, standards & ANZ sovereign expansion — commercial-permissive (15 December)
    "tool-rust-rfcs": "apache-2.0",
    "maths-isabelle-afp": "bsd-3-clause",
    "maths-oeis": "cc-by-sa-4.0",
    "sci-nasa-ntrs": "public-domain-us-gov",
    "sci-nist-pubs": "public-domain-us-gov",
    "gov-nz-legislation": "public-domain-nz",
    "gov-au-pc-reports": "cc-by-4.0",
    "kno-wiktionary": "cc-by-sa-4.0",
    # Irish (Gaeilge) & Hiberno-English commercial-clean wing (21 December)
    "irish-hplt-ga": "cc0-1.0",
    "irish-fineweb2-ga": "odc-by-1.0",
    "irish-wikipedia-ga": "cc-by-sa-3.0",
    "irish-oireachtas-ga": "cc-by-4.0",
    "irish-statute-book": "cc-by-4.0",
    "irish-opus-parallel-ga-en": "cc-by-4.0",
    "irish-pd-literature": "public-domain",
    "irish-sft-bilingual-v1": "apache-2.0",
    # Character wing expansion — commercial-eligible (15 December)
    "char-au-inquiries": "cc-by-4.0",
    "char-us-tribunals-oversight": "public-domain-us-gov",
    "char-uk-inquiries": "ogl-3.0",
    "char-intl-human-rights": "public-domain",
    "char-oa-ethics-philosophy": "cc-by",
    "char-open-philosophy-books": "cc-by-4.0",
    "char-wikisource-character": "cc-by-sa-4.0",
    "char-se-character-forums": "cc-by-sa",
    "char-safety-wildjailbreak": "odc-by-1.0",
    "char-safety-aegis": "cc-by-4.0",
    "char-who-she-is-synth": "own",
    "char-traits-dialogues": "thorp-code-written",
    "char-ratings-synth": "thorp-code-written",
    "char-authors-explained": "apache-2.0",
    "char-moral-reasoning": "apache-2.0",
    # Bertrand Russell compliant sources (15 December, sources/bertrand_russell.py)
    "uk-hansard-lords-russell": "open-parliament-licence-3.0",
    "oa-bertrand-russell": "cc-by",
    # Non-commercial / research
    "hansard": "cc-by-nc-nd",
    "hansard-speech": "cc-by-nc-nd",
    "hansard-qwn": "cc-by-nc-nd",
    "reasoning-traces": "cc-by-nc-nd",
    "ice-aus": "ice-academic-nc",
    "open-australian-legal": "mixed-nc",
    "au-localised": "unprovenanced",  # mixed per-document; matches library_sources.py (inherits upstream source licence)
    "au-identity": "own",  # Nothing Up first-party text (aligned with library_sources.INTERNAL_SOURCES)
    "au-ratings": "commonwealth-au",  # mixed per-document; matches library_sources.py (Commonwealth AU / derived)
    "ratings-ncd": "cc-by-nc-4.0",
    # Character wing expansion — non-commercial / pending legal read (NEVER admitted to Commercial)
    "char-za-trc-report": "pending-legal-read",
    "char-za-trc-hearings": "pending-legal-read",
    "char-za-trc-decisions": "pending-legal-read",
    "char-safety-pku-nc": "cc-by-nc-4.0",
    "archive": "archive-per-item-nc",
    "tool-eloquent-js": "cc-by-nc-3.0",
    "maths-openstax": "cc-by-nc-sa-4.0",
    "kno-openstax-nc": "cc-by-nc-sa-4.0",
    "maths-arxiv-cc-by-nc-sa": "cc-by-nc-sa",
    "cyber-arxiv-cc-by-nc-sa": "cc-by-nc-sa",
    "cyber-papers-cc-by-nc": "cc-by-nc",
    "cyber-papers-cc-by-nc-sa": "cc-by-nc-sa",
    "cyber-ashby-intro": "ashby-estate-noncommercial",
    "land-fao-nc": "cc-by-nc-sa-3.0-igo",
    "kno-arc-corpus": "ai2-arc-nc",
    "arc-corpus": "ai2-arc-nc",
    "tool-linux-docs": "gpl-2.0",
    "maths-stacks": "gfdl-1.2",
    "maths-beezer": "gfdl-1.2",
    "tool-arch-wiki": "gfdl-1.3",
    "maths-judson": "gfdl-1.3",
    # Vertical packs — non-commercial / research only (6 December)
    "vert-robotics-arxiv-nc": "cc-by-nc-sa",
    "vert-ag-epmc-nc": "cc-by-nc",
    "vert-mining-epmc-nc": "cc-by-nc",
    "vert-health-epmc-nc": "cc-by-nc",
    # Intellectual forums & technical mailing lists — non-commercial / research only (15 December)
    "for-discourse-rust": "cc-by-nc-sa",
    "for-discourse-python": "cc-by-nc-sa",
    "for-discourse-ethresearch": "cc-by-nc-sa",
    "for-ml-ietf": "noncommercial-archive",
    "for-ml-w3c": "noncommercial-archive",
    "for-ml-python": "noncommercial-archive",
    "for-ml-lkml": "noncommercial-archive",
    # Open knowledge expansion — non-commercial / research only (15 December)
    "kno-mit-ocw": "cc-by-nc-sa-4.0",
    # Single-licence catalogued sources reconciled into library.sources (7 December)
    "chronicling-america-direct": "public-domain-us",
    "slnsw": "public-domain-au",
    "slv": "public-domain-au",
    "slq": "cc-by-4.0",
    "masakhane-mt": "cc-by-4.0",
    "nchlt-xhosa": "cc-by-4.0",
    "safety-open": "odc-by-1.0",
    # Cached taught vertical distillation packs (7 December)
    "taught-robotics": "apache-2.0",
    "taught-agriculture": "apache-2.0",
    "taught-mining": "apache-2.0",
    "taught-health": "apache-2.0",
    # Cuneiform, Trove, gated & utility sources (reconciled so every registered bulk source has a canonical posture)
    "cdli": "cc-by-sa-4.0",  # CDLI metadata/transliterations are CC BY-SA (non-clean ShareAlike)
    "etcsl": "cc-by-nc-sa",  # Oxford ETCSL: CC BY-NC-SA 3.0, research and teaching only
    "annomi": "pending-legal-read",  # repository ships no license; transcript rights need a legal read
    "trove": "pending-legal-read",     # NLA API terms (research-only / non-commercial)
    "institutional-books": "pending-legal-read",
    "folder": "unprovenanced",
    # Ai2's Dolma 3, the parts that pass the commercial-base test (9 December, catalog.DOLMA3_KEYS)
    "dolma3-mix-150b": "odc-by-1.0",
    "dolma3-mix-6t": "odc-by-1.0",
    "dolma3-cranemath": "odc-by-1.0",
    "dolma3-megamatt": "odc-by-1.0",
    "dolma3-wiki-rcqa": "cc-by-sa-4.0",  # Wikipedia's passages travel with the questions
    "dolma3-qwq-traces": "odc-by-1.0",
    "dolma3-longmino-synth": "odc-by-1.0",
    "dolma3-nemotron-qa": "odc-by-1.0",
    "dolma3-math-books": "odc-by-1.0",
    "dolma3-cranecode": "permissive-per-file",
}

# Dolma 3's cool-down sets with the 37 industry tests' items taken out (11 December, decision 607,
# sources/dolma3_clean.py): each `<parent>-c37` copies its parent's row
for _p in ("dolma3-nemotron-qa", "dolma3-cranemath", "dolma3-wiki-rcqa", "dolma3-qwq-traces", "dolma3-math-books", "dolma3-cranecode"):
    SOURCE_DEFAULT_LICENCE[_p + "-c37"] = SOURCE_DEFAULT_LICENCE[_p]

# Primary wing assignment by source when ingesting/backfilling `library.documents.wing`.
SOURCE_DEFAULT_WING: dict[str, str] = {
    "gutenberg": "english",
    "gutenberg-australia": "english",
    "common-pile-pre-1929": "english",
    "common-corpus-english": "english",
    "us-pd-news": "english",
    "americanstories": "english",
    "chronicling-america": "english",
    "faded-page": "english",
    "blbooks": "english",
    "common-pile-loc": "english",
    "australian-web-1b": "english",
    "australian-web-5b": "english",
    "hansard": "english",
    "hansard-speech": "english",
    "ice-aus": "english",
    "legislation": "english",
    "legislation-text": "english",
    # Knowledge
    "fineweb-edu": "knowledge",
    "wikipedia-en": "knowledge",
    "wikipedia-en-2026": "knowledge",
    "wikipedia-simple": "knowledge",
    "open-australian-legal": "knowledge",
    "land-daff": "knowledge",
    "land-ga": "knowledge",
    "land-qld": "knowledge",
    "land-usda": "knowledge",
    "land-fao-by": "knowledge",
    "land-fao-nc": "knowledge",
    "physics-arxiv-cc-by": "knowledge",
    "physics-arxiv-cc-by-sa": "knowledge",
    "physics-arxiv-cc0": "knowledge",
    "kno-wikibooks": "knowledge",
    "kno-wikiversity": "knowledge",
    "kno-openstax": "knowledge",
    "kno-openstax-nc": "knowledge",
    "kno-stackexchange": "knowledge",
    "kno-generics": "knowledge",
    "kno-acara": "knowledge",
    "kno-arc-corpus": "knowledge",
    # Skills
    "finemath": "skills",
    "finemath-3": "skills",
    "openmathreasoning": "skills",
    "tinygsm": "skills",
    "stack-edu-python": "skills",
    "stack-edu-javascript": "skills",
    "stack-edu-c": "skills",
    "stack-edu-cpp": "skills",
    "stack-edu-rust": "skills",
    "stack-edu-shell": "skills",
    "stack-edu-sql": "skills",
    "kno-stackexchange-tech": "knowledge",
    "vert-robotics-ros2-docs": "knowledge",
    "vert-robotics-ros2-interfaces": "skills",
    "vert-robotics-px4-docs": "knowledge",
    "vert-robotics-mavlink": "skills",
    "vert-robotics-ardupilot-wiki": "knowledge",
    "vert-robotics-sim-rtos": "skills",
    "vert-robotics-stackexchange": "knowledge",
    "vert-robotics-arxiv-cc-by": "knowledge",
    "vert-robotics-arxiv-nc": "knowledge",
    "vert-ag-usda-handbooks": "knowledge",
    "vert-ag-apvma": "skills",
    "vert-ag-stackexchange": "knowledge",
    "vert-ag-epmc-cc-by": "knowledge",
    "vert-ag-epmc-nc": "knowledge",
    "vert-mining-usgs": "knowledge",
    "vert-mining-usbm-niosh": "knowledge",
    "vert-mining-ga-au": "knowledge",
    "vert-mining-omf": "skills",
    "vert-mining-stackexchange": "knowledge",
    "vert-mining-epmc-oa": "knowledge",
    "vert-mining-epmc-nc": "knowledge",
    "vert-health-openfda": "knowledge",
    "vert-health-medlineplus": "knowledge",
    "vert-health-fhir": "skills",
    "vert-health-stackexchange": "knowledge",
    "vert-health-epmc-cc-by": "knowledge",
    "vert-health-epmc-nc": "knowledge",
    # Intellectual forums, open peer review & technical mailing lists (15 December)
    "for-se-maths-logic": "skills",
    "for-se-sciences": "knowledge",
    "for-se-humanities-gov": "knowledge",
    "for-open-peer-review": "skills",
    "for-biostars": "knowledge",
    "for-discourse-rust": "skills",
    "for-discourse-python": "skills",
    "for-discourse-ethresearch": "skills",
    "for-ml-ietf": "skills",
    "for-ml-w3c": "skills",
    "for-ml-python": "skills",
    "for-ml-lkml": "skills",
    # Model Context Protocol (MCP) — commercial-permissive (15 December)
    "tool-mcp-spec": "skills",
    "tool-mcp-docs": "skills",
    "tool-mcp-extensions": "skills",
    "tool-mcp-sdks": "skills",
    "for-mcp-discussions": "skills",
    # Common Pile v0.1 high-value expansion (15 December)
    "common-pile-arxiv": "knowledge",
    "common-pile-pubmed": "knowledge",
    "common-pile-pes2o": "knowledge",
    "common-pile-uspto": "knowledge",
    "common-pile-caselaw": "knowledge",
    "common-pile-usgpo": "knowledge",
    "common-pile-regulations": "knowledge",
    "common-pile-bhl": "knowledge",
    "common-pile-peps": "skills",
    "common-pile-pdr": "english",
    "common-pile-news": "english",
    "common-pile-wikimedia-extra": "knowledge",
    # Open knowledge, formal proof, standards & ANZ sovereign expansion (15 December)
    "tool-rust-rfcs": "skills",
    "maths-isabelle-afp": "skills",
    "maths-oeis": "skills",
    "sci-nasa-ntrs": "knowledge",
    "sci-nist-pubs": "knowledge",
    "gov-nz-legislation": "knowledge",
    "gov-au-pc-reports": "knowledge",
    "kno-wiktionary": "knowledge",
    "kno-mit-ocw": "knowledge",
    # Irish (Gaeilge) & Hiberno-English commercial-clean wing (21 December)
    "irish-hplt-ga": "english",
    "irish-fineweb2-ga": "english",
    "irish-wikipedia-ga": "knowledge",
    "irish-oireachtas-ga": "english",
    "irish-statute-book": "knowledge",
    "irish-opus-parallel-ga-en": "knowledge",
    "irish-pd-literature": "english",
    "irish-sft-bilingual-v1": "conversation",
    "hermes-function-calling": "skills",
    "function-calling-open": "skills",
    "reasoning-traces": "skills",
    "archive": "skills",
    # Conversation
    "smol-smoltalk": "conversation",
    "hansard-qwn": "conversation",
    "robodebt-hearings": "conversation",
    "common-pile-ubuntu-irc": "conversation",
    "common-pile-stackexchange": "conversation",
    "common-pile-github-threads": "conversation",
    "common-pile-libretexts": "knowledge",
    "common-pile-oercommons": "knowledge",
    "common-pile-pressbooks": "knowledge",
    "common-pile-doab": "knowledge",
    "common-pile-youtube": "conversation",
    "common-pile-code-python": "skills",
    "common-pile-code-javascript": "skills",
    "common-pile-code-typescript": "skills",
    "common-pile-code-shell": "skills",
    "common-pile-code-c": "skills",
    "common-pile-code-cpp": "skills",
    "common-pile-code-rust": "skills",
    "common-pile-code-go": "skills",
    "common-pile-code-java": "skills",
    "govinfo-chrg": "conversation",
    "fomc": "conversation",
    "scotus-arguments": "conversation",
    "nasa-oral-history": "conversation",
    "pm-transcripts": "conversation",
    "rc-hearings": "conversation",
    "uk-committee-evidence": "conversation",
    "common-pile-uk-hansard": "conversation",
    "scottish-parliament": "conversation",
    "ni-assembly": "conversation",
    "oireachtas": "conversation",
    "wikipedia-talk": "conversation",
    "pc-hearings": "conversation",
    "nt-hansard": "conversation",
    "au-localised": "conversation",
    # Character
    "au-identity": "character",
    "au-ratings": "character",
    "ratings-ncd": "character",
    "royal-commissions": "character",
    "esafety": "character",
    "childsafety": "character",
    "wikisource": "character",
    "restraint-taught": "character",
    "char-au-inquiries": "character",
    "char-us-tribunals-oversight": "character",
    "char-uk-inquiries": "character",
    "char-intl-human-rights": "character",
    "char-za-trc-report": "character",
    "char-za-trc-hearings": "character",
    "char-za-trc-decisions": "character",
    "char-oa-ethics-philosophy": "character",
    "char-open-philosophy-books": "character",
    "char-wikisource-character": "character",
    "char-se-character-forums": "character",
    "char-safety-wildjailbreak": "character",
    "char-safety-aegis": "character",
    "char-safety-pku-nc": "character",
    "char-who-she-is-synth": "character",
    "char-traits-dialogues": "character",
    "char-ratings-synth": "character",
    "char-authors-explained": "character",
    "char-moral-reasoning": "character",
    "uk-hansard-lords-russell": "english",
    "oa-bertrand-russell": "character",
    "dolma3-mix-150b": "english",
    "dolma3-mix-6t": "english",
    "fineweb-full": "knowledge",
    "fineweb-edu-full": "knowledge",
    "biorxiv-en-cc-by": "knowledge",
    "medrxiv-en-cc-by": "knowledge",
    "wikisource-en-all": "knowledge",
    "standard-ebooks": "knowledge",
    "us-federal-register": "knowledge",
    "us-ecfr": "knowledge",
    "oapen-en-cc-by": "knowledge",
    "epmc-oa-en-cc-by": "knowledge",
    "uk-legislation-en": "knowledge",
    "worldbank-okr-en": "knowledge",
    "otl-en-cc-by": "knowledge",
    "us-code-en": "knowledge",
    "doaj-en-cc-by": "knowledge",
    "eu-regulations-en": "knowledge",
    "oecd-economic-outlook-en": "knowledge",
    "abs-cpi-en": "knowledge",
    "dolma3-cranemath": "skills",
    "dolma3-megamatt": "skills",
    "dolma3-wiki-rcqa": "knowledge",
    "dolma3-qwq-traces": "skills",
    "dolma3-longmino-synth": "knowledge",
    "dolma3-nemotron-qa": "knowledge",
    "dolma3-math-books": "skills",
    "dolma3-cranecode": "skills",
}

# Dolma 3's cool-down sets with the 37 industry tests' items taken out (11 December, decision 607,
# sources/dolma3_clean.py): each `<parent>-c37` copies its parent's row
for _p in ("dolma3-nemotron-qa", "dolma3-cranemath", "dolma3-wiki-rcqa", "dolma3-qwq-traces", "dolma3-math-books", "dolma3-cranecode"):
    SOURCE_DEFAULT_WING[_p + "-c37"] = SOURCE_DEFAULT_WING[_p]


def normalise_licence_id(raw_rights: str | None, source: str | None = None) -> str:
    """Resolve a raw `rights` key (and optional `source`) to a valid `library.licences.id`."""
    raw = (raw_rights or "").strip()
    if raw:
        if raw in LICENCES_BY_ID:
            return raw
        if raw in LEGACY_ALIASES:
            return LEGACY_ALIASES[raw]
        lowered = raw.lower()
        if lowered in LICENCES_BY_ID:
            return lowered
        if lowered in LEGACY_ALIASES:
            return LEGACY_ALIASES[lowered]
    src = (source or "").strip()
    if src and src in SOURCE_DEFAULT_LICENCE:
        return SOURCE_DEFAULT_LICENCE[src]
    return "unprovenanced"


def wing_for_source(source: str | None) -> str | None:
    """Default wing (`english`, `knowledge`, `skills`, `conversation`, `character`) for a document source."""
    src = (source or "").strip()
    if not src:
        return None
    if src in SOURCE_DEFAULT_WING:
        return SOURCE_DEFAULT_WING[src]
    if src.startswith(("tool-", "maths-", "cyber-")):
        return "skills"
    if src.startswith(("kno-", "land-")):
        return "knowledge"
    return None


def get_licence(key: str | None, source: str | None = None) -> LicenceDef | None:
    """Look up a `LicenceDef` by raw key or alias; returns `None` when an explicit unknown string was passed."""
    raw = (key or "").strip()
    if not raw and source:
        src_lic = SOURCE_DEFAULT_LICENCE.get(source.strip())
        if src_lic:
            return LICENCES_BY_ID.get(src_lic)
    if not raw:
        return LICENCES_BY_ID["unprovenanced"]
    if raw in LICENCES_BY_ID:
        return LICENCES_BY_ID[raw]
    if raw in LEGACY_ALIASES:
        return LICENCES_BY_ID[LEGACY_ALIASES[raw]]
    return None


def rights_posture_map() -> dict[str, str]:
    """Every valid rights key (canonical + legacy aliases, excluding `unprovenanced`) -> posture."""
    out = {lic.id: lic.posture for lic in LICENCES_SEED if lic.id != "unprovenanced"}
    for alias, target in LEGACY_ALIASES.items():
        if target != "unprovenanced" and target in out:
            out[alias] = out[target]
    return out


def reader_rights_map() -> dict[str, tuple[str, bool, bool]]:
    """Every valid rights key (canonical + legacy aliases, including `unprovenanced`) -> `(label, read, kindle)`."""
    out = {
        lic.id: (lic.reader_label, lic.readable_on_site, lic.kindle_redistributable)
        for lic in LICENCES_SEED
    }
    for alias, target in LEGACY_ALIASES.items():
        if target in out and alias != "unknown":
            out[alias] = out[target]
    return out


_GROUP_CACHE_TTL = 60.0
_GROUP_CACHE: dict[str, tuple[float, tuple[dict[str, Any], list[dict[str, Any]], bool]]] = {}


def invalidate_group_cache() -> None:
    """Clear the cached licence-group membership & document counts."""
    _GROUP_CACHE.clear()


def group_licences_from_db_or_seed(group_id: str) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Return `(group_dict, member_licence_dicts, from_postgres)` for `group_id`.

    Queries `library.licence_groups`, `library.licence_group_members`, and `library.licences` in Postgres first
    (including live per-licence document and character counts from `library.documents`), and falls back cleanly
    to the seed definitions if Postgres is unavailable or not yet migrated.
    """
    gid = group_id.strip().lower()
    if gid not in GROUPS_BY_ID:
        raise ValueError(f"unknown licence group {group_id!r}; choose from {', '.join(GROUPS_BY_ID)}")
    now = _time.monotonic()
    hit = _GROUP_CACHE.get(gid)
    if hit is not None and (now - hit[0]) < _GROUP_CACHE_TTL:
        g_cached, m_cached, pg_cached = hit[1]
        return dict(g_cached), [dict(x) for x in m_cached], pg_cached
    try:
        from sqlalchemy import text

        store = _protocols.get_hook("store_mod")()
        with store.session() as s:
            g_row = (
                s.execute(
                    text(
                        "SELECT id, label, badge, commercial_allowed, summary, description "
                        "FROM library.licence_groups WHERE id = :gid"
                    ),
                    {"gid": gid},
                )
                .mappings()
                .first()
            )
            if g_row is not None:
                m_rows = (
                    s.execute(
                        text(
                            """
                            SELECT l.id, l.spdx, l.name, l.short_label, l.reader_label,
                                   l.commercial_allowed, l.requires_attribution, l.share_alike,
                                   l.no_derivatives, l.kindle_redistributable, l.readable_on_site,
                                   l.posture, l.url, l.nuances,
                                   COUNT(d.id) AS document_count,
                                   COALESCE(SUM(d.chars), 0) AS total_chars
                            FROM library.licence_group_members gm
                            JOIN library.licences l ON l.id = gm.licence_id
                            LEFT JOIN library.documents d ON d.licence_id = l.id
                            WHERE gm.group_id = :gid
                            GROUP BY l.id
                            ORDER BY
                              CASE l.posture
                                WHEN 'commercial_clean' THEN 0
                                WHEN 'commercial_attributed' THEN 1
                                WHEN 'non_commercial' THEN 2
                                ELSE 3
                              END,
                              l.id
                            """
                        ),
                        {"gid": gid},
                    )
                    .mappings()
                    .all()
                )
                members = [
                    {
                        **dict(r),
                        "document_count": int(r["document_count"] or 0),
                        "total_chars": int(r["total_chars"] or 0),
                    }
                    for r in m_rows
                ]
                res = (dict(g_row), members, True)
                _GROUP_CACHE[gid] = (now, res)
                return res
    except Exception:  # noqa: BLE001 - fall back to seed when running offline or before migration
        pass

    group_def = GROUPS_BY_ID[gid]
    member_ids = GROUP_MEMBERS_SEED.get(gid, ())
    members = [
        {**LICENCES_BY_ID[lid].as_dict(), "document_count": 0, "total_chars": 0}
        for lid in member_ids
        if lid in LICENCES_BY_ID
    ]
    res = (group_def.as_dict(), members, False)
    _GROUP_CACHE[gid] = (now, res)
    return res
