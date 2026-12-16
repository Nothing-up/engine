"""Fill the 20 missing Reach countries across s4.faction_registry, s4.country_notes, s4.faction_leanings, s4.country_ai, and s4.continents.

Revision ID: d4e5f6a7b8c9
Revises: c3d4e5f6a7b8
Create Date: 2026-11-30 10:25:00.000000
"""

from __future__ import annotations

import json

from alembic import op
from sqlalchemy import text

revision = "d4e5f6a7b8c9"
down_revision = "c3d4e5f6a7b8"
branch_labels = None
depends_on = None


REGISTRY_ROWS: list[tuple[str, str, int, dict]] = [
    ("bg", "Bulgaria", 41, {
        "key": "insait", "name": "INSAIT", "short": "INSAIT", "site": "https://insait.ai",
        "hq": "Sofia", "founded": "2022", "open": True, "focus": "open fleet", "category": "lab", "kind": "institute",
        "flagship": ["BgGPT-Gemma-2-27B", "BgGPT-7B"],
        "blurb": "the Sofia house built with ETH Zurich and EPFL: open Bulgarian and European models trained on EuroHPC iron.",
    }),
    ("cl", "Chile", 42, {
        "key": "cenia", "name": "CENIA", "short": "CENIA", "site": "https://cenia.cl",
        "hq": "Santiago", "founded": "2021", "open": True, "focus": "open fleet", "category": "lab", "kind": "institute",
        "flagship": ["Latam-GPT"],
        "blurb": "Chile's national AI centre and lead steward of Latam-GPT, an open-weight model built across Latin America.",
    }),
    ("hk", "Hong Kong", 43, {
        "key": "hkgai", "name": "HKGAI", "short": "HKGAI", "site": "https://www.hkgai.org",
        "hq": "Hong Kong", "founded": "2023", "open": False, "focus": "enterprise", "category": "lab", "kind": "consortium",
        "flagship": ["HKGAI V1"],
        "blurb": "the university consortium led from HKUST building sovereign Cantonese, Mandarin, and English models for public and civic use.",
    }),
    ("gr", "Greece", 44, {
        "key": "athena-ilsp", "name": "Athena RC (ILSP)", "short": "Athena RC", "site": "https://www.ilsp.gr",
        "hq": "Athens", "founded": "1991", "open": True, "focus": "open fleet", "category": "lab", "kind": "institute",
        "flagship": ["Meltemi-7B", "Krikri-8B"],
        "blurb": "Athens's language-technology institute behind Meltemi and Krikri, the flagship open-weight Greek language models.",
    }),
    ("lv", "Latvia", 45, {
        "key": "tilde", "name": "Tilde", "short": "Tilde", "site": "https://tilde.ai",
        "hq": "Riga", "founded": "1991", "open": True, "focus": "open fleet", "category": "lab", "kind": "company",
        "flagship": ["TildeOpen LLM"],
        "blurb": "Riga's language-technology house building open multilingual models for Baltic and smaller European tongues.",
    }),
    ("si", "Slovenia", 46, {
        "key": "ijs", "name": "Jožef Stefan Institute", "short": "JSI", "site": "https://www.ijs.si",
        "hq": "Ljubljana", "founded": "1949", "open": True, "focus": "open fleet", "category": "lab", "kind": "institute",
        "flagship": ["GaMS-9B", "GaMS-27B"],
        "blurb": "Slovenia's flagship research institute, training the open GaMS Slovene models on the EuroHPC Vega supercomputer.",
    }),
    ("hu", "Hungary", 47, {
        "key": "nytk", "name": "NYTK", "short": "NYTK", "site": "https://nytud.hu",
        "hq": "Budapest", "founded": "1949", "open": True, "focus": "open fleet", "category": "lab", "kind": "institute",
        "flagship": ["PULI-LlumiX-32K"],
        "blurb": "the Hungarian Research Centre for Linguistics, maintaining the open PULI family of Hungarian language models.",
    }),
    ("ee", "Estonia", 48, {
        "key": "tartunlp", "name": "TartuNLP", "short": "TartuNLP", "site": "https://nlp.cs.ut.ee",
        "hq": "Tartu", "founded": "2014", "open": True, "focus": "open fleet", "category": "lab", "kind": "university",
        "flagship": ["EstLLM", "Neurotõlge"],
        "blurb": "University of Tartu's NLP group, building open Finno-Ugric models and translation infrastructure for digital-first Estonia.",
    }),
    ("is", "Iceland", 49, {
        "key": "mideind", "name": "Miðeind", "short": "Miðeind", "site": "https://mideind.is",
        "hq": "Reykjavik", "founded": "2015", "open": True, "focus": "open fleet", "category": "lab", "kind": "company",
        "flagship": ["Greynir", "Icelandic LLM"],
        "blurb": "Reykjavik's language-technology lab keeping Icelandic alive in modern models on geothermal compute.",
    }),
    ("sk", "Slovakia", 50, {
        "key": "kinit", "name": "KInIT", "short": "KInIT", "site": "https://kinit.sk",
        "hq": "Bratislava", "founded": "2020", "open": True, "focus": "open fleet", "category": "lab", "kind": "institute",
        "flagship": ["SlovakBERT", "LLaMA-SK"],
        "blurb": "Slovakia's independent AI institute focusing on Central European language models, safety audits, and disinformation detection.",
    }),
    ("ro", "Romania", 51, {
        "key": "racai", "name": "RACAI", "short": "RACAI", "site": "https://www.racai.ro",
        "hq": "Bucharest", "founded": "1994", "open": True, "focus": "open fleet", "category": "lab", "kind": "institute",
        "flagship": ["RoLlama", "RoBERT"],
        "blurb": "the Romanian Academy's AI institute maintaining open Romanian corpora and the RoLlama model family.",
    }),
    ("lu", "Luxembourg", 52, {
        "key": "luxprovide", "name": "LuxProvide", "short": "LuxProvide", "site": "https://www.luxprovide.lu",
        "hq": "Bissen", "founded": "2019", "open": True, "focus": "enterprise", "category": "lab", "kind": "public",
        "flagship": ["MeluXina AI Factory"],
        "blurb": "operator of the MeluXina EuroHPC supercomputer and Luxembourg's sovereign AI Factory for European model training.",
    }),
    ("lt", "Lithuania", 53, {
        "key": "neurotechnology", "name": "Neurotechnology", "short": "Neurotechnology", "site": "https://www.neurotechnology.com",
        "hq": "Vilnius", "founded": "1990", "open": False, "focus": "enterprise", "category": "lab", "kind": "company",
        "flagship": ["SentiVeillance", "Lithuanian ASR"],
        "blurb": "Vilnius's long-standing applied AI house building biometric, speech, and Baltic language models.",
    }),
    ("hr", "Croatia", 54, {
        "key": "takelab", "name": "TakeLab", "short": "TakeLab", "site": "https://takelab.fer.hr",
        "hq": "Zagreb", "founded": "2011", "open": True, "focus": "open fleet", "category": "lab", "kind": "university",
        "flagship": ["CroSloEngual", "BERTić"],
        "blurb": "University of Zagreb's NLP group building shared Croatian, Slovene, and South Slavic open language resources.",
    }),
    ("pe", "Peru", 55, {
        "key": "ia-pucp", "name": "IA-PUCP", "short": "IA-PUCP", "site": "https://investigacion.pucp.edu.pe",
        "hq": "Lima", "founded": "2019", "open": True, "focus": "open fleet", "category": "lab", "kind": "university",
        "flagship": ["Andean-NLP", "Latam-GPT partner"],
        "blurb": "Lima's academic AI group advancing Peruvian Spanish and indigenous Quechua language technology within Latam-GPT.",
    }),
    ("mk", "North Macedonia", 56, {
        "key": "fcse-ukim", "name": "FCSE UKIM", "short": "FCSE UKIM", "site": "https://www.finki.ukim.mk",
        "hq": "Skopje", "founded": "2011", "open": True, "focus": "open fleet", "category": "lab", "kind": "university",
        "flagship": ["Macedonian-LLM"],
        "blurb": "Skopje's computer science faculty building open Macedonian corpora and national language models.",
    }),
    ("al", "Albania", 57, {
        "key": "akshi-ai", "name": "AKSHI AI Lab", "short": "AKSHI AI", "site": "https://akshi.gov.al",
        "hq": "Tirana", "founded": "2007", "open": False, "focus": "agents", "category": "lab", "kind": "public",
        "flagship": ["e-Albania Assistant"],
        "blurb": "Albania's national digital-government agency deploying Albanian-language public-service assistants and EU-acquis translation tools.",
    }),
    ("me", "Montenegro", 58, {
        "key": "ucg-ai", "name": "UCG AI Lab", "short": "UCG AI", "site": "https://www.ucg.ac.me",
        "hq": "Podgorica", "founded": "2020", "open": True, "focus": "open fleet", "category": "lab", "kind": "university",
        "flagship": ["EuroCC Montenegro"],
        "blurb": "University of Montenegro's computing lab linking Adriatic researchers to European HPC and regional Slavic NLP.",
    }),
    ("li", "Liechtenstein", 59, {
        "key": "uni-li-ai", "name": "University of Liechtenstein AI", "short": "Uni LI AI", "site": "https://www.uni.li",
        "hq": "Vaduz", "founded": "1961", "open": True, "focus": "enterprise", "category": "lab", "kind": "university",
        "flagship": ["RegTech & DACH AI"],
        "blurb": "Vaduz's small research house focused on financial-regulation AI and EEA-aligned governance in the alpine DACH corridor.",
    }),
    ("pg", "Papua New Guinea", 60, {
        "key": "pnguot-nlp", "name": "PNGUoT Computing", "short": "PNGUoT", "site": "https://www.unitech.ac.pg",
        "hq": "Lae", "founded": "1965", "open": True, "focus": "open fleet", "category": "lab", "kind": "university",
        "flagship": ["Tok Pisin NLP"],
        "blurb": "Lae's technological university working on Tok Pisin and low-resource Melanesian language preservation.",
    }),
]

COUNTRY_NOTES_ROWS: list[tuple[str, list[str], dict, list[str]]] = [
    ("bg", [
        "Bulgaria pulled off one of the quietest coups in European AI by founding INSAIT in Sofia with ETH Zurich and EPFL rather than waiting for Brussels to hand it a lab. Instead of chasing trillion-parameter prestige, it built BgGPT on open weights and EuroHPC compute so Bulgarian schools, courts, and businesses would not be reduced to badly translated English.",
        "The result is a country punching several weight classes above its GDP in open European models, proving that a well-anchored institute with serious academic governance can attract world-class researchers back to Southeastern Europe.",
    ], {
        "name": "Punches Above Its Tonnage",
        "admired": "INSAIT's BgGPT family and academic partnerships show how a smaller EU member can build genuine open-weight capability instead of remaining a pure API importer.",
        "concern": "Domestic private capital and local datacentre capacity remain thin, leaving flagship training reliant on shared European supercomputers.",
    }, ["https://insait.ai", "https://bggpt.ai"]),
    ("cl", [
        "Chile treats language models the way it treats astronomy: as regional public infrastructure that works best when neighbours pool their skies. Through CENIA in Santiago, it has coordinated Latam-GPT, an open-weight effort across dozens of Latin American universities and institutions.",
        "With abundant solar and hydro potential in the north and south and a steady regulatory climate, Chile is positioning itself as South America's sober, open-science hub rather than a hype market.",
    ], {
        "name": "Clear Skies Over the Andes",
        "admired": "Coordinating Latam-GPT across borders gives Latin American Spanish and Portuguese a genuine open alternative to US-centric training mixtures.",
        "concern": "Exporting raw lithium while importing almost all finished silicon still leaves regional compute vulnerable to external supply bottlenecks.",
    }, ["https://cenia.cl"]),
    ("hk", [
        "Hong Kong sits at the narrowest seam between Western frontier APIs and mainland Chinese open-weight ecosystems—blocked from direct access to several US labs while hosting some of Asia's strongest university AI departments. Its answer has been HKGAI, a university-led consortium building sovereign Cantonese, Mandarin, and English models.",
        "Because Cantonese is poorly served by global models trained mostly on Putonghua and English, local model work here is as much about cultural and civic survival as commercial finance.",
    ], {
        "name": "Two Systems, One Tokenizer",
        "admired": "World-class university talent at HKUST, HKU, and CUHK keeps Hong Kong deeply relevant in foundational research and open-weight adaptation.",
        "concern": "Export controls on frontier accelerators and US API geo-blocks squeeze local startups between two competing regulatory blocs.",
    }, ["https://www.hkgai.org"]),
    ("gr", [
        "Greece approaches language models through the lens of a language that has been written down for three millennia and has no intention of being mangled by English-first tokenizers. Athena Research Center's ILSP built Meltemi and Krikri as open-weight Greek models, backed by the national Pharos AI Factory initiative.",
        "Pairing classical linguistic depth with EU supercomputing grants, Greece is turning open national models into shared public utilities for tourism, shipping, and public administration.",
    ], {
        "name": "Three Thousand Years of Corpus",
        "admired": "Meltemi and Krikri give Greek speakers clean, open-weight models without forcing every institution onto foreign closed APIs.",
        "concern": "Brain drain of senior ML engineers to Western Europe and the US still makes sustaining commercial scale hard.",
    }, ["https://www.ilsp.gr"]),
    ("lv", [
        "Latvia has spent three decades solving the problem that small European languages face whenever a new wave of software arrives: either build your own language technology or watch your language disappear from daily tools. Riga's Tilde has carried that work straight into the LLM era with the EU-backed TildeOpen multilingual model.",
        "Rather than pretending to rival Silicon Valley, Latvia focuses on practical, open-weight multilingual fluency across Baltic and Eastern European tongues.",
    ], {
        "name": "Small Language, Sharp Tools",
        "admired": "TildeOpen demonstrates that Europe's smaller languages can be served cleanly in open weights when public grants back proven domain specialists.",
        "concern": "Tiny domestic market size means commercial labs must win pan-European contracts just to cover training runs.",
    }, ["https://tilde.ai"]),
    ("si", [
        "Slovenia is a two-million-person country that quietly hosts one of Europe's busiest EuroHPC supercomputers, Vega, alongside the Jožef Stefan Institute in Ljubljana. That pairing gave Slovenia the iron and the researchers to build GaMS, an open generative model family tailored to Slovene.",
        "It is a textbook case of European shared-infrastructure policy working as intended: sovereign language capability without sovereign-wealth-fund budgets.",
    ], {
        "name": "Vega in the Valley",
        "admired": "Hosting EuroHPC Vega and shipping open GaMS models gives Slovenia outsized influence in European open-science AI.",
        "concern": "Commercial startup density lags behind its strong public research base.",
    }, ["https://www.ijs.si"]),
    ("hu", [
        "Hungarian is famously unrelated to every neighbouring language in Central Europe, which makes off-the-shelf English-heavy models painfully inefficient on Hungarian text. The Hungarian Research Centre for Linguistics (NYTK) tackled that directly with the open PULI model family.",
        "Hungary's strength is careful, academically grounded linguistics and engineering; its challenge is keeping that talent and compute plugged into broader European collaborations.",
    ], {
        "name": "Agglutinative by Nature",
        "admired": "NYTK's PULI models preserve high-quality Hungarian generation in open weights where commercial models routinely waste tokens.",
        "concern": "Friction over EU research funding mechanisms risks isolating strong Hungarian university teams from continental compute pools.",
    }, ["https://nytud.hu"]),
    ("ee", [
        "Estonia built the world's most digitised state long before transformers existed, so its question with AI is unusually concrete: how do you put language models inside public services without breaking citizen trust or losing Estonian fluency? TartuNLP leads the open academic side while the state integrates AI across e-government.",
        "Small, pragmatic, and allergic to bureaucracy, Estonia treats AI as plumbing for a tiny population rather than a grand geopolitical theatre.",
    ], {
        "name": "Digital Republic, Plain Spoken",
        "admired": "Deep e-government maturity and TartuNLP's open Finno-Ugric models give Estonia a clean path to accountable public-sector AI.",
        "concern": "High reliance on external cloud providers for heavy inference creates long-term sovereignty exposure.",
    }, ["https://nlp.cs.ut.ee"]),
    ("is", [
        "Iceland has two unusual advantages in the age of language models: a fiercely protected language spoken by fewer than four hundred thousand people, and an electricity grid that is effectively 100% renewable hydro and geothermal. Miðeind in Reykjavik has worked tirelessly to ensure Icelandic survives in both open corpora and frontier models.",
        "Meanwhile, Iceland's cool climate and cheap clean power have made it one of Europe's most coveted sites for green AI training datacentres.",
    ], {
        "name": "Geothermal and Grammatically Intact",
        "admired": "Pairing 100% renewable compute hosting with deliberate preservation of a tiny national language is a model for small nations everywhere.",
        "concern": "Most of the green compute hosted on Icelandic soil trains foreign proprietary models rather than local public infrastructure.",
    }, ["https://mideind.is"]),
    ("sk", [
        "Slovakia's AI posture is anchored by KInIT in Bratislava, an independent non-profit institute built to bridge Slovak universities and industry without waiting for state ministries to move. Its work spans Slovak language models, model auditing, and automated disinformation detection.",
        "With a heavily nuclear-powered grid and strong engineering schools, Slovakia has the ingredients for reliable European AI infrastructure if domestic policy stabilises.",
    ], {
        "name": "Quiet Audit on the Danube",
        "admired": "KInIT's focus on open Slovak models and rigorous evaluation/disinformation research punches well above its headcount.",
        "concern": "Limited venture capital and political volatility make retaining senior AI researchers domestically an uphill battle.",
    }, ["https://kinit.sk"]),
    ("ro", [
        "Romania exports enormous quantities of software engineering talent across Europe and the US, while at home the Romanian Academy's RACAI and university labs maintain open Romanian corpora and the RoLlama family of models.",
        "With a balanced low-carbon power mix and a deep technical workforce, Romania is steadily shifting from outsourced software delivery toward owning its own language and applied AI stack.",
    ], {
        "name": "Engineers Without Borders",
        "admired": "Deep engineering talent and open Romanian models like RoLlama give the country a strong technical floor.",
        "concern": "Most value capture still accrues to foreign multinationals employing Romanian engineers rather than domestic model houses.",
    }, ["https://www.racai.ro"]),
    ("lu", [
        "Luxembourg plays the same role in European AI that it plays in European finance: a compact, well-funded crossroads with outsized infrastructure. Through LuxProvide and the MeluXina supercomputer, it operates one of the EU's flagship AI Factories.",
        "Rather than chasing consumer chatbots, Luxembourg focuses on sovereign European compute, multilingual compliance, and regulated financial-sector deployment.",
    ], {
        "name": "Small Duchy, Large Rack",
        "admired": "MeluXina and the EU AI Factory programme turn Luxembourg into practical shared compute infrastructure for European startups.",
        "concern": "Almost all compute demand is cross-border and finance-skewed, with few home-grown foundation-model labs.",
    }, ["https://www.luxprovide.lu"]),
    ("lt", [
        "Lithuania has built one of Northern Europe's most energetic applied-tech and fintech ecosystems, anchored in Vilnius by long-standing AI houses like Neurotechnology alongside a fast-growing startup scene and Baltic language initiatives.",
        "Pragmatic and security-conscious, Lithuania leans heavily into applied enterprise AI, speech/biometrics, and EU-aligned digital resilience.",
    ], {
        "name": "Baltic Pragmatism",
        "admired": "Strong commercial engineering culture and decades of applied AI expertise at firms like Neurotechnology.",
        "concern": "Local foundation-model training remains modest compared to Western European peers.",
    }, ["https://www.neurotechnology.com"]),
    ("hr", [
        "Croatia's AI story is split between sharp university NLP work—led by TakeLab at the University of Zagreb, which built shared Croatian and South Slavic open models—and an ambitious robotics and engineering startup scene.",
        "Because Croatian, Serbian, Bosnian, and Montenegrin share a mutually intelligible core, open models built in Zagreb naturally serve a wider Adriatic region.",
    ], {
        "name": "Shared Tongue, Open Weights",
        "admired": "TakeLab's open South Slavic models maximise reach across closely related languages with disciplined academic budgets.",
        "concern": "Commercial model labs remain scarce, leaving local enterprises mostly dependent on imported frontier APIs.",
    }, ["https://takelab.fer.hr"]),
    ("pe", [
        "Peru approaches AI from the reality of a multilingual Andean nation where Spanish sits alongside Quechua and dozens of indigenous languages that global models barely recognise. University groups like IA-PUCP in Lima participate in Latam-GPT while pushing local language preservation.",
        "Public AI governance is still young, making open academic collaboration across Latin America the most practical route to local capability.",
    ], {
        "name": "Voices of the Altiplano",
        "admired": "Academic commitment to Quechua and Andean Spanish keeps indigenous languages on the map inside regional open-model efforts.",
        "concern": "Minimal local GPU infrastructure and fragmented digital connectivity slow adoption outside Lima.",
    }, ["https://investigacion.pucp.edu.pe"]),
    ("mk", [
        "North Macedonia's AI capability is concentrated around FCSE at Ss. Cyril and Methodius University in Skopje, where researchers are assembling open Macedonian corpora and national language models so a two-million-speaker language is not left behind.",
        "Outside the university, a lively IT outsourcing sector supplies engineers to European firms while slowly seeding local applied-AI products.",
    ], {
        "name": "Small Corpus, Determined Hands",
        "admired": "Dedicated university stewardship of Macedonian NLP ensures open-source representation for an under-resourced European language.",
        "concern": "Scarce domestic compute and heavy emigration of young engineers constrain independent scaling.",
    }, ["https://www.finki.ukim.mk"]),
    ("al", [
        "Albania surprised larger European states by moving almost all citizen services online through e-Albania and experimenting early with AI assistants and automated EU-acquis legal translation via AKSHI.",
        "Backed by an overwhelmingly hydro-powered grid, its ambitions are state-led and practical: using language models to speed up public administration and European integration.",
    ], {
        "name": "Hydro-Powered Bureaucracy",
        "admired": "Clean hydroelectric power and bold e-government adoption give Albania a fast testbed for public-sector AI tools.",
        "concern": "Heavy reliance on closed vendor partnerships and limited domestic research depth create governance and lock-in risks.",
    }, ["https://akshi.gov.al"]),
    ("me", [
        "Montenegro's AI footprint is small and academic, led by the University of Montenegro's computing faculty and its EuroCC national competence centre connecting local researchers to European supercomputers.",
        "Sharing a linguistic continuum with Croatia and Serbia allows Montenegrin developers to benefit directly from open regional South Slavic models.",
    ], {
        "name": "Adriatic Outpost",
        "admired": "Active participation in Europe's EuroCC HPC network gives a tiny nation access to continental compute.",
        "concern": "Tiny domestic market and minimal private R&D keep Montenegro primarily a consumer of external AI tools.",
    }, ["https://www.ucg.ac.me"]),
    ("li", [
        "Liechtenstein is a principality of forty thousand people wedged between Switzerland and Austria, tightly integrated into the European Economic Area and DACH financial markets. Its AI focus at the University of Liechtenstein is accordingly specialised: regulatory compliance, financial governance, and trustworthy enterprise deployment.",
        "Powered cleanly by Alpine hydro and plugged into Swiss and EU frameworks, it treats AI as precision governance rather than raw scale.",
    ], {
        "name": "Alpine Precision",
        "admired": "Clean EEA/Swiss regulatory alignment and focused financial-compliance research suit its scale.",
        "concern": "Too small to sustain independent model training, relying entirely on regional and global open/closed providers.",
    }, ["https://www.uni.li"]),
    ("pg", [
        "Papua New Guinea is the most linguistically diverse nation on Earth—home to more than eight hundred living languages alongside Tok Pisin and English—which makes it the ultimate stress test for the claim that modern language models speak for humanity.",
        "Researchers at PNGUoT in Lae and international partners focus on Tok Pisin and community-led language documentation, proving that open, tiny, locally inspectable models matter most where big tech has zero commercial incentive to show up.",
    ], {
        "name": "Eight Hundred Tongues",
        "admired": "Community-grounded Tok Pisin and Melanesian language work highlights why open, small-footprint models are essential for global linguistic survival.",
        "concern": "Severe power, connectivity, and hardware constraints leave almost all frontier AI completely out of reach locally.",
    }, ["https://www.unitech.ac.pg"]),
]

LEANINGS_ROWS: list[tuple[str, str, str, str, str, str]] = [
    ("bg", "open", "low", "low", "strong", "EU AI Act member with strong open-weight academic leadership through INSAIT's BgGPT."),
    ("cl", "open", "low", "low", "partial", "Open regional collaboration via CENIA and Latam-GPT; national AI bill advancing with transparency provisions."),
    ("hk", "mixed", "medium", "high", "partial", "University open-weight adaptation alongside commercial finance adoption; subject to local national-security speech rules."),
    ("gr", "open", "low", "low", "strong", "EU AI Act member investing in open-weight national models (Meltemi, Krikri) and public AI Factory compute."),
    ("lv", "open", "low", "low", "strong", "EU AI Act member championing open multilingual European models through TildeOpen."),
    ("si", "open", "low", "low", "strong", "EU AI Act member pairing EuroHPC Vega with open national models (GaMS) and strong academic openness."),
    ("hu", "open", "medium", "low", "strong", "EU AI Act framework on paper with open academic models (PULI), though state-media concentration raises domestic information concerns."),
    ("ee", "open", "low", "low", "strong", "EU AI Act member with transparent digital-government practices and open academic Finno-Ugric NLP."),
    ("is", "open", "low", "low", "strong", "EEA alignment with EU AI rules, strong civic transparency, and deliberate preservation of Icelandic in open corpora."),
    ("sk", "open", "low", "low", "strong", "EU AI Act member with independent open-model and disinformation-auditing research led by KInIT."),
    ("ro", "open", "low", "low", "strong", "EU AI Act member with open academic Romanian models (RoLlama) and a large European engineering workforce."),
    ("lu", "open", "low", "medium", "strong", "EU AI Act member hosting sovereign European EuroHPC compute (MeluXina) with strict financial compliance."),
    ("lt", "mixed", "low", "medium", "strong", "EU AI Act member with active commercial applied-AI sector and strong Baltic digital-resilience posture."),
    ("hr", "open", "low", "low", "strong", "EU AI Act member with open academic South Slavic language models led by TakeLab in Zagreb."),
    ("pe", "open", "low", "low", "partial", "Early national AI law focused on human-centric use; academic groups lean open through Latam-GPT."),
    ("mk", "open", "low", "low", "partial", "EU candidate aligning gradually with European standards; open university NLP work in Skopje."),
    ("al", "mixed", "medium", "low", "partial", "State-led e-government AI deployment moving fast toward EU alignment, with closed vendor partnerships."),
    ("me", "open", "low", "low", "partial", "EU candidate plugged into EuroCC HPC networks; minimal commercial AI concentration."),
    ("li", "open", "low", "medium", "strong", "EEA member mirroring EU AI Act and Swiss privacy standards with focused financial-compliance research."),
    ("pg", "open", "low", "low", "weak", "No dedicated AI provenance statute yet; local university work focuses on open low-resource language preservation."),
]

COUNTRY_AI_ROWS: list[tuple[str, str, str, float, dict[str, int]]] = [
    ("al", "Buys in", "None", 0.03, {"hydro": 95, "solar": 5}),
    ("bg", "Buys in", "Open weights", 0.15, {"nuclear": 40, "coal": 30, "solar": 14, "hydro": 9, "wind": 4, "gas": 3}),
    ("ee", "Buys in", "Open (small & edge)", 0.08, {"oil": 50, "wind": 22, "solar": 14, "biomass": 14}),
    ("gr", "Buys in", "Open weights", 0.25, {"gas": 36, "solar": 22, "wind": 22, "coal": 10, "hydro": 10}),
    ("hr", "Buys in", "Research", 0.08, {"hydro": 45, "gas": 20, "wind": 16, "nuclear": 12, "solar": 7}),
    ("hu", "Buys in", "Open weights", 0.18, {"nuclear": 45, "gas": 24, "solar": 22, "coal": 6, "wind": 3}),
    ("is", "Buys in", "Open (small & edge)", 0.35, {"hydro": 70, "geothermal": 30}),
    ("li", "Buys in", "Research", 0.02, {"hydro": 78, "solar": 22}),
    ("lt", "Buys in", "Enterprise (closed)", 0.10, {"wind": 45, "gas": 20, "solar": 18, "hydro": 12, "biomass": 5}),
    ("lu", "Buys in", "Research", 0.12, {"wind": 38, "solar": 24, "biomass": 22, "gas": 10, "hydro": 6}),
    ("lv", "Buys in", "Open weights", 0.08, {"hydro": 55, "gas": 25, "biomass": 12, "wind": 5, "solar": 3}),
    ("me", "Buys in", "Research", 0.02, {"hydro": 54, "coal": 38, "wind": 8}),
    ("mk", "Buys in", "Research", 0.03, {"coal": 48, "hydro": 25, "gas": 15, "solar": 10, "wind": 2}),
    ("ro", "Buys in", "Open weights", 0.22, {"hydro": 30, "nuclear": 20, "gas": 18, "wind": 14, "coal": 12, "solar": 6}),
    ("si", "Buys in", "Open weights", 0.10, {"nuclear": 36, "hydro": 32, "coal": 18, "solar": 10, "gas": 4}),
    ("sk", "Buys in", "Open (small & edge)", 0.12, {"nuclear": 61, "hydro": 16, "gas": 12, "solar": 6, "coal": 5}),
]

CONTINENT_ADDITIONS: dict[str, list[str]] = {
    "europe": ["bg", "gr", "lv", "si", "hu", "ee", "is", "sk", "ro", "lu", "lt", "hr", "mk", "al", "me", "li"],
    "asia": ["hk"],
    "south-america": ["cl", "pe"],
    "oceania": ["pg"],
}


def upgrade() -> None:
    conn = op.get_bind()

    for cc, name, ordinal, house in REGISTRY_ROWS:
        conn.execute(
            text(
                """
                INSERT INTO s4.faction_registry (country, name, ordinal, house)
                VALUES (:cc, :name, :ordinal, CAST(:house AS jsonb))
                ON CONFLICT (country) DO NOTHING
                """
            ),
            {"cc": cc, "name": name, "ordinal": ordinal, "house": json.dumps(house)},
        )

    for cc, paragraphs, contact, sources in COUNTRY_NOTES_ROWS:
        conn.execute(
            text(
                """
                INSERT INTO s4.country_notes (country, paragraphs, contact, sources)
                VALUES (:cc, CAST(:paragraphs AS jsonb), CAST(:contact AS jsonb), CAST(:sources AS jsonb))
                ON CONFLICT (country) DO NOTHING
                """
            ),
            {
                "cc": cc,
                "paragraphs": json.dumps(paragraphs),
                "contact": json.dumps(contact),
                "sources": json.dumps(sources),
            },
        )

    for cc, openness, state, market, provenance, note in LEANINGS_ROWS:
        conn.execute(
            text(
                """
                INSERT INTO s4.faction_leanings (country, openness, state, market, provenance, note)
                VALUES (:cc, :openness, :state, :market, :provenance, :note)
                ON CONFLICT (country) DO NOTHING
                """
            ),
            {
                "cc": cc,
                "openness": openness,
                "state": state,
                "market": market,
                "provenance": provenance,
                "note": note,
            },
        )

    for cc, chips, models, dc_gw, energy in COUNTRY_AI_ROWS:
        conn.execute(
            text(
                """
                INSERT INTO s4.country_ai (country, chips, models, dc_gw, energy)
                VALUES (:cc, :chips, :models, :dc_gw, CAST(:energy AS jsonb))
                ON CONFLICT (country) DO NOTHING
                """
            ),
            {
                "cc": cc,
                "chips": chips,
                "models": models,
                "dc_gw": dc_gw,
                "energy": json.dumps(energy),
            },
        )

    for cont_key, additions in CONTINENT_ADDITIONS.items():
        row = conn.execute(
            text("SELECT countries FROM s4.continents WHERE key = :k"),
            {"k": cont_key},
        ).fetchone()
        if not row:
            continue
        existing: list[str] = list(row[0] or [])
        merged = existing + [c for c in additions if c not in existing]
        conn.execute(
            text("UPDATE s4.continents SET countries = CAST(:c AS jsonb) WHERE key = :k"),
            {"k": cont_key, "c": json.dumps(merged)},
        )


def downgrade() -> None:
    conn = op.get_bind()
    added_ccs = [r[0] for r in REGISTRY_ROWS]
    conn.execute(text("DELETE FROM s4.faction_registry WHERE country = ANY(:ccs)"), {"ccs": added_ccs})
    conn.execute(text("DELETE FROM s4.country_notes WHERE country = ANY(:ccs)"), {"ccs": added_ccs})
    conn.execute(text("DELETE FROM s4.faction_leanings WHERE country = ANY(:ccs)"), {"ccs": added_ccs})
    ai_ccs = [r[0] for r in COUNTRY_AI_ROWS]
    conn.execute(text("DELETE FROM s4.country_ai WHERE country = ANY(:ccs)"), {"ccs": ai_ccs})
    for cont_key, additions in CONTINENT_ADDITIONS.items():
        row = conn.execute(
            text("SELECT countries FROM s4.continents WHERE key = :k"),
            {"k": cont_key},
        ).fetchone()
        if not row:
            continue
        rem = [c for c in (row[0] or []) if c not in additions]
        conn.execute(
            text("UPDATE s4.continents SET countries = CAST(:c AS jsonb) WHERE key = :k"),
            {"k": cont_key, "c": json.dumps(rem)},
        )
