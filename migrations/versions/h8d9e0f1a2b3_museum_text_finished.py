"""Finish the Museum's text: every exhibit checked against UNESCO's register and its holders' own pages.

Revision ID: h8d9e0f1a2b3
Revises: g7c8d9e0f1a2
Create Date: 2026-12-23 12:00:00.000000

40 of the 47 exhibits still read "not yet checked", seven had no year of inscription and four had no lender or an
unconfirmed one. This rewrites the labels, notes, dates, lenders and sources of `library.museum_exhibits`, the wall
texts of `library.museum_wings` and the lender rows that changed; adds the lenders that were missing; and removes the
one lender left with nothing on loan (the golden letter is in Hanover, not Myanmar). Each change is stored as
[before, after], so the downgrade puts the old text back.
"""

import json
from collections.abc import Sequence

from alembic import op
from sqlalchemy import text

revision: str = "h8d9e0f1a2b3"
down_revision: str | Sequence[str] | None = "g7c8d9e0f1a2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JSON_COLUMNS = {"languages", "countries", "lenders", "sources"}

DATA = json.loads(
    r'''{
 "museum_exhibits": {
  "endeavour-journal": {
   "sources": [
    [
     {
      "href": "https://www.amw.org.au/register/listings/endeavour-journal-james-cook",
      "label": "Australian Memory of the World: the Endeavour journal"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/endeavour-journal-james-cook",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://www.amw.org.au/register/listings/endeavour-journal-james-cook",
      "label": "Australian Memory of the World: the Endeavour journal"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "dentrecasteaux-archives": {
   "label": [
    "The papers of Bruni d'Entrecasteaux's French expedition, sent to find the lost La Pérouse, which charted Van Diemen's Land and the southern coasts.",
    "The papers of Bruni d'Entrecasteaux's French expedition, sent to find the lost La Pérouse: 58 boxes and registers of letters, logbooks, drawings and charts, from Tasmania and southern Australia to New Caledonia and Tonga."
   ],
   "significance": [
    "A French record of the same coasts in the same decade as the first British settlement, nominated jointly by France and Australia.",
    "Its logbooks describe one of the first meetings between Europeans and the Palawa of Tasmania, and hold word lists of a language now being revived."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "access": [
    "not yet checked",
    "access not confirmed"
   ],
   "note": [
    "Inscribed in 2025 according to Wikipedia; not yet listed on the Australian committee's pages, and not checked against UNESCO's own list.",
    "About 27,000 pages. The French and Australian national archives began digitising them together in 2023; whether that is finished is not confirmed."
   ],
   "sources": [
    [
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/archives-expedition-dentrecasteaux-1791-1794",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/copie-du-formulaire-entrecasteaux-21-11-2024.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://www.isfar.org.au/article/78-2/",
      "label": "The d'Entrecasteaux archives project (ISFAR)"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "convict-records": {
   "significance": [
    "The fullest record anywhere of a forced migration of the period, kept person by person.",
    "A forced migration written down person by person: looks, trade, crime, sentence, punishment and pardon. UNESCO counts some 165,000 people transported between 1788 and 1868."
   ],
   "sources": [
    [
     {
      "href": "https://www.amw.org.au/register/listings/convict-records-archives-transportation-and-convict-system-1788-1842",
      "label": "Australian Memory of the World: the convict records"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/convict-records-australia",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://www.amw.org.au/register/listings/convict-records-archives-transportation-and-convict-system-1788-1842",
      "label": "Australian Memory of the World: the convict records"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "giant-glass-plates": {
   "label": [
    "Three wet-plate negatives of Sydney Harbour, each well over a metre wide, made in 1875 to show the colony to the world.",
    "Three wet-plate negatives of Sydney Harbour, each 1.35 by 0.94 metres, made in 1875 by Bernhardt Holtermann and Charles Bayliss from a 23-metre tower whose top room was turned into a camera."
   ],
   "significance": [
    "Among the largest glass negatives ever made, and a sharp record of a harbour city at the height of the wet-plate era.",
    "Understood to be the largest wet-process negatives of the nineteenth century, and a sharp record of the harbour where the Opera House now stands."
   ],
   "note": [
    "Inscribed 2017 according to the Australian committee; Wikipedia says 2021. The committee's year is used.",
    "UNESCO and the Australian committee both give 2017 as the year of inscription; Wikipedia says 2021."
   ],
   "sources": [
    [
     {
      "href": "https://www.amw.org.au/register/listings/giant-glass-plate-negatives-sydney-harbour",
      "label": "Australian Memory of the World: the glass plates"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/giant-glass-plate-negatives-sydney-harbour",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://www.amw.org.au/register/listings/giant-glass-plate-negatives-sydney-harbour",
      "label": "Australian Memory of the World: the giant glass plates"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "queensland-labour-manifesto": {
   "label": [
    "The handwritten manifesto, read under a tree at Barcaldine in the shearers' strike years, that set out the aims of a labour party in Queensland.",
    "The handwritten manifesto of the Queensland Labour Party, dated 9 September 1892: written by Charles Seymour, signed by Thomas Glassey, and addressed to the people of Queensland."
   ],
   "significance": [
    "A founding text of parliamentary labour politics, in the colony that soon gave the world one of its first labour governments.",
    "One of the formative documents of the Australian Labor Party, setting out its grievances and its plan to win seats in parliament."
   ],
   "conservation": [
    "not yet checked",
    "digitised"
   ],
   "note": [
    "Inscribed 2009 according to Wikipedia; the Australian committee confirms the listing but not the year.",
    "The story that it was read out under the Tree of Knowledge at Barcaldine is party folklore, by the Australian committee's account."
   ],
   "sources": [
    [
     {
      "href": "https://www.amw.org.au/register/listings/manifesto-queensland-labour-party-1892",
      "label": "Australian Memory of the World: the manifesto"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/manifesto-queensland-labour-party-people-queensland-dated-9-september-1892",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://www.amw.org.au/register/listings/manifesto-queensland-labour-party-1892",
      "label": "Australian Memory of the World: the manifesto"
     },
     {
      "href": "https://www.slq.qld.gov.au/blog/manifesto-queensland-labour-party-0",
      "label": "State Library of Queensland: the manifesto"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "kelly-gang": {
   "label": [
    "The surviving fragments, minutes out of an hour or more, of a film of the Kelly gang's story made in Victoria in 1906, with the booklet sold at its screenings.",
    "The surviving fragments, about nine minutes out of an hour or more, of Charles Tait's film of the Kelly gang, made in Victoria in 1906, with the booklet sold at its screenings."
   ],
   "sources": [
    [
     {
      "href": "https://www.amw.org.au/register/listings/story-kelly-gang-1906",
      "label": "Australian Memory of the World: the Kelly Gang"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/story-kelly-gang-1906",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://www.amw.org.au/register/listings/story-kelly-gang-1906",
      "label": "Australian Memory of the World: The Story of the Kelly Gang"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "mabo-papers": {
   "label": [
    "Eddie Koiki Mabo's papers from the long case, brought by Meriam people of the Murray Islands, in which the High Court recognised native title in 1992.",
    "Eddie Koiki Mabo's papers, held with legal and historical material from the long case, brought by Meriam people of the Murray Islands, in which the High Court recognised native title in 1992."
   ],
   "significance": [
    "The record of the case that overturned terra nullius in Australian law.",
    "The record of the case that overturned terra nullius in Australian law, decided a few months after Mabo's death."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "note": [
    "The National Library's access conditions apply to parts of the papers; not yet checked item by item.",
    "The National Library's access conditions apply to parts of the papers. Some items in the finding aid can be read online."
   ],
   "sources": [
    [
     {
      "href": "https://www.amw.org.au/register/listings/mabo-case-manuscripts",
      "label": "Australian Memory of the World: the Mabo papers"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/mabo-case-manuscripts",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://www.amw.org.au/register/listings/mabo-case-manuscripts",
      "label": "Australian Memory of the World: the Mabo papers"
     },
     {
      "href": "https://www.library.gov.au/research/guides-and-resources/guides-selected-collections/mabo-collection",
      "label": "National Library of Australia: the Mabo collection"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "bleek-collection": {
   "label": [
    "Notebooks and transcriptions made in Cape Town in the 1870s by the linguist Wilhelm Bleek and Lucy Lloyd, recording the language and stories of |Xam speakers.",
    "The papers of the linguist Wilhelm Bleek, Lucy Lloyd, Dorothea Bleek and G. W. Stow: notebooks of the language and stories told to them by |Xam speakers, with albums of photographs."
   ],
   "significance": [
    "One of the largest records of a Khoisan language, kept by the people it describes and by their descendants' scholars.",
    "Bleek's way of writing the click sounds is still used by linguists, and much of what the notebooks hold has never been published."
   ],
   "conservation": [
    "not yet checked",
    "digitised"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Inscription year agrees across two lists. The register's own date range and holder line were not read. Dates ours, from the history of the thing. Material of a living cultural community: named here, not shown.",
    "The notebooks can be read on the Digital Bleek and Lloyd site. Dates ours. Material of a living cultural community: named here, not shown."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/bleek-collection",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Africa",
      "label": "Memory of the World Register in Africa (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/bleek-collection",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/south_africa_bleek_collection.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://lloydbleekcollection.cs.uct.ac.za/index.html",
      "label": "The Digital Bleek and Lloyd"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Africa",
      "label": "Memory of the World Register in Africa (Wikipedia)"
     }
    ]
   ]
  },
  "dutch-east-india-company-archives": {
   "label": [
    "The ledgers, letters and resolutions of the Dutch East India Company, kept today in five countries, from the Cape of Good Hope to Asia.",
    "The surviving records of the Dutch East India Company, about 25 million pages, kept today in Cape Town, Chennai, Colombo, Jakarta and The Hague."
   ],
   "significance": [
    "The paper trail of a trading company that governed ports on three oceans, now shared by the countries it touched.",
    "UNESCO calls them the most complete source anywhere on early modern world history, covering hundreds of places in Asia and Africa where the company traded or ruled."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Inscription year agrees across three lists. The register's own range was not read, so the dates are the company's years.",
    "The dates are the company's years; UNESCO puts its liquidation in 1795. Part of the Dutch set can be read online."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/archives-dutch-east-india-company",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Africa",
      "label": "Memory of the World Register in Africa (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/archives-dutch-east-india-company",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/netherlands_voc_archives.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://www.nationaalarchief.nl/onderzoeken/archief/1.04.02",
      "label": "Nationaal Archief: the VOC archive"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Africa",
      "label": "Memory of the World Register in Africa (Wikipedia)"
     }
    ]
   ]
  },
  "mandela-trial-record": {
   "significance": [
    "The trial that turned a banned movement's leaders into the country's moral witnesses.",
    "The trial in which Mandela set out the aims of the African National Congress from the dock, before the prison years on Robben Island."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "access": [
    "not yet checked",
    "in the reading room"
   ],
   "note": [
    "Inscription year agrees across two lists.",
    "More than 250 hours of sound recordings have been restored and digitised; the paper record is read at the National Archives."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/criminal-court-case-no-253/1963-state-versus-n-mandela-and-others",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Africa",
      "label": "Memory of the World Register in Africa (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/criminal-court-case-no-253/1963-state-versus-n-mandela-and-others",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/criminal_court_case_no_253_1963.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://nelsonmandela.org/news/entry/listening-to-the-rivonia-trial-courts-archives-and-the-liberation-movements",
      "label": "Nelson Mandela Foundation: listening to the Rivonia trial"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Africa",
      "label": "Memory of the World Register in Africa (Wikipedia)"
     }
    ]
   ]
  },
  "liberation-struggle-living-archive": {
   "dates": [
    "20th century (range not confirmed)",
    "second half of the 20th century (ours)"
   ],
   "medium": [
    "oral and documentary archive",
    "film and video"
   ],
   "label": [
    "A collection gathered outside the state's archives, preserving the voices and papers of people in the struggle against apartheid.",
    "Film and video of the struggle against apartheid, shot by foreign news crews and by local film-makers and gathered by a Cape Town production house."
   ],
   "significance": [
    "A people's archive, kept by those who made it rather than by the state that opposed them.",
    "Many of the people in these pictures never saw them: UNESCO notes that the footage was shown abroad and not at home."
   ],
   "conservation": [
    "not yet checked",
    "digitisation not confirmed"
   ],
   "access": [
    "not yet checked",
    "closed when nominated"
   ],
   "note": [
    "Inscription year agrees across two lists. The register's range and holder line were not read; the holder is as one list reports it. Hung at an approximate era. Dates ours, from the history of the thing.",
    "The nomination of 2006 says there was then no public access and that the networks keep the copyright; nothing later was found. The date is approximate and ours."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/liberation-struggle-living-archive-collection",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Africa",
      "label": "Memory of the World Register in Africa (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/liberation-struggle-living-archive-collection",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/liberation_struggle_living_archive_collection.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Africa",
      "label": "Memory of the World Register in Africa (Wikipedia)"
     }
    ]
   ]
  },
  "codesa-archives": {
   "label": [
    "The papers of the two negotiating forums that wrote South Africa's transition to democracy.",
    "The records of the two forums that negotiated South Africa's transition: CODESA, opened by nineteen parties on 20 December 1991, and the Multi-Party Negotiating Process of 1993, with twenty-six."
   ],
   "significance": [
    "How a country agreed the terms of its own end of apartheid, in the room and on paper.",
    "How a country agreed the end of apartheid and the way to the elections of 1994, in the room and on paper."
   ],
   "conservation": [
    "not yet checked",
    "digitisation not confirmed"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Inscription year agrees across two lists.",
    "South African archives open after twenty years, so the CODESA records became public in January 2012."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/archives-codesa-convention-democratic-south-africa-1991-1992-and-archives-multi-party-negotiating",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Africa",
      "label": "Memory of the World Register in Africa (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/archives-codesa-convention-democratic-south-africa-1991-1992-and-archives-multi-party-negotiating",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/south_africa_codesa_en_0.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://www.saha.org.za/news/2011/December/codesa_negotiations_began_in_december_1991_a_significant_transitional_step_towards_a_democratic_south_africa.htm",
      "label": "South African History Archive: the CODESA negotiations"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Africa",
      "label": "Memory of the World Register in Africa (Wikipedia)"
     }
    ]
   ]
  },
  "wittgenstein-nachlass": {
   "year_from": [
    1913,
    1914
   ],
   "dates": [
    "c. 1913–1951 (ours)",
    "1914–1951"
   ],
   "lenders": [
    [
     "trinity-cambridge",
     "bodleian",
     "north-holland-archives",
     "mcmaster-russell"
    ],
    [
     "trinity-cambridge",
     "bodleian",
     "austrian-national-library",
     "north-holland-archives",
     "mcmaster-russell"
    ]
   ],
   "label": [
    "The unpublished philosophical papers left by Ludwig Wittgenstein, kept in libraries at Cambridge, Oxford, Haarlem and Hamilton, Ontario.",
    "The philosophical papers Ludwig Wittgenstein left behind: 83 manuscripts, 45 typescripts and 11 dictations, about 20,000 pages, kept in Cambridge, Oxford, Vienna, Haarlem and Hamilton, Ontario."
   ],
   "significance": [
    "The working papers behind one of the twentieth century's most argued-over philosophers, held in four places.",
    "They follow his thinking from 1914 to the Tractatus and from 1929 to his death, most of it unpublished while he lived."
   ],
   "conservation": [
    "not yet checked",
    "digitised"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Inscription year agrees across two lists. Dates ours, from the history of the thing.",
    "His letters are not part of the inscription. The Wittgenstein Archives at Bergen publish the pages and transcriptions online."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/philosophical-nachlass-ludwig-wittgenstein",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Programme",
      "label": "Memory of the World Programme (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/philosophical-nachlass-ludwig-wittgenstein",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/austriacanada_nachlass_eng.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://wab.uib.no/wab_transcriptions.page",
      "label": "Wittgenstein Archives at the University of Bergen"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Europe_and_North_America",
      "label": "Memory of the World Register in Europe and North America (Wikipedia)"
     }
    ]
   ]
  },
  "mutoscope-68mm-films": {
   "label": [
    "Films shot on the Mutoscope and Biograph Company's large-format 68mm camera, among the earliest projected moving pictures.",
    "Films shot on the Mutoscope and Biograph Company's 68mm stock, a format developed in 1896 and among the earliest moving pictures ever projected."
   ],
   "significance": [
    "First-hand moving images of places and people from the 1890s, in a format the later cinema abandoned.",
    "The company's camera operators travelled the world, so the films are first-hand pictures of places, people and events of the 1890s and after."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "access": [
    "not yet checked",
    "partly open"
   ],
   "note": [
    "Confirmed on UNESCO's own page: submitted by France, the Netherlands, the United Kingdom and the United States.",
    "Eye and the BFI have put restored titles online, some of them free to watch."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/large-format-68mm-films-mutoscope-biograph-company",
      "label": "UNESCO Memory of the World register"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/large-format-68mm-films-mutoscope-biograph-company",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://www.bfi.org.uk/news/bfi-68mm-films-added-unesco-international-memory-world-register",
      "label": "British Film Institute: the 68mm films"
     },
     {
      "href": "https://www.eyefilm.nl/en/collection/collections/film/film-files/vroege-film/68mm-mutoscope-and-biograph",
      "label": "Eye Filmmuseum: Mutoscope and Biograph"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Europe_and_North_America",
      "label": "Memory of the World Register in Europe and North America (Wikipedia)"
     }
    ]
   ]
  },
  "children-drawings-wartime": {
   "languages": [
    [
     "English"
    ],
    []
   ],
   "countries": [
    [
     "ca",
     "cz",
     "fr",
     "de",
     "pl",
     "ch",
     "gb"
    ],
    [
     "ca",
     "cz",
     "fr",
     "de",
     "pl",
     "es",
     "ch",
     "gb"
    ]
   ],
   "label": [
    "Drawings and writings made by children living through the two world wars, gathered by collections across Europe.",
    "Drawings, paintings and writings by children and young people who lived through the wars in Europe, with two youth journals, gathered from seventeen collections."
   ],
   "conservation": [
    "not yet checked",
    "digitisation not confirmed"
   ],
   "access": [
    "not yet checked",
    "access not confirmed"
   ],
   "note": [
    "Nominating countries differ between the lists: Wikipedia also names Spain, UNESCO's listing does not. Only some holders are named here.",
    "UNESCO names eight submitting countries, Spain among them. Only two of the seventeen collections are named here as lenders."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/drawings-and-writings-children-during-wartime-europe-1914-1950",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Programme",
      "label": "Memory of the World Programme (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/drawings-and-writings-children-during-wartime-europe-1914-1950",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://unesco.org.uk/our-sites/memory-of-the-world/drawings-and-writings-of-children-during-wartime-in-europe-1914-1950",
      "label": "UK National Commission for UNESCO: the seventeen collections"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Europe_and_North_America",
      "label": "Memory of the World Register in Europe and North America (Wikipedia)"
     }
    ]
   ]
  },
  "dutch-west-india-company-archives": {
   "dates": [
    "1621–1791 (the company's years)",
    "1621–1791"
   ],
   "label": [
    "The records of the Dutch West India Company, which traded and governed across the Atlantic, kept in archives on both sides of it.",
    "The records of the Dutch West India Company, which traded, fought and governed in West Africa and the Americas, kept in archives on both sides of the Atlantic."
   ],
   "significance": [
    "The Atlantic trade, including New Netherland and the slave trade, as its operators wrote it down.",
    "The slave trade, warfare, diplomacy and plantations as the company wrote them down; for many places and years there is no other written record."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Inscription year agrees across three lists. The register's own range was not read, so the dates are the company's years; the Netherlands Antilles are listed as Curaçao.",
    "The dates are the company's years, from its founding to the end of its charter. The Netherlands Antilles, a submitter, are listed as Curaçao."
   ],
   "sources": [
    [
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Programme",
      "label": "Memory of the World Programme (Wikipedia)"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Africa",
      "label": "Memory of the World Register in Africa (Wikipedia)"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Latin_America_and_the_Caribbean",
      "label": "Memory of the World Register in Latin America and the Caribbean (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/dutch-west-india-company-westindische-compagnie-archives",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/netherlands_dwic.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://www.nationaalarchief.nl/onderzoeken/archief/1.05.01.02",
      "label": "Nationaal Archief: the second West India Company"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Europe_and_North_America",
      "label": "Memory of the World Register in Europe and North America (Wikipedia)"
     }
    ]
   ]
  },
  "golden-letter-alaungphaya": {
   "dates": [
    "1756 (ours)",
    "7 May 1756"
   ],
   "medium": [
    "letter on gold leaf",
    "letter engraved on gold"
   ],
   "lenders": [
    [
     "myanmar-national-museum",
     "leibniz-library"
    ],
    [
     "leibniz-library"
    ]
   ],
   "label": [
    "A letter written on gold leaf by the Burmese king Alaungphaya to King George II, a record of early contact between Burma and Britain.",
    "A trade proposal from the Burmese king Alaungphaya to George II, dated 7 May 1756, engraved on a sheet of gold set with 24 rubies."
   ],
   "significance": [
    "A diplomatic letter as a precious object: the message and the gold both meant to be kept.",
    "The only golden letter from Burma known to survive. It was sent on to the king's library at Hanover, where it lay unread for some 250 years."
   ],
   "conservation": [
    "not yet checked",
    "digitised"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Inscription year agrees across two lists. Dates ours, from the history of the thing.",
    "The letter is in Hanover, which has published it as public domain. Myanmar's culture ministry and the British Library joined the nomination."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/golden-letter-burmese-king-alaungphaya-king-george-ii-great-britain",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Programme",
      "label": "Memory of the World Programme (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/golden-letter-burmese-king-alaungphaya-king-george-ii-great-britain",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/germany_uk_germany_golden_letter_eng.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://unesco.org.uk/our-sites/memory-of-the-world/the-golden-letter-of-the-burmese-king",
      "label": "UK National Commission for UNESCO: the golden letter"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Europe_and_North_America",
      "label": "Memory of the World Register in Europe and North America (Wikipedia)"
     }
    ]
   ]
  },
  "newton-papers": {
   "inscribed": [
    null,
    2017
   ],
   "lenders": [
    [
     "nli"
    ],
    [
     "cambridge-university-library",
     "nli"
    ]
   ],
   "label": [
    "Isaac Newton's scientific and mathematical papers, kept at the National Library of Israel in Jerusalem.",
    "Isaac Newton's notebooks, letters, drafts and annotated copies of the Principia, with his writings on alchemy, theology and the Mint, kept mainly in Cambridge and Jerusalem."
   ],
   "significance": [
    "The working manuscripts of the man who wrote down the laws of motion, kept a very long way from where he wrote them.",
    "They show gravitation, calculus and optics being worked out by experiment, calculation and revision rather than arriving whole."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Year of inscription and nominators disagree between lists: 2017 with Israel and the UK on UNESCO's grid, 2015 with Israel alone on Wikipedia's. Left open. Dates ours, from the history of the thing.",
    "Jerusalem's papers were inscribed in 2015; the scientific and mathematical papers were added in 2017, with Britain. Dates ours."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/scientific-and-mathematical-papers-sir-isaac-newton",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Programme",
      "label": "Memory of the World Programme (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/scientific-and-mathematical-papers-sir-isaac-newton",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://cudl.lib.cam.ac.uk/collections/newton",
      "label": "Cambridge Digital Library: Newton papers"
     },
     {
      "href": "https://www.nli.org.il/en/discover/humanities/newton-manuscripts",
      "label": "National Library of Israel: Newton manuscripts"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Europe_and_North_America",
      "label": "Memory of the World Register in Europe and North America (Wikipedia)"
     }
    ]
   ]
  },
  "darwin-documentary-heritage": {
   "lenders": [
    [],
    [
     "cambridge-university-library",
     "down-house",
     "natural-history-museum",
     "linnean-society",
     "kew",
     "national-library-scotland"
    ]
   ],
   "label": [
    "Papers, notebooks and letters that record how Charles Darwin came to the theory of evolution by natural selection.",
    "Charles Darwin's notebooks, letters, photographs and working papers, from the Beagle voyage to the theory of evolution by natural selection and its reception, held by six British institutions."
   ],
   "significance": [
    "The primary record of an idea that reorganised biology, preserved where it was written.",
    "The primary record of an idea that changed biology, from first speculation through experiment to argument."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Single-source: UNESCO's grid listing and a UK announcement of the 2025 round. Which institutions lend it is not yet confirmed. Dates ours, from the history of the thing.",
    "The Cambridge papers and the letters are largely online; the other collections are at different stages. Dates ours."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/documentary-heritage-relating-life-and-work-charles-darwin",
      "label": "UNESCO Memory of the World register"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/documentary-heritage-relating-life-and-work-charles-darwin",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/revised_mow_register_nomination_form_darwin_20240228.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://www.lib.cam.ac.uk/stories/darwin-archive-UNESCO",
      "label": "Cambridge University Library: the Darwin archive"
     },
     {
      "href": "https://www.linnean.org/news/2025/04/22/charles-darwin-archive-recognised-on-memory-of-the-world-register",
      "label": "Linnean Society: the Darwin archive on the register"
     }
    ]
   ]
  },
  "appeal-18-june-1940": {
   "inscribed": [
    2015,
    2005
   ],
   "dates": [
    "18 June 1940",
    "June–August 1940"
   ],
   "medium": [
    "radio broadcast",
    "manuscripts, sound recording and poster"
   ],
   "label": [
    "Charles de Gaulle's radio appeal from London on 18 June 1940, calling on the French to carry on the fight.",
    "Four items from Charles de Gaulle's call to the French to fight on: the handwritten text of the broadcast of 18 June 1940, the recording of his appeal of 22 June, and the manuscript and print of the poster of 3 August."
   ],
   "significance": [
    "The broadcast that Free France dates itself from.",
    "The broadcast Free France dates itself from, and an early proof of what one voice on the radio could start."
   ],
   "conservation": [
    "not yet checked",
    "digitisation not confirmed"
   ],
   "access": [
    "not yet checked",
    "access not confirmed"
   ],
   "note": [
    "Single-source for the year of inscription (Wikipedia's Europe list); the custodians are as that list gives them.",
    "The recording is of the second appeal, on 22 June: the first was not kept. The custodians are as Wikipedia's list gives them; it also names the French Senate and the Musée de l'Ordre de la Libération."
   ],
   "sources": [
    [
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Programme",
      "label": "Memory of the World Programme (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/appeal-18-june-1940",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Europe_and_North_America",
      "label": "Memory of the World Register in Europe and North America (Wikipedia)"
     }
    ]
   ]
  },
  "silver-men": {
   "inscribed": [
    null,
    2011
   ],
   "medium": [
    "employment records",
    "registers, records and photographs"
   ],
   "label": [
    "Employment and payroll records of the West Indian labourers who built the Panama Canal, paid on the 'silver roll'.",
    "Registers of emigrants, savings-bank records, employment papers, postcards and photographs of the West Indian workers who built the Panama Canal, paid on the 'silver roll'."
   ],
   "significance": [
    "The people behind a famous engineering feat, recorded as wages and conditions.",
    "More than a hundred thousand people went to the Isthmus and most never returned; these records are where many of their names are kept."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "access": [
    "not yet checked",
    "partly open"
   ],
   "note": [
    "Year of inscription disagrees between lists (2009 and 2011). Left open. Dates ours, from the history of the thing.",
    "UNESCO gives 2011 as the year of inscription. The University of Florida has part of its collection online. Dates ours."
   ],
   "sources": [
    [
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Latin_America_and_the_Caribbean",
      "label": "Memory of the World Register in Latin America and the Caribbean (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/silver-men-west-indian-labourers-panama-canal",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/panama_silvermen.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://pcmc.uflib.ufl.edu/research/guide-to-the-panama-canal-museum-collection/",
      "label": "University of Florida: the Panama Canal Museum Collection"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Latin_America_and_the_Caribbean",
      "label": "Memory of the World Register in Latin America and the Caribbean (Wikipedia)"
     }
    ]
   ]
  },
  "west-india-committee-collection": {
   "inscribed": [
    null,
    2016
   ],
   "year_from": [
    1735,
    1750
   ],
   "dates": [
    "from the 1730s (ours)",
    "from 1750"
   ],
   "lenders": [
    [
     "sidney-martin-library"
    ],
    [
     "west-india-committee",
     "sidney-martin-library"
    ]
   ],
   "label": [
    "The records of the West India Committee, a London body for Caribbean planters and merchants, kept at the Cave Hill campus in Barbados.",
    "The records of the West India Committee, the London body of Caribbean planters and merchants, with papers of the West India Docks, the Thames police and the voyages of the Bounty and the Providence."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "access": [
    "not yet checked",
    "conditions"
   ],
   "note": [
    "Year of inscription disagrees between lists (2015 and 2016). Left open. Dates ours, from the history of the thing.",
    "UNESCO gives 2016 as the year of inscription. The Committee has digitised many items and keeps the copyright; the collection is spread over several holders, two of them named here."
   ],
   "sources": [
    [
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Latin_America_and_the_Caribbean",
      "label": "Memory of the World Register in Latin America and the Caribbean (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/west-india-committee-collection",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/west-india-committee-collection_nom_en_0.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://westindiacommittee.org/libraryandarchive/",
      "label": "West India Committee: library and archive"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Latin_America_and_the_Caribbean",
      "label": "Memory of the World Register in Latin America and the Caribbean (Wikipedia)"
     }
    ]
   ]
  },
  "book-of-kells": {
   "inscribed": [
    null,
    2011
   ],
   "label": [
    "An illuminated manuscript of the four Gospels in Latin, made by monks around the year 800 and kept at Trinity College Dublin.",
    "A manuscript of the four Gospels in Latin, made by monks around the year 800 and kept at Trinity College Dublin, with decoration on every page."
   ],
   "significance": [
    "The best known surviving work of early Irish illumination, still the college library's most visited object.",
    "The most lavish surviving work of early Irish illumination, and one of Ireland's best-known national symbols."
   ],
   "conservation": [
    "not yet checked",
    "digitised"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Year of inscription disagrees between lists (2011 and 2013). Left open.",
    "UNESCO gives 2011 as the year of inscription. The whole manuscript can be read in Trinity's Digital Collections."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/book-kells",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Programme",
      "label": "Memory of the World Programme (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/book-kells",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/irelande_kells.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://digitalcollections.tcd.ie/concern/works/hm50tr726",
      "label": "Trinity College Dublin: Digital Collections"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Europe_and_North_America",
      "label": "Memory of the World Register in Europe and North America (Wikipedia)"
     }
    ]
   ]
  },
  "irish-folklore-commission": {
   "inscribed": [
    null,
    2017
   ],
   "label": [
    "Stories, songs, customs and beliefs gathered from people across Ireland by the Irish Folklore Commission.",
    "Stories, songs, customs and beliefs gathered across Ireland by the Irish Folklore Commission, in manuscripts, sound recordings, photographs and rare print."
   ],
   "significance": [
    "An oral tradition written down while many who carried it were still alive.",
    "An oral tradition written down and recorded while many who carried it were still alive."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Year of inscription disagrees between lists (2017 and 2011). Left open.",
    "UNESCO gives 2017 as the year of inscription. Part of the collection is online at dúchas.ie, where the work goes on."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/irish-folklore-commission-collection-1935-1970",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Programme",
      "label": "Memory of the World Programme (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/irish-folklore-commission-collection-1935-1970",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/ireland_folklore_eng.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://www.duchas.ie/en/info/cbe",
      "label": "dúchas.ie: the National Folklore Collection"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Europe_and_North_America",
      "label": "Memory of the World Register in Europe and North America (Wikipedia)"
     }
    ]
   ]
  },
  "steles-of-shaolin-temple": {
   "label": [
    "Inscribed stone slabs standing at the Shaolin Temple, set up over some fourteen centuries.",
    "The 499 surviving inscribed stones of the Shaolin Temple, founded in 495: slabs and pagoda inscriptions set up over some fourteen centuries."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "access": [
    "not yet checked",
    "partly open"
   ],
   "note": [
    "Inscription year agrees across two lists.",
    "The nomination says most of the stones have been copied as rubbings and scanned, and a selection published. The '1424' in UNESCO's summary is the span in years, from 566 to 1990, not a date."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/steles-shaolin-temple-566-1990",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/steles-shaolin-temple-566-1990",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/1-nomination-form-the-steles-of-shaolin-temple-566-1990.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "suizhou-bianzhong": {
   "label": [
    "A set of bronze chime bells, with inscriptions, from the tomb of Marquis Yi of Zeng.",
    "Sixty-five bronze chime bells from the tomb of Marquis Yi of Zeng, found in 1978, with 3,755 characters inscribed on them. Each bell sounds two notes."
   ],
   "significance": [
    "A whole ancient orchestra's worth of tuned bells, with the writing that names their notes.",
    "The largest and best-preserved set of its kind, carrying the oldest surviving writing on musical theory at such length."
   ],
   "conservation": [
    "not yet checked",
    "digitised"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Inscription year agrees across two lists. Dates ours, from the history of the thing.",
    "The bells are on display in the museum, which has scanned the whole set in three dimensions. Dates ours."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/suizhou-bianzhong-marquis-yi-zeng",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/suizhou-bianzhong-marquis-yi-zeng",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/nomination-form-bianzhong-of-marquis-yi-of-zeng.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "four-treatises-tibetan-medicine": {
   "dates": [
    "from about the 12th century (ours)",
    "compiled 8th–12th centuries"
   ],
   "label": [
    "The four foundational treatises of Tibetan medicine.",
    "The four parts of the classic of Tibetan medicine, the root, explanatory, instruction and last treatises, in four woodblock editions and one manuscript written in gold ink."
   ],
   "significance": [
    "The core textbook of a medical tradition still taught.",
    "Compiled between the eighth and twelfth centuries, it is the core text of a medical tradition that spread across the Himalaya and Mongolia and is still taught."
   ],
   "conservation": [
    "not yet checked",
    "digitised"
   ],
   "access": [
    "not yet checked",
    "conditions"
   ],
   "note": [
    "Inscription year agrees across two lists. The holder is as one list reports it; the date of the inscribed copy is not confirmed. Dates ours, from the history of the thing.",
    "All five copies are digitised; the nomination says the holder's site was still to be opened to the public. The dates are those of the text: the dates of the copies are not given here."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/four-treatises-tibetan-medicine",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/four-treatises-tibetan-medicine",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/11_58%252B.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "official-records-macao-qing": {
   "languages": [
    [
     "Chinese"
    ],
    [
     "Chinese",
     "Portuguese"
    ]
   ],
   "label": [
    "Official records of Macao from the Qing period, held in the Portuguese national archive at Lisbon.",
    "More than 3,600 documents that passed between the Procurator of Macao's Senate and the Chinese authorities of Guangdong, most in Chinese and many in Portuguese, held in the Portuguese national archive at Lisbon."
   ],
   "significance": [
    "Macao's administration as the Qing court recorded it, kept on the other side of the world.",
    "Two centuries of daily business between a European settlement and the Qing officials it answered to, kept on the other side of the world."
   ],
   "conservation": [
    "not yet checked",
    "digitisation not confirmed"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Year agrees on UNESCO's grid and Wikipedia's Asia list (2017); Wikipedia's Europe list reads 2013.",
    "Microfilm can be read in Lisbon and in Macao; when it was nominated, only four documents were online."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/official-records-macao-during-qing-dynasty-1693-1886",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/official-records-macao-during-qing-dynasty-1693-1886",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/portugal_china_eng.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://www.gcs.gov.mo/detail/en/N17JezNi3D",
      "label": "Macao government: the Chapas Sínicas on the register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "official-records-tibet-yuan": {
   "languages": [
    [
     "Chinese",
     "Tibetan"
    ],
    [
     "Tibetan",
     "Mongolian (Phags-pa script)"
    ]
   ],
   "label": [
    "Official records of Tibet under the Yuan dynasty.",
    "Twenty-two original documents: edicts of the Yuan emperors, religious edicts of the Imperial Preceptors and orders of Tibetan rulers, in Tibetan and in the Phags-pa script."
   ],
   "significance": [
    "How the Mongol-ruled court administered Tibet, in its own documents.",
    "Among the few paper archives left from the Yuan dynasty, and rare examples of the script made for its Mongol rulers."
   ],
   "conservation": [
    "not yet checked",
    "digitisation not confirmed"
   ],
   "access": [
    "not yet checked",
    "access not confirmed"
   ],
   "note": [
    "Inscription year agrees across two lists.",
    "Whether the documents can be seen, and whether they have been digitised, was not confirmed."
   ]
  },
  "qiaopi-yinxin": {
   "dates": [
    "19th–20th century (range not confirmed)",
    "19th–20th century"
   ],
   "label": [
    "Letters and money-remittance slips sent home to China by overseas Chinese migrants.",
    "Some 160,000 letters, account books and remittance receipts that passed between Chinese emigrants overseas and their families at home."
   ],
   "significance": [
    "The paper that carried money and news between the diaspora and their families.",
    "First-hand evidence of how migrants lived in Asia, North America and Oceania, and of the money and news that kept families together."
   ],
   "conservation": [
    "not yet checked",
    "digitised"
   ],
   "access": [
    "not yet checked",
    "conditions"
   ],
   "note": [
    "Inscription year agrees across two lists. Only two of several holders are named here. Dates ours, from the history of the thing.",
    "The nomination says all of them were digitised by 2010; researchers are given copies, and the originals if their condition allows. Two of the holding archives are named here."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/qiaopi-and-yinxin-correspondence-and-remittance-documents-overseas-chinese",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/qiaopi-and-yinxin-correspondence-and-remittance-documents-overseas-chinese",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/china_qiaopi_and_yinxin.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://east.library.utoronto.ca/internet-resource/qiaopi-database",
      "label": "University of Toronto: the Qiaopi database"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "nanjing-documents": {
   "year_to": [
    1938,
    1956
   ],
   "dates": [
    "1937–1938 (ours)",
    "1937–1956"
   ],
   "label": [
    "Documents about the massacre in Nanjing in 1937, held in several Chinese archives.",
    "Documents about the massacre in Nanjing, in three parts: the massacre itself in 1937 and 1938, the war crimes trials of 1945 to 1947, and Chinese judicial files of 1952 to 1956."
   ],
   "significance": [
    "Primary evidence for one of the war's major atrocities.",
    "Primary evidence for one of the war's major atrocities, and for how it was investigated and tried."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "access": [
    "not yet checked",
    "conditions"
   ],
   "note": [
    "Inscription year agrees across two lists. Documents of a mass atrocity: the museum names them and shows none of their content. Dates ours, from the history of the thing.",
    "Readers are given digital or printed copies, not the originals. Documents of a mass atrocity: the museum names them and shows none of their content. Two of the seven holders are named here."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/documents-nanjing-massacre",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/documents-nanjing-massacre",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/china_nanjing_en.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "suzhou-silk-archives": {
   "dates": [
    "from the 1860s (ours)",
    "19th–20th century"
   ],
   "label": [
    "Commercial archives documenting the silk industry of Suzhou.",
    "The archives of Suzhou's silk mills and trading bodies: 29,592 volumes of designs, specifications, orders and silk samples, from the nineteenth century to the end of the twentieth."
   ],
   "significance": [
    "The business records of a city that made its living from silk.",
    "How an old craft became an industry, with the patterns it made for buyers abroad."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "access": [
    "not yet checked",
    "conditions"
   ],
   "note": [
    "Inscription year agrees across two lists. Dates ours, from the history of the thing.",
    "Originals are shown only on limited terms; pictures, publications and digital copies are open to the public. The starting year is ours."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/archives-suzhou-silk-modern-and-contemporary-times",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/archives-suzhou-silk-modern-and-contemporary-times",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/china_suzhou_eng.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "oracle-bone-inscriptions": {
   "year_from": [
    -1250,
    -1400
   ],
   "year_to": [
    -1050,
    -1100
   ],
   "dates": [
    "c. 1250–1050 BCE (ours)",
    "c. 1400–1100 BCE"
   ],
   "label": [
    "Animal bones and turtle shells inscribed for divination in the Shang dynasty.",
    "Ox shoulder blades and turtle shells from the ruins of Yin at Anyang, inscribed by the late Shang court to record its divinations: sacrifices, weather, harvests, war and the king's affairs."
   ],
   "significance": [
    "The earliest known body of Chinese writing, cut to ask the ancestors questions.",
    "The earliest substantial body of Chinese writing, from which the line of the Shang kings has been rebuilt."
   ],
   "conservation": [
    "not yet checked",
    "digitised"
   ],
   "access": [
    "not yet checked",
    "conditions"
   ],
   "note": [
    "Inscription year agrees across two lists. Only some holders are named here. Dates ours, from the history of the thing.",
    "About 93,000 pieces in eleven collections, three of them named here. The nomination says all are digitised; most are in store and seen on application."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/chinese-oracle-bone-inscriptions",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/chinese-oracle-bone-inscriptions",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/china_oracle_eng.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://www.chinadaily.com.cn/a/201712/27/WS5a42dfffa31008cf16da39cb.html",
      "label": "China Daily: the oracle bones on the register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "qing-grand-secretariat-records": {
   "year_from": [
    1644,
    1664
   ],
   "year_to": [
    1911,
    1665
   ],
   "dates": [
    "Qing dynasty (range not confirmed)",
    "1664–1665"
   ],
   "languages": [
    [
     "Chinese",
     "Manchu"
    ],
    [
     "Manchu"
    ]
   ],
   "lenders": [
    [],
    [
     "first-historical-archives"
    ]
   ],
   "label": [
    "Records of the Qing court's Grand Secretariat concerning the arrival of Western culture in China.",
    "Twenty-four confidential records of the Qing Grand Secretariat, written in Manchu, about the activities of Western priests in seventeenth-century China."
   ],
   "significance": [
    "How the imperial court recorded and weighed foreign learning.",
    "The court's own first-hand account of its early quarrel with European learning and religion, in a language few now read."
   ],
   "conservation": [
    "not yet checked",
    "digitisation not confirmed"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Inscription year agrees across two lists. Who holds it is not confirmed: one list says the Palace Museum, which we could not check. Dates ours, from the history of the thing.",
    "The nomination form dates the records to 1664 and 1665 and names the First Historical Archives as holder; Wikipedia says the Palace Museum. The form is used."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/records-qings-grand-secretariat-infiltration-western-culture-china",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/records-qings-grand-secretariat-infiltration-western-culture-china",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/china_qing.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "naxi-dongba-manuscripts": {
   "label": [
    "Manuscripts of the Naxi people's Dongba tradition, written in a pictographic script.",
    "Manuscripts of the Naxi people's Dongba religion, on handmade paper bound by hand, in a pictographic script of more than two thousand characters."
   ],
   "significance": [
    "A ritual literature in a script still read by a few specialists.",
    "A ritual literature that only a few masters can still read."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Inscription year agrees across two lists. Material of a living cultural community: named here, not shown. Dates ours, from the history of the thing.",
    "The nomination calls the Lijiang collection open to the public. Harvard's separate Naxi collection is the part found online. Dates ours. Material of a living cultural community: named here, not shown."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/ancient-naxi-dongba-literature-manuscripts",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/ancient-naxi-dongba-literature-manuscripts",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/chinaancientnaxidongbaliteraturemanuscripts.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://library.harvard.edu/collections/naxi-manuscripts",
      "label": "Harvard Library: Naxi manuscripts"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "golden-lists-qing": {
   "year_from": [
    1646,
    1667
   ],
   "year_to": [
    1904,
    1903
   ],
   "dates": [
    "1646–1904 (ours)",
    "1667–1903"
   ],
   "label": [
    "The lists of those who passed the highest imperial examinations under the Qing.",
    "More than two hundred lists, on yellow paper in Chinese and Manchu, naming those who passed the Palace Examination, the last and highest of the imperial examinations."
   ],
   "significance": [
    "A near-continuous roll of the men who ran the empire's administration.",
    "The large lists were hung outside the palace gates under the emperor's seal: the public record of who had earned a place in the empire's service."
   ],
   "conservation": [
    "not yet checked",
    "digitisation not confirmed"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Inscription year agrees across two lists. Dates ours, from the history of the thing.",
    "The nomination says all of them are open to the public. No digital copies were confirmed."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/golden-lists-qing-dynasty-imperial-examination",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/golden-lists-qing-dynasty-imperial-examination",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/golden_lists_of_the_qing_dynasty_imperial_examination.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "yangshi-lei-archives": {
   "year_from": [
    1691,
    1750
   ],
   "year_to": [
    1900,
    1911
   ],
   "dates": [
    "c. 1691–1900 (ours)",
    "mid-18th to early 20th century"
   ],
   "medium": [
    "architectural archives",
    "architectural drawings, models and notes"
   ],
   "label": [
    "The drawings and records of the Yangshi Lei family, the imperial court's architects.",
    "More than 20,000 surveys, sketches, plans, models and building notes made by the Lei family, architects to the Qing court."
   ],
   "significance": [
    "How the palaces and tombs of the Qing court were designed, in the architects' own papers.",
    "How the palaces, gardens and tombs of the Qing were designed, in the architects' own papers; most of the buildings still stand."
   ],
   "conservation": [
    "not yet checked",
    "digitisation not confirmed"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Inscription year agrees across two lists. Only some holders are named here. Dates ours, from the history of the thing.",
    "UNESCO dates the surviving documents from the middle of the eighteenth century. The three main holders are named here; smaller sets are held elsewhere."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/qing-dynasty-yangshi-lei-archives",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/qing-dynasty-yangshi-lei-archives",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/china_qing_dynastie.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "ben-cao-gang-mu": {
   "year_to": [
    1596,
    1593
   ],
   "dates": [
    "compiled 1578, printed 1596 (ours)",
    "drafted 1578, printed 1593"
   ],
   "label": [
    "Li Shizhen's compendium of Chinese medicine's plants, animals and minerals.",
    "Li Shizhen's compendium of the plants, animals, minerals and other things held to have healing properties: 1,892 medicines and 11,096 prescriptions, the work of twenty-seven years."
   ],
   "significance": [
    "The long reference that Chinese pharmacology still cites.",
    "The fullest book in the history of Chinese medicine. It corrected much of what came before it, and later editions descend from this first printing."
   ],
   "conservation": [
    "not yet checked",
    "digitised"
   ],
   "access": [
    "not yet checked",
    "conditions"
   ],
   "note": [
    "Inscription year agrees across two lists. Dates ours, from the history of the thing.",
    "Drafted by 1578 and first printed in 1593 at Jinling, now Nanjing. The original is seen only for special purposes; microfilm and disc copies are for public use."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/ben-cao-gang-mu-bencaogangmu-compendium-materia-medica",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/ben-cao-gang-mu-bencaogangmu-compendium-materia-medica",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/china_materia_medica.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "huang-di-nei-jing": {
   "year_from": [
    -200,
    -221
   ],
   "year_to": [
    null,
    1339
   ],
   "dates": [
    "compiled from about the 2nd century BCE (ours)",
    "compiled before 221 BCE, this copy printed 1339"
   ],
   "medium": [
    "medical classic",
    "printed medical classic"
   ],
   "label": [
    "An ancient Chinese medical classic traditionally attributed to the Yellow Emperor.",
    "The Yellow Emperor's Inner Canon, compiled more than 2,200 years ago. The copy on the register was printed from woodblocks in 1339 by Hu's Gulin Sanctum."
   ],
   "significance": [
    "The founding text of traditional Chinese medicine.",
    "The earliest and most important text of traditional Chinese medicine, in the oldest and best-preserved printing of its kind."
   ],
   "conservation": [
    "not yet checked",
    "digitised"
   ],
   "access": [
    "not yet checked",
    "conditions"
   ],
   "note": [
    "Inscription year agrees across two lists. The date of the inscribed copy is not confirmed. Dates ours, from the history of the thing.",
    "Hung by the age of the text, not of the copy. The original is not open to the public; microfilm and disc copies are."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/huang-di-nei-jing-huangdineijing-yellow-emperors-inner-canon",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/huang-di-nei-jing-huangdineijing-yellow-emperors-inner-canon",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/china_huan_di_nei.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "galle-trilingual-inscription": {
   "label": [
    "A stone tablet set up at Galle in 1409 by the Chinese admiral Zheng He's fleet, with the same text in Chinese, Tamil and Persian.",
    "A stone tablet inscribed at Nanjing in February 1409 and set up at Galle by the Chinese admiral Zheng He's fleet, with offerings to the Buddha in Chinese, to Vishnu in Tamil and to Allah in Persian."
   ],
   "significance": [
    "Proof of a Chinese fleet in the Indian Ocean, written in the languages of the people it met.",
    "Three texts for three faiths on one stone: a Chinese fleet's courtesy to the peoples of the Indian Ocean trade."
   ],
   "conservation": [
    "not yet checked",
    "digitisation not confirmed"
   ],
   "access": [
    "not yet checked",
    "access not confirmed"
   ],
   "note": [
    "Inscription year agrees across two lists.",
    "Found at Galle in 1911. The three texts are different from one another, not translations."
   ]
  },
  "kong-tac-lam-archives": {
   "inscribed": [
    null,
    2023
   ],
   "label": [
    "Archives and manuscripts of a Macau temple, kept by its community.",
    "More than 6,600 volumes in 2,300 titles, with rare books, photographs and paintings, gathered by the masters and scholars of a Macao temple formally established in 1924."
   ],
   "significance": [
    "Three centuries of a temple's own accounts, correspondence and ritual papers.",
    "A record of Buddhist teaching for women in Macao and southern China, and of the temple's part in raising their standing."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "access": [
    "not yet checked",
    "conditions"
   ],
   "note": [
    "Year of inscription disagrees between lists (2023 on UNESCO's grid, 2017 on Wikipedia's Asia list). Left open.",
    "UNESCO gives 2023 as the year of inscription. The collection is older than the temple: its earliest items are from the late Ming. Originals are seen on request."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/archives-and-manuscripts-macau-kong-tac-lam-temple-1645-1980",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/archives-and-manuscripts-macau-kong-tac-lam-temple-1645-1980",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/12_59%252B.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_%E2%80%93_Asia_and_the_Pacific",
      "label": "Memory of the World Register: Asia and the Pacific (Wikipedia)"
     }
    ]
   ]
  },
  "villa-ocampo-documentation-center": {
   "dates": [
    "20th century (range not confirmed)",
    "20th century"
   ],
   "label": [
    "The documentation centre of Villa Ocampo, the home of the Argentine writer and publisher Victoria Ocampo, with papers of the circle around her.",
    "The library and papers of the Argentine writer and publisher Victoria Ocampo: more than 11,000 books, 2,500 periodicals and 1,000 photographs, with the records of her magazine Sur."
   ],
   "significance": [
    "A hub of twentieth-century letters between Latin America, Europe and the United States.",
    "A meeting place of twentieth-century letters between Latin America, Europe and the United States, kept in the house where it happened."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Inscription year agrees across two lists. Dates ours, from the history of the thing.",
    "The catalogues are online and researchers can visit the house. Harvard holds Ocampo's papers. The starting year is ours."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/villa-ocampo-documentation-center",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Latin_America_and_the_Caribbean",
      "label": "Memory of the World Register in Latin America and the Caribbean (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/villa-ocampo-documentation-center",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/argentina_ocampo_en.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Latin_America_and_the_Caribbean",
      "label": "Memory of the World Register in Latin America and the Caribbean (Wikipedia)"
     }
    ]
   ]
  },
  "magellan-elcano-circumnavigation": {
   "inscribed": [
    2017,
    2023
   ],
   "label": [
    "Documents of the first voyage that sailed round the Earth, kept in Lisbon, Seville, Leiden and New Haven.",
    "Fifteen manuscripts of the first voyage round the Earth, begun under Magellan and finished under Elcano, kept in Lisbon, Seville, Leiden and New Haven."
   ],
   "significance": [
    "The first circumnavigation, as the crown officials and the survivors recorded it.",
    "From the preparations to the first accounts of those who came back: the papers that gave Europe the width of the Pacific and the size of the globe."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "access": [
    "not yet checked",
    "partly open"
   ],
   "note": [
    "Single-source for the year (Wikipedia's Europe list); the holders are as that list gives them.",
    "UNESCO gives 2023 as the year of inscription, submitted by Portugal and Spain. Leiden's manuscript is online; the others were not checked."
   ],
   "sources": [
    [
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Programme",
      "label": "Memory of the World Programme (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/first-voyage-circumnavigation-fernao-de-magalhaes-and-juan-sebastian-elcano-1519-1522",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://www.universiteitleiden.nl/en/in-the-media/2023/05/unesco-recognizes-manuscripts-first-voyage-around-the-globe-and-hikayat-aceh-as-world-heritage",
      "label": "Leiden University: the Magellan manuscripts on the register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Europe_and_North_America",
      "label": "Memory of the World Register in Europe and North America (Wikipedia)"
     }
    ]
   ]
  },
  "aletta-jacobs-papers": {
   "label": [
    "The papers of the Dutch physician and campaigner Aletta Jacobs, a leader of the women's suffrage and peace movements.",
    "The papers of Aletta Jacobs, the first woman in the Netherlands to take a university doctorate in medicine, with letters from Susan B. Anthony, Anna Howard Shaw, Jane Addams and Emmeline Pankhurst."
   ],
   "significance": [
    "The letters of an international movement, kept in Amsterdam.",
    "The letters of an international movement for the vote, for birth control and for peace; UNESCO notes too how far that movement was limited by white supremacist thinking."
   ],
   "conservation": [
    "not yet checked",
    "digitised"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Single-source for the year (Wikipedia's Europe list). The American nomination is as that list gives it. Dates ours, from the history of the thing.",
    "Submitted by the Netherlands and the United States. Atria has put the archive online. Dates ours."
   ],
   "sources": [
    [
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Programme",
      "label": "Memory of the World Programme (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/aletta-h-jacobs-papers",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://atria.nl/en/kennis/nieuws/archief-van-aletta-jacobs-unesco-memory-of-world",
      "label": "Atria: the archive of Aletta Jacobs"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Europe_and_North_America",
      "label": "Memory of the World Register in Europe and North America (Wikipedia)"
     }
    ]
   ]
  },
  "international-bill-of-human-rights": {
   "lenders": [
    [
     "un-geneva-archives"
    ],
    [
     "un-new-york-archives",
     "un-geneva-archives"
    ]
   ],
   "label": [
    "The United Nations' working papers and official documents from the drafting of the International Bill of Human Rights.",
    "The United Nations' working papers and official documents from the drafting of the Universal Declaration of 1948 and the two covenants that followed it."
   ],
   "significance": [
    "How the Universal Declaration and the two covenants were argued into shape.",
    "The first time countries agreed a full list of rights belonging to everyone, and the arguments that got them there."
   ],
   "conservation": [
    "not yet checked",
    "partly digitised"
   ],
   "access": [
    "not yet checked",
    "open"
   ],
   "note": [
    "Confirmed in UNESCO's grid with Switzerland and the United States as nominators; Wikipedia files it under international organizations.",
    "Submitted by the UN's own archives in New York and Geneva. Most of Geneva's files and some of New York's are online; seven are still classified."
   ],
   "sources": [
    [
     {
      "href": "https://www.unesco.org/en/memory-world/drafting-international-bill-human-rights-un-archives-and-un-official-documents-1946-1966",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_of_International_Organizations",
      "label": "Memory of the World Register of International Organizations (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/drafting-international-bill-human-rights-un-archives-and-un-official-documents-1946-1966",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/revised_20240227_udhr_re-submission_with_gender_equality_information.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://archives.un.org/en/node/351",
      "label": "United Nations Archives, New York"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_of_International_Organizations",
      "label": "Memory of the World Register of International Organizations (Wikipedia)"
     }
    ]
   ]
  },
  "wizard-of-oz-1939": {
   "inscribed": [
    null,
    2007
   ],
   "lenders": [
    [],
    [
     "george-eastman-museum"
    ]
   ],
   "label": [
    "The 1939 Hollywood film musical of The Wonderful Wizard of Oz.",
    "The Hollywood film musical of L. Frank Baum's book, directed by Victor Fleming for Metro-Goldwyn-Mayer. What is kept is the original three-strip Technicolor negative, on nitrate film."
   ],
   "significance": [
    "The best known of the register's films, inscribed as a work of film heritage.",
    "One of the best-known films ever made, inscribed for the survival of the negative as much as for the story."
   ],
   "conservation": [
    "not yet checked",
    "digitisation not confirmed"
   ],
   "access": [
    "not yet checked",
    "conditions"
   ],
   "note": [
    "Single-source: a US State Department page lists it among America's inscriptions; neither its year of inscription nor who lends it was confirmed.",
    "UNESCO gives 2007 as the year of inscription. The George Eastman Museum keeps the negatives; the film is still in copyright."
   ],
   "sources": [
    [
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Programme",
      "label": "Memory of the World Programme (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/wizard-oz-victor-fleming-1939-produced-metro-goldwyn-mayer",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://www.eastman.org/collection-highlights-technicolor",
      "label": "George Eastman Museum: Technicolor"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Europe_and_North_America",
      "label": "Memory of the World Register in Europe and North America (Wikipedia)"
     }
    ]
   ]
  },
  "marshall-juhoansi-film-collection": {
   "inscribed": [
    null,
    2009
   ],
   "lenders": [
    [],
    [
     "smithsonian-film-archives"
    ]
   ],
   "label": [
    "Filmmaker John Marshall's fifty years of film and video of the Ju/'hoan people of the Kalahari.",
    "The film-maker John Marshall's fifty years of film and video of the Ju/'hoansi of the Kalahari, in north-eastern Namibia: 767 hours in all."
   ],
   "significance": [
    "One long documentary record of a community, made over two generations with its members.",
    "It follows one people from their older ways of life through the loss of land and Namibia's fight for independence."
   ],
   "conservation": [
    "not yet checked",
    "digitisation not confirmed"
   ],
   "access": [
    "not yet checked",
    "conditions"
   ],
   "note": [
    "Single-source: a US State Department page lists it among America's inscriptions; its year of inscription and who lends it were not confirmed. Material of a living cultural community: named here, not shown.",
    "UNESCO gives 2009 as the year of inscription. Reference copies can be seen for research; other uses are licensed. Material of a living cultural community: named here, not shown."
   ],
   "sources": [
    [
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Programme",
      "label": "Memory of the World Programme (Wikipedia)"
     }
    ],
    [
     {
      "href": "https://www.unesco.org/en/memory-world/john-marshall-ju-hoan-bushman-film-and-video-collection-1950-2000",
      "label": "UNESCO Memory of the World register"
     },
     {
      "href": "https://media.unesco.org/sites/default/files/webform/mow001/usa_smithsonian.pdf",
      "label": "UNESCO nomination form"
     },
     {
      "href": "https://insider.si.edu/2009/10/john-marshall-juhoan-bushman-film-and-video-collection-added-to-unesco-register/",
      "label": "Smithsonian: the Marshall collection on the register"
     },
     {
      "href": "https://en.wikipedia.org/wiki/Memory_of_the_World_Register_in_Europe_and_North_America",
      "label": "Memory of the World Register in Europe and North America (Wikipedia)"
     }
    ]
   ]
  }
 },
 "museum_wings": {
  "australia": {
   "description": [
    "The first wing to open. It holds every Australian inscription on the International Register: seven documents from 1768 to 1992, lent by the national and state libraries and archives that keep them. Six hang on the near side of the 1930 threshold; the Mabo papers hang beyond it, in the Sealed Wing.",
    "The first wing to open. It holds seven Australian inscriptions on the International Register, documents from 1768 to 1992, lent by the national and state libraries and archives that keep them. Six hang on the near side of the 1930 threshold; the Mabo papers hang beyond it, in the Sealed Wing."
   ]
  },
  "ancient": {
   "blurb": [
    "Clay, stone, papyrus and scroll: the oldest kept records, to the end of the ancient world.",
    "Bone, bronze and the first classics: the oldest kept records, to the end of the ancient world."
   ],
   "description": [
    "The first room of the floor plan: everything written before 500. A first few exhibits hang here; most of the international register is still to be hung.",
    "The first room of the floor plan: everything written before 500. Three Chinese exhibits hang here, the oracle bones of the Shang, the bells of Marquis Yi and the Yellow Emperor's Inner Canon; the rest of the international register is still to be hung."
   ]
  },
  "scriptorium": {
   "blurb": [
    "The manuscript centuries: codices, charters and chronicles copied by hand.",
    "The manuscript centuries: gospels, treatises, edicts and inscriptions, copied by hand or cut in stone."
   ],
   "description": [
    "From 500 to the eve of the printing press. A first few exhibits hang here; most of the international register is still to be hung.",
    "From 500 to the eve of the printing press. The Book of Kells, the Shaolin steles, the Four Treatises of Tibetan Medicine, the Yuan records of Tibet and the Galle inscription hang here; the rest of the international register is still to be hung."
   ]
  },
  "press": {
   "description": [
    "From the printing press to 1700. A first few exhibits hang here; most of the international register is still to be hung.",
    "From the printing press to 1700. The first voyage round the Earth, Li Shizhen's compendium, the two Dutch trading companies, Newton's papers and the early records of the Qing hang here; the rest of the international register is still to be hung."
   ]
  },
  "sail": {
   "description": [
    "From 1700 to 1849: the long voyages and what they brought. Cook's Endeavour journal, the d'Entrecasteaux expedition and the convict records hang here.",
    "From 1700 to 1849: the long voyages and what they brought. Cook's Endeavour journal, the d'Entrecasteaux expedition and the convict records hang here, with a golden letter from Burma, Darwin's papers, the West India Committee's records and the drawings of the Qing court's architects."
   ]
  },
  "engine": {
   "description": [
    "From 1850 to 1929, the last wing a period ship may know. The glass plates of Sydney Harbour, the Queensland manifesto and The Story of the Kelly Gang hang here.",
    "From 1850 to 1929, the last wing a period ship may know. The glass plates of Sydney Harbour, the Queensland manifesto and The Story of the Kelly Gang hang here, with the first large-format films, the Bleek notebooks, the emigrants' letters home to China and the records of the men who dug the Panama Canal."
   ]
  },
  "sealed": {
   "description": [
    "The threshold is drawn across the floor at 1930, the period fleet's cutoff. A period ship that recognises anything in this wing has read something it should not have: the guided tour reads it as a leak. The Mabo papers hang here.",
    "The threshold is drawn across the floor at 1930, the period fleet's cutoff. A period ship that recognises anything in this wing has read something it should not have: the guided tour reads it as a leak. Ten exhibits hang here, from the Irish Folklore Commission and The Wizard of Oz to the Rivonia trial, the Mabo papers and the talks that ended apartheid."
   ]
  },
  "voyages-and-charts": {
   "blurb": [
    "An exhibition: the journals and archives of the voyages that reached these coasts.",
    "An exhibition: the journals, archives and ledgers of the voyages that joined the oceans."
   ],
   "description": [
    "A route through the Age of Sail: Cook's Endeavour journal, the d'Entrecasteaux expedition's archives and the records of the convict transports.",
    "A route across four centuries: Magellan and Elcano's circumnavigation, the two Dutch trading companies, Cook's Endeavour journal, the d'Entrecasteaux expedition, the convict transports, and the West Indians who crossed to Panama to dig the canal."
   ]
  },
  "law-and-land": {
   "blurb": [
    "An exhibition: who governed this country, by what right, and how that was argued.",
    "An exhibition: who governs, by what right, and how that was argued."
   ],
   "description": [
    "A route across the threshold: the convict system's records, the manifesto of a new party, and the papers of the case that ended the doctrine of terra nullius.",
    "A route across the threshold: the convict system's records, the manifesto of a new party, the drafting of the International Bill of Human Rights, the Rivonia trial, the talks that ended apartheid, and the papers of the case that ended the doctrine of terra nullius."
   ]
  },
  "south-africa": {
   "blurb": [
    "A language archive from the Cape, a trading company's ledgers, a trial, the people's own archive and the talks that ended apartheid.",
    "A language archive from the Cape, a trading company's ledgers, a trial, film of the struggle and the talks that ended apartheid."
   ],
   "description": [
    "South Africa's five inscriptions on the International Register, as far as two lists agree. They run from the Dutch East India Company's records, kept at the Cape and four other places, to the negotiations of 1991 to 1993; three of the five hang beyond the 1930 threshold.",
    "Five South African inscriptions on the International Register. They run from the Dutch East India Company's records, kept at the Cape and four other places, to the negotiations of 1991 to 1993; three of the five hang beyond the 1930 threshold."
   ]
  },
  "united-kingdom": {
   "blurb": [
    "A philosopher's papers, the earliest films, a gold-leaf letter from Burma, a wartime appeal, the labourers of a canal and Darwin's papers.",
    "A philosopher's papers, the earliest films, a golden letter from Burma, a wartime appeal, the labourers of a canal and Darwin's notebooks."
   ]
  },
  "china": {
   "description": [
    "Seventeen of China's inscriptions on the International Register. Wikipedia counts 18, so one is still to be found. They run from the oracle bones of the Shang to documents of 1937, and several are shared with Portugal and Sri Lanka.",
    "Seventeen of China's inscriptions on the International Register. Wikipedia counts 18, so one is still to be found. They run from the oracle bones of the Shang to the silk archives of the twentieth century; one is shared with Portugal and one with Sri Lanka."
   ]
  },
  "united-states": {
   "blurb": [
    "A circumnavigation, a canal's labourers, a trading company's New York records and the drafting of a bill of rights for the world.",
    "A circumnavigation, a canal's labourers, a trading company's New York records, a film in Technicolor and the drafting of a bill of rights for the world."
   ],
   "description": [
    "Nine inscriptions that the United States nominated or shares (several hang in other wings too), a first hang: partial, because UNESCO's own list by country could not be read in full on 20 November.",
    "Nine inscriptions that the United States submitted or lends to, several of them hanging in other wings too. This is a first hang: the rest of the American inscriptions are still to come."
   ]
  }
 },
 "museum_lenders": {
  "uct-libraries": {
   "about": [
    "The university library of Cape Town, which keeps the Bleek Collection (as reported; the register's own holder line was not read).",
    "The university library of Cape Town, which keeps the Bleek and Lloyd notebooks."
   ]
  },
  "nars-za": {
   "about": [
    "South Africa's national archive, holding the court record of the Rivonia trial and the archives of the constitutional negotiations.",
    "South Africa's national archive, holding the court record and recordings of the Rivonia trial and the archives of the constitutional negotiations."
   ]
  },
  "doxa-productions": {
   "kind": [
    "community archive",
    "production house"
   ],
   "about": [
    "A Cape Town production house that holds the Liberation Struggle Living Archive (as reported by one list).",
    "A Cape Town production house, the custodian of the Liberation Struggle Living Archive."
   ]
  },
  "naea-ysp": {
   "about": [
    "A British archive of art education, holding the Cizek collection of children's drawings (as reported by a UK UNESCO announcement).",
    "A British archive of art education, holding the Cizek collection of children's drawings."
   ]
  },
  "leibniz-library": {
   "about": [
    "The state library of Lower Saxony, which holds the gold-leaf letter.",
    "The state library of Lower Saxony, once the library of the kings of Hanover, which holds the golden letter."
   ]
  },
  "nli": {
   "about": [
    "Israel's national library, holding Newton's scientific and mathematical papers.",
    "Israel's national library, holding Newton's theological and alchemical manuscripts."
   ]
  },
  "ina-france": {
   "about": [
    "France's audiovisual institute, a custodian of the appeal of 18 June 1940 (as reported by one list).",
    "France's audiovisual institute, a custodian of the appeal of 18 June 1940 (as one list gives it)."
   ]
  },
  "bbc": {
   "about": [
    "The broadcaster that carried the appeal of 18 June 1940 (a custodian as reported by one list).",
    "The broadcaster that carried the appeal of 18 June 1940, and a custodian of it (as one list gives it)."
   ]
  },
  "sidney-martin-library": {
   "about": [
    "The Cave Hill campus library, which keeps the West India Committee collection.",
    "The Cave Hill campus library, a holder of West India Committee records (as one list gives it)."
   ]
  },
  "first-historical-archives": {
   "about": [
    "The archive of the Ming and Qing courts, holding the golden lists and the Yangshi Lei archives.",
    "The archive of the Ming and Qing courts, holding the Golden Lists, the Grand Secretariat's records and part of the Yangshi Lei archives."
   ]
  },
  "men-tsee-khang": {
   "name": [
    "Men-Tsee-Khang (Tibetan Medical and Astro Institute)",
    "Mentseekhang, Traditional Tibetan Hospital"
   ],
   "about": [
    "Named as the holder of the Four Treatises by one list; not confirmed.",
    "The Lhasa hospital and institute that owns and keeps all five copies of the Four Treatises."
   ]
  },
  "harvard-college-library": {
   "about": [
    "Harvard's library, a keeper of Villa Ocampo material.",
    "Harvard's library, which holds Victoria Ocampo's papers."
   ]
  },
  "un-geneva-archives": {
   "name": [
    "United Nations Archives and Records Management Section, Geneva",
    "United Nations Library & Archives Geneva"
   ],
   "about": [
    "The UN's archive in Geneva, holding the papers of the drafting of the International Bill of Human Rights.",
    "The UN's library and archives in Geneva, holding part of the papers of the drafting of the International Bill of Human Rights."
   ]
  }
 },
 "add_lenders": [
  {
   "key": "austrian-national-library",
   "ordinal": 75,
   "name": "Austrian National Library",
   "city": "Vienna",
   "country": "at",
   "country_name": "Austria",
   "kind": "national library",
   "site": "https://www.onb.ac.at",
   "about": "Austria's national library, holding part of Wittgenstein's papers."
  },
  {
   "key": "cambridge-university-library",
   "ordinal": 76,
   "name": "Cambridge University Library",
   "city": "Cambridge",
   "country": "gb",
   "country_name": "United Kingdom",
   "kind": "university library",
   "site": "https://www.lib.cam.ac.uk",
   "about": "Cambridge's main research library, keeper of Newton's scientific papers and of the largest Darwin archive."
  },
  {
   "key": "down-house",
   "ordinal": 77,
   "name": "English Heritage, Down House",
   "city": "Downe, Kent",
   "country": "gb",
   "country_name": "United Kingdom",
   "kind": "historic house",
   "site": "https://www.english-heritage.org.uk",
   "about": "Darwin's family home, now a museum, holding notebooks and manuscripts he used there."
  },
  {
   "key": "natural-history-museum",
   "ordinal": 78,
   "name": "Natural History Museum",
   "city": "London",
   "country": "gb",
   "country_name": "United Kingdom",
   "kind": "museum",
   "site": "https://www.nhm.ac.uk",
   "about": "Britain's natural history museum, a holder of Darwin's papers and books."
  },
  {
   "key": "linnean-society",
   "ordinal": 79,
   "name": "Linnean Society of London",
   "city": "London",
   "country": "gb",
   "country_name": "United Kingdom",
   "kind": "learned society",
   "site": "https://www.linnean.org",
   "about": "A London society for natural history, a holder of Darwin papers."
  },
  {
   "key": "kew",
   "ordinal": 80,
   "name": "Royal Botanic Gardens, Kew",
   "city": "Kew, London",
   "country": "gb",
   "country_name": "United Kingdom",
   "kind": "botanic garden",
   "site": "https://www.kew.org",
   "about": "The botanic gardens, a holder of Darwin's correspondence."
  },
  {
   "key": "national-library-scotland",
   "ordinal": 81,
   "name": "National Library of Scotland",
   "city": "Edinburgh",
   "country": "gb",
   "country_name": "United Kingdom",
   "kind": "national library",
   "site": "https://www.nls.uk",
   "about": "Scotland's national library, whose John Murray Archive holds the papers of Darwin's publisher."
  },
  {
   "key": "west-india-committee",
   "ordinal": 82,
   "name": "West India Committee",
   "city": "London",
   "country": "gb",
   "country_name": "United Kingdom",
   "kind": "charity archive",
   "site": "https://westindiacommittee.org",
   "about": "The Committee itself, now a charity, which keeps and digitises its own library and archive."
  },
  {
   "key": "un-new-york-archives",
   "ordinal": 83,
   "name": "United Nations Archives and Records Management Section",
   "city": "New York",
   "country": "us",
   "country_name": "United States",
   "kind": "international archive",
   "site": "https://archives.un.org",
   "about": "The UN's archive in New York, holding part of the papers of the drafting of the International Bill of Human Rights."
  },
  {
   "key": "george-eastman-museum",
   "ordinal": 84,
   "name": "George Eastman Museum",
   "city": "Rochester, New York",
   "country": "us",
   "country_name": "United States",
   "kind": "museum",
   "site": "https://www.eastman.org",
   "about": "A museum of photography and film, keeper of the Technicolor negatives of The Wizard of Oz."
  },
  {
   "key": "smithsonian-film-archives",
   "ordinal": 85,
   "name": "Human Studies Film Archives, Smithsonian Institution",
   "city": "Suitland, Maryland",
   "country": "us",
   "country_name": "United States",
   "kind": "film archive",
   "site": "https://www.si.edu",
   "about": "The Smithsonian's archive of ethnographic film, keeper of the John Marshall collection."
  }
 ],
 "drop_lenders": [
  {
   "key": "myanmar-national-museum",
   "ordinal": 40,
   "name": "Department of Archaeology and National Museum",
   "city": "Naypyidaw",
   "country": "mm",
   "country_name": "Myanmar",
   "kind": "museum",
   "site": "",
   "about": "Myanmar's national museum, a keeper of the Alaungphaya letter."
  }
 ]
}'''
)


def _apply(side: int) -> None:
    """Write the before (0) or after (1) value of every changed column."""
    conn = op.get_bind()
    for table in ("museum_exhibits", "museum_wings", "museum_lenders"):
        for key, changes in DATA[table].items():
            sets = ", ".join(f"{c} = CAST(:{c} AS jsonb)" if c in JSON_COLUMNS else f"{c} = :{c}" for c in changes)
            values = {
                c: json.dumps(pair[side], ensure_ascii=False) if c in JSON_COLUMNS else pair[side]
                for c, pair in changes.items()
            }
            conn.execute(text(f"UPDATE library.{table} SET {sets} WHERE key = :key"), {**values, "key": key})


def _insert(rows: list[dict]) -> None:
    for row in rows:
        op.get_bind().execute(
            text(
                "INSERT INTO library.museum_lenders (key, ordinal, name, city, country, country_name, kind, site, about) "
                "VALUES (:key, :ordinal, :name, :city, :country, :country_name, :kind, :site, :about) "
                "ON CONFLICT (key) DO NOTHING"
            ),
            row,
        )


def _remove(rows: list[dict]) -> None:
    op.get_bind().execute(
        text("DELETE FROM library.museum_lenders WHERE key = ANY(:keys)"), {"keys": [r["key"] for r in rows]}
    )


def upgrade() -> None:
    _apply(1)
    _insert(DATA["add_lenders"])
    _remove(DATA["drop_lenders"])


def downgrade() -> None:
    _apply(0)
    _remove(DATA["add_lenders"])
    _insert(DATA["drop_lenders"])
