"""The sources beyond Gutenberg, as S4 sees them (acquisition's intelligence): what each holds, what it
takes to get it, what Nothing Up's period rule leaves of it, and the wall where there is one.

The catalogue is data, not a promise. `status` says whether the pipeline may fetch a source now:

- **admitted**: an open source the acquisition gate has admitted (an entry in DECISIONS.md names it).
- **gated**: open only after an agreement or a token; the adapter exists, the fetch fails until the
  terms are met.
- **walled**: no lawful bulk full text reaches Nothing Up (a licence, an institution, or no full-text API).
  The wall says why, so a later reader does not fetch it by accident.
- **awaits S5**: the text is open but the policy question is Justin's (unsigned newspapers, whose
  authors cannot be checked against the death rule).
- **set aside**: open and once admitted, but Justin has taken it out of training (its `after_rule` quotes him);
  the gather refuses it, the raw download stays on the drive.

`adapter` names a bulk source in thorp/sources/bulk.py; `how` is the command that fetches a pilot.
Sizes and token counts are the estimates measured in ships/plans/corpus-ceiling.md, with the tokeniser
named there; they are estimates, not a count of what was fetched.

ROOTS (BigScience) is catalogued but never fetched: a 59-language corpus, released subset by subset and
gated per subset, not the English books the shelves read (16 November). Its publisher, and which house
published which source, is `thorp/library_sources.py` (the Library's view of this catalogue).
"""

from __future__ import annotations

from nothingup.kernel.errors import NotFound

SOURCES: list[dict] = [
    {
        "key": "gutenberg",
        "name": "Project Gutenberg",
        "holds": "transcribed books; the catalogue gives every person's life dates",
        "after_rule": "3.9–5.3B tokens",
        "licence": "public domain; Gutenberg's own licence text stripped",
        "access": "open; one request every 2 s",
        "status": "admitted",
        "kind": "api",
        "adapter": "gutenberg",
        "unsigned": False,
        "url": "https://www.gutenberg.org/",
        "how": "uv run thorp acquire lists/<list>.csv",
    },
    {
        "key": "archive",
        "name": "Internet Archive",
        "holds": "scans, item by item (the precursors); a collection can be harvested by query",
        "after_rule": "item by item",
        "licence": "per item; IA's metadata is not reliable enough for public-domain status in bulk",
        "access": "open; one request every 2 s (a 650,000-item set would take about a month)",
        "status": "admitted",
        "kind": "api",
        "adapter": "archive",
        "unsigned": False,
        "url": "https://archive.org/",
        "how": "uv run thorp gather archive --collection 'americana AND year:[1850 TO 1929] AND language:eng' --limit 50",
    },
    {
        "key": "common-pile-pre-1929",
        "name": "Common Pile: pre-1929 books",
        "holds": "124,898 HathiTrust books printed in the US before 1929, OCR-filtered; authors with life dates",
        "after_rule": "8–11B tokens",
        "licence": "public domain in the US by printing date; no licence on the card",
        "access": "open Hugging Face download (16.6 GB, 27 gzip shards)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-pre-1929",
        "unsigned": False,
        "tokens": [8e9, 11e9],
        "books": 124898,
        "url": "https://huggingface.co/datasets/common-pile/pre_1929_books_filtered",
        "how": "uv run thorp gather common-pile-pre-1929 --limit 500",
    },
    {
        "key": "common-pile-loc",
        "name": "Common Pile: Library of Congress books",
        "holds": "129,052 English books from the LoC's Selected Digitized Books, OCR-filtered; most authors undated",
        "after_rule": "3–7B tokens",
        "licence": "CC-BY-4.0 on the compilation; per-record public domain",
        "access": "open Hugging Face download (18 GB, 50 gzip shards)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-loc",
        "unsigned": False,
        "tokens": [3e9, 7e9],
        "books": 129052,
        "url": "https://huggingface.co/datasets/common-pile/library_of_congress",
        "how": "uv run thorp gather common-pile-loc --limit 500",
    },
    {
        "key": "blbooks",
        "name": "British Library books",
        "holds": "49,455 books (65,227 volumes), c.1510–1900; 10M English pages, grouped into volumes",
        "after_rule": "0.9–5B tokens",
        "licence": "CC0 1.0",
        "access": "open Hugging Face download (parquet, 13.7 GB)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "blbooks",
        "unsigned": False,
        "tokens": [0.9e9, 5e9],
        "books": 49455,
        "url": "https://huggingface.co/datasets/TheBritishLibrary/blbooks",
        "how": "uv run thorp gather blbooks --limit 200",
    },
    {
        "key": "incunabula",
        "name": "Incunabula (pre-1501 printing)",
        "holds": "315 books printed 1450–1500 in the Boston Public Library's incunabula set; 180 pass the strict "
                 "filter (152 Latin, 12 German, 8 Italian, 3 Greek, 2 Hebrew, 1 French, 1 English)",
        "after_rule": "a discovery shelf, not a training recipe (152 of 180 are Latin)",
        "licence": "public-domain mark on 307 of 315; ProQuest's Early European Books and EEBO sets excluded",
        "access": "open Internet Archive collection bplscinc; OCR, with the archive's noisy dates filtered",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "incunabula",
        "unsigned": True,
        "books": 315,
        "url": "https://archive.org/details/bplscinc",
        "how": "uv run thorp gather incunabula --limit 100 --set incunabula --allow-unsigned",
    },
    {
        "key": "perseus-latin",
        "name": "Perseus Latin",
        "holds": "364 TEI editions of Latin texts from the Perseus Digital Library (canonical-latinLit), "
                 "with the ancient author, the editor and the edition's imprint",
        "after_rule": "a classics discovery shelf, not an English recipe",
        "licence": "CC BY-SA 4.0 (Perseus Digital Library)",
        "access": "open GitHub archive (48 MB zip); one download, then local XML",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "perseus-latin",
        "unsigned": False,
        "books": 364,
        "url": "https://github.com/PerseusDL/canonical-latinLit",
        "how": "uv run thorp gather perseus-latin --set classics",
    },
    {
        "key": "perseus-greek",
        "name": "Perseus Greek",
        "holds": "814 TEI editions of Ancient Greek texts from the Perseus Digital Library (canonical-greekLit)",
        "after_rule": "a classics discovery shelf, not an English recipe",
        "licence": "CC BY-SA 4.0 (Perseus Digital Library)",
        "access": "open GitHub archive (75 MB zip); one download, then local XML",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "perseus-greek",
        "unsigned": False,
        "books": 814,
        "url": "https://github.com/PerseusDL/canonical-greekLit",
        "how": "uv run thorp gather perseus-greek --set classics",
    },
    {
        "key": "etcsl",
        "name": "ETCSL (Sumerian)",
        "holds": "243 Sumerian literary compositions with transliteration and English translation, "
                 "from the Electronic Text Corpus of Sumerian Literature",
        "after_rule": "a cuneiform discovery shelf, not an English recipe",
        "licence": "free for research and teaching; cite ETCSL (Oxford)",
        "access": "open web, two requests a composition; the catalogue is one page",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "etcsl",
        "unsigned": True,
        "books": 243,
        "url": "https://etcsl.orinst.ox.ac.uk/",
        "how": "uv run thorp gather etcsl --set cuneiform --allow-unsigned",
    },
    {
        "key": "cdli",
        "name": "CDLI (cuneiform)",
        "holds": "135,254 cuneiform tablets from the Cuneiform Digital Library Initiative's ATF dump: "
                 "93k Sumerian, 20k Akkadian, 7.8k proto-cuneiform, grouped into language volumes",
        "after_rule": "a cuneiform discovery shelf, not an English recipe",
        "licence": "CDLI data, open for research (CC BY-SA where stated); cite CDLI",
        "access": "open GitHub LFS (83 MB ATF), then local; volumes of 2M characters",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "cdli",
        "unsigned": True,
        "books": 135254,
        "url": "https://cdli.mpiwg-berlin.mpg.de/",
        "how": "uv run thorp gather cdli --set cuneiform --allow-unsigned --language sux --limit 5",
    },
    {
        "key": "australian-web-1b",
        "name": "Australian web text (1B)",
        "holds": "FineWeb-style crawl of Australian web pages, 1B tokens, per-row url and date",
        "after_rule": "a modern web shelf: the policy 'general' modern-shelf opt-in is Justin's, by name in data.opt_in",
        "licence": "CC BY 4.0 (the dataset)",
        "access": "open Hugging Face parquet",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "australian-web-1b",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://huggingface.co/datasets/JoeyLLM/australian-dataset-1b",
        "wall": "the modern general shelf's opt-in (policy general): Justin's words naming these shelves",
        "how": "after the opt-in: uv run thorp gather australian-web-1b --set modern --limit 500 --allow-unsigned",
    },
    {
        "key": "australian-web-5b",
        "name": "Australian web text (5B)",
        "holds": "FineWeb-style crawl of Australian web pages, 5B tokens, per-row url and date",
        "after_rule": "a modern web shelf: the policy 'general' modern-shelf opt-in is Justin's, by name in data.opt_in",
        "licence": "CC BY 4.0 (the dataset)",
        "access": "open Hugging Face parquet (terms acceptance on first use)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "australian-web-5b",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://huggingface.co/datasets/JoeyLLM/australian-dataset-5b",
        "wall": "the modern general shelf's opt-in (policy general): Justin's words naming these shelves",
        "how": "after the opt-in: uv run thorp gather australian-web-5b --set modern --limit 500 --allow-unsigned",
    },
    {
        "key": "open-australian-legal",
        "name": "Open Australian Legal Corpus",
        "holds": "the courts' decisions and the state legislation (Federal Court, High Court, NSW Caselaw, the state statute books)",
        "after_rule": "public record, admitted on its source's licence as the statute book is; the per-source rights are the intake's rows",
        "licence": "per source (open courts and parliaments; the dataset's own terms)",
        "access": "open Hugging Face (json)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "open-australian-legal",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://huggingface.co/datasets/isaacus/open-australian-legal-corpus",
        "wall": "",
        "how": "uv run thorp gather open-australian-legal --set modern --limit 500 --allow-unsigned",
    },
    {
        "key": "common-corpus-english",
        "name": "Common Corpus (clean English)",
        "holds": "public-domain books and newspapers in ~10,000-token pieces (US, British and New Zealand); "
        "a 37% slice is held, 179B English tokens, 124B after the clean-English filter",
        "after_rule": "the period rules, a piece at a time: printed before 1930, named people dead by 1955, "
        "unsigned pieces only with a printing year (measured at the gather, not estimated here)",
        "licence": "public domain (each document's own `license` field; the dataset is open)",
        "access": "open Hugging Face parquet; the kept slice is in data/catalogue/common-corpus",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-corpus-english",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://huggingface.co/datasets/PleIAs/common_corpus",
        "wall": "pieces printed in 1930 or later (newspapers to 1963, case law to 2006) are left out: they "
        "need a licence set or a public-record entry of their own, which is Justin's to open",
        "how": "uv run thorp gather common-corpus-english --allow-unsigned --limit 20 --dry-run",
    },
    {
        "key": "fineweb-edu",
        "name": "FineWeb-Edu (10BT sample)",
        "holds": "educational web pages from Common Crawl, scored 3+ for teaching value; 9.67M pages, 10B GPT-2 tokens",
        "after_rule": "the modern shelf: a licence, not a death year, admits it (the 200m's open corpus, 19 November)",
        "licence": "ODC-By 1.0",
        "access": "open Hugging Face parquet (28.5 GB, 14 files)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "fineweb-edu",
        "unsigned": False,
        "tokens": [9e+09, 1e+10],
        "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        "how": "uv run thorp gather fineweb-edu --set modern --limit 2",
    },
    {
        "key": "finemath",
        "name": "FineMath 4+",
        "holds": "maths pages from Common Crawl with step-by-step reasoning, FineMath score 4 or more; 6.7M pages",
        "after_rule": "the modern shelf: a licence, not a death year, admits it (the 200m's open corpus, 19 November)",
        "licence": "ODC-By 1.0",
        "access": "open Hugging Face parquet (18.4 GB, 64 files)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "finemath",
        "unsigned": False,
        "tokens": [9e+09, 1e+10],
        "url": "https://huggingface.co/datasets/HuggingFaceTB/finemath",
        "how": "uv run thorp gather finemath --set modern --limit 2",
    },
    {
        "key": "finemath-3",
        "name": "FineMath 3",
        "holds": "maths pages from Common Crawl with step-by-step reasoning, FineMath score exactly 3 (the 3+ release less "
                 "the 4+ pages `finemath` shelves); about 24B tokens",
        "after_rule": "the modern shelf: a licence, not a death year, admits it; Justin, 28 November 2026, asked to fetch "
                      "FineMath 3+ (a download well over 5 GB) to fill the 300m's Mathematics room: \"Yes, fetch it\"",
        "licence": "ODC-By 1.0",
        "access": "open Hugging Face parquet (finemath-3plus, about 70 GB)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "finemath-3",
        "unsigned": False,
        "tokens": [2.2e+10, 2.6e+10],
        "url": "https://huggingface.co/datasets/HuggingFaceTB/finemath",
        "how": "uv run thorp gather finemath-3 --set modern",
    },
    {
        "key": "openmathreasoning",
        "name": "OpenMathReasoning (short solutions)",
        "holds": "3.2M chain-of-thought solutions to 306k olympiad and school problems by DeepSeek-R1 and QwQ-32B; only solutions under 2,500 characters are read",
        "after_rule": "the modern shelf: a licence, not a death year, admits it (the 200m's open corpus, 19 November)",
        "licence": "CC BY 4.0",
        "access": "open Hugging Face parquet (49.5 GB in all; the cot shards are read)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "openmathreasoning",
        "unsigned": False,
        "tokens": [1e+09, 3e+09],
        "url": "https://huggingface.co/datasets/nvidia/OpenMathReasoning",
        "how": "uv run thorp gather openmathreasoning --set modern --limit 2",
    },
    {
        "key": "tinygsm",
        "name": "TinyGSM",
        "holds": "12.3M grade-school maths problems, each solved by a short Python program (the data behind the 125M that reached 53% on GSM8K from random initialisation)",
        "after_rule": "the modern shelf: a licence, not a death year, admits it (the 200m's open corpus, 19 November)",
        "licence": "MIT on the card; generated by GPT-3.5-turbo, so OpenAI's terms on outputs are a question for S5",
        "access": "open Hugging Face parquet (3.75 GB, 17 files)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "tinygsm",
        "unsigned": False,
        "tokens": [2e+09, 2e+09],
        "url": "https://huggingface.co/datasets/TinyGSM/TinyGSM",
        "how": "uv run thorp gather tinygsm --set modern --limit 2",
    },
    {
        "key": "stack-edu-python",
        "name": "Stack-Edu · Python",
        "holds": "educational Python from GitHub, scored as teaching code (SmolLM2's code data): 21.8B tokens in 25.3M files before the licence filter; about a fifth of files are permissive (22 of the first 100)",
        "after_rule": "permissive files only (Justin, 20 November): a file whose detected licence is MIT, Apache, BSD or their kin; a no-licence file is never fetched",
        "licence": "per file: each file's detected permissive licence, named in its header; the dataset itself refers to The Stack v2's terms",
        "access": "file IDs on the Hugging Face Hub (5 shards, ~2.5 GB); each file from Software Heritage's open bucket, gzipped, no credentials",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "stack-edu-python",
        "unsigned": False,
        "tokens": [4e+09, 6e+09],
        "url": "https://huggingface.co/datasets/HuggingFaceTB/stack-edu",
        "how": "uv run thorp gather stack-edu-python --set modern --limit 2",
    },
    {
        "key": "stack-edu-javascript",
        "name": "Stack-Edu · JavaScript",
        "holds": "educational JavaScript from GitHub, scored as teaching code (SmolLM2's code data): 11.1B tokens in 13.3M files before the licence filter; about a sixth of files are permissive (16 of the first 100)",
        "after_rule": "permissive files only (Justin, 20 November): a file whose detected licence is MIT, Apache, BSD or their kin; a no-licence file is never fetched",
        "licence": "per file: each file's detected permissive licence, named in its header; the dataset itself refers to The Stack v2's terms",
        "access": "file IDs on the Hugging Face Hub (3 shards, ~1.3 GB); each file from Software Heritage's open bucket, gzipped, no credentials",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "stack-edu-javascript",
        "unsigned": False,
        "tokens": [1.5e+09, 2.5e+09],
        "url": "https://huggingface.co/datasets/HuggingFaceTB/stack-edu",
        "how": "uv run thorp gather stack-edu-javascript --set modern --limit 2",
    },
    {
        "key": "smol-smoltalk",
        "name": "smol-smoltalk",
        "holds": "460k short conversations chosen for models under 1B (SmolLM2's SFT mix)",
        "after_rule": "the modern shelf: a licence, not a death year, admits it (the 200m's open corpus, 19 November)",
        "licence": "Apache-2.0",
        "access": "open Hugging Face parquet (0.97 GB)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "smol-smoltalk",
        "unsigned": False,
        "tokens": [3e+08, 4e+08],
        "url": "https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk",
        "how": "uv run thorp gather smol-smoltalk --set modern --limit 2",
    },
    {
        "key": "function-calling-open",
        "name": "Function calling, open sets",
        "holds": "about 19k dialogues of declared functions, calls and calls declined, from ToolACE (Team-ACE, Apache-2.0), "
                 "Hermes function calling v1 (NousResearch, Apache-2.0; its Glaive subset left out) and When2Call's "
                 "training split (NVIDIA, CC BY 4.0; its test split is BFCL v2 Live and is never read), written in "
                 "the house's <tools>/<tool_call> form with every dialogue that touches a BFCL V4 test item left out "
                 "(backend/scripts/make_fc_pack.py); and, as a pack of its own (lists/fc-xlam-v1.csv), 56k of xLAM's "
                 "60k single asks answered by calls (Salesforce, CC BY 4.0, gated: terms accepted by Justin)",
        "after_rule": "the modern shelf: a licence admits it; not Australian text, opted in by Justin, 26 November 2026: "
                      "\"Yes, those three\" (ToolACE, Hermes function-calling, When2Call train); xLAM the same day: \"get xLAM "
                      "and ToolACE\", then \"I accetpe xlam\"",
        "licence": "per book: Apache-2.0 (ToolACE, Hermes) or CC BY 4.0 (When2Call, xLAM), each book carrying its own",
        "access": "local: backend/scripts/make_fc_pack.py build, then register (sources pinned in data/fc-sources/sources.json)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "function-calling-open",
        "unsigned": False,
        "tokens": [1e+07, 1.5e+07],
        "url": "https://huggingface.co/datasets/Team-ACE/ToolACE",
        "how": "PYTHONPATH=backend backend/.venv/bin/python backend/scripts/make_fc_pack.py register",
    },
    {
        "key": "chat-open",
        "name": "Open chat sets",
        "holds": "about 94k conversations with the eager helper's tics taken out and any that name another model as "
                 "itself, touch sex, nudity or a fetish, or are not English left out: OpenAssistant oasst2's English "
                 "trees (best-ranked path; Apache-2.0), Dolly 15k (CC BY-SA 3.0), and from Tulu 3 (ODC-BY) WildChat "
                 "100k, No Robots (CC BY-NC 4.0) and the PersonaHub instruction asks (backend/scripts/make_chat_open.py)",
        "after_rule": "the modern shelf: a licence admits it; not Australian text, opted in by Justin, 26 November 2026: "
                      "\"Yes, start those\" (Question Time, OpenAssistant and Tulu 3)",
        "licence": "per book: Apache-2.0 (oasst2), CC BY-SA 3.0 (Dolly), ODC-BY (WildChat, PersonaHub), CC BY-NC 4.0 "
                   "(No Robots), each book carrying its own",
        "access": "local: backend/scripts/make_chat_open.py fetch, build, register (pinned in data/chat-sources/sources.json)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "chat-open",
        "unsigned": False,
        "tokens": [5e+07, 6e+07],
        "url": "https://huggingface.co/datasets/allenai/tulu-3-sft-mixture",
        "how": "PYTHONPATH=backend backend/.venv/bin/python backend/scripts/make_chat_open.py register",
    },
    {
        "key": "chat-human",
        "name": "People's conversations",
        "holds": "about 128k conversations people held, the one who answers read as the reply: Taskmaster 1-3 "
                 "(booking and ordering by talk; CC BY 4.0), MathDial (teachers drawing out a student's slip by "
                 "questions; CC BY 4.0), PersonaChat without its personas (MIT), Topical-Chat (CDLA-Sharing 1.0) and "
                 "ProsocialDialog (CC BY 4.0); any that touch sex, nudity or a fetish, are not English or would not fit "
                 "the 70m's window left out (backend/scripts/make_chat_human.py)",
        "after_rule": "the modern shelf: a licence admits it; not Australian text, opted in by Justin, 27 November 2026: "
                      "\"do all the no cost stuff\" (the conversation layers for the chat wing)",
        "licence": "per book: CC BY 4.0 (Taskmaster, MathDial, ProsocialDialog), MIT (PersonaChat), CDLA-Sharing 1.0 "
                   "(Topical-Chat), each book carrying its own",
        "access": "local: backend/scripts/make_chat_human.py fetch, build, register (pinned in "
                  "data/chat-sources/human/sources.json)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "chat-human",
        "unsigned": False,
        "tokens": [3e+07, 4e+07],
        "url": "https://github.com/google-research-datasets/Taskmaster",
        "how": "PYTHONPATH=backend backend/.venv/bin/python backend/scripts/make_chat_human.py register",
    },
    {
        "key": "robodebt-hearings",
        "name": "Robodebt Royal Commission hearings",
        "holds": "the 44 hearing days' transcripts of the Royal Commission into the Robodebt Scheme (2022-23), a day a "
                 "book: counsel assisting asks, a witness answers, every turn under its speaker's name "
                 "(backend/scripts/make_robodebt_hearings.py)",
        "after_rule": "the modern shelf: a licence admits it; Australian text. Opted in by Justin, 27 November 2026: "
                      "\"do all the no cost stuff\" (the conversation layers for the chat wing)",
        "licence": "CC BY 4.0 (Commonwealth of Australia; the Coat of Arms, logo and third-party content excepted)",
        "access": "local: backend/scripts/make_robodebt_hearings.py (the site's Word files; its robots.txt keeps crawlers "
                  "off the exhibits, which are not fetched)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "robodebt-hearings",
        "unsigned": True,
        "tokens": [2e+06, 3e+06],
        "url": "https://robodebt.royalcommission.gov.au/hearings",
        "how": "PYTHONPATH=backend backend/.venv/bin/python backend/scripts/make_robodebt_hearings.py",
    },
    {
        "key": "safety-open",
        "name": "Open safety sets",
        "holds": "about 54k lessons on when to decline and when not to: CoCoNot (unsafe, unanswerable or out-of-scope asks "
                 "and look-alikes to answer) and WildGuardMix (harmful asks beside harmless ones), both from Tulu 3 "
                 "(ODC-BY); a refusal said as \"I won't\", the helper's tics out, and any that name another model as "
                 "itself, touch sex, nudity or a fetish, or are not English left out (backend/scripts/make_chat_open.py "
                 "--set safety)",
        "after_rule": "the modern shelf: a licence admits it; not Australian text, opted in by Justin, 26 November 2026: "
                      "\"yeah do it\" (CoCoNot and WildGuardMix; WildJailbreak left out)",
        "licence": "ODC-BY (the Tulu 3 mixture's parts), each book carrying its own",
        "access": "local: backend/scripts/make_chat_open.py build --set safety, register --set safety",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "safety-open",
        "unsigned": False,
        "tokens": [1e+07, 1.2e+07],
        "url": "https://huggingface.co/datasets/allenai/tulu-3-sft-mixture",
        "how": "PYTHONPATH=backend backend/.venv/bin/python backend/scripts/make_chat_open.py register --set safety",
    },
    {
        "key": "hermes-function-calling",
        "name": "Hermes function calling v1",
        "holds": "about 11k function-calling conversations with declarations, calls and tool responses, in the <tool_call> dialect",
        "after_rule": "the modern shelf: a licence, not a death year, admits it (the 200m's open corpus, 19 November)",
        "licence": "Apache-2.0",
        "access": "open Hugging Face JSON (38 MB, two files read)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "hermes-function-calling",
        "unsigned": False,
        "tokens": [2e+07, 3e+07],
        "url": "https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1",
        "how": "uv run thorp gather hermes-function-calling --set modern --limit 2",
    },
    {
        "key": "reasoning-traces",
        "name": "Thorp reasoning traces",
        "holds": "short think-call-answer traces in the 200m's five-tool format, written by code and grounded on the "
                 "library (Hansard sittings, Simple English Wikipedia openings, days in Australian history); every js "
                 "result executed in the sandbox (thorp/reasoning)",
        "after_rule": "the modern shelf: our own work, admitted on the licence of what each book quotes",
        "licence": "per book: own work where code made the numbers; CC BY-SA 4.0 where a Wikipedia opening is "
                   "returned; CC BY-NC-ND where a Hansard sentence is quoted (19 November)",
        "access": "local: python -m nothingup.corpus.reasoning build --register",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "reasoning-traces",
        "unsigned": False,
        "url": "",
        "how": "PYTHONPATH=backend backend/.venv/bin/python -m nothingup.corpus.reasoning build --n 3000 --register",
    },
    {
        "key": "wikipedia-simple",
        "name": "Simple English Wikipedia",
        "holds": "286,738 encyclopaedia articles in simple English, 71.5M words: written 2001 to now, "
                 "CC BY-SA 4.0, grouped into about 350 volumes by revision year",
        "after_rule": "the modern shelf: a licence, not a death year, admits it",
        "licence": "CC BY-SA 4.0 (attribution and share-alike)",
        "access": "open Wikimedia dump (360 MB bz2); one download, then local XML",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "wikipedia-simple",
        "unsigned": False,
        "tokens": [90e6, 100e6],
        "books": 286738,
        "url": "https://simple.wikipedia.org/",
        "how": "uv run thorp gather wikipedia-simple --set modern",
    },
    {
        "key": "wikisource",
        "name": "Wikisource (English)",
        "holds": "public-domain Australian texts through Portal:Australia, keyless (MediaWiki API)",
        "after_rule": "the underlying works are public domain; the site's text is CC BY-SA, so the corpus keeps "
                     "its attribution — an open source the intake gate reads like any other",
        "licence": "public domain works; Wikisource text CC BY-SA 4.0",
        "access": "MediaWiki API (en.wikisource.org/w/api.php), no key",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "wikisource",
        "unsigned": False,
        "tokens": None,
        "books": None,
        "url": "https://en.wikisource.org/wiki/Portal:Australia",
        "how": "uv run thorp gather wikisource --limit 20",
    },
    {
        "key": "cultural-icons",
        "name": "Australian cultural icons (ASO / NFSA)",
        "holds": "the country's screen culture: the Australian Screen Online's film and television records and "
                 "synopses, and the National Film and Sound Archive's public catalogue — the films, television, "
                 "music and radio that make the culture, not just the books",
        "after_rule": "the ASO/NFSA terms per item; the public-domain and openly licensed records are the corpus, "
                     "the rest await Justin's admission",
        "licence": "per item (the ASO/NFSA terms); public domain and open licences where stated",
        "access": "the ASO/NFSA records (titles, synopses, credits) and the openly licensed text",
        "status": "admitted",
        "kind": "bulk",
        "adapter": None,
        "unsigned": False,
        "tokens": None,
        "books": None,
        "url": "https://aso.gov.au/",
        "wall": "a new model type on the country's data model: the cultural corpus is a new source, its rights "
                "per item, and its list is the next build",
        "how": "not yet",
    },
    {
        "key": "slnsw",
        "name": "State Library of New South Wales",
        "holds": "Australiana: manuscripts, pictures and out-of-copyright digitised items, searched through a "
                 "Funnelback API",
        "after_rule": "out-of-copyright material is free to use for any purpose with acknowledgement (the "
                     "Library's own copyright statement); the digitised form is images, so a text corpus needs an OCR pass",
        "licence": "out of copyright: free use with acknowledgement (SLNSW copyright statement)",
        "access": "search API (Funnelback) + digitised images; an OCR pass on the pages",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "slnsw",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://www.sl.nsw.gov.au/copyright",
        "wall": "the OCR pass and the adapter are built; the digital-collection search/IIIF route (the public "
                "website Funnelback is not the catalogue) and Justin's admission row are the next step",
        "how": "decision 557 of 24 November admits it: NOTHINGUP_SLNSW_SEARCH=<the collection's JSON search URL> uv run thorp gather slnsw --limit 20",
    },
    {
        "key": "slv",
        "name": "State Library of Victoria",
        "holds": "the copyright-free image pool and digitised collections, delivered as IIIF manifests (books, maps, "
                 "illustrations, advertisements)",
        "after_rule": "works over 70 years after the creator's death and photographs before 1 January 1955 are "
                     "out of copyright; the IIIF route is open, the text needs OCR",
        "licence": "public domain / copyright-free pool (SLV terms)",
        "access": "IIIF presentation API (rosetta.slv.vic.gov.au) + image API; an OCR pass on the pages",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "slv",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://slvlab-prod.coolify.slv.vic.gov.au/resources/using-iiif-to-work-with-the-librarys-digitised-collections",
        "wall": "images need OCR; the IIIF manifests are open, the item discovery needs the catalogue",
        "how": "NOTHINGUP_SLV_SEARCH=<a JSON endpoint or a local file of PIDs> uv run thorp gather slv --limit 5",
    },
    {
        "key": "ratings-ncd",
        "name": "The National Classification Database (classification.gov.au)",
        "holds": "~4.2 million classification decisions with consumer advice since the 1970s — films, games and "
                 "publications, the Board's and the accredited classifiers', across every content family",
        "after_rule": "Australia's own record: the decisions are published by the Department on "
                     "classification.gov.au; each admitted row is one decision's wording (title, classification, "
                     "medium, date, consumer advice)",
        "licence": "© Commonwealth of Australia (published on classification.gov.au)",
        "access": "public listing, paginated 20 a page (the adapter pages politely and resumes)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "ratings_ncd",
        "set": "modern",
        "nation": "AU",
        "url": "https://www.classification.gov.au/",  # 2 December: the one entry that named no address
        "how": "uv run thorp gather ratings-ncd --limit 5000",
    },
    {
        "key": "slq",
        "name": "State Library of Queensland",
        "holds": "35+ open datasets on the Queensland Government Open Data Portal (historical indexes, collection "
                 "metadata, digital content)",
        "after_rule": "open data under the Queensland portal's terms; the datasets are mostly metadata and indexes, "
                     "the full text is in the digitised collections",
        "licence": "open data (Queensland Government Open Data Portal terms, per dataset)",
        "access": "portal API (CKAN) per dataset",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "slq",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://www.slq.qld.gov.au/get-involved/open-data/open-datasets-released-state-library",
        "wall": "the datasets are metadata; a text corpus needs the digitised items and their OCR",
        "how": "uv run thorp gather slq --limit 50 (Picture Queensland, keyless); NOTHINGUP_SLQ_SEARCH=<manifests> uv run thorp gather slq --manifest --limit 5",
    },
    {
        "key": "hansard",
        "name": "Hansard (Commonwealth Parliament)",
        "holds": "the Commonwealth's parliamentary debates since 1901 — politics, the nation's voice, the record of what was argued",
        "after_rule": "the Parliament's website makes Hansard available under CC BY-NC-ND: non-commercial and "
                     "no-derivatives, which a commercial model's training corpus does not meet without permission",
        "licence": "CC BY-NC-ND (Parliament of Australia website terms): non-commercial, no derivatives",
        "access": "aph.gov.au Hansard pages and bulk XML/PDF",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "hansard",
        "unsigned": True,
        "tokens": [1.4e9, 1.6e9],
        "books": 13247,
        "research_only": True,
        "public_record": True,
        "url": "https://www.aph.gov.au/Parliamentary_Business/Hansard",
        "wall": "CC BY-NC-ND: a research-only source (16 November, Justin: \"let's run hansard as a research only"
                " leg\"); it may feed only a non-commercial model family, with attribution and no verbatim"
                " regurgitation. A commercial family needs the Parliament's permission",
        "how": "NOTHINGUP_HANSARD_XML=<the unzipped hansard-xml directory> uv run thorp gather hansard --allow-unsigned"
               " (the harvest is 13,247 XML files, ~6.7 GB; speakers are not authors, so the unsigned branch is explicit)",
    },
    {
        "key": "legislation",
        "name": "legislation.gov.au",
        "holds": "the Commonwealth statute book: Acts and regulations from federation to now",
        "after_rule": "Crown copyright, Commonwealth material under CC BY 4.0; a bulk adapter and the admission row "
                     "are the next step",
        "licence": "Crown copyright, Commonwealth material under CC BY 4.0",
        "access": "the Federal Register's OData v1 API (metadata, titles, in-force status) + the document "
                  "downloads (PDF/Word/HTML) for the text",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "legislation",
        "public_record": True,
        "unsigned": False,
        "tokens": [50e6, 150e6],
        "books": None,
        "url": "https://www.legislation.gov.au/",
        "wall": "a bulk adapter and Justin's admission row are the next step",
        "how": "uv run thorp gather slq --limit 50 (Picture Queensland, keyless); NOTHINGUP_SLQ_SEARCH=<manifests> uv run thorp gather slq --manifest --limit 5",
    },
    {
        "key": "legislation-text",
        "name": "legislation.gov.au (the law's own text)",
        "holds": "the Commonwealth statute book read from each title's latest official Word document, a paragraph a "
                 "line; replaces the `legislation` books, which hold the register page's shell (its CSS and JSON) "
                 "rather than the law (found 26 November 2026)",
        "after_rule": "Crown copyright, Commonwealth material under CC BY 4.0; a public record, as `legislation`",
        "licence": "Crown copyright, Commonwealth material under CC BY 4.0",
        "access": "the Federal Register's OData v1 API: Documents (format Word, type Primary), the latest by start date",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "legislation-text",
        "public_record": True,
        "unsigned": False,
        "tokens": None,
        "books": None,
        "url": "https://www.legislation.gov.au/",
        "how": "uv run thorp gather legislation-text --titles <a file of register ids>",
    },
    {
        "key": "esafety",
        "name": "eSafety Commissioner (esafety.gov.au)",
        "holds": "the Commonwealth online safety regulator's advice: cyberbullying, image-based abuse, adult cyber abuse, "
                 "illegal and restricted content, and guides for parents, educators, young people, seniors and First "
                 "Nations communities; ~1,345 pages, a page a book",
        "after_rule": "CC BY 4.0 by the site's copyright page (27/10/2026), except The eSafety Guide, the 'who we are' "
                      "pages, third-party content, images, video and marks: those are left out (/key-topics/esafety-guide, "
                      "/about-us); opted in by Justin, 26 November 2026: \"The three Australian\"",
        "licence": "CC BY 4.0 (Commonwealth of Australia, eSafety Commissioner)",
        "access": "the site's sitemap, one page every two seconds; robots.txt allows the pages read",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "esafety",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://www.esafety.gov.au/",
        "how": "uv run thorp gather esafety --set modern",
    },
    {
        "key": "childsafety",
        "name": "National Office for Child Safety (childsafety.gov.au)",
        "holds": "the Commonwealth's child-safe guidance: the National Principles for Child Safe Organisations, the "
                 "Commonwealth Child Safe Framework, the National Strategy, and guides for organisations, parents "
                 "and children; a page a book, the Office's own pages only",
        "after_rule": "CC BY 4.0 by the site's copyright page (read 28/11/2026), except the Coat of Arms, the Office's "
                      "logo and third-party content: the institutions' progress reports, translated pages and any page "
                      "adapted or reproduced with permission are left out, and so are the pages about the abuse itself "
                      "(the ship is child-safe: prevention, not harm); robots.txt disallows the PDFs; Justin, 28 "
                      "November 2026, of the Safety wing's \"A child's education and safety\": \"let's get the owed "
                      "material\", then, asked to admit childsafety.gov.au as a source, \"Yes, admit it\" (decision "
                      "575)",
        "licence": "CC BY 4.0 (Commonwealth of Australia, Attorney-General's Department)",
        "access": "the site's sitemap, one page every two seconds; robots.txt allows the pages read",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "childsafety",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://www.childsafety.gov.au/",
        "how": "uv run thorp gather childsafety --set modern --allow-unsigned",
    },
    {
        "key": "royal-commissions",
        "name": "Royal commissions' final reports (Commonwealth of Australia)",
        "holds": "three royal commissions' final reports, a volume a book: Institutional Responses to Child Sexual Abuse "
                 "(2017: preface, volumes 1-4 and 6-17, the criminal justice, redress and working-with-children-checks "
                 "reports), Violence, Abuse, Neglect and Exploitation of People with Disability (2023: executive "
                 "summary and volumes 1-8 and 10-12) and the Robodebt Scheme (2023); the survivors' private-session "
                 "narratives left out",
        "after_rule": "CC BY 4.0 by each commission's copyright page (the Coat of Arms, logos and third-party content "
                      "excepted); opted in by Justin, 26 November 2026: \"can you get get more who she is and safety "
                      "for 7m\"",
        "licence": "CC BY 4.0 (Commonwealth of Australia)",
        "access": "the commissions' sites: PDFs (read with pypdf) and Word files, by backend/scripts/fetch_royal_commissions.py",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "royal-commissions",
        "unsigned": True,
        "tokens": [5.0e6, 1.0e7],
        "books": 41,
        "url": "https://www.childabuseroyalcommission.gov.au/final-report",
        "how": "cd backend && uv run --with pypdf python scripts/fetch_royal_commissions.py; uv run thorp gather royal-commissions --set modern --allow-unsigned",
    },
    {
        "key": "common-pile-ubuntu-irc",
        "name": "Ubuntu IRC (Common Pile)",
        "holds": "Ubuntu's IRC channel logs, a day's log a record, before December 2022; bots, joins and parts out, "
                 "two people and 500 characters a log at least",
        "after_rule": "public domain by Common Pile's record (Ubuntu's IRC logs); opted in by Justin, 8 December 2026: "
                      "\"I need conversation to be at least 10% for Edith B\"",
        "licence": "Public domain",
        "access": "huggingface.co/datasets/common-pile/ubuntu_irc_filtered, by scripts/make/fetch_common_pile_talk.py",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-ubuntu-irc",
        "unsigned": True,
        "tokens": [1.0e9, 1.9e9],
        "books": None,
        "url": "https://huggingface.co/datasets/common-pile/ubuntu_irc_filtered",
        "how": "cd backend && uv run python scripts/make/fetch_common_pile_talk.py; uv run thorp gather common-pile-ubuntu-irc --allow-unsigned",
    },
    {
        "key": "common-pile-stackexchange",
        "name": "Stack Exchange threads (Common Pile)",
        "holds": "Stack Exchange questions with their answers and comments, asked before December 2022, every site "
                 "but the nineteen the Knowledge wing already reads from the 2024 dumps",
        "after_rule": "CC BY-SA (2.5, 3.0 or 4.0 by post date), the licence on each record; opted in by Justin, "
                      "8 December 2026, for Conversation and the 1B",
        "licence": "CC BY-SA",
        "access": "huggingface.co/datasets/common-pile/stackexchange_filtered, by scripts/make/fetch_common_pile_talk.py",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-stackexchange",
        "unsigned": True,
        "tokens": [1.5e10, 2.4e10],
        "books": None,
        "url": "https://huggingface.co/datasets/common-pile/stackexchange_filtered",
        "how": "uv run thorp gather common-pile-stackexchange --allow-unsigned",
    },
    {
        "key": "common-pile-github-threads",
        "name": "GitHub issues and pull requests (Common Pile)",
        "holds": "GitHub issue and pull-request threads with two people or more, opened before December 2022, from "
                 "repositories whose licence Common Pile marks permissive",
        "after_rule": "the repository's own licence, permissive only (Common Pile's `license_type`, from GitHub's API); "
                      "opted in by Justin, 8 December 2026, for Conversation and the 1B",
        "licence": "Permissive, per repository",
        "access": "huggingface.co/datasets/common-pile/github_archive_filtered, by scripts/make/fetch_common_pile_talk.py",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-github-threads",
        "unsigned": True,
        "tokens": [5.0e9, 1.1e10],
        "books": None,
        "url": "https://huggingface.co/datasets/common-pile/github_archive_filtered",
        "how": "uv run thorp gather common-pile-github-threads --allow-unsigned",
    },
    {
        "key": "common-pile-libretexts",
        "name": "LibreTexts open textbooks (Common Pile)",
        "holds": "LibreTexts' open textbook pages (maths, sciences, humanities), English",
        "after_rule": "the record's own open licence (Common Pile admits no NC or ND); opted in by Justin, 9 December 2026, of the open-data projects' sets: \"Yes, fetch those\"",
        "licence": "CC BY / CC BY-SA / CC0 / public domain, per page (GFDL left out)",
        "access": "huggingface.co/datasets/common-pile/libretexts_filtered, by scripts/make/fetch_common_pile_talk.py",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-libretexts",
        "unsigned": True,
        "tokens": [8.0e+07, 1.0e+08],
        "books": None,
        "url": "https://huggingface.co/datasets/common-pile/libretexts_filtered",
        "how": "uv run thorp gather common-pile-libretexts --set modern --allow-unsigned",
    },
    {
        "key": "common-pile-oercommons",
        "name": "OER Commons lessons (Common Pile)",
        "holds": "OER Commons' open lessons and course pages, English",
        "after_rule": "the record's own open licence (Common Pile admits no NC or ND); opted in by Justin, 9 December 2026, of the open-data projects' sets: \"Yes, fetch those\"",
        "licence": "CC BY / CC BY-SA / public domain, per lesson",
        "access": "huggingface.co/datasets/common-pile/oercommons_filtered, by scripts/make/fetch_common_pile_talk.py",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-oercommons",
        "unsigned": True,
        "tokens": [1.0e+07, 1.5e+07],
        "books": None,
        "url": "https://huggingface.co/datasets/common-pile/oercommons_filtered",
        "how": "uv run thorp gather common-pile-oercommons --set modern --allow-unsigned",
    },
    {
        "key": "common-pile-pressbooks",
        "name": "Pressbooks open textbooks (Common Pile)",
        "holds": "Pressbooks' open textbooks, many from Canadian and US colleges, English",
        "after_rule": "the record's own open licence (Common Pile admits no NC or ND); opted in by Justin, 9 December 2026, of the open-data projects' sets: \"Yes, fetch those\"",
        "licence": "CC BY / CC BY-SA / CC0 / public domain, per chapter",
        "access": "huggingface.co/datasets/common-pile/pressbooks_filtered, by scripts/make/fetch_common_pile_talk.py",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-pressbooks",
        "unsigned": True,
        "tokens": [1.2e+08, 1.5e+08],
        "books": None,
        "url": "https://huggingface.co/datasets/common-pile/pressbooks_filtered",
        "how": "uv run thorp gather common-pile-pressbooks --set modern --allow-unsigned",
    },
    {
        "key": "common-pile-doab",
        "name": "Directory of Open Access Books (Common Pile)",
        "holds": "open-access academic books (OAPEN, Open Book Publishers and others), a section a record, English",
        "after_rule": "the record's own open licence (Common Pile admits no NC or ND); opted in by Justin, 9 December 2026, of the open-data projects' sets: \"Yes, fetch those\"",
        "licence": "CC BY (and a few CC BY-SA), per book",
        "access": "huggingface.co/datasets/common-pile/doab_filtered, by scripts/make/fetch_common_pile_talk.py",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-doab",
        "unsigned": True,
        "tokens": [2.5e+09, 3.2e+09],
        "books": None,
        "url": "https://huggingface.co/datasets/common-pile/doab_filtered",
        "how": "uv run thorp gather common-pile-doab --set modern --allow-unsigned",
    },
    {
        "key": "common-pile-youtube",
        "name": "CC BY video transcripts (Common Pile)",
        "holds": "transcripts of CC BY YouTube videos (talks, lectures, interviews, news, how-tos), speech recognition of people's own words; sex, nudity or fetish left out",
        "after_rule": "the record's own open licence (Common Pile admits no NC or ND); opted in by Justin, 9 December 2026, of the open-data projects' sets: \"Yes, fetch those\"",
        "licence": "CC BY 4.0, per video",
        "access": "huggingface.co/datasets/common-pile/youtube_filtered, by scripts/make/fetch_common_pile_talk.py",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-youtube",
        "unsigned": True,
        "tokens": [3.0e+09, 6.0e+09],
        "books": None,
        "url": "https://huggingface.co/datasets/common-pile/youtube_filtered",
        "how": "uv run thorp gather common-pile-youtube --set modern --allow-unsigned",
    },
    {
        "key": "common-pile-code-python",
        "name": "Stack v2 Edu · Python (Common Pile, permissive)",
        "holds": "Python files a classifier scored as teaching code, permissive licences only, not generated or vendored, 100 KB or shorter, HumanEval 13-word overlaps out",
        "after_rule": "the file's own licence, permissive only (Common Pile's license_type); opted in by Justin, 9 December 2026, of the open-data projects' sets: \"Yes, fetch those\"",
        "licence": "Permissive, per file",
        "access": "huggingface.co/datasets/common-pile/stackv2_edu_filtered, by scripts/make/fetch_common_pile_talk.py",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-code-python",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://huggingface.co/datasets/common-pile/stackv2_edu_filtered",
        "how": "uv run thorp gather common-pile-code-python --set modern --allow-unsigned",
    },
    {
        "key": "common-pile-code-javascript",
        "name": "Stack v2 Edu · JavaScript (Common Pile, permissive)",
        "holds": "JavaScript files a classifier scored as teaching code, permissive licences only, not generated or vendored, 100 KB or shorter",
        "after_rule": "the file's own licence, permissive only (Common Pile's license_type); opted in by Justin, 9 December 2026, of the open-data projects' sets: \"Yes, fetch those\"",
        "licence": "Permissive, per file",
        "access": "huggingface.co/datasets/common-pile/stackv2_edu_filtered, by scripts/make/fetch_common_pile_talk.py",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-code-javascript",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://huggingface.co/datasets/common-pile/stackv2_edu_filtered",
        "how": "uv run thorp gather common-pile-code-javascript --set modern --allow-unsigned",
    },
    {
        "key": "common-pile-code-typescript",
        "name": "Stack v2 Edu · TypeScript (Common Pile, permissive)",
        "holds": "TypeScript files a classifier scored as teaching code, permissive licences only, not generated or vendored, 100 KB or shorter",
        "after_rule": "the file's own licence, permissive only (Common Pile's license_type); opted in by Justin, 9 December 2026, of the open-data projects' sets: \"Yes, fetch those\"",
        "licence": "Permissive, per file",
        "access": "huggingface.co/datasets/common-pile/stackv2_edu_filtered, by scripts/make/fetch_common_pile_talk.py",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-code-typescript",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://huggingface.co/datasets/common-pile/stackv2_edu_filtered",
        "how": "uv run thorp gather common-pile-code-typescript --set modern --allow-unsigned",
    },
    {
        "key": "common-pile-code-shell",
        "name": "Stack v2 Edu · Shell (Common Pile, permissive)",
        "holds": "Shell files a classifier scored as teaching code, permissive licences only, not generated or vendored, 100 KB or shorter",
        "after_rule": "the file's own licence, permissive only (Common Pile's license_type); opted in by Justin, 9 December 2026, of the open-data projects' sets: \"Yes, fetch those\"",
        "licence": "Permissive, per file",
        "access": "huggingface.co/datasets/common-pile/stackv2_edu_filtered, by scripts/make/fetch_common_pile_talk.py",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-code-shell",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://huggingface.co/datasets/common-pile/stackv2_edu_filtered",
        "how": "uv run thorp gather common-pile-code-shell --set modern --allow-unsigned",
    },
    {
        "key": "common-pile-code-c",
        "name": "Stack v2 Edu · C (Common Pile, permissive)",
        "holds": "C files a classifier scored as teaching code, permissive licences only, not generated or vendored, 100 KB or shorter",
        "after_rule": "the file's own licence, permissive only (Common Pile's license_type); opted in by Justin, 9 December 2026, of the open-data projects' sets: \"Yes, fetch those\"",
        "licence": "Permissive, per file",
        "access": "huggingface.co/datasets/common-pile/stackv2_edu_filtered, by scripts/make/fetch_common_pile_talk.py",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-code-c",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://huggingface.co/datasets/common-pile/stackv2_edu_filtered",
        "how": "uv run thorp gather common-pile-code-c --set modern --allow-unsigned",
    },
    {
        "key": "common-pile-code-cpp",
        "name": "Stack v2 Edu · C++ (Common Pile, permissive)",
        "holds": "C++ files a classifier scored as teaching code, permissive licences only, not generated or vendored, 100 KB or shorter",
        "after_rule": "the file's own licence, permissive only (Common Pile's license_type); opted in by Justin, 9 December 2026, of the open-data projects' sets: \"Yes, fetch those\"",
        "licence": "Permissive, per file",
        "access": "huggingface.co/datasets/common-pile/stackv2_edu_filtered, by scripts/make/fetch_common_pile_talk.py",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-code-cpp",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://huggingface.co/datasets/common-pile/stackv2_edu_filtered",
        "how": "uv run thorp gather common-pile-code-cpp --set modern --allow-unsigned",
    },
    {
        "key": "common-pile-code-rust",
        "name": "Stack v2 Edu · Rust (Common Pile, permissive)",
        "holds": "Rust files a classifier scored as teaching code, permissive licences only, not generated or vendored, 100 KB or shorter",
        "after_rule": "the file's own licence, permissive only (Common Pile's license_type); opted in by Justin, 9 December 2026, of the open-data projects' sets: \"Yes, fetch those\"",
        "licence": "Permissive, per file",
        "access": "huggingface.co/datasets/common-pile/stackv2_edu_filtered, by scripts/make/fetch_common_pile_talk.py",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-code-rust",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://huggingface.co/datasets/common-pile/stackv2_edu_filtered",
        "how": "uv run thorp gather common-pile-code-rust --set modern --allow-unsigned",
    },
    {
        "key": "common-pile-code-go",
        "name": "Stack v2 Edu · Go (Common Pile, permissive)",
        "holds": "Go files a classifier scored as teaching code, permissive licences only, not generated or vendored, 100 KB or shorter",
        "after_rule": "the file's own licence, permissive only (Common Pile's license_type); opted in by Justin, 9 December 2026, of the open-data projects' sets: \"Yes, fetch those\"",
        "licence": "Permissive, per file",
        "access": "huggingface.co/datasets/common-pile/stackv2_edu_filtered, by scripts/make/fetch_common_pile_talk.py",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-code-go",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://huggingface.co/datasets/common-pile/stackv2_edu_filtered",
        "how": "uv run thorp gather common-pile-code-go --set modern --allow-unsigned",
    },
    {
        "key": "common-pile-code-java",
        "name": "Stack v2 Edu · Java (Common Pile, permissive)",
        "holds": "Java files a classifier scored as teaching code, permissive licences only, not generated or vendored, 100 KB or shorter",
        "after_rule": "the file's own licence, permissive only (Common Pile's license_type); opted in by Justin, 9 December 2026, of the open-data projects' sets: \"Yes, fetch those\"",
        "licence": "Permissive, per file",
        "access": "huggingface.co/datasets/common-pile/stackv2_edu_filtered, by scripts/make/fetch_common_pile_talk.py",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-code-java",
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": "https://huggingface.co/datasets/common-pile/stackv2_edu_filtered",
        "how": "uv run thorp gather common-pile-code-java --set modern --allow-unsigned",
    },
    {
        "key": "govinfo-chrg",
        "name": "US congressional hearings (GovInfo CHRG)",
        "holds": "US House and Senate committee hearings, the spoken turns only: prepared statements, inserted documents and appendices out",
        "after_rule": "Public domain (17 USC 105); opted in by Justin, 8 December 2026: \"build it but also go fetch all the other suggestions\"",
        "licence": "Public domain (17 USC 105)",
        "access": "backend/scripts/fetch_govinfo_chrg.py, then thorp gather govinfo-chrg",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "govinfo-chrg",
        "unsigned": True,
        "tokens": [1.0e+09, 1.5e+09],
        "books": None,
        "url": "https://www.govinfo.gov/app/collection/chrg",
        "how": "cd backend && uv run python scripts/fetch_govinfo_chrg.py; uv run thorp gather govinfo-chrg --set modern --allow-unsigned",
    },
    {
        "key": "fomc",
        "name": "FOMC meeting transcripts (Federal Reserve)",
        "holds": "the Federal Open Market Committee's verbatim meeting transcripts, released after five years",
        "after_rule": "Public domain (Federal Reserve); opted in by Justin, 8 December 2026: \"build it but also go fetch all the other suggestions\"",
        "licence": "Public domain (Federal Reserve)",
        "access": "backend/scripts/fetch_fomc.py, then thorp gather fomc",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "fomc",
        "unsigned": True,
        "tokens": [2.0e+07, 3.5e+07],
        "books": None,
        "url": "https://www.federalreserve.gov/monetarypolicy/fomc_historical.htm",
        "how": "cd backend && uv run python scripts/fetch_fomc.py; uv run thorp gather fomc --set modern --allow-unsigned",
    },
    {
        "key": "scotus-arguments",
        "name": "US Supreme Court oral arguments (supremecourt.gov)",
        "holds": "the Court's own argument transcripts (never Oyez or ConvoKit, which are non-commercial); held out of commercial builds until a legal read",
        "after_rule": "Held: contractor-made, no copyright notice (legal read owed); opted in by Justin, 8 December 2026: \"build it but also go fetch all the other suggestions\"",
        "licence": "Held: contractor-made, no copyright notice (legal read owed)",
        "access": "backend/scripts/fetch_scotus_arguments.py, then thorp gather scotus-arguments",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "scotus-arguments",
        "unsigned": True,
        "tokens": [7.0e+07, 1.0e+08],
        "books": None,
        "url": "https://www.supremecourt.gov/oral_arguments/argument_transcript/",
        "how": "cd backend && uv run python scripts/fetch_scotus_arguments.py; uv run thorp gather scotus-arguments --set modern --allow-unsigned",
    },
    {
        "key": "nasa-oral-history",
        "name": "NASA JSC Oral History Project",
        "holds": "interviews with NASA engineers, flight controllers and astronauts; held out of commercial builds until a legal read",
        "after_rule": "Held: no rights statement (legal read owed); opted in by Justin, 8 December 2026: \"build it but also go fetch all the other suggestions\"",
        "licence": "Held: no rights statement (legal read owed)",
        "access": "backend/scripts/fetch_nasa_oral_history.py, then thorp gather nasa-oral-history",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "nasa-oral-history",
        "unsigned": True,
        "tokens": [1.5e+07, 2.5e+07],
        "books": None,
        "url": "https://historycollection.jsc.nasa.gov/JSCHistoryPortal/history/oral_histories/oral_histories.htm",
        "how": "cd backend && uv run python scripts/fetch_nasa_oral_history.py; uv run thorp gather nasa-oral-history --set modern --allow-unsigned",
    },
    {
        "key": "pm-transcripts",
        "name": "PM Transcripts (Department of the Prime Minister and Cabinet)",
        "holds": "Australian prime ministers' press conferences, interviews and speeches",
        "after_rule": "CC BY 4.0; opted in by Justin, 8 December 2026: \"build it but also go fetch all the other suggestions\"",
        "licence": "CC BY 4.0",
        "access": "backend/scripts/fetch_pm_transcripts.py, then thorp gather pm-transcripts",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "pm-transcripts",
        "unsigned": True,
        "tokens": [4.0e+07, 6.0e+07],
        "books": None,
        "url": "https://pmtranscripts.pmc.gov.au/",
        "how": "cd backend && uv run python scripts/fetch_pm_transcripts.py; uv run thorp gather pm-transcripts --set modern --allow-unsigned",
    },
    {
        "key": "rc-hearings",
        "name": "Royal commissions' hearing transcripts (Commonwealth of Australia)",
        "holds": "hearing transcripts of the Disability and Defence and Veteran Suicide royal commissions (and others whose copyright page says CC BY 4.0); never the Child Sexual Abuse commission",
        "after_rule": "CC BY 4.0; opted in by Justin, 8 December 2026: \"build it but also go fetch all the other suggestions\"",
        "licence": "CC BY 4.0",
        "access": "backend/scripts/fetch_rc_hearings.py, then thorp gather rc-hearings",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "rc-hearings",
        "unsigned": True,
        "tokens": [3.0e+07, 5.0e+07],
        "books": None,
        "url": "https://webarchive.nla.gov.au/",
        "how": "cd backend && uv run python scripts/fetch_rc_hearings.py; uv run thorp gather rc-hearings --set modern --allow-unsigned",
    },
    {
        "key": "uk-committee-evidence",
        "name": "UK select committee oral evidence",
        "holds": "the Commons and Lords select committees' oral evidence transcripts, question and answer; never written evidence",
        "after_rule": "Open Parliament Licence v3.0; opted in by Justin, 8 December 2026: \"build it but also go fetch all the other suggestions\"",
        "licence": "Open Parliament Licence v3.0",
        "access": "backend/scripts/fetch_uk_committee_evidence.py, then thorp gather uk-committee-evidence",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "uk-committee-evidence",
        "unsigned": True,
        "tokens": [3.0e+08, 4.0e+08],
        "books": None,
        "url": "https://committees.parliament.uk/",
        "how": "cd backend && uv run python scripts/fetch_uk_committee_evidence.py; uv run thorp gather uk-committee-evidence --set modern --allow-unsigned",
    },
    {
        "key": "common-pile-uk-hansard",
        "name": "UK Hansard, Commons and Lords (Common Pile)",
        "holds": "Commons and Lords debates; the Welsh Senedd and written answers and statements left out",
        "after_rule": "Open Parliament Licence v3.0; opted in by Justin, 8 December 2026: \"build it but also go fetch all the other suggestions\"",
        "licence": "Open Parliament Licence v3.0",
        "access": "backend/scripts/fetch_common_pile_uk_hansard.py, then thorp gather common-pile-uk-hansard",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "common-pile-uk-hansard",
        "unsigned": True,
        "tokens": [1.8e+09, 2.3e+09],
        "books": None,
        "url": "https://huggingface.co/datasets/common-pile/uk_hansard_filtered",
        "how": "cd backend && uv run python scripts/fetch_common_pile_uk_hansard.py; uv run thorp gather common-pile-uk-hansard --set modern --allow-unsigned",
    },
    {
        "key": "scottish-parliament",
        "name": "Scottish Parliament Official Report",
        "holds": "chamber and committee debates, 1999 on; held out of commercial builds until a legal read",
        "after_rule": "Held: Scottish Parliament Copyright Licence's party-political clause (legal read owed); opted in by Justin, 8 December 2026: \"build it but also go fetch all the other suggestions\"",
        "licence": "Held: Scottish Parliament Copyright Licence's party-political clause (legal read owed)",
        "access": "backend/scripts/fetch_scottish_parliament.py, then thorp gather scottish-parliament",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "scottish-parliament",
        "unsigned": True,
        "tokens": [5.0e+08, 6.5e+08],
        "books": None,
        "url": "https://www.parliament.scot/chamber-and-committees/official-report",
        "how": "cd backend && uv run python scripts/fetch_scottish_parliament.py; uv run thorp gather scottish-parliament --set modern --allow-unsigned",
    },
    {
        "key": "ni-assembly",
        "name": "Northern Ireland Assembly Official Report",
        "holds": "the Assembly's plenary and committee reports",
        "after_rule": "OGL v3.0; opted in by Justin, 8 December 2026: \"build it but also go fetch all the other suggestions\"",
        "licence": "OGL v3.0",
        "access": "backend/scripts/fetch_ni_assembly.py, then thorp gather ni-assembly",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "ni-assembly",
        "unsigned": True,
        "tokens": [1.3e+08, 2.0e+08],
        "books": None,
        "url": "https://www.niassembly.gov.uk/assembly-business/official-report/",
        "how": "cd backend && uv run python scripts/fetch_ni_assembly.py; uv run thorp gather ni-assembly --set modern --allow-unsigned",
    },
    {
        "key": "oireachtas",
        "name": "Houses of the Oireachtas debates",
        "holds": "Dáil, Seanad and committee debates, 1919 on, English only; written answers left out from 1927",
        "after_rule": "Oireachtas (Open Data) PSI Licence, CC BY 4.0; opted in by Justin, 8 December 2026: \"build it but also go fetch all the other suggestions\"",
        "licence": "Oireachtas (Open Data) PSI Licence, CC BY 4.0",
        "access": "backend/scripts/fetch_oireachtas.py, then thorp gather oireachtas",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "oireachtas",
        "unsigned": True,
        "tokens": [1.0e+09, 2.4e+09],
        "books": None,
        "url": "https://www.oireachtas.ie/en/open-data/license/",
        "how": "cd backend && uv run python scripts/fetch_oireachtas.py; uv run thorp gather oireachtas --set modern --allow-unsigned",
    },
    {
        "key": "wikipedia-talk",
        "name": "English Wikipedia talk pages (before 2023)",
        "holds": "talk-page threads with two people or more, from a late-2022 dump; bots and templates out",
        "after_rule": "CC BY-SA 4.0; opted in by Justin, 8 December 2026: \"build it but also go fetch all the other suggestions\"",
        "licence": "CC BY-SA 4.0",
        "access": "backend/scripts/fetch_wikipedia_talk.py, then thorp gather wikipedia-talk",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "wikipedia-talk",
        "unsigned": True,
        "tokens": [5.0e+09, 1.0e+10],
        "books": None,
        "url": "https://dumps.wikimedia.org/",
        "how": "cd backend && uv run python scripts/fetch_wikipedia_talk.py; uv run thorp gather wikipedia-talk --set modern --allow-unsigned",
    },
    {
        "key": "pc-hearings",
        "name": "Productivity Commission public hearing transcripts",
        "holds": "the Commission's inquiry hearings, a day a transcript; the combined all-venue PDFs left out",
        "after_rule": "CC BY 4.0 (Productivity Commission); opted in by Justin, 8 December 2026: \"build it but also go fetch all the other suggestions\"",
        "licence": "CC BY 4.0 (Productivity Commission)",
        "access": "backend/scripts/fetch_pc_hearings.py, then thorp gather pc-hearings",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "pc-hearings",
        "unsigned": True,
        "tokens": [1.0e+07, 2.0e+07],
        "books": None,
        "url": "https://www.pc.gov.au/inquiries-and-research",
        "how": "cd backend && uv run --with pypdf python scripts/fetch_pc_hearings.py; uv run thorp gather pc-hearings --set modern --allow-unsigned",
    },
    {
        "key": "nt-hansard",
        "name": "NT Legislative Assembly Hansard (Territory Stories)",
        "holds": "Parliamentary Record and Debates, a sitting day a record, only records whose rights field says CC BY 4.0",
        "after_rule": "CC BY 4.0 (Legislative Assembly of the Northern Territory); opted in by Justin, 8 December 2026: \"build it but also go fetch all the other suggestions\"",
        "licence": "CC BY 4.0 (Legislative Assembly of the Northern Territory)",
        "access": "backend/scripts/fetch_nt_hansard.py, then thorp gather nt-hansard",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "nt-hansard",
        "unsigned": True,
        "tokens": [1.3e+08, 2.0e+08],
        "books": None,
        "url": "https://territorystories.nt.gov.au/",
        "how": "cd backend && uv run --with pypdf python scripts/fetch_nt_hansard.py; uv run thorp gather nt-hansard --set modern --allow-unsigned",
    },
    {
        "key": "gutenberg-australia",
        "name": "Project Gutenberg Australia",
        "holds": "5,000+ books public domain in Australia, including Orwell, Fitzgerald, Woolf and Miles Franklin; "
                 "Australiana and 20th-century literature",
        "after_rule": "public domain in Australia; the modern set's rights basis admits it",
        "licence": "public domain in Australia (Project Gutenberg Australia terms)",
        "access": "open gutindex_aus.txt and .txt books",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "gutenberg-australia",
        "unsigned": False,
        "tokens": [400e6, 600e6],
        "books": 5000,
        "url": "https://gutenberg.net.au/",
        "how": "uv run thorp gather gutenberg-australia --set modern --limit 300",
    },
    {
        "key": "faded-page",
        "name": "Faded Page (Canada)",
        "holds": "9,217 Canadian public-domain eBooks, Project Gutenberg Canada's active successor; "
                 "Canadiana and 20th-century literature",
        "after_rule": "public domain in Canada; the modern set's rights basis admits it",
        "licence": "public domain in Canada (Faded Page terms)",
        "access": "open allbooks table and .txt downloads",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "faded-page",
        "unsigned": False,
        "tokens": [700e6, 1_000e6],
        "books": 9217,
        "url": "https://www.fadedpage.com/",
        "how": "uv run thorp gather faded-page --set modern --limit 300",
    },
    {
        "key": "arc-corpus",
        "name": "ARC science corpus",
        "holds": "about 14 million grade-school science sentences from the ARC release; "
                 "the direct content behind the ARC-Easy and ARC-Challenge mark",
        "after_rule": "school science, not a period corpus; read by the lab only, on AI2's non-commercial terms "
                      "(kno-arc-corpus is the same text, checked against the tests, for the 70m's Knowledge wing)",
        # corrected 3 December 2026: the ARC questions are CC BY-SA 4.0, but the corpus's own README sets its terms
        "licence": "AI2's own terms: non-commercial research and educational use only, not to be redistributed",
        "access": "open AI2 zip (680 MB), then local text",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "arc-corpus",
        "unsigned": False,
        "tokens": [250e6, 300e6],
        "books": 14000000,
        "url": "https://ai2-public-datasets.s3.amazonaws.com/arc/ARC-V1-Feb2018.zip",
        "how": "uv run thorp gather arc-corpus --set modern --limit 100",
    },
    {
        "key": "chronicling-america",
        "name": "Chronicling America newspapers",
        "holds": "issue-level pages from the Library of Congress, 1940–1963, public domain; the same "
                 "OCR as Common Corpus's US-PD-Newspapers, partitioned by year",
        "after_rule": "public domain; the modern set's rights basis admits it",
        "licence": "public domain (Library of Congress / NDNP)",
        "access": "open Hugging Face parquet, one issue a file (about 130 KB); year in the path",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "chronicling-america",
        "unsigned": False,
        "tokens": [10e9, 20e9],
        "books": 21621,
        "url": "https://huggingface.co/datasets/Tim-Pinecone/LOC-Chronicling-America",
        "how": "uv run thorp gather chronicling-america --set modern --limit 100",
    },
    {
        "key": "wikipedia-en",
        "name": "English Wikipedia",
        "holds": "7.26M encyclopaedia articles, 5.3B words, the 2023 Wikimedia plain-text snapshot, "
                 "CC BY-SA 4.0; grouped into ten-million-character volumes",
        "after_rule": "the modern shelf: a licence, not a death year, admits it",
        "licence": "CC BY-SA 4.0 (attribution and share-alike)",
        "access": "open Hugging Face parquet (20231101.en, 41 files); one shard at a time",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "wikipedia-en",
        "unsigned": False,
        "tokens": [6.5e9, 7.0e9],
        "books": 7264806,
        "url": "https://huggingface.co/datasets/wikimedia/wikipedia",
        "how": "uv run thorp gather wikipedia-en --set modern --limit 100",
    },
    {
        "key": "wikipedia-en-2026",
        "name": "English Wikipedia (1 November 2026)",
        "holds": "every English Wikipedia article as of 1 November 2026, from Wikimedia's own pages-articles dump, "
                 "reduced to plain text and grouped into ten-million-character volumes by last-revision year; "
                 "CC BY-SA 4.0",
        "after_rule": "the modern shelf: a licence, not a death year, admits it",
        "licence": "CC BY-SA 4.0 (attribution and share-alike)",
        "access": "the official dump (enwiki-20261101-pages-articles-multistream.xml.bz2, 27.0 GB, SHA-1 checked), "
                  "downloaded on Justin's \"Official Nov 2026\", 26 November 2026",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "wikipedia-en-2026",
        "unsigned": False,
        "tokens": None,
        "books": None,
        "url": "https://dumps.wikimedia.org/enwiki/20261101/",
        "how": "uv run thorp gather wikipedia-en-2026 --set modern --path <the dump>",
    },
    {
        "key": "us-pd-news",
        "name": "US public-domain newspapers",
        "holds": "21.3M pages from Chronicling America, 1690–1963, 98.7B words, CC0/public domain; "
                 "the 1940–1963 slice is the modern shelf's newspaper prose",
        "after_rule": "public domain; the modern set's rights basis admits it",
        "licence": "public domain (CC0 on the Common Corpus copy)",
        "access": "open Hugging Face parquet (409 GB total); the adapter reads each file's date footer "
                  "and downloads only the 1940–1963 batches",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "us-pd-news",
        "unsigned": False,
        "tokens": [10e9, 20e9],
        "books": 21286585,
        "url": "https://huggingface.co/datasets/PleIAs/US-PD-Newspapers",
        "how": "uv run thorp gather us-pd-news --set modern --limit 100",
    },
    {
        "key": "institutional-books",
        "name": "Institutional Books 1.0 (Harvard)",
        "holds": "983,004 volumes, 242B tokens (all languages); printing dates, two OCR scores",
        "after_rule": "30–50B tokens",
        "licence": "early-access terms: non-commercial; AI training needs contact@institutional.org; no redistribution",
        "access": "gated Hugging Face; set HF_TOKEN after accepting the terms",
        "status": "gated",
        "kind": "bulk",
        "adapter": "institutional-books",
        "wall": "The terms are early-access: non-commercial only, AI training needs an email to "
        "contact@institutional.org first, no redistribution. Accept them on Hugging Face and set "
        "HF_TOKEN; the adapter then reads the parquet under those terms.",
        "unsigned": False,
        "tokens": [30e9, 50e9],
        "books": 983004,
        "url": "https://huggingface.co/datasets/institutional/institutional-books-1.0",
        "how": "uv run thorp gather institutional-books --limit 10 (after the agreement)",
    },
    {
        "key": "hathitrust",
        "name": "HathiTrust public-domain full text",
        "holds": "the largest holding; MARC records with author dates; 4.8M public-domain volumes in 2015",
        "after_rule": "not counted",
        "licence": "non-commercial research; Google scans need an institution's agreement",
        "access": "institutional; no open bulk full text",
        "status": "walled",
        "kind": "walled",
        "adapter": "slq",
        "unsigned": False,
        "url": "https://hathitrust.org/datasets",
        "wall": "Full text is behind a researcher agreement. The public Extracted Features are page-level token "
        "counts, not text, so they cannot train a model. Its scans reach Nothing Up through the Common Pile "
        "pre-1929 set, which is HathiTrust-derived.",
        "how": "use common-pile-pre-1929; write to contact@institutional.org for the gated Institutional set",
    },
    {
        "key": "google-books",
        "name": "Google Books",
        "holds": "the largest commercial scan corpus, mostly in copyright",
        "after_rule": "not counted",
        "licence": "per volume; the API gives metadata and snippets, not full text",
        "access": "no full-text API; the Books API is metadata and search snippets",
        "status": "walled",
        "kind": "walled",
        "adapter": "slq",
        "unsigned": False,
        "url": "https://developers.google.com/books",
        "wall": "There is no lawful bulk full-text download. Google's public-domain scans are what the Common "
        "Pile pre-1929 and Institutional Books sets redistribute under their own terms.",
        "how": "use common-pile-pre-1929 or institutional-books",
    },
    {
        "key": "eebo",
        "name": "EEBO and EEBO-TCP",
        "holds": "125,000+ English works printed 1475–1700, transcribed (TCP) from the Early English Books microfilm; "
                 "the English incunabula (Caxton, de Worde) are mostly here",
        "after_rule": "not counted; the earliest English printing",
        "licence": "EEBO images and TCP texts are licensed by ProQuest and the Text Creation Partnership; "
        "the texts are not open",
        "access": "institutional subscription; the TCP texts are in the Oxford Text Archive under licence",
        "status": "walled",
        "kind": "walled",
        "adapter": "slq",
        "unsigned": False,
        "url": "https://textcreationpartnership.org/tcp-texts/",
        "wall": "No open bulk text. A subscribing institution can export the TCP texts; if Justin has that "
        "access, drop the .txt files in data/texts/eebo/ with a metadata CSV and `thorp gather folder` "
        "puts them through the same gate.",
        "how": "thorp gather folder --path data/texts/eebo --metadata <csv> (only with licensed texts)",
    },
    {
        "key": "americanstories",
        "name": "AmericanStories (Chronicling America newspapers)",
        "holds": "about 20M newspaper pages, 1774–1963; 65.6B tokens, page-level OCR and article boxes",
        "after_rule": "40–55B if S5 admits unsigned work",
        "licence": "CC-BY 4.0",
        "access": "open Hugging Face download (yearly tar.gz; 1900 and 1920 are about 6 GB each)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "americanstories",
        "unsigned": True,
        "tokens": [40e9, 55e9],
        "books": 20000000,
        "url": "https://huggingface.co/datasets/dell-research-harvard/AmericanStories",
        "wall": "Articles are mostly unsigned, so the death rule cannot speak to them. The printing date is "
        "known, which is the proposed 'signed' rule's condition. The adapter exists; a gather needs "
        "`--allow-unsigned` until Justin adopts the rule.",
        "how": "uv run thorp gather americanstories --year 1770 --allow-unsigned",
    },
    {
        "key": "chronicling-america-direct",
        "name": "Chronicling America (direct)",
        "holds": "the same newspaper pages as AmericanStories, by LCCN and issue",
        "after_rule": "not counted separately (it overlaps AmericanStories)",
        "licence": "public domain; the site is now served by loc.gov",
        "access": "the old OCR endpoints redirect to loc.gov behind Cloudflare; no polite bulk fetch",
        "status": "walled",
        "kind": "walled",
        "adapter": "slq",
        "unsigned": True,
        "url": "https://www.loc.gov/collections/chronicling-america/",
        "wall": "The direct OCR API now returns 403 behind Cloudflare. AmericanStories is the same text, "
        "already page- and article-segmented, and is the admitted route.",
        "how": "uv run thorp gather americanstories --year 1770 --allow-unsigned",
    },
    {
        "key": "trove",
        "name": "Trove (Australian newspapers)",
        "holds": "millions of pages from 1803",
        "after_rule": "not counted",
        "licence": "API open; commercial use needs permission; bulk text may need an exemption",
        "access": "API key and a harvester",
        "status": "admitted and the NLA's terms",
        "kind": "walled",
        "adapter": "trove",
        "unsigned": True,
        "research_only": True,
        "public_record": True,
        "tokens": [2e9, 5e9],
        "books": 160000000,
        "url": "https://trove.nla.gov.au/about/create-something/using-the-api/what-is-the-trove-api",
        "wall": "Unsigned work and the NLA's full-text/AI terms are both unresolved: the API terms cover "
                "metadata, not the digitised objects; a 160M-article full-text corpus needs the Library's "
                "written agreement (and a higher review for AI/ML harvesting).",
        "how": "after S5 and the NLA agreement: NOTHINGUP_TROVE_KEY=... NOTHINGUP_TROVE_QUERY='...' uv run thorp gather trove --limit 20 --allow-unsigned",
    },
    {
        "key": "roots",
        "name": "ROOTS (BigScience)",
        "holds": "the 1.6TB composite corpus BigScience gathered and curated for BLOOM: 59 languages (46 natural, "
                 "13 programming), every subset with its provenance and licence on its own card; NeurIPS 2022 "
                 "Datasets and Benchmarks (arXiv 2303.03915)",
        "after_rule": "not an English book corpus: the library's shelves read books, and each ROOTS subset carries "
        "its own terms",
        "licence": "per subset: from public domain and CC BY to research-only, recorded on each card; the corpus is gated",
        "access": "gated Hugging Face datasets under bigscience-data, one repository per subset; accept each "
        "card's terms and set HF_TOKEN",
        "status": "gated",
        "kind": "bulk",
        "adapter": "slq",
        "unsigned": False,
        "url": "https://huggingface.co/bigscience-data",
        "wall": "ROOTS is released subset by subset, each gated on its own card and licence (many research-only), "
        "so there is no one click that admits the whole corpus; and its texts are not the English books the "
        "shelves read. It is catalogued so a multilingual shelf can take it subset by subset under those terms.",
        "how": "not gathered: a future multilingual shelf would read it subset by subset, under each subset's terms",
    },
    {
        "key": "masakhane-mt",
        "name": "Masakhane MT (parallel)",
        "holds": "Masakhane's parallel machine-translation corpus, English\u2194isiXhosa among its languages: the "
                 "community's open baseline for African-language MT, the translation pairs a bilingual ship needs",
        "after_rule": "parallel text, not a period shelf: the Tsotsi class's English\u2013isiXhosa pairs (22 November)",
        "licence": "CC BY 4.0 (the Masakhane MT outputs)",
        "access": "open Hugging Face (masakhane/masakhane-mt) and the masakhane-io GitHub",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "slq",
        "unsigned": False,
        "tokens": None,
        "books": None,
        "url": "https://github.com/masakhane-io/masakhane-mt",
        "wall": "an adapter for the Xhosa pairs is not built yet; the source is catalogued so the bilingual shelf can "
                "take it under CC BY 4.0",
        "how": "uv run thorp gather slq --limit 50 (Picture Queensland, keyless); NOTHINGUP_SLQ_SEARCH=<manifests> uv run thorp gather slq --manifest --limit 5",
    },
    {
        "key": "xhosa-nlp",
        "name": "isiXhosa NLP dataset (silvanosolutions)",
        "holds": "a cleaned, deduplicated isiXhosa corpus of 155,380 sentences: monolingual (Wikipedia isiXhosa, "
                 "MasakhaNews, Glot500) and parallel English\u2194isiXhosa (OPUS-100, Autshumato SA government, XhosaNavy). "
                 "The hard work — collection, cleaning, language verification, deduplication, packaging — is already done",
        "after_rule": "the shelf a bilingual English\u2013isiXhosa ship reads; not a period shelf, a licence admits each record",
        "licence": "per record: CC BY (OPUS-100, Autshumato, MasakhaNews), CC BY-SA (Wikipedia), Apache-2.0 (Glot500); "
                   "the XhosaNavy subset's redistribution licence is pending confirmation",
        "access": "open Hugging Face parquet (about 120 MB); no gate",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "slq",
        "unsigned": False,
        "tokens": None,
        "books": None,
        "url": "https://huggingface.co/datasets/silvanosolutions/xhosa-nlp-dataset",
        "wall": "the aggregate mixes licences, and the XhosaNavy subset (44,442 records, Stellenbosch) is licence-pending: "
                "S5 must decide whether to shelve the confirmed subsets only and leave XhosaNavy out until its licence is "
                "confirmed",
        "how": "uv run thorp gather slq --limit 50 (Picture Queensland, keyless); NOTHINGUP_SLQ_SEARCH=<manifests> uv run thorp gather slq --manifest --limit 5",
    },
    {
        "key": "nchlt-xhosa",
        "name": "NCHLT isiXhosa text corpora",
        "holds": "the South African government's National Centre for Human Language Technology isiXhosa corpus: about "
                 "45,000 POS- and lemma-annotated tokens, quality-checked by linguists",
        "after_rule": "a discovery shelf and a tokeniser sample, not a training recipe (about 45k tokens, annotated)",
        "licence": "CC BY 4.0 (SADiLaR)",
        "access": "SADiLaR repository, handles 20.500.12185/309 (annotated) and 20.500.12185/711 (POS/lemma)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "slq",
        "unsigned": False,
        "tokens": [45000, 75000],
        "books": None,
        "url": "https://repo.sadilar.org/",
        "wall": "a small annotated corpus, not raw prose; useful for evaluation and for a tokeniser sample, not for "
                "pretraining a 50m",
        "how": "uv run thorp gather slq --limit 50 (Picture Queensland, keyless); NOTHINGUP_SLQ_SEARCH=<manifests> uv run thorp gather slq --manifest --limit 5",
    },
]


TOOL_RULE = ("the modern shelf: a licence, not a death year, admits it; read for Tool calling (Justin, 28 November "
             "2026: \"for the tool calling, turn the raw data into text\")")
DEVICES_RULE = ("the modern shelf: a licence, not a death year, admits it; read for The web's workings, the devices "
                "Edith is to run on (Justin, 28 November 2026: \"Also for the web, would be have things like V8 and then "
                "also Android Dev, ios dev, linux and edge devices. Particularly devices Edith would be able to be "
                "deployed on\")")


def _tool_source(key: str, name: str, holds: str, licence: str, url: str, tokens: float, books: int,
                 wall: str = "", rule: str = TOOL_RULE) -> dict:  # fmt: skip
    return {
        "key": key,
        "name": name,
        "holds": holds,
        "after_rule": rule,
        "licence": licence,
        "access": "on the drive: data/sources/tool-corpus (backend/scripts/tool_corpus_fetch.py, its manifest.json "
                  "pins each commit) and data/sources/arxiv-cs-meta (tool_corpus_inventory.py arxiv-harvest)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": key,
        "unsigned": False,
        "tokens": [tokens, tokens],
        "books": books,
        "url": url,
        "wall": wall,
        "how": f"uv run thorp gather {key} --set modern",
    }


# The tool-calling corpus (28 November 2026): the inventory's sources whose `period` is "in"
# (the report tool-corpus-inventory-2026-11-28 in metasystem.s4_reports), one key a licence, as plain text by
# thorp/sources/tool_corpus.py. Tokens are the converted characters at 0.25 a character, as gathered.
SOURCES += [
    _tool_source("tool-whatwg", "WHATWG Living Standards", "24 standards, one a book: HTML, DOM, Fetch, URL, Streams, "
                 "Web IDL, Encoding, Infra and the rest", "CC BY 4.0", "https://spec.whatwg.org/", 1.6e6, 24,
                 "Web Bluetooth and WebUSB are hosted there but published by W3C Community Groups under the "
                 "Community CLA, not CC BY: held; WebNFC is a stub"),
    _tool_source("tool-ecma262", "ECMA-262 (the JavaScript language)", "the ECMAScript 2027 draft as one book",
                 "Ecma International's alternative copyright notice: copy, modify, prepare derivative works",
                 "https://tc39.es/ecma262/", 5.5e5, 1),
    _tool_source("tool-w3c", "W3C technical reports (standards track)", "Recommendations, Candidate "
                 "Recommendations and Drafts on /TR, one a book; Notes, Statements and Registries left out",
                 "W3C Software and Document License (each report's own copyright paragraph)",
                 "https://www.w3.org/TR/", 9.9e6, 381,
                 "335 standards-track reports, most of the older Recommendations, name the W3C Document License, "
                 "which grants no right to derivatives outside software, and 5 name no licence: held for Justin "
                 "with the no-derivatives works (inventory decision 2)"),
    _tool_source("tool-mdn", "MDN Web Docs (en-US)", "every en-US page, in volumes of ~4M characters a section "
                 "(Web/API, JavaScript, CSS, HTML, HTTP, Add-ons, Learn ...); KumaScript macros reduced to their text",
                 "prose CC BY-SA 2.5, code samples CC0", "https://github.com/mdn/content", 1.2e7, 22),
    _tool_source("tool-nodejs", "Node.js API documentation", "doc/api, every module", "MIT",
                 "https://github.com/nodejs/node/tree/main/doc/api", 9.9e5, 1),
    _tool_source("tool-react", "react.dev", "the React docs: learn, reference, blog", "CC BY 4.0",
                 "https://github.com/reactjs/react.dev", 8.8e5, 1),
    _tool_source("tool-v8", "V8 blog, features and docs", "v8.dev's posts, feature explainers and docs, text only",
                 "prose CC BY 3.0, code samples BSD", "https://github.com/v8/v8.dev", 4.5e5, 1),
    _tool_source("tool-typescript", "TypeScript handbook (en)", "the handbook and the documentation pages",
                 "CC BY 4.0", "https://github.com/microsoft/TypeScript-Website", 4.4e5, 1),
    _tool_source("tool-vue", "Vue docs", "the guide and the API reference", "CC BY 4.0, except images (left out)",
                 "https://github.com/vuejs/docs", 2.1e5, 1),
    _tool_source("tool-svelte", "Svelte docs", "documentation/docs", "MIT",
                 "https://github.com/sveltejs/svelte/tree/main/documentation", 1.0e5, 1),
    _tool_source("tool-ui-sdk", "UI SDK (@ui-sdk/core@0.1.0-beta.16)", "the docs (React and the framework-neutral "
                 "pages) and the core and react packages' source, at the frontend's own version", "Apache-2.0",
                 "https://github.com/vercel-labs/ui", 1.3e6, 3,
                 "the Solid, Svelte, Vue and web-components docs repeat the React pages for other frameworks: "
                 "left out, as shadcn/ui's other bases are"),
    _tool_source("tool-shadcn", "shadcn/ui (docs and the new-york-v4 registry)", "the v4 docs and the new-york-v4 "
                 "components, the style frontend/components.json names", "MIT", "https://github.com/shadcn-ui/ui",
                 7.5e5, 2),
    _tool_source("tool-eloquent-js", "Eloquent JavaScript, 4th edition", "Marijn Haverbeke's book, 22 chapters",
                 "CC BY-NC 3.0 (non-commercial; LICENSE-DATA matches), code MIT", "https://eloquentjavascript.net/",
                 1.8e5, 1),
    _tool_source("tool-arxiv-abstracts", "arXiv cs abstracts", "every cs record updated since 2018: volumes by "
                 "year and primary category, and the LLM and agent papers as a series of their own by year",
                 "CC0 1.0 (arXiv's metadata, abstracts included)", "https://arxiv.org/", 3.0e8, 397,
                 "abstracts of papers licensed CC BY-NC-ND are left out (held with the no-derivatives works); "
                 "papers' full text is not read (inventory decisions 2 and 3)"),
]

# The second web docs (28 November 2026; Justin's "Yes" to growing The web's workings with more open documentation),
# fetched by backend/scripts/tool_corpus_fetch.py web-docs and read by thorp/sources/tool_corpus.py; one list,
# lists/tool-web-docs-v2.csv. Tokens are the converted characters at 0.25 a character.
SOURCES += [
    _tool_source("tool-webdev", "web.dev (archived repo)", "web.dev's articles, blog, Learn courses and patterns as "
                 "the GoogleChrome/web.dev repo held them when it was archived (March 2024)",
                 "content CC BY 3.0, code samples Apache-2.0 (the repo's LICENSE)", "https://github.com/GoogleChrome/web.dev",
                 2.8e6, 4, "the site's pages since March 2024 (now CC BY 4.0) are not fetched; a sitemap crawl could add them"),
    _tool_source("tool-chrome-dev", "developer.chrome.com (archived repo)", "Chrome for Developers' docs (extensions, "
                 "DevTools, Privacy Sandbox ...), blog and articles as the archived repo held them (March 2024)",
                 "content CC BY-SA 4.0, code samples Apache-2.0 (the repo's LICENSE)",
                 "https://github.com/GoogleChrome/developer.chrome.com", 3.2e6, 5,
                 "the Native Client HTML reference pages are left out (only Markdown is read)"),
    _tool_source("tool-w3c-notes", "W3C technical reports (Notes, Statements and Registries)", "Group Notes, Draft "
                 "Notes, Statements and Draft Registries on /TR whose own copyright paragraph names the Software and "
                 "Document License, one a book", "W3C Software and Document License (each report's own copyright paragraph)",
                 "https://www.w3.org/TR/", 2.4e6, 209,
                 "303 Notes name the W3C Document License (no derivatives outside software) and 8 name no licence: "
                 "held with the standards-track ones (inventory decision 2)"),
    _tool_source("tool-github-docs", "GitHub Docs", "docs.github.com's articles, rendered as the default (Free, Pro and "
                 "Team) version shows them, by product", "content CC BY 4.0, code MIT", "https://github.com/github/docs",
                 4.4e6, 7, "the REST and GraphQL endpoint references are generated from OpenAPI data the repo's "
                 "content does not hold, so those pages keep only their introductions; landing pages that are a "
                 "title and a list of children are left out"),
    _tool_source("tool-python-docs", "The Python documentation (3.15)", "the tutorial, library and language "
                 "references, HOWTOs, C API and What's New, from Sphinx's plain-text build",
                 "PSF License Version 2 (Python's associated documentation); code also Zero-Clause BSD",
                 "https://docs.python.org/3/", 3.2e6, 5, "the changelog (issue-number lines) and the contents page "
                 "are left out"),
    _tool_source("tool-web-almanac", "The Web Almanac (HTTP Archive)", "every English chapter, 2019-2025, a volume "
                 "a year; figures kept as their captions and descriptions", "Apache-2.0",
                 "https://almanac.httparchive.org/", 1.2e6, 6),
    _tool_source("tool-deno", "Deno docs", "the runtime and Deploy docs, the tutorials and Deno by Example's scripts",
                 "MIT", "https://github.com/denoland/docs", 5.9e5, 6),
    _tool_source("tool-bun", "Bun docs", "docs/: the runtime, bundler, package manager and test runner", "MIT",
                 "https://github.com/oven-sh/bun/tree/main/docs", 1.0e6, 2),
    _tool_source("tool-vite", "Vite docs", "the guide, config and plugin API", "MIT",
                 "https://github.com/vitejs/vite/tree/main/docs", 1.2e5, 1),
    _tool_source("tool-astro", "Astro docs (en)", "the English docs: guides, reference and recipes", "MIT",
                 "https://github.com/withastro/docs", 6.1e5, 1),
]

# The devices Edith is to run on (28 November 2026): the browser (WebGPU and WebAssembly, whose specifications tool-w3c
# already reads), Android (LiteRT), Apple's devices (Swift and Apple's open Core ML Tools and MLX; Apple's developer
# documentation is all rights reserved and refused) and Linux and edge boards. Fetched by
# backend/scripts/tool_corpus_fetch.py devices, read by thorp/sources/tool_corpus.py; one list,
# lists/tool-devices-v1.csv. Tokens are the converted characters at 0.25 a character.
SOURCES += [
    _tool_source("tool-transformers-js", "Transformers.js docs", "the library's docs pages (running models in the "
                 "browser with ONNX Runtime Web, WebGPU and WASM)", "Apache-2.0",
                 "https://github.com/huggingface/transformers.js", 2.4e4, 1, rule=DEVICES_RULE),
    _tool_source("tool-litert", "LiteRT and TensorFlow Lite docs", "LiteRT's own docs and README (google-ai-edge) and "
                 "the TensorFlow Lite guide (tensorflow/lite/g3doc), API reference pages left out", "Apache-2.0",
                 "https://github.com/google-ai-edge/LiteRT", 2.3e5, 2,
                 "ai.google.dev/edge's pages (CC BY 4.0) are not crawled: the two repos hold the docs", DEVICES_RULE),
    _tool_source("tool-android", "Android developer docs (platform fundamentals)", "app fundamentals and architecture, "
                 "the NDK, on-device AI, permissions and privacy, performance and battery, background work; never the "
                 "API reference", "documentation and code Apache-2.0, other content CC BY 2.5 (developer.android.com/"
                 "license)", "https://developer.android.com/", 1.1e6, 7, "the rest of the site (the API reference, "
                 "Compose, Wear, TV, Play) is not fetched", DEVICES_RULE),
    _tool_source("tool-swift", "The Swift Programming Language and swift.org docs", "the Swift book (swift-book, "
                 "TSPL.docc) and swift.org's documentation pages", "Apache-2.0 (the book with the Runtime Library "
                 "Exception)", "https://github.com/swiftlang/swift-book", 4.3e5, 2,
                 "swift.org's blog (_posts, CC BY 4.0) is not fetched", DEVICES_RULE),
    _tool_source("tool-llama-cpp", "llama.cpp docs and the GGUF format", "llama.cpp's docs, its tools' READMEs "
                 "(server, quantize, bench ...) and ggml's docs (the GGUF specification)", "MIT",
                 "https://github.com/ggml-org/llama.cpp", 2.5e5, 2, rule=DEVICES_RULE),
    _tool_source("tool-mlx", "MLX docs", "MLX's guides, examples and C++/Metal extension pages", "MIT",
                 "https://github.com/ml-explore/mlx", 4.7e4, 1,
                 "the API reference pages are autodoc directives filled from the source: left out", DEVICES_RULE),
    _tool_source("tool-coremltools", "Core ML Tools guides", "coremltools' guides: converting PyTorch and TensorFlow "
                 "models, optimisation, quantisation and palettisation, MIL", "BSD-3-Clause",
                 "https://github.com/apple/coremltools", 1.3e5, 1,
                 "Apple's own developer documentation (Core ML, developer.apple.com) is all rights reserved: refused",
                 DEVICES_RULE),
    _tool_source("tool-raspberry-pi", "Raspberry Pi documentation", "the computers, accessories, the OS, "
                 "configuration, the camera software and the microcontrollers", "CC BY-SA 4.0",
                 "https://github.com/raspberrypi/documentation", 4.1e5, 3, rule=DEVICES_RULE),
    _tool_source("tool-ubuntu-desktop", "Ubuntu Desktop documentation", "the Ubuntu Desktop docs (tutorials, how-to, "
                 "reference, explanation)", "CC BY-SA 4.0", "https://github.com/canonical/ubuntu-desktop-documentation",
                 1.0e5, 1, "Ubuntu Server's docs name no licence (their conf.py's licence is an empty TODO): not "
                 "fetched", DEVICES_RULE),
    _tool_source("tool-linux-docs", "The Linux kernel's Documentation/", "the kernel's own docs in English: admin "
                 "guide, process, core API, drivers, filesystems, architectures", "GPL-2.0 (copyleft, allowed for the "
                 "lab; a file's own SPDX line names any other)", "https://www.kernel.org/doc/html/latest/", 6.7e6, 10,
                 "translations, the ABI files, devicetree bindings and Sphinx's own files are left out", DEVICES_RULE),
    _tool_source("tool-man-pages", "The Linux man-pages project (permissive pages)", "sections 1-8 of man-pages, "
                 "rendered by mandoc, only the pages whose own SPDX line is permissive", "per page: MIT, BSD, "
                 "Linux-man-pages-1-para and kin (78 of the 1,558 pages)", "https://www.kernel.org/doc/man-pages/", 1.3e5, 2,
                 "the pages under GPL or Linux-man-pages-copyleft (share-alike) are left out", DEVICES_RULE),
    _tool_source("tool-arch-wiki", "The Arch Wiki (English)", "every English article as the arch-wiki-docs package "
                 "holds it", "GNU FDL 1.3 or later", "https://wiki.archlinux.org/", 5.0e6, 6,
                 "read from Arch's own offline package, not crawled", DEVICES_RULE),
    _tool_source("tool-debian-handbook", "The Debian Administrator's Handbook", "the Debian 11 edition (en-US) from "
                 "the debian-handbook package", "CC BY-SA 3.0 or GPL-2.0+", "https://debian-handbook.info/", 2.9e5, 1,
                 "the salsa repo is behind robots.txt for git; Debian Reference is GPL-2+ only (not CC BY-SA): "
                 "not fetched", DEVICES_RULE),
]

# Set aside (28 November 2026): the fast-moving frameworks, runtimes and build tools, whose docs are out of date
# within a year of a model's training. Their raw downloads stay on the drive (data/sources/tool-corpus); a register
# row already gathered (tool-svelte) stays, harmless while no list names it. Edith is to look them up live instead,
# with an Exa search among her tools (not built). The standards and evergreen references stay admitted.
FAST_MOVING = ("tool-nodejs", "tool-react", "tool-typescript", "tool-vue", "tool-svelte", "tool-shadcn", "tool-deno",
               "tool-bun", "tool-vite", "tool-astro")  # fmt: skip
FAST_MOVING_RULE = (
    "set aside, not read for training (Justin, 28 November 2026: \"Bun, Astro, Deno and Vite and all associated "
    "technology like that whereby new major versions are released almost yearly shouldn't have their docus included "
    "but rather they should be fetched via the exa tool call\")"
)
for _s in SOURCES:
    if _s["key"] in FAST_MOVING:
        _s.update(status="set aside", after_rule=FAST_MOVING_RULE,
                  wall="a framework, runtime or build tool with a new major version almost every year: looked up live "
                       "with an Exa search tool call, not trained in; the raw download is kept on the drive")  # fmt: skip
del _s


def _maths_source(key: str, name: str, holds: str, licence: str, url: str, tokens: float, books: int,
                  wall: str = "") -> dict:  # fmt: skip
    return {
        "key": key,
        "name": name,
        "holds": holds,
        "after_rule": "the modern shelf: a licence, not a death year, admits it; read for the Reasoning wing's maths "
                      "(Justin, 28 November 2026: \"bring the maths up to a world class level, so whatever gets it to "
                      "have the corpus of the top mathematicians of the day\")",
        "licence": licence,
        "access": "on the drive: data/sources/open-maths (git clones at depth 1 and the Zenodo file; "
                  "thorp/sources/open_maths.py SNAPSHOTS pins each)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": key,
        "unsigned": False,
        "tokens": [tokens, tokens],
        "books": books,
        "url": url,
        "wall": wall,
        "how": f"uv run thorp gather {key} --set modern",
    }


# Open mathematics (28 November 2026): formal proofs, ProofWiki and five open textbooks, one key a licence, as plain
# text by thorp/sources/open_maths.py. Tokens are the converted characters at 0.25 a character.
SOURCES += [
    _maths_source("maths-mathlib4", "Lean 4 mathlib", "the Mathlib/ tree, 8,741 Lean files, in volumes of ~4M "
                  "characters", "Apache-2.0", "https://github.com/leanprover-community/mathlib4", 2.4e7, 25),
    _maths_source("maths-proofwiki", "ProofWiki", "19,734 theorems with their proofs, 12,420 definitions and the "
                  "axioms, as NaturalProofs extracted them (2021)", "CC BY-SA 4.0 (NaturalProofs' ProofWiki file; "
                  "ProofWiki's own text CC BY-SA)", "https://zenodo.org/records/4902289", 6.6e6, 7,
                  "NaturalProofs' Trench real-analysis file is CC BY-NC-SA 4.0: held for Justin"),
    _maths_source("maths-stacks", "The Stacks project", "the whole project's LaTeX, chapter by chapter",
                  "GFDL 1.2", "https://github.com/stacks/stacks-project", 6.9e6, 8),
    _maths_source("maths-hott", "Homotopy Type Theory: Univalent Foundations of Mathematics", "the book's LaTeX",
                  "CC BY-SA 3.0", "https://github.com/HoTT/book", 3.7e5, 1),
    _maths_source("maths-judson", "Judson, Abstract Algebra: Theory and Applications", "the book's PreTeXt as text",
                  "GFDL 1.3, no invariant sections", "https://github.com/twjudson/aata", 2.5e5, 1),
    _maths_source("maths-beezer", "Beezer, A First Course in Linear Algebra", "the book's XML as text",
                  "GFDL 1.2, no invariant sections", "https://github.com/rbeezer/fcla", 4.6e5, 1),
    _maths_source("maths-hefferon", "Hefferon, Linear Algebra", "the book's LaTeX with its answers",
                  "CC BY-SA 2.5 or GFDL, at the reader's choice", "https://gitlab.com/jim.hefferon/linear-algebra",
                  7.5e5, 1),
    {**_maths_source("maths-openstax", "OpenStax mathematics", "13 books, one a volume: Prealgebra, Elementary and "
                     "Intermediate Algebra, College Algebra (and its corequisite edition), Algebra and Trigonometry, "
                     "Precalculus, Calculus 1-3, Introductory and Business Statistics, Healthcare Foundations; a "
                     "module shared by two books read once", "CC BY-NC-SA 4.0: non-commercial, share-alike",
                     "https://openstax.org/subjects/math", 3.8e6, 13,
                     "non-commercial: lab use only, never the commercial arm's models"),
     "after_rule": "the modern shelf, on a non-commercial licence: read for the Reasoning wing's maths by the lab only, "
                   "not for the commercial arm (Justin, 28 November 2026, decision 578: \"openstax matchs and arxivs "
                   "are fine\")"},
]

# arXiv's openly licensed mathematics (28 November 2026, decision 578), one key a licence family, by
# thorp/sources/arxiv_maths.py from the e-prints on the drive; ND and arXiv-only papers are never read.
_ARXIV_RULE = ("the modern shelf: each paper's own licence admits it (Justin, 28 November 2026, decision 578: "
               "\"openstax matchs and arxivs are fine\"); primary-maths papers only, never arXiv-only or no-derivatives")
SOURCES += [
    {**_maths_source(k, n, "arXiv papers whose primary category is mathematics and whose own licence is " + lic,
                     lic, "https://arxiv.org/", 0, 0, wall), "after_rule": _ARXIV_RULE,
     "access": "on the drive: data/sources/arxiv-math-meta (OAI-PMH metadata, CC0) and "
               "data/sources/arxiv-math-open/eprints (the e-prints, `python -m thorp.sources.arxiv_maths fetch`)"}
    for k, n, lic, wall in (
        ("maths-arxiv-cc-by", "arXiv mathematics (CC BY)", "CC BY", ""),
        ("maths-arxiv-cc-by-sa", "arXiv mathematics (CC BY-SA)", "CC BY-SA", ""),
        ("maths-arxiv-cc0", "arXiv mathematics (CC0 and public domain)", "CC0 or a public-domain dedication", ""),
        ("maths-arxiv-cc-by-nc-sa", "arXiv mathematics (CC BY-NC-SA)", "CC BY-NC-SA: non-commercial, share-alike",
         "non-commercial: lab use only, never the commercial arm's models"),
    )
]

# arXiv's openly licensed physics and astronomy (12 December 2026; Justin, on the measured sample: "All physics"), one
# key a licence family, by thorp/corpus/sources/arxiv_physics.py; an archive is offered once all its papers are held.
_ARXIV_PHYSICS_RULE = ("the modern shelf: each paper's own licence admits it (the physics and astronomy audit of 11 "
                       "December 2026; Justin, 12 December: \"All physics\"); primary-physics papers only, never "
                       "arXiv-only, no-derivatives or non-commercial")
SOURCES += [
    {**_maths_source(k, n, "arXiv papers whose primary archive is physics or astronomy (astro-ph, cond-mat, gr-qc, "
                     "hep, nucl, nlin, physics, quant-ph) and whose own licence is " + lic, lic, "https://arxiv.org/",
                     0, 0), "after_rule": _ARXIV_PHYSICS_RULE,
     "access": "on the drive: data/sources/arxiv-physics-meta (OAI-PMH metadata, CC0) and "
               "data/sources/arxiv-physics-open/eprints (each paper's TeX alone, "
               "`python -m nothingup.corpus.sources.arxiv_physics fetch`)"}
    for k, n, lic in (
        ("physics-arxiv-cc-by", "arXiv physics (CC BY)", "CC BY"),
        ("physics-arxiv-cc-by-sa", "arXiv physics (CC BY-SA)", "CC BY-SA"),
        ("physics-arxiv-cc0", "arXiv physics (CC0 and public domain)", "CC0 or a public-domain dedication"),
    )
]

# Plain-level knowledge (3 December 2026): school and first-year text for the 70m's Knowledge wing, one key a source
# and licence, as plain text by thorp/sources/plain_knowledge.py from the raw copies in data/sources/knowledge. A
# key whose raw-manifest row is "held" yields no books. Tokens are unknown until counted
# (`python -m nothingup.corpus.sources.plain_knowledge count`).
_KNOWLEDGE_RULE = ("the modern shelf: a licence, not a death year, admits it; read for the Knowledge wing at the "
                   "level the industry knowledge tests ask (the Edith Base B plan Justin handed over on 3 December "
                   "2026, workstream A), every unit checked against those tests' questions before it is packed")


def _knowledge_source(key: str) -> dict:
    from nothingup.corpus.sources import plain_knowledge as pk

    s = pk.SOURCES[key]
    rule = _KNOWLEDGE_RULE
    if s.get("wall"):
        rule += ("; on non-commercial terms, so by the lab only and never for the commercial arm (that plan's "
                 "decision 2, as decision 578 read OpenStax's maths)")
    return {
        "key": key,
        "name": s["name"],
        "holds": s["holds"],
        "after_rule": rule,
        "licence": s["licence"],
        "access": "on the drive: data/sources/knowledge (backend/scripts/knowledge_sources_fetch.py; its "
                  "manifest.json pins each source and says whether it is in or held)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": key,
        "unsigned": False,
        "tokens": [0, 0],
        "books": 0,
        "url": s["url"],
        "wall": s.get("wall", ""),
        "how": f"uv run thorp gather {key} --set modern",
    }


SOURCES += [_knowledge_source(k) for k in ("kno-wikibooks", "kno-wikiversity", "kno-openstax", "kno-openstax-nc",
                                           "kno-stackexchange", "kno-generics", "kno-acara", "kno-arc-corpus")]

# The restraint lessons (3 December 2026): model-written, from sources the house reads, kept by verifier and grader
# (backend/scripts/make/make_70m_restraint_pack.py; thorp/app/restraint_box.py on a hired H100).
SOURCES += [{
    "key": "restraint-taught",
    "name": "Restraint lessons, model-written",
    "holds": "short marked turns: a question an article answers with its answer, a question it does not with a plain "
             "\"I don't know\", and ordinary questions that use an alarming word answered directly; written by Inkling 2 "
             "Mini (Thinking Machines, Apache 2.0) from Simple English Wikipedia and Stack Exchange (CC BY-SA), checked "
             "by the RLVR verifier and graded by Olmo 3.1 32B Instruct (Ai2, Apache 2.0)",
    "after_rule": "the modern shelf: model-written text from licensed sources, by teachers whose licences put no name "
                  "on the ship (Justin, 3 December 2026: \"I dont' want to have to call my models qwen or llama\", then "
                  "\"let's just do it on vast\"); the passport says the text is model-written",
    "licence": "CC BY-SA 4.0 (the sources' licence carries to text drawn from them)",
    "access": "local: the restraint-teacher errand, then backend/scripts/make/make_70m_restraint_pack.py",
    "status": "admitted",
    "kind": "bulk",
    "adapter": "restraint-taught",
    "unsigned": False,
    "tokens": [0, 0],
    "books": 0,
    "url": "",
    "wall": "",
    "how": "PYTHONPATH=backend backend/.venv/bin/python backend/scripts/make/make_70m_restraint_pack.py",
}]

# Land, food, water and energy (28 November 2026): the Knowledge wing's self-sufficiency room for the 300M, open
# public works fetched politely by thorp/sources/land_open.py into data/sources/land/<family>, one key a publisher
# and licence. Tokens are unknown until the fetches finish (`python -m thorp.sources.land_open count`).
_LAND_RULE = ("the modern shelf: a licence, not a death year, admits it; read for the Knowledge wing's room \"Land, "
              "food, water and energy\" (Justin, 28 November 2026: \"start a Land, food, water and energy gather from "
              "those sources\")")


def _land_source(key: str, family: str, name: str, holds: str, licence: str, access: str, url: str,
                 wall: str = "", rule: str = _LAND_RULE) -> dict:  # fmt: skip
    return {
        "key": key,
        "name": name,
        "holds": holds,
        "after_rule": rule,
        "licence": licence,
        "access": access,
        "status": "admitted",
        "kind": "bulk",
        "adapter": key,
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": url,
        "wall": wall,
        "how": f"cd backend && uv run --no-sync --with pypdf python -m nothingup.corpus.sources.land_open fetch {family}; "
               f"uv run thorp gather {key} --set modern --allow-unsigned",
    }


SOURCES += [
    _land_source("land-daff", "daff", "Department of Agriculture, Fisheries and Forestry (ABARES)",
                 "agriculture.gov.au's ABARES reports, insights and research topics and its agriculture and land "
                 "pages, a page a book; PDFs on agriculture.gov.au itself when their own text names CC BY",
                 "CC BY 4.0 (agriculture.gov.au/about/copyright, read 28/11/2026), except the Coat of Arms, logos and "
                 "third-party content",
                 "the site's pages from /abares and /agriculture-land, one request every three seconds; the ABARES "
                 "library's PDFs (daff.ent.sirsidynix.net.au) are disallowed by its robots.txt and not fetched",
                 "https://www.agriculture.gov.au/abares"),
    _land_source("land-ga", "ga", "Geoscience Australia", "ga.gov.au's water (groundwater, surface water), energy "
                 "resources, earth-science disciplines and education pages, a page a book",
                 "CC BY 4.0 (ga.gov.au/copyright, read 28/11/2026), except products with their own statements and "
                 "third-party content", "the site's pages under /scientific-topics/water, /energy, /disciplines and "
                 "/education, one request every three seconds", "https://www.ga.gov.au/scientific-topics"),
    _land_source("land-qld", "qld", "Business Queensland (farms, fishing, forestry, water, energy)",
                 "business.qld.gov.au's farms, fishing and forestry guides and its water and energy pages, a page a "
                 "book", "CC BY 4.0 (the Queensland Government's terms, qld.gov.au/legal/copyright, read 28/11/2026), "
                 "except coats of arms, logos and third-party content", "the site's sitemap, one request every three "
                 "seconds", "https://www.business.qld.gov.au/industries/farms-fishing-forestry"),
    _land_source("land-usda", "usda", "USDA Farmers' Bulletins and Yearbooks of Agriculture",
                 "the National Agricultural Library's scans on the Internet Archive: the Farmers' Bulletins and the "
                 "Yearbooks of Agriculture (1895-1992), an item a book, from its OCR text",
                 "public domain: works of the United States Government (17 U.S.C. 105), before 1930 and after",
                 "archive.org's advanced search of the collections usda-farmersbulletin and "
                 "usda-yearbookofagriculture, then each item's _djvu.txt; one request every three seconds",
                 "https://archive.org/details/usdanationalagriculturallibrary"),
    _land_source("land-fao-by", "fao", "FAO publications (CC BY)", "FAO's English publications whose own licence "
                 "is CC BY (or CC0), from the repository's text layer of each PDF, a publication a book",
                 "each item's own dc.rights.license: CC BY 4.0, CC BY 3.0 IGO",
                 "openknowledge.fao.org's sitemaps, each item's page and its TEXT bitstream; robots.txt's crawl-delay "
                 "of 10 seconds; the search and REST API it disallows are not used", "https://openknowledge.fao.org/"),
    _land_source("land-fao-nc", "fao", "FAO publications (CC BY-NC-SA 3.0 IGO)", "FAO's English publications "
                 "licensed CC BY-NC-SA 3.0 IGO, from the repository's text layer of each PDF, a publication a book",
                 "CC BY-NC-SA 3.0 IGO: non-commercial, share-alike",
                 "openknowledge.fao.org's sitemaps, each item's page and its TEXT bitstream; robots.txt's crawl-delay "
                 "of 10 seconds", "https://openknowledge.fao.org/",
                 "non-commercial: lab use only, never the commercial arm's models",
                 _LAND_RULE + "; non-commercial text is for the lab's models only, never the commercial arm "
                 "(decision 578)"),
]

# Stafford Beer, the VSM and the cybernetists (28 November 2026), read for the Skills wing's Tool calling room, one key
# a licence family, by thorp/sources/cybernetics.py; no-derivatives, arXiv-only and read-only texts are never read.
_CYBER_RULE = ("the modern shelf: each text's own licence admits it, read for Tool calling (Justin, 28 November 2026: "
               "\"tool calling will be heavily influenced by stafford beer's VSM and the cybernetists, so can you give "
               "me a proposal to gather as much content as we can\", then \"gather as much beer and cybernetistics as "
               "possible i'll reach out to the beer estate in a few weeks\")")
_CYBER_NC = "non-commercial: lab use only, never the commercial arm's models"


def _cyber_source(key: str, name: str, holds: str, licence: str, access: str, url: str, wall: str = "") -> dict:
    return {"key": key, "name": name, "holds": holds,
            "after_rule": _CYBER_RULE + ("; non-commercial text is for the lab's models only, never the commercial "
                                         "arm (decision 578)" if wall else ""),
            "licence": licence, "access": access, "status": "admitted", "kind": "bulk", "adapter": key,
            "unsigned": False, "tokens": None, "books": None, "url": url, "wall": wall,
            "how": f"uv run thorp gather {key} --set modern"}  # fmt: skip


_CYBER_ARXIV = ("on the drive: data/sources/arxiv-cs-meta (OAI-PMH metadata, CC0) and data/sources/cybernetics/"
                "arxiv-eprints (`python -m thorp.sources.cybernetics arxiv`, one request every three seconds, 5 GB cap)")
_CYBER_PAPERS = ("OpenAlex's API (CC0 metadata) finds the papers; each one's text from Europe PMC's XML or its own "
                 "open PDF (`uv run --with pypdf python -m thorp.sources.cybernetics papers`), two seconds a host, "
                 "robots.txt obeyed, 5 GB cap; the licence checked against the paper's own words")
SOURCES += [
    *(_cyber_source(k, n, "arXiv papers (2018 on) that name cybernetics, the VSM or requisite variety, then primary "
                    "cs.MA (multi-agent systems), then primary eess.SY/cs.SY (systems and control), whose own licence "
                    "is " + lic, lic, _CYBER_ARXIV, "https://arxiv.org/", wall)
      for k, n, lic, wall in (
          ("cyber-arxiv-cc-by", "arXiv cybernetics, multi-agent and control papers (CC BY)", "CC BY", ""),
          ("cyber-arxiv-cc-by-sa", "arXiv cybernetics, multi-agent and control papers (CC BY-SA)", "CC BY-SA", ""),
          ("cyber-arxiv-cc0", "arXiv cybernetics, multi-agent and control papers (CC0 and public domain)",
           "CC0 or a public-domain dedication", ""),
          ("cyber-arxiv-cc-by-nc-sa", "arXiv cybernetics, multi-agent and control papers (CC BY-NC-SA)",
           "CC BY-NC-SA: non-commercial, share-alike", _CYBER_NC))),
    *(_cyber_source(k, n, "open-access papers on the viable system model, Stafford Beer, Cybersyn, organisational, "
                    "management and second-order cybernetics, requisite variety, Ashby, Pask, von Foerster, "
                    "autopoiesis, soft systems and systems thinking, whose own licence is " + lic, lic, _CYBER_PAPERS,
                    "https://openalex.org/", wall)
      for k, n, lic, wall in (
          ("cyber-papers-cc-by", "Open papers on the VSM and cybernetics (CC BY)", "CC BY", ""),
          ("cyber-papers-cc-by-sa", "Open papers on the VSM and cybernetics (CC BY-SA)", "CC BY-SA", ""),
          ("cyber-papers-cc0", "Open papers on the VSM and cybernetics (CC0 and public domain)",
           "CC0 or public domain", ""),
          ("cyber-papers-cc-by-nc", "Open papers on the VSM and cybernetics (CC BY-NC)", "CC BY-NC: non-commercial",
           _CYBER_NC),
          ("cyber-papers-cc-by-nc-sa", "Open papers on the VSM and cybernetics (CC BY-NC-SA)",
           "CC BY-NC-SA: non-commercial, share-alike", _CYBER_NC))),
    _cyber_source("cyber-ashby-intro", "W. Ross Ashby, An Introduction to Cybernetics (Principia Cybernetica "
                  "electronic edition, 1999)", "the whole book (Chapman & Hall, 1956) as the 1999 electronic edition",
                  "the edition's own title page: \"Copyright (c) 1956, 1999 by The Estate of W. Ross Ashby. Non-profit "
                  "reproduction and distribution of this text for educational and research reasons is permitted "
                  "providing this copyright statement is included\"", "http://pespmc1.vub.ac.be/books/IntroCyb.pdf "
                  "(`uv run --with pypdf python -m thorp.sources.cybernetics editions`)",
                  "http://pespmc1.vub.ac.be/ASHBBOOK.html", _CYBER_NC + "; the notice permits non-profit "
                  "reproduction and distribution and says nothing of derivatives: ask the estate when writing"),
]

# Systems & data languages from Stack-Edu (permissive files only, 6 December 2026)
SOURCES += [
    {
        "key": k,
        "name": f"Stack-Edu · {label}",
        "holds": f"educational {label} from GitHub, scored as teaching code; permissive files only (MIT, Apache, BSD)",
        "after_rule": "permissive files only (Justin, 20 November & 6 December 2026): no-licence files are never fetched",
        "licence": "per file: each file's detected permissive licence, named in its header",
        "access": "file IDs on Hugging Face Hub (HuggingFaceTB/stack-edu); blobs from Software Heritage",
        "status": "admitted",
        "kind": "bulk",
        "adapter": k,
        "unsigned": False,
        "tokens": None,
        "url": "https://huggingface.co/datasets/HuggingFaceTB/stack-edu",
        "how": f"uv run thorp gather {k} --set modern --limit 15",
    }
    for k, label in (
        ("stack-edu-c", "C"),
        ("stack-edu-cpp", "C++"),
        ("stack-edu-rust", "Rust"),
        ("stack-edu-shell", "Shell"),
        ("stack-edu-sql", "SQL"),
    )
]

# Four industry vertical packs (Robotics, Agriculture, Mining, Health) + Core STEM Stack Exchange (6 December 2026)
_VERTICAL_RULE = (
    "the modern shelf: each source's own open licence admits it for the Factory's vertical packs "
    "(Justin, 6 December 2026: Robotics, Agriculture, Mining, Health in parallel); No-Derivatives (ND) and "
    "GPLv3 firmware excluded"
)


def _vertical_catalog_entry(key: str) -> dict:
    from nothingup.corpus.sources import verticals as vert_mod

    s = vert_mod.SOURCES[key]
    wall = s.get("wall", "")
    rule = _VERTICAL_RULE + ("; non-commercial text is for Research builds only, never Commercial" if wall else "")
    return {
        "key": key,
        "name": s["name"],
        "holds": s["holds"],
        "after_rule": rule,
        "licence": s["licence"],
        "access": f"on the drive: data/sources/verticals/{s['vertical']} (backend/scripts/verticals_fetch.py {s['vertical']})",
        "status": "admitted",
        "kind": "bulk",
        "adapter": key,
        "unsigned": True,
        "tokens": None,
        "books": None,
        "url": s["url"],
        "wall": wall,
        "how": f"uv run thorp gather {key} --set modern --allow-unsigned",
    }


SOURCES += [
    _vertical_catalog_entry(k)
    for k in (
        "kno-stackexchange-tech",
        "vert-robotics-ros2-docs",
        "vert-robotics-ros2-interfaces",
        "vert-robotics-px4-docs",
        "vert-robotics-mavlink",
        "vert-robotics-ardupilot-wiki",
        "vert-robotics-sim-rtos",
        "vert-robotics-stackexchange",
        "vert-robotics-arxiv-cc-by",
        "vert-robotics-arxiv-nc",
        "vert-ag-usda-handbooks",
        "vert-ag-apvma",
        "vert-ag-stackexchange",
        "vert-ag-epmc-cc-by",
        "vert-ag-epmc-nc",
        "vert-mining-usgs",
        "vert-mining-usbm-niosh",
        "vert-mining-ga-au",
        "vert-mining-omf",
        "vert-mining-stackexchange",
        "vert-mining-epmc-oa",
        "vert-mining-epmc-nc",
        "vert-health-openfda",
        "vert-health-medlineplus",
        "vert-health-fhir",
        "vert-health-stackexchange",
        "vert-health-epmc-cc-by",
        "vert-health-epmc-nc",
    )
]


# Ai2's Dolma 3 (9 December 2026). Justin: "I don't mind if we use training on model outputs as long as we can
# use it for a commercial base", then "Yes, add them" for the parts that pass that test. The test is the writer's
# licence, source by source: a model-written source passes only when the model that wrote it puts no limit and no
# naming duty on models trained from its outputs (Apache 2.0 here). Dolmino's GPT-4o-mini, GPT-4.1/o4-mini, Gemini,
# GeneralThought (Claude, o3-mini, Gemini answers), Llama Nemotron and WildChat parts fail it and are not catalogued.
# Writers are from the Olmo 3 paper (arXiv 2512.13961, s3.5.2 and s3.6.2) and the rows' own source fields.
_DOLMA3_RULE = (
    "the modern shelf: a licence admits it; Justin, 9 December 2026, on the Dolma 3 sources that pass the "
    "commercial-base test: \"Yes, add them\""
)
SOURCES += [
    {
        "key": "dolma3-mix-150b",
        "name": "Dolma 3 Mix (150B sample)",
        "holds": "Ai2's pre-training mix for Olmo 3, sampled to 150B tokens with the full mix's upsampling. The 5.9T "
        "mix is Common Crawl web pages 76%, olmOCR science PDFs 14%, Stack-Edu code 7%, FineMath 2.6%, arXiv and "
        "Wikipedia about 1% (Olmo 3 paper, Table 4); none of it is model-written",
        "after_rule": _DOLMA3_RULE,
        "licence": "ODC-By 1.0 on the dataset, which Ai2 says is 'intended for research and educational use' (its "
        "guidelines, not licence terms); each page and PDF keeps its own copyright, and Ai2 has withdrawn some "
        "PDFs (text '[REMOVED]': 10 of 37 rows in one Dolmino PDF shard read on 9 December)",
        "access": "open Hugging Face jsonl.zst, one folder per Common Crawl topic",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-mix-150b",
        "unsigned": True,
        "tokens": [1.5e11, 1.5e11],
        "url": "https://huggingface.co/datasets/allenai/dolma3_mix-150B-1025",
        "how": "uv run thorp gather dolma3-mix-150b --set modern --allow-unsigned",
    },
    {
        "key": "dolma3-cranemath",
        "name": "CraneMath (Dolma 3 Dolmino)",
        "holds": "FineMath 4+ maths pages rewritten by Qwen3 into clean worked explanations: 5.62B tokens, 7.24M "
        "documents",
        "after_rule": _DOLMA3_RULE,
        "licence": "ODC-By 1.0 (the dataset); written by Qwen3, Apache 2.0, which puts no limit or naming duty on "
        "models trained from its outputs",
        "access": "open Hugging Face jsonl.zst (data/cranemath, 192 shards)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-cranemath",
        "unsigned": True,
        "tokens": [5.6e9, 5.6e9],
        "url": "https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025",
        "how": "uv run thorp gather dolma3-cranemath --set modern --allow-unsigned",
    },
    {
        "key": "dolma3-megamatt",
        "name": "MegaMatt (Dolma 3 Dolmino)",
        "holds": "maths-bearing Common Crawl pages regenerated by Qwen3, each row keeping the original page and its "
        "crawl path: 1.73B tokens, 3.23M documents. A rewrite keeps the page's claims (the row read on 9 December "
        "was a tidy restatement of a fringe page against relativity)",
        "after_rule": _DOLMA3_RULE,
        "licence": "ODC-By 1.0 (the dataset); written by Qwen3, Apache 2.0",
        "access": "open Hugging Face jsonl.zst (data/megamatt)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-megamatt",
        "unsigned": True,
        "tokens": [1.7e9, 1.7e9],
        "url": "https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025",
        "how": "uv run thorp gather dolma3-megamatt --set modern --allow-unsigned",
    },
    {
        "key": "dolma3-wiki-rcqa",
        "name": "Wiki to RCQA (Dolma 3 Dolmino)",
        "holds": "reading-comprehension questions and answers written by Qwen2.5 32B Instruct over Wikipedia "
        "passages: 3.0B tokens, 16.3M documents in three parts",
        "after_rule": _DOLMA3_RULE,
        "licence": "the passages are Wikipedia's (CC BY-SA 4.0); the questions are Qwen2.5 32B Instruct's, Apache "
        "2.0 (not the 72B, whose licence asks for 'Built with Qwen'); ODC-By 1.0 on the dataset",
        "access": "open Hugging Face jsonl.zst (data/wiki_to_rcqa-part1 to part3)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-wiki-rcqa",
        "unsigned": True,
        "tokens": [3e9, 3e9],
        "url": "https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025",
        "how": "uv run thorp gather dolma3-wiki-rcqa --set modern --allow-unsigned",
    },
    {
        "key": "dolma3-qwq-traces",
        "name": "QwQ reasoning traces (Dolma 3 Dolmino)",
        "holds": "maths reasoning traces by QwQ-32B on OpenMathReasoning's problems (allenai/OpenMathReasoning-QwQ): "
        "1.87B tokens, 401K traces of about 6,000 words each; the same problems as `openmathreasoning`",
        "after_rule": _DOLMA3_RULE,
        "licence": "ODC-By 1.0 (the dataset); written by QwQ-32B, Apache 2.0; the problems are NVIDIA's "
        "OpenMathReasoning (CC BY 4.0)",
        "access": "open Hugging Face jsonl.zst (data/qwq-reasoning-traces, 88 shards)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-qwq-traces",
        "unsigned": True,
        "tokens": [1.87e9, 1.87e9],
        "url": "https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025",
        "how": "uv run thorp gather dolma3-qwq-traces --set modern --allow-unsigned",
    },
    {
        "key": "dolma3-longmino-synth",
        "name": "Longmino synthetic long documents (Dolma 3)",
        "holds": "long science PDFs (32k to 64k tokens) with synthetic tasks written by OLMo 2 Instruct 32B, the two "
        "sets the paper names REX (6.08B tokens) and CWE (1.94B tokens), for long-context extension",
        "after_rule": _DOLMA3_RULE,
        "licence": "ODC-By 1.0 (the dataset); written by OLMo 2 Instruct 32B, Apache 2.0; the PDFs keep their own "
        "copyright",
        "access": "open Hugging Face jsonl.zst (dolma3_longmino_mix-50B-1025)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-longmino-synth",
        "unsigned": True,
        "tokens": [8e9, 8e9],
        "url": "https://huggingface.co/datasets/allenai/dolma3_longmino_mix-50B-1025",
        "how": "uv run thorp gather dolma3-longmino-synth --set modern --allow-unsigned",
    },
]

_DOLMA3_RULE2 = (
    "the modern shelf: a licence admits it; Justin, 9 December 2026, on the second-round Dolma 3 sources that pass "
    "the commercial-base test with a row filter: \"Yes, add them\""
)
SOURCES += [
    {
        "key": "dolma3-nemotron-qa",
        "name": "Nemotron synthetic QA (Dolma 3 Dolmino)",
        "holds": "Common Crawl pages, each followed by question-and-answer pairs written by Mistral NeMo 12B Instruct "
        "(NVIDIA's Nemotron-CC, the 'diverse QA pairs' set): 5.0B tokens, 10.6M documents",
        "after_rule": _DOLMA3_RULE2,
        "licence": "ODC-By 1.0 (the dataset); the QA by Mistral NeMo 12B Instruct, Apache 2.0; the pages fall under "
        "Common Crawl's terms of use and keep their own copyright",
        "access": "open Hugging Face jsonl.zst (data/nemotron-synth-qa)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-nemotron-qa",
        "unsigned": True,
        "tokens": [5e9, 5e9],
        "url": "https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025",
        "how": "uv run thorp gather dolma3-nemotron-qa --set modern --allow-unsigned",
    },
    {
        "key": "dolma3-math-books",
        "name": "Maths and science books, Matrix (Dolma 3 Dolmino)",
        "holds": "Dolmino Math's Matrix book_math (Cosmopedia's auto_math_text: each row is Cosmopedia's 'Write an "
        "educational piece suited for college students' prompt over a forum or web snippet, then Mixtral's completion; "
        "the rows' own Meta_Link says SMolInstruct, which they are not; checked 10 December for decision 604) and book_science (human-written mini-peS2o papers): about "
        "3.7B tokens. Dolmino Math's TinyGSM-MIND, ajibawa, personahub, MetaMath sets and its GSM8K test file are "
        "not read",
        "after_rule": _DOLMA3_RULE2,
        "licence": "ODC-By 1.0 (the dataset); book_math by Mixtral-8x7B-Instruct, Apache 2.0, no naming duty (Cosmopedia, "
        "Apache 2.0); book_science "
        "from peS2o, ODC-By; LibreTexts chemistry rows (mostly non-commercial) left out",
        "access": "open Hugging Face jsonl.zst (data/dolmino-math, the Matrix book files)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-math-books",
        "unsigned": True,
        "tokens": [3.7e9, 3.7e9],
        "url": "https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025",
        "how": "uv run thorp gather dolma3-math-books --set modern --allow-unsigned",
    },
    {
        "key": "dolma3-cranecode",
        "name": "CraneCode, permissive rows (Dolma 3 Dolmino)",
        "holds": "Python from The Stack v2 rewritten by Qwen2.5-Coder-32B-Instruct, only rows whose original code was "
        "permissively licensed (about a fifth to a quarter of the 10B tokens, ~2.5B; the rest is code published "
        "with no licence and is not read)",
        "after_rule": _DOLMA3_RULE2,
        "licence": "per row: the original file's permissive licence (metadata.license_type); the rewrite by "
        "Qwen2.5-Coder-32B-Instruct, Apache 2.0; ODC-By 1.0 on the dataset",
        "access": "open Hugging Face jsonl.zst (data/cranecode, 506 shards)",
        "status": "admitted",
        "kind": "bulk",
        "adapter": "dolma3-cranecode",
        "unsigned": True,
        "tokens": [2e9, 2.8e9],
        "url": "https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025",
        "how": "uv run thorp gather dolma3-cranecode --set modern --allow-unsigned",
    },
]

DOLMA3_KEYS = (
    "dolma3-nemotron-qa",
    "dolma3-math-books",
    "dolma3-cranecode",
    "dolma3-mix-150b",
    "dolma3-cranemath",
    "dolma3-megamatt",
    "dolma3-wiki-rcqa",
    "dolma3-qwq-traces",
    "dolma3-longmino-synth",
)


# Dolma 3's cool-down sets with the 37 industry tests' items taken out, a row at a time (11 December 2026, decision
# 607; sources/dolma3_clean.py). Each copies its parent's entry: same licence, writer and rule, its own adapter.
DOLMA3_C37_PARENTS = ("dolma3-nemotron-qa", "dolma3-cranemath", "dolma3-wiki-rcqa", "dolma3-qwq-traces",
                      "dolma3-math-books", "dolma3-cranecode")  # fmt: skip
for _parent in [s for s in SOURCES if s["key"] in DOLMA3_C37_PARENTS]:
    _key = _parent["key"] + "-c37"
    SOURCES.append({
        **_parent,
        "key": _key,
        "name": _parent["name"] + ", 37 tests out",
        "holds": "The parent's volumes, each row that shares an 8-word run with any of the 37 industry tests' items "
                 "taken out (thorp/eval/industry_runs.py). " + _parent["holds"],
        "after_rule": _parent["after_rule"] + "; Justin, 11 December 2026, on Edith's cool-down: \"Yes, include them\"",
        "access": f"the Library's own copy of {_parent['key']}, re-read and filtered",
        "adapter": _key,
        "how": f"uv run thorp gather {_key} --set modern --allow-unsigned --limit N",
    })  # fmt: skip
DOLMA3_KEYS = DOLMA3_KEYS + tuple(k + "-c37" for k in DOLMA3_C37_PARENTS)

def get(key: str) -> dict:
    for s in SOURCES:
        if s["key"] == key:
            return s
    raise NotFound(f"no source {key!r}; the catalogue: {', '.join(s['key'] for s in SOURCES)}")


def admitted() -> list[dict]:
    return [s for s in SOURCES if s["status"] == "admitted"]


def fetchable() -> list[dict]:
    """The sources the pipeline can fetch now: admitted and with an adapter (or Gutenberg's list fetch)."""
    return [s for s in SOURCES if s["status"] == "admitted" and s.get("adapter")]


def walls() -> list[dict]:
    return [s for s in SOURCES if s["status"] in ("walled", "gated", "awaits S5 (unsigned work)")]
