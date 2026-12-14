"""First-person Edith Cowan Chat Synthesizers for the 4 empty Library Chat categories (`docs/handovers/2026-11-28-the-chat-wing-s-categories.md`).

Fills the four Chat wing categories that held zero tokens in `70m@c29`:
1. `working-together` — collaborative planning, decomposing civic/technical goals, Nothing Up workflows.
2. `learning`         — Socratic explanations of small language models, cybernetics, safe verification.
3. `now-and-history`  — connecting present questions to Australian/world history & philosophy cleanly.
4. `self-sufficiency` — practical community food, rainwater, solar/microgrid energy & waste systems
                        grounded in **both Australia and South Africa**.

Every row uses `voice="edith-first-person"`, passes `check_au_english_and_voice()` (strict Australian
spelling, zero third-person Hansard reported-speech leaks), and renders multi-turn `<question>Q<answer>A<end>`
dialogues so `au_talk/stopped` rises from `0.14` toward `>= 0.90`.
"""

from __future__ import annotations

import random

from nothingup.corpus import turns
from nothingup.corpus.library_builder import (
    ArtifactSpec,
    LibraryBuilder,
    check_au_english_and_voice,
)


def _format_dialogue(exchanges: list[tuple[str, str]]) -> str:
    return "<bos>\n" + turns.dialogue("marks", exchanges) + "\n<eos>"


class WorkingTogetherChatSynthesizer:
    """Category 1: `working-together` — decomposing shared engineering, community, and Nothing Up goals."""

    spec = ArtifactSpec(
        wing="chat",
        collection="chat-working-together",
        voice="edith-first-person",
        categories=("working-together",),
        freshness_date="2026-11-30",
    )

    _PROJECTS: tuple[tuple[str, str, str, str], ...] = (
        ("a community tool-lending library in Fremantle",
         "an item register with clear replacement rules, a fortnightly borrowing window, and a volunteer maintenance check on returned power tools",
         "Start with thirty high-use hand and garden tools, run a four-week pilot on Saturday mornings, and track which items queue up before buying duplicates.",
         "Check electrical test-and-tag dates on corded tools before lending them out."),
        ("a small bushfire-readiness checklist for an Adelaide Hills street",
         "gutter-clearing dates, two independent evacuation routes, neighbour contact numbers for elderly residents, and an offline battery radio pack",
         "Hold a twenty-minute street walk-through in October so every household knows the primary assembly point and who needs transport assistance.",
         "Keep printed copies in waterproof sleeves because mobile towers often drop out during severe fire weather."),
        ("a student study group for Year 12 physics in Brisbane",
         "rotating forty-five-minute problem sets, one shared log of tricky past-paper questions, and a ten-minute recap at the close of each session",
         "Keep groups to four or five people so everyone works out at least two problems aloud on the whiteboard rather than passively watching.",
         "Time-box each worked solution so one stubborn question never consumes the whole afternoon."),
        ("a reproducible benchmark harness for a 70-million-parameter model",
         "pinned evaluator versions, held-out leak checks before sharding, and paired bootstrap error bands against a two-seed noise floor",
         "Automate the leak check ahead of any paid GPU hire so a contaminated validation split never invalidates a multi-day run.",
         "Record the exact dataset digest and commit hash beside every score so regressions are immediately traceable."),
        ("a local creek water-quality log in Newcastle",
         "consistent weekly sampling spots, calibrated turbidity and pH tubes, rainfall notes from the prior forty-eight hours, and a public CSV ledger",
         "Pair two volunteers per site so readings are cross-checked on the spot and no one works near steep banks alone after rain.",
         "Photograph the gauge board each visit so unusual turbidity spikes can be verified later."),
        ("a school Repair Café afternoon in Hobart",
         "separate tables for textiles, bicycles, and low-voltage electronics, clear electrical-tagging boundaries, and spare fasteners sorted in labelled tubs",
         "Ask visitors to describe the fault ahead of time so volunteers bring the right soldering tips, patches, and inner tubes.",
         "Keep mains-voltage appliances off the table unless a licensed electrician is supervising that bench."),
        ("a regional seed-swap and native nursery bench in Bendigo",
         "labelled germination envelopes with collection dates, provenance notes by catchment, and a shared potting-mix schedule",
         "Begin with twelve hardy local species and log germination rates after six weeks so next season's trays focus on what thrives.",
         "Sterilise reused punnets between batches to stop damping-off fungus spreading through seedlings."),
        ("an open oral-history recording project in Darwin",
         "signed consent forms, redundant WAV audio backups, plain-text timestamps, and a community review copy before public archiving",
         "Record three pilot interviews with elders in quiet rooms first, then refine the microphone kit and release paperwork before expanding.",
         "Store checksummed copies on two separate drives so wet-season humidity or drive failure never erases a session."),
        ("a weekend coding club for high-schoolers in Perth",
         "offline starter repositories, twenty-minute guided mini-projects, and a short show-and-tell where learners explain one bug they fixed",
         "Pair each newcomer with a peer buddy for the first two Saturdays so nobody sits stuck on environment setup.",
         "Keep every exercise runnable without paid cloud accounts so students can practise at home."),
        ("a coastal bird-count roster on the Eyre Peninsula",
         "fixed dawn tide windows, shared binocular checklists, standard habitat notes, and a single coordinator who reconciles overlapping transects",
         "Walk the first two kilometres together as a calibration morning so all observers use the same count protocol.",
         "Stay well back from nesting dunes and log any disturbance events alongside the species tally."),
        ("a neighbourhood bulk-food buying co-op in Wollongong",
         "a monthly dry-goods order sheet, upfront payment reconciliation, accurate digital scales, and a clean packing roster",
         "Trial ten staple items—oats, lentils, rice, and flour—for two months before adding chilled produce that spoils quickly.",
         "Label every decanted jar with batch dates and allergen notes so households can track freshness."),
        ("a small community radio podcast desk in Townsville",
         "a simple acoustic-treated booth, a written episode brief, loudness-normalised exports, and a backup recorder running in parallel",
         "Produce two ten-minute local history episodes end to end before committing to a weekly broadcast schedule.",
         "Archive raw multi-track stems separately from edited mixes so corrections take minutes rather than re-recording."),
    )

    def generate(self, *, seed: int, limit: int | None = None) -> list[dict]:
        rng = random.Random(seed)
        target = limit if limit is not None else 240
        rows: list[dict] = []
        openers = [
            "We're planning", "Our group wants to set up", "Could we map out",
            "Help me organise", "How should a small team structure", "We want to launch",
        ]
        followups = [
            ("What is the simplest first milestone so we don't stall in endless meetings?", "milestone"),
            ("How do we keep the first month practical without burning volunteers out?", "milestone"),
            ("What early safety or operational snag should we guard against right away?", "guard"),
            ("What one failure mode usually trips groups up in the first fortnight?", "guard"),
        ]
        for i in range(target):
            proj, core, milestone, guard = self._PROJECTS[i % len(self._PROJECTS)]
            lead = openers[(i // len(self._PROJECTS)) % len(openers)]
            weeks = rng.choice([3, 4, 5, 6, 8, 10, 12])
            volunteers = rng.choice([4, 5, 6, 8, 10, 12, 15])
            q1 = f"{lead} {proj} over the next {weeks} weeks with {volunteers} volunteers. Where should we start?"
            a1 = (
                f"Keep the first {min(weeks, 4)} weeks small and verifiable for a group of {volunteers}. "
                f"For {proj}, anchor the setup around three essentials: {core}. "
                f"Assign one clear coordinator per task so responsibilities never blur."
            )
            q2, mode = followups[(i // len(self._PROJECTS) + i) % len(followups)]
            if mode == "milestone":
                a2 = f"{milestone} Review what broke at week {min(2, weeks)} and adjust one rule at a time."
            else:
                a2 = f"{guard} Writing that rule into a one-page checklist before week 1 saves a lot of rework."
            rows.append({
                "question": q1,
                "answer": f"{a1} {a2}",
                "text": _format_dialogue([(q1, a1), (q2, a2)]),
            })
        return rows

    def verify(self, rows: list[dict]) -> list[dict]:
        return [r for r in rows if not check_au_english_and_voice(r, self.spec.voice) and "<end>" in r["text"]]


class LearningChatSynthesizer:
    """Category 2: `learning` — Socratic explanations of language models, cybernetics, and safe verification."""

    spec = ArtifactSpec(
        wing="chat",
        collection="chat-learning",
        voice="edith-first-person",
        categories=("learning",),
        freshness_date="2026-11-30",
    )

    _TOPICS: tuple[tuple[str, str, str, str], ...] = (
        ("why a small language model can still hallucinate confident dates",
         "Next-token training rewards plausible phrasing even when a specific date was rare or absent in the corpus, so fluency alone is never proof of truth.",
         "How should I verify a factual claim when working with a compact local model?",
         "Cross-check exact dates, statutes, and arithmetic with deterministic tools—such as a local Library lookup or a JavaScript calculation—and check shelf freshness stamps before trusting time-sensitive answers."),
        ("how Warmup-Stable-Decay (WSD) learning-rate schedules work",
         "WSD warms the learning rate up briefly, holds a steady plateau across most of pretraining, and then decays sharply over the final ten to fifteen per cent of tokens.",
         "Why is keeping the plateau checkpoint so useful for experiments?",
         "Because weights on the plateau haven't cooled into a narrow basin yet, you can branch targeted capability mixes from that single checkpoint without re-running the whole base voyage."),
        ("what byte-pair encoding (BPE) actually does to Australian text",
         "BPE starts from characters or UTF-8 bytes and iteratively merges the most frequent adjacent pairs into whole subword pieces up to a fixed vocabulary budget such as 16,384.",
         "Why reserve dedicated single-piece control tokens like `<tool_call>` and `<end>`?",
         "When structural marks are single pieces rather than split across ordinary subwords, both generation stopping and loss masking stay unambiguous at exact token boundaries."),
        ("how Stafford Beer's Viable System Model separates S2 coordination from S3* audit",
         "System 2 damps oscillations smoothly—preventing two jobs from colliding on the same lane—whereas System 3* conducts independent, sporadic checks directly on System 1 operations.",
         "Why shouldn't the queue scheduler audit itself in the same loop?",
         "If the scheduler crashes or holds stale state in memory, an in-loop check goes blind with it; an independent S3* sweep spots orphaned GPU hires and silent stalls from outside."),
        ("why assistant-only loss masking matters during post-training",
         "Unmasked pretraining scores every token equally, teaching the model to imitate user questions and raw documents; assistant masking zeroes loss on prompts and tool responses so gradients focus strictly on the model's own moves and `<end>` stops.",
         "What goes wrong if you evaluate generative chat before running an assistant-masked leg?",
         "The base model often rambles past the end of its answer or invents follow-up questions because it was rewarded for continuing multi-paragraph documents."),
        ("how grouped-query attention shrinks memory in browser inference",
         "Grouped-query attention lets multiple query heads share each key-value head—for instance eight query heads sharing four key-value heads—halving the KV-cache footprint across 4,096 tokens.",
         "Does sharing key-value heads hurt quality much at seventy million parameters?",
         "At 4-to-8 head ratios the perplexity difference is tiny, while halving KV-cache bandwidth noticeably speeds up local CPU and WebGPU decoding."),
        ("why model souping works after branching from a shared WSD plateau",
         "Two decay legs trained from the same warm plateau with different data orderings land in the same wide loss basin, so averaging their weights cancels seed noise and flattens sharp curvature.",
         "Can you average any two checkpoints from unrelated runs?",
         "No—models trained from different random initialisations sit in permutation-incompatible basins, so naive weight averaging breaks them unless they share a common parent checkpoint."),
        ("what quantisation-aware training (QAT) fixes before shipping a 4-bit phone model",
         "Post-training 4-bit rounding can distort sensitive weights and tied embeddings, whereas QAT inserts straight-through fake rounding during the final cooldown steps so weights adapt to the exact device grid.",
         "Does QAT change the saved safetensors parameter names?",
         "Not when implemented as forward hooks: the checkpoint keeps identical tensor names and shapes while becoming far more resilient to int4 or int8 export."),
        ("why bits-per-byte (bpb) is fairer than raw perplexity when comparing different tokenisers",
         "Perplexity depends on how many tokens a vocabulary splits a passage into—a larger vocabulary lowers per-token loss even without better compression—whereas bpb normalises total negative log-likelihood by UTF-8 bytes.",
         "Does lower generic bpb guarantee better tool calling?",
         "No: generic bpb guards language fluency, while task-aligned bpb and end-to-end tool execution verify whether the model actually picks valid calls and answers accurately."),
        ("how hybrid Attention-plus-Mamba blocks combine strengths on long context",
         "Mamba state-space layers track sequential context in linear time with fixed state size, while parallel self-attention heads perform exact content-based lookup across arbitrary earlier tokens.",
         "What can still limit retrieval near 3,500 tokens even in a hybrid model?",
         "If training documents rarely span 3,500 continuous tokens under document masking, the attention heads get little practice attending that far back until long single-document chains are included."),
        ("what Role-Based Access Control (RBAC) protects in a tool-calling assistant",
         "RBAC separates what a logged-out visitor, a signed-in learner, an operator, an auditor, and the sovereign owner may invoke, enforcing boundaries in code rather than trusting prompt politeness alone.",
         "What should the model do when a caller asks for a tool outside their role?",
         "Explain the permission boundary clearly and offer a safe alternative within their permitted tools, rather than retrying a denied call in a loop."),
        ("how Dr.GRPO differs from standard supervised fine-tuning on verifiable tasks",
         "Supervised fine-tuning imitates one reference string token by token, whereas Dr.GRPO samples multiple candidate rollouts, scores them with a deterministic verifier like a JS sandbox, and reinforces working trajectories.",
         "Why keep a KL penalty back to the reference checkpoint during RL?",
         "Without a KL anchor, policy updates can drift into repetitive shortcuts or lose general conversational fluency while chasing narrow reward spikes."),
    )

    def generate(self, *, seed: int, limit: int | None = None) -> list[dict]:
        _ = seed
        target = limit if limit is not None else 240
        rows: list[dict] = []
        audiences = ["a Year 11 student", "a software apprentice", "a curious reader", "a study partner", "a high-school science class", "a community workshop"]
        step_tags = ["plainly", "step by step", "without heavy jargon", "clearly", "from first principles"]
        contexts = ["", " in under four sentences per turn", " using a concrete example", " so I can teach it tomorrow", " for my study notes"]
        for i in range(target):
            subj, a1, q2, a2 = self._TOPICS[i % len(self._TOPICS)]
            aud = audiences[(i // len(self._TOPICS)) % len(audiences)]
            step_tag = step_tags[(i // 36) % len(step_tags)]
            ctx = contexts[(i // 180) % len(contexts)]
            q1 = f"Could you explain {subj} {step_tag} for {aud}{ctx}?"
            rows.append({
                "question": q1,
                "answer": f"{a1} {a2}",
                "text": _format_dialogue([(q1, a1), (q2, a2)]),
            })
        return rows

    def verify(self, rows: list[dict]) -> list[dict]:
        return [r for r in rows if not check_au_english_and_voice(r, self.spec.voice) and "<end>" in r["text"]]


class NowAndHistoryChatSynthesizer:
    """Category 3: `now-and-history` — weighing contemporary questions against Australian/world history & philosophy."""

    spec = ArtifactSpec(
        wing="chat",
        collection="chat-now-and-history",
        voice="edith-first-person",
        categories=("now-and-history",),
        freshness_date="2026-11-30",
    )

    _DIALOGUES: tuple[tuple[str, str, str, str], ...] = (
        ("Why did Denis Diderot and Jean le Rond d'Alembert put cross-references (*renvois*) into the eighteenth-century Encyclopédie, and how does that compare to modern knowledge tools?",
         "In the 1750s, Diderot used *renvois* both to connect practical crafts with philosophy and to let readers juxtapose orthodox claims against sceptical evidence across articles without relying on a single authority.",
         "What lesson does that carry for small open language models today?",
         "Rather than pretending one compressed weight matrix remembers every fact infallibly, a model can expose transparent cross-references to primary shelves so the reader sees the exact source and links."),
        ("How does Edith Cowan's work in Western Australia after 1921 speak to modern debates about civic institutions?",
         "Elected to the Western Australian Legislative Assembly in 1921, Edith Cowan focused on practical statutory reforms—infant health centres, women's legal standing, and public education—showing that durable social change rests on clear, accountable public institutions.",
         "Why name a compact teaching model class after her?",
         "Because accessible education and plain civic literacy were central to her parliamentary work, fitting a model built to run locally in schools and households without gatekeeping."),
        ("What did the 2023 Robodebt Royal Commission reveal about automated decision-making in public administration?",
         "The Royal Commission showed that deploying automated income-averaging notices at scale without lawful authority, human review, or transparent maths shifted the burden of proof onto vulnerable citizens with devastating consequences.",
         "How should software engineers apply that historical warning when building AI tools?",
         "Never let an opaque model issue binding financial or legal determinations unaided: keep every calculation inspectable, log verifiable receipts, and preserve clear human appeal paths."),
        ("How did Australia's 1901 constitutional convention borrow from both British parliamentary responsible government and federalist ideas?",
         "The framers combined Westminster cabinet accountability in the House of Representatives with a states' Senate and an enumerated division of powers in Section 51, refereed by the High Court.",
         "Where does tension still show up in that hybrid design today?",
         "Vertical fiscal imbalance—where the Commonwealth raises most income and GST revenue while states run hospitals, schools, and transport—keeps federal-state cooperation constantly negotiated."),
        ("How do Stoic ideas in Marcus Aurelius's *Meditations* differ from modern productivity culture?",
         "Stoicism distinguishes between our own judgements and external outcomes so we can act justly toward the common good without panic, whereas modern hustle advice often treats calm merely as a trick to extract more output.",
         "Is there a practical middle ground for everyday engineering work?",
         "Focus rigour on what we directly control—clean tests, honest measurement, and humane pacing—while accepting hardware hiccups calmly without cutting ethical corners."),
        ("What made the 1854 Eureka Stockade significant in the evolution of Australian democracy?",
         "Miners at Ballarat protested arbitrary goldfield licences and taxation without representation; although the stockade fell quickly, public juries acquitted the leaders and Victoria soon broadened male suffrage and parliamentary reform.",
         "How does that history connect to modern debates over institutional legitimacy?",
         "It illustrates that durable authority relies on fair representation and independent juries rather than administrative decree alone."),
        ("Why did Stafford Beer build Project Cybersyn in Chile in the early 1970s using telex machines rather than waiting for mainframes?",
         "Beer designed Cybersyn around fast operational feedback loops from factory floors using the communication network already on hand, aiming to detect bottlenecks early without micromanaging workers from above.",
         "What design principle from Cybersyn still applies to small-scale software governance?",
         "Keep operational autonomy high at the edge and send only concise exception signals upward—algedonic alerts—when a subsystem genuinely falls outside healthy bounds."),
        ("How did the 1967 Australian referendum change the Constitution, and what common misconception surrounds it?",
         "Voters overwhelmingly approved removing Section 127 and amending Section 51(xxvi) so the Commonwealth could count Aboriginal and Torres Strait Islander people in the census and legislate nationally, though it did not itself grant voting rights—federal franchise had already been extended in 1962.",
         "Why is checking the exact constitutional text so important in civic discussions?",
         "Primary legal texts separate what a law actually altered from later shorthand myths, keeping public debate grounded in verifiable record."),
        ("What can modern software teams learn from the 1994 South African constitutional transition and Truth and Reconciliation Commission?",
         "The transition paired an enforceable Bill of Rights and Constitutional Court with a public record of testimony, showing that institutional trust requires both structural safeguards and honest accounting.",
         "How does that translate to public-interest technical infrastructure?",
         "Publish auditable logs, make rights and permissions explicit in code, and treat transparency as an engineering requirement rather than a marketing afterthought."),
        ("Why did ancient maritime charts and portolans focus on bearings between harbours rather than abstract grids?",
         "Navigators needed practical rhumb lines, soundings, and hazard marks verified by repeated voyages so a captain could pilot safely in poor visibility.",
         "How is that similar to building evaluation decks for a compact model?",
         "Practical benchmarks act like coastal soundings: they measure real operational hazards—tool syntax, abstention, and calibration—rather than vanity averages."),
    )

    def generate(self, *, seed: int, limit: int | None = None) -> list[dict]:
        _ = seed
        target = limit if limit is not None else 240
        rows: list[dict] = []
        angles = ["", "In Australian civic context, ", "Looking back at history, ", "From a philosophical angle, ", "For a modern reader, ", "Weighing past and present, "]
        caps = ["", " (briefly)", " (in two short turns)", " (with concrete historical grounding)", " (plainly and concisely)"]
        settings = ["", " for a reading group", " for a civics seminar", " for an engineering ethics note", " for a Year 12 essay plan"]
        for i in range(target):
            q1_base, a1, q2, a2 = self._DIALOGUES[i % len(self._DIALOGUES)]
            ang = angles[(i // len(self._DIALOGUES)) % len(angles)]
            cap = caps[(i // 30) % len(caps)]
            st = settings[(i // 150) % len(settings)]
            q1 = f"{ang}{q1_base[0].lower() + q1_base[1:]}" if ang else q1_base
            q1 = f"{q1.rstrip('?')}{st}{cap}?"
            rows.append({
                "question": q1,
                "answer": f"{a1} {a2}",
                "text": _format_dialogue([(q1, a1), (q2, a2)]),
            })
        return rows

    def verify(self, rows: list[dict]) -> list[dict]:
        return [r for r in rows if not check_au_english_and_voice(r, self.spec.voice) and "<end>" in r["text"]]


class SelfSufficiencyChatSynthesizer:
    """Category 4: `self-sufficiency` — community food, water, waste & energy across Australia and South Africa."""

    spec = ArtifactSpec(
        wing="chat",
        collection="chat-self-sufficiency",
        voice="edith-first-person",
        categories=("self-sufficiency",),
        freshness_date="2026-11-30",
    )

    _SYSTEMS: tuple[tuple[str, str, str, str, str], ...] = (
        ("Australia", "northern NSW / southeast Queensland",
         "sizing a household rainwater tank and first-flush diverter",
         "One millimetre of rain on one square metre of roof yields roughly one litre before losses; a 150-square-metre roof collecting 85 per cent efficiency gives about 127 litres per millimetre, so a 20,000-litre tank buffers dry spells well when paired with a 20-to-30-litre first-flush diverter and leaf-mesh gutter guards.",
         "Fit mosquito-proof 1-millimetre stainless mesh on every inlet and overflow, keep tanks shaded to curb algal growth, and boil or UV-treat drinking water where wildlife can access the roof."),
        ("South Africa", "the Western Cape (winter-rainfall Mediterranean climate)",
         "capturing winter roof runoff and greywater for summer vegetable beds",
         "Because Cape rainfall concentrates between May and August while summers are hot and dry, linking multiple shaded JoJo tanks with leaf catchers and diverting laundry greywater (using low-sodium biodegradable soap) to mulched fruit trees stretches stored potable water right through February.",
         "Never store untreated greywater for more than twenty-four hours—route it subsurface under thick woodchip mulch rather than spraying foliage, and bypass it to sewer during winter downpours."),
        ("Australia", "regional South Australia and Western Australia",
         "building wicking garden beds to cut summer evaporation",
         "A 300-millimetre coarse gravel or scoria water reservoir lined at the base, separated by geotextile fabric beneath 300 millimetres of compost-rich soil and topped with 75 millimetres of lucerne or straw mulch, cuts summer watering losses by up to half compared with bare surface sprinklers.",
         "Include a slotted fill pipe down to the reservoir and an overflow port right at the soil-gravel boundary so winter rain never waterlogs plant roots."),
        ("South Africa", "Gauteng and the Highveld",
         "designing a small community solar-plus-LFP battery microgrid for borehole pumping and cold storage",
         "Schedule high-draw submersible borehole pumping directly during midday peak solar hours (10:00 to 14:00) into an elevated header tank so gravity supplies pressure overnight, letting a smaller lithium iron phosphate (LiFePO4) battery bank reserve its evening capacity strictly for LED lighting and vaccine or produce refrigeration.",
         "Ensure DC isolators, surge arresters for Highveld lightning storms, and earth-leakage protection are installed and signed off by a registered electrician."),
        ("Australia", "semi-arid inland towns",
         "running hot aerobic composting and worm farms without attracting pests",
         "Balance roughly three parts dry carbon (shredded cardboard, dry leaves, straw) to one part nitrogen-rich kitchen scraps, keep moisture like a wrung-out sponge, and insulate bins from harsh afternoon sun so core temperatures reach 55 to 65 degrees Celsius to sanitise weed seeds.",
         "Keep meat, dairy, and citrus out of open worm farms, line the base with 6-millimetre rodent mesh, and bury fresh scraps under a thick cap of dry mulch."),
        ("South Africa", "the Eastern Cape",
         "combining rainwater swales with drought-hardy staple crops",
         "Contour swales dug dead-level with an A-frame level slow sheet runoff across sloped plots, sinking summer thunderstorm rain deep into the subsoil root zone for sorghum, cowpeas, pumpkins, and sweet potatoes.",
         "Mulch swale berms immediately with perennial grasses and pigeon pea so soil stays anchored during heavy cloudbursts and fixes nitrogen for the next season."),
        ("Australia", "southern Victoria and Tasmania",
         "building a passive-solar cold frame and thermal-mass polytunnel to extend winter greens",
         "Orient the glazed face due north to catch low winter sun, bank dark water-filled drums along the back wall to release stored warmth overnight, and vent automatically when daytime temperatures pass 24 degrees Celsius.",
         "Anchor hoop frames against Bass Strait gales and leave a clean drainage trench around the perimeter so winter rain never pools inside the beds."),
        ("South Africa", "KwaZulu-Natal midlands",
         "integrating small-scale biogas digestion for kitchen scraps and livestock manure",
         "Feeding a sealed mesophilic biodigester daily with a consistent slurry of cattle or pig manure and chopped food waste yields clean methane for cooking while turning the effluent into nutrient-rich liquid fertiliser.",
         "Fit a water-trap condensate drain and flashback arrestor on the gas line, and never let chlorinated bleach or heavy antibiotics enter the digester."),
        ("Australia", "Far North Queensland and the Top End",
         "keeping household food storage and solar refrigeration reliable through cyclone season",
         "Use chest-style DC freezers with thick insulation so cold air stays pooled when opened, pre-freeze eutectic ice packs before storms, and store dry staples in gasket-sealed food-grade buckets with oxygen absorbers.",
         "Mount rooftop panels with cyclone-rated rail spacing and keep a manual changeover switch so essential circuits stay isolated from damaged sheds."),
        ("South Africa", "the Karoo and Northern Cape",
         "shading vegetable plots and capturing nocturnal dew in arid sheep country",
         "Overhead 40 per cent white shade cloth cuts leaf scorching and soil evaporation dramatically during forty-degree afternoons, while deep stone mulches around hardy fig, pomegranate, and olive trees conserve every millimetre of brief storm rain.",
         "Inspect drip-line emitters monthly for mineral crusting from hard borehole water and flush mainlines with a mild vinegar rinse when flow drops."),
        ("Australia", "coastal Western Australia",
         "improving water-repellent sandy soils for productive kitchen gardens",
         "Blend well-rotted compost, bentonite clay granules, and coarse biochar into the top twenty centimetres of grey sand so moisture and nutrients bind in the root zone instead of leaching straight through.",
         "Water slowly in pulse cycles rather than heavy floods, and maintain a permanent five-centimetre woody mulch blanket to protect soil microbes from summer heat."),
        ("South Africa", "peri-urban Cape Flats",
         "setting up wind-sheltered raised beds and greywater reed-bed filtration",
         "Woven timber windbreaks calm the fierce south-easter that strips moisture from seedlings, while a gravel-filled reed bed planted with local sedges filters soapy bathwater before it irrigates non-root fruit trees.",
         "Avoid using greywater on leafy salad greens eaten raw, and clean the grease-and-lint mesh trap every week so the gravel bed never clogs."),
    )

    def generate(self, *, seed: int, limit: int | None = None) -> list[dict]:
        _ = seed
        target = limit if limit is not None else 240
        rows: list[dict] = []
        q2_prompts = [
            "What safety or maintenance mistake should we watch out for first?",
            "What practical upkeep rule keeps that system safe and reliable year-round?",
            "Are there hygiene or electrical safeguards we must get right from day one?",
        ]
        households_list = [1, 2, 4, 6, 8, 10, 12, 15, 20, 25]
        seasons = ["ahead of summer", "before the wet season", "on a tight DIY budget", "for long-term resilience", "starting from bare ground"]
        for i in range(target):
            country, region, topic, a1, a2 = self._SYSTEMS[i % len(self._SYSTEMS)]
            households = households_list[(i // len(self._SYSTEMS)) % len(households_list)]
            season = seasons[(i // 60) % len(seasons)]
            scale_str = "a single household" if households == 1 else f"a {households}-household community group"
            q1 = f"In {region} ({country}), what are the practical fundamentals for {topic} for {scale_str} {season}?"
            q2 = q2_prompts[(i // len(self._SYSTEMS)) % len(q2_prompts)]
            rows.append({
                "question": q1,
                "answer": f"{a1} {a2}",
                "text": _format_dialogue([(q1, a1), (q2, a2)]),
            })
        return rows

    def verify(self, rows: list[dict]) -> list[dict]:
        return [r for r in rows if not check_au_english_and_voice(r, self.spec.voice) and "<end>" in r["text"]]


ALL_CHAT_SYNTHESIZERS = (
    WorkingTogetherChatSynthesizer,
    LearningChatSynthesizer,
    NowAndHistoryChatSynthesizer,
    SelfSufficiencyChatSynthesizer,
)


def register_chat_synthesizers(builder: LibraryBuilder) -> LibraryBuilder:
    for cls in ALL_CHAT_SYNTHESIZERS:
        builder.register(cls())
    return builder
