# Prior art: simulation games, ALife research systems and their visualization

Engineer 3 research for GODSEED (`docs/game/`), written 2026-12-05/06 as part of brief §2 step 2. Two parts: **Part A (§1–12)** covers simulation, god and ALife games plus explorable explanations; **Part B (§13–30)** covers digital-evolution and MARL research systems, open-endedness and phylogeny tooling, and two rendering/ABM-tooling exemplars. Each entry follows the same template — what it is, its relevant mechanics or visualization, what to borrow, what to avoid, and the URLs actually opened — and each part ends with a synthesis that this file's final section merges into one adoption checklist.

No measured numbers appear here: every figure is cited from a page opened while writing, and anything that could not be opened is marked `[unverified: reason]`. Measured performance numbers live in [architecture_comparison.md](architecture_comparison.md); acceptance thresholds in [implementation_plan.md](implementation_plan.md).

Reading conventions: **L1** = directly observed event (a `SimulationEvent`/`BirthEvent` row or snapshot state); **L2** = statistically detected pattern (exceeds a calibrated null); **L3** = experimentally validated discovery (ablation or fork with replicate worlds, world/run as the experimental unit); **L4** = speculative interpretation. These are the four evidence levels the client must never blur (brief §3, §13).

## Part A: simulation, god, and ALife games

Part A of `docs/game/prior_art.md` (GODSEED Engineer 3): what GODSEED's client, server and analytics should take from simulation/god games, ALife toys and explorable explanations, and what they must not. Claims cite pages opened while writing (2026-12-05/06). No measured numbers appear here; every figure is cited.

Yardstick:

- **Environment-only control.** The player edits terrain, resources, climate, barriers and hazards and manages checkpoints/forks; agents are never instructed, rewarded or edited. Interventions are backend-validated `WorldIntervention` rows (`scheduled_tick`, `intervention_type`, `region`, `parameters`).
- **Four evidence levels.** L1 directly observed event (a `SimulationEvent`/`BirthEvent` row), L2 statistically detected pattern (e.g. exceeds a permutation null), L3 experimentally validated discovery (ablation or fork with replicate worlds; the world/run is the experimental unit), L4 speculative interpretation. No claim of invented language, technology or institution without evidence.
- **Contracts v0.1.0.** Observations carry no agent_id, lineage or group id; `BirthEvent` (`parent_id`, `offspring_id`, reused `offspring_slot`) gives exact genealogy; `WorldSnapshot` gives `terrain[H][W]`, `resources[H][W][R]`, agent positions and visual states; `data_label` is `REAL|SYNTHETIC`.
- **CPU-only, 4 vCPU / 16 GB, local-first.** Browser frame rates on these machines are software-rendered.

---

## 1. WorldBox – God Simulator

**What it is.** Maxim Karpenko's pixel-art god sandbox (PC, mobile; site lists version 0.51.4). Its Steam page calls it "a petri dish for your fantasy civilizations", where you "watch civilizations grow, form kingdoms, colonize new lands".

**Relevant mechanics/UI.**
- **Powers.** The community wiki counts "roughly 374" powers in 8 tabs (Main, Unit, World Shaping, Noosphere and Life, Animals/Creatures/Monsters, Nature and Disasters, Destruction and Chaos, Other; cited). World Shaping is pure terrain editing: ocean depths, soils, hills and mountains, walls, raise/lower shovel, and tools that remove trees, biomes or resources.
- **Time controls.** The Main tab has Pause/Resume, plus an "Hourglass" that changes time flow with the caveat "Increased time can work in unpredictable ways!". It also has world statistics, an "Eye of Insight" (reveals creatures with undiscovered traits), a "World History" log ("Major events from your world are logged here"), save/restore of worlds, and Achievements.
- **Map layers.** Paired list views and map layers for Kingdoms, Alliances, Clans, Religions, Cultures, Languages, Families, Subspecies and Armies; toggles for names per layer, task/happiness icons, favourited units, "Money Flow" (animated coins on trades and taxation) and hover tooltips.
- **World Laws.** Global rule toggles grouped by domain, each with a flavour line and a mechanical line ("Fast Trees Growth: Trees spread five times faster").
- **Direct social manipulation powers.** "Spite: Make everyone despise this kingdom", "Friendship: Force kingdom to make peace", "Discord: … forcing a kingdom to sever ties with an alliance", "Inspiration" (turns a village into its own kingdom).
- **Culture levels up on "knowledge gain" points** (wiki page flagged outdated vs 0.50).

**Borrow.**
- **Layer system.** Layer list + zones for the selected layer + names on map + hover tooltip, each layer paired with a browsable list. Fits GODSEED's lineage, candidate-community and communication-range overlays.
- **Favourites/watchlist.** Pin agents or lineages and get an icon and a feed filter. This maps to a client-side Zustand watchlist keyed by persistent `agent_id`.
- **Flow animation from logged events.** Draw transfer arcs only from logged `give` events, as WorldBox's "Money Flow" does for trades, never as ambient decoration.
- **Two-line rule descriptions.** GODSEED intervention tooltips keep the mechanical line verbatim from the backend's intervention schema (parameters, units, region semantics).

**Avoid.**
- **Social-manipulation powers.** Spite, Friendship, Discord and Inspiration directly set agent relations. Any GODSEED equivalent would violate environment-only control and contaminate every downstream social analysis.
- **Speed that is not semantics-free** (the Hourglass warning suggests acceleration alters outcomes). GODSEED speed changes only render/stream cadence; 1x and 100x give identical results for the same seed.
- **Built-in institutions.** Kingdoms, religions, cultures and languages are designer-defined containers. GODSEED has no such ontology; "candidate community" is an analytics output with method and evidence level.
- **Scripted achievements and toggleable "Ages"/eras.**

**URLs opened.** https://www.superworldbox.com/ · https://store.steampowered.com/app/1206560/WorldBox__God_Simulator/ · https://the-official-worldbox-wiki.fandom.com/wiki/Powers · https://the-official-worldbox-wiki.fandom.com/wiki/World_Laws · https://the-official-worldbox-wiki.fandom.com/wiki/Culture_Development · https://the-official-worldbox-wiki.fandom.com/wiki/Kingdoms

---

## 2. Dwarf Fortress (world generation, Legends mode, Steam edition)

**What it is.** Bay 12 Games' colony/roguelike simulation (Tarn and Zach Adams). Before play it generates a world and simulates centuries of history. The graphical Steam/itch release (v50.01) shipped 2022-12-06 with publisher Kitfox (cited).

**Relevant mechanics/UI.**
- **History is a simulation log.** Tarn Adams: "there's a giant zero-player strategy game going on with somewhat loose turn rules and bad AI (but thousands of agents), and history is just a record of that." He names the cost: "you need to do post-processing or investigation to find any good moments you'd like to highlight, and if you don't have enough dynamics and mechanisms, the output can be boring" (Game Developer Q&A).
- **Legends mode** lists categories (historical figures, sites, artifacts, …) with counts. Entry pages show title, description, events and stats; highlighted phrases are hyperlinks colour-coded by category and open in new tabs (DF wiki). Zach Adams: originally "there were no hyperlinks, so you had to type in the name"; the 50.01 notes list "legend mode hyperlinks".
- **Worldgen shown live**: "faster worldgen, now has a history readout as you go" (50.01 notes).
- **Steam UI changes** (50.01 notes, Ars Technica): character sheets "including thoughts and memories", a "new alert and report system", list search filters, recenter buttons, a tutorial. Kitfox's Tanya Short on the old UI: "The cognitive load of the game is so high" (The Verge).
- **Who authors the story.** Tarn: "The game's Legends Mode just lists dry chronologies from which stories can be drawn … it's not a fault that the player does a lot in their head to create a narrative" (Meeks interview). An attendee's summary of his Roguelike Celebration talk gives his emergent-narrative goals as "resonant, consistent, allows player investigation" [secondary source].

**Borrow.**
- **Legends as hypertext over the append-only log.** Entity pages (agent, lineage, region, candidate community, branch) list their `SimulationEvent`/`BirthEvent`/`WorldIntervention` rows and stats, with typed, colour-coded links and tabbed navigation; DuckDB over Parquet handles this on CPU.
- **Dry chronology as the default register**: "tick 18233: agent 4411 `give` → agent 4412 at (31,7)", not prose. Narrative summaries are person-authored L4 notes.
- **Live history readout during Genesis**: tick counter, population, births, deaths and interventions scrolling while a fresh world runs from random init.
- **Alerts separate from the full log**: a filtered, rate-limited view of L1 events and L2/L3 detections, each linked to source rows.
- **Character sheet → agent inspector** of permitted observables only; the honest analogue of "thoughts" is the agent's actual `Observation`.

**Avoid.**
- **Fiction-first entity types** (predefined civilizations, races, occupations). GODSEED Legends has physical entities plus analytics candidates with method and evidence level.
- **Implying the log is a story.** A "chronicle" generator writing "Lineage 12 declared war" would be overclaiming.
- **Hidden-by-default history** (DF's "Reveal All Historical Events" = NO). Every logged event stays queryable.

**URLs opened.** https://dwarffortresswiki.org/index.php/Legends · https://dwarffortresswiki.org/index.php/World_generation · https://dwarffortresswiki.org/index.php/Release_information/50.01 · https://www.gamedeveloper.com/design/q-a-dissecting-the-development-of-i-dwarf-fortress-i-with-creator-tarn-adams · https://elijahmeeks.com/writing/dhs-an-interview-with-tarn-adams.html · https://gamerant.com/dwarf-fortress-interview-evolution-after-release/ · https://www.theverge.com/23498267/dwarf-fortress-steam-itch-release-interview · https://arstechnica.com/gaming/2022/12/dwarf-fortresss-graphical-upgrade-provides-a-new-way-into-a-wildly-wonky-game/ · https://www.gamespress.com/DWARF-FORTRESS-ARRIVES-TODAY-ON-STEAM-AND-ITCHIO · https://steemit.com/roguelikecel/@markgritter/roguelike-celebration-tarn-adams-and-bryan-walker (secondary summary of the talk) · https://www.bay12games.com/dwarves/links.html. Tarn Adams, "Emergent Narrative in Dwarf Fortress" (CRC, *Procedural Storytelling in Game Design*, 2019): [unverified: publisher page https://www.taylorfrancis.com/chapters/edit/10.1201/9780429488337-15/emergent-narrative-dwarf-fortress-tarn-adams returned 403; not used].

---

## 3. RimWorld AI storytellers (Cassandra, Phoebe, Randy)

**What it is.** Ludeon Studios' colony sim. Its Steam page defines it as "a story generator" that "works by controlling the 'random' events that the world throws at you. Every thunderstorm, pirate raid, and traveling salesman is a card dealt into your story by the AI storyteller."

**Relevant mechanics/UI.**
- **Storyteller presets (RimWorld wiki).** Cassandra Classic runs "a classic increasing curve of challenge and tension", Phoebe Chillax "gives lots of time between disasters", and Randy Random "generate[s] random events … sometimes extremely difficult or unfair".
- **A pacing policy, not an entity** ("just a name given to describe game settings"). It conditions on colony wealth, colonist and animal counts, recent deaths or injuries, and time since the last major event (wiki).
- **Threat sizing (wiki "Raid points").** Raid Points = (Wealth Points + Pawn Points) × Difficulty × Starting Factor × Adaption Factor. The Adaption Factor "tries to make the game harder if it thinks the player is doing well, and easier if it thinks the player is doing poorly", driven mainly by time since colonist deaths and downings.
- Difficulty is separate from storyteller choice; "Commitment mode" forbids reloads.
- **Apophenia by design.** Tynan Sylvester's GDC 2017 abstract describes how "by strategically leaving out features, they made players engage with features and story elements that aren't actually there."

**Borrow (narrowly).**
- **A named pacer over environmental events only** (droughts, resource pulses, temperature shifts, hazards). Its only output is backend-validated `WorldIntervention` rows, logged and replayable like player interventions and tagged `source=pacer:<name>@<version>` plus seed.
- **Presets as named treatments** ("fixed-period cycle", "rising amplitude", "seeded random") comparable across forks.
- **Commitment-style integrity flag**: "no restores/edits since tick T" on a branch.
- **Surfacing, not authoring.** A highlighter may pick real L1 events for the feed if its rule is shown ("largest death cluster this epoch"); highlights are selected, hence biased, and never count as evidence.

**Avoid.**
- **Outcome-conditioned difficulty.** Adaption Factor and wealth scaling feed outcomes back into treatment, which would confound comparisons ("did lineage A cooperate more, or did the pacer go easy on it?"). Pacer schedules are open-loop (seeded, fixed in advance) and identical across compared arms; closed-loop pacing is allowed only when the pacer is the treatment under study.
- **Any pacer action on agents.** No spawning "visitors", no gifting items to specific agents, no targeting individuals.
- **Designing for apophenia.** When a player perceives a pattern, GODSEED offers a test (L2 detector or L3 fork), not reinforcement.

**URLs opened.** https://rimworldwiki.com/wiki/AI_Storytellers · https://www.rimworldwiki.com/wiki/Raid_points · https://store.steampowered.com/app/294100/RimWorld/ · https://www.gdcvault.com/play/1024232/ · https://www.gamedeveloper.com/design/video-how-i-rimworld-i-found-success-through-ridiculous-contrarian-design

---

## 4. Spore, Cell stage

**What it is.** Maxis' 2008 five-stage game (Cell, Creature, Tribe, Civilization, Space). In the Cell stage the player steers one microbe, eats, earns "DNA points" and buys body parts.

**Relevant mechanics/UI.**
- **Player-directed progression.** The player picks carnivore or herbivore at the start. Eating fills a progress bar. On completion, "a cut scene will play detailing the player's cell developing a small brain", the player gets a "Trait card", and moves to the Creature stage (Spore wiki).
- **Science's evaluation ("Flunking Spore", John Bohannon, *Science* 2008).** Scientists graded the game, and on biology "Spore failed miserably". T. Ryan Gregory, quoted in a blog reproducing the report card: "There's no shared common descent between species … When you run into other members of your species, they are always identical clones of you … There are no consequences for dying." The quoted report card gives F for Mutation and variation, Natural selection, Sexual selection and Genetic drift.
- **Scientific American** names the core difference: "evolution is an emergent phenomenon with no conscious 'selector,' Spore quite obviously has one: the user". It also notes the "predefined menu of possibilities" at each fork and the jumps of whole body parts.

**Borrow.**
- **Zoom as a scale cue** ("After growing and zoom out, peer-size cells are now prey size"). GODSEED: semantic zoom from individual to region with aggregated glyphs, keeping large populations legible on CPU-rendered canvases.
- **A concrete first minute**: Genesis onboarding follows one random agent with the camera (follow, not control).

**Avoid.**
- **Designer selector.** Spore's player chooses mutations and buys parts, and progression comes from point thresholds. GODSEED has no evolve button, no stage gate and no point currency. Generations exist only as `BirthEvent` rows.
- **Scripted milestones presented as biology.** The "develops a small brain" cutscene is a progress-bar reward. GODSEED must never play a milestone animation unless an L1 event or a validated L3 result triggers it, and the card must say which.
- **Identical clones and no common descent.** These are the failures the Science graders named. GODSEED's genealogy view must make common descent and variation visible from `BirthEvent.parent_id` and genome IDs.

**URLs opened.** https://spore.fandom.com/wiki/Cell_Stage · https://www.science.org/doi/10.1126/science.322.5901.531b (opening sections only; page text truncated) · https://pubmed.ncbi.nlm.nih.gov/18948523/ · https://blog.sciencefictionbiology.com/2008/10/is-evolution-in-spore-at-all-realistic.html (source for the report-card grades and Gregory quotes) · https://www.scientificamerican.com/article/the-science-of-spore/

---

## 5. Black & White (creature learning, god hand)

**What it is.** Lionhead's 2001 god game. The player is a god acting through an animated on-screen hand, and trains a "Creature" whose AI learns from player feedback.

**Relevant mechanics/UI.**
- **The hand.** The player "interacts with the environment via an animated, on-screen hand that is used to throw people and objects, tap houses … cast miracles". The team "avoided using control panels, icons and buttons for casting miracles, preferring a gesture system" (Wikipedia).
- **Creature architecture.** The essay "AI in Games: A Personal View" (archived from gameai.com; no byline in the archived text, commonly attributed to Richard Evans) describes Belief-Desire-Intention with "beliefs about types of objects … represented as decision-trees, and desires … as perceptrons". Learning comes "from player feedback, stroking or slapping the creature", from commands, and "from the creature observing others".
- **Epistemic Verisimilitude.** In the same essay: creature beliefs "must be grounded in his perception … there is no way a creature can have free access to information he has not gathered from his senses". It also says "if a creature wants something, there must be an explanation of why he wants it".
- **Leashes.** "Leash of Compassion", "Leash of Learning: focuses the creature on whatever the god who owns it is doing", and "Leash of Aggression" (B&W wiki).

**Borrow.**
- **Epistemic verisimilitude as a UI rule.** The contract already enforces it (no agent_id/lineage/group id in `Observation`). The inspector gets a "what this agent perceived" panel rendering the actual 11×11×8 egocentric grid, `nearby_agents` rows and `received_signals` at a tick, which counters anthropomorphic over-reading.
- **The hand as a tactile environment cursor.** Direct-manipulation brushes (paint moisture, drag a barrier, drop a resource patch) instead of a wall of buttons; every stroke compiles to previewed `WorldIntervention` rows.
- **Scoped explanation.** B&W can name a desire's designed sources; GODSEED can show only measured correlates (e.g. action distribution given energy) labelled L2, never reasons.

**Avoid.**
- **Slap/stroke and the leash of learning**: player-delivered reward and imitation signals, i.e. the agent instruction GODSEED forbids.
- **Alignment-driven appearance** (good creatures glow, evil ones grow fangs; Wikipedia): no colouring agents by an inferred "nature".
- **Open-endedness claims** like Molyneux's "It's completely open-ended" (BBC).

**URLs opened.** https://en.wikipedia.org/wiki/Black_%26_White_(video_game) · http://web.archive.org/web/20010821114932/http://www.gameai.com/blackandwhite.html · https://www.wischik.com/lu/senses/bwcreature.html · https://newsimg.bbc.co.uk/1/hi/entertainment/new_media/1237848.stm · https://blackandwhite.fandom.com/wiki/Creature

---

## 6. SimCity: classic (Micropolis) data maps and SimCity 2013 GlassBox

**What it is.** Maxis' city builder. The classic game was open-sourced as Micropolis. SimCity (2013) ran on GlassBox, an agent-based engine presented at GDC 2012 by Andrew Willmott.

**Relevant mechanics/UI.**
- **Classic map types.** Micropolis's source enumerates zone, power, road, population density, growth, traffic, pollution, crime, land value and fire/police coverage maps, plus a "Dynamic Filter Map" taking a min/max per data layer (`DynamicDataNames`).
- **GlassBox primitives** (GDC 2012 write-up): Resources in bins, Units, Maps (spatial resources such as pollution), Globals, and Rules moving resources between them.
- **Fidelity claim** (PC Gamer). "everything you see and hear in GlassBox is really something happening in the simulation--it never creates ambiance for the sake of it. The jingle of a shop's door is a Sim entering."
- **Data layers** (UI designer Jason Halvorson): "layering visual data onto the live game models … flipping through numerous data layers" while panning; graphs remain for global information.
- **Context-sensitive maps.** Choosing a tool opens the relevant maps; for example, Water shows water table, ground pollution, germs and health maps (SimCity wiki).
- **What shipped.** Lead designer Stone Librande after release: "Sims do not live realistic persistent lives. In the morning they head to the nearest available job … In the evening they head to the nearest available home" (Eurogamer, archived). 

**Borrow.**
- **Scalar field overlays** from `WorldSnapshot.resources[H][W][R]`, terrain and derived densities (population, deaths, emissions, transfers), each one texture plus colour ramp; cheap in PixiJS.
- **Dynamic filter.** Multi-layer range queries ("food < x AND density > y AND emission rate > z"), computed server-side in NumPy/DuckDB, returned as a mask.
- **The GlassBox fidelity rule as a renderer invariant**: every drawn effect is a logged event or snapshot state; inter-tick interpolation is presentation, never an event.
- **Context-sensitive overlays.** Selecting the "add water" intervention auto-shows the moisture overlay and the affected region.
- **Identity honesty.** GODSEED reuses slots (`offspring_slot`); renderer, inspector and analytics key on `agent_id`, never slot index.

**Avoid.**
- **Presentation implying more model than exists** (2013's lifelike Sims). No faces, names or emotes suggesting inner states.
- **Opaque composite scores** without a definition link.

**URLs opened.** https://www.andrewwillmott.com/talks/inside-glassbox · https://www.gamedeveloper.com/design/gdc-2012-breaking-down-em-simcity-em-s-glassbox-engine · https://www.pcgamer.com/simcity-inside-the-glassbox-engine/ · https://web.archive.org/web/20160303225346/http://www.eurogamer.net/articles/2013-03-15-maxis-promises-it-will-fix-simcitys-silly-sims-and-traffic · https://simcity.fandom.com/wiki/Interface_(SimCity_(2013)) · http://www.jasonhalvorson.com/simcity · https://raw.githubusercontent.com/SimHacker/micropolis/master/micropolis-activity/res/micropolis.tcl · https://micropolisweb.com/doc/map_8cpp_source.html

---

## 7. Colony-sim overlays: Oxygen Not Included

**What it is.** Klei's colony sim, whose dense physical simulation of gases, liquids, heat and germs is read almost entirely through overlays.

**Relevant mechanics/UI.**
- **Hotkeyed overlays** (ONI wiki). Oxygen (F1), Power (F2), Temperature (F3), Materials (F4), Light (F5), Plumbing (F6), Ventilation (F7), Decor (F8), Germ (F9), Farming (F10), Room (F11), plus Shift-variants (Exosuit, Automation, Conveyor, Radiation) and Priority (P).
- **Tool-coupled overlays.** The Germ overlay "is also opened when the 'Disinfect buildings' action is selected".
- **Research-gated overlays.** "The later ones only become available once the according research is done."

**Borrow.**
- **One hotkey per overlay, with fixed order and colour ramps.** For GODSEED: terrain, each resource channel, temperature, moisture, agent density, lineage, communication activity, death density and intervention footprints.
- **Tool-coupled overlays** (same as SimCity's context-sensitive maps).
- **One active field overlay plus agents.** ONI shows one dominant field per overlay. GODSEED should default to one scalar field plus agent glyphs, with an optional second contour layer, instead of stacking translucent heatmaps.

**Avoid.**
- **Gating observation tools behind progression.** All overlays available from tick 0 is a scientific requirement: observation capability must not vary across conditions.

**URLs opened.** https://oxygennotincluded.wiki.gg/wiki/Overlays

(Songs of Syx and Rain World were considered and dropped. No sources were opened for them, so no claims are made.)

---

## 8. Species: Artificial Life, Real Evolution (ALRE)

**What it is.** An evolution simulator by solo developer "Quasar" (blog author `ququasar`). The Steam page describes it as "a scientifically-grounded, emergent simulation of natural selection. Creatures evolve and speciate in response to in-game mutation and selection forces".

**Relevant mechanics/UI.**
- **Player stance.** In Species "the player … doesn't act as an agent within the game; instead they act on it, making changes to the world and environment and, observing whatever results those changes may bring. The game's job, then, is to provide tools for the player to experiment with" (Thrive-vs-Species interview).
- **Tools** (Steam, 0.6.0 notes).
  - Clade diagram that "Shows the speciation history of the world", with hoverable clades showing each lineage's phenotype; zoomable and pannable.
  - Satellite map of biomes, food, camera field of view and rovers. It is colour-codable "to find creatures with outlying statistics".
  - "Web of Life", which "attempts to display the genetic relationships of the entire population". The developer called it "Kinda buggy and laggy … since the Speciation algorithm does not provide genetic relationships for every creature."
  - Creature inspection tools.
- **Statistics from data.** A changelog adds "a Survivorship Curve to the Species Overview screen, derived from actual lifespan data taken from the simulation".
- **Species definition.** A species is "a collection of creatures connected by the ability to breed", with ability set by "genetic distance". Mutations are "a simple random number between -1 and 1, multiplied by a modifier".
- **Interventions.** Climate and sea-level changes, ice ages, floods, a "nursery" for gene-pool tinkering, and rovers that "decide which creatures get to eat".
- **Legibility.** The developer flags visual clutter as a problem: clustered fruit "makes the game visually difficult to read".

**Borrow.**
- **The stance itself**, the closest shipped precedent for environment-only control. The developer's planned loop ("making changes to the simulation, followed by a period of observation and study") is Parallel Worlds.
- **Clade view with hover-to-phenotype.** GODSEED genealogy is exact (`BirthEvent.parent_id`, `parent_genome_id`), so a Web-of-Life view is correct by construction. Groupings above it ("species") are analyst definitions with a stated threshold, L2.
- **Statistics with provenance** ("derived from actual lifespan data"): survivorship curves, age-at-death histograms, lineage persistence, each linked to its query.
- **Outlier-coloured minimap** for discovery without claims; treat visual legibility (de-cluttered resources) as a requirement.

**Avoid.**
- **Rovers and nursery**: individual-level selection and genome editing. GODSEED allows region-level hazards and resources, not targeted feeding or culling.
- **Reporting "species" counts as facts** when they depend on a distance threshold.

**URLs opened.** https://store.steampowered.com/app/774541/Species_Artificial_Life_Real_Evolution/ · https://speciesdevblog.wordpress.com/ · https://speciesdevblog.wordpress.com/2013/06/17/species-0-6-0-released/ · https://speciesdevblog.wordpress.com/2016/02/28/thrivespecies/ · https://www.revolutionarygamesstudio.com/devblog-5-thrive-vs-species · https://speciesdevblog.wordpress.com/2022/10/24/where-to-next-0-15-0/. The official site https://speciesgame.com/ could not be opened [unverified: TLS/SSL error on fetch].

---

## 9. The Bibites

**What it is.** An ALife sandbox of evolving "bibites" with neural-network brains. The community wiki says the brain "follows a custom algorithm loosely based on the rt-NEAT algorithm", evolving nodes and synapses between a sensory layer and a behaviour layer.

**Relevant mechanics/UI.**
- **Brain viewer.** The wiki documents input, output and hidden nodes, synapse "strength", and activation propagation. The UI shows evolved topologies ("A highly complex bibite brain, with a high number of hidden nodes").
- **Data tools** (Steam). "Follow your Bibite's ancestral journey with family trees and lineage views, or, analyze the population's stats and genetic information over time". There is an in-game editor to "Tinker with every aspect of their genetic information and brains", and a Challenge Mode.
- **Herding was added as a feature** (devlog 0.3.0): "They have a new neuron to trigger and scale that behavior … They also have 4 genes to tune and adapt that behavior". The same devlog adds "Reviewing brain and gens from eggs".
- **Marketing claim** (Steam): "With their Neural Network brains and pheromone system they can even learn to communicate and work together."

**Borrow.**
- **Brain and activation viewer for a selected agent**, adapted to GODSEED's fixed-architecture policies (e.g. GRU-128 PPO in Eng 2's plan). Show the inputs as the actual `Observation` channels, the output head distributions (`action_type`, `target_id`, `direction`) and recurrent-state norms over time, not a node-link drawing of dense layers. This depends on Eng 2 exposing inference hooks.
- **Inspect newborns at birth.** Inspect genome, inherited parameters and parent links at the `BirthEvent`, not only after behaviour appears.

**Avoid.**
- **Designer-provided behaviour outputs** (a "herding neuron"). GODSEED's action space is generic (MOVE, GIVE, ATTACK, MANIPULATE, emit symbol). Nothing in it is a "cooperation" or "language" output, and the UI must not label heads that way.
- **Engineered agents in the main world.** The editor's hand-built creatures are allowed only as clearly labelled baselines in separate experimental arms, matching the crew rule on heuristic baselines.
- **Capability claims without evidence.** "learn to communicate and work together" is stated without an evidence level. GODSEED marketing and in-app copy must say "candidate signalling protocol" until L3.

**URLs opened.** https://thebibites.com/ · https://store.steampowered.com/app/2736860/The_Bibites_Digital_Life/ · https://the-bibites.fandom.com/wiki/Brain · https://the-bibites.fandom.com/wiki/Nodes · https://thebibites.itch.io/the-bibites/devlog/267509/the-bibites-030-artificial-life-with-herding-and-viruses

---

## 10. Explorable explanations: Nicky Case and Bret Victor

**What it is.** Interactive essays that teach systems by letting the reader run them. *Parable of the Polygons* (page metadata credits Vi Hart and Nicky Case) builds on Schelling's 1971 "Dynamic Models of Segregation". *The Evolution of Trust* is based on Axelrod's *The Evolution of Cooperation*. Bret Victor's 2011 essay "Explorable Explanations" frames the genre.

**Relevant mechanics/UI.**
- **Case's method** ("How I Make Explorable Explanations"):
  - Start with a question.
  - "start on the ground … give the reader a concrete experience", e.g. dragging polygons yourself, then climb "the ladder of abstraction" step by step.
  - End in a "Sandbox Mode" so the reader can "explore their own questions".
- **"Place Your Bets!" pattern.** "give them the answer, but only after they've wrestled with the question", following the Upshot's "You Draw It" graphs.
- **Polygons.** Players drag shapes, then watch automatic movement alongside a live segregation graph. The essay concedes "Schelling's model gets the general gist of it, but of course, real life is more nuanced."
- **Trust.** Named strategies (Copycat, …) play tournaments, then repeated "eliminate bottom 5, reproduce top 5" rounds. Sliders change rounds per match and payoffs ("feel free to play around with different payoffs!"). A noise setting is introduced ("players have a small chance of making a mistake (let's say, 5%)"), and Sandbox Mode is optional at the end.
- **Victor's goals.** An active reader "questions the trustworthiness of the author". His 2024 postscript narrows the intent to "a written argument whose assertions are backed by explorable computational models, whose facts, assumptions, and calculations are all visible and editable … The reader's role is not to believe, but to critically evaluate".

**Borrow.**
- **Victor's postscript as the discovery-card spec.** Each L2/L3 card states its assertion and links the event rows (L1), the statistic and its null (L2), and the fork/ablation runs with replicate counts (L3), exposing parameters (window, threshold, permutations) for re-running. This matches Eng 2's pre-registered permutation-null protocol.
- **Place Your Bets before forks.** Before running branch B ("halve food in region R"), the player records a predicted direction for a named metric; the result screen shows it against replicate outcomes. A lightweight pre-registration.
- **Concrete-to-abstract onboarding**: one agent's events, then the local interaction graph, then the population metric with its null band; open-ended sandbox at the end of the tutorial path (capability itself is never gated).

**Avoid.**
- **Named, personified strategies.** Trust's strategies are authored. GODSEED names behaviour only as L2 clusters with neutral IDs ("cluster 3: high GIVE rate"), never "the Altruists".
- **Outcome-chosen demonstrations.** Polygons openly extended Schelling's model and "gave his model a happy ending", which is fine for an essay with a message. GODSEED tutorials must use real recorded runs or labelled SYNTHETIC fixtures, never runs picked for a desired outcome.

**URLs opened.** https://ncase.me/polygons/ · https://ncase.me/trust/ (JS shell; text read from https://raw.githubusercontent.com/ncase/trust/gh-pages/words.html) · https://github.com/ncase/trust · https://blog.ncase.me/the-evolution-of-trust-is-out/ · https://blog.ncase.me/how-i-make-an-explorable-explanation/ · https://blog.ncase.me/explorable-explanations-4-more-design-patterns/ · https://worrydream.com/ExplorableExplanations/

---

## 11. NetLogo (Interface tab, BehaviorSpace, HubNet, NetLogo Web)

**What it is.** Northwestern CCL's agent-based modelling environment (manual pages are for 7.0.4).

**Relevant mechanics/UI.**
- **Widgets**: "buttons, sliders, switches, choosers, inputs, monitors, plots, the output area, and notes" around the view.
- **Speed slider** "lets you control how fast the model runs by changing the frequency of view updates". View updates can be "continuous" or "tick-based" ("the view only updates when the tick counter advances").
- **Agent monitors** "display both the values of all the variables for a particular agent and a mini-view". They have a "Watch" button, editable variable fields ("It will be as if … the code `set pcolor …` had run") and a per-agent mini command center. "Close Monitors for Dead Agents" is a menu item.
- **BehaviorSpace** "runs a model many times, systematically varying the model's settings and recording the results of each model run". It can vary `random-seed` and world size, run in parallel across cores, and (since 6.4) output mean and standard deviation across repetitions, run headless from exported XML, and pause/resume. The manual's Fireflies example cites 6,000,000 slider combinations as the motivation for sampling (cited).
- **HubNet**: client/server participatory simulations ("Bug Hunters Camouflage – students hunt bugs and camouflaging emerges").
- **NetLogo Web** "Runs in Your Browser" with a "Basic Feature Set", while desktop is "recommended for most uses" and offers "High Performance".

**Borrow.**
- **Monitors bound to named reporters**: each dashboard tile is a named analytics query with its definition one click away.
- **Speed slider semantics.** Speed changes view/stream frequency only, with tick-based (every k ticks) and continuous (interpolated) modes; render rate is decoupled from sim rate so the client never throttles headless training on CPU-only machines.
- **BehaviorSpace as the template for `POST /experiments`**: varied parameters, seeds and replicates; metrics and measurement conditions; parallel runs within 4 vCPU; long-format export (like `TrainingMetric`); mean ± sd with the run as unit; a config file in the repo instead of headless XML.
- **Thin client, authoritative server** (HubNet, NetLogo Web): multi-observer sessions are cheap on FastAPI + WebSockets; heavy analytics stay in Python workers.

**Avoid.**
- **Editable agent variables and per-agent command centers.** The GODSEED inspector is read-only; no endpoint writes agent state.
- **Participatory agent control** (HubNet clients as agents). Humans-as-predator is acceptable only as a logged region-level hazard.

**URLs opened.** https://ccl.northwestern.edu/netlogo/docs/interfacetab.html · https://ccl.northwestern.edu/netlogo/docs/behaviorspace.html · https://ccl.northwestern.edu/netlogo/docs/hubnet.html · https://www.netlogoweb.org/

---

## 12. ADDED: Thrive (Revolutionary Games, open source)

**What it is.** An open-source evolution game from microbe to space. Its own team says that in Organism Mode "we traded some realism in allowing the player to choose their mutations each generation".

**Relevant mechanics/UI.**
- **Abstraction instead of agents.** Background evolution of non-player species is "auto-evo", a population-level abstraction: "the algorithm produces five random mutations of each species in the game, and selects the best one or no mutation if none of them is the best" (Thrive wiki stub).
- **History of the abstraction** (developer wiki). "Developers generally assumed that the game would contain a chaotic enough environment that Darwinian evolution would appear naturally". Before a 2021 food-source system, auto-evo gave species "points for every useful adaptation, with the highest scoring variations selected", plus "external effects" from in-game events. In the editor, a "Mutation Points" currency limits per-generation change (Thrive-vs-Species interview).

**Borrow.**
- **Honest labelling of abstraction layers.** Thrive separates agent-level play from population-level auto-evo. GODSEED should label any population-level estimate (e.g. a projected lineage trajectory) as a model output, never as an observed event.

**Avoid.**
- **Replacing missing emergence with designer fitness scoring.** If GODSEED populations do not develop a capacity, that is a reported negative result (a crew rule), not a cue to add scored "adaptations".
- **Point currencies gating change** (Mutation Points, DNA points).

**URLs opened.** https://www.revolutionarygamesstudio.com/devblog-5-thrive-vs-species · https://wiki.revolutionarygamesstudio.com/wiki/Procedural_Evolution · https://thrive.fandom.com/wiki/Automatic_evolution

---

## Synthesis, part A: what GODSEED adopts

**World view plus overlays.** A 2D top-down PixiJS world from `WorldSnapshot`, one hotkeyed field overlay at a time (ONI) with legends, agent glyphs coloured by lineage, SimCity's context-sensitive overlays (an intervention brush shows the field it changes and its footprint) and Micropolis's Dynamic Filter. WorldBox's layer/list pairing applies to analytics entities, with the evidence level on every hover card.

The GlassBox fidelity rule is a hard renderer invariant: signal pulses only from `emit` events, transfer arcs only from `give` events. All overlays exist from tick 0 in every mode.

**Event feed with evidence badges.** One feed and four badge types:
- **L1 (observed).** Links to the exact rows.
- **L2 (statistical).** States the statistic, the null and the p or percentile, and links the query.
- **L3 (validated).** Links the fork or ablation runs, the replicate count and the effect size.
- **L4 (speculative).** User-authored and visually distinct.

Add a `SYNTHETIC` ribbon wherever `data_label` or the session source is synthetic. Alerts (DF's alert/report split) are a filtered view of this feed, never a separate truth. Feed copy is DF-style dry chronology; Victor's postscript defines the discovery card.

**Legends and history explorer.** Build DF-style hypertext over the append-only Parquet log with DuckDB. Entity pages (agent, lineage, region, intervention, checkpoint, branch, candidate community) with typed, colour-coded links; no civilizations, religions or kingdoms. Genesis gets DF's live "history readout as you go".

**Genealogy views.** A Species-style clade view, exact from `BirthEvent.parent_id`/`parent_genome_id`, with ancestor/descendant navigation, generation and branch filters, and Bibites-style newborn inspection. Groupings above parent-child are L2 with their threshold. Everything keys on `agent_id` (the SimCity 2013 persistence lesson).

**Agent inspector.** Use B&W's epistemic verisimilitude as UI: a "what it perceived" panel renders the actual `Observation` (egocentric grid, nearby rows, received symbols as neutral glyphs 0–15), plus action-head distributions where Eng 2 exposes them. The inspector is read-only, unlike NetLogo's editable monitors. It shows no thoughts, moods or alignment.

**Branch/timeline comparison and time controls.** Pause, single-step, k-tick render, accelerate; speed changes cadence only (NetLogo), never semantics (WorldBox's Hourglass). Parallel Worlds adopts BehaviorSpace (declared parameters, seeds, replicates, world as unit, mean ± sd) plus side-by-side views synchronized on one tick axis, metric small-multiples, and Case's Place Your Bets before each fork.

**Anti-patterns (hard rules).**
- **Scripted achievements and stage gates** (Spore's evolve button, WorldBox achievements and Ages, ONI research-gated overlays, Thrive/Spore point currencies). GODSEED "milestones" are only L1 facts ("first birth", "population persisted N ticks") or L3 results, each linked to evidence.
- **Narrative overclaiming** (Bibites' "learn to communicate and work together", fiction-first institutions, personified strategies). Use neutral IDs and "candidate …" wording until L3.
- **Storyteller manipulation that confounds experiments** (RimWorld's Adaption Factor). Pacers act only through logged `WorldIntervention` rows, open-loop and identical across arms unless the pacer is the treatment.
- **Any agent-directed power** (WorldBox's Spite/Friendship, B&W's slap/stroke and leashes, NetLogo's agent edits, Species' rovers and nursery, the Bibites editor outside labelled baseline arms).
- **Designing for apophenia.** Where RimWorld leans on it, GODSEED answers a perceived pattern with a test.

**Modes.**
- **Genesis.** DF worldgen-as-spectacle plus Species' "sit back and watch": random-init agents, a live history readout, a camera follow on one agent for onboarding (Spore's concrete first minute, Case's ladder), and no goals beyond evidence-backed L1 milestones.
- **Sandbox.** WorldBox's World Shaping brushes and B&W's direct-manipulation hand, restricted to backend-supported environmental interventions with preview, region footprint and a replayable log. Optional named pacers are labelled treatments, and all overlays are present.
- **Parallel Worlds.** The Species loop (change, observe, study) formalised as NetLogo BehaviorSpace with replicate worlds, Place-Your-Bets predictions, and L3 discovery cards built to Victor's "visible and editable" standard. Fork and ablation results (here or in the Research Laboratory) are the only path to L3 badges.


## Part B: ALife and MARL research systems

Part B of `docs/game/prior_art.md` for GODSEED Engineer 3. It covers research systems (digital evolution, continuous CA, open-ended agent simulators, MARL platforms), open-endedness and phylogeny tooling, and two rendering/ABM-tooling exemplars marked ADDED. Part A covers commercial and indie simulation games, including The Bibites.

Method. Every claim below comes from a source opened during this session (5 December 2026), listed under "URLs opened" for each entry. Where a source is a GitHub repository, I shallow-cloned it and read the named files; the commit is given as `@<short sha>`. Anything I could not open is marked `[unverified: reason]`. The only measured numbers in this document are in the Neural MMO entry; the exact command is shown there. Every other number is cited from its source and labeled with that source.

Each entry is judged against GODSEED's constraints: four evidence levels, environment-only control, no renderer access to neural parameters, frame rate independent of tick rate, CPU-only dev machines, and the contract types (`SimulationEvent`, `BirthEvent`, `WorldSnapshot`, `WorldIntervention`, `TrainingMetric` with `data_label`).

---

## 13. Avida-ED (web)

**What it is.** The educational front end to Avida (digital organisms that self-replicate and evolve in a "Petri dish" grid), developed at Michigan State. The old avida-ed.msu.edu site now redirects to avida-ed.github.io; the current app is "Avida-ED 4.0.33 Beta" at avida-ed.github.io/Avida-ED4/, with Avida-ED 3 kept as a legacy version.

**Relevant visualization/analysis features.**
- Four work areas: a **Freezer** (Configured Dishes, Organisms, Populated Dishes, Test Dishes); a **Population** viewer with Map, Setup and Stats sub-views; an **Organism** viewer; and an **Analysis** view. In Analysis you drag Populated Dishes into slots and plot Average Fitness, Average Offspring Cost, Average Energy Acq. Rate, Number of Organisms or Number Viable, with one series per axis ("Thicker line; left y-axis" / "Thinner line; right y-axis") in a chosen color.
- The Map colors grid cells by Fitness, Offspring Cost, Energy Acq. Rate, Ancestor Organism, or by a per-task resource. The resources are named after the nine logic tasks: Notose, Nanose, Andose, Ornose, Orose, Antose, Norose, Xorose, Equose.
- The Organism viewer steps through a CPU execution trace. It shows registers AX/BX/CX and "Instruction Details", and has Reset/Back/Run/Forward/End controls and a cycle slider.
- Experiment framing is part of the UI. A "Repeatability Mode" toggle offers "Experimental (Natural Variation)" or "Demo (forces exact replay)". Setup exposes dish size, mutation rate, offspring placement and per-resource geometry.
- **Sim/render separation.** The Avida-ED 3 README says Emscripten compiled the Avida C++ core into a JavaScript library (`avida.js`, `avida.js.mem`). The UI is HTML5/CSS3/JS built on Dojo. In the live Avida-ED 4 code (`messaging.js`), the core runs in a Web Worker (`av.aww.uiWorker.postMessage`). The UI sends typed requests (`{'type':'stepUpdate'}`, `addEvent`). The worker answers with typed `data` messages: `webGridData` for the map, `webOrgDataByCellID` for the selected organism, and `webOrgTraceBySequence`, whose `snapshots` array drives the organism cycle slider. The JOSS paper on Empirical says Avida-ED uses WebAssembly.
- The 2016 beta write-up says the team ran the color maps through color-blindness simulations, checked them for perceptual uniformity, and chose discrete ancestor colors for maximum distinctness.
- **Failure modes they document.** Browser sandboxing means work is lost unless the user explicitly exports the workspace (Avida-ED 3 README). In Avida-ED 4, "Export Graphics has not been implemented".

**Borrow.**
- The worker boundary. Run simulation and decoding off the UI thread and exchange typed, versioned messages. Precompute an inspected individual's trace as a snapshot array, so scrubbing it never touches live state.
- Make the replay mode explicit in the UI. "Exact replay (same seed)" and "natural variation (new seed)" are different experiments; GODSEED's timeline fork dialog should make the user pick one.
- Use the Freezer as the template for checkpoints and forks: named, draggable saved configurations and populated worlds that can be dropped into a comparison view.
- Lineage colors should be colorblind-checked and use a categorical palette chosen for distinctness, not a hue wheel.

**Avoid.**
- Silent loss of browser-only state. GODSEED persists checkpoints and events server-side (DuckDB/Parquet), not in the tab.
- Heavy computation in the client. Avida-ED needs it for classroom offline use; GODSEED's authoritative simulation is server-side by brief.

**URLs opened.** https://avida-ed.msu.edu/ ; https://avida-ed.github.io/Avida-ED4/ (HTML and `messaging.js`) ; https://avida-ed.github.io/app/ ; https://avida-ed.github.io/help/ ; https://github.com/Avida-ED/Avida-ED-3 (README) ; https://pandasthumb.org/archives/2016/06/avida-ed-web-th.html ; https://joss.theoj.org/papers/10.21105/joss.06617 (and PDF).

## 14. Avida (research core)

**What it is.** The research platform under Avida-ED (github.com/devosoft/avida @47f13dadb5). Organisms are self-replicating programs running on virtual CPUs.

**Relevant visualization/analysis features.**
- **Evidence through operational detectors.** The environment file defines `REACTION name task process requisite`. The default config ties the nine logic tasks (NOT…EQU) to rewards. The wiki gives each task an operational trigger, for example "triggered when an organism inputs two numbers, sums them together, and outputs the result". So "organism X performs EQU" is a detector firing on observed I/O, not a reading of behavior.
- **Experimental validation tools in analyze mode.** `TRACE`, `MAP_TASKS` (genotype-phenotype maps) and `ANALYZE_KNOCKOUTS`. In `cAnalyze.cc`, the knockout analysis replaces each instruction with a null instruction, re-tests the genotype, and classifies the site as lethal (-2), detrimental (-1), neutral (0) or beneficial (1). This is a counterfactual run on a copy, never on the live population.
- Avida-Viewer: [unverified: github.com/devosoft/Avida-Viewer returned 404; I found no primary source for a current standalone viewer].

**Borrow.**
- Name every "capability" by a detector with an operational definition and record which detector version fired. GODSEED's technology explorer should state "assembly A raised measured energy intake by Δ in forked worlds", not "tribe invented farming".
- Knockout-style validation. Copy a checkpoint, remove or alter one environmental factor or object, re-run N seeds and compare outcomes. This is how a pattern earns level 3 (experimentally validated).

**Avoid.** Hand-designed reward tasks. Avida rewards the nine logic functions by design; GODSEED must not reward "technology". Detectors in GODSEED are analytics only and never feed back into reward.

**URLs opened.** https://github.com/devosoft/avida (clone) ; https://avida.devosoft.org/ ; https://github.com/devosoft/avida/wiki/Environment-file ; https://github.com/devosoft/avida/wiki/Analyze-Mode (404, page does not exist) ; https://github.com/devosoft/Avida-Viewer (404).

## 15. Polyworld

**What it is.** Larry Yaeger's ecological simulation (1994 onward). Agents' neural networks receive vision rendered from each agent's own point of view; mating, eating and fighting are neural outputs. The modern code is github.com/polyworld/polyworld @99debe8c40 (C++/Qt).

**Relevant visualization/analysis features.**
- **Views.** The Qt GUI has `SceneMonitorView` (world), `PovMonitorView` (agent POV), `BrainMonitorView`, `ChartMonitorView` and `StatusTextMonitorView`. The monitor config (`etc/monitors.mfs`) enables charts such as BirthRate, Fitness and FoodEnergy. The 1994 paper says neural and synaptic activity can be monitored for the top five "fittest" agents. Each organism's full 22×22 vision pixel map is usually shown at the top of the screen as a "reality check" that it sees what it should, and can be disabled for speed.
- **Recording and replay.** `RecordMovie` plus a separate `PwMoviePlayer` tool. Fine-grained `Record*` flags (`RecordBirthsDeaths`, `RecordPosition`, `RecordContacts`, `RecordCollisions`, `RecordEnergy`, `RecordBrainAnatomy`, `RecordBrainFunction`) feed offline scripts: `CalcComplexity.py`, `plotAdamiComplexity` (titles "Driven" and "Passive"), `plotPedigree.sh`, `graphBrain`.
- **Evidence vs interpretation.** The 1994 paper lists six behaviors identified by watching (e.g. "following other organisms", "grazing"). It says outright that "the neural architectures of these organisms have not been analyzed, and most definitely should be". Later work added a quantitative measure (Tononi-Sporns-Edelman neural complexity) and a null model.
- **Null model: passive lockstep mode** (worldfile `PassiveLockstep`; Yaeger, Griffith & Sporns, arXiv:1112.4906). First a natural-selection run records every birth and death. The lockstep run then forces births and deaths at the same times, but with "two agents chosen at random" as parents and a random agent killed at each death, so population statistics match and selection is removed. The paper (cited, not measured) uses 10 paired runs differing only in seed, each 30,000 time steps. Complexity is computed over each agent's complete lifespan, so only dead agents count, binned in 1,000-step windows. Driven runs grew complexity significantly faster during roughly the first 4,000 steps, and passive runs caught up around t=7,000.

**Borrow.**
- The **"reality check" view**. The inspector shows the agent's actual observation as the policy receives it (the `Observation` contract: egocentric grid, `nearby_agents`, `received_signals`), not a re-rendering. This is level-1 evidence of what the agent could perceive.
- A **matched null-model run** as the default control in research lab mode. `BirthEvent` already records births with `parent_id`, so a lockstep-style "random parent" shadow world is specifiable. It needs Engineer 1/2 support to force births; flag it as a contract request, not something the client fakes.
- Per-run thin lines plus a heavy mean line, driven vs passive, as the standard comparison chart.
- Flag lifetime-complete metrics as lagging, since they exist only for dead agents.

**Avoid.**
- "Top five fittest" as the default inspection target. It biases attention toward success stories. GODSEED's inspector should offer random sampling and stratified sampling by lineage alongside "notable" agents.
- Showing brain internals in the player-facing renderer. GODSEED's brief forbids renderer access to private neural parameters; any neural-complexity measure belongs to analytics state, with provenance.

**URLs opened.** https://github.com/polyworld/polyworld (clone; `src/app/ui/gui/*`, `etc/worldfile.wfs`, `scripts/`) ; https://github.com/polyworld/polyworld/wiki ; https://shinyverse.org/al4ai/papers/Yaeger.Polyworld.pdf ; https://shinyverse.org/larryy/YaegerSporns.EvoNeurComplex.pdf ; https://arxiv.org/html/1112.4906v1.

## 16. Lenia (Chan's web and Python viewers)

**What it is.** A continuous cellular automaton (Chan, arXiv:1812.05433) that produces "lifeforms" (solitons). Code: github.com/Chakazul/Lenia @adfc542939.

**Relevant visualization/analysis features.**
- **Rendering.** The web version (`JavaScript/Lenia.html`) is not a GPU shader renderer. It computes the convolution with a JavaScript FFT and draws through Canvas 2D (`getContext("2d")`, `createImageData`, `putImageData`). The Python version (`LeniaND.py`) uses reikna (OpenCL/CUDA) for GPU FFT and Tkinter for the UI. The paper says interactive versions exist in JavaScript, Python (with GPU) and MATLAB, plus a non-interactive C# program for automated parameter-space traversal.
- **Pipeline panels.** The web UI can show each stage of the update: world, neighbor sum k∗f, growth/delta, kernel, FFT of field, FFT of kernel. The paper's recommended UI list includes "panels for displaying different stages of CA calculation", auto-centering/rotation, capture utilities, and "panels or overlays for displaying real-time statistical analysis".
- **Evidence vs interpretation.** The paper separates "Qualitative Analysis" (human observation, used to build the taxonomy) from "Quantitative Analysis" (mass, volume, growth, centroid, linear/angular speed, gyradius, moment invariants, plus meta-measures such as quasi-period, Lyapunov exponent and survival probability). Its taxonomy with binomial names (genera, families, phylum Lenia, kingdom Automata) is openly a naming and categorization layer on top of the measurements.

**Borrow.**
- Pipeline-stage overlays. For GODSEED's field overlays, show the authoritative field (resources, moisture, temperature) and, separately, the derived fields analytics computes (diffusion gradient, depletion rate). Keep a legend that says which is which.
- The paper's split between qualitative and quantitative analysis maps directly onto evidence levels 1-2 vs 4.

**Avoid.**
- Evocative species names attached to unvalidated clusters. In GODSEED, community or lineage nicknames are user annotations at level 4 and must never appear as system output.
- CPU FFT in the main thread for large fields. Lenia's JS version is fine at its scale; GODSEED's client should only render fields it receives.

**URLs opened.** https://chakazul.github.io/Lenia/JavaScript/Lenia.html ; https://github.com/Chakazul/Lenia (clone) ; https://arxiv.org/abs/1812.05433 and https://arxiv.org/pdf/1812.05433.

## 17. Flow-Lenia

**What it is.** A mass-conserving Lenia variant whose update-rule parameters are themselves a field carried by matter ("parameter embedding"). This allows multi-species simulation with mutation (Plantec et al., arXiv:2212.07906). Code: github.com/erwanplantec/FlowLenia @dce428c6b0 (JAX).

**Relevant visualization/analysis features.**
- Multi-species runs are colored by parameters ("colors code for parameters"). The heritable parameter map is the color channel, so lineage spread is visible directly. One cited run uses a 1024×1024 world, 144 initial creatures and 200k steps.
- The companion site serves a Colab notebook and MP4 videos (`grid_orig.mp4`, `grid_flow.mp4`) and shows food and environmental features (creatures lose mass unless they eat).
- Cited performance: 255 µs ± 3.11 µs per step on a Tesla T4 GPU at 128×128 with 1 channel and 10 kernels (paper, not measured here; not representative of CPU-only machines).
- **Evidence honesty.** The paper writes "species" in quotes and says plainly that "demonstrating the emergence of intrinsic evolutionary processes has been left out of the scope of this paper". It names evolutionary activity (Bedau & Packard) as a candidate measure for future work.

**Borrow.**
- Color by a heritable quantity. GODSEED's lineage color should be derived from `BirthEvent` ancestry (root-lineage id, or a genome-distance embedding from Engineer 2), not from behavior clusters.
- Say what was not shown: every GODSEED dashboard section needs a "not established" state.

**Avoid.** Reading takeover dynamics in color-coded video as selection. Spatial spread of a color can be drift or contagion; it needs the activity/null comparison (entries 3 and 13).

**URLs opened.** https://arxiv.org/abs/2212.07906 and https://arxiv.org/pdf/2212.07906 ; https://sites.google.com/view/flowlenia/ ; https://github.com/erwanplantec/FlowLenia (clone).

## 18. Sensorimotor Lenia and Leniabreeder

**What they are.** Sensorimotor Lenia (Hamon et al., Flowers team) learns CA rules whose creatures stay intact while navigating obstacles; it is published as a Distill-template article. Leniabreeder (Faldor & Cully, ALIFE 2024, arXiv:2406.04235) searches Lenia with quality-diversity (MAP-Elites and AURORA).

**Relevant visualization/analysis features.**
- Sensorimotor Lenia's "Interactive Demo" is WebGL2 (`getContext("webgl2")` in `public/gl.js`). The user draws obstacles with the mouse or touch; the creature is yellow and obstacles are blue. The demo sits next to "Reproduce in a Notebook". Robustness claims are tested against perturbation types not seen in training (moving "bullet" obstacles) and include failure cases ("a well placed perturbation can kill the creature").
- Leniabreeder: `analysis/visualize_me.py` plots MAP-Elites repertoires as Voronoi cells (QDax `get_voronoi_finite_polygons_2d`) colored by fitness. `analysis/aurora_population.html` is a three.js viewer (`three.module.js`, `OrbitControls`). The site says each soliton is placed at its descriptor, with the 6-D descriptor space projected to 3-D using t-SNE.

**Borrow.**
- The Sensorimotor Lenia demo is the closest existing match to GODSEED's control model. The user edits the environment (walls), never the creature, and watches the response. Barrier and hazard tools should copy its draw-and-watch feel.
- A QD-style "illumination" grid for the research lab. Axes are environment parameters (e.g. resource density × barrier fraction); cells show run-level outcomes across seeds.

**Avoid.** Treating t-SNE layouts as metric maps. Distill's t-SNE guide shows cluster sizes "mean nothing", inter-cluster distances "might not mean anything", and random noise can look clustered. Any GODSEED embedding view (e.g. message-context embeddings) needs a "layout only; distances not interpretable" label and a perplexity control.

**URLs opened.** https://developmentalsystems.org/sensorimotor-lenia/ ; https://github.com/flowersteam/sensorimotor-lenia (clone) ; https://leniabreeder.github.io/ ; https://arxiv.org/abs/2406.04235 ; https://github.com/maxencefaldor/Leniabreeder (clone) ; https://distill.pub/2016/misread-tsne/.

## 19. JaxLife

**What it is.** Lu et al. 2024 (arXiv:2409.00853): an open-ended ALife simulator in JAX. LSTM agents evolve by natural selection (weights inherited with perturbation), terraform, and program "robots" that can theoretically perform Turing-complete computation (README). Code: github.com/luchris429/jaxlife @28d97fe1b3.

**Relevant visualization/analysis features.**
- **Renderer.** `src/visualizer.py` renders each frame as a jitted, `vmap`ped per-pixel function. Each pixel takes the min distance to every agent and bot and blends terrain colors from energy and move-cost; the code's own docstring says "This also seems horrendously inefficient...". The GUI (`--gui`) blits frames into Pygame. In batch mode, every `RENDER_FREQ` outer iterations the scanned trajectory is written to MP4 (mediapy), the world state is saved with `jnp.save`, and the video is logged to W&B.
- **Analytics.** Per-step metrics are logged as W&B histograms and means. They include a "Kardashev score" (total energy used), action rates (push, hit, eat, reproduce), terrain-modification actions, and "saliency": the gradient of actions with respect to inputs, averaged over living agents, reported as `main/comm_saliency` to measure communication use.
- **Evidence vs interpretation.** The paper's section headings "Agriculture and Terraforming", "Tool-Use" and "Communication" rest on visual inspection of a run plus the metrics above (cited: one A100 GPU, 2^16 timesteps, 128 agents and 32 bots for the behavior section). The paper is careful in places: with 256 agents, communication saliency "remains relatively constant at near zero". But the behavior labels are not backed by controlled interventions.

**Borrow.**
- One `scan`-based trajectory per chunk, then render and log offline. This matches GODSEED's plan: the server streams snapshots and the client renders; it never re-simulates.
- Physical aggregate metrics (energy throughput, terrain change) as level-1/2 indicators.

**Avoid.**
- Gradient saliency as a player-facing "communication" indicator. It reads private policy internals, which the brief forbids in the renderer. It is also not evidence that messages carry information about the world. GODSEED's communication explorer should rely on observable statistics (symbol-context mutual information, listener behavior change after receipt) and on intervention tests in forked worlds (mute or shuffle signals).
- Behavior names in headings. "Agriculture" is level 4 until a forked-world experiment shows a functional benefit.
- Per-pixel distance rendering: O(pixels × agents).

**URLs opened.** https://arxiv.org/abs/2409.00853 ; https://arxiv.org/html/2409.00853v1 ; https://github.com/luchris429/jaxlife (clone; `src/visualizer.py`, `src/main.py`, `src/world/world.py`).

## 20. Neural MMO (v1.x Unity client, 2.0 web client, replays)

**What it is.** Suarez et al.'s massively multi-agent RL platform: tile grid, foraging, combat, professions, items, market.

**Relevant visualization/analysis features.**
- **Client history.** v1.3 used a Unity3D (C#) client that "follows a design shared by multiple MMOs: while the game state is a 2D tile grid, the client renders in full 3D with smooth animations", used "only for test-time visualization" (arXiv:2001.12004). NMMO 2.0 ships a web client at neuralmmo.github.io/client, "open-sourced by Parametrix.AI" (arXiv:2311.03736). The client repo (@4a16e927e3) is a Cocos Creator build (page title "Cocos Creator | NeuralMMO"), bundles `lzma.js`, and notes that older branches hold the Unity and THREE.js clients.
- **Overlays.** The platform paper (arXiv:2110.07594) describes an overlay API that renders 2D heatmaps inside the 3D client, such as the learned value function and aggregate exploration. In the environment code (@98b6bbdaa4), `nmmo/render/overlay.py` registers `Skills` and a `Counts` exploration map, with Counts commented out ("TODO: change population to team").
- **Streaming vs replay.** `render_client.py` notes "WebsocketRenderer has been renamed to DummyRenderer"; the live client call is commented out. `FileReplayHelper` appends one full packet per tick (`border`, `size`, `resource`, `player`, `npc`, `market`), stores the map once, writes `{map, packets}` as JSON (optionally LZMA), and pickles metadata (config, per-agent task, `event_log`, `event_stats`). `EventLogger` records coded events (EAT_FOOD, DRINK_WATER, GIVE_ITEM, PLAYER_KILL, LEVEL_UP, BUY_ITEM, …) as numeric rows.
- **Measured: cost of full-state-per-tick JSON replays**, using the sample replay shipped in the client repo. Command, run in `NeuralMMO__client/replays` with Python 3.12.3:
  ```
  python3 -c "import json,gzip,lzma; raw=open('replay_seed_5249.json','rb').read(); d=json.loads(raw); p=d['packets']; print(len(raw),len(p),len(p[1]['player']),len(gzip.compress(raw,6)),len(lzma.compress(raw,format=lzma.FORMAT_ALONE)))"
  ```
  Output: 6,592,201 bytes raw; 100 ticks; 64 players at tick 1; 297,912 bytes with gzip level 6; 93,119 bytes with LZMA. Per-tick size, from `python3 -c "import json,statistics; p=json.load(open('replay_seed_5249.json'))['packets']; s=[len(json.dumps(x)) for x in p]; print(int(statistics.mean(s)),max(s))"`: mean 65,795 bytes, max 93,541 bytes.

**Borrow.**
- An event log of typed codes plus numeric columns. This matches the `SimulationEvent` contract (`event_type` + `payload`); keep codes stable and versioned.
- Overlays as a named, registered plug-in type rather than ad-hoc drawing.

**Avoid.**
- Full-state JSON every tick. Per-tick JSON is about 70× larger than its LZMA form (measured above), and it repeats unchanged fields. GODSEED should use keyframes plus deltas in a binary columnar encoding with sequence numbers, as the brief requires.
- Value-function overlays presented as world facts. They show the model's belief and need private parameters. In GODSEED they could only be a labeled analytics layer (provenance: Engineer 2 model, checkpoint id), never a default.
- Letting the live-streaming path rot. Neural MMO's websocket renderer became a stub. GODSEED should test live streaming and replay with the same decoder.

**URLs opened.** https://neuralmmo.github.io/ (JS shell, little text) ; https://neuralmmo.github.io/beta/ ; https://neuralmmo.github.io/client/ (HTML shell via curl) ; https://github.com/NeuralMMO/client (clone) ; https://github.com/NeuralMMO/environment (clone) ; https://arxiv.org/abs/2311.03736 ; https://arxiv.org/html/2110.07594 ; https://arxiv.org/html/2001.12004v2.

## 21. Melting Pot

**What it is.** DeepMind's MARL generalization suite (github.com/google-deepmind/meltingpot @bc456f694a; Melting Pot 2.0, arXiv:2211.13746). It is built on DMLab2D, a layered grid of "pieces" with string states and Lua callbacks.

**Relevant visualization/analysis features.**
- **Scenario structure.** A scenario is a substrate plus a background population of held-out bots. The focal population fills the remaining slots. "Resident" mode has focal players in the majority; "visitor" mode the reverse. The primary metric is focal per-capita return. Scenario configs carry descriptions and tags such as `convention_following`.
- **Render state.** Substrates expose a global `WORLD.RGB` observation separate from each player's partial RGB view. DMLab2D lets the user set layer render order (docs/concepts.md).
- **Evaluation pipeline.** `utils/evaluation/evaluation.py` wires reactivex observables into return subjects split by focal and background players. `VideoSubject` writes one webm per complete episode and "discards interrupted recordings". `notebooks/evaluation_results.ipynb` min-max normalizes focal per-capita return per scenario across algorithms and runs and plots annotated seaborn heatmaps. The 2.0 report uses "exploiter" and "random" MAPLAs as rough upper and lower bounds, and warns they "do not always operate entirely as intended".

**Borrow.**
- Separate "the world" from "the probe". GODSEED experiments should name a substrate (world config), a manipulation (intervention schedule), and an evaluation (metric plus detector) as distinct, versioned objects.
- Normalization against labeled baselines (random policy, scripted baseline), always shown alongside raw values. The brief allows baseline policies only when labeled.
- A resident/visitor-style transplant test is the strongest validation for a "convention" (e.g. a symbol-meaning mapping). It needs moving agents between forked worlds, which is an Engineer 1/2 capability. List it as a contract request.

**Avoid.** Normalized-only heatmaps. Min-max scores hide absolute magnitude and baseline failures; always keep raw values in a tooltip.

**URLs opened.** https://github.com/google-deepmind/meltingpot (clone; README, docs/concepts.md, `meltingpot/utils/evaluation/*`, `configs/scenarios/__init__.py`, notebook) ; https://arxiv.org/abs/2107.06857 ; https://arxiv.org/abs/2211.13746 ; https://arxiv.org/html/2211.13746v6.

## 22. XLand-MiniGrid and AdA

**What they are.** XLand-MiniGrid (arXiv:2312.12044; github.com/dunnolab/xland-minigrid @0d306d1414) is a JAX meta-RL grid world with production rules and goals arranged as task trees. AdA (DeepMind, ICML 2023) is the adaptive agent trained in 3-D XLand.

**Relevant visualization/analysis features.**
- XLand-MiniGrid's RGB renderer is explicitly host-side: "WARN: will NOT work under jit and needed for debugging/presentation mainly". Tiles are rendered once and memoized with `functools.cache`, supersampled for anti-aliasing, and the agent's field of view is highlighted through `get_highlight_mask`. There is also a text renderer. The README warns that RGB observation wrapping "will affect speed greatly".
- The paper's figures draw rule trees (goal at root, production rules below) and the optimal path for a sampled task, and report the 20th score percentile.
- The AdA site publishes "unedited recordings of the full episodes" behind its results reel. It says they "represent 'common behavioural patterns' … and should not be interpreted as representative of the agent behaviour in every episode", and adds evaluation tasks it "intentionally selected" as ones "that AdA cannot solve or shows little adaptation".

**Borrow.**
- Memoized sprite and tile atlases with FOV highlighting. In GODSEED's inspector, show the selected agent's observation window as an outline on the map.
- Low-percentile reporting. Civilization dashboards should show the distribution across worlds (median and 20th percentile), not just the best world.
- AdA's disclosure style should become a UI rule. Any highlight reel or "notable event" clip carries "selected by: <rule>; N of M runs" and links to the unedited segment and to failures.

**Avoid.** Rendering inside the simulation's jitted path.

**URLs opened.** https://arxiv.org/abs/2312.12044 ; https://arxiv.org/html/2312.12044 ; https://github.com/dunnolab/xland-minigrid (clone) ; https://arxiv.org/abs/2301.07608 ; https://sites.google.com/view/adaptive-agent/.

## 23. Growing Neural Cellular Automata (Distill) as an interaction exemplar

**What it is.** Mordvintsev et al., Distill 2020: learned CA rules that grow and regenerate a target image.

**Relevant visualization/analysis features.**
- The top-of-page demo lets the reader erase part of the pattern ("Click or tap the image to erase…") and place a seed (double-click). It has speed and model-type controls. The authors first built a TensorFlow.js playground, then reimplemented the model in WebGL/GLSL with all parameters and activations quantized to 8 bits.
- The article states the consequence: quantization "was not accounted for during training" and causes "slight differences in models' behaviours between the online demo and the Python version".
- Every image has a "Recreate in Colab" button linking to the notebook cell that produced it.

**Borrow.**
- Per-figure provenance. Every GODSEED chart and claim card links to the exact query, dataset hash and command that produced it.

**Avoid.** A client-side approximation of the simulator. The NCA article documents that a re-implemented demo diverges from the reference. GODSEED's client must never step the world; interpolation is cosmetic and is labeled as such in debug views.

**URLs opened.** https://distill.pub/2020/growing-ca/.

## 24. Craftax renderer (optional)

**What it is.** An RL environment written in JAX that "reimplements and significantly extends" Crafter's mechanics (github.com/MichaelTMatthews/Craftax @d8499d3da0).

**Relevant visualization/analysis features.** `craftax/renderer.py` provides symbolic, pixel (`make_craftax_pixel_renderer`) and text renderers, plus a glyph renderer in `glyph_renderer.py`. The README says the first rendered frame can take about 30 s while JAX compiles. Its known-issues list includes a symbolic-renderer bug before 1.7.0 in which "mobs that were off-screen were rendered on-screen" and some on-screen mobs were invisible.

**Borrow.** Golden tests that compare renderer output with authoritative state. The Craftax bug is exactly the kind a decoder/renderer diff test catches.

**Avoid.** Renderers that double as observation functions. GODSEED's renderer is presentation only, and observations come from the simulation.

**URLs opened.** https://github.com/MichaelTMatthews/Craftax (clone, README, `renderer.py`).

## 25. Evolutionary activity plots (Bedau and Brown 1999; Bullock and Bedau 2006)

**What it is.** The ALife-native way to visualize adaptive significance. Each component (genotype, allele) has an activity counter that grows with its concentration over time. Plotting all counters against time gives "waves". Adaptively significant components rise far above the levels in a neutral analogue.

**Relevant visualization/analysis features.**
- Wave semantics (Bedau & Brown 1999). A wave's slope at time t equals the genotype's concentration; waves terminate on extinction; new waves appear at a rate proportional to the mutation rate. In their Evita comparison, the highest waves in the normal model are "three orders of magnitude higher" than in the neutral analogue, with the y-axes set roughly comparable (cited).
- The neutral model (Bullock & Bedau 2006): record the time of every birth and death in the system, impose the same events on the neutral copy, but "choose who reproduces or dies at random". Subtract the neutral activity.
- Stated limitations: hard to apply when genotype-phenotype mapping is epistatic or developmental; with continuous-valued genes "equivalence between genotypes becomes a matter of degree".

**Borrow.** An activity-wave panel in the genealogy explorer, computed against a shadow or lockstep world when one exists and labeled "unnormalized" when not.

**Avoid.** Applying genotype-level activity directly to GODSEED's continuous neural weights. The taxonomic unit must be defined explicitly, for example as clade from `BirthEvent` ancestry, or as a genome-distance cluster from Engineer 2. Show the choice in the UI.

**URLs opened.** https://people.reed.edu/~mab/publications/papers/vis_gtypes_alifejournal.pdf ; https://people.reed.edu/%7Emab/publications/papers/bullock.bedau.ALJ06.pdf.

## 26. Phylogeny and open-endedness tooling: ALife phylogeny standard, phylotrackpy, Empirical, MODES

**What it is.** The Ofria/Dolson ecosystem for tracking and measuring ancestry in digital evolution.

**Relevant visualization/analysis features.**
- **ALife Phylogeny Standard.** Required columns `id` (non-negative int) and `ancestor_list`; conventional `origin_time` and `destruction_time`; extra columns allowed. Taxa can be individuals, genotypes or phenotypes.
- **phylotrackpy** (docs v0.2.4; clone @f37c2a0bf2) wraps Empirical's C++ Systematics manager. The user supplies a function defining the taxonomic unit. By default it prunes to extant taxa and their ancestors (`store_outside`); it can `remove_before` a time (with a warning that topology metrics suffer); it writes snapshots in the standard format; and it points to `hstrat` for distributed, approximate tracking.
- **Empirical** (JOSS 2024; clone @56d1679efa) has Emscripten web widgets (`emp/web`: Canvas, Table, Animate, color_map) and D3 wrappers (`emp/web/d3`: axis, histogram, layout, scales), plus `Evolve/Systematics.hpp` and `Evolve/OEE.hpp`.
- **MODES** (Dolson et al., Artificial Life 25(1), 2019) measures change, novelty, complexity and ecological potential as a hierarchy of open-endedness. It notes that Bedau-style shadow runs are informative but hard to implement, and proposes a phylogeny-based persistence filter instead. [Detail of the filter definition beyond the abstract and introduction is unverified: the MIT Press full text returned 403 to scripted access; the reader view truncated it.]

**Borrow.**
- Export genealogy in the ALife standard. A direct mapping from `BirthEvent` (`offspring_id`→`id`, `parent_id`→`ancestor_list`, tick→`origin_time`, death event tick→`destruction_time`) makes GODSEED data readable by existing tools.
- Pruning to extant lineages plus their ancestors as the default view, with an explicit "include extinct" toggle and a memory budget.
- MODES' change → novelty → complexity → ecology hierarchy as dashboard structure. Show "change" before claiming "novelty".

**Avoid.** Hiding the choice of taxonomic unit; every phylogeny view must name it.

**URLs opened.** https://alife-data-standards.github.io/alife-data-standards/phylogeny.html ; https://github.com/alife-data-standards/alife-std-dev-python ; https://phylotrackpy.readthedocs.io/en/latest/ ; https://github.com/emilydolson/phylotrackpy (clone) ; https://github.com/devosoft/Empirical (clone) ; https://joss.theoj.org/papers/10.21105/joss.06617.pdf ; https://direct.mit.edu/artl/article/25/1/50/2915/The-MODES-Toolbox-Measurements-of-Open-Ended (truncated) ; https://github.com/emilydolson/MODES-toolbox-paper ; https://pubmed.ncbi.nlm.nih.gov/30933626/.

## 27. MAP-Elites archive plots

**What it is.** Mouret & Clune (arXiv:1504.04909): an archive holding the best solution per cell of a user-chosen feature space, to "illuminate" how performance is distributed across it.

**Relevant visualization/analysis features.** The canonical view is a 2-D grid or Voronoi heatmap of elite fitness; Leniabreeder's `visualize_me.py` draws the Voronoi form, with empty cells left white and filled cells colored by fitness. Empty cells are informative: they show what was never reached.

**Borrow.** The world-sweep grid for research lab mode (entry 6). Show empty and unexplored cells explicitly, distinct from "explored, no effect".

**Avoid.** Interpolating between cells. Each cell is a set of independent runs; show n per cell.

**URLs opened.** https://arxiv.org/abs/1504.04909 ; https://github.com/maxencefaldor/Leniabreeder (clone).

## 28. ADDED: deck.gl ScatterplotLayer and performance guide

**What it is.** A WebGL/WebGPU data-visualization framework. Included because GODSEED needs to know what large-instance rendering budgets look like in a browser.

**Relevant visualization/analysis features.** The ScatterplotLayer docs show a WebGPU-supported badge. The performance guide states (cited, hardware-dependent) that layers like ScatterplotLayer render "fluidly at 60 FPS during pan and zoom operations up to about 1M" items, dropping to 10-20 FPS near 10M. Chrome caps single allocations at 1 GB, so most layers crash during GPU buffer generation "somewhere between 10M and 100M items". Changing `data` regenerates all GPU buffers, "multiple seconds for multi-million item layers". `updateTriggers` limits recomputation to the changed attributes. Accessors are compiled into typed arrays (e.g. `4 * data.length` for colors).

**Borrow.**
- Attribute-level invalidation. Positions change every tick; lineage color changes rarely; selection changes on click. Keep them as separate typed-array attributes in PixiJS (ParticleContainer or instanced mesh) and update only what changed.

**Avoid.** Treating these figures as GODSEED's. They are deck.gl's claims on GPU hardware; our dev machines have no GPU, so browser FPS measured here is software-rendered and must be reported as such.

**URLs opened.** https://deck.gl/docs/api-reference/layers/scatterplot-layer ; https://deck.gl/docs/developer-guide/performance.

## 29. ADDED: Mesa (SolaraViz) and Agents.jl (Makie) interactive ABM viz

**What they are.** The mainstream Python and Julia agent-based modeling frameworks' built-in interactive viewers.

**Relevant visualization/analysis features.**
- Mesa: `SolaraViz` (Solara, "a pure Python, React-style" framework) with `SpaceRenderer` backends (matplotlib default, altair) and plot components bound to the model's DataCollector. Step, play and pause controls plus a "render interval". Parameters are exposed as sliders.
- Agents.jl's `abmplot`: `add_controls=true` turns it into an interactive app with step, run and reset. A `dt` slider sets how many model steps run per plot update, and `sleep` sets the delay between updates. `heatarray` overlays a model matrix as a heatmap. `adata`/`mdata` drive live data plots; `abmexploration` combines both.

**Borrow.**
- Agents.jl's `dt`-per-frame control is the simplest correct decoupling of tick rate from frame rate. Expose "ticks per rendered frame" as a visible control in the time bar.
- Generate environment controls from the server's OpenAPI schema for supported interventions, as Mesa generates sliders from parameter specs.

**Avoid.** The single-process design in which the viewer drives the model's `step`. GODSEED's backend is authoritative and the client only requests.

**URLs opened.** https://mesa.readthedocs.io/latest/tutorials/6_visualization_basic.html ; https://mesa.readthedocs.io/latest/tutorials/visualization_tutorial.html (404) ; https://juliadynamics.github.io/Agents.jl/stable/examples/agents_visualizations/.

## 30. Optional evolution sims: Evolution by Keiwan; skipped items

**Evolution (Keiwan).** **What it is:** a Unity creature-builder (HTML5, Windows, macOS) in which a neural network plus a genetic algorithm learn locomotion tasks. **Relevant features:** the itch.io page describes itself as "more of a sandbox simulator demonstrating basic machine learning than a real game" and puts "learn" in quotes. **Borrow:** that candor in copy. **Avoid:** nothing specific verified. **URLs opened:** https://keiwan.itch.io/evolution.

Not covered, and why: Biogenesis and Primer's evolution videos (optional; no primary source opened this session); Nicholas Guttenberg's open-endedness visualizations (no primary source located or opened; [unverified]); The Bibites (part A).

---

## Synthesis, part B: what the GODSEED client should take

**Renderer.**
- Keep the Neural MMO and Avida-ED split: the authoritative grid lives server-side, and the client is a presentation layer fed by typed, versioned messages. Decode them in a Web Worker as Avida-ED does, so the main thread only touches GPU buffers.
- Stream keyframes plus deltas in a binary, columnar encoding with sequence numbers. The measured Neural MMO sample (65.8 KB of JSON per tick for 64 agents; 6.59 MB raw vs 93 KB with LZMA for 100 ticks) shows that full-state JSON is the wrong default.
- Hold instance attributes as separate typed arrays (position, lineage color, selection, visual state from `agent_visual_states`) with attribute-level invalidation in the deck.gl style.
- Expose "ticks per frame" as a visible control (Agents.jl `dt`).
- Interpolation is cosmetic only; the client never steps the world (NCA Distill shows why).
- Golden-image or state-diff tests catch Craftax-style off-screen rendering bugs.

**Inspector.**
- Lead with Polyworld's "reality check": the selected agent's actual observation window (outlined on the map, XLand-MiniGrid style) and its received signals, all from the `Observation` contract.
- Show physical state and an event history; that is level-1 evidence.
- Default sampling is random or stratified, not "top fittest".
- An Avida-ED-style precomputed snapshot array lets users scrub through one agent's life without touching live state.
- No neural internals, saliency or value maps in the player-facing inspector. If Engineer 2 exposes them later, they go in a separately labeled analytics panel with model and checkpoint provenance.

**Genealogy/phylogeny explorer.**
- Build from `BirthEvent` and export in the ALife Phylogeny Standard.
- Default to extant lineages plus their ancestors (phylotrackpy pruning), with an "include extinct" toggle and a memory budget.
- Always display the taxonomic unit in use (individual, clade, genome cluster); Bedau's limitations make this mandatory for continuous genomes.
- Add an evolutionary-activity panel, normalized against a lockstep or shadow world when one exists (Polyworld, Bullock & Bedau) and explicitly marked "unnormalized" otherwise.
- Present MODES-style change → novelty → complexity → ecology indicators as a hierarchy.

**Communication explorer.**
- Level 1: symbol counts, emitter and receiver positions, delivery range (from the contract's `received_signals` semantics).
- Level 2: symbol-context statistics with null distributions (shuffled symbols).
- Level 3: intervention results from forked worlds (signals muted, shuffled or delayed), with Melting Pot-style transplant tests if Engineers 1/2 add the capability.
- Gradient saliency (JaxLife) is not admissible evidence of meaning.
- Embedding views carry the Distill t-SNE caveats.

**Field overlays.**
- Use Lenia's stage panels as the model: authoritative fields (terrain, resources, moisture, temperature) are visually distinct from derived analytics fields (density, depletion, trail heat, exploration counts as in the Neural MMO `Counts` overlay).
- Each overlay carries a source tag, the tick it was computed at, and a legend.
- Model-belief overlays (value functions) are off by default and labeled as model output.

**Research lab mode.**
- Experiments are versioned triples of substrate, manipulation and evaluation (Melting Pot). The unit is the world: N seeds per condition, with paired controls.
- Default controls: a matched null world (Polyworld lockstep, Bedau neutral analogue) and a labeled random or scripted baseline.
- Plots: thin per-run lines with a heavy mean, and median plus 20th-percentile summaries (XLand-MiniGrid).
- Environment-parameter sweeps appear as a MAP-Elites-style grid that shows n per cell and keeps unexplored cells visible.
- Replay offers both "exact replay" and "natural variation" (Avida-ED's two modes).
- Every chart has a "recreate" link to its query and command (NCA Distill), and synthetic data shows a SYNTHETIC watermark driven by `data_label`.
- Knockout-style validation on forked checkpoints (Avida `ANALYZE_KNOCKOUTS`) is how a pattern is promoted to level 3.

**Anti-patterns to forbid in review.**
1. Behavior names as headings or labels without a detector and a control (JaxLife's "Agriculture", Polyworld 1994's unanalyzed behaviors, Lenia's taxonomy presented as system output).
2. Model internals presented as world facts (value-function heatmaps, saliency).
3. Curated clips without a selection rule. Copy AdA's disclosure and link to the unedited footage and to failures.
4. Normalized-only scores.
5. Distances read off t-SNE-style layouts.
6. Client-side re-simulation or approximation.
7. Full-state-per-tick JSON as the transport.
8. Browser-only persistence of experiments.
9. Default attention steered to "fittest" individuals, or color takeovers shown without a null comparison.

## Combined adoption checklist

The two syntheses above overlap on purpose; this is the deduplicated list the Engineer 3 threads should implement against, with the source systems that justify each line. Thresholds live in [implementation_plan.md](implementation_plan.md).

| Area | Adopt | Source systems | Never do |
|---|---|---|---|
| Renderer invariant | Every drawn effect maps to a logged event or snapshot field: signal pulses only from `emit`, transfer arcs only from `give`, trails only from stored positions | SimCity 2013 GlassBox claim that nothing on screen is ambience (§6), Neural MMO (§20), Avida-ED worker boundary (§13) | Ambience that implies behaviour nobody logged |
| Overlays | One hotkeyed field overlay at a time with a legend, source tag and computed-tick stamp; an intervention brush previews the field it changes; all overlays available from tick 0 | Oxygen Not Included (§7), SimCity context overlays and Micropolis Dynamic Filter (§6) | Research- or progress-gated overlays (ONI's research gates) |
| Inspector | Read-only; leads with what the agent actually perceived from the `Observation` contract (view frustum outlined on the map, symbols as neutral glyphs 0–15); physical state plus event history; precomputed per-agent trace for scrubbing | Black & White epistemic framing (§5), Polyworld reality check (§15), XLand-MiniGrid view outline (§22), Avida-ED organism trace (§13) | Editable monitors (NetLogo §11), model internals or value maps shown as world facts |
| Event feed | One append-only feed, four evidence badges (L1 row link, L2 statistic + null + p, L3 fork/ablation + replicates + effect size, L4 user-authored and visually distinct); SYNTHETIC ribbon from `data_label` | Dwarf Fortress reports (§2), Victor's explainable-model postscript (§10), RimWorld alert/report split (§3) | A second "narrative" feed with a different truth, curated clips without a selection rule |
| History/legends | Hypertext entity pages over the Parquet log queried with DuckDB (agent, lineage, region, intervention, checkpoint, branch, candidate community); dry chronology; prose summaries only as L4 notes | Dwarf Fortress Legends mode (§2), WorldBox world history (§1) | Invented civilizations, religions, kingdoms or chronicles |
| Genealogy | Exact trees from `BirthEvent.parent_id`, keyed on `agent_id` (never the reused slot); extant lineages plus ancestors by default with an include-extinct toggle; taxonomic unit always named; ALife Phylogeny Standard export | Species ALRE (§8), The Bibites (§9), phylotrackpy and the ALife phylogeny standard (§26) | Groupings above parent-child shown without an L2 label and threshold |
| Time and branching | Pause/step/accelerate where speed changes cadence only; checkpoints as the undo unit; forks with declared intervention diffs; explicit "exact replay vs natural variation" choice; synchronized tick axis for side-by-side worlds | NetLogo BehaviorSpace (§11), WorldBox hourglass (§1), Avida-ED freezer and replay modes (§13) | Speed that changes simulation semantics; hidden RNG differences between branches |
| Research lab | Experiment as a versioned (substrate, manipulation, evaluation) triple; world/run the unit; N seeds per arm with paired controls; per-run thin lines plus heavy mean; MAP-Elites grid for parameter sweeps with n per cell and empty cells visible | Melting Pot (§21), XLand-MiniGrid summaries (§22), MAP-Elites (§27), BehaviorSpace (§11) | Normalized-only scores, single-world p-values, curated successes |
| Storyteller/pacer | Only backend-validated `WorldIntervention` rows; open-loop schedule fixed in advance and identical across compared branches unless the pacer is the treatment; off by default in Genesis | RimWorld storytellers as a cautionary design (§3) | Adaptive hidden difficulty (RimWorld's adaptation factor) or any agent-directed power (WorldBox Spite/Friendship §1, Black & White slap §5) |
| Modes | Genesis: worldgen-as-spectacle, live history, follow-one-agent onboarding, no goals beyond L1 milestones. Sandbox: environmental brushes only, every action recorded and replayable. Parallel Worlds: fork/compare as the only route to L3 badges, with n and minimum detectable effect shown | Species ALRE (§8), WorldBox (§1), BehaviorSpace (§11), Case's Place Your Bets (§10) | Scripted progression, evolve buttons, achievement gates (Spore §4, WorldBox achievements, Thrive §12) |

Two lessons cut across every row. First, the honest default is *boring and true*: population, birth, death, migration, transfer and lineage facts are always available at L1, while communicative, social, technological and cultural claims are rare, tested findings that arrive with a null model and a replicate count. Second, anything the client computes locally must be a view of authoritative state, never a second opinion about it: the client never steps the world, never approximates it for display beyond documented interpolation, and never persists experiments in the browser only.
