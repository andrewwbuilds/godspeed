# GODSEED Engineer 2: Literature Review

Status: Phase 1 research document (brief §2 step 3, §3). It covers every work required by brief §3 and the crew request, plus essential additions. No GODSEED experiments have been run. Every statement about GODSEED is a **Proposed** direction unless it is labeled otherwise.

## How to read this document

- The review is in five parts, each written by one reviewer against original sources: **A** environments and worlds; **B** RL and evolution algorithms; **C** open-endedness, quality-diversity and artificial life; **D** emergent communication; **E** social learning and cultural evolution.
- Each work has the same fields: Citation · Problem formulation · Environment assumptions · Architecture · Learning algorithm · Reward design · Demonstrated emergent behaviors / key results · Evaluation methodology · Limitations · Applicable to GODSEED · Verification. Brief entries merge some fields.
- **Established:** a result shown in the cited paper. **Proposed:** our inference, or the authors' future work.
- **Verification policy.** Every URL listed under a work's *Verification* field and in the per-part reference lists was actually opened during this review (arXiv abstract/HTML/PDF, publisher or proceedings page, GitHub repository). Numbers are quoted only where the reviewer saw them in the source. Anything taken from memory or from behind a paywall is marked **UNVERIFIED** inline (77 inline markers across the parts; a few of them read "UNVERIFIED: none", meaning nothing was left unverified for that work). Typical unverified items: book contents beyond publisher pages (Sugarscape, Mesoudi 2011, Tomasello 1999), paywalled journal full texts (Bedau & Packard 1992, Derex et al. 2013, Lehman & Stanley 2011 body text), exact hyperparameters from unread appendices, and some venue page ranges.
- The integrator spot-checked a sample of claims against the arXiv PDFs: the Neural MMO 2.0 "overly broad survival objective" quote, Lowe et al.'s CIC < 1.02·min(CIC) result, and Ndousse et al.'s social-learning finding. The last one was corrected to the paper's wording: "in most circumstances" rather than "never".
- Duplicates: PolyWorld and JaxMARL are reviewed once (Part A), with pointers in Parts B and C.

## Coverage index

| Brief §3 / crew item | Where |
|---|---|
| JaxLife | A §1 |
| Neural MMO, Neural MMO 2.0 (+ PufferLib) | A §2 |
| JaxMARL | A §3 (pointer in B §22) |
| Baker et al., Emergent Tool Use from Multi-Agent Autocurricula | A §4 |
| Melting Pot 1 / 2 | A §5 |
| Craftax (+ Crafter, added) | A §6 |
| XLand, AdA, XLand-MiniGrid | A §7a–c |
| Sugarscape | A §8 |
| PolyWorld | A §9 (pointer in C §20) |
| PPO, 37 implementation details, What Matters in On-Policy RL | B §1–3 |
| IPPO (de Witt et al. 2020) | B §4 |
| MAPPO (Yu et al. 2022) | B §5 |
| Recurrent RL: R2D2, recurrent PPO practice (CleanRL, PureJaxRL), Ni et al. 2022, POPGym, S5 in RL, GTrXL | B §6–11 |
| PBT, Capture the Flag / FTW | B §12–13 |
| OpenAI-ES, Deep GA, evosax | B §14–16 |
| PureJaxRL / DPO | B §17 |
| Hybrid RL + evolution: ERL, CEM-RL, Hinton & Nowlan (Baldwin), Fernando et al. 2018 (added) | B §18–21 |
| POET, Enhanced POET | C §1–2 |
| MAP-Elites, QD (Pugh et al.), QDax | C §3–5 |
| Novelty search, minimal criterion coevolution | C §6–7 |
| Avida, Lenski et al. 2003, Tierra | C §8–10 |
| Bedau activity statistics, Open problems in ALife | C §11–12 |
| Taylor et al. 2016 OEE, Soros & Stanley Chromaria | C §13–14 |
| Lenia, Flow-Lenia | C §15–16 |
| Clune AI-GAs; Hughes et al. 2024 open-endedness definition | C §17–18 |
| MODES toolbox (added) | C §19 |
| Foerster et al. 2016 (RIAL/DIAL), CommNet | D §1–2 |
| Lazaridou et al. 2017; Lazaridou & Baroni 2020 survey | D §3a–b |
| Mordatch & Abbeel 2018; Kottur et al. 2017 | D §4–5 |
| Lowe et al. 2019, pitfalls of measuring emergent communication | D §6 |
| Jaques et al. 2019, social influence | D §7 |
| Eccles et al. 2019, biases for emergent communication | D §8 |
| Chaabouni et al. 2020 compositionality; Chaabouni et al. 2022 at scale | D §9a–b |
| EGG toolkit; Cao et al. 2018 negotiation | D §10–11 |
| Li & Bowling 2019; Lazaridou et al. 2018; IC3Net (added) | D Added A–C |
| Ndousse et al. 2021, emergent social learning | E §1 |
| Bhoopchand et al. 2023, cultural transmission | E §2 |
| Borsa et al., observational learning | E §3 |
| Tomasello ratchet (Tomasello et al. 1993; Tennie, Call & Tomasello 2009) | E §4a–b |
| Kirby iterated learning (2008; reviews 2014/2015); Ren et al. 2020 neural iterated learning | E §5a–c |
| Mesoudi & Thornton 2018; Mesoudi 2011 | E §6a–b |
| Boyd & Richerson 1985; Henrich 2004 (Tasmania) | E §7 |
| Leibo et al. 2019 autocurricula manifesto; Cook et al. 2024 generational intelligence | E §8a–b |
| Caldwell & Millen 2008; Derex et al. 2013; Laland 2004 (added) | E A1–A3 |
| Statistical methodology (Agarwal et al. 2021 rliable, arXiv 2108.13264; Colas et al. 2018, arXiv 1806.08295; Henderson et al. 2018, arXiv 1709.06560): opened by the integrator and used in implementation_plan.md §0 | — |

Crew-request items not given a dedicated section: Lenia/Flow-Lenia are brief entries (C §15–16). "Recurrent model-free RL can be a strong baseline" is Ni et al. 2022 (B §8).

## Cross-cutting synthesis for GODSEED

**What is established.**
1. **Survival-only objectives are precedented, and so are their degenerate equilibria.** Neural MMO v1 trains on a per-tick alive reward. Crafter/Craftax use health-change rewards. JaxLife and PolyWorld use selection with no RL reward. Neural MMO 2.0's authors report that an "overly broad survival objective … invariably promotes dominant strategies" (A §2). GODSEED's reward design is defensible, but the reward-hacking audit is mandatory (risk_register §B).
2. **Recurrent PPO with independent learners and shared parameters is a strong, simple baseline,** provided implementation details are right (B §1–5, §7–9). Hidden-state handling dominates: zero or inherited init, reset at episode boundaries (for GODSEED, at every birth and death in a slot), stored state at chunk starts, chunked BPTT. GRU is the best general-purpose memory model in POPGym (B §9). S5 beats GRU on long-memory tasks on GPU (B §10).
3. **Emergent communication does not appear by default under individual rewards.** Positive results share rewards, pass gradients between agents, or add communication-specific rewards (D synthesis; Foerster 2016, Mordatch & Abbeel 2018, Jaques 2019, Eccles 2019). Self-interested agents with cheap talk mostly fail to ground symbols (Cao et al. 2018, D §11). **Prediction for GODSEED (proposed):** most runs stay silent or babble, so Experiment 2 must report the proportion of runs with functional communication, with confidence intervals.
4. **Measurement is the main scientific risk for communication claims.** Lowe et al. 2019 (D §6) show that a shared trunk with separate action and message heads, which is GODSEED's architecture, yields speaker-consistency MI even when listeners ignore messages. Only interventional metrics (one-step CIC) were rated both necessary and sufficient for positive listening. Test-time channel removal must be paired with a no-channel arm trained from scratch.
5. **Social learning needs conditions.** It appears when solo exploration is costly, partial observability makes others informative, and a representational bias is present. Agents trained beside experts become dependent unless experts drop out (E §1–2). Cumulative culture needs the naive-learner-without-experts control and the zone-of-latent-solutions test (E §4b, §6a). Inherited weights are not culture (E synthesis).
6. **Open-ended systems that keep innovating have a co-changing source of challenge** (coevolution, organisms as each other's environment). Fixed environments plateau (C synthesis). Claims need neutral/shadow baselines and persistence filters (Bedau; MODES) and an explicit observer (Hughes et al. 2024).
7. **The headline emergent results used very large GPU/TPU budgets** (hide-and-seek, XLand, AdA, FTW; A §4, §7; B §13). End-to-end JAX pipelines (PureJaxRL, JaxMARL, Craftax, XLand-MiniGrid, evosax) are the pattern for small compute, but their speedups were measured on accelerators. CPU throughput has to be measured, not assumed (B synthesis).

**What is proposed (to be tested by GODSEED, not claimed).**
- Fixed agent slots with alive masks and per-slot resets are a workable answer to the variable-population problem that JaxMARL names as a known difficulty (A §3). Correctness is tested with fixtures (implementation_plan Phase 1–2).
- Birth/death slot reuse may act as the learner-turnover pressure that iterated-learning and ease-of-teaching studies associate with more structured protocols (D Added A; E §5). This holds only if newborns acquire signals socially rather than through weights.
- QD/MAP-Elites archives over behavioural descriptors can be used to **measure** behavioural diversity across runs without rewarding any target behaviour (C §3–5).
- Selection-only (minimal-criterion) dynamics in-world, as in PolyWorld, JaxLife and Chromaria, are the evolution-only arm. Hybrids test Baldwinian and Lamarckian effects (B §20–21).

How these findings shape the design: [architecture_comparison.md](architecture_comparison.md), [risk_register.md](risk_register.md), [implementation_plan.md](implementation_plan.md).

## Part A: Environments and worlds for open-ended multi-agent learning

**Cluster synthesis (what this tells GODSEED).** (1) Survival-only reward is precedented: Neural MMO v1 trains on r=1 per tick alive, Crafter/Craftax use ±0.1 per health point, and JaxLife and Polyworld run with no RL reward at all, only selection. So GODSEED's "survival utility + bounded energy change − death penalty" is well supported. Neural MMO 2.0, though, reports that an "overly broad survival objective … invariably promotes dominant strategies", so expect degenerate equilibria and measure for them. (2) No work in this cluster demonstrates *causally verified* emergent communication in a survival world. JaxLife only shows rising gradient-based "communication saliency" (correlational), and Polyworld's visual signalling channel was never shown to be used. GODSEED's interventions (shuffle, substitute, delay, remove) fill a real gap. (3) The engineering pattern that works on small compute is end-to-end JAX: env + PPO/RNN jitted and vmapped over worlds/seeds (JaxMARL, Craftax, XLand-MiniGrid, JaxLife). JaxMARL names a *variable number of agents* as a known difficulty. GODSEED's fixed slots + alive masks + slot reuse is the standard workaround, but it needs careful hidden-state and advantage resets at birth/death boundaries. (4) The headline emergent results (hide-and-seek, XLand, AdA) required 10^8–10^10+ frames on GPU/TPU clusters. A 4-vCPU budget needs small worlds, symbolic observations, and modest claims. (5) For evaluation, borrow Melting Pot's focal/background scenarios and universalization, XLand/AdA's low-percentile (10th/20th) normalized scores, Baker et al.'s behavioral phase statistics, and JaxMARL's IQM over independent runs.

---

### 1. JaxLife: An Open-Ended Agentic Simulator (Lu, Beukman, Matthews, Foerster, 2024)

**Citation** — C. Lu, M. Beukman, M. Matthews, J. Foerster. "JaxLife: An Open-Ended Agentic Simulator." arXiv:2409.00853 (cs.AI, cs.NE), submitted 1 Sep 2024; DOI 10.48550/arXiv.2409.00853. Repo: https://github.com/luchris429/JaxLife. Venue: arXiv preprint (UNVERIFIED: any later conference/ALIFE proceedings version).

**Problem formulation** — An artificial-life simulator for evolving agents that "accumulate open-ended culture and technologies across generations", at a higher level of abstraction than physics/chemistry ALife. Agents interact with programmable robots that can perform Turing-complete computation.

**Environment assumptions** — Grid terrain. Each cell has energy, an energy-gain rate, per-action costs and an information bit (bots can read/write it; agents cannot). A Perlin-noise "weather/climate" drifts slowly, and cells regress toward a base state, so changes persist longer in low-energy regions. Agents have continuous (x,y) position, spend energy on every action, age (older agents need more energy), and observe terrain around them plus the N closest agents and bots. Messages are real-valued vectors: each agent has a *self-message* it controls and an *other-message* set by others; sending pushes the self-message to the closest agents. Robots do not evolve, use no energy, update several times per agent step, and are reprogrammed by received messages. All of it is written in JAX.

**Architecture** — Separate encoders for agents, bots and terrain (1×1 conv + FC). Entity embeddings go through self-attention, then cross-attention with the agent's own embedding, are concatenated with terrain features, and feed an **LSTM** that outputs an action vector (MOVE_X/Y, EAT, PUSH, HIT, REPRODUCE, TERRAFORM, message, …).

**Learning algorithm** — No gradient RL. Natural selection only: **asexual reproduction** (needs minimum energy) copies weights to the child and adds random perturbations. No crossover (the authors cite the difficulty of crossover in fixed-topology networks). If everyone dies, the population is re-initialized with random networks.

**Reward design** — None. Selection pressure comes only from limited energy.

**Demonstrated emergent behaviors / key results** — Established: a hand-built construction implements Rule 110 (Turing-completeness) and NAND (functional completeness). The authors also hand-designed useful bots (terraforming, patrolling, transport, relay communication). Evolved runs: 2^16 timesteps on one A100, 128 agents + 32 bots. These show agriculture/terraforming (diagonal striped fertile regions), bots taking part in terraforming ("tool use"), and communication saliency that rises over time. Scaling over 32/64/128/256 agents shows no meaningful patterns at 32 and large-scale stripes at 256. At 256, communication saliency stays near zero, and energy use swings through boom–bust cycles from food exhaustion.

**Evaluation methodology** — Time series of "Kardashev" total energy used (overall and per alive agent), terrain energy production, action distribution (EAT frequency as evidence of selection), and input saliency (∂action/∂message input; also bot-observation saliency). Plus qualitative visualizations.

**Limitations** — Saliency is gradient-based and correlational. There are no communication ablations, although the authors list "disable components such as communication" as future work. Results "can vary wildly when changing the initial conditions". Agents are physically identical. Most headline behaviors are qualitative.

**Applicable to GODSEED** — Established: an end-to-end JAX ALife world with energy, birth/death and messages is feasible. Communication use can collapse at high agent density (256), so density is a confound for Exp 2. Extinction-triggered re-initialization is a needed safeguard. Proposed: (a) log a JaxLife-style gradient saliency of action logits w.r.t. the received-symbol embedding as a cheap *secondary* signal, always reported next to the causal interventions. (b) Sweep agent density in Exp 2. (c) Adopt the energy-throughput ("Kardashev") metric for Exp 1 dashboards. (d) Pitfall to avoid: claiming communication from saliency alone. JaxLife is pure Darwinian (weight copy + noise, no within-life learning), a useful baseline regime for GODSEED's Darwinian vs Lamarckian comparison.

**Verification** — Opened: https://arxiv.org/abs/2409.00853 ; https://arxiv.org/pdf/2409.00853 (full text) ; https://arxiv.org/html/2409.00853v1 (to confirm "2^16 timesteps", rendered "216" in the PDF text) ; https://github.com/luchris429/jaxlife (README). UNVERIFIED: exact message dimensionality, mutation scale and N_view values (hyperparameters not read).

---

### 2. Neural MMO (Suarez et al., 2019) and Neural MMO 2.0 (Suárez et al., 2023)

**Citation** — J. Suarez, Y. Du, P. Isola, I. Mordatch. "Neural MMO: A Massively Multiagent Game Environment for Training and Evaluating Intelligent Agents." arXiv:1903.00784 (2019). J. Suárez, P. Isola, K. W. Choe, D. Bloomin, H. X. Li, N. Pinnaparaju, N. Kanna, D. Scott, R. Sullivan, R. S. Shuman, L. de Alcântara, H. Bradley, L. Castricato, et al. "Neural MMO 2.0: A Massively Multi-task Addition to Massively Multi-agent Learning." arXiv:2311.03736. NeurIPS 2023 Datasets & Benchmarks Track (proceedings page confirmed). Repo: https://github.com/NeuralMMO/environment (MIT). Training stack: PufferLib https://github.com/PufferAI/PufferLib.

**Problem formulation** — v1 is a persistent, MMO-inspired world with a large, variable population competing for finite resources, used to study how population size and the number of distinct policies shape behavior. v2.0 adds a *task system* (GameState → Predicates → Tasks) and reframes the goal as generalization to unseen tasks, maps and opponents.

**Environment assumptions** — Procedurally generated tile maps, food/water foraging, and combat (Melee/Range/Mage). Agents spawn continuously up to a per-world spawn cap. v2.0 adds NPCs, 5 gathering + 3 combat professions, items, equipment, progression, and a global market for trading. The canonical setting has 128 agents (1–1024 supported); a competitor controls 8 of them.

**Architecture** — v1: embed the local tile crop (tiles within an L1 radius, including select properties of occupants such as health/food/water), flatten, apply a linear layer, then linear heads for movement and attack, plus a value head. v2.0 baseline: CleanRL-based with PufferLib for multi-agent vectorization (UNVERIFIED: exact v2 baseline network).

**Learning algorithm** — v1: policy gradient with a value-function baseline, Adam, 100 worlds. Weights are shared across groups of up to 16 agents for efficiency; N_pop independent populations. v2.0: CleanRL PPO via PufferLib (previously TorchBeast).

**Reward design** — v1: survival only, r_t=1 per tick alive, γ=0.99, so the value function estimates discounted time until death. v2.0: user-defined per-agent/per-team task rewards built from predicates with partial completion (dense).

**Demonstrated emergent behaviors / key results** — Established (v1): agents trained with larger populations beat agents trained with smaller ones in "server merge" tournaments. More concurrent agents (N_ent) increases exploration/map coverage. More populations with unshared weights (N_pop) increases niche formation (populations spread into separate map regions). Combat-trained populations beat forage-only populations. The environment was tested with up to 100M agent lifetimes on 100 cores in one week. v2.0: about 3,000 agent steps per CPU core per second (up from ~800–1,000), and the NeurIPS abstract states "three-fold improved performance".

**Evaluation methodology** — Cross-population tournaments, needed because mean lifetime is not comparable across experiments whose difficulty depends on co-players. Visitation maps for exploration and niches. v2.0: held-out tasks/maps/opponents plus competitions.

**Limitations** — v2.0 authors: top competition entries "did not learn to comprehend and utilize all of the game systems", team specialization stayed limited, and this is "likely attributable to the overly broad survival objective that invariably promotes dominant strategies". Python engine (not JAX). v1 uses a flat, permutation-sensitive observation encoding.

**Applicable to GODSEED** — Established: survival-only reward produces exploration and niche differentiation, and population count and size are first-class experimental variables. Lifetime is co-player-dependent, so evaluation needs cross-population play, not raw self-play lifetime. Proposed: (a) Exp 1 should report tournament-style cross-world evaluation: merge agents from independently trained worlds into one fresh world and measure survival. (b) Treat "number of independent parameter sets" (shared IPPO vs PBT members) as an explicit factor. (c) Pitfall: survival-only objectives collapse to dominant strategies, so add diagnostics for strategy diversity before claiming emergence. (d) PufferLib's vectorization targets heterogeneous multi-agent spaces, but GODSEED should stay JAX-native per crew rules (reference only).

**Verification** — Opened: https://arxiv.org/abs/1903.00784 ; https://arxiv.org/pdf/1903.00784 ; https://arxiv.org/abs/2311.03736 ; https://arxiv.org/pdf/2311.03736 ; https://proceedings.neurips.cc/paper_files/paper/2023/hash/9ca22870ae0ba55ee50ce3e2d269e5de-Abstract-Datasets_and_Benchmarks.html ; https://github.com/NeuralMMO/environment ; https://github.com/PufferAI/PufferLib. UNVERIFIED: the v1 venue (only the arXiv preprint seen); v2 baseline network details; PufferLib performance claims beyond its README.

---

### 3. JaxMARL (Rutherford, Ellis, Gallici, et al., 2023/2024)

**Citation** — A. Rutherford, B. Ellis, M. Gallici, J. Cook, A. Lupu, G. Ingvarsson, T. Willi, R. Hammond, A. Khan, C. Schroeder de Witt, A. Souly, S. Bandyopadhyay, M. Samvelyan, M. Jiang, R. T. Lange, S. Whiteson, B. Lacerda, N. Hawes, T. Rocktäschel, C. Lu, J. Foerster. "JaxMARL: Multi-Agent RL Environments and Algorithms in JAX." arXiv:2311.10090 (v6, Jul 2026). Repo BibTeX: NeurIPS 2024 Datasets & Benchmarks Track. Repo: https://github.com/FLAIROx/JaxMARL (on fetch, the page metadata showed the repo as `bold-lab-ai/JaxMARL`, i.e. transferred/redirected; Apache-2.0).

**Problem formulation** — A library of JAX MARL environments and single-file baselines, so that many seeds and hyperparameters can be run on one accelerator ("alleviating the evaluation crisis").

**Environment assumptions** — MPE (communication-oriented particle tasks), Overcooked (+V2), Multi-Agent Brax, Hanabi, SMAX (new SMAC-like env with no StarCraft engine), STORM (spatio-temporal matrix games inspired by Melting Pot's "in the Matrix"), Coin Game, Switch Riddle (cooperative communication, for debugging), JaxNav, JaxRobotarium. API: dicts keyed by agent, with `"__all__"` in dones.

**Architecture** — Feed-forward and RNN policies with parameter sharing across homogeneous agents (PureJaxRL-based).

**Learning algorithm** — IPPO, MAPPO, IQL, VDN, QMIX, TransfQMIX, SHAQ, PQN-VDN (repo list). Hydra configs.

**Reward design** — Per-environment (inherited from the originals). Not a contribution.

**Demonstrated emergent behaviors / key results** — Established: the PPO pipeline is about 14× faster than existing approaches for a single run and up to 12,500× when training runs are vectorized. 31× faster on SMAX vs SMAC and 14× on MPE. SMAX training 40,000× faster than SMAC on one 2080 with vectorized runs. PPO beat Q-learning in aggregate IQM and was 6× (SMAX) and 10× (Overcooked) faster.

**Evaluation methodology** — Recommended minimal environment sets per research setting. Inter-quartile mean (rliable-style) across environment classes. 10 seeds per task in the benchmark comparison. Correctness checks against original implementations.

**Limitations** — Authors: speedups are smaller for off-policy value-based methods. There are "inherent challenges with end-to-end JAX implementations, such as the difficulty in efficiently handling environments with a variable number of agents or those with massive observation sizes". The environments mostly re-implement existing suites and "do not yet push the boundaries of MARL capabilities".

**Applicable to GODSEED** — Established: the IPPO/MAPPO + RNN + parameter-sharing recipe in pure JAX is correct and fast. Vectorizing over seeds inside one jit is the main lever, which fits the "independent world = experimental unit" rule. Proposed: (a) use JaxMARL's IPPO/MAPPO RNN baselines as the *reference* implementation (crew rule: reference only) for GAE/hidden-state handling. (b) Handle variable population with fixed `max_agents` slots + alive masks, and zero loss/advantage across slot-reuse boundaries, since JaxMARL itself flags this as hard. (c) Report IQM with bootstrap CIs over ≥10 independent worlds. (d) Use Switch Riddle/MPE speaker-listener as unit tests for the GODSEED message pipeline (1-tick delay, masking) before Exp 2. CPU caveat: the reported speedups are GPU numbers, and CPU vmap gains will be smaller (projected, not measured).

**Verification** — Opened: https://arxiv.org/abs/2311.10090 ; https://arxiv.org/pdf/2311.10090 ; https://github.com/FLAIROx/JaxMARL (README incl. BibTeX). UNVERIFIED: the exact date/reason of the repo transfer to bold-lab-ai.

---

### 4. Emergent Tool Use From Multi-Agent Autocurricula (Baker et al., 2019/2020)

**Citation** — B. Baker, I. Kanitscheider, T. Markov, Y. Wu, G. Powell, B. McGrew, I. Mordatch. ICLR 2020 (OpenReview SkxpxJBKwS). arXiv:1909.07528. Repo: https://github.com/openai/multi-agent-emergence-environments (status "Archive"; depends on mujoco-worldgen; tested on Python 3.6/Ubuntu 16.04).

**Problem formulation** — Can simple competitive objectives plus standard RL at scale produce a self-supervised autocurriculum with human-relevant skills (tool use)?

**Environment assumptions** — MuJoCo physics. Two-team hide-and-seek with movable/lockable boxes and ramps and random rooms/walls. A preparation phase immobilizes the seekers. Agents see entities only in a 135° frontal cone with line of sight (masked otherwise). Locks can only be undone by the locking team. Variants: quadrant, food, random rooms. Transfer tasks: Lock and Return, Sequential Lock, Blueprint Construction, object counting, etc.

**Architecture** — Entity-centric: per-entity-type FC embeddings with shared weights; ego-centric self embedding; **masked residual self-attention** across entities, pooled to a fixed vector (permutation-invariant, variable entity count); LSTM; separate policy and critic networks.

**Learning algorithm** — PPO + GAE on the distributed framework "rapid"; self-play. Decentralized execution, **centralized omniscient value function** (unmasked state) at training. Shared policy parameters; separate parameters also reached all six stages "but at reduced sample efficiency".

**Reward design** — Team reward: hiders +1 if all hidden, −1 if any seen; seekers the opposite. −10 for leaving the play area. Zero reward during preparation. No reward for tool use.

**Demonstrated emergent behaviors / key results** — Established: six phases (running/chasing → fort building → ramp use → ramp defense → box surfing → surf defense). Fort building appeared after about 25M episodes, ramp use about 75M later, and box surfing after 380M total. The default model (batch 64,000, 1.6M params) needed 132.3M episodes (31.7B frames, 34 h) to reach stage 4. Batch sizes of 16k and 8k never converged. Count-based exploration and RND produced less meaningful behavior in the full state. On 3 of 5 transfer tasks, hide-and-seek-pretrained agents learned faster and reached higher final reward than both from-scratch and count-based-pretrained baselines.

**Evaluation methodology** — Environment-specific behavioral statistics (max box/ramp movement, number of objects locked, during prep vs. whole episode) to delineate phases. Transfer/fine-tuning suite with intelligence tests. Comparisons to intrinsic-motivation baselines over 3 seeds.

**Limitations** — Authors: strategy space "inherently bounded"; "enormous amount of experience" needed because rewards are not aligned with the resulting behavior. Agents exploit environment/physics inaccuracies (box surfing, running away shielded by boxes). Transfer gains are modest and inconsistent.

**Applicable to GODSEED** — Established: masked entity self-attention handles variable sets of nearby agents and objects (directly GODSEED's masked sets). A centralized critic (MAPPO-style) helps under partial observability. Emergence takes scale: phase transitions arrived only after 10^7–10^8 episodes and failed at small batch sizes. Proposed: (a) define *pre-registered behavioral statistics* for GODSEED phases (e.g. symbol entropy, message-conditioned movement toward resources, co-located feeding) and plot them like Fig. 3. (b) Expect sample-starved CPU runs to stall before any communication phase, so report negative results honestly and use small worlds. (c) Pitfall: agents will exploit simulator bugs (energy accounting, slot-reuse leaks such as inherited hidden state), so audit for exploit "emergence". (d) Use transfer probes (frozen-trunk linear probes or fine-tuning) as Exp 1 capability tests.

**Verification** — Opened: https://arxiv.org/abs/1909.07528 ; https://arxiv.org/pdf/1909.07528 ; https://openreview.net/forum?id=SkxpxJBKwS ; https://github.com/openai/multi-agent-emergence-environments. UNVERIFIED: exact attention head/width hyperparameters (appendix not read).

---

### 5. Melting Pot (Leibo et al., ICML 2021) and Melting Pot 2.0 (Agapiou et al., 2022)

**Citation** — J. Z. Leibo, E. A. Duéñez-Guzmán, A. Vezhnevets, J. P. Agapiou, P. Sunehag, R. Koster, J. Matyas, C. Beattie, I. Mordatch, T. Graepel. "Scalable Evaluation of Multi-Agent Reinforcement Learning with Melting Pot." ICML 2021, PMLR 139:6187–6199. arXiv:2107.06857. J. P. Agapiou, A. S. Vezhnevets, E. A. Duéñez-Guzmán, J. Matyas, Y. Mao, P. Sunehag, R. Köster, U. Madhushani, K. Kopparapu, R. Comanescu, DJ Strouse, M. B. Johanson, S. Singh, J. Haas, I. Mordatch, D. Mobbs, J. Z. Leibo. "Melting Pot 2.0." arXiv:2211.13746 (tech report, 69 pp.). Repo: https://github.com/google-deepmind/meltingpot (Apache-2.0; built on DeepMind Lab2D; `pip install dm-meltingpot`).

**Problem formulation** — Evaluate MARL by *zero-shot generalization to novel social partners*. Scenario = substrate (N-player partially observable general-sum Markov game) + background population of pre-trained bots. The focal population is trained only on the raw substrate.

**Environment assumptions** — 2D gridworld sprites (8×8 px). Partial egocentric **11×11** window (9 rows ahead, 1 behind, 5 each side), i.e. 88×88×3 RGB. Movement with turning; substrate-specific beams (zap, clean). Mixed-motive substrates (Clean Up, Commons Harvest, *in the Matrix* games, Collaborative Cooking, etc.). MP2.0 adds asymmetric roles.

**Architecture** — Baselines share a ConvNet + LSTM. OPRE adds hierarchical opponent-modelling structure. V-MPO and later ACB use PopArt. A3C/ACB add a CPC auxiliary loss.

**Learning algorithm** — MP1: A3C, V-MPO, OPRE plus *prosocial* variants (shared reward); each agent trained for 10^9 steps. MP2.0: ACB (actor-critic baseline), V-MPO, OPRE. Background bots are made with reward shaping and "Puppet" (goal-conditioned) networks.

**Reward design** — Individual substrate rewards. Prosocial variants optimize per-capita return. Bots use privileged shaped rewards.

**Demonstrated emergent behaviors / key results** — Established (MP1): over 80 test scenarios. V-MPO > OPRE > A3C on average. Prosocial agents mostly *overfit* to cooperative training partners and scored near random on test scenarios, but in Clean Up only prosocial architectures beat random. Training (self-play) score did not predict test performance. MP2.0: over 50 substrates and over 250 scenarios; the ranking shifted to ACB > V-MPO > OPRE, hypothesized to be due to PopArt.

**Evaluation methodology** — Focal per-capita return, min-max normalized between random agent and exploiter. Resident mode (focal majority), visitor mode (focal minority: adopt the residents' norms), and universalization (all players are copies of one sampled policy).

**Limitations** — Fixed agent counts, no birth/death, episodic. Pixel inputs are costly. Background populations are hand-designed, so coverage is bounded. Lab2D is not JAX (CPU-bound per environment).

**Applicable to GODSEED** — Established: the 11×11 egocentric window matches GODSEED's observation size, a useful sanity anchor. Self-play performance hides failures to generalize. Shared-reward (prosocial) training overfits, which supports GODSEED's choice never to reward cooperation directly. Proposed: (a) Exp 2 *visitor-mode* test: insert agents from world A into world B and measure whether B's symbol→behavior mappings still produce effects (protocol convention vs. shared semantics). (b) Universalization-mode test for Exp 1 (clone one agent into all slots). (c) Normalize Exp 1 survival between a random policy and a clearly labeled heuristic baseline. (d) STORM (via JaxMARL) is the JAX-native route to Melting Pot-like dilemmas.

**Verification** — Opened: https://arxiv.org/abs/2107.06857 ; https://arxiv.org/pdf/2107.06857 ; https://proceedings.mlr.press/v139/leibo21a.html ; https://arxiv.org/abs/2211.13746 ; https://arxiv.org/pdf/2211.13746 ; https://github.com/google-deepmind/meltingpot. UNVERIFIED: the exact number of MP1 substrates; MP2.0 per-substrate results (not read in detail).

---

### 6. Craftax (Matthews et al., ICML 2024) — plus Crafter (Hafner, ICLR 2022) [ADDED]

**Citation** — M. Matthews, M. Beukman, B. Ellis, M. Samvelyan, M. Jackson, S. Coward, J. Foerster. "Craftax: A Lightning-Fast Benchmark for Open-Ended Reinforcement Learning." ICML 2024 (repo BibTeX). arXiv:2402.16801. Repo: https://github.com/MichaelTMatthews/Craftax (`pip install craftax`; v1.7.0 errata). *Added:* D. Hafner, "Benchmarking the Spectrum of Agent Capabilities" (Crafter), ICLR 2022, arXiv:2109.06780, https://github.com/danijar/crafter.

**Problem formulation** — Open-ended RL benchmarks are either too slow (Crafter, NetHack, Minecraft) or too simple (MiniGrid, Procgen). Craftax-Classic is a JAX rewrite of Crafter. Craftax adds NetHack-inspired depth.

**Environment assumptions** — Single-agent, procedurally generated 2D survival. Crafter: food, water and rest levels decrease over time, and health drains when any of them hits zero; mobs; 64×64 world; 22 achievements; episode ends at health 0 or 10,000 steps. Craftax: 9 floors, 65 achievements, XP attributes. Pixel (63×63×3 Classic; 110×130×3) or symbolic one-hot observations (flat 1345 / 8268 dims). Symbolic runs about 10× faster than pixels.

**Architecture** — PPO (MLP) and PPO-RNN baselines (UNVERIFIED: exact widths).

**Learning algorithm** — PPO, PPO-RNN, ICM, E3B, RND; UED methods (DR, PLR, Robust PLR, ACCEL).

**Reward design** — +1 the first time each achievement is unlocked per episode, −0.1 per health point lost, +0.1 per point recovered. Crafter has "no negative reward for dying, as the reward signal already includes a penalty for losing health points".

**Demonstrated emergent behaviors / key results** — Established: Craftax-Classic and Craftax run 257× and 169× faster than Crafter. PPO with 1B interactions finishes in under an hour on one GPU and reaches about 90% of optimal reward on Classic. On Craftax-1B, PPO/PPO-RNN master basic achievements, memory helps on intermediate ones, intrinsic-exploration methods did not help, and E3B hurt. 10B steps barely improved over 1B. PLR was the best UED method. Craftax-1M: only basic achievements. Crafter reports emergent tunnels, bridges, houses and plantations from reward maximization.

**Evaluation methodology** — % of max return (226), per-achievement success rates by difficulty, 10 seeds, mean ± SE. Crafter score = geometric mean of success rates (rewards breadth).

**Limitations** — Single-agent with no communication. Achievement rewards are hand-designed curriculum signals. The Craftax errata note symbolic-renderer bugs before v1.7.0.

**Applicable to GODSEED** — Established: hunger/thirst/health survival with ±0.1 health shaping learns well with PPO-RNN, which supports GODSEED's bounded energy-change term. Symbolic observations are about 10× cheaper than pixels. Intrinsic motivation is not a free win. Proposed: (a) keep GODSEED observations symbolic/one-hot channels (C), not RGB. (b) A "Craftax-1M"-style low-budget tier for CPU (e.g. 10^7 steps) as the honest default, labeled as such. (c) A Crafter-style geometric-mean "survival skill" score over pre-registered survival competencies (drink, eat, avoid damage) for Exp 1. (d) Pitfall: renderer and observation bugs silently change results, so unit-test the observation encoder.

**Verification** — Opened: https://arxiv.org/abs/2402.16801 ; https://arxiv.org/pdf/2402.16801 ; https://github.com/MichaelTMatthews/Craftax ; https://raw.githubusercontent.com/MichaelTMatthews/Craftax/main/README.md ; https://arxiv.org/abs/2109.06780 ; https://arxiv.org/pdf/2109.06780 ; https://github.com/danijar/crafter.

---

### 7a. Open-Ended Learning Leads to Generally Capable Agents — XLand (Open Ended Learning Team, 2021)

**Citation** — Open Ended Learning Team (A. Stooke, A. Mahajan, et al., DeepMind). arXiv:2107.12808 (2021). No public environment repo found (UNVERIFIED: whether XLand was ever released).

**Problem formulation** — Train agents that are generally capable across a vast, smooth space of multi-agent tasks (worlds × games × co-players), and measure progress when rewards are incomparable across tasks.

**Environment assumptions** — Unity-simulated procedural 3D worlds, first-person egocentric observations. Goals are Boolean expressions over about 200 atomic predicates (e.g. `hold(me, yellow sphere)`), up to 3 options. Competitive, cooperative and independent games (hide and seek, capture the flag, tag). Reward is given when the goal predicate is satisfied.

**Architecture** — Recurrent (LSTM) agent with an atomic-predicate predictor auxiliary head and a **goal-attention (GOAT)** module. A privileged-information value head is aligned to the internal value via an L2 co-distillation loss.

**Learning algorithm** — V-MPO; **dynamic task generation** (filtering proposal tasks by the agent's own performance); **PBT** over task-generation and RL hyperparameters, with Pareto dominance on validation normalized-score percentiles; generational training with policy distillation from the previous generation's best agent, which also joins the co-player pool. Early generations used "self reward-play".

**Reward design** — Sparse goal-satisfaction reward. Self reward-play is an exploration aid in generations 1–2 only.

**Demonstrated emergent behaviors / key results** — Established: 5 generations. The generation-5 agent reached 95% participation, 82% 10th-percentile and 112% median normalized score on the test set, and scored on every humanly solvable evaluation level. Behaviors include trial-and-error experimentation, simple tool use, option switching and cooperation. Fine-tuning for 100M steps (~30 min of their compute) gives large gains over zero-shot. Each agent trained on 8 TPUv3s at about 50,000 agent steps/s. Pure RL on a fixed task distribution did not succeed.

**Evaluation methodology** — Normalized-score percentiles (10th/20th/50th) and participation. 42 hand-authored probe tasks. Ablations of dynamic task generation and self reward-play.

**Limitations** — Enormous compute; closed environment; reward is still hand-specified per task; no birth/death or ecology.

**Applicable to GODSEED** — Established: PBT with *multi-percentile Pareto fitness* avoids optimizing the mean at the expense of failures. Generational distillation is a Lamarckian-style inheritance mechanism. Proposed: (a) GODSEED PBT fitness should be a lower percentile of survival across eval worlds, not the mean. (b) Report 10th/20th-percentile metrics across independent worlds. (c) The privileged value head maps naturally to MAPPO's centralized critic. Pitfall: exploration bonuses like self reward-play are a form of reward shaping and would break GODSEED's no-hidden-objectives rule, so they are allowed only as labeled ablations.

**Verification** — Opened: https://arxiv.org/abs/2107.12808 ; https://arxiv.org/pdf/2107.12808. UNVERIFIED: total training steps/frames per generation; venue (arXiv only seen).

### 7b. Human-Timescale Adaptation in an Open-Ended Task Space — AdA (Adaptive Agent Team, ICML 2023)

**Citation** — J. Bauer, K. Baumli, F. Behbahani, A. Bhoopchand, et al. (Adaptive Agent Team, DeepMind). ICML 2023, PMLR 202:1887–1935. arXiv:2301.07608. No code release found (UNVERIFIED).

**Problem formulation** — Does RL at scale yield an in-context learning algorithm that adapts to held-out 3D tasks as fast as humans?

**Environment assumptions** — XLand 2.0: XLand plus hidden **production rules** (object transformations, "toy experimental chemistry"). Episodes of k trials with environment reset but memory kept. First-person pixels. Co-players from fictitious self-play curated by PLR.

**Architecture** — Transformer-XL memory (6 blocks; memory cache 100–700) feeding policy/value heads and Muesli's model. 265M Transformer parameters (multi-agent AdA), 23M teacher.

**Learning algorithm** — Muesli meta-RL; auto-curricula (no-op filtering, PLR); kickstarting distillation from the teacher for the first 4B steps. No PBT or shaping rewards.

**Reward design** — Sparse XLand goal rewards; the multi-agent agent trains on fully cooperative shared-goal tasks.

**Demonstrated emergent behaviors / key results** — Established: hypothesis-driven exploration followed by exploitation within trials; adaptation timescale comparable to human players; zero-shot prompting with first-person demonstrations; scaling laws in model size and memory length (largest effect on lower percentiles). Multi-agent: adaptation across almost 90% of held-out tasks, plus emergent division of labour and physical coordination. Transformer-XL > RNN+attention > GRU, and adding attention to an RNN "recovers most of the performance". Both curricula beat uniform sampling.

**Evaluation methodology** — Median and 20th-percentile normalized score over held-out tasks vs number of trials; 30 single-agent + 28 multi-agent hand-authored probes; human study. Ablations used a single initialization seed, citing low seed variance.

**Limitations** — Very large compute, closed source, and single-seed ablations.

**Applicable to GODSEED** — Established: attention over memory helps adaptation, and GRU-only is the weakest of the three. Cooperative coordination emerged without communication-specific reward. Proposed: (a) keep the GRU as the MVP core but schedule an "RNN+attention" ablation for later experiments. (b) Do **not** copy single-seed ablations, because GODSEED's unit is the independent world. (c) PLR-style world-parameter curricula (resource density, climate) are a candidate open-endedness driver once Exp 1 is stable.

**Verification** — Opened: https://arxiv.org/abs/2301.07608 ; https://arxiv.org/pdf/2301.07608 ; https://proceedings.mlr.press/v202/bauer23a.html.

### 7c. XLand-MiniGrid (Nikulin et al., NeurIPS 2024 D&B)

**Citation** — A. Nikulin, V. Kurenkov, A. Agarkov, V. Sinii, I. Zisman, S. Kolesnikov (author order per PDF header). "XLand-MiniGrid: Scalable Meta-Reinforcement Learning Environments in JAX." NeurIPS 2024 Datasets & Benchmarks (arXiv comments). arXiv:2312.12044 (an earlier version at the NeurIPS 2023 IMOL workshop, per the repo BibTeX). Repo: https://github.com/dunnolab/xland-minigrid.

**Problem formulation** — A JAX, MiniGrid-simple version of XLand 2.0 production-rule meta-RL, for "democratizing large-scale experimentation with limited resources".

**Environment assumptions** — Grid worlds (single/multi-room); partial-view symbolic observations (tile ID, colour ID); hidden goal + production rules ("rulesets") sampled as task trees with distractor rules. Pre-sampled benchmarks (trivial/small/medium/high) with up to 3M unique rulesets. Runs on CPU, GPU or TPU.

**Architecture** — Recurrent PPO with a GRU (authors suggest swapping in SSMs).

**Learning algorithm** — PPO and RL^2 in PureJaxRL style; Anakin architecture; whole training loop jitted; multi-device `pmap`. The README states 1 trillion environment steps in under two days with multi-GPU and 2^16 parallel envs on one GPU.

**Reward design** — Sparse goal reward; rules and goals hidden from the agent.

**Demonstrated emergent behaviors / key results** — Established: millions of steps/s, scaling with parallel envs; the benchmarks remain far from solved, especially at the 20th percentile.

**Evaluation methodology** — Return over 25 trials on each of 4096 held-out tasks; the 20th percentile is the primary metric (following AdA).

**Limitations** — Authors: no multi-agent support, no procedural world generation, single goal, no multi-output rules.

**Applicable to GODSEED** — Established: a JAX gridworld + GRU-PPO + fully jitted Anakin loop runs on CPU and is the closest engineering template to GODSEED's constraints. Proposed: (a) mirror its env API (pure `reset/step` over a state pytree, vmapped over worlds). (b) Reuse its "ruleset" idea to randomize world physics across independent runs (e.g. which resource cures which deficit), so communication must carry *world-specific* information. That makes Exp 2 substitution tests more diagnostic. Throughput on 4 vCPU is UNMEASURED.

**Verification** — Opened: https://arxiv.org/abs/2312.12044 ; https://arxiv.org/pdf/2312.12044 ; https://github.com/dunnolab/xland-minigrid ; https://raw.githubusercontent.com/dunnolab/xland-minigrid/main/README.md.

---

### 8. Sugarscape — *Growing Artificial Societies* (Epstein & Axtell, 1996)

**Citation** — J. M. Epstein, R. L. Axtell. *Growing Artificial Societies: Social Science from the Bottom Up.* Brookings Institution Press / MIT Press, 1996 (MIT Press lists 11 Oct 1996, 224 pp.; Brookings lists 1 Oct 1996, 228 pp.). ISBN 9780262550253 (pbk), 9780262050531 (hbk). Part of the 2050 Project (Santa Fe Institute, World Resources Institute, Brookings). No official code repo.

**Problem formulation** — Agent-based "bottom-up" social science: can group formation, cultural transmission, combat, trade, wealth distributions and proto-histories be *grown* from simple local rules?

**Environment assumptions** — A landscape of a generalized resource (sugar). Agents are born with genetic attributes (vision, metabolism, speed, …). Moving burns sugar at the metabolic rate, and agents die when sugar runs out. Extensions: seasons, a twin-peaked landscape, sexual reproduction, combat, cultural tags, a second resource (spice) with trade, pollution, disease.

**Architecture** — Hand-coded rules, no neural networks (movement rule: "look around as far as you can; find the spot with the most sugar; go there and eat the sugar").

**Learning algorithm** — None. Variation comes through genetic inheritance under sexual reproduction (UNVERIFIED: exact inheritance rules from the book text).

**Reward design** — None. Survival and reproduction follow from sugar balance.

**Demonstrated emergent behaviors / key results** — Established (publisher descriptions): migration and hibernation under seasons; persistent wealth inequality; self-organization into spatially segregated, culturally distinct "tribes" that later fight and compete culturally; population crashes or ecological collapse from over-population; an emergent market once spice and trade are added.

**Evaluation methodology** — Macro-level observables (population, wealth distribution, cultural composition, prices) and animations (CD-ROM with about fifty animations). UNVERIFIED: specific statistics such as Gini/Lorenz curves (from memory, not confirmed in pages read).

**Limitations** — Behavior is hard-coded, so "emergence" is of macro patterns from fixed micro-rules, not of the rules themselves. No learning.

**Applicable to GODSEED** — Established: minimal ingredients (a regrowing resource, metabolism, death, heterogeneity, seasonality) already generate migration, inequality and boom–bust demography. Proposed: (a) seasonality and two-resource (energy/hydration) landscapes as GODSEED world knobs that create *information value* for communication (where water is now). (b) Report Sugarscape-style macro observables (population, inequality of energy, spatial clustering) per world. (c) A Sugarscape movement rule makes an excellent **clearly labeled heuristic baseline** for Exp 1. Pitfall: never let such rules leak into learned policies (crew science rule).

**Verification** — Opened: https://mitpress.mit.edu/9780262550253/growing-artificial-societies/ ; https://www.brookings.edu/books/growing-artificial-societies/ . Book text itself NOT read. UNVERIFIED: rule names (M, G_α, etc.), cultural-tag bit-string mechanics, and any quantitative results.

---

### 9. PolyWorld (Yaeger, 1994, Artificial Life III)

**Citation** — L. Yaeger. "Computational Genetics, Physiology, Metabolism, Neural Systems, Learning, Vision, and Behavior or PolyWorld: Life in a New Context." In C. G. Langton (ed.), *Artificial Life III*, SFI Studies in the Sciences of Complexity, Addison-Wesley, 1994 (UNVERIFIED: editor, series, page numbers; the author-hosted PDF is titled "Yaeger ALife III Paper"). Author PDF: https://shinyverse.org/larryy/Yaeger.ALife3.pdf. Repo: https://github.com/polyworld/polyworld (official home, formerly SourceForge; C/C++/Python).

**Problem formulation** — Bring genetics, physiology/metabolism, Hebbian-learning neural brains, vision and primitive behaviors into one artificial ecology "just complex enough to foster speciation and inter-species competition". The behaviors are meant to emerge rather than be specified.

**Environment assumptions** — A flat 2D world with optional barriers (edges as walls, wrap, or deadly drop-off) and freely growing food. Organisms are polygons. Every action, including neural activity, costs energy. Carcasses become food, so predation arises naturally. Vision: a rendered pixel image from each organism's viewpoint. "Lighting" lets organisms control the brightness of front polygons, a possible visual-communication channel. Mating needs two spatially overlapping organisms that both express mating.

**Architecture** — Genome-encoded neural architecture (neuronal groups, connection densities) and physiology (size, strength, mutation rate, …). Predefined output neurons for eat, mate, fight, move, turn, focus, light.

**Learning algorithm** — Evolution: haploid sexual reproduction with crossover and mutation, plus **Hebbian learning** within each lifetime. Until a "Successful Behavior Strategy" emerges, the system runs as a steady-state GA. If the population falls below a minimum, it inserts random organisms, offspring of the N fittest, or rarely the elite unchanged.

**Reward design** — After an SBS, "no fitness function except survival". During bootstrapping, an ad hoc fitness rewards eating, mating, living a full lifespan, dying with reserve energy and moving.

**Demonstrated emergent behaviors / key results** — Established: recurring species: "frenetic joggers", "indolent cannibals", "edge runners", and others. Later runs show speeding up to visual stimuli, fleeing or fighting back when attacked, grazing, food seeking/"orbiting", following, and small swarms. Visual communication was supported, but "No evidence of their use of this form of communication has yet been found nor sought". Scale: over 300 organisms with up to about 200 neurons each, about 13 s per timestep on an SGI Iris 4D/240-GTX.

**Evaluation methodology** — Qualitative behavioral observation across runs; no quantitative statistics in the parts read.

**Limitations** — Anecdotal evaluation, no causal tests, tiny populations, slow; bootstrapping fitness injects hand-chosen objectives.

**Applicable to GODSEED** — Established: energy-costly actions, death and reproduction alone produce foraging, predation-like and following behavior. Degenerate strategies (edge runners, frenetic joggers) depend on world topology. A communication channel can exist for years without anyone testing whether it is used. Proposed: (a) treat world boundaries as an experimental factor and check for edge exploits. (b) The slot-reuse respawn policy is GODSEED's analogue of Polyworld's minimum-population GA, and it must be logged and labeled because it can act as hidden selection. (c) The Hebbian-plus-evolution split maps onto GODSEED's Darwinian vs Lamarckian regimes. (d) Exp 2 should *seek* communication with the pre-registered interventions, the exact gap Yaeger flagged.

**Verification** — Opened: https://shinyverse.org/larryy/Yaeger.ALife3.pdf (full text, located via web search) ; https://github.com/polyworld/polyworld ; https://en.wikipedia.org/wiki/Polyworld (secondary; used only for the licence/repo pointer). UNVERIFIED: ALife III proceedings bibliographic details (editor, pages, publisher).

---

### References (Part A)
- https://arxiv.org/abs/2409.00853
- https://arxiv.org/pdf/2409.00853
- https://arxiv.org/html/2409.00853v1
- https://github.com/luchris429/jaxlife
- https://arxiv.org/abs/1903.00784
- https://arxiv.org/pdf/1903.00784
- https://arxiv.org/abs/2311.03736
- https://arxiv.org/pdf/2311.03736
- https://proceedings.neurips.cc/paper_files/paper/2023/hash/9ca22870ae0ba55ee50ce3e2d269e5de-Abstract-Datasets_and_Benchmarks.html
- https://github.com/NeuralMMO/environment
- https://github.com/PufferAI/PufferLib
- https://arxiv.org/abs/2311.10090
- https://arxiv.org/pdf/2311.10090
- https://github.com/FLAIROx/JaxMARL
- https://arxiv.org/abs/1909.07528
- https://arxiv.org/pdf/1909.07528
- https://openreview.net/forum?id=SkxpxJBKwS
- https://github.com/openai/multi-agent-emergence-environments
- https://arxiv.org/abs/2107.06857
- https://arxiv.org/pdf/2107.06857
- https://proceedings.mlr.press/v139/leibo21a.html
- https://arxiv.org/abs/2211.13746
- https://arxiv.org/pdf/2211.13746
- https://github.com/google-deepmind/meltingpot
- https://arxiv.org/abs/2402.16801
- https://arxiv.org/pdf/2402.16801
- https://github.com/MichaelTMatthews/Craftax
- https://raw.githubusercontent.com/MichaelTMatthews/Craftax/main/README.md
- https://arxiv.org/abs/2109.06780
- https://arxiv.org/pdf/2109.06780
- https://github.com/danijar/crafter
- https://arxiv.org/abs/2107.12808
- https://arxiv.org/pdf/2107.12808
- https://arxiv.org/abs/2301.07608
- https://arxiv.org/pdf/2301.07608
- https://proceedings.mlr.press/v202/bauer23a.html
- https://arxiv.org/abs/2312.12044
- https://arxiv.org/pdf/2312.12044
- https://github.com/dunnolab/xland-minigrid
- https://raw.githubusercontent.com/dunnolab/xland-minigrid/main/README.md
- https://mitpress.mit.edu/9780262550253/growing-artificial-societies/
- https://www.brookings.edu/books/growing-artificial-societies/
- https://shinyverse.org/larryy/Yaeger.ALife3.pdf
- https://github.com/polyworld/polyworld
- https://en.wikipedia.org/wiki/Polyworld


## Part B: RL and evolution algorithms

**Cluster synthesis.** (1) *Established:* PPO-family methods with independent learners and shared parameters (IPPO) or a centralized critic (MAPPO) are strong, low-tuning baselines in cooperative MARL. Their performance depends heavily on implementation details: clipping, value normalization, few epochs, large batches, initialization, gradient clipping. GODSEED's IPPO baseline should copy a verified reference implementation (CleanRL / PureJaxRL / JaxMARL) rather than build one from the PPO paper alone.
(2) *Established:* For partial observability, a well-implemented recurrent model-free agent is a strong baseline. GRU is the best general-purpose memory model in POPGym. The details that matter most are hidden-state handling (zero init, reset on episode boundary, stored state at sequence/chunk start, optional burn-in), with separate actor/critic recurrence a secondary consideration. GODSEED's slot reuse makes every death/birth an episode boundary for that slot, and the reset flag and GAE bootstrap must respect it.
(3) *Established:* Evolution (ES, GA, PBT) runs on CPUs, is invariant to delayed reward, and pairs naturally with RL. Examples are PBT exploit/explore, ERL's injection of RL weights into a GA population (mechanically a Lamarckian step), and Baldwinian evolution of initial weights and hyperparameters.
(4) *Established:* End-to-end `jit`/`vmap`/`lax.scan` pipelines (PureJaxRL, JaxMARL, evosax) give orders-of-magnitude speedups. The headline numbers are GPU numbers, so CPU gains for GODSEED must be measured, not assumed.
(5) *Pitfalls:* FTW-style evolved internal rewards, or PBT fitness built from anything other than survival, would smuggle shaped incentives into GODSEED. PBT weight-copying also couples runs that must stay independent experimental units.

Notation: "Established:" = shown in the cited source; "Proposed:" = my recommendation/speculation for GODSEED or authors' future work. Full-text checks were done on PDFs downloaded from the arXiv/OpenReview URLs listed under each work.

---

### 1. Proximal Policy Optimization (PPO)

**Citation** — Schulman, Wolski, Dhariwal, Radford, Klimov (2017). arXiv preprint arXiv:1707.06347 (DOI 10.48550/arXiv.1707.06347). Reference code is openai/baselines (not opened here).

**Problem formulation** — On-policy policy-gradient RL in a single-agent MDP. The goal is to take multiple epochs of minibatch SGD on each batch of fresh data without destructive policy updates.

**Environment assumptions** — Episodic/continuing MDPs. Experiments use 7 MuJoCo (Gym) tasks, Roboschool, and 49 Atari games.

**Architecture** — MuJoCo: MLP with 2×64 tanh hidden layers, Gaussian policy, separate policy and value networks, no entropy bonus. Atari: the shared CNN from prior A3C work.

**Learning algorithm** — Clipped surrogate L^CLIP = E[min(r_t Â_t, clip(r_t, 1−ε, 1+ε) Â_t)], with GAE advantages. Each iteration runs N actors for T steps and then K epochs of minibatches. The combined loss adds a value loss (c1) and an entropy bonus (c2). A KL-penalty variant (fixed/adaptive β) is also studied.

**Reward design** — Environment rewards (task-defined).

**Demonstrated emergent behaviors / key results** — Established: on MuJoCo (normalized score averaged over 21 runs), clipping with ε=0.2 scored best at 0.82. No clipping/penalty scored −0.39, and adaptive KL scored 0.68–0.74. On Atari, games "won" (A2C/ACER/PPO) were 1/18/30 by average reward over all of training and 1/28/19 over the last 100 episodes. MuJoCo hyperparameters: T=2048, Adam 3e-4, 10 epochs, minibatch 64, γ=0.99, λ=0.95. Atari: T=128, 3 epochs, 8 actors, ε=0.1×α annealed, c1=1, c2=0.01.

**Evaluation methodology** — 3 seeds per environment. Mean of the last 100 episodes, normalized so random = 0 and best = 1.

**Limitations** — Single-agent, stationary MDP. Few seeds. Many details that drive performance are not in the paper (see §2–3).

**Applicable to GODSEED** — Established: L^CLIP with ε≈0.1–0.2 is the core update for IPPO/MAPPO. Proposed: the factorized action is scored as the sum of head log-probs, and each head's ratio enters the joint ratio. Clipping on the joint ratio is the standard choice (see §2's MultiDiscrete detail).

**Verification** — Opened: https://arxiv.org/abs/1707.06347 (web.fetch); https://arxiv.org/pdf/1707.06347 (full text, Tables 1–5). UNVERIFIED: none of the numbers above. Not opened: openai/baselines repo.

---

### 2. The 37 Implementation Details of PPO (ICLR Blog Track 2022)

**Citation** — Huang, Dossa, Raffin, Kanervisto, Wang (2022). ICLR Blog Track, 25 Mar 2022, https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/. Code: CleanRL single-file implementations (docs at https://docs.cleanrl.dev/rl-algorithms/ppo/).

**Problem formulation** — High-fidelity reproduction of openai/baselines `ppo2`, cataloguing every detail that differs from the paper.

**Environment assumptions** — Classic control, Atari, MuJoCo, Procgen-style LSTM settings, and Gym-μRTS (MultiDiscrete plus action masking).

**Architecture** — Orthogonal init: hidden layers use scale √2 with zero bias, the **policy output layer uses scale 0.01**, and the value output layer uses scale 1. Shared or separate MLP trunks. LSTM variant: LSTM layers use std 1 weights and 0 bias.

**Learning algorithm** — 13 core + 9 Atari + 9 continuous + 5 LSTM + 1 MultiDiscrete = 37 details, plus 4 "situational" ones.
- Core details: vectorized envs; Adam ε=1e-5; LR annealing; GAE; minibatch updates; **per-minibatch advantage normalization**; clipped surrogate; value-loss clipping; entropy bonus; **global gradient-norm clip 0.5**.
- LSTM details: zero-init states; **reset states at episode end**; **minibatches fetch sequential data per sub-environment**; **reconstruct LSTM states during training from the state saved before the rollout**.
- MultiDiscrete: components treated as independent, with prob(a) = Π prob(a^i).
- Situational: clip-range annealing, parallel gradient update, early stopping on target-KL, and **invalid-action masking via −∞ logits**. The blog says masking makes gradients for invalid actions zero and was critical in μRTS.

**Reward design** — Environment rewards. The blog notes that baselines does *not* bootstrap on time-limit truncation, although "we (intuitively) should".

**Demonstrated emergent behaviors / key results** — Established: these details reproduce baselines' learning curves. Results are reproduction checks, not ablations.

**Evaluation methodology** — Side-by-side learning curves against openai/baselines, tracked runs.

**Limitations** — Not an ablation study, so it does not say which details matter. Truncation is handled incorrectly on purpose, for fidelity.

**Applicable to GODSEED** — Established: the MultiDiscrete product rule plus logit masking maps directly onto GODSEED's factorized masked heads (action_type, target, direction, parameter, emitted_symbol). The LSTM details carry over directly to a GRU.
Proposed:
- Use a large finite negative logit rather than −∞ in JAX, to avoid NaN in entropy and log-prob.
- Zero out log-prob and entropy of heads that are irrelevant to the sampled action_type (e.g., target when moving).
- Treat **death as termination (no bootstrap)**, and rollout end or world time limit as **truncation (bootstrap)**.
- Log per-head entropy, especially for emitted_symbol.

**Verification** — Opened: the blog URL above (web.fetch plus full-HTML download); https://docs.cleanrl.dev/rl-algorithms/ppo/ (web.fetch plus full HTML).

---

### 3. What Matters in On-Policy RL? (Andrychowicz et al.)

**Citation** — Andrychowicz, Raichuk, Stańczyk, Orsini, Girgin, Marinier, Hussenot, Geist, Pietquin, Michalski, Gelly, Bachem (2020). arXiv:2006.05990. The 37-details blog cites it as "Andrychowicz et al. (2021)"; UNVERIFIED: ICLR 2021 venue (I did not open the OpenReview page).

**Problem formulation** — Large-scale ablation of more than 50 low- and high-level on-policy design "choices" within one unified implementation.

**Environment assumptions** — Five continuous-control Gym tasks: Hopper, Walker2d, HalfCheetah, Ant, Humanoid. Trained for 1M–2M steps.

**Architecture** — Separate vs shared policy and value MLPs, widths, activations, initialization, and action-distribution parameterization.

**Learning algorithm** — PPO, plus alternative policy losses, advantage estimators, normalizations, optimizers and regularizers. More than 250,000 agents trained.

**Reward design** — Environment rewards.

**Demonstrated emergent behaviors / key results** — Established recommendations (verbatim gist):
- Use the PPO policy loss, starting with clipping at 0.25.
- Initialize the last policy layer with 100× smaller weights; the most surprising finding was that policy initialization matters a lot.
- Separate value and policy networks were better on 4 of 5 environments.
- tanh worked best and ReLU worst.
- Always use observation normalization; check whether value normalization helps.
- Use GAE with λ=0.9, but not Huber or PPO-style value clipping.
- Make multiple passes over the data, reshuffle transitions, and recompute advantages once per pass.
- γ is among the most important hyperparameters (start at 0.99).
- Adam with β1=0.9; 3e-4 is a safe LR default.
- No regularizer (entropy, KL) helped significantly, except on HalfCheetah.

**Evaluation methodology** — Many random configurations per choice, with performance distributions compared across choices.

**Limitations** — Continuous actions, single-agent, dense locomotion rewards. The authors conjecture that the entropy result stems from careful initialization plus PPO's trust region.

**Applicable to GODSEED** — Established: initialization, observation normalization, and γ are first-order effects. Proposed:
- Normalize egocentric grid channels and biological scalars (energy, hydration, health).
- Run a γ sweep. Survival is long-horizon and the death penalty is sparse, so γ trades credit horizon against variance.
- Test separate actor/critic trunks (consistent with Ni et al., §8).
- Do not assume entropy regularization is unnecessary in GODSEED: discrete heads and a communication head differ from their setting, so ablate the symbol-head entropy coefficient explicitly.

**Verification** — Opened: https://arxiv.org/abs/2006.05990 (web.fetch, which returned the paper text); https://arxiv.org/pdf/2006.05990 (full text, recommendations in §3).

---

### 4. IPPO — Is Independent Learning All You Need in SMAC?

**Citation** — Schroeder de Witt, Gupta, Makoviichuk, Makoviychuk, Torr, Sun, Whiteson (2020). arXiv:2011.09533 (preprint).

**Problem formulation** — Cooperative Dec-POMDP. Tests whether independent PPO with a *local* value function V(z^a) can match CTDE joint-value methods.

**Environment assumptions** — SMAC (16 maps, SC2 v4.6, hardest built-in AI). Shared team reward.

**Architecture** — Shared actor parameters and shared critic parameters across agents. Input is stacked recent observations through 3 conv1d layers and an MLP (256,128) with ReLU. Initialization is variance-scaling, truncated normal, scale 2.0. **No RNN.**

**Learning algorithm** — Per-agent clipped surrogate and value clipping, plus entropy. GAE with γ=0.99 and λ=0.95. LR 1e-4, ε=0.2, gradient-norm clip 0.5. **Advantages are normalized once over the whole batch; per-minibatch normalization was worse.**

**Reward design** — Team reward used as each agent's reward.

**Demonstrated emergent behaviors / key results** — Established: IPPO matched or beat QMIX, MAVEN, IQL, and IAC on several hard maps with mild tuning. Ablations show **policy clipping is essential**. Value clipping helps on some maps (corridor, MMM2). A no-clip IAC run with a lower LR did not recover performance, so the effect is not just a smaller effective LR. Replacing local critics with full-state centralized critics did worse on some hard maps. The authors hypothesize that clipping confers robustness to non-stationarity.

**Evaluation methodology** — Median test win rate vs environment steps, a few seeds per curve (counts in brackets on the figures).

**Limitations** — SMAC only, fully cooperative, fixed episodes, no agent birth/death turnover, no communication. The non-stationarity explanation is a hypothesis.

**Applicable to GODSEED** — Established: IPPO with shared parameters is a credible MVP baseline, consistent with the brief. Proposed:
- Use one shared GRU policy across all slots and vmap over agents. No agent ID is needed, because slots are reused by unrelated agents.
- Experiment 1 should measure IPPO with and without value clipping.
- Note the batch-vs-minibatch advantage-normalization disagreement with §2 and make it a config flag.
- GODSEED is general-sum (individual survival reward), unlike SMAC's team reward. Independent critics are then the natural formulation, not an approximation.

**Verification** — Opened: https://arxiv.org/abs/2011.09533 (web.fetch); https://arxiv.org/pdf/2011.09533 (full text §4–6). No official repo was identified or opened.

---

### 5. MAPPO — The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games

**Citation** — Yu, Velu, Vinitsky, Gao, Wang, Bayen, Wu (2022). NeurIPS 2022 Datasets & Benchmarks. arXiv:2103.01955. Repo: https://github.com/marlbenchmark/on-policy (PyTorch, MIT).

**Problem formulation** — Cooperative MARL with CTDE. PPO with a centralized value function V(s) (MAPPO) vs local V (IPPO), compared against off-policy baselines.

**Environment assumptions** — MPE, SMAC, Google Research Football, Hanabi. Homogeneous agents share parameters (the repo warns this is the default).

**Architecture** — MLP or recurrent ("num fc" → GRU layers → fc). The critic input is an agent-specific global state (AS/FP variants).

**Learning algorithm** — PPO with PopArt value normalization and GAE. Recurrent-MAPPO splits trajectories into **chunks of length L**; each chunk's RNN state is initialized from the first stored hidden state in the chunk, and training uses BPTT.

**Reward design** — Shared team reward per benchmark.

**Demonstrated emergent behaviors / key results** — Established five suggestions:
1. Value normalization.
2. Critic input with both global and agent-specific features.
3. ≤10 epochs on hard tasks (15 on easy) and **avoid minibatch splitting**. With 1 minibatch, SMAC performance was best on 22 of 23 maps, and the authors attribute this to non-stationarity.
4. Clipping ε < 0.2.
5. Large batch, then tune for sample efficiency.

Appendix: **death masking**. A dead agent's critic input is replaced by a zero vector plus agent ID, which beat leaving the state unchanged or dropping dead steps from value/GAE.

**Evaluation methodology** — Return or win rate at convergence vs off-policy baselines (QMix, MADDPG, etc.). Seeds per testbed: 10 for MPE, 6 for SMAC (median win rate), 6 for GRF, at least 3 for Hanabi. Ablations per factor.

**Limitations** — Cooperative and team-reward only. The centralized critic needs a global state. Dead agents remain dead until episode end, unlike GODSEED's respawn. The repo README itself warns that many papers mis-reproduce MAPPO because hyperparameters are under-specified.

**Applicable to GODSEED** — Established: chunked recurrent PPO with stored chunk-initial states, and the few-epochs/large-batch regime. Proposed:
- MAPPO in GODSEED needs a defined "global state" for a general-sum, open-ended world. Candidates are a local-neighborhood summary or privileged world features, used in the critic only.
- With slot reuse, a "dead" slot is immediately or soon a *new* agent. Insert done=1 at death and a reset at birth instead of death-masking. Use a validity mask to exclude empty-slot steps from all losses.
- Use PopArt or running value normalization, because the death penalty creates heavy-tailed returns.

**Verification** — Opened: https://arxiv.org/abs/2103.01955 (web.fetch); https://arxiv.org/pdf/2103.01955 (full text §5, App. Algorithm 1, C.3 death masking); https://github.com/marlbenchmark/on-policy (README).

---

### 6. R2D2 — Recurrent Experience Replay in Distributed RL

**Citation** — Kapturowski, Ostrovski, Quan, Munos, Dabney (2019). ICLR 2019, OpenReview id r1lyTjAqYX. No official code (OpenReview lists 3 community implementations).

**Problem formulation** — Training RNN value-based agents from distributed prioritized replay. The paper studies **representational drift** and **recurrent state staleness**, the mismatch between stored or zero initial hidden states and those the current network would produce.

**Environment assumptions** — Atari-57 and DMLab-30, partially observable via frame-level input.

**Architecture** — Ape-X/IMPALA-style conv stack followed by an LSTM, with dueling Q-heads.

**Learning algorithm** — n-step (n=5) double Q-learning with an invertible value rescaling h(x) instead of reward clipping. About 256 actors. Fixed-length replay sequences of m=80 overlap by 40 and never cross episode boundaries. Priority is p = η·max|δ| + (1−η)·mean|δ| with η = 0.9. Three hidden-state strategies are compared:
- **Zero start state**
- **Stored state**: the actor's recurrent state is saved in replay.
- **Burn-in**: unroll on a prefix of l=40 or 20 steps without gradient, then train on the remainder.

**Reward design** — Game score, value-rescaled.

**Demonstrated emergent behaviors / key results** — Established:
- Zero start state gives the worst Q-value discrepancy.
- Burn-in partially mitigates staleness early in the sequence and prevents "destructive updates" from inaccurate initial outputs.
- Stored state is more effective.
- **Combined (stored state + burn-in 40) is best**, and the paper uses it.
- Final agent: "quadruples the previous state of the art on Atari-57, matches the state of the art on DMLab-30". First agent above human level on 52 of 57 Atari games.
- Ablation: the LSTM is crucial for peak performance.

**Evaluation methodology** — Human-normalized scores. Q-value discrepancy against the true stored states as a staleness metric. Ablations (clipped rewards, feed-forward vs LSTM).

**Limitations** — Off-policy and replay-based with massive compute (256 actors). Single-agent.

**Applicable to GODSEED** — Established: staleness and burn-in are the conceptual basis for any chunked recurrent training. Proposed:
- In on-policy PPO the hidden state stored at rollout or chunk start is exact for the first epoch. Staleness only grows over later epochs, which argues for few epochs (cf. MAPPO).
- If chunks are short relative to useful memory (e.g., message history), add a short burn-in prefix.
- Sequences must never cross a slot's death/birth boundary unless the reset flag is applied inside the scan.

**Verification** — Opened: https://openreview.net/forum?id=r1lyTjAqYX (abstract via web.fetch); https://openreview.net/pdf?id=r1lyTjAqYX (web.fetch returned only metadata); https://openreview.net/references/pdf?id=Hy7PKCFCQ (a PDF revision on OpenReview, found via web.search and read in full); https://iclr.cc/virtual/2019/poster/648 (seen only as a search result). UNVERIFIED: that the revision I read matches the camera-ready word for word. The quoted numbers match the abstract.

---

### 7. Recurrent PPO practice: CleanRL `ppo_atari_lstm` and PureJaxRL `ppo_rnn`

**Citation** — CleanRL docs, "Proximal Policy Gradient (PPO)", section `ppo_atari_lstm.py` (https://docs.cleanrl.dev/rl-algorithms/ppo/). PureJaxRL `purejaxrl/ppo_rnn.py` (https://github.com/luchris429/purejaxrl). Both implement the 5 LSTM details of §2.

**Problem formulation** — Recurrent PPO under partial observability. CleanRL removes frame stacking (FrameStack 1) to force reliance on memory.

**Environment assumptions** — Vectorized environments. Atari for CleanRL; gymnax environments for PureJaxRL.

**Architecture** — CleanRL: CNN → LSTM. PureJaxRL: `ScannedRNN`, a Flax `nn.scan` over `nn.GRUCell` (hidden 128) whose per-step input is `(obs, reset)`. Inside the scan, `jnp.where(reset, initialize_carry(...), carry)` zeroes the state.

**Learning algorithm** — Save the initial hidden state before each rollout, then recompute the whole sequence during training from that state. PureJaxRL stores `last_done` (meaning "this obs starts a new episode") as the reset flag. GAE uses the *next* step's done flag to cut bootstrapping. Minibatches are formed by **permuting the environment axis** (`jax.random.permutation` over NUM_ENVS, `jnp.take(..., axis=1)`), so time order is preserved. The default config is GRU, NUM_STEPS 128, 4 epochs, 4 minibatches, ε 0.2, entropy 0.01, gradient clip 0.5, γ 0.99, λ 0.95.

**Reward design** — Environment rewards.

**Demonstrated emergent behaviors / key results** — Established (CleanRL, 3 seeds; ppo_atari_lstm vs openai/baselines PPO): Breakout 128.92±31.10 vs 138.98±50.76; Pong 19.78±1.58 vs 19.79±0.67; BeamRider 1536.20±612.21 vs 1591.68±372.95.

**Evaluation methodology** — Episodic return against a reference implementation.

**Limitations** — Truncated BPTT over the whole rollout (no burn-in). Single-agent. The reset convention is easy to get off by one.

**Applicable to GODSEED** — Proposed (direct template):
- Use PureJaxRL's `ScannedRNN` pattern with `reset = slot_born_this_tick` (i.e., the previous step was the previous occupant's death).
- Store `h0` per slot at rollout start and minibatch over the (world × slot) axis, never over time.
- For long rollouts on CPU, split into MAPPO-style chunks with stored chunk-initial states.
- Unit-test the off-by-one property: a slot's new occupant must never see its predecessor's hidden state, and its advantage must not bootstrap from it.

**Verification** — Opened: https://docs.cleanrl.dev/rl-algorithms/ppo/ (web.fetch plus full HTML); https://github.com/luchris429/purejaxrl (web.fetch); https://raw.githubusercontent.com/luchris429/purejaxrl/main/purejaxrl/ppo_rnn.py (source read on the machine); https://api.github.com/repos/luchris429/purejaxrl/contents/purejaxrl (file list).

---

### 8. Recurrent Model-Free RL Can Be a Strong Baseline for Many POMDPs

**Citation** — Ni, Eysenbach, Salakhutdinov (2022). ICML 2022. arXiv:2110.05038. Repo: https://github.com/twni2016/pomdp-baselines (PyTorch, MIT).

**Problem formulation** — Whether a carefully tuned recurrent model-free agent matches specialized methods across POMDP subareas: meta-RL, robust RL, generalization, and temporal credit assignment.

**Environment assumptions** — 21 environments from 6 prior specialized methods, including occluded MuJoCo/PyBullet tasks and meta-RL tasks.

**Architecture** — Recurrent actor and critic (LSTM/GRU) over histories of observations, actions, and rewards. Separate or shared encoders, compared.

**Learning algorithm** — Mainly off-policy TD3/SAC backbones, with on-policy alternatives compared. Context length is tuned (short 5, medium 64, long >100).

**Reward design** — Environment rewards.

**Demonstrated emergent behaviors / key results** — Established:
- Better sample efficiency and asymptotic performance than the specialized methods on **18 of 21** environments.
- Findings:
  1. **Separate RNNs for actor and critic** help; a shared encoder raises gradient norms.
  2. Off-policy backbones improve efficiency in most environments.
  3. Context length matters and is task-specific; start medium.
  4. Inputs must suffice to infer the hidden state. Adding previous rewards can raise return by up to 30%.

**Evaluation methodology** — Learning curves against each prior method on that method's own benchmarks. Ablation over decision factors.

**Limitations** — Single-agent, mostly continuous control. Best settings are problem-dependent; the authors call for automated selection.

**Applicable to GODSEED** — Established: separate actor and critic recurrence, and history inputs that include the previous action and reward. Proposed:
- Feed the agent its previous action, its previous emitted symbol, and the previous reward (or the energy delta it already observes).
- Benchmark shared vs separate GRU trunks in Experiment 1. The action has 5 heads and the critic's targets are heavy-tailed, so gradient interference is plausible.
- Choose chunk length empirically: medium (≈32–64) as the default.

**Verification** — Opened: https://arxiv.org/abs/2110.05038 (web.fetch); https://arxiv.org/pdf/2110.05038 (full text §4–5); https://github.com/twni2016/pomdp-baselines (README).

---

### 9. POPGym — Benchmarking Partially Observable RL

**Citation** — Morad, Kortvelesy, Bettini, Liwicki, Prorok (2023). ICLR 2023 (stated in the PDF header). arXiv:2303.01859. Repo: https://github.com/proroklab/popgym (MIT; baselines on RLlib).

**Problem formulation** — Standardized comparison of memory models in RL, beyond 3D navigation.

**Environment assumptions** — 15 cheap partially observable environments with difficulty levels, e.g., Repeat, Autoencode, Battleship, StatelessCartPole, LabyrinthExplore.

**Architecture** — 13 memory baselines: MLP, PosMLP, FWP, FART, S4D, TCN, frame stacking, LMU, IndRNN, Elman, GRU, LSTM, DNC.

**Learning algorithm** — PPO (RLlib) with each memory model swapped in.

**Reward design** — Environment rewards normalized to [−1, 1]. The metric is MMER (max mean episodic reward).

**Demonstrated emergent behaviors / key results** — Established:
- "The GRU is the best general-purpose memory model, with Elman networks providing the best tradeoff between performance and efficiency."
- Older RNNs beat linear transformers and modern memory models: a supervised-learning-to-RL disconnect.
- Aggregated normalized MMER (my reading of the Fig. 3 table): GRU 0.349, LSTM 0.255, Elman 0.249, MLP 0.067, S4D −0.180.
- Memory-free agents are competitive on some navigation tasks (wall following).
- In some games all 13 models converge to about the same reward, which the authors suspect is a PPO limitation.

**Evaluation methodology** — Normalized MMER across trials. Throughput and memory benchmarks on CPU (Xeon) and GPU (2080Ti).

**Limitations** — Single-agent toy POMDPs. RLlib-based (not JAX). PPO only.

**Applicable to GODSEED** — Established: GRU is a well-founded default memory core, matching the brief. Proposed:
- Keep an MLP (no-memory) control and a frame-stack control in Experiment 1. If MLP ≈ GRU, the environment is not exercising memory.
- Consider an Elman RNN as a cheap CPU alternative.
- Mirror POPGym's warning: equal returns across memory models may reflect the optimizer, not the memory.

**Verification** — Opened: https://arxiv.org/abs/2303.01859 (web.fetch); https://arxiv.org/pdf/2303.01859 (full text, Fig. 3, conclusion); https://github.com/proroklab/popgym (README).

---

### 10. S5 for In-Context RL (Lu et al. 2023)

**Citation** — Lu, Schroecker, Gu, Parisotto, Foerster, Singh, Behbahani (2023). NeurIPS 2023. arXiv:2303.03982. Repo: https://github.com/luchris429/popjaxrl (pure JAX; includes a JAX re-implementation of POPGym).

**Problem formulation** — Use structured state-space models (S5) as RL memory with parallel training, O(1) inference, and correct hidden-state resets.

**Environment assumptions** — bsuite memory length, POPGym (in JAX), long-horizon meta-RL with episodes up to 6400 steps, and random DMControl tasks with random linear projections of observations and actions.

**Architecture** — S5 layers with a **modified associative scan operator that carries a done flag**. When the flag is 1, the accumulated state is replaced, so resets happen *inside* the parallel scan while preserving associativity (proof in Appendix A).

**Learning algorithm** — PPO in the PureJaxRL style.

**Reward design** — Environment rewards.

**Demonstrated emergent behaviors / key results** — Established: asymptotically faster than Transformers in sequence length. The abstract says S5 beats RNNs on memory tasks while running more than 5× faster. The intro says POPGym-in-JAX gives more than 30× end-to-end evaluation speedups, and that S5 beats GRU there while running more than 6× faster. It also solves "Repeat Hard" and adapts out of distribution on held-out projected tasks.

**Evaluation methodology** — Returns and wall-clock time across architectures.

**Limitations** — Speedups were measured on accelerators. S5 adds implementation complexity, and the benefit grows with sequence length.

**Applicable to GODSEED** — Proposed:
- Keep GRU for the MVP and treat S5-with-reset as a later upgrade for long-memory culture experiments.
- The reset-in-scan trick is a general pattern worth reusing (in `lax.associative_scan`) if parallel-in-time memory is ever needed.
- On 4 vCPU, measure GRU (`lax.scan`) vs S5 throughput before switching. The 5–6× numbers are not CPU numbers.

**Verification** — Opened: https://arxiv.org/abs/2303.03982 (web.fetch); https://arxiv.org/pdf/2303.03982 (full text §1, §3); https://github.com/luchris429/popjaxrl (README). Not opened: the github.com/luchris429/s5rl link given in the paper body.

---

### 11. GTrXL — Stabilizing Transformers for RL

**Citation** — Parisotto, Song, Rae, Pascanu, Gulcehre, Jayakumar, Jaderberg, Lopez Kaufman, Clark, Noury, Botvinick, Heess, Hadsell (2020). ICML 2020, PMLR 119:7487–7498. arXiv:1910.06764.

**Problem formulation** — Make transformer memory trainable with RL objectives in POMDPs.

**Environment assumptions** — DMLab-30 (multi-task), Numpad, and Memory Maze.

**Architecture** — Transformer-XL with two changes:
1. **Identity map reordering**: LayerNorm only on the submodule input stream, which gives an identity path from input to output.
2. **Gating layers replacing residuals**: the best variant uses GRU-type gates, with gate bias b_g > 0 so each block starts near the identity.

The main runs use 12 layers, embedding 256, memory 512.

**Learning algorithm** — V-MPO (on-policy MPO variant).

**Reward design** — Environment rewards.

**Demonstrated emergent behaviors / key results** — Established (DMLab-30 mean human-normalized score at 10B steps): LSTM 99.3±1.0; TrXL 5.0±0.2; TrXL-I 107.0±1.2; **GTrXL (GRU) 117.6±0.3**. GTrXL beats MERLIN, an external-memory agent, and shows hyperparameter and seed robustness comparable to LSTM.

**Evaluation methodology** — Human-normalized scores. A sensitivity analysis over 25 hyperparameter/seed samples. Parameter-controlled comparisons.

**Limitations** — Huge compute (10B frames). The transformer cost per step is unattractive for CPU-only, many-agent rollouts.

**Applicable to GODSEED** — Established: naive transformers fail under RL, and gated identity-initialized residuals fix this. Proposed:
- Out of scope for the CPU MVP.
- If attention is used over the *masked set* of nearby agents/objects (not over time), borrow pre-LayerNorm plus gated, identity-biased residuals for stability.

**Verification** — Opened: https://arxiv.org/abs/1910.06764 (web.fetch); https://arxiv.org/pdf/1910.06764 (full text, Table 1); https://proceedings.mlr.press/v119/parisotto20a.html (venue and pages).

---

### 12. Population Based Training (PBT)

**Citation** — Jaderberg, Dalibard, Osindero, Czarnecki, Donahue, Razavi, Vinyals, Green, Dunning, Simonyan, Fernando, Kavukcuoglu (2017). arXiv:1711.09846 (preprint; DeepMind).

**Problem formulation** — Jointly optimize model weights and hyperparameters within one training run's wall-clock budget, discovering hyperparameter *schedules*.

**Environment assumptions** — RL (DeepMind Lab, Atari, StarCraft II), machine translation, GANs. Asynchronous workers.

**Architecture** — Agnostic. RL members are A3C-style agents: UNREAL, FeUdal Networks, and SC2 baselines.

**Learning algorithm** — Each member trains normally and becomes "ready" after 1×10^6 to 10×10^6 agent steps since its last ready point.
- **Exploit**: either (a) a Welch t-test against a random member over the last 10 episodic rewards, or (b) **truncation selection**: if in the bottom 20%, copy the weights and hyperparameters of a uniformly sampled top-20% member.
- **Explore**: either **perturb** each hyperparameter by ×0.8 or ×1.2, or resample from the prior.

**Reward design** — Fitness is the task's own metric: episodic reward, BLEU, or Inception score.

**Demonstrated emergent behaviors / key results** — Established: faster wall-clock convergence and higher final performance on the RL suites, with adaptive LR and entropy schedules discovered automatically. RL population sizes ranged from 10 to 80; 20–40 was sufficient for consistent gains, and larger helped with diminishing returns. Small populations can get stuck because PBT is greedy. Truncation selection worked better for GANs.

**Evaluation methodology** — PBT vs the same population trained without PBT, on equal compute.

**Limitations** — Greedy and short-horizon (it can favor hyperparameters that pay off quickly). Weight-copying collapses diversity. Asynchronous infrastructure.

**Applicable to GODSEED** — Established: truncation 20/20 with perturbation 0.8/1.2 is a simple recipe that can be vmapped. Proposed:
- In GODSEED, PBT should operate **across independent worlds** (each world is a member), with fitness = mean survival utility only.
- Never include communication or cooperation metrics in fitness.
- Weight copying breaks the independence of worlds. Either confine PBT to a hyperparameter-tuning phase, or treat the PBT population as one experimental unit and replicate whole populations across seeds.
- On 4 vCPU, a population of 8–16 small worlds per vmap batch is a plausible starting point (projected, not measured).

**Verification** — Opened: https://arxiv.org/abs/1711.09846 (web.fetch, which returned the paper text); https://arxiv.org/pdf/1711.09846 (full text §3–4).

---

### 13. Capture the Flag / FTW (Jaderberg et al. 2019)

**Citation** — Jaderberg et al. (18 authors) (2019). "Human-level performance in 3D multiplayer games with population-based reinforcement learning", *Science*, DOI 10.1126/science.aau6249. arXiv:1807.01281. UNVERIFIED: volume, issue, and pages (I did not open the Science page).

**Problem formulation** — 2v2 Quake III Arena CTF from pixels and game points only, with independent learners among teammates and opponents.

**Environment assumptions** — Procedurally generated indoor and outdoor maps. First-person RGB. Sparse win/loss signal. Thousands of parallel matches.

**Architecture** — A **two-timescale recurrent agent** with fast and slow LSTM cores. The slow core updates every τ steps and supplies a prior to the fast core's stochastic latent (variational KL term). Pixel-control auxiliary losses and external memory.

**Learning algorithm** — Two-tier optimization:
- **Inner loop**: each agent runs RL (multi-step policy gradient plus value) on its own *internal reward* r_t = w(ρ_t), where ρ_t are game-point events.
- **Outer loop**: PBT with population P=30 evolves w and hyperparameters. If an agent's Elo-estimated win probability against a sampled member is below 70%, it copies the winner's policy, w, and hyperparameters, then perturbs them.
- **Matchmaking** biases co-players toward similar skill.

**Reward design** — Win/loss provides fitness. Dense internal rewards are learned per agent.

**Demonstrated emergent behaviors / key results** — Established: human-level play, with win rates exceeding strong humans as teammates and as opponents. Behaviors such as navigating, following a teammate, and base defence emerge; representations encode game state, and individual neurons code features such as "teammate holding the flag". Professional testers practicing for 12 hours won 25% of games (6.3% draws) against a fixed agent pair.

**Evaluation methodology** — Team Elo from tournaments with ad hoc teams, including humans and built-in bots. Ablations: UNREAL self-play, self-play with reward shaping, PBT with reward shaping, and FTW without the temporal hierarchy. Behavior clustering. Probing of internal state.

**Limitations** — Massive compute. A designed competitive game. The internal rewards are optimized for winning, which is a shaped objective.

**Applicable to GODSEED** — Established: population co-training gives diverse co-players and stabilizes independent multi-agent RL. Multi-timescale recurrence helps. Proposed:
- **Do not** evolve internal reward weights over social events (messages, trades). That is exactly the kind of indirect shaping GODSEED forbids.
- If any outer loop is used, fitness must be survival or reproduction only.
- FTW's probing methodology (t-SNE plus single-unit selectivity) is directly reusable for Experiment 2: decode world features from the GRU state and symbol usage.

**Verification** — Opened: https://arxiv.org/abs/1807.01281 (web.fetch, abstract and DOI); https://arxiv.org/pdf/1807.01281 (full text, Methods).

---

### 14. Evolution Strategies as a Scalable Alternative to RL (OpenAI-ES)

**Citation** — Salimans, Ho, Chen, Sidor, Sutskever (2017). arXiv:1703.03864 (preprint).

**Problem formulation** — Black-box optimization of policy parameters as an alternative to MDP-based RL.

**Environment assumptions** — MuJoCo (including 3D humanoid) and Atari. Episodic fitness.

**Architecture** — Standard policy networks with **virtual batch normalization** and other reparameterizations. The authors say these "greatly improve the reliability" and that ES is brittle without them.

**Learning algorithm** — Gaussian perturbation ES: θ ← θ + α·(1/(nσ))·Σ F_i ε_i.
- **Antithetic (mirrored) sampling.**
- **Fitness shaping by rank transformation.**
- Weight decay.
- Fixed σ: adapting σ gave no benefit.
- **Common random numbers / shared seeds**, so workers exchange only scalars.

**Reward design** — Total episodic return. No discounting and no value function.

**Demonstrated emergent behaviors / key results** — Established:
- Linear speedups to more than 1,000 workers; 1,440 workers solve 3D humanoid in under 10 minutes.
- On Atari, ES matched A3C's final performance on most games using 3×–10× more data. With about 1 hour on 720 CPUs, it was better on 23 games and worse on 28 versus A3C's published 1-day results.
- Invariant to frame-skip, tolerant of long horizons and delayed rewards.

**Evaluation methodology** — Comparison with A3C/TRPO published results. Wall-clock scaling.

**Limitations** — Lower data efficiency. Needs many parallel evaluations. Exploration is limited to parameter noise.

**Applicable to GODSEED** — Established: rank shaping, antithetic pairs, and seed-based reconstruction are cheap and CPU-friendly. Proposed:
- For the Darwinian/Lamarckian regimes, ES is a natural *outer loop* over initial-weight genomes, with fitness = lifetime survival utility.
- Delayed-reward invariance suits survival.
- Implement via evosax `Open_ES` (§16) rather than custom code.

**Verification** — Opened: https://arxiv.org/abs/1703.03864 (web.fetch, which returned the paper text); https://arxiv.org/pdf/1703.03864 (full text §2–4).

---

### 15. Deep Neuroevolution: Genetic Algorithms (Deep GA)

**Citation** — Such, Madhavan, Conti, Lehman, Stanley, Clune (2017). arXiv:1712.06567 (Uber AI Labs). UNVERIFIED: a later peer-reviewed venue. The paper links code at http://bit.ly/2K17KxX, which I did not open.

**Problem formulation** — Whether a gradient-free GA can train deep networks (more than 4M parameters) for hard RL.

**Environment assumptions** — 13 Atari games (1B frames, matching the ES paper), humanoid locomotion, and Image Hard Maze (deceptive).

**Architecture** — DQN-style CNN with 4M+ parameters.

**Learning algorithm** — **Truncation selection**: the top T become parents. Offspring get Gaussian mutation θ' = θ + σε. **No crossover.** **Elitism**: the elite is chosen by re-evaluating the top 10 on 30 extra episodes. **Compact encoding**: a genome is the initialization seed plus the list of mutation seeds, from which θ is reconstructed. Novelty-search variant.

**Reward design** — Episodic score as fitness. Novelty as a behavioral-distance alternative.

**Demonstrated emergent behaviors / key results** — Established:
- Competitive with DQN, A3C, and ES on some games.
- **Random search** beats DQN on 3/13 games, A3C on 6/13, and ES on 3/13.
- GA plus novelty search solves Image Hard Maze where reward-maximizers fail.
- About 4 h on one desktop, or about 1 h on 720 cores.
- Compression up to about 10,000× (8,000–50,000× observed).
- On humanoid, the GA took about 15× longer to perform slightly worse than ES.

**Evaluation methodology** — Best agent of multiple independent runs (5 for Atari, 10 for the maze), compared with published baselines.

**Limitations** — Reporting the best of a few runs. Noisy fitness. Weak on continuous control.

**Applicable to GODSEED** — Proposed:
- Seed-chain genomes give GODSEED **cheap, exact lineage provenance**. Each newborn's initial weights are reproducible from (init_seed, [mutation seeds]), which helps the Darwinian regime and replay/analysis.
- Elite re-evaluation addresses noisy survival fitness.
- Random search is a mandatory sanity baseline: if random search ≈ evolution, the selection signal is weak.
- Novelty-style diversity pressure should use behavior descriptors, never communication rewards.

**Verification** — Opened: https://arxiv.org/abs/1712.06567 (web.fetch); https://arxiv.org/pdf/1712.06567 (full text §3–5).

---

### 16. evosax: JAX-based Evolution Strategies

**Citation** — Lange (2022). arXiv:2212.04180 (5-page preprint; paper describes v0.1.0, Dec 2022). Repo: https://github.com/RobertTLange/evosax. The README on 2026-12-05 says v0.3.2, Python ≥ 3.10.

**Problem formulation** — Hardware-accelerated, `jit`/`vmap`/`pmap`-compatible ES library.

**Environment assumptions** — Any fitness function. Includes rollout wrappers for gymnax and Brax, BBOB functions, and vision tasks.

**Architecture** — `ask`–`eval`–`tell` API. The paper lists 30 algorithms; the README says 30+, e.g., CMA-ES, OpenAI-ES (`Open_ES`, Salimans et al.), SNES, PGPE, `SimpleGA` (Such et al.), Diffusion Evolution, and persistent/noise-reuse ES. Utilities cover parameter reshaping between pytrees and flat vectors, fitness shaping, restarts, and ClipUp.

**Learning algorithm** — As implemented per strategy.

**Reward design** — N/A (user-defined fitness).

**Demonstrated emergent behaviors / key results** — Established: Brax comparisons of OpenAI-ES, PGPE, SNES, and Sep-CMA-ES (population 256, 3 runs). One line of code parallelizes runs across seeds or hyperparameters. evosax is the ES backend for much of EvoJAX. DPO/LPO (§17) was built on evosax.

**Evaluation methodology** — Example benchmark curves. No systematic speed study in the 5-page paper.

**Limitations** — **The API changed between versions.** The README now shows `es.init(key, solution, params)`, `es.ask(key, state, params)`, and `es.tell(key, population, fitness, state, params)`, with `SimpleGA` initialized from an explicit population plus fitness. Code written for the 2022 API will break. GPU-focused messaging.

**Applicable to GODSEED** — Proposed:
- If evolutionary regimes use gradient-free outer loops, add evosax as a pinned dependency (e.g., `evosax==0.3.2`). Per CREW rules this requires sign-off on the shared `pyproject.toml`.
- Use `SimpleGA` or `Open_ES` with fitness = per-genome lifetime survival.
- Alternatively, GODSEED's in-world birth/death selection *is* the GA. evosax is then only needed for offline/meta experiments, which avoids a dependency.

**Verification** — Opened: https://arxiv.org/abs/2212.04180 (web.fetch); https://arxiv.org/pdf/2212.04180 (full text); https://github.com/RobertTLange/evosax (web.fetch); https://raw.githubusercontent.com/RobertTLange/evosax/main/README.md (full README).

---

### 17. PureJaxRL and Discovered Policy Optimisation (DPO)

**Citation** — Lu, Kuba, Letcher, Metz, Schroeder de Witt, Foerster (2022). "Discovered Policy Optimisation", NeurIPS 2022, arXiv:2210.05639. Repo: https://github.com/luchris429/purejaxrl (Apache-2.0; the README asks users to cite the DPO paper).

**Problem formulation** — DPO meta-learns a "drift" function within the Mirror Learning framework (which contains TRPO and PPO), keeping theoretical guarantees. PureJaxRL is the end-to-end JAX training infrastructure that makes such meta-evolution feasible.

**Environment assumptions** — JAX-native environments (gymnax, Brax, MinAtar). Everything lives on the accelerator.

**Architecture** — Single-file PPO, PPO-RNN (GRU, see §7), DQN, and DPO-continuous. The whole training loop (env step, rollout `lax.scan`, GAE, update epochs) is `jit`-compiled and `vmap`-able over seeds and hyperparameters.

**Learning algorithm** — LPO: the drift function is a 1-hidden-layer, 128-unit MLP, meta-trained with ES via evosax (population 32, 672 generations, σ init 0.04). DPO is a closed-form distillation of LPO's insights, e.g., "rollback" optimism for low-reward actions.

**Reward design** — Environment rewards. Meta-fitness is final return.

**Demonstrated emergent behaviors / key results** — Established:
- LPO and DPO beat PPO on Brax and transfer to unseen environments.
- LPO meta-training took about 2 days on 4 V100s.
- README claims: more than 1000× faster than standard PyTorch RL when running many agents in parallel on GPUs; 10× faster than CleanRL without vectorization (single-thread plot); 2048 PPO agents in half the time of one PyTorch agent on a single GPU.

**Evaluation methodology** — Brax returns over seeds. Speed plots against CleanRL.

**Limitations** — Requires the environment to be pure JAX. Speed claims are GPU-centric. Single-file code is not designed as a library.

**Applicable to GODSEED** — Established: the PureJaxRL pattern is a fully jitted `train(rng)` with `lax.scan` rollouts and `vmap` over seeds, which matches the CREW rule of no Python per-agent loops. Proposed:
- Structure GODSEED training as `jit(vmap(train))` over independent worlds (= experimental units).
- On 4 vCPU, keep the number of vmapped worlds small and profile. Expect CPU speedups far below the GPU claims (UNVERIFIED for CPU).
- Copy `ScannedRNN` and the GAE-with-next-done code verbatim as a reference, with attribution.

**Verification** — Opened: https://arxiv.org/abs/2210.05639 (web.fetch); https://arxiv.org/pdf/2210.05639 (full text, Appendix Table 1); https://github.com/luchris429/purejaxrl (README); https://raw.githubusercontent.com/luchris429/purejaxrl/main/purejaxrl/ppo_rnn.py. Not opened: https://chrislu.page/blog/meta-disco/.

---

### 18. ERL — Evolution-Guided Policy Gradient in RL

**Citation** — Khadka, Tumer (2018). NeurIPS 2018 (per the arXiv comments). arXiv:1805.07917. UNVERIFIED: authors' code URL (CEM-RL says it used "one given by the authors"; I did not open it).

**Problem formulation** — Combine EA strengths (fitness-based temporal credit assignment, diverse exploration, stability) with off-policy deep RL's gradient efficiency.

**Environment assumptions** — 6 MuJoCo continuous-control tasks: HalfCheetah, Swimmer, Reacher, Ant, Hopper, Walker2d.

**Architecture** — A population of k=10 actor networks plus one DDPG actor-critic.

**Learning algorithm** — The EA evaluates actors by episodic fitness and applies selection, crossover, and mutation (10% Gaussian strength, mutation fraction 0.1, super-mutation and reset probability 0.05), with elites protected. **All population rollouts fill a shared replay buffer** from which DDPG learns. **Synchronization**: every ω generations the RL actor's weights are copied over the weakest population member.

**Reward design** — Fitness is episodic return. The DDPG learner uses per-step rewards.

**Demonstrated emergent behaviors / key results** — Established: ERL significantly outperforms DDPG on all benchmarks and beats pure EA and PPO on most. Whether the inserted RL actor became an elite, was selected, or was discarded varied by task: HalfCheetah 83.8% elite, while on Swimmer it was discarded 76.0% of the time. So gradient injection is not uniformly useful, and the EA filters it.

**Evaluation methodology** — Champion tested on 5 task instances. Environment steps counted cumulatively over the whole population. 5 seeds, mean ± std.

**Limitations** — Off-policy, continuous control, single-agent. Only 5 seeds; CEM-RL reports slightly different ERL numbers with 10 seeds and the released code.

**Applicable to GODSEED** — Established: copying RL-trained weights into an evolving population is mechanically a **Lamarckian** step, and the EA can reject harmful injections. Proposed:
- GODSEED's Lamarckian regime (offspring inherit learned weights) and Darwinian regime (offspring inherit the *initial* genome) map onto ERL with and without synchronization. That gives a clean ablation.
- ERL's shared replay buffer does not transfer to on-policy PPO without importance correction. Keep inheritance at the parameter level.
- Track the fate of injected or inherited weights (elite / selected / discarded), as ERL's table does.

**Verification** — Opened: https://arxiv.org/abs/1805.07917 (web.fetch); https://arxiv.org/pdf/1805.07917 (full text, Algorithm 1, Table 1, App. A).

---

### 19. CEM-RL — Combining Evolutionary and Gradient-Based Policy Search

**Citation** — Pourchot, Sigaud (2018/2019). ICLR 2019 (per the arXiv comments). arXiv:1810.01222. UNVERIFIED: code URL (the paper footnotes a PyTorch implementation that I did not open).

**Problem formulation** — A more principled ES + RL hybrid than ERL: gradient steps are applied to *samples* of the ES distribution.

**Environment assumptions** — MuJoCo: half-cheetah, hopper, walker2d, swimmer, ant (v2).

**Architecture** — Actor population sampled from a CEM Gaussian (mean actor π_µ, diagonal covariance Σ), plus one shared TD3 (or DDPG) critic.

**Learning algorithm** — Each iteration:
1. Sample a population from (π_µ, Σ).
2. **Half** of the population is evaluated directly.
3. The other half first take a fixed number of critic-guided policy-gradient steps (TD3), then are evaluated.
4. The top half of the combined population updates π_µ and Σ.
5. All evaluation transitions go to the replay buffer.

**Reward design** — Episodic return for CEM. Per-step reward for the critic.

**Demonstrated emergent behaviors / key results** — Established: CEM-TD3 outperforms CEM, TD3, and ERL on most tasks. The authors also observe that tanh vs ReLU actors can change results significantly and suggest architecture search.

**Evaluation methodology** — 10 runs per curve, explicitly contrasted with ERL's 5 seeds. Raises reproducibility concerns.

**Limitations** — Continuous control. Off-policy critic required. Single-agent.

**Applicable to GODSEED** — Proposed:
- CEM-RL's "half evolved-only, half evolved+learned" split is a template for a within-run control. Run a fraction of lineages or worlds with learning disabled, which measures the Baldwin effect (§20–21) under identical selection.
- The tanh/ReLU sensitivity echoes §3, so fix the activation in configs and record it.

**Verification** — Opened: https://arxiv.org/abs/1810.01222 (web.fetch); https://arxiv.org/pdf/1810.01222 (full text §4–5).

---

### 20. Hinton & Nowlan (1987) — How Learning Can Guide Evolution (Baldwin effect)

**Citation** — Hinton, Nowlan (1987). *Complex Systems* 1, 495–502. Author-hosted scan at https://www.cs.toronto.edu/~hinton/absps/baldwin.pdf.

**Problem formulation** — Can lifetime learning accelerate evolution without inheritance of acquired characteristics (i.e., without Lamarckism)?

**Environment assumptions** — An extreme "needle in a haystack" fitness landscape. Only one exact configuration of 20 connections confers extra fitness.

**Architecture** — A genotype of 20 genes with alleles 1, 0, or ? (? = a learnable switch).

**Learning algorithm** — Each organism makes 1000 learning trials during its lifetime, each trying a random setting of its ? switches. Switches freeze once the good net is found. A Holland-style GA produces each generation of 1000 organisms through 1000 matings of distinct parents. Initial alleles are drawn with p(?)=0.5 and 0.25 each for 1 and 0, so about 10 decisions are genetic and about 10 are learned.

**Reward design** — Fitness is conferred only by reaching the good net. UNVERIFIED: the exact dependence of fitness on how early in life it is found. Standard accounts say earlier = fitter, but the text I could read omits the formula.

**Demonstrated emergent behaviors / key results** — Established: learning creates a "zone of increased fitness" around the spike, so evolution with learning finds the good genotype. The same problem "was never solved by an evolutionary search without learning". The mechanism: a good genotype's expected number of good immediate descendants is below 1 without learning and above 1 with learning. Selection pressure to fix the last few connections genetically is weak, because a few learning trials almost always suffice: partial genetic assimilation.

**Evaluation methodology** — Allele-frequency trajectories over generations, from a single simulation setup.

**Limitations** — A toy landscape. Learning is random search with perfect recognition of success (footnote 2 acknowledges recognition is assumed). Its scope was later questioned (see §21's abstract).

**Applicable to GODSEED** — Established (in principle): Darwinian inheritance plus within-life RL can outperform evolution alone even with no Lamarckian transfer. Proposed:
- Measure **genetic accommodation** in GODSEED's Darwinian regime: performance "at birth" (t=0, before any gradient step), tracked across generations.
- Include an evolution-only control (learning rate 0) and a learning-only control (no selection).

**Verification** — Opened: https://www.cs.toronto.edu/~hinton/absps/baldwin.pdf (web.fetch returned OCR text; the PDF itself is a scanned image). http://www.cs.toronto.edu/~hinton/absps/evolution.htm (web.fetch; HTML reprint, also truncated). The wpmedia.wolfram.com and pages.ucsd.edu mirrors appeared only as web.search results and were not opened. UNVERIFIED: the exact fitness formula.

---

### 21. [ADDED] Meta-Learning by the Baldwin Effect (Fernando et al. 2018)

*Added because it is the deep-RL instantiation of GODSEED's Darwinian regime: evolving initial weights and learning hyperparameters for within-life gradient learning.*

**Citation** — Fernando, Sygnowski, Osindero, Wang, Schaul, Teplyashin, Sprechmann, Pritzel, Rusu (2018). arXiv:1806.07917. GECCO 2018 Companion. DOI conflict: the arXiv page lists 10.1145/3205651.3205763, while a web.search result for the ACM DL shows 10.1145/3205651.3208249. UNVERIFIED which DOI is correct.

**Problem formulation** — Show empirically that the Baldwin effect (evolution of what is genetically specified, with learning *not* inherited) can evolve few-shot supervised and RL learners. Compared against MAML.

**Environment assumptions** — Task distributions for few-shot sinusoid regression and RL task distributions (per the abstract and discussion).

**Architecture** — Standard deep networks whose **initial parameters and learning hyperparameters** are the genotype.

**Learning algorithm** — Outer loop: evolution over genotypes. Inner loop: ordinary gradient learning from the inherited initialization. No second-order gradients are needed, and any number of inner steps is allowed.

**Reward design** — Fitness is performance after within-life learning.

**Demonstrated emergent behaviors / key results** — Established: competitive with MAML; MAML is more data-efficient in simple cases. Supervised tasks showed genetic accommodation of the prior (e.g., an initially sinusoidal prior). In RL task distributions, evolution selected **high learning rates and low discount factors**, with "at birth" behavior biasing learning. Rapid learning remained selected throughout, with no complete genetic accommodation.

**Evaluation methodology** — Learning curves and post-learning performance compared with MAML. Inspection of evolved hyperparameters and initial behavior.

**Limitations** — Small-scale tasks. Short conference-companion format.

**Applicable to GODSEED** — Proposed:
- Define the Darwinian genome as (initial GRU actor-critic weights, LR, entropy coefficient, γ), with no inheritance of post-learning weights.
- Expect evolved high LR and low γ (an Established tendency in their tasks). In a survival world, low γ could suppress long-horizon behaviors such as cooperation, so log evolved γ trajectories.
- Bound hyperparameters to prevent degenerate genomes.

**Verification** — Opened: https://arxiv.org/abs/1806.07917 (web.fetch); https://arxiv.org/pdf/1806.07917 (full text, §5).

---

### 22. JaxMARL — see Part A

Covered in full in Part A §3 (JaxMARL). Algorithm-side notes: JaxMARL's IPPO and MAPPO are built on PureJaxRL; use its IPPO-RNN/MAPPO-RNN single-file implementations as a reference only (CREW rules), not as a dependency. The GitHub URL github.com/FLAIROx/JaxMARL now redirects to github.com/bold-lab-ai/JaxMARL (observed by the Part B reviewer).

### Cross-cutting checklist for GODSEED (Proposed, derived from the works above)

1. **Episode boundaries per slot.** done=1 on death means no bootstrap and the death penalty applies. The hidden-state reset is applied on the newborn's first step, using PureJaxRL's `last_done` convention. Rollout end or world time limit means truncation, so bootstrap (§2, §7).
2. **Masked factorized heads.** Joint log-prob is the sum over *active* heads. Invalid options get a large negative logit. Entropy is computed per head and logged (§2).
3. **PPO defaults to start from.**
   - ε 0.1–0.2, value clipping optional (IPPO ablation).
   - Gradient clip 0.5, Adam ε 1e-5, policy output init 0.01.
   - Observation and value normalization (PopArt or running statistics).
   - ≤10 epochs with few minibatches, minibatched over (world × slot), never over time (§2–5).
4. **Memory.** GRU core with optional separate critic GRU (§8–9). Chunked BPTT with stored chunk-initial states, plus burn-in if chunks are short (§5–6). MLP and frame-stack controls (§9).
5. **Evolution.** Darwinian genome = initial weights plus bounded hyperparameters. The Lamarckian variant copies learned weights (ERL-style). Seed-chain genomes give provenance (§15). Fitness = survival only (§12–13). Include evolution-only, learning-only, and random-search controls (§15, §19–20).
6. **Experimental unit.** `jit(vmap(train))` over independent worlds. Avoid PBT weight copying across worlds that are counted as independent (§12, §17).

---

### References (Part B)
All URLs below were opened by me with web.fetch, or downloaded in full from the same host on the working machine (arXiv/OpenReview PDFs, raw GitHub files).

- https://arxiv.org/abs/1707.06347 · https://arxiv.org/pdf/1707.06347
- https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/
- https://docs.cleanrl.dev/rl-algorithms/ppo/
- https://arxiv.org/abs/2006.05990 · https://arxiv.org/pdf/2006.05990
- https://arxiv.org/abs/2011.09533 · https://arxiv.org/pdf/2011.09533
- https://arxiv.org/abs/2103.01955 · https://arxiv.org/pdf/2103.01955
- https://github.com/marlbenchmark/on-policy
- https://openreview.net/forum?id=r1lyTjAqYX · https://openreview.net/pdf?id=r1lyTjAqYX (metadata only) · https://openreview.net/references/pdf?id=Hy7PKCFCQ
- https://github.com/luchris429/purejaxrl · https://raw.githubusercontent.com/luchris429/purejaxrl/main/purejaxrl/ppo_rnn.py · https://api.github.com/repos/luchris429/purejaxrl/contents/purejaxrl
- https://arxiv.org/abs/2110.05038 · https://arxiv.org/pdf/2110.05038
- https://github.com/twni2016/pomdp-baselines
- https://arxiv.org/abs/2303.01859 · https://arxiv.org/pdf/2303.01859
- https://github.com/proroklab/popgym
- https://arxiv.org/abs/2303.03982 · https://arxiv.org/pdf/2303.03982
- https://github.com/luchris429/popjaxrl
- https://arxiv.org/abs/1910.06764 · https://arxiv.org/pdf/1910.06764
- https://proceedings.mlr.press/v119/parisotto20a.html
- https://arxiv.org/abs/1711.09846 · https://arxiv.org/pdf/1711.09846
- https://arxiv.org/abs/1807.01281 · https://arxiv.org/pdf/1807.01281
- https://arxiv.org/abs/1703.03864 · https://arxiv.org/pdf/1703.03864
- https://arxiv.org/abs/1712.06567 · https://arxiv.org/pdf/1712.06567
- https://arxiv.org/abs/2212.04180 · https://arxiv.org/pdf/2212.04180
- https://github.com/RobertTLange/evosax · https://raw.githubusercontent.com/RobertTLange/evosax/main/README.md
- https://arxiv.org/abs/2210.05639 · https://arxiv.org/pdf/2210.05639
- https://arxiv.org/abs/1805.07917 · https://arxiv.org/pdf/1805.07917
- https://arxiv.org/abs/1810.01222 · https://arxiv.org/pdf/1810.01222
- https://www.cs.toronto.edu/~hinton/absps/baldwin.pdf · http://www.cs.toronto.edu/~hinton/absps/evolution.htm
- https://arxiv.org/abs/1806.07917 · https://arxiv.org/pdf/1806.07917
- https://arxiv.org/abs/2311.10090 · https://arxiv.org/pdf/2311.10090
- https://github.com/FLAIROx/JaxMARL


## Part C: Open-endedness, quality-diversity and artificial life

**Cluster synthesis (what this tells GODSEED).** (1) Every verified system here that keeps innovating has a *coupled, co-changing* source of challenges: agent-environment pairs (POET), organisms that are each other's environment (Tierra parasites, Chromaria planters, Avida competition), or locally mutable rules (Flow-Lenia). A fixed environment with a fixed reward runs out of novelty: original POET's ANNECS curve plateaus, Bedau's activity statistics show no cumulative trend in early ALife models, and many PolyWorld worlds settle into a few simple recurring "species". (2) *Minimal criteria* (survive or reproduce, pass/fail) produce divergence without a hand-designed objective. GODSEED's survival-only reward is a minimal criterion in spirit. Soros & Stanley's controls show that the criterion only helps if it is non-trivial, if agents create new ways to satisfy it, and if agents choose their own interactions. (3) Measurement must come before claims. Use neutral or shadow baselines (Bedau), persistence filters (MODES), novelty plus learnability *to a stated observer* (Hughes et al.), and ANNECS-style "novel and eventually solved" counts. Separate hallmarks from mechanisms (Taylor et al.). (4) Avida's EQU result is the cleanest causal template: complex traits arise when simpler intermediate behaviours are *themselves* selectively favoured. It also warns that pathways are contingent, so the experimental unit must be the independent run (23/50 runs, not individual organisms). (5) In engineering terms, QDax and Flow-Lenia show these algorithms port cleanly to JAX. MAP-Elites/QD archives over behaviour descriptors are a cheap, CPU-feasible way to *measure* and *seed* behavioural diversity across GODSEED runs without rewarding communication or cooperation directly.

---

### 1. POET — Paired Open-Ended Trailblazer (Wang, Lehman, Clune & Stanley 2019)

**Citation** — R. Wang, J. Lehman, J. Clune, K. O. Stanley. "Paired Open-Ended Trailblazer (POET): Endlessly Generating Increasingly Complex and Diverse Learning Environments and Their Solutions." arXiv:1901.01753 (v1 7 Jan 2019, v3 21 Feb 2019; 28 pp.). Uber AI Labs. Code: github.com/uber-research/poet (shared with Enhanced POET). A peer-reviewed venue for this version is UNVERIFIED (a short GECCO 2019 version is commonly cited; not checked).

**Problem formulation** — Generate learning environments *and* their solutions at the same time, in an open-ended tree, instead of solving one human-chosen task. Each environment E is paired with an agent θ. Every iteration POET (i) mutates environments eligible to reproduce, (ii) optimizes each paired agent, and (iii) attempts *transfers* ("goal switching") of agents between environments.

**Environment assumptions** — 2-D BipedalWalker-Hardcore-style obstacle courses. Each environment is encoded by five parameters (stump height, gap width, step height, step number, surface roughness). Episodes run up to 2,000 steps, and an environment counts as "solved" when the walker reaches the end with score ≥230. Single agent, deterministic environment given its seed.

**Architecture** — Feed-forward MLP: 24 inputs, 4 outputs, 2 hidden layers of 40 tanh units (following Ha).

**Learning algorithm** — OpenAI-style Evolution Strategies (512 perturbations per step, Adam; lr 0.01→0.001, noise σ 0.1→0.01). Adam state, learning rate and σ are reset on transfer or creation. Children are admitted only if they pass a minimal criterion (MC) 50 ≤ E_child(θ_child) ≤ 300, ranked by novelty (k=5 nearest neighbours, L2, over the environment encoding against an archive). The active population is capped (20 environments in the main runs).

**Reward design** — Fixed task reward of the BipedalWalker domain. The open-endedness comes from environment generation plus the MC ("not too easy, not too hard"), not from reward shaping.

**Demonstrated emergent behaviors / key results** — Established: POET solves environments rated "extremely challenging" that ES from scratch cannot solve (5 ES runs each fail to reach 230). A direct-path curriculum control also fails on them. Transfers are essential. Mean POET iterations to solve challenging / very / extremely challenging environments: 638±133, 1,180±343, 2,178±368. Three runs of up to 25,200 iterations, each taking about 10 days on 256 CPU cores.

**Evaluation methodology** — ES-alone and direct-path-curriculum controls on POET-generated environments; difficulty classes defined against the Hardcore reference ranges; coverage analysis over 3,000 sampled environments.

**Limitations** — Novelty is measured in a hand-designed, domain-specific encoding. The encoding is bounded, so novelty eventually runs out (shown later in Enhanced POET). Very compute-heavy. Single-agent.

**Applicable to GODSEED** — Established: MC-gated environment generation plus cross-niche transfer beats direct optimization and hand-made curricula in deceptive domains. Proposed: use a POET-style MC (keep a world-parameter variant only if survival rate across the population falls in a band) to grow GODSEED world configurations (resource scarcity, hazard density, terrain) after the MVP. Attempt "transfers" of policy checkpoints between worlds as PBT exploit steps. Pitfall: 256-core × 10-day budgets are out of scope on 4 vCPU. A JAX-vmapped version over small worlds is required, and any environment mutation must not encode a communication or cooperation objective.

**Verification** — Opened: https://arxiv.org/abs/1901.01753 ; https://arxiv.org/pdf/1901.01753 (full text read: architecture, ES hyper-parameters, MC 50–300, k=5, 25,200 iterations, 256 cores, iteration counts) ; https://github.com/uber-research/poet (README: Fiber, NEAT-Python requirements). UNVERIFIED: GECCO 2019 venue of a short version.

---

### 2. Enhanced POET (Wang, Lehman, Rawal, Zhi, Li, Clune & Stanley 2020)

**Citation** — R. Wang et al. "Enhanced POET: Open-Ended Reinforcement Learning through Unbounded Invention of Learning Challenges and their Solutions." ICML 2020, PMLR 119:9940–9951. arXiv:2003.08536. Code: github.com/uber-research/poet (built on Uber's Fiber library).

**Problem formulation** — Remove POET's dependence on a domain-specific novelty measure and a bounded encoding, and *measure* open-endedness objectively.

**Environment assumptions** — Bipedal-walker terrains generated by CPPNs (compositional pattern-producing networks), which map x to terrain height. The CPPNs are evolved with NEAT-style add-node/add-connection mutations, so environmental complexity is unbounded in principle.

**Architecture** — Walker controllers as in POET (ES-optimized MLPs). CPPNs serve as the environment encoding (EE).

**Learning algorithm** — POET loop plus four innovations. (1) **PATA-EC** (Performance of All Transferred Agents Environment Characterization): evaluate all active and archived agents in an environment, clip the scores to [lower, upper], rank-normalize them, and use the resulting vector as the environment descriptor for novelty. Environments are "different" if they *order the agents differently*. (2) A cheaper transfer heuristic: a candidate must beat the incumbent's recent best on both direct and fine-tuning transfer. (3) The CPPN EE. (4) **ANNECS** (Accumulated Number of Novel Environments Created and Solved): count an environment if it passes the MC against all agents so far *and* is eventually solved.

**Reward design** — Unchanged task reward; MC filter on environments.

**Demonstrated emergent behaviors / key results** — Established: original POET's ANNECS plateaus after about 20,000 iterations because its encoding is exhausted. Enhanced POET's ANNECS keeps rising almost linearly, slowing slightly after 30,000 iterations, over 60,000-iteration runs (about 12 days on 750 CPU cores per run). It generates and solves challenges that neither ES from scratch nor direct-path curricula solve (5 independent runs).

**Evaluation methodology** — ANNECS curves; comparison of original and enhanced versions; control curricula on target environments sampled from POET runs.

**Limitations** — Still single-agent, still compute-heavy. PATA-EC cost grows with archive size. ANNECS is only as meaningful as the MC thresholds.

**Applicable to GODSEED** — Established: describing an environment by *how a population of agents ranks* in it is domain-general, and an "accumulated novel-and-solved" counter detects stagnation. Proposed: (a) a PATA-EC-style world descriptor, i.e. the rank vector of survival of frozen checkpoint policies in a world variant, for novelty over GODSEED world configurations; (b) an ANNECS-like run-level metric for Experiment 1: count world variants that pass a survival-rate band and are later survived above threshold. (c) Analogously, for Experiment 2, rank-order how checkpointed *listener* policies' survival changes under message interventions. Pitfall: a bounded world-parameter space will plateau exactly like original POET.

**Verification** — Opened: https://arxiv.org/abs/2003.08536 ; https://arxiv.org/pdf/2003.08536 (full text read: PATA-EC steps, ANNECS definition, 60,000 iterations, 750 cores, ~12 days, plateau after 20,000) ; http://proceedings.mlr.press/v119/wang20l/wang20l.pdf and https://proceedings.mlr.press/v119/wang20l (via web.search; ICML venue) ; https://mlanthology.org/icml/2020/wang2020icml-enhanced/ (via web.search; pages 9940–9951) ; https://github.com/uber-research/poet.

---

### 3. MAP-Elites (Mouret & Clune 2015)

**Citation** — J.-B. Mouret, J. Clune. "Illuminating search spaces by mapping elites." arXiv:1504.04909 (20 Apr 2015; arXiv comment "Early draft"). No repo linked in the preprint.

**Problem formulation** — An "illumination algorithm": instead of one optimum, return the highest-performing solution for *each cell* of a user-chosen low-dimensional feature (behaviour) space b(x), given a performance function f(x).

**Environment assumptions** — Black-box evaluation of genomes x. The feature descriptor is computable for each evaluated x. Some cells may be infeasible.

**Architecture** — Algorithm-agnostic. The domains were evolved neural networks (8-pixel left/right retina task), simulated soft-robot morphologies, and a real soft robotic arm.

**Learning algorithm** — Initialize random genomes. Then loop: pick a random elite from the grid, mutate or cross over, evaluate f and b, and insert the child if its cell is empty or it beats the current occupant. A hierarchical variant starts with coarse cells that are subdivided later. The retina experiment used a 512×512 map.

**Reward design** — Single performance objective; diversity comes from the grid structure, not from a novelty bonus.

**Demonstrated emergent behaviors / key results** — Established: on the retina problem, over 20 independent runs per treatment, MAP-Elites scored significantly higher (p < 1×10⁻⁷) than a traditional EA, novelty search with local competition, and random sampling on all four criteria. It also finds high-performing elites whose lineages pass through distant cells, i.e. stepping stones.

**Evaluation methodology** — Four criteria: global performance, global reliability (mean normalized fitness across cells), precision (reliability over filled cells only), and coverage (fraction of cells filled).

**Limitations** — Grid size explodes with descriptor dimensionality (later fixed by CVT-MAP-Elites). Descriptors are hand-chosen. Performance and descriptors are assumed deterministic per evaluation.

**Applicable to GODSEED** — Established: QD maps reveal stepping stones that objective search discards. Proposed: use MAP-Elites purely as an *analysis/archive* layer over runs. Cells could be behaviour descriptors such as (fraction of ticks emitting a symbol, mean inter-agent distance) or (lifespan, energy-transfer events). Store elite checkpoints per cell for later causal interventions in Experiment 2. Report coverage and QD-score per run as world-level metrics. Pitfall: if the archive feeds back into selection, its descriptors must not encode "communicates" or "cooperates" as a target. That would violate the no-hardcoding rule, so keep the archive observational in the MVP.

**Verification** — Opened: https://arxiv.org/abs/1504.04909 ; https://arxiv.org/pdf/1504.04909 (full text read: algorithm, four criteria, 20 runs, p<1×10⁻⁷, 512×512 map). UNVERIFIED: none beyond the absence of an official repo.

---

### 4. Quality Diversity: A New Frontier for Evolutionary Computation (Pugh, Soros & Stanley 2016)

**Citation** — J. K. Pugh, L. B. Soros, K. O. Stanley. Frontiers in Robotics and AI 3:40, published 12 July 2016. DOI 10.3389/frobt.2016.00040.

**Problem formulation** — Define the QD family (novelty search with local competition, NSLC; MAP-Elites) as algorithms that fill a behaviour space with the best example of each behaviour in a single run. Study when QD fails in deceptive domains.

**Environment assumptions** — Deceptive 2-D maze-navigation domains (the "small maze" / QD-maze and harder mazes, including a "symmetric gauntlet") with neuroevolved navigators.

**Architecture** — NEAT-evolved neural controllers.

**Learning algorithm** — Fifteen treatments compare fitness-based search, NS, NSLC and MAP-Elites, with single or multiple behaviour characterizations (BCs). The authors introduce multi-BC hybrids, e.g. ME–ME: separate grids per BC, with parents drawn equally from each.

**Reward design** — Key concept of **BC alignment**: an *aligned* BC (e.g. maze end-point) correlates with quality, while an *unaligned* BC (e.g. heading direction) expresses the diversity one actually wants.

**Demonstrated emergent behaviors / key results** — Established: QD with only an unaligned BC degrades or fails in harder deceptive mazes. Hybrids pairing one aligned and one unaligned BC perform well and find the desired diversity. The paper defines the **QD-score** (sum of qualities over filled niches). 20 runs per treatment, 1,000,000 evaluations per run.

**Evaluation methodology** — QD-score in a DirectionBC grid, plus success rate.

**Limitations** — Maze domains only; BC alignment cannot be measured a priori; single-agent.

**Applicable to GODSEED** — Established: diversity pressure on a descriptor uncorrelated with survival can fail to find quality. Proposed: if GODSEED ever adds QD-style selection pressure (e.g. in the cultural or evolutionary regime), pair a survival-aligned descriptor (lifespan, energy balance) with an unaligned "interesting" one (symbol-usage entropy). Adopt QD-score as a world-level summary metric. Pitfall: an unaligned descriptor such as "message entropy" alone would reward babbling, which is the noisy-TV failure (see Hughes et al.).

**Verification** — Opened: https://www.frontiersin.org/articles/10.3389/frobt.2016.00040/full ; https://www.frontiersin.org/articles/10.3389/frobt.2016.00040/pdf (full text read: BC alignment, ME–ME, QD-score, 20 runs, 1,000,000 evaluations). UNVERIFIED: none.

---

### 5. QDax (Chalumeau, Lim, Boige, Allard, Grillotti, Flageat, Macé, Richard, Flajolet, Pierrot & Cully 2023/2024)

**Citation** — F. Chalumeau, B. Lim et al. "QDax: A Library for Quality-Diversity and Population-based Algorithms with Hardware Acceleration." arXiv:2308.03665 (7 Aug 2023). The repo's citation block gives JMLR 25(108):1–16, 2024. Code: github.com/adaptive-intelligent-robotics/QDax (MIT licence; Python ≥3.11 per README; installable from PyPI).

**Problem formulation** — A single JAX library unifying QD, neuroevolution and RL population methods behind a *container* (archive/repertoire) plus *emitter* (variation operator) abstraction.

**Environment assumptions** — JIT-compatible tasks: benchmark functions (rastrigin, sphere, planar arm), Brax robotics QD tasks, hard-exploration tasks, and Jumanji combinatorial tasks.

**Architecture** — Library. Algorithms include MAP-Elites, CVT-MAP-Elites, CMA-ME, ME-ES, PGA-ME, QD-PG, DCRL-ME, OMG-MEGA/CMA-MEGA, MOME, ME-PBT, AURORA, Dominated Novelty Search and ME-LS, plus baselines DIAYN, DADS, SMERL, NSGA-II, SPEA2 and PBT.

**Learning algorithm** — Each algorithm is a (container, emitter) pair. Emitters may be GA mutation, ES, CMA-ES, policy-gradient (TD3-based) or PBT.

**Reward design** — Task-defined fitness plus descriptor functions.

**Demonstrated emergent behaviors / key results** — Established: the paper claims runtimes up to 10× faster than existing implementations, "reducing experiment times from hours to mere minutes", and 95% unit-test coverage. Its algorithms run on CPU, GPU or TPU.

**Evaluation methodology** — Benchmarks in an appendix, not a scientific study.

**Limitations** — Tasks are single-agent. The speed-ups are reported for accelerators. Brax/Jumanji dependencies are heavy. It contains no recurrent multi-agent setting comparable to GODSEED.

**Applicable to GODSEED** — Established: QD containers and emitters, and PBT, are expressible as pure JAX pytrees under jit/vmap, consistent with GODSEED's CPU-only, no-Python-loop constraint. Proposed: reuse QDax's `MapElitesRepertoire` / CVT-centroid utilities (or re-implement the ~100-line logic to avoid the dependency) for an observational archive of run-level behaviour descriptors. Use ME-PBT as a design reference for combining PBT with a diversity archive. Pitfall: adding QDax to the shared root pyproject needs Foundation approval, and its Brax dependency is unnecessary. Prefer a local re-implementation.

**Verification** — Opened: https://arxiv.org/abs/2308.03665 ; https://arxiv.org/pdf/2308.03665 (full text read: container/emitter design, algorithm table, 10× claim, 95% coverage) ; https://github.com/adaptive-intelligent-robotics/QDax (README: algorithm list, Python 3.11+, JMLR citation). UNVERIFIED: whether QDax's current release pins a specific JAX version compatible with GODSEED's stack.

---

### 6. Novelty Search — "Abandoning Objectives" (Lehman & Stanley 2011)

**Citation** — J. Lehman, K. O. Stanley. "Abandoning Objectives: Evolution Through the Search for Novelty Alone." Evolutionary Computation 19(2):189–223, MIT Press, 2011. DOI 10.1162/EVCO_a_00025.

**Problem formulation** — Deceptive objective functions misdirect search. Instead, search only for *behavioural novelty* and ignore the objective. Because many genomes collapse onto few behaviours, novelty search in behaviour space is tractable.

**Environment assumptions** — Deceptive 2-D maze navigation (medium map, hard map, unenclosed map) and 3-D biped locomotion (15 simulated seconds).

**Architecture** — NEAT-evolved neural networks (growing topologies).

**Learning algorithm** — NEAT with fitness replaced by novelty. Sparseness is the mean distance to the k nearest neighbours in behaviour space, among the population plus a permanent archive. Individuals whose novelty exceeds a threshold ρ_min enter the archive.

**Reward design** — No objective at all. The behaviour characterization is the maze end-point, or the biped's sampled centre-of-mass trajectory.

**Demonstrated emergent behaviors / key results** — Established: medium maze, NS 18,274 evaluations (sd 20,447) vs fitness-NEAT 56,334 (sd 48,705) over 40 runs (p<0.001). Hard maze, fitness-NEAT succeeded in 3/40 runs while NS succeeded in 39/40 (mean 35,109 evaluations). Limiting the archive to population size (250) still solved 40/40. In the *unenclosed* maze NS solved 5/100 vs 2/100 for fitness, so an unconstrained behaviour space defeats novelty. Biped, over 50 runs: NS mean 4.04 m (sd 2.57) vs fitness 2.88 m (sd 1.04), p<0.01; best gaits 13.7 m vs 6.8 m. Fitness-evolved champions were also more complex (larger networks).

**Evaluation methodology** — Evaluations-to-solution, success counts, t-tests, genomic complexity of champions.

**Limitations** — Needs a meaningful, bounded behaviour characterization. Novelty alone does not ensure quality, which motivated NSLC and QD.

**Applicable to GODSEED** — Established: objective-free divergent search escapes deception, but only when the space of possible behaviours is constrained by the world. Proposed: GODSEED's survival constraint plays the "enclosed maze" role. Novelty of communication protocols (e.g. archive distance between symbol→context mutual-information profiles) is useful as an analysis metric, not as a reward. Pitfall: a novelty reward on message distributions is precisely the unenclosed-maze failure (trivially novel babble) and would violate the never-reward-communication rule.

**Verification** — Opened: https://doi.org/10.1162/EVCO_a_00025 (publisher metadata/abstract) ; https://www.cs.swarthmore.edu/~meeden/cs81/f17/papers/lehman_ecj11.pdf (author PDF found via web.search; full text read for all numbers). UNVERIFIED: exact k value used (stated as "determined experimentally" in the text excerpt read; not confirmed).

---

### 7. Minimal Criterion Coevolution (Brant & Stanley 2017) and *Why Greatness Cannot Be Planned* (Stanley & Lehman 2015) — brief

**Citation** — J. C. Brant, K. O. Stanley. "Minimal criterion coevolution: a new approach to open-ended search." GECCO '17, pp. 67–74, DOI 10.1145/3071178.3071186. K. O. Stanley, J. Lehman. *Why Greatness Cannot Be Planned: The Myth of the Objective*, Springer, 2015, DOI 10.1007/978-3-319-15524-1. Full subtitle of the MCC paper UNVERIFIED; the ACM page title reads "Minimal criterion coevolution".

**Problem formulation** — Nature diverges under one constraint ("survive long enough to reproduce"). MCC asks whether two coevolving populations, each subject only to a *minimal criterion* relative to the other, produce functional diversity *without* any behaviour characterization or novelty archive.

**Environment assumptions** — Coevolving mazes and maze-navigating agents. Maze structures grow in complexity.

**Architecture** — Neuroevolved agent controllers and an evolvable maze genome (details UNVERIFIED beyond the abstract).

**Learning algorithm** — Agents reproduce if they solve ≥1 maze from the maze queue; mazes reproduce if ≥1 agent solves them. Selection imposes no ranking (pass/fail), so selection is unbiased among satisfiers.

**Reward design** — None beyond pass/fail MCs.

**Demonstrated emergent behaviors / key results** — Established (abstract): a broad range of maze topologies and successful agent trajectories in a single run. The book's central thesis is that ambitious objectives are deceptive and that stepping stones are found by following "interestingness"/novelty rather than objectives; it cites novelty search and Picbreeder-style evidence (content beyond the Springer overview UNVERIFIED).

**Evaluation methodology** — Qualitative diversity of mazes and trajectories (quantitative metrics UNVERIFIED).

**Limitations** — Needs bootstrap seeding of individuals that already satisfy the MC (UNVERIFIED detail). Pass/fail MCs give no gradient.

**Applicable to GODSEED** — Established: pass/fail coevolutionary constraints can sustain divergence without a novelty metric. Proposed: in the Darwinian/Lamarckian regimes, make reproduction eligibility a minimal criterion (e.g. survived ≥T ticks with energy above a floor) rather than fitness-ranked tournament selection. This keeps GODSEED's selection non-objective and aligned with "never reward cooperation directly". Pitfall: a trivial MC (everyone passes) collapses dynamics (see Chromaria Control 1).

**Verification** — Opened: https://dl.acm.org/doi/10.1145/3071178.3071186 (abstract) ; https://dl.acm.org/doi/pdf/10.1145/3071178.3071186 (seen only as web.search snippet: MC definitions) ; https://link.springer.com/book/10.1007/978-3-319-15524-1 (book overview). The MCC MC definitions are also confirmed in POET §2.2 (arXiv:1901.01753). UNVERIFIED: MCC quantitative results, architecture details, book chapter contents.

---

### 8. Avida — software platform (Ofria & Wilke 2004)

**Citation** — C. Ofria, C. O. Wilke. "Avida: A Software Platform for Research in Computational Evolutionary Biology." Artificial Life 10(2):191–229, 2004 (issue date 1 Apr 2004). DOI 10.1162/106454604773563612 (DOI string from memory, UNVERIFIED; the MIT Press page was opened). Code: github.com/devosoft/avida (C++; Digital Evolution Lab, MSU; build via `./build_avida`, git submodules).

**Problem formulation** — A controlled, fully measurable digital-evolution laboratory of self-replicating programs, satisfying Dennett's replication + variation + differential fitness.

**Environment assumptions** — 2-D lattice of virtual CPUs. Organisms execute circular genomes of assembly-like instructions (default instruction set of 26). Environment "reactions" reward logic tasks on input numbers with extra CPU time (merit). Optional localized, depletable resources; an events system schedules interventions.

**Architecture** — Virtual hardware: three 32-bit registers (AX/BX/CX), two stacks, four heads (instruction, read, write, flow-control), and I/O buffers. Template-based addressing.

**Learning algorithm** — No learning within a lifetime. Mutation (copy/insert/delete) plus selection via a merit-proportional scheduler (default "perfectly integrated", alternatively probabilistic). Avida simulates a parallel computer, unlike Tierra's sequential execution.

**Reward design** — Merit multipliers for performed logic functions. Fitness is energy-acquisition rate divided by replication cost.

**Demonstrated emergent behaviors / key results** — Platform paper. It describes the analysis tooling (lineage tracing, test CPUs that run genotypes in isolation without feedback into the world, knockout and landscape analysis, optional species classification via hybrid-viability tests, off by default because it is CPU-intensive).

**Evaluation methodology** — Infrastructure for replicate runs with different random seeds, line-of-descent reconstruction, and test-environment phenotyping.

**Limitations** — Organisms are programs, not neural agents. Tasks and rewards are experimenter-defined. There is no embodiment or communication channel in the base system.

**Applicable to GODSEED** — Established: test-environment phenotyping (evaluating a genotype in an isolated copy that cannot affect the main world) and line-of-descent analysis are the standard digital-evolution toolkit. Proposed: build a GODSEED "test CPU": a pure function that evaluates a frozen policy checkpoint in a sandboxed, seeded world copy, which is necessary for Experiment 2's message shuffle, substitution and removal interventions. Record parent IDs at each slot reuse so lineages survive GODSEED's slot recycling.

**Verification** — Opened: https://github.com/devosoft/avida (README) ; https://direct.mit.edu/artl/article-abstract/10/2/191/2455/Avida-A-Software-Platform-for-Research-in?redirectedFrom=fulltext (abstract, issue date) ; https://cse.msu.edu/~ofria/pubs/2004OfriaEtAl.pdf (full text read: hardware, 26-instruction set, schedulers, species test). UNVERIFIED: DOI string and page range 191–229 (from memory; the volume/issue path 10/2/191 was confirmed in the URL).

---

### 9. The Evolutionary Origin of Complex Features (Lenski, Ofria, Pennock & Adami 2003)

**Citation** — R. E. Lenski, C. Ofria, R. T. Pennock, C. Adami. Nature 423:139–144 (8 May 2003). DOI 10.1038/nature01568. Uses Avida (above).

**Problem formulation** — Can random mutation plus natural selection produce a complex function (EQU, 32-bit bitwise equality) that needs many coordinated instructions? Which intermediate steps are necessary?

**Environment assumptions** — Avida. Each population is seeded with 3,600 copies of a hand-written 50-instruction ancestor (15 for replication, 35 nop-C). Copy-point mutation rate 0.0025 per instruction; insertion and deletion 0.05 per genome copy each. Lattice of 3,600 cells; offspring go to one of the 8 neighbours or the parent's cell. 100,000 updates (about 15,873 ancestral generations).

**Architecture** — Avida virtual CPU (26 instructions).

**Learning algorithm** — Asexual evolution with no learning.

**Reward design** — Nine logic functions rewarded with exponentially scaled merit ("reward-all"). Comparison regimes: only EQU rewarded, plus 36 regimes with individual functions unrewarded.

**Demonstrated emergent behaviors / key results** — Established: 23 of 50 reward-all populations evolved EQU, first appearing at phylogenetic depth 51–721 (16 mutations would suffice in principle). In the EQU-only environment 0/50 evolved EQU (Fisher exact P < 4.3×10⁻⁹), even though those populations tested more genotypes (2.15×10⁷ vs 1.22×10⁷). The first EQU genotypes differed from their parents by only one or two mutations. Some mutations that were deleterious when they appeared were stepping stones. In the case-study lineage, 18 mutations were deleterious and 48 neutral. Five of the 23 one-step-prior mutations were deleterious.

**Evaluation methodology** — Replicate populations with different seeds; full line-of-descent reconstruction; knockout analysis of every instruction; Fisher and Mann–Whitney tests.

**Limitations** — Rewards are experimenter-imposed. Tiny genotype-space exploration. Asexual only.

**Applicable to GODSEED** — Established: complex traits evolved only when simpler precursors were independently selected for. Pathways are contingent and variable, and the replicate population is the unit of analysis. Proposed: in GODSEED, expect communication to emerge only if simpler signal-correlated behaviours (e.g. emissions that correlate with food location *and* pay off for the listener's survival) are themselves advantageous. Design worlds where partial information has survival value (local food patches, delayed hazards) rather than all-or-nothing coordination. Report "k of N runs" with exact tests, as Lenski et al. did. Pitfall: an EQU-only-style world (only full coordination pays) predicts 0/N emergence.

**Verification** — Opened: https://doi.org/10.1038/nature01568 (metadata/abstract) ; https://www.cs.princeton.edu/courses/archive/fall24/cos597C/bib/598-2017/adami03Nature.pdf (full text via web.search; all numbers read there). The P-value exponent was garbled by PDF extraction ("4.3 £ 1029"); 4.3×10⁻⁹ is my reading, so treat it as UNVERIFIED-exponent.

---

### 10. Tierra (Ray 1991/1992)

**Citation** — T. S. Ray. "An Approach to the Synthesis of Life." In C. G. Langton, C. Taylor, J. D. Farmer, S. Rasmussen (eds.), *Artificial Life II*, SFI Studies in the Sciences of Complexity vol. X, Addison-Wesley, 1991 (volume dated 1991 on the paper's first page; commonly cited as 1992), starting p. 371. No canonical GitHub repo verified.

**Problem formulation** — *Synthesize* rather than simulate life. Seed a computer memory "soup" with a hand-written self-replicator and let evolution by natural selection run with no fitness function, aiming at a Cambrian-explosion-like diversification.

**Environment assumptions** — A soup of 60,000 instructions. Each creature has its own virtual CPU. A "slicer" circular queue time-shares CPU (with a size-dependence "slicer power" parameter). A "reaper" queue kills creatures when memory passes a fill threshold; flawed creatures move up the queue. Background "cosmic-ray" bit flips run at about 1 per 10,000 executed instructions, copy mutations at about 1 per 1,000–2,500 instructions copied, and instruction execution is occasionally flawed (±1).

**Architecture** — 32-instruction Tierran machine language with addressing by template (complementary nop patterns), designed to be robust to mutation. Ancestor 0080aaa is 80 instructions long.

**Learning algorithm** — None; Darwinian evolution only.

**Reward design** — None explicit. Selection is implicit through CPU time and memory competition.

**Demonstrated emergent behaviors / key results** — Established: parasites (e.g. 45-instruction 0045aaa, which cannot self-replicate alone and borrows hosts' copy code), host immunity, parasites that circumvent immunity, hyper-parasites that redirect parasites' CPUs, sociality (creatures that replicate only in aggregations), and social cheaters ("hyper-hyper-parasite cheaters"). Diversity: 366 size classes in a run of 526 million instructions (93 reaching abundance ≥5), and 1,180 size classes in 2.56 billion instructions (367 reaching ≥5).

**Evaluation methodology** — Genotype naming by size class, abundance tracking, and "ecological" runs with mutation off to study interactions.

**Limitations** — Diversity is measured by genome size, a weak proxy. Novelty later saturates (Bedau et al. 1998 found no cumulative trend in comparable models). No sensory world.

**Applicable to GODSEED** — Established: ecological interactions (exploitation of others' "code") emerge without being rewarded once agents can read or use each other's resources. Proposed: GODSEED's message channel is a shared resource that agents can exploit. Expect *deceptive or parasitic signalling* (emitters that benefit from listeners' responses) and measure it, e.g. listener survival conditional on following signals, rather than assume honesty. Pitfall: diversity counts without adaptive-significance filters (Bedau) overstate open-endedness.

**Verification** — Opened: https://tomray.me/pubs/alife2/Ray1991AnApproachToTheSynthesisOfLife.pdf (full text via web.search; numbers read there, though the scanned two-column text is partly garbled). Avida 2004 full text also corroborates the Tierra history (80-line ancestor, parasites, hyper-parasites). UNVERIFIED: final page number; the reaper fill-level example ("e.g., 80%" appears OCR-garbled).

---

### 11. Bedau's evolutionary activity statistics (Bedau & Packard 1992; Bedau, Snyder, Brown & Packard 1997/98)

**Citation** — M. A. Bedau, N. H. Packard. "Measurement of evolutionary activity, teleology, and life." In *Artificial Life II* (Langton et al. eds.), Addison-Wesley, pp. 431–461. PhilArchive lists it under *Artificial Life III* (1993), which conflicts with the standard ALife II citation; that venue line is UNVERIFIED. M. A. Bedau, E. Snyder, C. T. Brown, N. H. Packard. "A Comparison of Evolutionary Activity in Artificial Evolving Systems and in the Biosphere." Proc. 4th European Conference on Artificial Life (ECAL97), MIT Press, 1997; SFI Working Paper 1998-03-024.

**Problem formulation** — Distinguish *adaptive* evolutionary innovation from mere change or drift. Evolutionary activity is the rate at which useful genetic innovations are absorbed into the population.

**Environment assumptions** — Any system with inheritable components (genotypes, alleles, taxonomic families) whose presence over time can be recorded. Applied to the Evita model (Tierra/Avida-like, no code parasitism), the Bugs model, and the Phanerozoic fossil record (families).

**Architecture** — Measurement framework, not an agent model.

**Learning algorithm** — n/a. The key control is a **neutral (shadow) analogue**: the same birth and death counts, with selection randomized.

**Reward design** — n/a.

**Demonstrated emergent behaviors / key results** — Definitions: activity counter a_i(t) = ∫ f_i(t) dt while component i exists; diversity D(t) = #{i : a_i(t) > 0}; cumulative activity A(t) = Σ a_i; mean activity Ā = A/D. Established conclusions: (1) cumulative activity measures continual adaptive success, as shown by comparison with neutral analogues; (2) the statistics allow quantitative comparison of artificial systems with the biosphere; (3) the biosphere shows an arrow of increasing cumulative activity and diversity, while Evita and Bugs do not. Present artificial models are therefore "qualitatively different from the biosphere".

**Evaluation methodology** — Activity waves and plots; comparison with the neutral shadow.

**Limitations** — Choice of "component" is arbitrary. Persistence proxies usefulness. Shadow models require bookkeeping.

**Applicable to GODSEED** — Proposed (strong recommendation): implement activity statistics on GODSEED components. Candidates: discretized policy "behaviour types", symbol→context mappings (each (symbol, dominant context) pair a component), and cultural variants in the cultural regime. Run a **neutral shadow world** where birth and death are randomized with matched counts as the null model. This gives a principled answer to "is protocol turnover adaptive or drift?" for Experiment 2, and is cheap (counters in a JAX array). Pitfall: without the shadow, any persistence looks adaptive.

**Verification** — Opened: https://philarchive.org/rec/BEDMOE (abstract, venue listing) ; https://www.santafe.edu/research/results/working-papers/a-comparison-of-evolutionary-activity-in-artificia ; https://sfi-edu.s3.amazonaws.com/sfi-edu/production/uploads/sfi-com/dev/uploads/filer/e0/db/e0db8409-4889-4a27-9f03-ddcaaba04e1f/98-03-024.pdf (full text read: equations, conclusions). UNVERIFIED: Bedau & Packard 1992 full text (abstract only) and its exact proceedings volume.

---

### 12. Open Problems in Artificial Life (Bedau, McCaskill, Packard, Rasmussen, Adami, Green, Ikegami, Kaneko & Ray 2000) — brief

**Citation** — M. A. Bedau et al. "Open Problems in Artificial Life." Artificial Life 6(4):363–376, 2000. DOI 10.1162/106454600300103683.

**Problem formulation** — Fourteen grand-challenge problems for ALife, grouped (per the paper's structure, UNVERIFIED) under the transition to life, evolutionary potential of life, and the relation of life to mind, machines and culture.

**Environment assumptions / Architecture / Learning algorithm / Reward design** — n/a (position paper).

**Demonstrated emergent behaviors / key results** — Established (abstract): fourteen open problems, each briefly explained with promising paths. Established (quoted in Lenia, arXiv:1812.05433): problem 3, "Determine whether fundamentally novel living organizations can exist." UNVERIFIED from memory: problems that include determining what is inevitable in the open-ended evolution of life, creating a formal framework for synthesizing dynamical hierarchies at all scales, demonstrating the emergence of intelligence and mind in an artificial living system, and evaluating the influence of machines on the next major evolutionary transition.

**Evaluation methodology** — n/a.

**Limitations** — Agenda-setting only; no metrics.

**Applicable to GODSEED** — GODSEED's thesis ("intelligence, communication, culture from survival pressure") targets the mind/culture problems in this list. Proposed: frame GODSEED's claims against these problems conservatively. Experiments 1–2 can at best show *minimal* communicative coordination, not "mind".

**Verification** — Opened: https://doi.org/10.1162/106454600300103683 (abstract, authors) ; volume/pages confirmed in the reference list of arXiv:1905.10985 (https://arxiv.org/pdf/1905.10985). UNVERIFIED: the full list of 14 problems (full text paywalled; not read).

---

### 13. Open-Ended Evolution: Perspectives from the OEE Workshop in York (Taylor et al. 2016)

**Citation** — T. Taylor, M. Bedau, A. Channon, D. Ackley, W. Banzhaf, G. Beslon, E. Dolson, T. Froese, S. Hickinbotham, T. Ikegami, B. McMullin, N. Packard, S. Rasmussen, N. Virgo, E. Agmon, E. Clark, S. McGregor, C. Ofria, G. Ropella, L. Spector, K. O. Stanley, A. Stanton, C. Timperley, A. Vostinar, M. Wiser. Artificial Life 22(3):408–423, 2016. DOI 10.1162/ARTL_a_00210 (open access, CC BY).

**Problem formulation** — Summarize OEE1 (ECAL 2015, York): definitions, models, measures, examples and milestones for open-ended evolution (OEE).

**Environment assumptions / Architecture / Learning algorithm / Reward design** — n/a (workshop report; 14 short talks plus discussion).

**Demonstrated emergent behaviors / key results** — Established conclusions: (1) **pluralism**: there are several distinct kinds of OEE, each to be defined operationally and quantitatively; (2) distinguish observable **hallmarks** from hypothesized **mechanisms**. Hallmarks listed: *ongoing adaptive novelty* (new adaptations, which motivated Bedau–Packard activity statistics; new kinds of entities; major transitions creating dynamical hierarchies) and *ongoing growth of complexity* (of entities and of interactions). Banzhaf's talk distinguishes variation, innovation (novelty that changes the model) and emergence (novelty that changes the meta-model), and argues unbounded novelty, not unbounded complexity, suffices. On "unboundedness": it cannot be proven from finite runs. Claims should be stated as "metric increases up to time T or as parameters scale", with boundedness assessed by fitting candidate functions.

**Evaluation methodology** — n/a.

**Limitations** — No consensus definition; discussion weighted toward hallmarks over mechanisms.

**Applicable to GODSEED** — Proposed: state each GODSEED claim as a *specific* hallmark with an operational metric (e.g. "ongoing adaptive novelty of symbol usage, by activity statistics vs. shadow"). Never claim "open-ended" generically. Report finite-horizon trends with curve fits, never "unbounded". Treat world-size and population scaling sweeps as the evidence for scalability, within CPU limits.

**Verification** — Opened: https://doi.org/10.1162/ARTL_a_00210 (metadata) ; https://hal.science/hal-01371116v1/document (web.fetch, first ~10k chars) ; https://www.tim-taylor.com/paper-details/taylor2016openended.html ; https://www.tim-taylor.com/papers/taylor2016openended.pdf (author preprint, full text read). UNVERIFIED: none for the points above.

---

### 14. Chromaria and the four necessary conditions for OEE (Soros & Stanley 2014; full study at OEE4)

**Citation** — L. B. Soros, K. O. Stanley. "Identifying Necessary Conditions for Open-Ended Evolution through the Artificial Life World of Chromaria." ALIFE 14, MIT Press, 2014, pp. 793–800, DOI 10.1162/978-0-262-32621-6-ch128 (CC BY). Follow-up: L. B. Soros, K. O. Stanley, "Necessary Conditions for Open-Ended Evolution Empirically Validated in Chromaria", OEE4 workshop abstract (year UNVERIFIED), summarizing Soros's 2018 dissertation.

**Problem formulation** — Hypothesize necessary conditions for OEE and test them with controls that remove one condition at a time. (1) A non-trivial minimal criterion (MC) for reproduction. (2) The evolution of new individuals creates novel opportunities to satisfy the MC. (3) Individuals decide how and where they interact with the world. (4) Phenotype size and complexity are unbounded in principle.

**Environment assumptions** — 2-D RGB pixel world. Each "Chromarian" gets one planting attempt and must plant where its 10×10 RGB sensor field matches its own coloration. Planted individuals become part of the environment for later ones.

**Architecture** — Morphology encoded by a CPPN (polar coordinates). The controller is a HyperNEAT-encoded network (sensor field plus 8-slice compass) with outputs for rotate L/R, speed, and plant.

**Learning algorithm** — NEAT-style neuroevolution of CPPNs; reproduction gated by the MC.

**Reward design** — None; pass/fail MC only.

**Demonstrated emergent behaviors / key results** — Established (OEE4 abstract, 20 runs per setup, 500,000 individuals). Standard runs keep opening new colour niches. Control 1 (no MC): early last-new-species and a "functional collapse" (no planting attempts). Control 2 (individuals cannot see each other): stuck in the initial colour space; 7 species vs 16 standard. Control 3 (random placement, no choice): last species at median reproduction 238,000 vs 330,750 standard (p = 6.29×10⁻⁸); 18 vs 16 species (p = 0.01017), but not sustained. Condition 4 was not tested, because connection counts *decreased* even in standard runs. Abstract-level claim: supports conditions 1–3 but cannot support 4.

**Evaluation methodology** — Genome size, time of last new species, total species, planting success rate, visual snapshots. Framed against Dolson et al.'s "barriers to open-endedness".

**Limitations** — One toy world; species defined by morphology; complexity condition untested.

**Applicable to GODSEED** — Established: removing interaction-driven niche creation (Control 2) or agent choice (Control 3) halts innovation. Proposed: GODSEED already satisfies (1) survival as the MC, (2) agents as each other's environment, if agents consume and contest resources and can perceive each other, and (3) action choice. Run the analogous **ablation controls** as negative baselines: (a) no-death/no-cost world; (b) agents blind to other agents (mask the agent set); (c) random actions for the emitted_symbol head only. Such controls give Experiments 1–2 a principled null. Pitfall: making energy too plentiful trivializes the MC.

**Verification** — Opened: https://direct.mit.edu/isal/proceedings/alife2014/26/793/98965 (landing page; PDF blocked) ; https://alife.org/encyclopedia/software-platforms/chromaria/ (system description quoted from the 2014 paper) ; http://workshops.alife.org/oee4/papers/soros-oee4-camera-ready.pdf (full abstract read: conditions, controls, p-values). The four conditions are also quoted in Hughes et al. 2024 (arXiv:2406.04268). UNVERIFIED: 2014 paper's own quantitative results (PDF not accessible); OEE4 year.

---

### 15. Lenia (Chan 2019) — brief

**Citation** — B. W.-C. Chan. "Lenia — Biology of Artificial Life." Complex Systems 28(3):251–286, 2019. arXiv:1812.05433 (v3, 4 May 2019). Code: github.com/Chakazul/Lenia (MIT; Python, JavaScript, MATLAB).

**Problem formulation** — Generalize Conway's Game of Life to continuous space, time and states, and catalogue the life-like patterns that result. Motivated explicitly by ALife open problem 3.

**Environment assumptions** — 2-D continuous CA. State A_t ∈ [0,1]. Update: potential U = K * A (ring-shaped kernel built from a kernel core and a shell with peaks β); growth G(U; μ, σ) ∈ [−1,1]; A_{t+dt} = clip(A_t + dt·G).

**Architecture / Learning algorithm** — No agents or learning. "Species" were found by interactive evolutionary computation (human-guided search over parameters).

**Reward design** — n/a.

**Demonstrated emergent behaviors / key results** — Established: more than 400 species in 18 families identified. Patterns are "geometric, metameric, fuzzy, resilient, adaptive, and rule-generic". The paper gives a hierarchical taxonomy and maps the distribution in parameter space.

**Evaluation methodology** — Descriptive taxonomy; parameter-space maps.

**Limitations** — Each creature exists under its own global rule, so different species cannot coexist. No intrinsic evolution.

**Applicable to GODSEED** — Limited direct relevance (no agents). Established lesson: rich phenomenology can be found in tiny rule spaces, but only with search, and is mapped through a taxonomy. Proposed: borrow the "taxonomy of emergent forms" reporting style for GODSEED's behaviour atlas.

**Verification** — Opened: https://arxiv.org/abs/1812.05433 ; https://arxiv.org/pdf/1812.05433 (full text: abstract, update rule) ; https://arxiv.org/html/1812.05433v3 ; https://github.com/Chakazul/Lenia.

---

### 16. Flow-Lenia (Plantec, Hamon, Etcheverry, Oudeyer, Moulin-Frier & Chan 2023/2025) — brief

**Citation** — E. Plantec et al. "Flow-Lenia: Towards open-ended evolution in cellular automata through mass conservation and parameter localization." arXiv:2212.07906 (v2 24 Mar 2023). Extended journal version: "Flow-Lenia: Emergent evolutionary dynamics in mass conservative continuous cellular automata", Artificial Life 31(2):228–248, 2025, DOI 10.1162/artl_a_00471, arXiv:2506.08569. Code: github.com/erwanplantec/FlowLenia (JAX). The conference venue of the 2023 version is UNVERIFIED.

**Problem formulation** — Lenia creatures occupy a tiny parameter subspace and cannot interact across rules. Make Lenia mass-conservative, and embed the update-rule parameters *in the CA state* so that multiple species with local rules coexist and evolve intrinsically.

**Environment assumptions** — Multi-channel continuous CA. The Lenia growth field is reinterpreted as an affinity map U. Matter flows along ∇U (with a diffusion term) via reintegration tracking, which conserves total mass. Parameters travel with matter and mix locally.

**Architecture / Learning algorithm** — No neural agents. Rule parameters are optimized with vanilla ES (Salimans et al.) for target behaviours. Intrinsic evolution happens through parameter localization and mixing.

**Reward design** — For the optimization experiments only: behaviour-targeted objectives. Intrinsic evolution has no reward.

**Demonstrated emergent behaviors / key results** — Established: random parameter sampling yields mostly spatially-localized patterns (SLPs) in Flow-Lenia, versus mostly non-SLP or empty patterns in Lenia. Parameters can be optimized for behaviours. Multi-species simulations with locally coherent rules are possible. The 2025 version analyses the dynamics with **Bedau's evolutionary activity framework**.

**Evaluation methodology** — Qualitative pattern analysis; ES optimization curves; evolutionary activity statistics (2025).

**Limitations** — Creatures are patterns, not agents. "Open-ended" is aspirational in the title ("Towards").

**Applicable to GODSEED** — Established: a conservation law (mass) is what made persistent individuals common, and the system is JAX-native. Proposed: GODSEED's energy accounting should be *conservative* at the world level (food energy in = metabolic plus action costs out), so that scarcity and competition are real rather than artefacts of free energy injection. A recent precedent also applies activity statistics to a JAX ALife system.

**Verification** — Opened: https://arxiv.org/abs/2212.07906 ; https://arxiv.org/pdf/2212.07906 (full text excerpt read) ; https://arxiv.org/html/2212.07906 ; https://arxiv.org/abs/2506.08569 (abstract; activity framework; reintegration tracking) ; https://github.com/erwanplantec/FlowLenia (README: JAX). Journal metadata from web.search results for https://doi.org/10.1162/artl_a_00471 and https://researchr.org/publication/PlantecHECOM25.

---

### 17. AI-Generating Algorithms (Clune 2019)

**Citation** — J. Clune. "AI-GAs: AI-generating algorithms, an alternate paradigm for producing general artificial intelligence." arXiv:1905.10985 (v2 1 Feb 2020). Peer-reviewed venue UNVERIFIED.

**Problem formulation** — Position paper contrasting the "manual AI approach" (hand-assembling building blocks) with AI-generating algorithms that learn to produce general AI.

**Environment assumptions / Architecture / Learning algorithm / Reward design** — Three Pillars: (1) meta-learning architectures, (2) meta-learning the learning algorithms themselves, (3) generating effective learning environments (the least developed). It introduces **"Darwin Complete"** environment encodings (able to express any learning environment), e.g. generative neural networks such as GTNs.

**Demonstrated emergent behaviors / key results** — No new experiments. It surveys POET as early Pillar-3 work and notes the limited expressiveness of the original POET encoding. It explicitly proposes populations of agents in generated worlds to enable "the emergence of language and culture (including ... cultural transmission and the cultural ratchet)". It also discusses safety and ethics.

**Evaluation methodology** — n/a.

**Limitations** — Speculative; compute-hungry by design.

**Applicable to GODSEED** — GODSEED is a small instance of Pillar 3 plus multi-agent culture, which Clune names as a route to language and culture. Proposed: keep GODSEED's world-generation parameters explicit and serializable so a later POET or Darwin-Complete-style generator can drive them. Pitfall: this is a vision paper, and nothing in it is evidence that GODSEED-scale worlds yield culture.

**Verification** — Opened: https://arxiv.org/abs/1905.10985 ; https://arxiv.org/pdf/1905.10985 (full text read: pillars, Darwin Complete, language and culture passage).

---

### 18. Open-Endedness is Essential for Artificial Superhuman Intelligence (Hughes et al. 2024)

**Citation** — E. Hughes, M. Dennis, J. Parker-Holder, F. Behbahani, A. Mavalankar, Y. Shi, T. Schaul, T. Rocktäschel (Google DeepMind). "Position: Open-Endedness is Essential for Artificial Superhuman Intelligence." ICML 2024, PMLR 235:20597–20616. arXiv:2406.04268.

**Problem formulation** — Give a formal, observer-relative definition of open-endedness and argue it is necessary for artificial superhuman intelligence (ASI).

**Environment assumptions** — A system S emits artifacts X_t. An observer O builds a predictor X̂_T from the history X_{1:t} and scores it with a loss ℓ fixed in advance without knowledge of S.

**Architecture / Learning algorithm / Reward design** — n/a (position paper). It proposes open-ended systems built on foundation models.

**Demonstrated emergent behaviors / key results** — Established definition: S is open-ended to O iff its artifacts are **novel** (expected loss of O's model on future artifacts rises with T, i.e. they become less predictable) **and learnable** (conditioning on longer histories lowers loss). Noisy TV is learnable but not novel once modelled. The definition is related to Soros & Stanley's four conditions: learnability generalizes the MC, and novelty corresponds to conditions 2 and 4. Examples: AlphaGo (open-ended but narrow); AdA in XLand2, said to be "finitely open-ended with time horizon ≈1 month" as novelty plateaus; POET (QD over environments).

**Evaluation methodology** — Conceptual; worked examples.

**Limitations** — Observer-dependence makes claims relative. The path to ASI relies on foundation models, which are excluded in GODSEED.

**Applicable to GODSEED** — Proposed: adopt this definition operationally for Experiment 2 and for cultural regimes. Fix an observer model in advance, e.g. a small sequence model predicting (context → emitted symbol) or population-level protocol statistics. Track (a) the held-out prediction loss on next-epoch artifacts (novelty) and (b) whether loss falls with more history (learnability). This guards against counting random babble (noisy TV) as "language change". Pitfall: the observer and loss must be frozen *before* runs; tuning them post hoc makes any run look open-ended (the paper states this constraint).

**Verification** — Opened: https://arxiv.org/abs/2406.04268 ; https://arxiv.org/pdf/2406.04268 (full text read: definition, noisy TV, AdA ≈1 month, related definitions) ; https://proceedings.mlr.press/v235/hughes24a.html (venue, pages).

---

### 19. [ADDED] The MODES Toolbox (Dolson, Vostinar, Wiser & Ofria 2019)

**Citation** — E. L. Dolson, A. E. Vostinar, M. J. Wiser, C. Ofria. "The MODES Toolbox: Measurements of Open-Ended Dynamics in Evolving Systems." Artificial Life 25(1):50–73, 2019. DOI 10.1162/artl_a_00280. C++ implementations are provided (repo URL UNVERIFIED).

**Problem formulation** — Standardized, cross-system metrics for four OEE hallmarks: **change potential, novelty potential, complexity potential, ecological potential**.

**Environment assumptions** — Any evolving system with lineages and components (genotypes or phenotypes) observable at time points.

**Architecture / Learning algorithm / Reward design** — Measurement toolbox. Key device: a **persistence filter**, which counts a component only if its lineage persists for t generations, to focus on meaningful innovations.

**Demonstrated emergent behaviors / key results** — Established (abstract and section text via web.search): the *change* metric is the number of persistent components differing from the previous time point; the *novelty* metric is the number of persistent components never seen before in the run. Validated on NK landscapes and Avida; results were "consistent with our prior knowledge". UNVERIFIED (memory): complexity is the complexity of the most complex persistent component, and ecology is Shannon diversity of persistent components.

**Evaluation methodology** — Sanity checks on systems with known behaviour.

**Limitations** — Needs lineage tracking. Filter length t is a free parameter.

**Applicable to GODSEED** — Proposed: implement the MODES change and novelty metrics over GODSEED "components" (e.g. discretized policy behaviour signatures or symbol-meaning pairs), with a persistence filter over generations of slot reuse. Report them per run alongside Bedau activity. This is the most directly reusable measurement spec in the cluster.

**Verification** — Opened: https://direct.mit.edu/artl/article/25/1/50/2915/The-MODES-Toolbox-Measurements-of-Open-Ended (authors, pages, DOI; persistence-filter text via web.search snippet) ; https://pubmed.ncbi.nlm.nih.gov/30933626/ (abstract).

---

### 20. PolyWorld — see Part A

Covered in full in Part A §9 (PolyWorld). Open-endedness note from the Part C reviewer: many PolyWorld worlds settle into a few simple recurring "species", an example of a fixed environment running out of novelty.

### References (Part C)
(Opened via web.fetch unless marked [search] = seen as a web.search result/snippet, or [PDF] = full text downloaded from that URL and read.)

- https://arxiv.org/abs/1901.01753
- https://arxiv.org/pdf/1901.01753 [PDF]
- https://github.com/uber-research/poet
- https://arxiv.org/abs/2003.08536
- https://arxiv.org/pdf/2003.08536 [PDF]
- http://proceedings.mlr.press/v119/wang20l/wang20l.pdf [search; PDF]
- https://proceedings.mlr.press/v119/wang20l [search]
- https://mlanthology.org/icml/2020/wang2020icml-enhanced/ [search]
- https://arxiv.org/abs/1504.04909
- https://arxiv.org/pdf/1504.04909 [PDF]
- https://www.frontiersin.org/articles/10.3389/frobt.2016.00040/full
- https://www.frontiersin.org/articles/10.3389/frobt.2016.00040/pdf [PDF]
- https://arxiv.org/abs/2308.03665
- https://arxiv.org/pdf/2308.03665 [PDF]
- https://github.com/adaptive-intelligent-robotics/QDax
- https://doi.org/10.1162/EVCO_a_00025
- https://www.cs.swarthmore.edu/~meeden/cs81/f17/papers/lehman_ecj11.pdf [search; PDF]
- https://dl.acm.org/doi/10.1145/3071178.3071186
- https://dl.acm.org/doi/pdf/10.1145/3071178.3071186 [search]
- https://link.springer.com/book/10.1007/978-3-319-15524-1
- https://github.com/devosoft/avida
- https://direct.mit.edu/artl/article-abstract/10/2/191/2455/Avida-A-Software-Platform-for-Research-in?redirectedFrom=fulltext
- https://cse.msu.edu/~ofria/pubs/2004OfriaEtAl.pdf [search; PDF]
- https://doi.org/10.1038/nature01568
- https://www.cs.princeton.edu/courses/archive/fall24/cos597C/bib/598-2017/adami03Nature.pdf [search; PDF]
- https://tomray.me/pubs/alife2/Ray1991AnApproachToTheSynthesisOfLife.pdf [search; PDF]
- https://philarchive.org/rec/BEDMOE
- https://www.santafe.edu/research/results/working-papers/a-comparison-of-evolutionary-activity-in-artificia
- https://sfi-edu.s3.amazonaws.com/sfi-edu/production/uploads/sfi-com/dev/uploads/filer/e0/db/e0db8409-4889-4a27-9f03-ddcaaba04e1f/98-03-024.pdf [search; PDF]
- https://doi.org/10.1162/106454600300103683
- https://doi.org/10.1162/ARTL_a_00210
- https://hal.science/hal-01371116v1/document
- https://www.tim-taylor.com/paper-details/taylor2016openended.html
- https://www.tim-taylor.com/papers/taylor2016openended.pdf [PDF]
- https://direct.mit.edu/isal/proceedings/alife2014/26/793/98965
- https://alife.org/encyclopedia/software-platforms/chromaria/
- http://workshops.alife.org/oee4/papers/soros-oee4-camera-ready.pdf [search; PDF]
- https://arxiv.org/abs/1812.05433
- https://arxiv.org/pdf/1812.05433 [PDF]
- https://arxiv.org/html/1812.05433v3
- https://github.com/Chakazul/Lenia
- https://arxiv.org/abs/2212.07906
- https://arxiv.org/pdf/2212.07906 [PDF]
- https://arxiv.org/html/2212.07906
- https://arxiv.org/abs/2506.08569
- https://github.com/erwanplantec/FlowLenia
- https://doi.org/10.1162/artl_a_00471 [search]
- https://researchr.org/publication/PlantecHECOM25 [search]
- https://arxiv.org/abs/1905.10985
- https://arxiv.org/pdf/1905.10985 [PDF]
- https://arxiv.org/abs/2406.04268
- https://arxiv.org/pdf/2406.04268 [PDF]
- https://proceedings.mlr.press/v235/hughes24a.html
- https://direct.mit.edu/artl/article/25/1/50/2915/The-MODES-Toolbox-Measurements-of-Open-Ended
- https://pubmed.ncbi.nlm.nih.gov/30933626/
- https://shinyverse.org/larryy/polyworld.html
- https://shinyverse.org/larryy/Yaeger.ALife3.pdf [search; PDF]


## Part D: Emergent communication

### What this cluster tells GODSEED

1. **Under independent, individually rewarded learning, the default outcome is no communication.** The strong positive results either share rewards (Foerster 2016, Mordatch & Abbeel 2018, Eccles 2019), pass gradients across agents (DIAL, CommNet), or add an extra term that rewards communication (Jaques 2019, Mordatch's vocabulary reward). Self-interested agents with cheap talk mostly fail to ground symbols (Cao 2018). In Jaques 2019, baseline agents also showed almost no message-to-action coordination. GODSEED rewards survival only, and its agents are partly self-interested. Expect most runs to stay silent or babble. Plan enough seeds to report the *proportion of runs* that develop communication, with confidence intervals; Eccles 2019 is the template.
2. **Measurement is the main scientific risk.** Lowe et al. 2019 show that a shared trunk with separate action and message heads can produce message-action mutual information even when listeners ignore the messages. GODSEED's GRU with factorized heads is exactly that architecture. So "positive signalling" metrics (speaker consistency, context independence, entropy) cannot be the headline evidence. The headline must be interventional: the causal influence of communication (CIC), measured by message substitution, shuffling and delay.
3. **Removing the channel at test time is not a valid test on its own**, because input distribution shift can break the policy (Lowe 2019). Removal has to be paired with a no-channel arm trained from scratch. Mordatch 2018 also shows that agents coordinate non-verbally (pointing, guiding, pushing) when symbols are unavailable. So "no channel" does not mean "no communication".
4. **Structure needs pressure.** Compositionality appears with capacity bottlenecks (Kottur 2017), large or varied input spaces (Chaabouni 2020), and turnover of learners (Li & Bowling 2019). GODSEED's birth/death slot reuse is a natural turnover pressure worth measuring. Compositionality is not required for generalization, but it makes a language easier to transmit to new learners (Chaabouni 2020).
5. **Port the metric definitions; don't adopt the toolkits.** EGG and the DeepMind emergent-communication-at-scale code are referential-game frameworks. GODSEED should port the definitions (CIC, topsim, posdis, bosdis, speaker consistency) into JAX and vmap them.

---

### 1. Foerster, Assael, de Freitas & Whiteson 2016: RIAL / DIAL

**Citation**: J. N. Foerster, Y. M. Assael, N. de Freitas, S. Whiteson. "Learning to Communicate with Deep Multi-Agent Reinforcement Learning." NeurIPS (NIPS) 2016. arXiv:1605.06676, DOI 10.48550/arXiv.1605.06676. Repo: github.com/iassael/learning-to-communicate.

**Problem formulation**: A fully cooperative Dec-POMDP-like setting with a shared discounted return. Each agent picks an environment action *u* and a communication action *m*. The message is seen by others at the next step and has no direct effect on the environment or reward. The paper notes that communication incentives exist only when multiple agents and partial observability coexist. It also notes that rewards for useful messages are sparse, because sending and interpreting must be coordinated before either pays off.

**Environment assumptions**: Switch riddle (n = 3 and 4 prisoners, horizon T = 4n − 6, a 1-bit switch message visible only to the agent in the room); MNIST games (colour-digit, and multi-step with a 1-bit message per step). Training is centralised; execution is decentralised.

**Architecture**: Inputs are (o_t, m_{t−1} from others, u_{t−1}, agent index a). Each input is embedded to 128 dimensions and the embeddings are summed; incoming messages are batch-normalised. A 2-layer GRU (128 units) feeds a 2-layer MLP that outputs |U|+|M| values. Q_u and Q_m are split so outputs scale as |U|+|M| rather than |U|×|M|.

**Learning algorithm**: RIAL is DRQN plus independent Q-learning, with ε-greedy selected separately for u and m. DIAL ("C-Net") outputs a real-valued message that goes through a Discretise/Regularise Unit (DRU): Logistic(N(m, σ)) during training and a hard threshold at execution. Gradients flow across agents through the channel. Two changes were reported as essential: **experience replay disabled** (non-stationarity) and the agent's own last action fed back as input. Parameter sharing across agents, with the agent index as input, is optional.

**Reward design**: Task reward only, shared. Switch riddle: +1 if "Tell" is chosen after all prisoners have visited, −1 otherwise, 0 elsewhere.

**Demonstrated emergent behaviors / key results**: Switch riddle, n = 3: all four variants (RIAL/DIAL, with and without sharing) learn an optimal policy within 5k episodes and beat the NoComm baseline. At n = 4, DIAL with sharing is best, and RIAL without sharing fails to beat NoComm. The multi-agent policy space at n = 4 is 4^88572. In multi-step MNIST, RIAL fails to learn and DIAL wins (σ = 0.5). Channel noise pushes DIAL messages into two modes, which reduces discretisation error. A decision tree extracted for n = 3 reproduces an optimal protocol.

**Evaluation methodology**: Learning curves against a NoComm baseline, ablations with and without parameter sharing, and decision-tree interpretation over 1k sampled episodes.

**Limitations**: Fully cooperative with a shared reward. DIAL depends on centralised gradients through the channel. Tiny bandwidth and toy tasks. RIAL struggles without sharing.

**Applicable to GODSEED**:
- Established: independent discrete-channel learning (RIAL-style, which is what GODSEED does) is much harder than differentiable learning, and parameter sharing is "crucial" for reaching the shared protocol.
- Established: GODSEED's 1-tick message delay matches this setting (m_{t−1}), as does feeding the last action back into the GRU.
- Proposed: report results with and without parameter sharing. Under shared weights, a speaker effectively "knows" its listener's decoder, which confounds claims that a convention *emerged* between distinct individuals. Under Darwinian or Lamarckian selection, weights diverge per lineage, which is closer to RIAL-NS.
- Proposed: treat DIAL-style gradients through the channel only as a clearly labelled *upper-bound baseline*. They are a privileged learning signal and must not appear in the MVP agent.
- Pitfall: the paper's replay warning matters if any off-policy component is added.

**Verification**: Opened https://arxiv.org/abs/1605.06676 and https://arxiv.org/html/1605.06676v2 (full text) and https://github.com/iassael/learning-to-communicate. The NeurIPS 2016 venue was confirmed only from a web.search result listing proceedings.neurips.cc; I did not open that page. UNVERIFIED: the repo language/framework (the repo page loaded, but I did not inspect the code).

---

### 2. Sukhbaatar, Szlam & Fergus 2016: CommNet (continuous-channel contrast)

**Citation**: S. Sukhbaatar, A. Szlam, R. Fergus. "Learning Multiagent Communication with Backpropagation." NIPS 2016. arXiv:1605.07736, DOI 10.48550/arXiv.1605.07736. Repo: github.com/facebookarchive/CommNet (archived).

**Problem formulation**: Fully cooperative control of J agents by one big network Φ. Communication is a learned continuous vector, not discrete symbols.

**Environment assumptions**: Lever pulling, traffic junction (3×3 vision, 40 steps, collision penalty plus a time penalty of −0.01τ), combat, and bAbI. Agents can enter and leave, so J varies.

**Architecture**: K communication steps. At each step, h_j^{i+1} = f^i(h_j^i, c_j^i), where the incoming message c_j is the **mean of the other agents' hidden states**, normalised by J−1. The model is permutation invariant and handles a dynamic number of agents. Extensions: *local connectivity*, where c_j is the mean over the neighbour set N(j), interpreted as a dynamic graph; skip connections; and temporal recurrence with RNN or LSTM modules.

**Learning algorithm**: Backpropagation through the whole multi-agent network, with policy gradient as the outer loop for environment actions. The baselines are independent controllers, a fully connected controller, and *discrete communication* trained with RL.

**Reward design**: Shared task reward, for example r(t) = C^t·r_coll + Σ τ_i·r_time.

**Demonstrated emergent behaviors / key results**: Traffic-junction failure rates with LSTM modules: Independent 9.4±5.6 %, Discrete comm 8.4±3.4 %, CommNet 1.6±1.0 %. With zero visibility, CommNet still succeeds 90 % of the time. The communication advantage grows as vision range shrinks. On the hard variant: Discrete 28.2±5.7, CommNet 22.5±6.1, CommNet-local 21.1±3.4. Some of the learned codes were interpretable.

**Evaluation methodology**: Failure rates over seeds against no-communication and discrete-communication baselines, varying the vision range.

**Limitations**: Centralised and fully cooperative. The continuous channel is not a "language", and hidden-state broadcast is privileged information.

**Applicable to GODSEED**:
- Established: the incoming-message aggregator should be a **masked, permutation-invariant pool over in-range neighbours** (the local-connectivity form). That fits GODSEED's masked agent sets and slot reuse, where agents join and leave.
- Established: the value of communication rises as partial observability increases, so the 11×11 view radius is a lever for Experiment 2.
- Proposed: run a CommNet-style continuous channel only as a labelled upper bound. GODSEED's science claim rests on discrete, costly, delayed symbols.

**Verification**: Opened https://arxiv.org/abs/1605.07736, https://arxiv.org/html/1605.07736v2 and https://github.com/facebookarchive/CommNet.

---

### 3a. Lazaridou, Peysakhovich & Baroni 2017: referential games

**Citation**: A. Lazaridou, A. Peysakhovich, M. Baroni. "Multi-Agent Cooperation and the Emergence of (Natural) Language." ICLR 2017 (oral). arXiv:1612.07182; OpenReview Hk8N3Sclg.

**Problem formulation**: A Lewis-style referential game. Sender and receiver see two images; only the sender knows which is the target. The sender emits one symbol from a vocabulary V; the receiver guesses the target.

**Environment assumptions**: One-shot and non-situated. Images are ImageNet/ReferItGame images represented by **pre-trained VGG** features.

**Architecture**: "Agnostic" sender (a generic network) versus "informed" sender (convolutions across the two image channels). The receiver embeds the images and the symbol and selects with a Gibbs distribution (temperature 10). Vocabulary sizes of 10 and 100.

**Learning algorithm**: REINFORCE, batch size 32, 50k games.

**Reward design**: 1 if the receiver picks the target, else 0, shared by both agents.

**Demonstrated emergent behaviors / key results**: Near-perfect coordination for every configuration. The informed sender converges faster and uses more symbols. Symbol purity relative to object categories is significant. Removing low-level "common knowledge", by showing the two agents *different* images of the same class, pushes symbols toward higher-level semantics. Mixing the game with supervised image labelling gives partial human grounding: crowd workers guessed correctly in 68 % of cases.

**Evaluation methodology**: Communication success, number of symbols used, purity against category labels, t-SNE plots, and a human study.

**Limitations**: Pre-trained perception, single-symbol and single-step messages, and success that trivially requires communication.

**Applicable to GODSEED**:
- Pitfall: the pre-trained visual encoder is **forbidden** in GODSEED, where all weights start random.
- Established: what agents can coordinate on is bounded by what is common knowledge between them. GODSEED's egocentric, local views limit shared referents, so meanings are likely to attach to locally co-observable things (nearby resources, threats, the speaker's own state).
- Proposed: add a "purity" analysis of symbols against env-defined categories (resource type, direction) as a positive-signalling diagnostic only.

**Verification**: Opened https://arxiv.org/abs/1612.07182 (full text returned), https://arxiv.org/html/1612.07182v2 and https://openreview.net/forum?id=Hk8N3Sclg.

### 3b. Lazaridou & Baroni 2020: survey

**Citation**: A. Lazaridou, M. Baroni. "Emergent Multi-Agent Communication in the Deep Learning Era." arXiv:2006.02419 (v2, July 2020), DOI 10.48550/arXiv.2006.02419.

**Problem formulation / scope**: A survey of deep language-emergence work from two angles: scientific (language evolution) and applied (better AI, human interaction).

**Environment assumptions / architecture / learning**: Covers continuous versus discrete channels, with RIAL as the "vanilla" discrete model. Discrete channels are trained with REINFORCE or Gumbel-Softmax.

**Reward design**: Notes that in referential games, communication success *is* the reward, whereas in situated games communication is auxiliary to the task.

**Demonstrated emergent behaviors / key results (as surveyed)**:
- Ablating the channel and observing a drop in reward "does not prove much".
- It endorses Lowe et al.'s positive signalling / positive listening taxonomy and CIC.
- Agents easily converge to degenerate strategies, for example transmitting information through *the number of turns* rather than message content.
- Generalization can occur without compositionality.
- Cheap talk among self-interested agents tends to fail (Cao 2018; Jaques 2019).

**Evaluation methodology**: Narrative review.

**Limitations**: Literature up to mid-2020; no new experiments.

**Applicable to GODSEED**: Established: side channels are a real risk. Timing, movement and even emission or non-emission (NO_MESSAGE versus any symbol) can carry information independently of symbol identity. Proposed: the intervention battery should separate "*which* symbol" from "*whether/when* emitted". Shuffling symbol identity while keeping emission timing tests the first; replacing everything with NO_MESSAGE tests both.

**Verification**: Opened https://arxiv.org/abs/2006.02419 and https://arxiv.org/html/2006.02419v2.

---

### 4. Mordatch & Abbeel 2018: grounded compositional language in populations

**Citation**: I. Mordatch, P. Abbeel. "Emergence of Grounded Compositional Language in Multi-Agent Populations." AAAI 2018. arXiv:1703.04908, DOI 10.48550/arXiv.1703.04908. Code: none linked in the paper (UNVERIFIED whether a public repo exists).

**Problem formulation**: N agents and M landmarks in a 2D continuous-space, discrete-time physics world. Each agent has a **private goal** (move to or gaze at a location, possibly one that requires *another* agent to act). Every agent emits a symbol from a vocabulary of size K at every step, or nothing.

**Environment assumptions**: Each agent observes all entities in its own reference frame, all utterances, and its private memory and goal. All agents share one policy and a **shared reward**. The environment is made **end-to-end differentiable**, with contacts smoothed.

**Architecture**: Shared FC modules (256 units, 2 layers, ELU, dropout 0.1) per entity and per communication stream, softmax pooling, and 32-dimensional additive memories m^t = tanh(m^{t−1} + Δm + ε). The outputs are Gaussian physical actions and Gumbel-Softmax symbols.

**Learning algorithm**: Not model-free RL. Return gradients are computed by backpropagating through the differentiable dynamics, using batches of 1024 random environments, with Gumbel-Softmax for the discrete symbols.

**Reward design**: Shared goal reward, plus:
- an **utterance cost** ("loosely representing the metabolic effort of vocalization");
- an auxiliary reward for predicting other agents' goals;
- a **Dirichlet-process vocabulary reward**, r_c = Σ 1[c = c_k]·log(n_k/(α + n − 1)), which favours reusing already popular symbols.

**Demonstrated emergent behaviors / key results**: Symbols emerged for landmark colours, action types and agents, and were consistent enough to label manually. Effective vocabulary size shrinks to fit the task after early exploration of a larger one. **Non-verbal communication** (pointing by gaze, guiding by moving to the target, pushing) emerges when verbal communication is disabled.

**Evaluation methodology**: Qualitative analysis, symbol-usage counts and videos.

**Limitations**: Differentiable physics, a shared policy and a shared reward. Communication-specific rewards (the vocabulary prior and goal prediction) shape the language. No causal metrics.

**Applicable to GODSEED**:
- Established: GODSEED's energy cost per emission mirrors the paper's metabolic utterance cost, so that design is grounded in prior work.
- Established: when the channel is removed, physical behaviour substitutes for language. GODSEED's channel-removal arm will therefore underestimate the communication *capacity* of the agents. Measure action-based influence as well (Jaques' action→action influence).
- Pitfall: the vocabulary reward and the goal-prediction reward reward communication directly. They are **forbidden** in GODSEED's main arms.
- Proposed: private, agent-specific needs (energy versus hydration deficits) are GODSEED's analogue of private goals and create an information asymmetry worth exploiting.

**Verification**: Opened https://arxiv.org/abs/1703.04908. Full text read from https://arxiv.org/html/1703.04908v2; web.fetch returned only metadata, so the full HTML was downloaded from the same URL. The AAAI 2018 venue was confirmed only from a web.search result listing cdn.aaai.org; I did not open that page.

---

### 5. Kottur, Moura, Lee & Batra 2017: natural language does not emerge "naturally"

**Citation**: S. Kottur, J. M. F. Moura, S. Lee, D. Batra. "Natural Language Does Not Emerge 'Naturally' in Multi-Agent Dialog." EMNLP 2017 (short). arXiv:1706.08502. Repo: github.com/batra-mlp-lab/lang-emerge.

**Problem formulation**: "Task & Talk". A-bot sees an object with 4 shapes × 4 colours × 4 styles (64 objects). Q-bot holds a task, an ordered pair of attributes. They talk for two rounds, then Q-bot predicts the attribute pair. The information asymmetry is two-way.

**Environment assumptions**: Fully cooperative dialog game with no physical actions.

**Architecture**: LSTM-based Q-bot (speaker, listener and prediction modules) and A-bot.

**Learning algorithm**: REINFORCE.

**Reward design**: Shared: R = +1 if the prediction is correct, −10 otherwise (values chosen empirically for convergence speed).

**Demonstrated emergent behaviors / key results** (accuracy on unseen instances, "both attributes correct"):

| Setting | Vocab (Q/A) | Unseen accuracy | Notes |
|---|---|---|---|
| Overcomplete | 64/64 | 25.6 % | A-bot ignores Q-bot and sends instance-specific codebook pairs; collapses to a Lewis game |
| Attribute-value | 3/12 | 38.5 % | Still non-compositional |
| Memoryless A-bot, minimal vocab | 3/4 | 74.4 % | Consistently grounded, compositional language |

The language becomes more compositional only as restrictions on how the agents may communicate increase.

**Evaluation methodology**: Accuracy on seen versus unseen instances, dialog trees, and an evolution timeline of the language.

**Limitations**: Tiny world. The fix (memoryless agents, minimal vocabulary) is hand-engineered.

**Applicable to GODSEED**:
- Established: task success is achievable with non-compositional codebooks. High reward or high CIC does not imply structure.
- Established: vocabulary relative to the number of meanings matters. GODSEED's 16 symbols at one per tick is a bottleneck relative to the world state, which is favourable. Any compositionality must be sought *across consecutive ticks*, i.e. symbol n-grams per speaker.
- Pitfall: do not impose memorylessness. GODSEED's GRU is needed for survival.
- Proposed: log speaker-level symbol sequences so that n-gram and position analyses are possible.

**Verification**: Opened https://arxiv.org/abs/1706.08502, https://arxiv.org/html/1706.08502v3 and https://github.com/batra-mlp-lab/lang-emerge.

---

### 6. Lowe, Foerster, Boureau, Pineau & Dauphin 2019: pitfalls of measuring emergent communication

**Citation**: R. Lowe, J. Foerster, Y-L. Boureau, J. Pineau, Y. Dauphin. "On the Pitfalls of Measuring Emergent Communication." AAMAS 2019. arXiv:1903.05168. Repo: github.com/facebookresearch/measuring-emergent-comm (archived; `eval.py::calc_model_cic`).

**Problem formulation**: How do we know communication is happening? The paper defines two prerequisites:

- **Positive signalling** (Def. 3.1): the message sequence is statistically dependent on the agent's observations or actions.
- **Positive listening** (Def. 3.2): there is a message m from another agent such that ‖π(o, **0**) − π(o, m)‖_τ > 0, where **0** is the zero vector and ‖·‖_τ is a distance over expected trajectories.

**Environment assumptions**: Matrix communication games (MCGs). These are general-sum matrix games (2×2, 4×4, 8×8 payoffs; vocabulary M = 4, 6, 10) with payoffs drawn randomly each round. A randomly chosen agent speaks first; the other can reply; then both act. Messages are **cheap talk** (r_c = 0); costly signalling is left to future work.

**Architecture**: A 2-layer MLP **shared trunk** with separate linear heads for action, message and value.

**Learning algorithm**: REINFORCE with a learned baseline and entropy bonuses (λ_c weights the message-policy loss). An iterated variant uses A2C with a 5-round memory.

**Reward design**: Game payoff only.

**Metric definitions (exact)**:
- **Speaker consistency (SC)**: the mutual information between an agent's message and *its own* next action, Σ_a Σ_m p(a,m) log[p(a,m)/(p(a)p(m))], with p estimated from (message, action) co-occurrences over the N episodes in an epoch. Jaques' version is normalised. It measures positive signalling only.
- **Context independence (CI)** (Bogin et al.): for each concept c, take m^c = argmax_m p_cm(c|m); then CI = (1/|C|) Σ_c p_mc(m^c|c)·p_cm(c|m^c). It penalises synonyms.
- **Message entropy H(π^c)**: measures neither signalling nor listening.
- **Instantaneous coordination (IC)**: the same mutual-information formula, but between the speaker's message and the *listener's* action, averaged over episodes. It is positive listening, but not state-conditioned, so it misses context-dependent listening. Example: a truthful signaller paired with a best-responding listener under random payoffs gives IC ≈ 0.
- **One-step CIC** (Algorithm 1): for each test game, intervene on every possible message m_j. Set p(m_j) = π₂(m_j|o₂) (speaker policy) and p(a|m_j) = π₁(a|o₁, m_j) (listener policy). Form p(a, m_j) = p(a|m_j)p(m_j) and p(a) = Σ_m p(a, m). Then CIC += (1/T) Σ_a p(a, m_j) log[p(a, m_j)/(p(a)p(m_j))]. Probabilities are normalised **within each game**, and all variables affecting the listener must be conditioned on to block back-door paths.
- **Message input norm (MIN)**: ‖W¹_m‖ = 0 implies no positive listening.

**Demonstrated emergent behaviors / key results**:
- SC and CI rise above a random-message control, so the agents look communicative. Yet **CIC is ≈ its minimum**: average CIC < 1.02 × min CIC over 1000 test games. Messages do not change the listener's actions.
- The cause is the **shared trunk**. SC emerges even with **no message training** (λ_c = 0) and disappears with **separate message networks**. Iterated-A2C SC: Default 0.169/0.130/0.269 vs Separate-net 0.016/0.019/0.000 (2×2/4×4/8×8).
- Action-prediction probes show the messages are redundant given the payoff matrix.

**Evaluation methodology**: Ablations (scrambled messages, separate networks, untrained message head), probes, and t-SNE of representations. Table 4 rates each metric's sufficiency and necessity: only CIC is marked necessary *and* sufficient for positive listening.

**Recommendations**:
- Always report Δreward from adding the channel, but obtain it by training **from scratch** with and without the channel, not by removing the channel at test time (distribution shift).
- Use CIC and other interventional metrics.
- Extend CIC to multi-step, long-horizon effects by sampling messages and nearby agents.

**Limitations**: Non-situated matrix games, a single symbol, one-step CIC, cheap talk only.

**Applicable to GODSEED**:
- Established (directly relevant): GODSEED's GRU trunk with factorized heads, including `emitted_symbol`, is the failure-mode architecture. SC, CI and purity can be architectural artifacts.
- Established: test-time channel removal alone is invalid. Pair it with a no-channel arm trained from scratch.
- Proposed: build Experiment 2 controls from the paper's ablations.
  - (a) **Frozen symbol head** (no gradient into `emitted_symbol`). Any SC here is an artifact.
  - (b) **Scrambled channel during training**. Each received symbol is replaced by a uniform random symbol, which is GODSEED's "message shuffling".
  - (c) **Separate trunk for the symbol head**, as a secondary control.
- Proposed: the counterfactual baseline. Lowe uses the zero vector. GODSEED's NO_MESSAGE is in-distribution, so it is a better "null" than zeros, but report both.
- Proposed CPU-feasible implementation: one-step CIC needs only the listener's policy re-evaluated on its *stored* GRU hidden state with each of the 17 possible incoming symbols, for each in-range speaker. That is a single vmapped forward pass. Multi-step CIC uses k-step rollouts from forked states with a substituted symbol, which also covers GODSEED's delay intervention.

**Verification**: Opened https://arxiv.org/abs/1903.05168, https://arxiv.org/html/1903.05168v1 and https://github.com/facebookresearch/measuring-emergent-comm (the README states AAMAS 2019).

---

### 7. Jaques et al. 2019: social influence as intrinsic motivation

**Citation**: N. Jaques, A. Lazaridou, E. Hughes, C. Gulcehre, P. A. Ortega, DJ Strouse, J. Z. Leibo, N. de Freitas. "Social Influence as Intrinsic Motivation for Multi-Agent Deep Reinforcement Learning." ICML 2019 (PMLR v97). arXiv:1810.08647. Environment code: github.com/eugenevinitsky/sequential_social_dilemma_games.

**Problem formulation**: Independent agents in a partially observed Markov game, with no shared weights or rewards, in sequential social dilemmas (SSDs).

**Environment assumptions**: Cleanup (a public-goods game) and Harvest (a common-pool resource game) gridworlds with egocentric partial views.

**Architecture**: Conv → FC → LSTM → policy and value heads. The communication variant adds a separate message head π_m with its own value V_m. Messages from all agents at t−1 are concatenated and input to the LSTM. The **Model of Other Agents (MOA)** variant adds a supervised head that predicts other agents' next actions.

**Learning algorithm**: A3C. There are three variants:
1. Centralised "basic influence" (access to other agents' policies; unidirectional).
2. Influence through communication, where only π_m receives the influence reward.
3. Decentralised MOA, where influence is computed from each agent's own model of the others.

**Reward design**: r^k = α·e^k + β·c^k. The **influence reward** for an action is c^k_t = Σ_{j≠k} D_KL[p(a^j_t | a^k_t, s^j_t) ‖ Σ_{ã} p(a^j_t | ã^k_t, s^j_t) p(ã^k_t | s^j_t)]. The marginal is obtained by sampling counterfactual actions of k. For messages, the same formula uses m^k_{t−1} in place of a^k_t. For the MOA version, condition also on the listener's LSTM state u^j_t to avoid confounds (Eq. 3). In expectation it maximises the mutual information I(a^k; a^j | s). The influence weight is ramped in by curriculum over C ∈ [0.2–3.5]×10^8 steps.

**Demonstrated emergent behaviors / key results**:
- Influence raises collective reward over A3C and "visible actions" baselines; in Harvest it is essential for any learning.
- An influencer agent learns to use its *movement* as a binary signal of whether apples are present (likened to the bee waggle dance).
- With explicit messages: baseline agents show almost no instantaneous coordination. Influence agents show high speaker consistency, and high IC only on **"influential moments"**. Influence exceeds its mean on **fewer than 10 % of timesteps**.
- Agents that are more influenced earn more reward: ρ = .67 in Cleanup and .34 in Harvest, over 100 conditions.
- In Cleanup, the best configuration trained the message head with α = 0, i.e. influence reward only.
- MOA agents exceed the prior state of the art (275 Cleanup, 750 Harvest).

**Evaluation methodology**: Collective reward with 5 seeds per best hyperparameter (99.5 % CIs), speaker consistency, symbol→action IC and action→action IC (maximum over agent pairs), and video analysis.

**Limitations**: The influence reward can in principle reward non-cooperative influence; the authors argue this risk is mitigated for messages because listeners are free to ignore them. It needs hyperparameter and curriculum tuning, and the basic version requires centralised policy access.

**Applicable to GODSEED**:
- Pitfall (science rule): influence as a *reward* rewards communication directly and is **forbidden**. It may be a labelled side arm only, never the MVP.
- Established: the influence quantity is an excellent **metric** for GODSEED. Use the KL between the listener's conditional and counterfactual-marginal action distributions, conditioned on the listener's GRU state. Compute it per factorized head (action_type, target, direction, …).
- Established: influence is temporally sparse. Report distributions and "influential moment" statistics (for example, the top-decile mean and the fraction of ticks above threshold), not just means that a few spikes can hide.
- Established negative prior: plain individually rewarded agents showed almost no message coordination in SSDs. Expect the same in GODSEED.
- Proposed: compute action→action influence as well, to detect non-verbal signalling when symbols are uninformative.

**Verification**: Opened https://arxiv.org/abs/1810.08647, https://arxiv.org/html/1810.08647v4 and https://github.com/eugenevinitsky/sequential_social_dilemma_games. The ICML 2019 / PMLR v97 venue was confirmed only from a web.search result listing proceedings.mlr.press; I did not open that page.

---

### 8. Eccles, Bachrach, Lever, Lazaridou & Graepel 2019: biases for emergent communication

**Citation**: T. Eccles, Y. Bachrach, G. Lever, A. Lazaridou, T. Graepel. "Biases for Emergent Communication in Multi-agent Reinforcement Learning." NeurIPS 2019. arXiv:1912.05676. Repo: none found (UNVERIFIED).

**Problem formulation**: Decentralised, independent MARL with a discrete channel, where messages at t−1 are observed at t. The core difficulty is a **joint exploration problem**: speakers get no signal until listeners listen, and listeners have no reason to listen to uninformative speakers. Entropy costs push messages toward uniform, which listeners should ignore.

**Environment assumptions**: Fully cooperative with a shared reward. (1) Summing MNIST: one step, 20 messages, 19 actions. (2) **Treasure Hunt**: a tunnel gridworld with 5×5 egocentric views, 5 actions, 500-step episodes and 5 discrete symbols per step. The finder can see but not reach the treasure; the collector can reach but must search.

**Architecture** (Treasure Hunt): Conv → MLP, with the other agent's message concatenated, → LSTM → linear action, message and value heads.

**Learning algorithm**: A2C with V-trace and 32 parallel environments for Treasure Hunt; REINFORCE for MNIST. Each agent is trained independently. Two auxiliary losses are added:
- **Positive signalling (speaker)**: L_ps = −E[λ·H(π̄_M) − (H(m_t | x_t) − H_target)²]. This maximises the entropy of the batch-average message policy while holding the conditional entropy near H_target, typically about log|A|/2.
- **Positive listening (listener)**: fit π̄_A(·|x′_t), the policy *without* messages (messages zeroed in a rollout), by cross-entropy L_ce to the actual policy. Then maximise the L1 distance Σ_a |π_A(a|x_t) − π̄_A(a|x′_t)|. The KL version of this quantity is a multi-step CIC estimate (Eqs. 4–7).

**Reward design**: Shared task reward (1 on treasure). The biases are losses, not rewards.

**Demonstrated emergent behaviors / key results**:
- MNIST: with no bias, reward stays at 0.1, the no-communication level, and **0.00** of runs are good.
- Treasure Hunt, 50 runs per arm ("good" = final reward > 13, the best no-communication run):

| Arm | Proportion good | Final reward |
|---|---|---|
| No bias | 0.28 | 12.45±0.48 |
| Positive signalling | 0.84 | 14.22±0.36 |
| Positive listening | 0.64 | 13.94±0.44 |
| Both | 0.94 | 15.14±0.33 |

- Agents still often find local optima, such as reporting on only one tunnel.
- The social-influence speaker reward gave no significant gain over no bias.
- **Intervention**: overriding the channel with a constant tunnel-indicating symbol after 100 frames cut the collector's visit time from 100.6±14.7 to 36.1±3.3 steps (median run) and from 85.4±14.1 to 41.3±7.9 (best run).

**Evaluation methodology**: Proportion of good runs with Wilson 95 % CIs, listener/speaker "power" (the reward gain available from using the channel), message↔tunnel correlation tables, and channel-override interventions.

**Limitations**: Fully cooperative only. The authors flag that in mixed-motive settings both biases could make agents exploitable. The joint exploration problem is not solved.

**Applicable to GODSEED**:
- Established: independent learners often fail to discover communication even when it is very useful (28 % success without biases). GODSEED should expect a low base rate and size seed counts accordingly.
- Established: report the **proportion of runs with communication, with Wilson CIs**. The run is the experimental unit, which matches the CREW rules.
- Established: their **override intervention** (inject a fixed symbol and measure the behavioural effect, for example time to reach a resource) is a concrete template for GODSEED's substitution intervention.
- Proposed: the auxiliary losses shape communication directly. They are not rewards, but they arguably violate "never hardcode/reward communication". If used at all, put them in a separately labelled arm, outside the MVP. Needs a Captain decision.
- Proposed: the listener's no-message policy π̄_A trained by cross-entropy is a cheap online CIC estimator. It can be logged as a *metric* without adding it to the loss.

**Verification**: Opened https://arxiv.org/abs/1912.05676 (full text returned; the comments field says "Accepted at NeurIPS 2019") and https://arxiv.org/html/1912.05676v1. UNVERIFIED: whether an official code release exists. Note: the HTML labels the Treasure Hunt table as "Table 2" while the prose calls it "Table 3"; the numbers above are from that table.

---

### 9a. Chaabouni, Kharitonov, Bouchacourt, Dupoux & Baroni 2020: compositionality and generalization

**Citation**: R. Chaabouni, E. Kharitonov, D. Bouchacourt, E. Dupoux, M. Baroni. "Compositionality and Generalization in Emergent Languages." ACL 2020. arXiv:2004.09124. Code: github.com/facebookresearch/EGG/tree/main/egg/zoo/compo_vs_generalization.

**Problem formulation**: A reconstruction (Lewis) game. The input has i_att attributes, each with i_val values (i_att 2–4, i_val 4–100). The sender emits a fixed-length message (c_len ∈ {3,4,6,8}, c_voc ∈ {5,10,50,100}, capacity at least the size of the input space); the receiver reconstructs the input.

**Environment assumptions**: Single step and non-situated. Data is split 90/10 so that test inputs contain *unseen attribute combinations*.

**Architecture**: Single-layer GRU sender and receiver (hidden size 500). The sender decodes symbol by symbol and is greedy at test time.

**Learning algorithm**: The sender is trained with REINFORCE (running-mean baseline, entropy bonus) and the receiver by backpropagation, with Adam at learning rate 1e-3. 10 seeds per setting. A run counts as converged at > 99.9 % training accuracy.

**Reward design**: Reconstruction cross-entropy loss and success.

**Metric definitions (exact)**:
- **topsim**: the Spearman correlation between pairwise input distances (attribute-value overlap) and message distances (edit distance).
- **posdis**: (1/c_len) Σ_j [I(s_j; a¹_j) − I(s_j; a²_j)] / H(s_j). Here a¹_j and a²_j are the attributes with the highest and second-highest mutual information with the symbol at position j. Zero-entropy positions are ignored.
- **bosdis**: the same expression over symbol *counts* n_j (permutation-invariant), averaged over c_voc.
- All three are computed on the training set.

**Demonstrated emergent behaviors / key results**:
- Generalization emerges "naturally" when the input space is large: Spearman ρ = 0.86 between input size and test accuracy.
- There is **no correlation between compositionality and generalization**; highly compositional languages never generalize poorly, though.
- Compositional languages are **easier to transmit**: when a frozen sender is paired with a fresh receiver, learning speed correlates with posdis at ρ = 0.87 for GRU(500), and generalization at up to about 0.80, across architectures (GRU-50, FFN).
- Correlations between the metrics: topsim/posdis 0.08, topsim/bosdis 0.38, posdis/bosdis 0.31.

**Evaluation methodology**: Held-out combinations, the three metrics, and transmission to new learners.

**Limitations**: A toy input space with attributes given. Single-step and non-situated.

**Applicable to GODSEED**:
- Established: compositionality is not selected by generalization pressure, but it helps a language *survive transmission to new learners*. That is exactly the cultural regime and the newborns arriving in reused slots.
- Proposed: define an env-derived meaning space at each emission, for example (speaker energy bin, nearest-resource type, its direction, threat present). Compute topsim/posdis/bosdis over per-speaker symbol windows of length k.
- Proposed: compute the metrics on *held-out world seeds* rather than a training split.
- Proposed: a "transmission test": freeze speakers from a run and train fresh listeners; learning speed is a culture metric.
- Pitfall: the metrics disagree with one another. Report all three, and never treat one as "the compositionality".

**Verification**: Opened https://arxiv.org/abs/2004.09124 (full text returned), https://arxiv.org/html/2004.09124v1 and https://github.com/facebookresearch/EGG/tree/main/egg/zoo/compo_vs_generalization (the README states ACL 2020).

### 9b. Chaabouni et al. 2022: emergent communication at scale (brief)

**Citation**: R. Chaabouni, F. Strub, F. Altché, E. Tarassov, C. Tallec, E. Davoodi, K. Mathewson, O. Tieleman, A. Lazaridou, B. Piot. "Emergent Communication at Scale." ICLR 2022. OpenReview AUGBfDIV9rL. Repo: github.com/google-deepmind/emergent_communication_at_scale (JAX/Haiku/Jaxline, Apache-2.0). Note: the PDF author list prints "Eugene Trassov" while Google Scholar lists "E Tarassov"; the spelling is unconfirmed.

**Problem formulation**: A discrimination game (the speaker describes a target image; the listener picks it from candidates C), scaled along three axes: dataset (ImageNet, CelebA), task complexity (more candidates) and population size (N speakers and N listeners randomly paired each step).

**Architecture / learning**: RL-trained speakers. Training becomes unstable at scale and is stabilised with **KL regularization**. Population extensions: **imitation**, where students imitate the best of K sampled speakers, and **voting** by listeners at inference.

**Reward design**: 1 if the listener selects the target.

**Demonstrated emergent behaviors / key results**:
- Harder tasks discriminate between methods better and improve generalization.
- **topsim does not correlate with generalization** on natural images; transfer and ease-of-learning are proposed instead.
- **Larger populations give little to no systematic benefit**, but imitation and voting yield more robust, productive and sometimes easier-to-learn languages.

**Evaluation methodology**: Generalization, robustness to input noise, and transfer/ease of learning; most experiments run on a single GPU within a day.

**Limitations**: Referential, non-situated, with pre-computed image logits. Not CPU-scale.

**Applicable to GODSEED**:
- Established: "bigger population" alone does not buy better language. Population *dynamics* (imitation, selection) matter, which supports GODSEED's cultural and Lamarckian regimes as the lever rather than raw agent count.
- Established: RL instability at scale; KL regularization helps.
- Proposed: use the JAX repo as a reference for vectorized population pairing and metric code.

**Verification**: Opened https://openreview.net/forum?id=AUGBfDIV9rL, https://openreview.net/pdf/89135b1aa6a72139d3332a71501a3d5d792156a8.pdf (first ~10k characters only) and https://github.com/deepmind/emergent_communication_at_scale (redirects to google-deepmind). UNVERIFIED: dataset sizes, population sizes and numeric results beyond the abstract and introduction.

---

### 10. Kharitonov, Chaabouni, Bouchacourt & Baroni 2019: EGG toolkit (brief)

**Citation**: E. Kharitonov, R. Chaabouni, D. Bouchacourt, M. Baroni. "EGG: a toolkit for research on Emergence of lanGuage in Games." EMNLP 2019 (demo). arXiv:1907.00852. Repo: github.com/facebookresearch/EGG (MIT, PyTorch; marked archived).

**Problem formulation**: Lower the barrier to implementing discrete-channel communication games.

**Environment assumptions**: The first iteration covers single, unidirectional Sender→Receiver games, with single-symbol or variable-length messages.

**Architecture**: Wrappers around user-defined agents, with RNN/GRU/LSTM message cells and experimental Transformer support.

**Learning algorithm**: REINFORCE or Gumbel-Softmax through a common interface; switching is a change of wrapper.

**Reward design**: User-defined loss.

**Demonstrated emergent behaviors / key results**: A tooling paper. A zoo of games, including the compo_vs_generalization experiment of §9a.

**Evaluation methodology**: Worked examples (MNIST autoencoder game).

**Limitations**: PyTorch, referential and non-situated. Not designed for embodied multi-step MARL.

**Applicable to GODSEED**:
- Proposed: do **not** add EGG as a dependency (the stack is JAX/Flax, and pyproject is owned by Foundation). Use it as a reference implementation to cross-check GODSEED's JAX ports of topsim/posdis/bosdis on toy languages.
- Proposed: the Lewis game itself makes a cheap unit test. A JAX referential game where the GODSEED symbol head must reach near-perfect accuracy verifies the communication plumbing (delay, masking, NO_MESSAGE) before the full world. Label it as a synthetic test.

**Verification**: Opened https://arxiv.org/abs/1907.00852 (full text returned; the comments field says "EMNLP 2019 Demo paper"), https://arxiv.org/html/1907.00852v2 and https://github.com/facebookresearch/EGG. UNVERIFIED: the exact module path of EGG's compositionality-metric implementations.

---

### 11. Cao, Lazaridou, Lanctot, Leibo, Tuyls & Clark 2018: emergent communication through negotiation

**Citation**: K. Cao, A. Lazaridou, M. Lanctot, J. Z. Leibo, K. Tuyls, S. Clark. "Emergent Communication through Negotiation." ICLR 2018. arXiv:1804.03980.

**Problem formulation**: Semi-cooperative multi-turn negotiation over an item pool (3 item types, quantities 0–5) with **hidden per-agent utilities**. Either agent can accept the other's last proposal.

**Environment assumptions**: Two channels:
- **Proposal channel**: grounded and binding.
- **Linguistic channel**: cheap talk, i.e. *non-binding* and *unverifiable*.

Four configurations: proposal only, linguistic only, both, none. A closed channel is filled with a dummy symbol.

**Architecture**: Recurrent encoders with separate termination, utterance and proposal policies (summarised from the paper).

**Learning algorithm**: Each agent optimises its own objective with REINFORCE plus entropy regularisation. 500k episodes; 20 seeds for the training curves.

**Reward design**: Selfish (R_A only) versus **prosocial** (R = R_A + R_B), scaled to [0, 1].

**Demonstrated emergent behaviors / key results**:
- Self-interested agents negotiate fairly through the *grounded* proposal channel, but **do not ground cheap talk**; they alternate taking everything.
- Prosocial agents learn to use cheap talk to reach optimal splits.
- In a society of agents, opponent-ID embeddings cluster by the opponents' reward schemes.
- A community language emerged only when IDs were *not* given (a suspected local optimum), and bigram-usage correlations across pairs ranged from −0.22 to 0.27, i.e. pair-specific dialects.

**Evaluation methodology**: Normalised joint reward, transcripts, symbol statistics and ID-embedding PCA.

**Limitations**: Two agents per game and a stylised task. The prosocial reward is engineered.

**Applicable to GODSEED**:
- Established: under self-interest, an unverifiable channel tends not to carry meaning. GODSEED's reward is individual, so the main route to grounded symbols is situations where speaker and listener interests are aligned in fact (shared threats, kin).
- Established: an energy cost makes signals *costly* rather than cheap talk, which may help honesty but also suppresses babbling.
- Proposed: track lineage relatedness between speaker and listener, and test whether CIC is higher among kin under Darwinian selection (kin selection as an emergent source of prosociality, not a reward).
- Proposed: track dialect divergence between subpopulations (rank correlation of symbol usage).

**Verification**: Opened https://arxiv.org/abs/1804.03980 (the comments field says "Published as a conference paper at ICLR 2018") and https://arxiv.org/html/1804.03980v1. UNVERIFIED: exact layer sizes (not extracted).

---

### Added A. Li & Bowling 2019: ease-of-teaching and language structure (ADDED)

**Citation**: F. Li, M. Bowling. "Ease-of-Teaching and Language Structure from Emergent Communication." NeurIPS 2019. arXiv:1906.02403.

**Problem formulation**: A referential game with 32 objects (8 colours × 4 shapes, given as one-hot attributes). The speaker sends 2 symbols from |V| = 8; the listener picks the target from 5 candidates.

**Environment assumptions**: Non-situated; shared reward of 1 for a correct pick.

**Architecture**: LSTM speaker and listener with hidden size 100; the listener uses dot-product pointing.

**Learning algorithm**: REINFORCE plus entropy regularisation.

**Reward design**: Task success only.

**Demonstrated emergent behaviors / key results**:
- **Listener reset**: replacing the listener with a fresh random one every 6k iterations (50 listeners over 300k iterations) produces languages that are easier to teach and more structured. topsim rises to 0.59, versus 0.51 without resets.
- With populations (N ∈ {1, 2, 10}) and staggered or simultaneous resets, it is **critical that new listeners are introduced abruptly rather than smoothly**. With 10 listeners, success dips only to about 82 % at each reset.

**Evaluation methodology**: Ease of teaching (a fresh listener's learning curve), topsim, and hand-constructed perfect versus permuted languages (a fresh listener learns the compositional one faster).

**Limitations**: Toy referential setting; only listeners are reset.

**Applicable to GODSEED**:
- Established: learner turnover creates pressure toward structured, teachable codes.
- Proposed: GODSEED's slot reuse after death is a natural reset, but only if newborn weights are fresh or mutated. Under Lamarckian inheritance, newborns inherit decoders, which weakens the pressure. Measure topsim and ease of teaching per inheritance regime.
- Proposed: the "abrupt vs smooth" result suggests mortality rate and birth synchrony are relevant hyperparameters to log.

**Verification**: Opened https://arxiv.org/abs/1906.02403 (full text returned) and https://arxiv.org/html/1906.02403v2. NeurIPS 2019 per the arXiv comments field.

### Added B. Lazaridou, Hermann, Tuyls & Clark 2018: symbolic and pixel input (ADDED, brief)

**Citation**: A. Lazaridou, K. M. Hermann, K. Tuyls, S. Clark. "Emergence of Linguistic Communication from Referential Games with Symbolic and Pixel Input." ICLR 2018. arXiv:1804.03984.

**Problem formulation / environment**: A referential game with K = 5 candidates. Inputs are either 573-dimensional binary attribute vectors (disentangled) or raw rendered pixels (entangled). Distractors are drawn either uniformly or from a context-dependent (co-occurrence) distribution.

**Architecture / learning**: The speaker LSTM generates variable-length messages; the listener encodes candidates and points. Trained with REINFORCE plus entropy, from scratch on pixels.

**Reward design**: 1 for a correct target.

**Demonstrated emergent behaviors / key results**:
- On symbolic input, structure is retained: positive topsim.
- With maximum message length 2, only 31 unique messages are used for 363 concepts (high ambiguity).
- Pixels: game A reaches 93.7 % with 1068 messages for 3000 objects. In game B, accuracy is similar (93.2 %) but there are only 13 messages that do not reflect object attributes. Protocols are **unstable**: small setup changes radically change the language.
- Context-dependent distractors invite early degenerate strategies.
- Entangled input yields less structure.

**Evaluation methodology**: Accuracy, lexicon size, topsim, and linear probes of the speaker's visual features.

**Limitations**: Referential and two-agent.

**Applicable to GODSEED**:
- Established: the structure of the perceptual input bounds the structure of the language. GODSEED's grid channels are already semi-disentangled, which is favourable.
- Established: languages are fragile to setup details, so compare languages across *seeds and worlds*, never single runs.
- Proposed: linear probes from the GRU state to env factors, as a positive-signalling diagnostic.

**Verification**: Opened https://arxiv.org/abs/1804.03984 (the comments field says "To appear at ICLR 2018") and https://arxiv.org/html/1804.03984v1.

### Added C. Singh, Jain & Sukhbaatar 2019: IC3Net, learning *when* to communicate (ADDED, brief)

**Citation**: A. Singh, T. Jain, S. Sukhbaatar. "Learning when to communicate at scale in Multiagent Cooperative and Competitive Tasks." ICLR 2019. arXiv:1812.09755. Repo: github.com/IC3Net/IC3Net (MIT).

**Problem formulation**: Communication in cooperative, mixed and competitive settings with **individual rewards**.

**Environment assumptions**: Predator-prey, traffic junction, and StarCraft explore/combat.

**Architecture**: Per-agent LSTMs with shared parameters. Each agent's hidden state is broadcast as a CommNet-style averaged continuous vector, **gated by a binary communication action** g_t that is chosen one step ahead.

**Learning algorithm**: REINFORCE for both the action policy and the gate.

**Reward design**: Individualised rewards, versus the global reward in CommNet.

**Demonstrated emergent behaviors / key results**:
- In cooperative settings, agents almost always communicate.
- In mixed and competitive settings, predators communicate only when necessary and stop once they reach the prey.
- The prey almost never communicates.
- Individual rewards converged faster and better than global rewards in their tasks.

**Evaluation methodology**: Success and convergence against CommNet and independent baselines, plus gate-activation plots.

**Limitations**: Continuous, hidden-state channel; centralised weight sharing.

**Applicable to GODSEED**:
- Established: when communication can be exploited, agents learn silence. NO_MESSAGE plus an energy cost gives GODSEED's agents exactly this gate, so expect silence to be a strong attractor.
- Proposed: log the emission rate per context, for example near food, near threats, or when kin are nearby. Treat "who speaks when" as a primary Experiment 2 observable, alongside CIC.

**Verification**: Opened https://arxiv.org/abs/1812.09755 (full text returned), https://arxiv.org/html/1812.09755v1 and https://github.com/IC3Net/IC3Net (the README states ICLR 2019).

---

### Consolidated GODSEED recommendations for Experiment 2 (all Proposed unless marked)

1. **Arms**:
   - full channel;
   - no-channel trained from scratch;
   - scrambled-channel training (uniform random received symbols);
   - frozen symbol head;
   - optionally, labelled upper bounds: DIAL or continuous channel.
2. **Primary metric**: one-step and k-step CIC (Lowe Algorithm 1 / Jaques Eq. 3), computed by vmapped re-evaluation of the listener's GRU policy over all 17 incoming symbols per in-range speaker. Report it per action head, with the NO_MESSAGE and zero-vector nulls.
3. **Interventions on trained agents**: substitution (Eccles-style constant-symbol override and the behavioural latency to a resource), shuffling (permute symbol identity but keep emission timing), delay (+k ticks), and removal. Interpret removal only alongside the from-scratch no-channel arm.
4. **Secondary metrics**: speaker consistency, IC, message entropy, emission rate, and topsim/posdis/bosdis over symbol windows against env-derived meanings. Label all of these positive-signalling or diagnostic.
5. **Statistics**: proportion of runs with significant CIC, with Wilson CIs. The run is the unit.
6. **Forbidden as rewards in the main arms**: social-influence reward (Jaques), positive signalling/listening losses (Eccles), vocabulary prior and goal-prediction rewards (Mordatch). These need a Captain decision even for side arms.

---

### References (Part D)
Every URL below was opened during this review with web.fetch, or downloaded with curl from the same arXiv HTML URL to read the full text past the fetch truncation.

- https://arxiv.org/abs/1605.06676
- https://arxiv.org/html/1605.06676v2
- https://github.com/iassael/learning-to-communicate
- https://arxiv.org/abs/1605.07736
- https://arxiv.org/html/1605.07736v2
- https://github.com/facebookarchive/CommNet
- https://arxiv.org/abs/1612.07182
- https://arxiv.org/html/1612.07182v2
- https://openreview.net/forum?id=Hk8N3Sclg
- https://arxiv.org/abs/2006.02419
- https://arxiv.org/html/2006.02419v2
- https://arxiv.org/abs/1703.04908
- https://arxiv.org/html/1703.04908v2
- https://arxiv.org/abs/1706.08502
- https://arxiv.org/html/1706.08502v3
- https://github.com/batra-mlp-lab/lang-emerge
- https://arxiv.org/abs/1903.05168
- https://arxiv.org/html/1903.05168v1
- https://github.com/facebookresearch/measuring-emergent-comm
- https://arxiv.org/abs/1810.08647
- https://arxiv.org/html/1810.08647v4
- https://github.com/eugenevinitsky/sequential_social_dilemma_games
- https://arxiv.org/abs/1912.05676
- https://arxiv.org/html/1912.05676v1
- https://arxiv.org/abs/2004.09124
- https://arxiv.org/html/2004.09124v1
- https://github.com/facebookresearch/EGG/tree/main/egg/zoo/compo_vs_generalization
- https://openreview.net/forum?id=AUGBfDIV9rL
- https://openreview.net/pdf/89135b1aa6a72139d3332a71501a3d5d792156a8.pdf
- https://github.com/deepmind/emergent_communication_at_scale
- https://arxiv.org/abs/1907.00852
- https://arxiv.org/html/1907.00852v2
- https://github.com/facebookresearch/EGG
- https://arxiv.org/abs/1804.03980
- https://arxiv.org/html/1804.03980v1
- https://arxiv.org/abs/1906.02403
- https://arxiv.org/html/1906.02403v2
- https://arxiv.org/abs/1804.03984
- https://arxiv.org/html/1804.03984v1
- https://arxiv.org/abs/1812.09755
- https://arxiv.org/html/1812.09755v1
- https://github.com/IC3Net/IC3Net

Seen only as web.search results and not opened, so not cited as sources: proceedings.neurips.cc (Foerster 2016), cdn.aaai.org (Mordatch & Abbeel 2018) and proceedings.mlr.press (Jaques 2019). They were used only to corroborate venues.


## Part E: Social learning and cultural evolution

### Cluster synthesis (what this cluster tells GODSEED)

1. **Social learning does not show up on its own in model-free RL.** Ndousse et al. (2021) report that "in most circumstances, vanilla model-free RL agents do not use social learning" (spot-checked against the arXiv PDF). Bhoopchand et al. (2023) found that an agent without an expert, without memory, or without an attention auxiliary loss scored 0. It appears only when three things hold: exploring alone is costly or risky, partial observability makes other agents informative, and training adds a representational bias (next-state prediction or prediction of where co-players are).
2. **Dependence vs. transmission.** Agents always trained beside experts learn to depend on them and do worse alone. Dropping the expert out within or across episodes, or mixing in solo episodes, turns following into remembering. GODSEED gets this for free through death and limited perception range, but it must be *measured*. The cultural-transmission (CT) metric (A_full / A_half / A_solo, normalised by the expert's score) carries over directly.
3. **Criteria for cumulative cultural evolution (CCE).** Mesoudi & Thornton (2018) give four core criteria. Tennie et al. (2009) add the "zone of latent solutions" (ZLS) test. Together they mean that a skill which naive agents can reinvent alone within one lifetime is *not* evidence of cumulative culture. The **naive-learner control without experts** is the decisive comparison. Cook et al. (2024) turn this into an RL criterion: learning spread over generations must beat a single lifetime with the same experience budget.
4. **Iterated learning (Kirby 2008/2015; Ren 2020).** Structure in communication protocols arises from a learnability bottleneck (naive learners) plus an expressivity pressure (communication). Without turnover ("closed groups") protocols stay holistic. GODSEED's birth/death turnover is the natural lever, but only if newborns acquire symbols from others rather than inheriting them in their weights.
5. **Demography matters (Henrich 2004; Derex et al. 2013).** Small effective populations of social learners lose complex skills. GODSEED's CPU-bound population sizes make Tasmania-style loss a real confound.
6. **Inherited weights are not culture.** Every cultural claim needs naive agents initialised independently at random, with no shared parameters and no inherited GRU state, that pick up the skill from observing others.

---

### 1. Ndousse, Eck, Levine & Jaques (2021). Emergent Social Learning via Multi-agent Reinforcement Learning

**Citation** · Kamal Ndousse, Douglas Eck, Sergey Levine, Natasha Jaques. ICML 2021. The arXiv comment says "To be published in ICML 2021". arXiv:2010.00581 (v3, 22 Jun 2021). Code: https://github.com/kandouss/marlgrid (the paper says it holds "both the environment and social learning agents"; the repo is "Gridworld for MARL experiments", Apache-2.0).

**Problem formulation** · Fully independent MARL: decentralised training and execution, no shared parameters or rewards. Can novices learn to *use* cues from self-interested experts they see in their partial observations? H1: social learning finds skills that solo exploration misses. H2: social learning enables online adaptation to new environments.

**Environment assumptions** · Goal Cycle, a 13×13 gridworld. Goal tiles look identical and are randomly placed. The first goal gives +1, each goal in the correct order gives +1, and a wrong goal gives −1.5. Prestige cue: an agent's colour moves from red to blue with a decaying sum of its rewards, and resets on a penalty. Transfer tasks: 4-goal Goal Cycle, 17×17 Four Rooms, 19×19 Maze. Each run has 3 agents (2 experts + novice).

**Architecture** · Conv layers on pixels → FC → LSTM → policy/value heads. An auxiliary head predicts s_{t+1} from (s_t, a_t) with an MAE loss ("aux pred"). The ablation reconstructs s_t instead ("aux rec").

**Learning algorithm** · PPO with GAE (γ=0.993, λ=0.97, clip 0.2, KL target 0.01, hard limit 0.03). Hidden states are stored and recomputed every 2 minibatches. Adam with lr 1e-4 for novices and 1e-5 for experts. Q-learning was tried and was worse.

**Reward design** · Task reward only. Nothing rewards imitation, and novices do not share experts' rewards.

**Demonstrated emergent behaviors / key results** · Established:
- Solo agents (even with aux pred) and social vanilla PPO all converge to "stop after one goal", for a maximum return of 1.
- With an auxiliary loss, social novices surpass solo agents. The Fig. 4 caption reports that 4 of 5 aux-rec seeds exceed the experts. Outcomes are bimodal, so no confidence intervals are given.
- Novices learn to *wait and let the expert pay the exploration penalty*, then follow it.
- Novices still benefit from imperfect experts.
- Zero-shot transfer with new experts beats solo-trained, imitation-learning and the original experts.
- Always-social training makes novices dependent on experts and worse alone. Switching to mixed solo/social episodes recovers solo performance above solo-only training.
- With no penalty (p=0), social learning does not emerge (App. 7.2).
- Robust to two random-moving distractors (App. 7.3).

**Evaluation methodology** · 5 seeds per condition. Returns are compared across solo, social, aux-pred, aux-rec and behaviour-cloning conditions. Zero-shot transfer uses 95% CIs. Solo vs. social evaluation of the same checkpoint measures dependence.

**Limitations** · Navigation tasks only. Prestige cues are given rather than inferred. Experts and novices share goals. Solo/social mixing was not explored systematically. One run takes about 30 h for 1.5M episodes (375M steps) on a Ryzen 3950x + 2×1080Ti.

**Applicable to GODSEED** ·
- Established: the GRU IPPO baseline should be *expected* not to learn socially. Add a next-observation (or next-egocentric-grid) prediction head as a labelled, ablatable inductive bias. It shapes representations and hardcodes no behaviour.
- Established: social learning needs individual exploration to be costly. GODSEED's death penalty and energy costs provide this, but the size of the cost must be swept.
- Established: mixed exposure (episodes without experts) prevents dependence. Report solo performance of socially trained agents.
- Proposed: visible biological state of neighbours (energy/health in the nearby-agent feature set) is a *naturalistic* prestige cue. It is not designed in the way Ndousse's colour channel is.
- Pitfall: GPU-scale budget (375M steps). On 4 vCPUs, use a much smaller grid or episode count.

**Verification** · Opened: https://arxiv.org/abs/2010.00581 (web.fetch; comments field via curl), https://arxiv.org/html/2010.00581 (full text via curl), https://github.com/kandouss/marlgrid (web.fetch). UNVERIFIED: that the agent/training code (not just the env) is in the marlgrid repo; I only saw the paper's statement and the repo's top level. UNVERIFIED: ICML proceedings volume/pages.

---

### 2. Bhoopchand et al. / Cultural General Intelligence Team (2023). Learning few-shot imitation as cultural transmission

**Citation** · A. Bhoopchand, B. Brownfield, A. Collister, A. Dal Lago, A. Edwards, R. Everett, A. Fréchette, Y. G. Oliveira, E. Hughes, K. W. Mathewson, P. Mendolicchio, J. Pawar, M. Pîslar, A. Platonov, E. Senter, S. Singh, A. Zacherl, L. M. Zhang. *Nature Communications*, published 28 Nov 2023, DOI 10.1038/s41467-023-42875-2 (open access). Preprint arXiv:2203.00715, "Learning Robust Real-Time Cultural Transmission without Human Data", Cultural General Intelligence Team, Mar 2022. **No code**: "unable to release the code … proprietary context". The 2D GoalCycle is in marlgrid.

**Problem formulation** · Train, with RL and no human data, an agent that does *few-shot, within-episode* imitation of a previously unseen expert (including a human) on held-out tasks. It must then *recall* the demonstration after the expert leaves.

**Environment assumptions** · GoalCycle3D (Unity): procedural terrain, obstacles and goal spheres, continuous first-person control, LIDAR observations. The rewarding orders are {σ, σ⁻¹} with n≥4 goals. Correct goal +1, wrong goal −1 (sequence resets), re-entering the same goal 0. Tasks are a product of world × game × co-players. Experts are hard-coded bots. Probe tasks include a human-proxy trajectory replay.

**Architecture** · Encoder → single-layer LSTM (512) unrolled 800 steps → "belief" → MPO policy/value heads plus an attention-loss head. The attention head is two MLP layers (32, 64) predicting the egocentric relative position of co-players from a privileged AVATAR sensor, with an ℓ1 loss. It is used only in training and zeroed when the agent is alone.

**Learning algorithm** · Distributed MPO. "MEDAL-ADR" = Memory, Expert, Dropout, Attention Loss, Automatic Domain Randomisation. ADR over 7 parameters widens task ranges while training CT stays between thresholds 0.75 and 0.85. Expert-dropout schemes: none, full, half, and probabilistic (state flips with probability p).

**Reward design** · Individual task reward only. Transmission emerges because reproducing the expert correlates with return.

**Demonstrated emergent behaviors / key results** · Established:
- Four training phases: explore → follow (CT≈0.75) → remember (CT→1) → independent experimentation (CT→0, score still rising), ending above the bot.
- Ablations over 10 seeds: removing the expert, the memory (LSTM→MLP), or the attention loss each gives 0 score and 0 CT. The no-expert agent becomes "risk-averse" and avoids goals.
- Expert dropout beats always-present experts (ME-AL) on CT.
- ADR beats both a fixed hard distribution and uniform DR in complex worlds.
- Recall persists several 900-step trials after dropout, although training episodes were 1800 steps.
- Two-option test: in 1000 trials, the agent's cycle direction matched the demonstrated direction 100% of the time.
- The agent reproduces *incorrect* demonstrations.
- Probing found a "social neuron" (expert presence) and a "goal neuron".

**Evaluation methodology** · CT = ½(A_full−A_solo)/E + ½(A_half−A_solo)/E on held-out probes. Normalised score: 1 = perfect following, 2 = following plus remembering. In-distribution and ±20% out-of-distribution sweeps. Causal two-action paradigm. Linear probes with interventions.

**Limitations** · A single human demonstrator. Cannot tell path memorisation from order abstraction. Assumes visible experts, controllable dropout, short episodes, no irreversibility, and that the first reward is easy to find. Scripted experts. Large compute: a ~100 h start-up phase before ADR expands.

**Applicable to GODSEED** ·
- Established: adopt the **CT metric** for Exp 5, with *world* as the unit. A_full = naive cohort's survival return with trained experts present, A_half = experts removed mid-life, A_solo = no experts, E = expert return.
- Established: the **two-option paradigm**. Proposed: give GODSEED scenarios two functionally equivalent solutions (e.g., two water-source types or two routes). Train expert populations on different variants and test whether naive cohorts adopt the demonstrated one. This is causal evidence without hardcoding meanings.
- Established: memory and expert dropout are needed. GODSEED's death and range limits supply dropout, but measure it.
- Proposed: a co-player relative-position prediction loss built from simulator ground truth, as a labelled auxiliary condition used in training only.
- Pitfall: scripted experts are privileged policies and allowed only as labelled baselines. GODSEED experts should be *learned* agents.
- Pitfall: naive agents copy bad demonstrations. Vary expert quality.

**Verification** · Opened: https://www.nature.com/articles/s41467-023-42875-2 (web.fetch + full HTML via curl), https://arxiv.org/abs/2203.00715 (web.fetch), https://arxiv.org/html/2203.00715 (curl; not used beyond confirming it exists). UNVERIFIED: Nat. Commun. volume and article number.

---

### 3. Borsa, Piot, Munos & Pietquin (2017/2019). Observational Learning by Reinforcement Learning (brief)

**Citation** · arXiv:1706.06617 (Borsa, Piot, Munos, Pietquin; 20 Jun 2017). The AAMAS 2019 version (Proc. 18th AAMAS, Montréal, May 13–17 2019; proceedings PDF p1117) adds authors N. Heess, S. Liu and L. Hasenclever. No repo found.

**Problem formulation** · Can observational learning come out of plain RL with memory, with no explicit model of the other agent? The teacher appears only as part of the learner's observation, and the learner is only task-rewarded.

**Environment assumptions** · Two-room gridworld with 8 candidate goal corners. The teacher knows the goal, and the learner's view of the goal is occluded or visible. Global top-down view vs. local egocentric window. Curriculum levels up to a 9-room transfer. A fruit task in which the teacher changes colour after eating a good or bad fruit. AAMAS adds MuJoCo: a ball and a quadruped with LIDAR-like raycasts, i.e., different bodies.

**Architecture** · Small conv net + FC, with and without LSTM.

**Learning algorithm** · A3C with entropy regularisation.

**Reward design** · The learner's own task reward only. There is no incentive to follow.

**Demonstrated emergent behaviors / key results** · Established:
- With full information, the teacher has no effect.
- With an occluded goal or a local view, teacher presence improves the learner's policy. The learner seeks out and follows the teacher, and this transfers zero-shot to 9 rooms.
- Without the teacher the learner is "lost" and waits. A masking curriculum (teacher masked with probability 0.25→0.5→0.75→1.0 every 250k steps) yields an independent agent.
- Fruit task: agents with memory learn to wait for the teacher's colour "reaction" instead of gambling.
- In MuJoCo, the quadruped reaches reward sooner with a teacher.

**Evaluation methodology** · Learning curves (steps to goal, cumulative reward) with vs. without the teacher, goal visible vs. hidden.

**Limitations** · Simple scenarios. The teacher has privileged goal access. Dependence has to be removed by hand. Physical interference in MuJoCo.

**Applicable to GODSEED** ·
- Established: information asymmetry is what makes others worth watching. GODSEED's partial 11×11 view and spatially heterogeneous resources create it naturally.
- Established: *outcome cues* on others (the colour reaction) let learners avoid risky trials. Proposed: make neighbours' energy and health changes observable.
- Established: annealed masking is a cheap anti-dependence curriculum. Proposed: use it only as a labelled training-protocol condition.

**Verification** · Opened: https://arxiv.org/abs/1706.06617, https://arxiv.org/html/1706.06617 (curl), https://www.ifaamas.org/Proceedings/aamas2019/pdfs/p1117.pdf (web.fetch + pdftotext). UNVERIFIED: whether the grid teacher was scripted or trained (MuJoCo's second-phase teacher was "previously trained").

---

### 4a. Tomasello, Kruger & Ratner (1993) "Cultural learning" and Tomasello (1999) *The Cultural Origins of Human Cognition*

**Citation** · Tomasello M, Kruger AC, Ratner HH. Cultural learning. *Behavioral and Brain Sciences* 16(3):495–511, Sept 1993 (target article; commentaries follow), DOI 10.1017/S0140525X0003123X. Tomasello M. *The Cultural Origins of Human Cognition*. Harvard University Press, 1999 (the HUP page lists the paperback edition dated 03/02/2001).

**Problem formulation** · What distinguishes human cultural learning from other social learning, and why does it support cumulative cultural evolution?

**Environment assumptions** · N/A (theory, developmental and comparative evidence).

**Architecture** · N/A. The cognitive prerequisites are the concepts of intentional, mental and reflective agents.

**Learning algorithm** · Theory: cultural learning = social learning in which perspective-taking/intersubjectivity is central. It comes in three ontogenetic forms: imitative → instructed → collaborative learning.

**Reward design** · N/A.

**Demonstrated emergent behaviors / key results** · Established (BBS abstract): cultural learning gives a transmission fidelity "not possible in other forms of social learning", "thereby providing the psychological basis for cultural evolution". The supporting evidence compares typical children, autistic children, and wild vs. enculturated chimpanzees. The 1999 book (publisher description) roots human symbol-based culture in shared attention, understanding others' intentions, and imitating *intended* actions, which produce a "ratchet effect" over historical time.

**Evaluation methodology** · Comparative and developmental behavioural studies (reviewed).

**Limitations** · Built around human cognition. It does not specify a mechanism usable in RL. Its strong human-uniqueness claims are disputed (see 6a).

**Applicable to GODSEED** ·
- Established (conceptual): the bar for "culture" is *high-fidelity transmission*, not just behavioural similarity. GODSEED must measure fidelity, e.g. naive cohorts' action/route distributions matching demonstrators' specific variants (two-option design).
- Proposed: distinguish *imitation* (copying the action process) from *emulation* (reproducing environmental outcomes) and *local enhancement* (being drawn to places). GODSEED's GRU agents observe positions and environment state, not action labels, so most transmission will likely be emulation or local enhancement. Report it as such.
- Pitfall: do not label convergent foraging as culture without fidelity and naive-control tests.

**Verification** · Opened: https://www.cambridge.org/core/journals/behavioral-and-brain-sciences/article/cultural-learning/C1CB7EA0CF7D53D14AA31633D7AF82BF (web.fetch + curl; abstract and metadata), https://www.hup.harvard.edu/books/9780674005822 (web.fetch). UNVERIFIED: full text of either work. Claims are limited to the abstract and the publisher description.

---

### 4b. Tennie, Call & Tomasello (2009). Ratcheting up the ratchet: on the evolution of cumulative culture

**Citation** · Tennie C, Call J, Tomasello M. *Phil. Trans. R. Soc. B* 364(1528):2405–2415, 27 Aug 2009. DOI 10.1098/rstb.2009.0052. PMC2865079.

**Problem formulation** · Do chimpanzee and human culture rest on the same mechanisms? Why does only human culture accumulate?

**Environment assumptions** · N/A (review and theory).

**Architecture** · N/A.

**Learning algorithm** · Contrasts *product-oriented* copying (emulation) with *process-oriented* copying (imitation), and adds teaching, conformity and normative sanctions.

**Reward design** · N/A.

**Demonstrated emergent behaviors / key results** · Established (abstract): chimpanzee traditions are population-level biases *within the species' existing repertoire*, the **zone of latent solutions**. They arise from founder effects, individual learning and mostly product-oriented copying. Human culture accumulates modifications (the **ratchet effect**) because (i) human social learning is more process-oriented and (ii) cooperation brings active teaching, conformity motivations and sanctions against non-conformity.

**Evaluation methodology** · Synthesis of comparative experiments.

**Limitations** · Human-uniqueness framing. Later work (6a) reports core-criteria CCE in pigeons.

**Applicable to GODSEED** ·
- Established (criterion): **the ZLS control is mandatory.** If naive, independently initialised agents *without* experts reach the skill within the same lifetime/experience budget, its spread is not cumulative culture. This is exactly the "compare with controls without experts" arm of Exp 5.
- Proposed: score each candidate skill by a *latent-solution index* = P(naive-solo cohort discovers skill within T steps). Claim cultural accumulation only for skills with near-zero solo discovery that persist after experts are removed.
- Proposed: conformity and teaching are not rewarded in GODSEED and should not be. If they appear, they are emergent results, not design.

**Verification** · Opened: https://royalsocietypublishing.org/doi/10.1098/rstb.2009.0052 (web.fetch; landing page only), https://pmc.ncbi.nlm.nih.gov/articles/PMC2865079/ (web.fetch; abstract, keywords, introduction start), Europe PMC REST metadata (curl). UNVERIFIED: body-text details beyond the abstract.

---

### 5a. Kirby, Cornish & Smith (2008). Cumulative cultural evolution in the laboratory: an experimental approach to the origins of structure in human language

**Citation** · Kirby S, Cornish H, Smith K. *PNAS* 105(31):10681–10686, 5 Aug 2008. DOI 10.1073/pnas.0707835105. PMC2504810.

**Problem formulation** · Can cultural transmission alone (iterated learning) produce adaptive linguistic structure, "design without a designer", in humans?

**Environment assumptions** · Diffusion (transmission) chains of human participants learning an "alien" language: strings paired with pictures of coloured, moving shapes (27 items at generation 0). Each learner trains on a random SEEN half and is then tested on all items, including UNSEEN ones. Their output becomes the next learner's input. Experiment 1: 4 chains × 10 generations. Experiment 2: the same, but the SEEN set is *filtered* so that each string maps to only one meaning, removing homonyms. This is an artificial stand-in for an expressivity pressure.

**Architecture** · N/A (human learners).

**Learning algorithm** · Human memorisation and generalisation, without intention to design.

**Reward design** · None for structure. Participants try to reproduce what they saw.

**Demonstrated emergent behaviors / key results** · Established:
- Exp 1: transmission error falls significantly (mean decrease 0.748, SD 0.147, t(3)=8.656, P<0.002). The number of distinct words collapses (e.g., 27 → single digits). Languages become *systematically underspecified* (e.g., "tuge" = horizontal motion, "poi" = spiralling), which lets learners label unseen items.
- Exp 2: the word count stays high and **compositional** morphology emerges (meaningful substrings recombined).
- Structure is measured as the correlation between signal edit distances and meaning distances, against a Monte-Carlo baseline.

**Evaluation methodology** · Normalised Levenshtein transmission error between adjacent generations, plus a Monte-Carlo-tested meaning–signal distance correlation (compositionality / topographic measure).

**Limitations** · Adults, small chains, an artificial filter in place of real communication, single-feature meaning spaces.

**Applicable to GODSEED** ·
- Established: structure comes from *bottleneck + expressivity*. Learnability pressure alone gives degenerate signalling.
- Proposed: in Exp 2 and later Exp 5, compute **topographic similarity** between symbol-emission contexts (e.g., local resource or threat features) and symbol sequences, per world and across generations.
- Proposed: treat death and birth as the bottleneck. Newborns (fresh random init) must induce the symbol system from limited exposure to living neighbours. Track transmission error between dead demonstrators and newborn learners.
- Pitfall: in a Darwinian or Lamarckian regime where offspring inherit weights, symbol meaning travels through the genome or weights. That is not iterated *cultural* learning.

**Verification** · Opened: https://www.pnas.org/doi/10.1073/pnas.0707835105 (web.fetch, first ~10k chars), https://kennysmithed.github.io/publications/kirby_08_cumulative.pdf (author-hosted PDF, curl + pdftotext; numbers taken from here). https://pmc.ncbi.nlm.nih.gov/articles/PMC2504810/ was also opened with web.fetch, but its content was not used. UNVERIFIED: none of the figures quoted above.

---

### 5b. Iterated-learning reviews: Kirby, Griffiths & Smith (2014); Kirby, Tamariz, Cornish & Smith (2015)

**Citation** · Kirby S, Griffiths TL, Smith K. Iterated learning and the evolution of language. *Current Opinion in Neurobiology* (2014; published online 2014-07-23), DOI 10.1016/j.conb.2014.07.014. Kirby S, Tamariz M, Cornish H, Smith K. Compression and communication in the cultural evolution of linguistic structure. *Cognition* 141 (2015) 87–102, DOI 10.1016/j.cognition.2015.03.016 (CC BY).

**Problem formulation** · How does iterated learning shape language, and which pressures produce compositional structure?

**Environment assumptions** · Agent-based simulations, Bayesian models, and human lab experiments. 2015: chains of *pairs* (new naive pair each generation) vs. *closed groups* (the same pair retrained on its own output). Meanings: 12 items (3 shapes × 4 fills). 4 chains and 6 closed groups, each run for 6 generations.

**Architecture** · 2015 model: Bayesian rational learners with a simplicity (compressibility) prior over grammars. The communicative-pressure parameter c sets the strength of the expressivity pressure.

**Learning algorithm** · Bayesian inference (sample hypothesis ∝ P(h|d)), then interaction. 2014 reviews the Griffiths & Kalish result: when learners *sample* from the posterior, chains converge to the prior.

**Reward design** · Experiments: communication success, measured as successful hearer identifications (maximum 48 per generation in 2015).

**Demonstrated emergent behaviors / key results** · Established:
- 2015 predicts and confirms: chains with no communicative pressure → degenerate languages; closed groups with communication → holistic but expressive; chains with communication → structured (compositional). "A pressure for expressivity or compressibility alone does not lead to the emergence of structure."
- 2014: the learning bottleneck drives compositionality; iterated learning makes cultural evolution amplify learner biases.

**Evaluation methodology** · Transmission error, structure (meaning–form correlation), communicative success, model–experiment comparison.

**Limitations** · Small meaning spaces and short chains. The Bayesian prior is assumed rather than learned.

**Applicable to GODSEED** ·
- Established: the **chain vs. closed-group manipulation** maps onto GODSEED turnover. Low mortality and no births ≈ closed group; steady replacement ≈ chain.
- Proposed: an Exp 2 extension sweeps birth/death rate while holding population size fixed, and measures topographic similarity, CT-style transmission, and intervention sensitivity (message shuffling / channel removal).
- Proposed: "convergence to the prior" warns that GRU inductive biases plus turnover may produce structure *regardless of* function. Shuffled-channel controls distinguish functional from bias-driven regularity.

**Verification** · Opened: https://doi.org/10.1016/j.conb.2014.07.014 (web.fetch; abstract + first sections), https://doi.org/10.1016/j.cognition.2015.03.016 (web.fetch), https://dspace.stir.ac.uk/bitstream/1893/22564/1/Kirby%20et%20al_Cognition_2015.pdf (curl + pdftotext). UNVERIFIED: the 2014 volume/page numbers (I believe vol. 28, pp. 108–114) and its later sections.

---

### 5c. Ren, Guo, Labeau, Cohen & Kirby (2020). Compositional Languages Emerge in a Neural Iterated Learning Model

**Citation** · Yi Ren, Shangmin Guo, Matthieu Labeau, Shay B. Cohen, Simon Kirby. ICLR 2020. arXiv:2002.01365. OpenReview HkePNpVKPB. Code: https://github.com/Joshua-Ren/Neural_Iterated_Learning (PyTorch, MIT).

**Problem formulation** · Make compositional emergent languages more likely among neural agents in a Lewis referential game, using neural iterated learning (NIL).

**Environment assumptions** · Objects with N_a attributes × N_v values. Fixed-length discrete messages over a meaningless vocabulary. The listener picks the target among candidates.

**Architecture** · Speaker "Alice": MLP → LSTM encoder → softmax tokens. Listener "Bob": LSTM decoder plus MLP candidate embeddings, scored by dot product.

**Learning algorithm** · Each generation re-initialises the agents. (1) *Learning phase*: Alice is pre-trained by cross-entropy on the previous generation's object→message data D_i for I_a steps; Bob is pre-trained with REINFORCE against Alice for I_b steps. (2) *Interacting phase*: both play for I_g rounds with REINFORCE. (3) *Transmitting phase*: Alice labels all objects to form D_{i+1}.

**Reward design** · Game success only. Nothing rewards compositionality.

**Demonstrated emergent behaviors / key results** · Established:
- High-ρ (topographic similarity) languages are learned faster by both speaker and listener (ρ=1 vs. a permuted ρ=0.21 language).
- Because of this speed advantage, *limited* pre-training (I_a, I_b in an "interval of advantage") amplifies ρ generation after generation. No-reset training gives the lowest ρ.
- Validation (held-out object) accuracy correlates with ρ (r=0.928, p=3.8e-104).
- Resetting both agents is best.

**Evaluation methodology** · ρ = correlation of object distance (negative cosine) with message Levenshtein distance. Game accuracy, held-out accuracy, 10 seeds.

**Limitations** · Referential game only. The supervised imitation phase is an explicit transmission channel. Results are sensitive to I_a/I_b.

**Applicable to GODSEED** ·
- Established: **resetting agents beats continual training** for protocol structure. GODSEED's slot reuse after death *is* a reset, provided the newborn gets fresh random weights and a zeroed GRU state.
- Established: the bottleneck must be *partial*. Too much exposure reproduces the old language exactly; too little loses it.
- Proposed: newborn exposure (comm range, lifespan) is the GODSEED analogue of I_a.
- Pitfall: NIL's supervised pre-training on predecessor messages is an explicit imitation rule. In GODSEED it would have to be a separately labelled "cultural-regime" condition, never the default.

**Verification** · Opened: https://arxiv.org/abs/2002.01365, https://arxiv.org/html/2002.01365 (curl), https://openreview.net/forum?id=HkePNpVKPB (web.fetch; ICLR 2020 decision), https://github.com/Joshua-Ren/Neural_Iterated_Learning (web.fetch).

---

### 6a. Mesoudi & Thornton (2018). What is cumulative cultural evolution?

**Citation** · Mesoudi A, Thornton A. *Proc. R. Soc. B* 285(1880):20180712, June 2018. DOI 10.1098/rspb.2018.0712. PMC6015846.

**Problem formulation** · Resolve ambiguous definitions of CCE with necessary-and-sufficient *core* criteria plus *extended* criteria seen in humans.

**Environment assumptions** · N/A (review of models, animal studies and human studies).

**Architecture** · N/A.

**Learning algorithm** · N/A.

**Reward design** · N/A. "Fitness" is any performance proxy for genetic or cultural fitness.

**Demonstrated emergent behaviors / key results** · Established, the **core criteria**:
- (i) a change in behaviour, typically through asocial learning;
- (ii) transfer of the change by social learning;
- (iii) improved performance (a fitness proxy);
- (iv) repetition of (i)–(iii) producing *sequential improvement*.

**Extended criteria**: functional dependence, diversification into lineages, recombination across lineages, cultural exaptation, and cultural niche construction.

Further established points:
- Henrich's Tasmanian model meets all core criteria and none of the extended ones.
- Only two non-human studies (birds) satisfy all core criteria. Sasaki & Biro's pigeon *replacement chains* (the most experienced bird replaced by a naive one over five "generations") ended with shorter routes than lone-bird or fixed-pair controls.
- Core CCE *reduces* uncertainty toward a single optimum. The extended criteria *increase* the design space, which is the source of open-endedness.

**Evaluation methodology** · Classifies the literature against the criteria (ESM tables S1–S4).

**Limitations** · Fitness proxies are hard to define. There is no consensus on the cognitive prerequisites.

**Applicable to GODSEED** ·
- Established: use criteria (i)–(iv) as the **acceptance test for Exp 5**. (i) a behavioural innovation is detected in some lineage; (ii) naive, independently initialised agents acquire it faster or more often *with* demonstrators than ZLS controls without them; (iii) survival or energy improves; (iv) the gain compounds over ≥3 replacement generations, beyond a single-lifetime control with equal experience.
- Established: the **replacement-chain design with lone and fixed-group controls** is a direct template for GODSEED slot reuse.
- Proposed: extended criteria (diversification across worlds; dependence between skills, e.g., tool → resource) are stretch goals. Do not claim them without lineage tracking.

**Verification** · Opened: https://royalsocietypublishing.org/doi/10.1098/rspb.2018.0712 (web.fetch; section headings), https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6015846/fullTextXML (full text via curl).

---

### 6b. Mesoudi (2011). *Cultural Evolution: How Darwinian Theory Can Explain Human Culture and Synthesize the Social Sciences*

**Citation** · Alex Mesoudi. University of Chicago Press, 2011, 280 pp.

**Problem formulation** · Human culture as a Darwinian process with variation, competition (selection) and inheritance. A synthesis of the social sciences.

**Environment assumptions** · N/A (book). It covers modelling, lab experiments, archaeology and ethnography.

**Architecture** · N/A.

**Learning algorithm** · N/A. Population-level cultural dynamics.

**Reward design** · N/A.

**Demonstrated emergent behaviors / key results** · Established (publisher description only): culture exhibits "the key Darwinian mechanisms of variation, competition, and inheritance". Methods from different disciplines complement one another.

**Evaluation methodology** · N/A.

**Limitations** · Not read beyond the publisher page.

**Applicable to GODSEED** ·
- Proposed: frame GODSEED's cultural regime as a *separate inheritance channel*. Variation = individual RL exploration, selection = differential survival or copying, inheritance = social learning by naive agents. Instrument all three separately from genetic (weight) inheritance in the Darwinian and Lamarckian regimes.

**Verification** · Opened: https://press.uchicago.edu/ucp/books/book/chicago/C/bo8787504.html (web.fetch). UNVERIFIED: all book content beyond the publisher blurb.

---

### 7. Boyd & Richerson (1985) and Henrich (2004). Demography and cultural evolution: the Tasmanian case (brief)

**Citation** · Boyd R, Richerson PJ. *Culture and the Evolutionary Process*. University of Chicago Press, 1985. Henrich J. Demography and cultural evolution: how adaptive cultural processes can produce maladaptive losses — the Tasmanian case. *American Antiquity* 69(2):197–214, April 2004. DOI 10.2307/4128416.

**Problem formulation** · Henrich: how can the same social-learning processes produce both adaptive cultural evolution and *loss* of complex skills? Boyd & Richerson: a Darwinian theory of cultural transmission (dual inheritance).

**Environment assumptions** · A formal model. Learners copy the most skilled member of the previous generation imperfectly, with occasional improvements from "lucky guesses or errors" (as summarised by Mesoudi & Thornton 2018). The effective population is the size of the interacting pool of social learners.

**Architecture** · N/A.

**Learning algorithm** · Analytic model of success-biased copying under noisy inference.

**Reward design** · N/A. Skill level z is the fitness proxy.

**Demonstrated emergent behaviors / key results** · Established (abstract): over about 8,000 years Tasmania lost bone tools, cold-weather clothing, hafted tools, nets, fishing spears and other technologies. A sudden drop in effective population size, when rising seas isolated Tasmania, could have kept simple skills stable or improving while complex skills deteriorated and some disappeared.

**Evaluation methodology** · Analytic results compared with the archaeological and ethnohistorical record.

**Limitations** · A single-trait model. The demographic explanation is debated (UNVERIFIED: specific critiques not read).

**Applicable to GODSEED** ·
- Established (theory): accumulation requires enough social learners. Proposed: treat population size and communication/perception radius (which set the *effective* population) as Exp 5 factors, and report losses as well as gains.
- Pitfall: CPU budgets push toward small populations, where theory predicts loss of complex skills. A negative cultural result in small worlds may be demographic rather than architectural.

**Verification** · Opened: https://www.cambridge.org/core/journals/american-antiquity/article/demography-and-cultural-evolution-how-adaptive-cultural-processes-can-produce-maladaptive-lossesthe-tasmanian-case/8CD08CC61E6FACF59EC02659B2BDA43C (web.fetch + curl; abstract, volume and DOI), https://press.uchicago.edu/ucp/books/book/chicago/C/bo5970597.html (web.fetch; table-of-contents fragments only). UNVERIFIED: Henrich's model equations (the summary comes from Mesoudi & Thornton 2018) and all Boyd & Richerson content.

---

### 8a. Leibo, Hughes, Lanctot & Graepel (2019). Autocurricula and the Emergence of Innovation from Social Interaction: A Manifesto for Multi-Agent Intelligence Research

**Citation** · Joel Z. Leibo, Edward Hughes, Marc Lanctot, Thore Graepel. arXiv:1903.00742 (v2, 11 Mar 2019). Correction to the brief: the authors are Leibo et al., not Perez et al.

**Problem formulation** · The "problem problem": hand-engineering ever more environments does not scale. Multi-agent systems may generate their own challenges.

**Environment assumptions** · N/A (position paper).

**Architecture** · N/A.

**Learning algorithm** · Concepts. **Autocurriculum** = a self-generated sequence of challenges from coupled adaptation. **Exogenous** challenges come from competition between units at the same level; **endogenous** challenges from miscoordination among a unit's subunits (e.g., social dilemmas).

**Reward design** · N/A.

**Demonstrated emergent behaviors / key results** · Proposed by the authors:
- Autocurricula can be *cyclic* (rock-paper-scissors) and fail to accumulate. Self-play practice counters this by playing against diverse past opponents.
- Humans' long cultural memory may avoid cycles.
- Two feedback loops: the cumulative culture loop (population size ↔ cultural effectiveness) and the self-domestication loop.

**Evaluation methodology** · N/A.

**Limitations** · No experiments.

**Applicable to GODSEED** ·
- Proposed: monitor for **cyclic dynamics** across generations (behaviour repertoires recurring), not only for monotone improvement.
- Proposed: PBT plus an archive of past policies as co-players resembles the remedy the authors recommend for cycles.
- Proposed: the cumulative-culture loop predicts that population growth and cultural gain reinforce each other. GODSEED can test this when carrying capacity is allowed to vary.

**Verification** · Opened: https://arxiv.org/abs/1903.00742 (web.fetch), https://arxiv.org/html/1903.00742 (curl).

---

### 8b. Cook, Lu, Hughes, Leibo & Foerster (2024). Artificial Generational Intelligence: Cultural Accumulation in Reinforcement Learning

**Citation** · Jonathan Cook, Chris Lu, Edward Hughes, Joel Z. Leibo, Jakob Foerster. NeurIPS 2024. arXiv:2406.00392 (v2, 28 Oct 2024). Code: https://github.com/FLAIROx/cultural-accumulation (JAX/PureJaxRL lineage; folders include goal_seq/, with Memory Sequence and TSP added).

**Problem formulation** · Achieve *cultural accumulation*, defined as learning spread over G generations beating a single lifetime with the same total experience: R_T(π_G | f(π_{G−1}…)) > R_{G·T}(π_1). Each generation learns alongside a *static* previous generation, which it sees only through observation.

**Environment assumptions** · Memory Sequence (digit-sequence inference, ±1 reward). Goal Sequence: a 7×7 grid, 3 goal types, a 3×3 egocentric view of 4 symbolic channels, actions forward/left/right, ±1 per goal, a non-repeating sequence. Partially observable TSP.

**Architecture** · S5 state-space-model memory, with a CNN encoder for Goal Sequence and MLPs for the others.

**Learning algorithm** · PPO.
- **In-context**: RL² meta-training with a noisy oracle that sees the full state. Noise is injected through corrupted privileged information. The oracle is visible with probability p_obs, annealed across trials. At test time the best agent of the previous generation, with its internal state reset each trial, replaces the oracle.
- **In-weights**: each generation is trained from *random init* with the previous generation present on a step with probability p_obs, annealed linearly over training. Optionally the final layers are reset.

**Reward design** · Task reward only. The policy-gradient loss is unchanged and there is no imitation term.

**Demonstrated emergent behaviors / key results** · Established:
- In-context accumulation beats single-lifetime RL² on all three tasks, and on Memory Sequence goes beyond the noisy oracles.
- Accumulation *degrades when oracles are too accurate* (over-reliance) and also when they are too random.
- Later generations are slightly over-reliant on the last trials.
- In-weights: after one generation, accumulating agents beat single-lifetime training of equal duration (5 generations' worth on Memory Sequence). This counters primacy bias, and adding resets compounds the gains.
- Goal Sequence beats a continuous run equal to 4 accumulation steps.
- 10 seeds with standard error.
- Selective social learning: on Memory Sequence the whole previous generation is observable (App. C).

**Evaluation methodology** · Held-out environment instances. Single-lifetime baselines matched on total experience (episodes of one-generation and all-generation length).

**Limitations** · Selecting the best of the previous generation is an *external* mechanism. Annealing schedules are hand-set. Tasks are small and single-agent apart from the observed predecessor.

**Applicable to GODSEED** ·
- Established: the **in-weights algorithm is the closest existing template for the Exp 5 "strong cultural experiment"**: train generation g from random init next to frozen generation g−1; anneal exposure; compare with a single-lifetime equal-budget control and with a no-predecessor control; repeat over generations.
- Established: it is CPU-feasible (small grids, JAX, PPO).
- Established: imperfect demonstrators make better teachers than perfect ones. Vary expert noise.
- Proposed: replace the external best-of-generation selection with GODSEED's natural selection (survivors are the ones observed) and with prestige cues from observable energy.
- Pitfall: in-context accumulation reuses the same meta-trained θ for every generation. That is acceptable as *knowledge* transmission but must be reported separately from in-weights culture.

**Verification** · Opened: https://arxiv.org/abs/2406.00392 (web.fetch), https://arxiv.org/html/2406.00392 (curl), https://proceedings.neurips.cc/paper_files/paper/2024/hash/6df3a719d99bd2479c04114d357003d0-Abstract-Conference.html (web.fetch), https://github.com/FLAIROx/cultural-accumulation (web.fetch). UNVERIFIED: README run instructions and whether the in-context code is in the public repo.

---

### Added essential works

#### A1 (added). Caldwell & Millen (2008). Experimental models for testing hypotheses about cumulative cultural evolution

**Citation** · Caldwell CA, Millen AE. *Evolution and Human Behavior* (2008), DOI 10.1016/j.evolhumbehav.2007.12.001. Accepted version at STORRE (Stirling).

**Problem formulation** · Show CCE in the lab and make it testable.

**Environment assumptions** · "Microsocieties" of humans building paper aeroplanes (distance) and spaghetti towers (height).

**Architecture** · N/A.

**Learning algorithm** · **Replacement method**: generational succession simulated by repeatedly removing and replacing participants within groups.

**Reward design** · Task performance only.

**Demonstrated emergent behaviors / key results** · Established (abstract): information accumulates, so later generations produce more successful designs than earlier ones. Mesoudi & Thornton (2018) add that designs grew more similar within chains than between them.

**Evaluation methodology** · Performance by generation within groups.

**Limitations** · Short chains. Humans can communicate intentionally.

**Applicable to GODSEED** ·
- Established (design): GODSEED's death plus slot reuse *is* the replacement method. Proposed: a scheduled-replacement condition (e.g., replace the oldest agent every K ticks with a naive random-init agent), with a fixed-membership control and a lone-learner control.

**Verification** · Opened: https://doi.org/10.1016/j.evolhumbehav.2007.12.001 (web.fetch; metadata), https://dspace.stir.ac.uk/handle/1893/899 (curl; abstract). UNVERIFIED: volume/pages and all numerical results.

#### A2 (added). Derex, Beugin, Godelle & Raymond (2013). Experimental evidence for the influence of group size on cultural complexity

**Citation** · *Nature* 503:389–391 (2013). DOI 10.1038/nature12774.

**Problem formulation** · Test Henrich's prediction that population size limits cultural complexity.

**Environment assumptions** · A dual-task computer game with a simple and a complex cultural trait, played by groups of different sizes.

**Architecture** · N/A.

**Learning algorithm** · Human social and individual learning across sessions.

**Reward design** · Game score.

**Demonstrated emergent behaviors / key results** · Established (abstract): larger groups maintained higher cultural complexity, with less deterioration, more frequent improvements to existing traits, and more often preserved diversity of traits. Shrinking group size can produce maladaptive losses.

**Evaluation methodology** · Comparison across group sizes.

**Limitations** · Lab game. Human participants.

**Applicable to GODSEED** ·
- Established: group size is a causal factor, so Exp 5 must hold population size constant across arms or vary it deliberately.
- Proposed: a population-size sweep run on CPU with small worlds, using independent worlds as the experimental unit.

**Verification** · Opened: https://www.nature.com/articles/nature12774 (web.fetch + curl; abstract, figure titles). UNVERIFIED: the specific group sizes and effect sizes (behind the paywall).

#### A3 (added). Laland (2004). Social learning strategies

**Citation** · Kevin N. Laland. *Learning & Behavior* (published Feb 2004). DOI 10.3758/BF03196002.

**Problem formulation** · When and from whom should animals copy?

**Environment assumptions** · N/A (review of theory and evidence).

**Architecture** · N/A.

**Learning algorithm** · Strategies predicted by theory: *copy when uncertain*, *copy the majority*, *copy if better*, and others.

**Reward design** · N/A.

**Demonstrated emergent behaviors / key results** · Established (abstract): social learning "cannot be indiscriminate". Strategies may be organised hierarchically, used after unlearned and asocial strategies fail and before innovation.

**Evaluation methodology** · Review of animal and human data.

**Limitations** · Not an RL mechanism.

**Applicable to GODSEED** ·
- Proposed: measure *selective* social learning in naive cohorts. Do they follow high-energy rather than low-energy neighbours (copy-if-better / prestige)? Do they rely more on neighbours in novel or volatile resource regimes (copy-when-uncertain)?
- Proposed: these are diagnostics, never reward terms.

**Verification** · Opened: https://link.springer.com/article/10.3758/BF03196002 (web.fetch; abstract). UNVERIFIED: volume and pages, and the body text.

---

### Mapping to GODSEED Experiment 5, the "strong cultural experiment" (Proposed, synthesised from the works above)

1. **Skilled population.** Train a population to a measurable skill (e.g., a survival behaviour with a low latent-solution index). Freeze it as demonstrators (Cook in-weights; CGI experts, but learned rather than scripted).
2. **Naive cohort.** Add agents with *independent random initialisation*: their own parameters (no sharing with experts), a zeroed GRU state on birth or slot reuse, and no Lamarckian or Darwinian weight inheritance.
3. **Controls.** (a) A naive cohort alone, the ZLS control (Tennie). (b) A naive cohort with non-expert or random-policy co-players, matching density and controlling for local enhancement (Ndousse distractors). (c) A single-lifetime learner with equal total experience (Cook).
4. **Expert removal.** Remove experts mid-life and at generation boundaries. Compute CT = ½(A_full−A_solo)/E + ½(A_half−A_solo)/E per world (Bhoopchand).
5. **Two-option fidelity test.** Experts trained on variant A or B of a functionally equivalent solution. Measure the share of naive behaviour matching the demonstrated variant (Bhoopchand; Horner et al. diffusion chains, as cited by Kirby 2008).
6. **Generations.** Replacement chains over ≥3 generations, each new cohort learning only from the previous one. Test core criteria (i)–(iv) (Mesoudi & Thornton) and check for loss as well as gain (Henrich; Derex).
7. **Statistics.** The unit is the independent world or run, not the agent. Expect bimodal seed outcomes (Ndousse), so report per-seed distributions rather than only means ± CI.

---

### References (Part E)
- https://arxiv.org/abs/2010.00581
- https://arxiv.org/html/2010.00581
- https://github.com/kandouss/marlgrid
- https://www.nature.com/articles/s41467-023-42875-2
- https://arxiv.org/abs/2203.00715
- https://arxiv.org/html/2203.00715
- https://arxiv.org/abs/1706.06617
- https://arxiv.org/html/1706.06617
- https://www.ifaamas.org/Proceedings/aamas2019/pdfs/p1117.pdf
- https://www.cambridge.org/core/journals/behavioral-and-brain-sciences/article/cultural-learning/C1CB7EA0CF7D53D14AA31633D7AF82BF
- https://www.hup.harvard.edu/books/9780674005822
- https://royalsocietypublishing.org/doi/10.1098/rstb.2009.0052
- https://pmc.ncbi.nlm.nih.gov/articles/PMC2865079/
- https://www.pnas.org/doi/10.1073/pnas.0707835105
- https://kennysmithed.github.io/publications/kirby_08_cumulative.pdf
- https://pmc.ncbi.nlm.nih.gov/articles/PMC2504810/
- https://doi.org/10.1016/j.conb.2014.07.014
- https://doi.org/10.1016/j.cognition.2015.03.016
- https://dspace.stir.ac.uk/bitstream/1893/22564/1/Kirby%20et%20al_Cognition_2015.pdf
- https://arxiv.org/abs/2002.01365
- https://arxiv.org/html/2002.01365
- https://openreview.net/forum?id=HkePNpVKPB
- https://github.com/Joshua-Ren/Neural_Iterated_Learning
- https://royalsocietypublishing.org/doi/10.1098/rspb.2018.0712
- https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6015846/fullTextXML
- https://press.uchicago.edu/ucp/books/book/chicago/C/bo8787504.html
- https://www.cambridge.org/core/journals/american-antiquity/article/demography-and-cultural-evolution-how-adaptive-cultural-processes-can-produce-maladaptive-lossesthe-tasmanian-case/8CD08CC61E6FACF59EC02659B2BDA43C
- https://press.uchicago.edu/ucp/books/book/chicago/C/bo5970597.html
- https://arxiv.org/abs/1903.00742
- https://arxiv.org/html/1903.00742
- https://arxiv.org/abs/2406.00392
- https://arxiv.org/html/2406.00392
- https://proceedings.neurips.cc/paper_files/paper/2024/hash/6df3a719d99bd2479c04114d357003d0-Abstract-Conference.html
- https://github.com/FLAIROx/cultural-accumulation
- https://doi.org/10.1016/j.evolhumbehav.2007.12.001
- https://dspace.stir.ac.uk/handle/1893/899
- https://www.nature.com/articles/nature12774
- https://link.springer.com/article/10.3758/BF03196002
