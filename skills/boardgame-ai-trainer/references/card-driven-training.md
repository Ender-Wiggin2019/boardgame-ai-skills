# Cross-Cutting Training Guide: Card-Driven Games

Use this guide alongside your selected archetype recipe whenever training an AI for a game with a substantial unique card/tile pool (deck-builders, card-driven Eurogames, multi-player auto-battlers, TCGs, or combinatorial card games).

---

## 1. Network & Action-Head Design: Entity-Set Transformer + Dynamic Candidate Scoring

Avoid fixed-dimension one-hot action masks over every possible `(card, target)` pair—they waste capacity on mostly-illegal logits and break whenever new cards are added.

### Standard Scalable Pattern
1. **Input Tokenization**:
   - Every visible entity (each card in hand, market/display card, active unit/building/tableau card, passive relic/tech, opponent summary, global state) becomes one token:
     `Token = Type_Emb + CardID_Emb + StaticAttrs + DynamicContext [+ RuleText_Emb]`.
   - Include **engine-precomputed deterministic public consequences** directly in entity/candidate features (effective costs, post-modifier damage/defense, requirement checks, immediate VP/income delta, end-of-turn survival preview).
2. **Backbone (Match Scale on Day 1—No Throwaway Feature Rewrites)**:
   - On compact fixed boards (`<=300` inputs), **stay on `<30 KB` NNUE or `~500K` norm-free MLP permanently**—do NOT migrate to a Transformer!
   - On multi-entity Euros (`50–300` objects), build the **lossless Atomic Entity Table + raw `asinh` skip** (`1–2L`, `d=64–128`, `~1.5–3M`) directly on Day 1 instead of wasting weeks engineering flat MLP features only to throw them away later.
   - Reserve deep **Entity-Set Transformers** (`d=256–384`, `6–8L`, `5–40M`) strictly for massive `250–10,000+` dynamic card pools (`T4B`).
3. **Action Space (Prefer Factored Command Grammar Over Lossy Proposers)**:
   - When you control the rules engine (most board/Euro games), **factor turn commands into rule-masked words emitted in one forward pass** (100% legal coverage, zero lossy truncation, 4× speed)—this replaces 2-level BC action proposers completely.
   - For massive variable card targets (`T4B`), use a **Dynamic Candidate Scorer** binding candidate tokens to referenced entities. Only prepend a **2-level Hierarchical Action Proposer** as a fallback when an external closed-source binary literally forbids factoring actions.

---

## 2. Three-Lever Variance Reduction Against Draw-Order Luck

Shuffle/draw randomness creates huge gradient variance in card games. Combine these three levers:

1. **Strict Viewer-Safe Policy Boundary + Automated Probe**:
   - Policy never sees true deck order (emit own draw pile sorted by card ID / counts), hidden opponent hands, or RNG seeds.
   - Assert `max_abs_diff(policy_logits_normal, policy_logits_zeroed_privileged) == 0.0` in CI and training sanity checks.
2. **Asymmetric Privileged Critic (CTDE — Opt-In for Extreme Variance Only)**:
   - **Skip `PrivCritic` by default on 40–150-step numeric-VP Euros** (rules-settled points + 512–1,024-table batched PPO already yield clean gradients with one viewer-safe value head).
   - Opt in strictly for **400–1,000-step `T4B` deck-builders/TCGs** or **Mahjong-scale draw variance** where advantage variance measurably blocks learning; never export `PrivCritic` to inference.
3. **Common Random Numbers (CRN — Use Where It Actually Pays)**:
   - Reserve **Common-Deal CRN** for **Evaluation** (paired duplicate deals) and **Stage-2B Counterfactual Policy-Gradient Refinement** (rolling out `K<=8` competing candidates on the exact same reshuffled deal). You do **not** need complex 35/65 GRPO-GAE seed-coupling inside Stage-1 main self-play once batched search-free PPO hits 50k–250k+ games/hr.

---

## 3. Solving Two-Timescale Credit Assignment (Drafting vs Tactical Play)

A drafted card or early engine piece rarely scores immediately—its payoff arrives 10–30 turns later after dozens of tactical card plays. Standard single-chain GAE decays credit too rapidly across tactical steps. Use one or more of these proven mechanisms:

- **Dual Advantage Chains (Long-Horizon Deck-Builders)**:
  - Compute per-step GAE on **tactical/combat steps** and a separate GAE chain directly across **macro/drafting/routing steps** (folding all intermediate rewards between two macro decisions into the earlier macro step).
  - Normalize the two advantage chains **independently** and give macro decisions a **higher entropy coefficient** (e.g., `0.05` vs `0.01` for tactical play) so the agent keeps exploring skips, upgrades, and niche synergies.
- **Segmented Trajectory Submission (Async Long-Run PPO)**:
  - Cut 400–1,000 step episodes into ~64-step segments at clean phase boundaries with value bootstrapping. Otherwise staleness filters silently drop early-game drafting steps while keeping only late-game steps.
- **Tempo-Residual & Future-Opportunity Auxiliary Heads (Opt-In Only)**:
  - **Skip auxiliary-head soups on numeric-VP Eurogames** where exact rules-settled points + 4-seat continuous terminal scores already provide dense supervision. Only add residual/opportunity aux heads if a sparse-reward game demonstrably stalls in mid-game value credit assignment.
- **Outer/Inner Loop Decoupling (Pre-Constructed Deck TCGs)**:
  - Separate **deck construction** (outer loop: evolutionary search, tournament meta balancing, or curated archetype pool) from **in-match play policy** (inner loop: trained across a diverse deck pool with deck-list/archetype conditioning).

---

## 4. Card-Pool Evolution & Balance Patches (Live-Service `T4B` Only)

Only for multi-week live-service games (`T4B`, `250–10,000+` cards) with frequent balance patches—on 3–7 day NNUE or search-free PPO games, simply retrain cleanly from scratch on the updated lossless schema:
- Maintain an **append-only card vocabulary** (never renumber existing card IDs across versions).
- Use **output-preserving (zero-initialized) surgery** + **stage-to-stage KL anchoring (~50–100 iters)** strictly to adapt a multi-week `T4B` checkpoint across balance patches without catastrophic forgetting.

---

## 5. Universal 5-Step Execution Playbook for Card-Driven Games

1. **Lock Engine Fidelity & Unified Candidates (M0)**: Authoritative headless rules (or verified declarative IR), canonical symmetry sorting, factored command grammar (or dynamic candidate list for `T4B`), zero-leakage unit test.
2. **Pick ONE Clean Mainline by Compute × Scale (M1–M2)**:
   - *CPU-only / pure-browser*: Rust bounded lookahead + offline GBDT / tiny-MLP.
   - *1 GPU / MPS + heavy Euro (`50–300` cards, `<=150` steps)*: Lossless Atomic Entity-Table + raw skip -> **MCTS bootstrap -> Search-Free Batched PPO** (`50k–250k+ games/hr`, whole-command clip, pure terminal residuals) + offline-cached counterfactual PG + root-only afterstate judge + incremental running-sum rollout net. *(Hold `<5,000` human replays out as OOD benchmark; skip `PrivCritic` & aux-head soups!)*
   - *Workstation/Multi-GPU + massive pool (`250–10,000+` cards, `400+` steps or 8P meta)*: Entity-Set Transformer + Async Segmented PPO + Dual-Chain GAE / Reality-Calibrated Opponent Libraries + CTDE `PrivCritic`.
3. **Establish Powered Paired Duplicate-Deal Evaluation (M1)**: Size paired duplicate-seed benchmarks via `scripts/eval_power.py` with Wilson Score 95% CI.
4. **Diagnose Throughput & Signal Purity Before Widening (M3)**: Profile games/hr, audit `log-audit`, and verify within-decision ranking before touching capacity.
5. **Deploy Fast Inference Matched to Latency Physics (M4)**: Incremental running-sum multi-style rollout net + progressive racing (`deals 1->32`, expected mean) for heavy Euros; selective critical-turn PIMC (or `<50 ms` greedy) + optional same-architecture ensemble distillation strictly for noisy late-stage `T4B` PPO churn.
