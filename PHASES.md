# PHASES.md — Olfaction Model Phase Plan (quick reference)

A one-page map of where the project is and the agreed sequence forward. For the
*detailed* rationale (featurization, losses, metrics, MoE/grounding design) see
`Olfaction_Model_Roadmap.md` — that remains the source of truth. For current
results and run commands see `CLAUDE.md`. This file exists so the **ordering** of
phases (especially the newer adaptive-learning / SNN directions) is written down
and not re-litigated each session.

---

## Scope & applicability (IMPORTANT)
**MUI's real sensing modality is Metal Oxide Sensors (MOS / gas-sensor arrays = E-Nose),
NOT molecular structure** — the same hardware family the NMI paper used (Vergara = 72 MOS
sensors). The current Leffingwell/GoodScents dataset is molecule→odor, a *different input
modality* from our deployed sensor→odor pipeline. So this molecular work is a **learning /
prototyping testbed** (learn the ML stack + study how Scentience works), **not the
production target**. Don't over-optimize this dataset for tiny F1 gains. The real payoff is
porting what works (multi-label framing, RF/ANN/GNN, thresholds, continual learning) onto
MUI's MOS sensor data later — which makes the **E-Nose track + NMI neuromorphic paper
(Phase 5) more directly relevant to actual work** than the molecule model itself.

## The one fact that drives everything
Multi-label problem: one SMILES string → 138-dim 0/1 odor vector (avg ~4.9 labels).
138 independent sigmoids (never softmax), per-label BCE with `pos_weight`,
iterative-stratified split, macro/micro AUROC + F1 + mAP + Hamming (not accuracy).

---

## Status at a glance

| Phase | What | Status |
|-------|------|--------|
| 1 | RF + ANN baseline | ✅ done |
| 1-stretch | Scaffold split (honest generalization test) | ⬜ pending |
| 2 | Gaussian / MLSMOTE augmentation | ✅ done (gains negligible, ~+0.003) |
| 2.5 | **Real data expansion via Pyrfume** | ✅ done + retry. Naive merge hurt; filtering new mols to ≥3 labels flips RF to a net gain (rare_F1 +0.013). Lesson: label completeness > count. |
| 2.6 | Per-label threshold tuning (free F1 win) | ✅ done — `--tune` flag. Biggest F1 win in the project: RF macro_F1 +0.13 (+59%), rare_F1 doubled. AUROC/mAP unchanged (threshold-independent). |
| 3 | GNN (step 1 of MoE arc) | ✅ step 1 done (best macro_AUROC 0.8613) — **DEPRIORITIZED, do not invest further.** Molecule modeling (RF/ANN/GNN) is now SETTLED. |
| 4 | **Incremental / continual learning** ← **PRIORITY FOCUS** | ✅ PoC done on REAL MOS data (Vergara drift). replay best (ACC 0.885, halves forgetting) vs naive (−0.209 BWT). `continual_learning.py` |
| 5 | **Spiking Neural Network** (neuromorphic) ← **PRIORITY FOCUS** | ✅ 2 PoCs on REAL MOS data. (a) `snn_sensor.py` LIF+surrogate-grad: SNN 0.841 vs ANN 0.988. (b) `snn_oneshot.py` STDP+WTA+neurogenesis: new gas from **1 example** (0→37%), novelty AUROC 0.915, **zero forgetting** — the Phase 4+5 payoff. |

> **Focus going forward (decided):** RF + ANN are the house models and the GNN is done —
> molecule modeling is settled, **don't pour more effort into the GNN or chase F1 on this
> molecular dataset.** What we actually carry into MUI is (a) **incremental/continual
> learning** and (b) **spiking neural networks** on MOS-sensor data. From here we prioritize
> *understanding the theory* of those two and testing whether they run on our dataset, over
> any further molecule-model tuning.

---

## Phase 1 — RF + ANN baseline ✅
Done. RF wins AUROC/mAP; ANN wins macro_F1 (rare labels) via per-label `pos_weight`.
Low F1 is structural: fixed thr=0.5, ~5k molecules, 2D fingerprints miss 3D shape,
noisy human labels. Full table in `CLAUDE.md`.
- **Stretch (pending):** add a scaffold-split function — groups molecules by core
  scaffold so the test set is structurally novel. The honest generalization number.

## Phase 2 — Augmentation ✅ (ceiling hit)
MLSMOTE helps RF slightly; Gaussian minority helps ANN slightly; MLSMOTE *hurts*
the ANN (fractional fingerprint bits are chemically meaningless). **Conclusion:
feature-space augmentation only resamples existing chemistry — not a data source.**
Keep as a minor regularizer only. Do NOT invest more here.

## Phase 2.5 — Real data expansion (Pyrfume) ✅ DONE — surprising negative result
`build_pyrfume_dataset.py` produced `pyrfume_expanded_dataset.csv` (6,337 mols, +1,354
real molecules, +2,988 positives). `expand_compare.py` then ran the clean fixed-test
experiment: hold the Phase-1 real test set fixed, add the new molecules to TRAIN only.
- **Result: F1/mAP dropped slightly, AUROC flat.** More real molecules did NOT raise the
  ceiling. Fixed-test numbers (same 769 real test mols both passes; +1,354 mols to TRAIN only):

  | metric | RF base | RF +Pyrfume | ANN base | ANN +Pyrfume |
  |--------|---------|-------------|----------|--------------|
  | macro_AUROC | 0.8486 | 0.8479 | 0.8251 | 0.8231 |
  | micro_AUROC | 0.8994 | 0.8997 | 0.8685 | 0.8716 |
  | macro_F1 | 0.2199 | **0.1979** | 0.2798 | 0.2754 |
  | micro_F1 | 0.3871 | **0.3605** | 0.3608 | 0.3579 |
  | rare_F1 | 0.1478 | **0.1219** | 0.2215 | 0.2130 |

- **Why (two compounding causes):**
  1. **Under-labeling / false negatives (the smoking gun).** The 1,354 new molecules carry
     **+2,988 positives = ~2.2 labels each, vs ~4.9 in the original data.** They are sparsely
     annotated. A molecule that truly smells fruity+sweet+green but is tagged only "fruity"
     teaches the model "NOT sweet, NOT green" → injects false negatives, worst on rare labels
     (matches rare_F1 dropping most).
  2. **Label-convention shift.** New mols come from other panels (Arctander, Sigma, Dravnieks)
     whose descriptor habits differ from GoodScents/Leffingwell. AUROC flat + F1 down =
     label-distribution shift, not bad molecules. **Bottleneck is label consistency, not count.**
- **Retry DONE ✅ (hypothesis confirmed).** `expand_compare.py --min_labels N` keeps only new
  mols with ≥N labels, adds to TRAIN, evaluates with TUNED thresholds on the fixed test set:

  | condition | new mols | RF macro_F1 Δ | RF rare_F1 Δ | ANN macro_F1 Δ |
  |-----------|----------|---------------|--------------|----------------|
  | +all-new | 1,354 | −0.0085 | −0.0095 | −0.0070 |
  | **+filtered ≥3** | **543** | **+0.0036** | **+0.0132** | −0.0074 |
  | +filtered ≥4 | 226 | −0.0017 | +0.0043 | +0.0011 |

  Filtering to ≥3 labels **flips RF from net-loss to net-gain** (rare_F1 +0.0132, the hardest
  metric) — confirming under-labeling was the culprit. ≥4 throws away too much data (226 mols)
  so RF dips again. **Sweet spot = ≥3 (543 mols).** ANN still slightly negative: its per-label
  `pos_weight` makes it more sensitive to residual cross-panel convention shift; RF (bagging) is
  robust to it. **Takeaway: label completeness > molecule count.** A future cleaner merge should
  pre-filter Pyrfume sources to ≥3 labels and prefer RF for the expanded data.
- Lesson for the data-source ranking: "real Pyrfume > LLM > Gaussian" only holds if the
  real labels are *consistent with the target distribution*. A naive multi-source merge
  is not free. Future expansion needs label reconciliation (per-source models / harmonized
  vocab), not just more rows.

## Phase 2.6 — Per-label threshold tuning ✅ DONE — biggest F1 win so far
`olfaction_starter.py --tune`: `tune_thresholds()` picks each label's decision threshold
to maximize F1 on the VALIDATION set (never test), then applies the 138-vector to test.
Confirmed the roadmap's claim — the single biggest multi-label F1 jump, zero new data:

| metric | RF 0.5 → tuned | ANN 0.5 → tuned |
|--------|----------------|------------------|
| macro_F1 | 0.2199 → **0.3494** (+0.130) | 0.2798 → 0.3039 (+0.024) |
| micro_F1 | 0.3871 → 0.4394 (+0.052) | 0.3608 → 0.3740 (+0.013) |
| rare_F1 | 0.1478 → **0.2979** (+0.150, ~doubled) | 0.2215 → 0.2445 (+0.023) |
| macro_AUROC / mAP | unchanged (threshold-independent) | unchanged |

- **Why RF gains far more than ANN:** RF's `predict_proba` is poorly calibrated for rare
  labels — their scores rarely cross 0.5, so the default cutoff gives near-zero recall.
  Tuning fixes that. The ANN already shifts its boundary via per-label `pos_weight` in BCE,
  so 0.5 was already near-optimal → smaller (but still positive) gain.
- **Result reshuffles the leaderboard:** tuned RF (macro_F1 0.3494) now beats tuned ANN
  (0.3039) — RF is best on *both* AUROC and F1 once thresholds are fixed.
- **Tradeoff:** RF Hamming rose 0.0317 → 0.0477 (lower thresholds = more positives = more
  false positives). Expected; F1 is the metric that matters for this imbalanced problem.
- **Always-on from here:** report tuned F1 as the headline going forward; pair with the
  Phase 2.5 retry (≥3-label-filtered merge) to see real-data gains without the 0.5 mask.

## Phase 3 — GNN → grounding → Mixture of Experts ✅🟡 (GNN done; DEPRIORITIZED)
> **Decision: stop here on the molecule track.** GNN step 1 is done and proved the point
> (best AUROC). We are NOT investing more in the GNN or the molecule dataset — RF/ANN/GNN
> molecule modeling is settled. The MoE/grounding sub-steps below remain on the long-term
> map (E-Nose stays the primary expert), but the *active focus moves to Phase 4 + 5*.
> Keep this section for reference, not for immediate work.

The capability lift. Build order (don't skip ahead — earn each step):
1. ✅ **GNN DONE** (`gnn_olfaction.py`): SMILES → molecular graph (38-dim atom features, bond edges)
   → 4-layer **GIN** (mean+add pooling) → 138-way head, BCE + `pos_weight`, tuned thresholds.
   Head-to-head on the identical test set (all tuned): **GIN macro_AUROC 0.8613 > RF 0.8486 > ANN
   0.8251** — best ranking quality in the project; but RF still wins F1 (0.3494 vs 0.2866) and mAP.
   The graph adds real signal (AUROC ↑) but needs more data + tuning to turn it into F1. Follow-ups
   before moving on: train GIN on the ≥3-filtered expanded set; add bond features (GINEConv);
   longer schedule / LR decay. Kordel France's OVL classifier (GAT) remains the upgrade template.
2. Per-modality encoders: E-Nose (1D-CNN/transformer), E-Tongue (MLP/1D-CNN), CV (CLIP/SigLIP), Molecule (the GNN).
3. **Grounding** — contrastive alignment into one shared embedding space, language-anchored (the OVL recipe).
4. **Late fusion** baseline → gating network → **Mixture of Experts** (modality experts, then per-odor-family experts).
   - **E-Nose (MOS sensor) is the PRIMARY expert.** Since MOS arrays are MUI's actual
     sensing modality, the gating network should weight the nose expert most heavily; the
     molecule/GNN, E-Tongue, and CV experts are *supporting* (context, disambiguation,
     grounding). Grounding still aligns all modalities into one language-anchored space,
     but the nose is the anchor expert the others augment — not co-equal peers.

## Phase 4 — Incremental / continual learning 🟡 **PRIORITY FOCUS** (applies to MUI)
**Why this is now a focus:** a deployed E-Nose meets new smells continuously and must update
in the field without a full retrain. This is exactly the capability MUI needs, so we prioritize
the *theory* and a small proof-of-concept on our data over further molecule tuning.

### The theory (write this in the report)
- **Incremental learning** = update an existing model with new data as it arrives, instead of
  retraining from scratch. Saves compute; needed when data streams in over time.
- **Continual (lifelong) learning** = the harder version: keep learning new things over time
  **without forgetting** old ones.
- **The core tension — the stability–plasticity dilemma.** A model needs *plasticity* (to absorb
  new smells) and *stability* (to retain old ones). Too plastic → it overwrites old knowledge;
  too stable → it can't learn anything new. All methods below are ways to balance the two.
- **Catastrophic forgetting** = the failure mode of plain neural nets: train on task B after task
  A and gradient descent rewrites the very weights that encoded A, erasing it. This is *the*
  problem continual learning exists to solve.
- **Three families of solutions:**
  1. **Replay / rehearsal** — keep a small memory of old examples and mix them into new training
     batches, so the model keeps "rehearsing" the past. Simplest, strongest, start here.
  2. **Regularization (e.g. EWC)** — estimate which weights mattered most for old tasks (via Fisher
     information) and penalize changing them. No stored data, but more fragile.
  3. **Architectural / dynamic capacity** — give new tasks *new* parameters so they don't overwrite
     old ones. The biological version is **neurogenesis** — grow fresh neurons per new odor (exactly
     what the Imam & Cleland SNN does; the bridge to Phase 5).
- **Active learning** pairs with all of this: let the model flag the molecules/smells it's *least
  sure* about for human labeling, so labeling effort targets the rare-label weak spots.

**Sequencing note (unchanged):** continual learning is a *wrapper around a finished model*, so the
production version comes after the model class is settled. But because it's a PRIORITY for MUI, we
study the theory now and prototype replay on the ANN early (it's only ~30 lines).

### Proof of concept ✅ DONE — on REAL MOS sensor data (`continual_learning.py`)
First script on MUI's *actual* modality. Uses the **Vergara Gas Sensor Array Drift** dataset (UCI
#224: 13,910 measurements, **16 MOS sensors × 8 features = 128**, 6 gases, **10 batches over 36
months** — the sensors physically drift, the same dataset the NMI paper uses). Domain-incremental
setup: train through batch 1→…→10; after each, test on all 10. Base model = an **MLP (= our ANN)**,
so every strategy is literally "the ANN + a continual-learning wrapper." Results (40 epochs/task):

| strategy | final ACC | BWT (forgetting) | role |
|----------|-----------|------------------|------|
| frozen (train b1, never update) | 0.485 | — | shows raw sensor drift (b1 0.96 → b8 0.16) |
| naive (fine-tune each batch) | 0.800 | **−0.209** | **catastrophic forgetting** (b1 → 0.58) |
| ewc (Fisher penalty, λ=100) | 0.871 | −0.129 | regularization, no stored data |
| **replay (500-sample reservoir)** | **0.885** | **−0.115** | best practical; recovers old batches |
| joint (retrain on all = oracle) | 0.973 | −0.010 | upper bound (not incremental) |

**Takeaways (write these up):** (1) **Drift is real and severe** — a frozen model loses half its
accuracy over 36 months, so continual learning isn't optional for a deployed E-Nose. (2) **Naive
updating forgets catastrophically** (−21% backward transfer; the oldest batch craters). (3) **Replay
> EWC ≫ naive**, and replay recovers ~49% of the naive→oracle gap and halves forgetting with just a
500-sample buffer — confirming the theory that rehearsal is the simplest strong fix. (4) All updating
methods learn each new batch ~0.99 ("avg learned"), so **plasticity is easy; stability is the
problem** — exactly the stability–plasticity dilemma. EWC λ was left at 100 (not tuned — we don't
over-optimize the testbed). **Direct MUI port:** swap the loader for MUI's MOS CSV grouped into
time-ordered sessions; everything downstream is generic.

Two distinct needs, two answers:
- **Incremental (don't retrain from scratch as new molecules stream in):**
  - *RF:* keep **sklearn + periodic batch retrain** — simpler and more accurate.
    Switch to **river ARF** only if the stream is high-velocity AND the chemistry
    distribution drifts. New molecules in occasional batches do NOT require ARF.
  - *ANN/MoE:* naturally incremental via continued SGD.
  - Note: incremental learning speeds up *updates*, not *initial* training. If initial
    training is slow, fix that separately (fewer trees / smaller fingerprint / GPU).
- **Continual (don't forget old chemistry — "catastrophic forgetting"):**
  1. **Replay buffer** — keep a reservoir sample of old molecules, mix into new batches.
     Simplest and strongest; start here. (~30 lines.)
  2. **EWC** — Fisher-weighted penalty protecting weights that mattered for old data.
  3. **LwF** — distill the old model's outputs while learning new data.
  - If new molecules reuse the same 138 labels, replay alone is likely enough; EWC is
    probably overkill. `Avalanche` (PyTorch) implements all three off-the-shelf.
- Pairs naturally with **active learning** — let the model flag its most uncertain
  molecules for human labeling (spends labeling effort on the rare-label problem).

## Phase 5 — Spiking Neural Network (neuromorphic) 🟡 **PRIORITY FOCUS** (ports to MUI hardware)
The model class closest to MUI's actual deployment: it runs natively on MOS-sensor data and
on neuromorphic chips, and gives one-shot online learning for free. We prioritize *understanding
the theory* and a small proof-of-concept, mirroring the Imam & Cleland NMI paper.

### The theory (write this in the report)
- **What a spike is.** Biological neurons don't pass continuous numbers; they fire discrete
  electrical pulses ("spikes") over time. An SNN copies this — units communicate with spikes,
  not floating-point activations.
- **The neuron model (Leaky Integrate-and-Fire, LIF).** Each neuron has a **membrane potential**
  that *integrates* (sums) incoming spikes and slowly *leaks* (decays) over time. When the
  potential crosses a **threshold**, the neuron emits a spike and **resets**. So a neuron only
  speaks when enough evidence arrives quickly enough.
- **How information is coded.** Not in one number but in **spike timing / rate over time** —
  *which* neuron fires and *when*. (The NMI paper uses precise timing within gamma cycles: who
  fires first carries the signal.) Sensor inputs must therefore be **encoded into spike trains**
  (rate coding = stronger signal → more spikes; latency coding = stronger → earlier spike).
- **Event-driven = energy-efficient.** Computation happens only when spikes occur, not every clock
  tick. That sparsity is why neuromorphic chips (Intel **Loihi**) use a fraction of the power of a
  GPU — ideal for a battery-powered field E-Nose.
- **How it learns — STDP (spike-timing-dependent plasticity).** A *local, unsupervised* rule:
  if input neuron A fires just **before** neuron B, the A→B synapse **strengthens** ("fire
  together in order, wire together"); if A fires just **after** B, it **weakens**. This needs no
  backprop and no labels, and it happens **online in one shot** — the native version of the
  adaptive learning we want in Phase 4. Alternatively, train with **surrogate gradients** (a smooth
  stand-in for the non-differentiable spike) to use normal backprop.
- **Continual learning for free.** Combined with **neurogenesis** (allocate fresh neurons per new
  odor), STDP gives lifelong learning without catastrophic forgetting — this is why Phase 4 and
  Phase 5 are really one story on neuromorphic hardware.
- Caveats: must encode sensor readings/fingerprints as spike trains; harder to train than an ANN;
  on static tabular data it likely won't beat the ANN/RF on raw F1 — **its wins are energy
  efficiency + native on-chip online plasticity**, which is precisely what matters at deployment.
- Frameworks: snnTorch (easiest), Norse, BindsNET (STDP), Lava (Intel, real Loihi).
- **Anchor paper:** Imam & Cleland (2020), "Rapid online learning and robust recall in
  a neuromorphic olfactory circuit," *Nature Machine Intelligence* — olfaction on Intel
  Loihi, one-shot STDP learning, lifelong learning via simulated neurogenesis.
  - Nature: https://www.nature.com/articles/s42256-020-0159-4
  - arXiv (free): https://arxiv.org/abs/1906.07067
  - Code: https://github.com/BioMachineLearning/EPLNetworkImamCleland2020

### Proof of concept ✅ DONE — LIF SNN on REAL MOS data (`snn_sensor.py`)
Hand-rolled in pure PyTorch (no snnTorch — PyPI blocked, and hand-rolling makes every spiking
mechanism visible): **rate encoding** (each min-max-scaled sensor feature → Bernoulli spike train
over T steps) → two **LIF** hidden layers (membrane integrates + leaks ×β, fires at threshold,
resets) → **surrogate-gradient** BPTT (sigmoid-derivative stand-in for the non-differentiable spike)
→ leaky-integrator readout. Pooled Vergara data (9,737 train / 4,173 test, 6 gases), T=25, 40 epochs:

| model | test acc |
|-------|----------|
| ANN / MLP | **0.988** |
| SNN (LIF, T=25) | 0.841 |

**Confirms the theory exactly:** on static tabular data the ANN wins raw accuracy (gap +0.147); the
SNN works well (0.84 ≫ 0.167 chance) but its payoff is elsewhere. **Spike sparsity ≈ 31% of hidden
neurons fire per step** — that sparse, event-driven activity is the neuromorphic *energy* win on
Loihi-class hardware, not something an ANN offers. T (timesteps) is a tunable **accuracy↔energy/latency
knob** unique to the SNN (more steps → less Bernoulli sampling noise → higher acc → more spikes).
Per project rule we did NOT over-tune (β, threshold, latency coding, longer T would narrow the gap).
**Not yet demonstrated (the real prize):** STDP one-shot online learning + neurogenesis (the Imam &
Cleland result) — that's where SNN beats ANN, and it merges with Phase 4 into one neuromorphic
continual-learning story. **Ports to MUI** by swapping the loader for live MOS readings.

### One-shot online learning ✅ DONE — the Phase 4 + 5 payoff (`snn_oneshot.py`)
The capability an ANN can't match: learn a NEW gas from ONE labeled exposure, flag unknown smells,
and never forget old gases. Two-part design (mirrors a real olfactory system): a **fixed sensory
front-end** (small MLP trained once on the 5 base gases → discriminative ReLU/spike-rate embedding,
frozen at deploy, never sees the novel gas) + a **plastic spiking associative layer** (rate-coded
embedding → class neurons → **winner-take-all**; learning = **Hebbian/STDP one-shot imprint** onto a
**freshly allocated neuron = neurogenesis**; no backprop in this layer). Demo on Vergara (novel gas =
Toluene, held out from the front-end):

| step | result |
|------|--------|
| 1. base 5 gases recognized | **0.983** test acc |
| 2. novelty detection (Toluene vs known) | **AUROC 0.915**; at threshold 78% of Toluene flagged "novel", 10% false-novelty on known gases; un-nameable (no neuron yet) |
| 3. enroll Toluene from **1** labeled example (neurogenesis) | Toluene **0% → 36.7%** (and **64.4% from 5** examples) |
| 4. old 5 gases after enrollment | **98.3% → 97.7% (forgetting ≈ 0, structural)** |

**Reads:** (1) one labeled example is enough to start recognizing a new gas, learned by a local
Hebbian rule with no retraining; (2) novelty detection (low front-end familiarity = max base-softmax)
catches most unknown-gas samples — so the device says "unknown" instead of guessing, and a human/context
supplies the label *once*; (3) **forgetting is structurally impossible** because neurogenesis adds a
neuron rather than editing existing ones (vs Phase 4's naive ANN at −0.21 BWT). Honest limits: raw
one-shot accuracy (37%) is far below the fully-supervised ANN's 0.988 — the SNN's win is the
*capability* (one example, on-device, no forgetting, novelty-aware), not peak accuracy; few-shot lifts
it fast (64% at 5). The front-end here is backprop-trained (in a full neuromorphic build it'd be
unsupervised-STDP/pre-trained); the **online, plastic part is genuinely Hebbian + neurogenesis.**
This is where Phase 4 (don't forget) and Phase 5 (spiking) merge into one neuromorphic story.

---

## Agreed sequence (the headline) — REPRIORITIZED
**Molecule modeling is DONE (RF + ANN + GNN). Forward focus = Phase 4 (incremental /
continual learning) + Phase 5 (spiking neural networks), studied as theory first and
tested on our data — because those are what we actually carry into MUI's MOS-sensor E-Nose.**

Rationale in one line each:
- RF/ANN are the house models and the GNN is done → the molecule track is settled; stop tuning it.
- Phase 3 MoE stays on the long-term map (E-Nose = primary expert) but is not the active focus.
- Incremental/continual learning is the real deployment need for a field E-Nose → priority.
- SNN is the model class that ports to our MOS-sensor + neuromorphic hardware, and gives
  native one-shot online learning (STDP) → priority. Phase 4 + 5 are really one story.
- We optimize for *learning the theory and proving it transfers to our dataset*, not for
  squeezing more F1 out of the molecular dataset.
