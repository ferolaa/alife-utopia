# Behavioral cloning • Phase 1 engineering record

**From Action Imitation to Autonomous Caregiving: Evaluating Behavioral Cloning Under Distribution Shift**

This handoff covers the implementation and technical checks. Scientific collection,
training and evaluation still require review and separate authorization. No study
worlds from the three BC blocks were opened here. No final-test worlds were opened.
No changes to environmental distributions, rewards, RL algorithms or prior evidence
are included.

## Verified foundation

The preloaded checkout was on `work` at the main merge. The requested revision
was missing locally. A read-only GitHub branch listing for
`https://github.com/ferolaa/alife-utopia.git` gave the following tips.

| Branch | Remote commit at inspection |
|---|---|
| main | `5f69d2c3fe4814dfab10bc3e3878d32f9f973511` |
| breakdown-mechanisms | `ce129bef00de069d171c99b797f142f0711fb626` |
| dlai-revision-v2 | `b99f0a2d2b447a3cf5912e36e1c4545320137d10` |

Only the requested branch was fetched. Its resolved commit matched the full
requested SHA before branching. Local `dlai-generalization-v4` started clean at
that SHA with no tracking branch. The foundation has 281 tracked files, including
178 under `results/`. The latter have no Git diff from `ce129be`. The earlier
workspace was neither accessed nor recovered.

### Code and evidence audit

| Evidence | Verified capability and limitation |
|---|---|
| `src/{agent,world,config,brain,rl}.py`, `docs/MODEL_SEMANTICS.md` | Original simulator, automatic feeding after movement and before starvation checks, occupancy snapshot, supplied actions, proximity-based attendance and neglect. Legacy episodic REINFORCE and the original 12→12→6 tanh policy remain available. |
| `src/v2/{data,environment,learning,models}.py`, `tests/test_v2.py` | Stable actor IDs, actual event ticks, posthumous attribution, no maturation bonus on death during the first adult action. Colony return-to-go with outer time discount, world-averaged score sums and optional detached MC baseline fitted separately. Seeded linear (78), original (234), deep (5,382) actors and separate value network (5,057). Legacy timing limitations remain in historical runners. |
| `src/v2/{experiment,evaluation,pilot,care,care_experiment}.py`, V2 reviews and pilot tests | Frozen evaluation, runtime/source checks, Adam continuation, isolated generators and split controls. The earlier assigned-pup assay and the full-colony pilot use different distributions and horizons. Their results cannot be pooled with this task. |
| `src/v2/care_task.py`, `docs/V2_CARE_FEASIBILITY_PROTOCOL.md`, `tests/test_v2_care_task.py` | `supplied-care-v3.0` controls the initial family and disables subsequent reproduction. All six actions remain available. A real parent and pup receive 100 ticks of follow-up. Death of one member does not end the other's follow-up. Extinction has an absorbing remainder. The original `CareControl('forage_care')` uses only its observation. |
| `results/`, `docs/V2_PILOT_REVIEW.md`, `docs/V2_NULL_PRESERVATION.json` | Git includes the earlier submission evidence, including 20 final reward checkpoints. The V2 negative pilot is documented, but its referenced external archives and logs are outside the commit. Their contents were not independently reverified or reconstructed. |

A source/history search found no committed supervised BC pipeline, shuffle
implementation, trained BC checkpoints or matching data manifest. The foundation
supplies sampled collection but lacks a BC data contract, greedy deployment,
supervised learning curves, joint survival and trajectory agreement diagnostics.
The new package stays outside `src/v2` so the original provenance function's file
set remains unchanged. No archive verification that requires opening a previous
workspace is part of this audit.

## Fixed task, splits and observations

| BC use | Inclusive seeds | Conditions per seed | Planned families |
|---|---|---:|---:|
| Training demonstrations | 9,002,000–9,002,015 | 18 | 288 |
| Held-out demonstrations | 9,004,000–9,004,005 | 18 | 108 |
| Closed-loop diagnostic | 9,006,000–9,006,007 | 18 | 144 |

The BC blocks fall within the existing V2 `technical` namespace. That name
persists in raw trial metrics. Their scientific use is determined by the fixed
BC allocation. The CLI has no custom world seeds, split override or final mode.
All three blocks are checked for disjointness and passed through V2 seed checks
before collection. The whole interval 4,000,000–4,999,999 remains sealed.
The general V2 colony evaluator's optional final override is never used.

Order is ascending seed, then the existing `CONDITIONS` order (food distance
4/6/8 × parent energy 6/12/20 × parent displacement 0/4), then tick and actor.
All 18 conditions for a seed stay together. The world and local action generator
both use that seed. Keep repeated inputs, failures, fatal decisions, the pup's
first adult action at zero-based tick 59 and all subsequent adult decisions.
No dependent-pup decisions are invented.

Use the collector's **pre-action** float32 input, before maturation, costs or
movement. `Agent.last_senses` is computed later. The ordered channels in
`brain.SENSES` cover food direction/closeness, energy, age, crowding, free nest
direction/closeness and own-pup direction/need. Labels follow `brain.ACTIONS`
(stay, north, south, east, west, reproduce). The teacher prioritizes visible
food below 40% energy and explores below 15% with no visible food, otherwise
favoring care when indicated. Its branch conditions operate on the same float32
values as the policy. No seed, condition, true state, agent ID or reward enters
the network. Reproduction has no positive demonstrations.

## Reconstruction decisions and outputs

Historical reference counts of **36,422** and **13,348** came from the project
brief. They are unverified. The code has no expected-size filter, resampling,
deduplication or matching rule. Preserve any disagreement and investigate it
before interpretation. The following choices define a reproducible reconstruction.
Exact equivalence to the unavailable pipeline cannot be claimed.

* `collect` writes `train.npz`, `heldout.npz` and `dataset.json`. Each row has
  `x` (12 float32 values), `y`, `world` (index into the split's world list),
  `tick` and `agent` (0 parent, 1 pup). Each world records the seed, action seed,
  condition, initial fingerprint, initial configuration and decision count.
  Loading checks file hashes, the canonical metadata digest, source/runtime,
  panel order, clocks, row counts, class counts and observation-only relabeling.
  The dataset identity includes the two file hashes, generation provenance and
  metadata. Use the file hashes for byte comparisons across Git revisions.
* `train` fits exactly one `v2.models.Policy` on CPU with its existing isolated
  initialization and tanh layers. Original uses 12→12→6, deep uses 12→64→64→6.
  The fixed shuffle seed **1729** is a controlled training-order decision for
  this reconstruction. It was not recovered from historical code. Keep it common
  across architectures and initializations to isolate variation conditional on
  the same sequence of minibatches. A private CPU Torch generator is seeded once
  per run, independently of initialization and evaluation. Advance one `randperm`
  over the original training rows each epoch. Keep the final short minibatch.
* Use mean unweighted categorical cross-entropy on six logits, Adam with the
  pinned PyTorch defaults except lr 0.003, batch size 256 and 40 epochs.
  No augmentation, class weights, reward optimization, early stopping or
  checkpoint selection. The V2 simulator still records its normal reward events.
  Held-out rows enter diagnostics only.
* `run.json` binds the recipe, dataset digest and source/runtime. `learning.jsonl`
  has one row before learning and one after each full epoch, with cumulative
  optimizer steps, checkpoint and policy hashes, full train and held-out scores.
  `curves.png` plots unsmoothed cross-entropy and greedy accuracy. Scores are
  computed at a single frozen boundary, independent of training minibatch order.
  `epoch-00.pt` through `epoch-40.pt` contain the policy, Adam, private generator
  state, epoch, update count, recipe, dataset ID and provenance.
* For engineering continuation, call `bc.training.Trainer.restore(path,
  checkpoint_sha256, dataset_sha256)` with the recorded digests, then
  `trainer.step(train.x, train.y)` for the next complete epoch using the same
  verified training split. This is an API for epoch boundaries only. No in-place
  log resumption. Only the matched initialization and fixed endpoint of a complete
  run are exposed for neural deployment.
* `evaluate` writes `evaluation.json` with role, mode, provenance, policy identity,
  summary, diagnostics, individual trial outcomes and both action traces. Neural
  roles also carry the checkpoint and data digests. Training and evaluation each
  write a final `complete.json` with file hashes. Output directories must be fresh
  and outside the checkout. Keep manifests with their files. Checksums detect
  accidental corruption and require a trusted original manifest.
* Provenance extends the foundation with the new package and CLI hashes. Restore
  uses `weights_only=True` and checks source hashes, schema, task, Python, Torch,
  NumPy, CPU and thread count. Git HEAD is recorded separately so identical code
  under a documentation-only commit remains usable. Deterministic replay has
  been tested within this environment only.

## Metric definitions

* **Overlap.** Compare all 48 bytes of each contiguous float32 row, including
  signed zero. Count distinct inputs and row-weighted exposure separately.
  Held-out seen/unseen uses the training input set. Closed-loop student seen/unseen
  uses the pooled diagnostic teacher input set, explicitly identified in the
  output. The evaluation command takes no demonstrations as input.
* **Classification.** Six-by-six confusion matrices have teacher rows and policy
  columns. Report support, predicted counts, precision, recall and exact accuracy.
  Movement detection pools actions 1–4. Exact movement accuracy divides correct
  directions by *all* teacher moves, including errors where the student stayed
  or attempted reproduction. Empty denominators produce JSON null.
* **Food versus care.** On observed inputs with positive food closeness and pup
  need, apply V2's direction function separately to food and pup offsets. A
  conflict requires distinct actions. This includes staying at one goal. A second
  subset requires both goals to demand movement. The goal matrices compare
  food/care/other, alongside exact action accuracy. Directions use the larger
  absolute axis, breaking ties horizontally. This is a descriptive definition
  based on available cues, without intervening in decisions.
* **Deployment.** Sampled policies use the existing local categorical draw.
  Greedy uses the first maximum and supplies a point mass through the same
  collector. Teacher logits also produce a point mass. Uniform samples all six
  actions equally. Frozen mode and state hashes are checked, with the original
  mode restored. All autonomous episodes finish before offline labels are queried.
* **Agreement.** On student states compare executed actions with offline
  observation-only labels. On matched teacher states compare teacher actions with
  separate frozen inference in the chosen mode, reproducing the collector's
  per-tick batches and restarting its local action seed. Paired actions compare
  the two actual trajectories only where tick and agent coincide. After divergence
  the physical states can differ. Each measure has its own decision denominator.
  The older `first_reagreement_tick` and related rates remain **descriptive
  single-match measures**. They use the first disagreement by either actor and
  the first subsequent match by that same actor, without a ten-tick limit.
* **Parental behavioral recovery.** For each autonomous trial, find the first
  action by the parent (agent 0) that differs from the offline teacher label
  on the parent's actual observation. Call its zero-based tick `d`. The
  `parental_recovery` result is eligible only for `d < 90`. Count recovery when
  the parent executes three consecutive teacher-agreeing actions entirely within
  ticks `d+1` through `d+10`, inclusive. Record the third tick of the earliest
  such run. A mismatch or missing parent tick breaks the streak. Further
  disagreements never restart the window. Pup actions have no effect.
  A first disagreement at 89 allows ticks 90–99. First disagreements at 90–99
  are horizon-censored even if the remaining observations contain three matches.
  Trials with no parental disagreement form a separate group. Both excluded
  groups have a null recovery outcome.
* **Recovery denominator.** `summary.parental_recovery.recovery_rate` divides
  `recovered_trials` by `eligible_trials`, with null for an empty denominator.
  The summary separately counts `non_recovered_trials`, `horizon_censored_trials`
  and `no_disagreement_trials`. Death before recovery, including on the initial
  disagreement, remains an eligible failure for `d < 90`. The simulator executes
  an action before checking death, so a fatal third matching action completes
  recovery. Death subsequently cannot reverse recovery. This measure is separate
  from joint survival, teacher-trajectory predictions and paired-action matches.
* **Family outcomes.** Each family contributes once, including extinction.
  Independence means the pup survives its first adult action. Parent-alive and
  posthumous independence partition these successes at that event. Joint
  survival requires independence **and both alive at tick 100**. Parent and
  pup survival are also reported individually. Use the supplied-family summary,
  since the inherited per-world natural-birth fraction is undefined with no new
  births. Trial event/death clocks count completed ticks, while action traces
  start at tick zero. Attendance divides attended by observed dependent ticks
  (at most 59 per pup). Successful feeding counts actual food takes. Parent
  exposure includes fatal ticks. Pup feeding rates use adult decisions.
  Absorbing follow-up adds no living exposure.

## Checks and execution boundary

The existing Python 3.12.14 environment matched `requirements-reproduction.txt`
exactly, including NumPy 2.5.4, Torch 2.14.1+cpu, pytest 9.1.1 and Matplotlib
3.11.2. `pip check` passed. No installation was needed.

| Suite | Result |
|---|---|
| Unchanged checkout at the requested commit | 414 passed in 25.28 s |
| Initial BC reconstruction | 439 passed in 27.97 s |
| Preservation review with parental recovery | 457 passed in 29.50 s, zero skips |

Run the regression suite from the repository root with the pinned environment.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export XDG_CACHE_HOME=/workspace/scratch/bc-cache MPLCONFIGDIR=/workspace/scratch/bc-mpl
.venv/bin/python -m pytest -q --tb=short
```

All 414 foundation cases and the original 25 BC cases passed again alongside
18 new cases. BC tests use synthetic tensors and small technical worlds only.
The BC test guard limits initialization to seeds 9,000,101–9,000,103. The
allocation test inspects integers without constructing study worlds. Existing
tests retain their historical replay fixtures, bounded optimizer steps and
sealed-seed rejection checks. New checks cover observed policy inputs, deterministic
collection, identity and split validation, one-ULP differences, hand-counted
metrics, analytical gradients and an independent Adam step for both architectures,
exact continuation including a short final batch, and a seven-example synthetic
schedule through epoch 40. Poisoning offline labels leaves autonomous trajectories
unchanged. Additional tests exercise frozen mode, source/checksum rejection,
mortality, joint outcomes, control policies and single matches with no later
opportunity. The preservation review adds tests of the parental streak, the
ten-tick window, horizon censoring, fatal actions, denominator accounting and
training continuation with an intervening sampled evaluation.
None of these checks estimates scientific performance.

### Proposed commands for later authorization only

These are separate examples for one initialization and one diagnostic panel per
invocation. Use a fresh external destination. The example initialization seed
0 is illustrative. No model seed schedule or statistical design is adopted here.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
bc=(.venv/bin/python experiments/behavioral_cloning.py)
base=/workspace/bc-reviewed-001
"${bc[@]}" collect --out "$base/data"
"${bc[@]}" train --data "$base/data" --architecture original --seed 0 --shuffle-seed 1729 --out "$base/original-0"
"${bc[@]}" train --data "$base/data" --architecture deep --seed 0 --shuffle-seed 1729 --out "$base/deep-0"
"${bc[@]}" evaluate --policy teacher --out "$base/teacher"
"${bc[@]}" evaluate --policy uniform --out "$base/uniform"
run="$base/original-0"
"${bc[@]}" evaluate --policy untrained --run "$run" --mode greedy --out "$run-init-greedy"
"${bc[@]}" evaluate --policy untrained --run "$run" --mode sampled --out "$run-init-sampled"
"${bc[@]}" evaluate --policy final --run "$run" --mode greedy --out "$run-final-greedy"
"${bc[@]}" evaluate --policy final --run "$run" --mode sampled --out "$run-final-sampled"
```

For the corresponding deep policy set `run="$base/deep-0"` before the last four
commands. The controls are shared. There is no matrix launcher, shift framework,
statistical analysis or final-test option.

### Compute estimates

A two-thread CPU timing check used 32 timed synthetic 256-row updates per
architecture (about 1.24 ms original, 2.72 ms deep per update). A populated
checkpoint occupied about 17 KB or 81 KB respectively. Four technical demonstration
worlds took about 0.34 s in total. Two technical diagnostic worlds including
teacher comparison and JSON serialization took about 0.11 s. These tiny checks
are sensitive to CPU scheduling, deaths, input composition, startup and file I/O.

At the historical training size only as a planning assumption, 143 batches per
epoch give 5,720 updates per model. The actual number is
`40 × ceil(training rows / 256)`. Allow roughly 30–90 s for both demonstration
splits, 15–60 s per model including scoring and plotting, and 8–30 s per diagnostic
invocation. For planning only, 16 models with both modes at initialization and
endpoint plus two shared controls would mean 656 checkpoints and 66 diagnostic
invocations. Reserve roughly 15–55 CPU wall-clock minutes sequentially and 1–2 GB
including JSON traces. No shifts or later statistical work are budgeted here.
These are projections, not measured campaign runtimes.

## Risks to review before scientific use

* The teacher is deterministic, fallible and memoryless. High imitation accuracy
  can reflect repeated observations and common stays. Rare movement errors may
  change all subsequent states. Sampling adds variability even with high greedy
  accuracy. A single matched action stream per geometry limits that inference.
* Trajectories have unequal lengths and mix parent and mature pup decisions.
  Decision-weighted scores give successful, longer-lived families more weight.
  The per-family endpoint keeps failures. Traces permit role-specific follow-up.
* The eight diagnostic seeds give eight geometry clusters. Conditions, ticks and
  recurrent visits are correlated. Reusing held-out curves or the historical
  diagnostic panel for model selection would weaken later claims. Epoch 40 is
  fixed. No inference about unseen environmental shifts is available here.
* The two policies differ in width, depth, parameters and compute. Their comparison
  cannot isolate depth. Partial observation, hand-coded neglect and automatic
  feeding limit interpretation. Supplying one family and disabling reproduction
  cannot establish colony persistence, biological caregiving or transfer.
* External historical artifacts remain unverified. Neither exact historical
  shuffle order nor historical dataset counts have been established. The
  experimental protocol, statistical units and any shifts still need independent
  review before future execution.

## Preservation inventory and AI-use log

The Phase 1 preservation commit contains only the nine new paths below.
Caches, generated datasets, checkpoints, local environments and review
archives are excluded.

| Path | Purpose |
|---|---|
| `docs/BC_PHASE1.md` | Foundation audit, reconstruction choices, validation and AI-use record |
| `experiments/behavioral_cloning.py` | Explicit single-operation CLI |
| `src/bc/__init__.py` | Separate package |
| `src/bc/artifacts.py` | Source/runtime identity, hashes, frozen mode and exclusive outputs |
| `src/bc/data.py` | Panel checks, teacher collection, dataset validation and storage |
| `src/bc/metrics.py` | Exact input overlap and classification diagnostics |
| `src/bc/training.py` | Supervised updates, curves, checkpointing and restoration |
| `src/bc/evaluation.py` | Closed-loop controls, outcomes, offline agreement and parental recovery |
| `tests/test_bc.py` | Bounded BC regressions |

The researchers supplied the question, task, teacher, target architectures,
historical recipe, reference counts, seed blocks, the corrected parental
recovery definition and authorization limits.
OpenAI Codex audited Git and the committed implementation, inspected dependency
versions, designed the deterministic reconstruction and metric definitions,
wrote the new pipeline, CLI, diagnostics, plot code, tests and technical record,
and ran the engineering checks and timing probes. In the preservation review,
Codex implemented the researchers' stricter recovery criterion, added regression
cases and reviewed the Git changes. This was substantial assistance
with implementation and methodology. Codex did not recover missing artifacts,
train scientific models, run study panels, draw scientific conclusions or write
the academic paper. The students still need to review and understand the code,
verify future results and combine this record with earlier assistance for the
course declaration in `docs/SUBMISSION_CHECKLIST.md`.
