# Prospective design · Does learner-induced coverage improve caregiving?

**For independent review only.** This proposal has no launcher, student data,
trained models, diagnostic results or shifted worlds. All new seed allocations,
budgets and analyses below are proposals. Nothing in this document authorizes
execution or changes the existing seed guard.

## Scientific question and original method

Does changing who visits the training observations improve autonomous
caregiving at equal supervised budgets? Does that effect differ between the
234-parameter original MLP and the 5,382-parameter deep MLP? How do the resulting
policies behave on inputs absent from the original demonstrations?

We verified the paper by Stéphane Ross, Geoffrey J. Gordon and J. Andrew
Bagnell (2011) at PMLR, [A Reduction of Imitation Learning and Structured
Prediction to No-Regret Online Learning](https://proceedings.mlr.press/v15/ross11a.html),
AISTATS, 15, 627–635. The [full paper](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf)
separates expert-induced and learner-induced distributions in §§2–3.
Algorithm 3.1 on p. 630 alternates trajectory collection, expert labeling,
aggregation and supervised fitting. It allows an expert mixture and returns a
validation-selected policy. The paper also discusses expert-only initialization
followed by fully learner-controlled trajectories. Its theory concerns regret
and induced-distribution loss under assumptions, including bounded, strongly
convex losses in Theorem 3.1. Cost transfer also depends on the consequences
of mistakes. Nonconvex neural training with Adam, unbounded cross-entropy,
finite subsampling and a fallible expert offer no such guarantee here.

We propose a **budgeted DAgger variant**. Use learner-controlled actions after
the common expert phase, label a fixed systematic subsample from each complete
family, continue optimization and report the final policy at a fixed update.
The subsampling, finite optimization and fixed endpoint are study choices.

## Six cells and 48 trained endpoints

Every cell uses initialization indices 0 through 7. Pair all three methods
within each architecture. Pair both architectures on the world and shuffle
schedule and by replicate index. Their weight tensors have different shapes.

| Architecture | Method | Runs | Supervised labels per run | Adam updates per run |
|---|---|---:|---:|---:|
| Original 12→12→6 | Fixed BC | 8 | 36,422 | 5,720 |
| Original 12→12→6 | Matched expert-only BC | 8 | 59,462 | 5,720 |
| Original 12→12→6 | Budgeted DAgger | 8 | 59,462 | 5,720 |
| Deep 12→64→64→6 | Fixed BC | 8 | 36,422 | 5,720 |
| Deep 12→64→64→6 | Matched expert-only BC | 8 | 59,462 | 5,720 |
| Deep 12→64→64→6 | Budgeted DAgger | 8 | 59,462 | 5,720 |

The requested four cells give 32 endpoints. The additional 16 are essential
for interpretation. **DAgger minus matched expert-only BC** is the primary
method contrast. It controls the number of admitted labels, schedule, actor
initialization, optimizer work and initial environments. DAgger minus fixed BC
measures the full practical change, including extra data and interactions.
Matched BC minus fixed BC measures the bundled change from new expert examples,
more initial environments and altered sampling. These latter two contrasts
cannot identify the effect of learner-induced coverage by themselves.

## Training protocol

1. **Common start.** Load the exact Phase 2 training rows from
   [the dataset audit](BC_PHASE2.md). Verify the dataset SHA-256
   `cb5a03698b04c6bab7922a1f48480894733f4c51a70b5d0c2e2a1006a9546b77`.
   Only 9,002,000–9,002,015 × 18 conditions enter the initial training set.
   Keep all 36,422 decisions, including failures and duplicates. Use the existing
   PyTorch initialization, tanh networks, mean unweighted six-class cross-entropy,
   Adam at 0.003, and the original batch schedule. No tuning, extra objectives,
   masks, class weights, entropy bonus or augmentation.
2. **Match initialization exactly.** For each architecture and seed, save
   the initialized policy hash and train the common first eight epochs once.
   Fork independent copies of the epoch-8 policy, Adam moments and counters,
   and permutation state into three branches. Check both initial and fork
   hashes across methods. Fixed BC completes the unchanged 40 epochs on the
   original dataset. It requires no interactive training rounds.
3. **Four rounds.** Use the following fresh, mutually disjoint, training-only
   geometry blocks within the permitted V2 technical namespace. Each seed
   crosses all 18 original conditions. No world has been generated to select
   these blocks. Use the same 288 initial families per round across all
   matched methods, seeds and architectures. Verify seed, condition, initial
   configuration and fingerprint pairs before analysis. Use world seed as the
   local action seed, as in V2. Never substitute or extend a difficult block.
4. **Controllers.** For matched BC collect complete trajectories under
   `CareControl('forage_care')`. For DAgger deploy the current frozen student
   greedily for all adult actions including those of mature pups. The implied
   expert action probabilities for the initial phase and four rounds are
   (1, 0, 0, 0, 0). No interventions or live expert corrections. Preserve
   natural death, absorbing time and 100-tick follow-up. All trajectories for
   one round finish before label queries or optimizer work. Greedy collection
   matches the primary deployment and avoids exploration noise as another factor.
5. **Equal target-label slots.** In each completed family use the ordered
   sequence of all adult decisions (tick, then actor). For length L and a
   preassigned uniform offset u in [0,1), choose zero-based positions
   floor((j + u) × L / 20) for j = 0,…,19. Use a private CPU Torch generator,
   seed 271828, to draw one float64 offset per family in round, ascending seed,
   then condition order. Store the full schedule and reuse it for both arms,
   both architectures and all initializations. Systematic sampling covers the
   lifetime, gives equal inclusion probability within a trajectory and has no
   correction-only, success-only or novelty-only selection. Different lengths
   can imply different absolute ticks, roles and histories. They are recorded.
6. **Feasibility.** There are at least 22 parental decisions in this fixed task.
   The lowest energy is 6, the maximum per-tick spend is 0.25 + 0.025 with
   only one other body, reproduction is disabled, and minimum lifespan is 720
   at starting age 120. Fatal actions are retained. Thus 20 distinct positions
   per family are feasible even without food. A shorter trace signals a protocol
   violation. Halt for review and retain the trace. Do not replace it.
7. **Labels and aggregation.** Use the steering teacher's chosen actions at
   the selected expert positions. Query the same teacher on the selected
   student float32 observations offline, including actions already correct.
   Only authorized training rows can enter an aggregate. Preserve the source
   episode, selection index, role, raw observation, action, label and policy
   hash. Append in round, seed, condition and selected-position order. Keep
   all original examples, all earlier rounds and repeated labels. The forty
   epochs of fixed BC remain a separate baseline.
8. **Continue optimization.** Retain weights and Adam across rounds. Retraining
   from scratch would spend a different fraction of a fixed update budget
   relearning the original mapping. Continuing also introduces path dependence,
   so use the same schedule in matched BC. Initialize the private permutation
   generator once with 1729. It advances continuously from the common fork.
   Neither rollout nor analysis consumes it. Both matched arms have identical
   aggregate lengths and index permutations. Resetting the sampler cursor at
   a round boundary discards only the unused permutation tail. No examples
   are deleted from the aggregate.

| Phase | Fresh geometry seeds | New admitted labels | Cumulative labels | Cumulative Adam steps |
|---|---|---:|---:|---:|
| Common start | 9,002,000–9,002,015 | 36,422 | 36,422 | 1,144 |
| Round 1 | 9,008,000–9,008,015 | 5,760 | 42,182 | 2,288 |
| Round 2 | 9,008,016–9,008,031 | 5,760 | 47,942 | 3,432 |
| Round 3 | 9,008,032–9,008,047 | 5,760 | 53,702 | 4,576 |
| Round 4 | 9,008,048–9,008,063 | 5,760 | 59,462 | 5,720 |

One fixed BC epoch uses 142 full batches of 256 plus 70 examples in the last
batch. For both growing datasets use the same 143 batch sizes per reporting
interval. Draw from concatenated fresh random permutations of the current
aggregate, crossing permutation boundaries as needed. Keep the cursor between
intervals within each round. Eight intervals give 291,376 example presentations
and 1,144 steps per phase. Each model gets 1,456,880 presentations and 5,720
steps, with a common batch-size sequence. Only fixed BC's intervals are literal
full epochs after the fork. Later additions get fewer passes. This timing is
identical across the matched arms. Compare curves by optimizer step and cumulative
label count.

## Budget accounting and residual differences

Both matched arms add exactly 4 × 16 × 18 × 20 = **23,040 supervised targets**
from the same 1,152 initial families. An expert-only trajectory cache can be
shared across all 16 matched BC endpoints. Each DAgger endpoint needs its own
trajectories. No learned weights, visited inputs or corrections are exchanged
between student runs. Compare the two methods on identical initial environments
even if subsequent food replenishment, survival, actor mix or trajectory length
diverge. All six cells retain the same simulator and initial-state distribution.

Keep separate ledgers for labels admitted to learning, raw expert decisions,
environment steps, queries used solely to validate or score, and actual time.
The teacher must steer every adult action on expert rollouts. Only 20 actions
per family are admitted as training labels. Other steering actions are
quarantined. DAgger requires exactly 20 offline training-label queries per
family and no teacher steering. The steering cost is 25,344–162,432 actions
for one extra expert cache, depending on survival. The raw expert-call budgets
therefore differ. DAgger and matched BC use the same number of supervised
targets and training families. Do not claim equal annotation labor, equal wall time
or equal distinct input counts. Across the 16 students the offline training
queries total 368,640, excluding validation. Log actual unique inputs and cache
reuse separately from cumulative per-run counts.

Equal sampling per family changes the weighting of the new data relative to
the original decision-weighted demonstrations. It prevents longer-lived
students from receiving a larger target budget. This is why the matched arm
must also use 20 positions per family. The matched effect is the effect of
the **source of visited observations** under this policy and schedule. It
includes changes in frequency, severity, actor and time composition. It cannot
isolate a causal effect of the number of distinct observations alone.

## Data boundaries, checkpoints and learning dynamics

* Reserve 9,004,000–9,004,005 for fixed held-out demonstration diagnostics.
  Never train, choose examples or stop on those outcomes. Reserve
  9,006,000–9,006,007 for a later, separately authorized diagnostic comparison.
  No gradient, aggregate, controller tuning or model selection uses that panel.
  All 4,000,000–4,999,999 seeds and earlier sealed sets remain inaccessible.
  Use a closed allowlist of training blocks verified before any construction
  and again on every aggregate append. Reject foreign world IDs, split names,
  roles outside 0/1, unexpected label provenance or missing hash links.
* Save initialization, every 143-step boundary, pre-collection weights, frozen
  rollouts, post-collection aggregates and round boundaries. Each receipt binds
  code, runtime, original data identity, cumulative data digest, policy and
  optimizer state, generator states, pending permutation and cursor, round,
  interaction and query counts. Store full source snapshots. Use exclusive
  paths, verify hashes and require deterministic replay of one complete next
  batch and the next selected positions using technical fixtures before a run.
  A restart must distinguish collection complete from data already appended.
  Maintain the Phase 2 source boundary and keep any future aggregate loader
  separately versioned. Bind its coverage reference to the correct checkpoint.
* Log loss, accuracy, confusion, movement and conflict performance on the same
  original train and held-out data through all 41 boundaries. Also report
  current-aggregate loss and per-round new-input counts. Changing training
  distributions make aggregate losses alone hard to compare. For trajectories
  report coverage relative to both the original fixed data and each model's
  own cumulative training set, with the common diagnostic teacher reference
  separately. Use exact float32 identities, unique and decision weighting,
  argmax and executed agreement, teacher probability, entropy and logit margin.
  Report newly covered inputs on a common teacher panel as well as learner
  visits. A learner can increase apparent coverage by collapsing onto easy states.
* Freeze the endpoint at step 5,720. No best-checkpoint selection. After
  training, and only when authorized, evaluate greedy policies at steps 0,
  1,144, 2,288, 3,432, 4,576 and 5,720. Sample at initialization and endpoint.
  Reuse identical prefix evaluations within each architecture and seed. Include
  the shared teacher and sampled uniform control once each. No updates follow
  any scientific evaluation. No sensory or environmental shifts are specified
  or executed in this phase.

## Statistical plan and interpretation

The primary descriptive deployment outcome is **greedy joint survival** on all
144 diagnostic families per endpoint. Each family scores one if the pup reached
independence and both are alive at 100. Death or extinction is a failure.
Average within each of the eight geometry seeds over the same 18 conditions
and then equally across geometries. Average matched percentage-point
differences over the eight paired initializations, showing all eight values.
Each pair has a 144-family matched comparison. Rows, repeated actions and
individual conditions are not independent training replicates.

Prespecify three primary contrasts on this scale.

1. Budgeted DAgger minus matched BC in the original network.
2. Budgeted DAgger minus matched BC in the deep network.
3. Interaction, computed per replicate as the deep contrast minus the original
   contrast. Also show deep minus original within each arm. Equal seed indices
   synchronize the design but cannot make architectures share weight tensors.

Report paired means, medians, individual paired differences and 95% descriptive
percentile bootstrap intervals (10,000 paired initialization resamples with
replacement, fixed seed 314159). These intervals condition on the fixed geometry
panel and shared training data. For sensitivity, also resample the eight
geometry clusters independently of the eight initialization pairs, retaining
the full crossing and all 18 conditions in each selected geometry. Display
leave-one-geometry-out contrasts. With eight clusters both ways, interval
coverage may be poor. For a prespecified two-sided paired sign-flip sensitivity
test use all 256 sign assignments on replicate differences, with the absolute
mean as statistic, ties included and Holm adjustment over the three contrasts.
This sensitivity analysis requires independent, sign-symmetric differences
under the null. Method assignment itself is deterministic. With eight pairs
the smallest attainable two-sided p-value is 2/256 before correction. No claim of equivalence from nonsignificance.

Secondary results include sampled deployment, comparison with fixed BC,
independence, living-parent and posthumous outcomes, parent survival, exposure,
feeding, conflict and movement performance, first parental disagreement and
three-in-ten recovery. Show eligibility, censoring and deaths explicitly.
Recovery conditions on a policy-dependent event, so its denominator can shift.
Report decision-level and input-level accuracy by novelty and class. Separate
coverage changes from differences in behavior on common inputs. Trajectory
novelty and survival are jointly determined. Their correlation is descriptive.
No inferential selection of a favorable stratum, round or mode.

For a like-for-like novelty comparison, fix seen and unseen strata using
the original 36,422 rows on the same held-out observations for every model.
Recompute coverage against each aggregate as a separate descriptive measure.
Report the fraction of each round's admitted observations absent from the
previous aggregate, both by decision and by distinct input. Break down
new coverage by action and role, along with teacher agreement before the
round. This distinguishes repeated corrections on familiar inputs from
newly covered inputs. Estimate agreement using both weighting schemes throughout.

The diagnostic panel is a development panel. A separate later protocol must define any
robustness shifts, matched evaluation worlds and multiplicity rules before
claiming transfer beyond this distribution.

## Resources and decision value

* Logical training work is 48 × 5,720 = 274,560 Adam steps and 69,930,240
  presentations. Sharing each eight-epoch prefix reduces physical work to
  237,952 steps and 60,606,208 presentations. There are 1,968 logical boundary
  checkpoints or 1,680 distinct scheduled snapshots with shared prefixes.
  Extra round receipts and replay archives are additional.
* The four rounds require 18,432 student families plus 1,152 expert families
  with the shared cache. That is at most 1,958,400 follow-up ticks and
  2,761,344 actual adult decisions. Record simulated and absorbing time
  separately. The existing Phase 2 demonstrations are reused.
* Future evaluation would require 224 distinct greedy panels (32 shared prefix
  and 192 later), 64 sampled neural panels and 2 shared control panels.
  At 144 families each, that is 41,760 evaluated families. The present evaluator
  also runs matched teacher trajectories, for 83,520 world executions and at
  most 11,776,320 simulated adult decisions, plus offline scoring.
* Planning estimates only. The Phase 2 teacher took about 30 s per 396 families
  on two CPU threads. Phase 1 synthetic minibatches took about 1.24 ms
  original and 2.72 ms deep. Allow 15–60 s per fit, 30–100 ms per training
  rollout and 10–45 s per diagnostic panel with paired traces. These imply
  roughly 70–300 minutes sequentially before contingencies. Reserve 2–6 hours
  and 12–25 GB uncompressed for receipts, aggregates, checkpoints and
  verbose trajectory JSON. The 1,680 scheduled snapshots alone would take
  around 82 MB at Phase 1 sizes of 17 and 81 KB equally represented, before
  adding sampler state. Budget roughly 0.5–1.5 KB per decision in expanded
  JSON for up to 14.54 million training and evaluation trace rows. The
  current workspace has about 7.5 GiB free. Confirm capacity or use verified lossless
  compression before approval. Keep the full evidence. These estimates
  exclude shifted evaluations and any sealed panel.

**Recommendation.** DAgger is worthwhile as a controlled test of a specific
failure mechanism. It is inexpensive to query this deterministic teacher on
novel observations, and matched BC distinguishes more expert data from
learner-induced visits. The current audit already shows high duplication,
a stay majority, directional asymmetry and a large movement-composition gap.
Student errors may lead to unseen states where corrections help. They can
also lead to irreversible starvation, late neglect, repeated uninformative
states or behavior beyond the teacher's competence. The teacher may give
identical but suboptimal actions in observationally indistinguishable hidden
states. More labels cannot supply memory, reveal hidden food, correct a
systematically biased expert or guarantee useful exploration. A small MLP
may trade rare recovery behavior against common accuracy. A deep MLP might
already approximate the rule. Four rounds may add little or even hurt.

A null or negative matched contrast addresses the research question. Stronger
coverage without better joint survival is informative. A gain over fixed BC
alone would leave additional supervision and world diversity as explanations.
No outcome, including a positive one, by itself demonstrates robustness to
new environments or the necessity of depth. The two architectures differ
in width, depth and parameter count together. Interpret their contrast as
an architecture comparison. One fixed shuffle order and one shared training
panel leave sensitivity to those choices unresolved. A single sampled
replicate per family also limits precision about action-sampling variability.
