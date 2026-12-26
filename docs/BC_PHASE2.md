# Phase 2 · Coverage diagnostics and demonstration audit

This record describes teacher demonstrations. No trained student, diagnostic
world, final-test world or shifted environment contributed data. The only
scientific runs were the two fixed demonstration splits and one independent
repeat for verification. No student performance has been measured.

**Key finding.** The held-out world seeds are disjoint, yet 10,487 of 13,348
held-out decisions (78.57%) have an exact training observation. Only 2,468 of
4,080 distinct held-out observations (60.49%) are shared. Movement accounts for
1,409/2,861 (49.25%) of decisions on unseen inputs versus 2,464/10,487 (23.50%)
on seen inputs. An accuracy gap between these groups could reflect class mix
as well as novelty. Report movement and per-action performance within each.

## Source and validation boundary

Repository `ferolaa/alife-utopia`, branch `dlai-generalization-v4`, starting
commit `f242bc4f538493e480e8bbcefc9b1d65b3bdd990`. The pre-collection source
snapshot overlays the Phase 2 changes on this commit. The commit alone cannot
regenerate this version. The package contains the sources and their SHA-256
values in `freeze.json`. No collection or evaluation source changed after freeze.

* Python 3.12.14, PyTorch 2.14.1+cpu with two threads, NumPy 2.5.4. The pinned
  environment matched `requirements-reproduction.txt`. No dependencies added.
* Before changes, 457 tests passed in 31.26 s. After changes, 465 passed in
  29.35 s. All earlier case IDs were retained with zero skips. The inherited
  regression suite uses toy optimizer checks and technical fixtures. No model
  fitting on study data or RL experiment was run.
* The eight new cases cover confidence calculations, ties and extreme logits,
  exact input identity, repeated stochastic decisions, distinct comparison sets,
  both deployment modes, trace ordering, dataset mismatch, RNG isolation and
  offline audit integrity. The original synthetic CLI test supplies a synthetic
  coverage reference. The label-poisoning test now allows only the label and
  statistics derived from the label to change.
* The two independent collections ran in fresh processes with Python hash seeds
  0 and 73 (30.363 and 30.230 seconds). The NPZ files, manifest and offline audit
  matched byte-for-byte. The second collection contributes no additional cases.
  An independent NumPy check of the saved rows also verified the teacher rule,
  actual family and actor clocks, overlap, counts, labels and SHA-256 values.

| Artifact | SHA-256 |
|---|---|
| Frozen source manifest | `bd90d3ae0af15e674bc5a9e81e4db4db9eb76033c24b7e02dce98794900d171d` |
| Dataset identity | `cb5a03698b04c6bab7922a1f48480894733f4c51a70b5d0c2e2a1006a9546b77` |
| data/dataset.json | `47ae3a8183a489bd0dfdf4b92438788a4f0687897d7ca163a8f72a29ef7685e8` |
| data/train.npz | `0dfaa1daab978c9dceee2204d7f9394f77e393fb4f6e28eafdc2f52a724b708d` |
| data/heldout.npz | `6eb3f95f2fb60712adf7235d6265156ce695791ad41b9440cc2df203efb1544a` |
| audit/audit.json | `47637f074877dd816368a158120a284fd5714cf7d927eefb6a97745e5ee0b9b8` |

The dataset identity hashes canonical metadata before inserting the identity
itself. The manifest file hash covers the final serialized bytes. Schema
`bc-2` includes generation settings and teacher outcomes. Reuse the archived
dataset for all matched runs. Changes to Git HEAD alone do not invalidate
loading the original files. A fresh collection at another HEAD can have the
same NPZ bytes with a different identity because the manifest records HEAD.
Runtime or hashed source drift causes rejection. Keep later implementations
outside the frozen package or formally review a versioned migration. Never
disable the identity checks to load a different dataset.

## Diagnostics contract for later deployment

The Phase 1 examples for neural evaluation now additionally require
`--data PATH_TO_MATCHING_DATASET`. This applies to the final checkpoint and
the untrained control. The CLI checks the run, checkpoint, dataset identity,
both split file hashes, source and runtime before any rollout. Only the training
observation matrix is decoded for coverage, after both sets of trajectories
are complete. The evaluator never passes demonstration labels or training
observations to an actor. Controls may optionally use a reference dataset.
The low-level policy-only API remains available for bounded fixtures.

* `diagnostics.training_coverage.student_states` and `.teacher_states` use
  the training reference. `diagnostics.diagnostic_teacher_coverage` compares
  student visits with the pooled diagnostic teacher visits. Phase 1's original
  `student_states.seen` and `.unseen` under diagnostics retain that latter
  meaning. Mixing up the two reference sets would change the question.
* All, seen and unseen groups report decision and distinct-observation counts.
  Identity uses all 48 bytes of the 12-channel float32 input, including signed
  zero. Each decision gets equal weight in the first estimate. For the second,
  average within each identity before averaging identities equally. Sampling
  the same input multiple times can give several different actions. Empty
  groups have null estimates.
* A pass-through recorder copies the original neural logits in the actual
  per-tick batches before any greedy transformation. The observation, actor,
  tick, teacher label and action remain aligned. Each neural trace reports
  action agreement, first-maximum argmax and its agreement, softmax probability
  of the teacher label, categorical entropy in nats and highest minus second
  highest logit. Statistics use float64 arithmetic on the recorded values.
  Both weighting schemes cover all five scores.
* In the student trace, the action is executed. In the teacher trace it is a
  counterfactual student choice on the expert's inputs, using a separate local
  generator. No second sample is drawn to estimate argmax agreement. On
  sampled trajectories argmax describes those same visits. A full greedy trajectory
  may visit different states. The stricter Phase 1 parental recovery rule and
  distinct joint-survival endpoint remain unchanged.

## Collection and sampling units

The unchanged `CareControl('forage_care')` acts in `supplied-care-v3.0`.
Each geometry seed is crossed with all 18 ordered conditions. A family is
identified by seed and condition. A layout includes grid, boundary, spread,
nest position and feeder bearing. An initial map further specifies actual food,
feeder and nest squares. Parent energy and relative position vary on shared
maps. The initial fingerprint additionally includes agent state. No seed,
layout, initial map or initial fingerprint is shared between these splits.

| Quantity | Training | Held out |
|---|---:|---:|
| Inclusive geometry seeds | 9,002,000–9,002,015 | 9,004,000–9,004,005 |
| Seeds and distinct layouts | 16 | 6 |
| Distinct initial maps | 48 | 18 |
| Families and distinct initial fingerprints | 288 | 108 |
| Historical decision count | 36,422 | 13,348 |
| Collected decisions | 36,422 | 13,348 |
| Difference | 0 | 0 |
| Parent decisions | 26,172 / 36,422 | 9,576 / 13,348 |
| Adult offspring decisions | 10,250 / 36,422 | 3,772 / 13,348 |
| Distinct observations | 6,267 / 36,422 | 4,080 / 13,348 |
| Parent and adult offspring distinct inputs | 5,586 and 681 | 3,653 and 427 |
| Singletons among distinct observations | 1,398 / 6,267 | 1,125 / 4,080 |
| Highest frequency of one observation | 172 / 36,422 | 60 / 13,348 |
| Contradictory identities | 0 / 6,267 | 0 / 4,080 |

There are 49,770 decisions, 7,879 distinct inputs and zero conflicting labels
across the union. All 396 families were followed through tick 100 including
absorbing remainders. The counts include fatal actions and the pup's first adult
action at tick 59. No observations were removed or reweighted. The historical
reference counts agree, but counts cannot authenticate unavailable historical
bytes, shuffle order or model results.

## Action balance and exact coverage

Each percentage uses the decision total in its column. Distinct counts give
one vote per exact observation. A reproduction attempt is available to neural
agents but never demonstrated. Consequently the full six-class frequency ratio
has a zero denominator. The largest to smallest positive count ratios are
27,746/765 = 36.27 and 9,475/450 = 21.06. Always predicting stay would score
76.18% and 70.98% on the respective rows, compared with 60.00% and 61.91%
on distinct inputs. These are arithmetic baselines only.

| Action | Train decisions / 36,422 | Held out / 13,348 | Train distinct / 6,267 | Held-out distinct / 4,080 | Held-out seen / 10,487 | Held-out unseen / 2,861 |
|---|---:|---:|---:|---:|---:|---:|
| Stay | 27,746 (76.18%) | 9,475 (70.98%) | 3,760 | 2,526 | 8,023 | 1,452 |
| North | 881 (2.42%) | 576 (4.32%) | 492 | 298 | 239 | 337 |
| South | 765 (2.10%) | 580 (4.35%) | 327 | 310 | 182 | 398 |
| East | 5,407 (14.85%) | 2,267 (16.98%) | 1,023 | 636 | 1,849 | 418 |
| West | 1,623 (4.46%) | 450 (3.37%) | 665 | 310 | 194 | 256 |
| Reproduce | 0 | 0 | 0 | 0 | 0 | 0 |
| Any movement | 8,676 (23.82%) | 3,873 (29.02%) | 2,507 | 1,554 | 2,464 | 1,409 |

| Query relative to other split | Seen decisions | Unseen decisions | Shared identities | Exclusive identities |
|---|---:|---:|---:|---:|
| Held out relative to train | 10,487 / 13,348 | 2,861 / 13,348 | 2,468 / 4,080 | 1,612 / 4,080 |
| Train relative to held out | 26,367 / 36,422 | 10,055 / 36,422 | 2,468 / 6,267 | 3,799 / 6,267 |
| Held-out parents relative to train | 7,237 / 9,576 | 2,339 / 9,576 | 2,207 / 3,653 | 1,446 / 3,653 |
| Held-out adult offspring relative to train | 3,250 / 3,772 | 522 / 3,772 | 261 / 427 | 166 / 427 |

For a distinct-observation view of the same movement gap, 831/2,468 (33.67%)
shared held-out inputs and 723/1,612 (44.85%) unseen inputs carry movement
labels. The gap narrows when every identity gets one vote.

| Actor and split | Decisions | Stay | North | South | East | West | Reproduce |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train parent | 26,172 | 19,469 | 710 | 612 | 3,938 | 1,443 | 0 |
| Train adult offspring | 10,250 | 8,277 | 171 | 153 | 1,469 | 180 | 0 |
| Held-out parent | 9,576 | 6,679 | 428 | 432 | 1,665 | 372 | 0 |
| Held-out adult offspring | 3,772 | 2,796 | 148 | 148 | 602 | 78 | 0 |

## Teacher behavior and exposure

| Outcome | Training | Held out |
|---|---:|---:|
| Pup independence | 250 / 288 (86.81%) | 92 / 108 (85.19%) |
| Living parent at independence, per family | 250 / 288 | 92 / 108 |
| Posthumous independence, per success | 0 / 250 | 0 / 92 |
| Parent alive at 100 | 239 / 288 (82.99%) | 84 / 108 (77.78%) |
| Pup alive at 100 | 250 / 288 | 92 / 108 |
| Independence and both alive at 100 | 236 / 288 (81.94%) | 84 / 108 (77.78%) |
| Attendance per observed dependent tick | 13,517 / 16,061 (84.16%) | 4,994 / 5,980 (83.51%) |
| Parents feeding at least once | 239 / 288 | 84 / 108 |
| Successful parent meals per parent tick at risk | 3,390 / 26,172 | 1,098 / 9,576 |
| Offspring feeding at least once per supplied pup | 119 / 288 | 39 / 108 |
| Successful offspring meals per adult offspring decision | 2,035 / 10,250 | 567 / 3,772 |
| Food–care conflicts per decision | 5,562 / 36,422 | 1,974 / 13,348 |
| Conflicts per parent decision | 5,562 / 26,172 | 1,974 / 9,576 |
| Conflict where both goals require movement | 2,086 / 5,562 | 790 / 1,974 |
| Food chosen on conflict | 1,168 / 5,562 | 422 / 1,974 |
| Care chosen on conflict | 4,394 / 5,562 | 1,552 / 1,974 |

Conflict requires positive food closeness and pup need and different greedy
directions under the teacher's tie rule. It includes staying at one goal.
All conflicts involve parents. No other action was chosen on these rows.
Measures of successful meals count actual food takes. Pup survival and parental
survival can diverge after independence. For example, 14/250 training successes
and 8/92 held-out successes lost their parent by 100 despite a living parent at
independence. No posthumous successes were observed in these demonstrations.

## Energy and environmental coverage

| Quantity | Training | Held out |
|---|---:|---:|
| Normalized observed energy range | 0.000417–1.0 | 0.002500–1.0 |
| Energy below 0.15 | 4,636 / 36,422 | 1,914 / 13,348 |
| Energy from 0.15 to below 0.40 | 17,618 / 36,422 | 6,546 / 13,348 |
| Energy at least 0.40 | 14,168 / 36,422 | 4,888 / 13,348 |
| Size 24 / 32 | 7 / 9 of 16 seeds | 3 / 3 of 6 seeds |
| Walls / torus | 8 / 8 of 16 seeds | 4 / 2 of 6 seeds |
| Spread 0 / 1 (one / three food items) | 8 / 8 of 16 seeds | 2 / 4 of 6 seeds |
| North / south / east / west from nest to feeder | 2 / 4 / 6 / 4 of 16 seeds | 2 / 2 / 2 / 0 of 6 seeds |

Each starting energy occurs in 96/288 training and 36/108 held-out families.
Each food distance has the same counts. Each parent distance occurs in
144/288 training and 54/108 held-out families.

No held-out layout has the feeder west of the nest. Westward **actions** are
still observed. The teacher goes east when hungry below 0.15 with no positive
food signal or pup direction. That fallback accounts for 2,341/5,407 east
actions in training and 1,078/2,267 held out. Every east-facing family achieved
joint survival (108/108 and 36/36). These direction comparisons are descriptive
and entangled with the other geometry features. Keep this limitation visible.
No split was adjusted after observing it.

### Factorial strata

For each row below the three success columns give independence, parental
survival and joint survival, in that order, out of the **same supplied family
count**. Each seed contributes exactly one family per condition. Food and
parent distances are measured from the pup. The number of adult decisions
depends on survival.

| Food | Energy | Parent | Train decisions | Train outcomes | Held-out decisions | Held-out outcomes |
|---:|---:|---:|---:|---|---:|---|
| 4 | 6 | 0 | 2,256 | 16/16, 16/16, 16/16 | 846 | 6/6, 6/6, 6/6 |
| 4 | 6 | 4 | 2,256 | 16/16, 16/16, 16/16 | 846 | 6/6, 6/6, 6/6 |
| 4 | 12 | 0 | 2,256 | 16/16, 16/16, 16/16 | 846 | 6/6, 6/6, 6/6 |
| 4 | 12 | 4 | 2,256 | 16/16, 16/16, 16/16 | 846 | 6/6, 6/6, 6/6 |
| 4 | 20 | 0 | 2,256 | 16/16, 16/16, 16/16 | 846 | 6/6, 6/6, 6/6 |
| 4 | 20 | 4 | 2,256 | 16/16, 16/16, 16/16 | 846 | 6/6, 6/6, 6/6 |
| 6 | 6 | 0 | 1,086 | 6/16, 6/16, 6/16 | 378 | 2/6, 2/6, 2/6 |
| 6 | 6 | 4 | 2,256 | 16/16, 16/16, 16/16 | 846 | 6/6, 6/6, 6/6 |
| 6 | 12 | 0 | 1,369 | 6/16, 7/16, 6/16 | 470 | 2/6, 2/6, 2/6 |
| 6 | 12 | 4 | 2,256 | 16/16, 16/16, 16/16 | 846 | 6/6, 6/6, 6/6 |
| 6 | 20 | 0 | 2,088 | 16/16, 9/16, 9/16 | 750 | 6/6, 2/6, 2/6 |
| 6 | 20 | 4 | 2,256 | 16/16, 16/16, 16/16 | 846 | 6/6, 6/6, 6/6 |
| 8 | 6 | 0 | 1,203 | 7/16, 7/16, 7/16 | 378 | 2/6, 2/6, 2/6 |
| 8 | 6 | 4 | 2,256 | 16/16, 16/16, 16/16 | 846 | 6/6, 6/6, 6/6 |
| 8 | 12 | 0 | 1,516 | 7/16, 9/16, 7/16 | 470 | 2/6, 2/6, 2/6 |
| 8 | 12 | 4 | 2,256 | 16/16, 16/16, 16/16 | 846 | 6/6, 6/6, 6/6 |
| 8 | 20 | 0 | 2,088 | 16/16, 9/16, 9/16 | 750 | 6/6, 2/6, 2/6 |
| 8 | 20 | 4 | 2,256 | 16/16, 16/16, 16/16 | 846 | 6/6, 6/6, 6/6 |

### Geometry clusters

Each row represents one seed crossed with 18 conditions. Outcome order is the same as above.

| Split | Seed | Size | Edges | Spread | Bearing | Decisions | Outcomes |
|---|---:|---:|---|---:|---|---:|---|
| train | 9,002,000 | 32 | torus | 1 | south | 2,068 | 14/18, 12/18, 12/18 |
| train | 9,002,001 | 24 | torus | 0 | north | 2,068 | 14/18, 12/18, 12/18 |
| train | 9,002,002 | 32 | torus | 0 | north | 2,068 | 14/18, 12/18, 12/18 |
| train | 9,002,003 | 24 | torus | 0 | west | 2,380 | 16/18, 17/18, 16/18 |
| train | 9,002,004 | 24 | walls | 1 | east | 2,538 | 18/18, 18/18, 18/18 |
| train | 9,002,005 | 24 | walls | 1 | south | 2,068 | 14/18, 12/18, 12/18 |
| train | 9,002,006 | 32 | walls | 0 | east | 2,538 | 18/18, 18/18, 18/18 |
| train | 9,002,007 | 32 | walls | 0 | east | 2,538 | 18/18, 18/18, 18/18 |
| train | 9,002,008 | 24 | torus | 0 | east | 2,538 | 18/18, 18/18, 18/18 |
| train | 9,002,009 | 24 | walls | 1 | east | 2,538 | 18/18, 18/18, 18/18 |
| train | 9,002,010 | 32 | torus | 0 | west | 2,169 | 14/18, 15/18, 14/18 |
| train | 9,002,011 | 24 | torus | 0 | south | 2,068 | 14/18, 12/18, 12/18 |
| train | 9,002,012 | 32 | walls | 1 | west | 2,068 | 14/18, 12/18, 12/18 |
| train | 9,002,013 | 32 | torus | 1 | west | 2,169 | 14/18, 15/18, 14/18 |
| train | 9,002,014 | 32 | walls | 1 | east | 2,538 | 18/18, 18/18, 18/18 |
| train | 9,002,015 | 32 | walls | 1 | south | 2,068 | 14/18, 12/18, 12/18 |
| heldout | 9,004,000 | 24 | walls | 0 | south | 2,068 | 14/18, 12/18, 12/18 |
| heldout | 9,004,001 | 32 | torus | 1 | east | 2,538 | 18/18, 18/18, 18/18 |
| heldout | 9,004,002 | 24 | walls | 1 | south | 2,068 | 14/18, 12/18, 12/18 |
| heldout | 9,004,003 | 32 | walls | 1 | north | 2,068 | 14/18, 12/18, 12/18 |
| heldout | 9,004,004 | 32 | torus | 0 | east | 2,538 | 18/18, 18/18, 18/18 |
| heldout | 9,004,005 | 24 | walls | 1 | north | 2,068 | 14/18, 12/18, 12/18 |

All 52/288 training and 24/108 held-out failures of joint survival occurred
with parents starting at the nest and food at distance 6 or 8. Starting four
squares toward the patch gave
144/144 training and 54/54 held-out joint successes. Distance 4 from the
nest gave 96/96 and 36/36. These subsets overlap. Initial configurations
are balanced by family, while longer-lived trajectories contribute more
supervised rows. These are related measurements within 16 and 6 geometry
clusters. They cannot establish population generalization or a causal effect
of bearing. The machine-readable audit includes outcomes by starting factor,
seed and factorial condition and action counts by actor.

## Preservation and assisted-development record

The dataset package contains a single scientific copy of both splits, the
generator settings, original working sources, hashes, repeat evidence, the
audit and reproduction instructions. Keep it separate from the source commit.
The prospective design is in [DAGGER_DESIGN.md](DAGGER_DESIGN.md). It includes
no executed results.

The researchers specified the revised question, fixed data recipe, diagnostic
requirements, planned architectures, methods and comparison constraints.
OpenAI Codex implemented and tested the offline diagnostics and audit, froze
the sources, generated and independently repeated the teacher demonstrations,
cross-checked saved labels and metrics, prepared tables and the data package,
read the primary DAgger paper and proposed the comparison and statistical
design. This is substantial code, research-design and data-analysis assistance.
The researchers retain responsibility for independent verification, protocol
choices and interpretation. Codex did not implement DAgger, train a scientific
model or evaluate a study policy in this phase.
