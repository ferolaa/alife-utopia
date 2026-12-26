# Phase 3 · Budgeted imitation implementation and review

**Engineering status.** Phase 2 is preserved in
[32938081](https://github.com/ferolaa/alife-utopia/commit/32938081ac07492d1024b19f017cc0532a7c759b).
The approved [prospective design](DAGGER_DESIGN.md) and the
[original data audit](BC_PHASE2.md) remain unchanged. This implementation
has been exercised on synthetic rows and isolated technical fixtures only.
The scientific dataset passed read-only preflight. No scientific learning,
new demonstration collection, student collection, diagnostics, shifts or
sealed evaluations were run.

## Estimand and design

The question concerns the effect of architecture and training-state coverage
on autonomous caregiving. Compare greedy joint survival at the fixed endpoint
under two ways of obtaining additional training observations. The original
fixed BC arm measures the practical change relative to the original recipe.

| Arm | Models per architecture | Initial labels | Additional labels | Final rows | Updates | Presentations |
|---|---:|---:|---:|---:|---:|---:|
| Fixed BC | 8 | 36,422 | 0 | 36,422 | 5,720 | 1,456,880 |
| Matched expert BC | 8 | 36,422 | 23,040 | 59,462 | 5,720 | 1,456,880 |
| Budgeted DAgger | 8 | 36,422 | 23,040 | 59,462 | 5,720 | 1,456,880 |

Both architectures use the existing PyTorch initialization, tanh and six
logits. The original network is 12→12→6 with 234 parameters. The deep network
is 12→64→64→6 with 5,382. Initialization IDs 0–7 pair methods within each
architecture. Different tensor shapes prevent exact weight sharing across
architectures. Architecture comparisons jointly vary depth, width and
parameter count. The six cells give 48 endpoints.

## Exact algorithm

The starting set D₀ is the ordered set of all 36,422 training decisions
from dataset identity
`cb5a03698b04c6bab7922a1f48480894733f4c51a70b5d0c2e2a1006a9546b77`.
The implementation checks the archived manifest, runtime, frozen sources,
both NPZ hashes, ordered world IDs and split sizes. Retain every repeated
observation. Held-out examples are confined to offline learning diagnostics.

For each minibatch B with logits z, minimize the following expression using
continued PyTorch Adam with learning rate 0.003 and the pinned defaults.

    L(B, θ) = (1 / |B|) Σᵢ [log Σₐ exp zₐ(xᵢ, θ) − zᵧᵢ(xᵢ, θ)]

For every architecture and initialization, fit the first eight complete
epochs once using the unchanged Phase 2 Trainer. Each interval consists of
142 batches of 256 and one batch of 70. Each arm references the same first
nine snapshots including initialization. Restore the saved epoch-eight
weights, Adam parameters, moments and step counters, private generator
state and pending order. Check all four state fingerprints before branching.
Use the unchanged Trainer for all 40 fixed BC epochs.

For the two matched arms, repeat the following four times.

1. Freeze the previous endpoint. Use the same ordered 288 initial families
   for both controllers. For matched BC the observation-only teacher steers
   both adult roles. For DAgger the learner greedily steers both, including
   all decisions after the pup matures. The teacher mixing schedule for the
   original initialization and four further collections is (1, 0, 0, 0, 0).
   Use the existing world and per-world action streams. Complete 100 ticks
   including absorbing remainders. The policy has no label or reference input.
2. Commit the full raw panel before selecting rows. Match initial fingerprints,
   seed, conditions, agent configuration and maps to the cached expert panel.
   Admission can resume from this point without recollecting the panel.
3. For a family with L decisions ordered by tick then agent, let u be its
   preassigned uniform offset in [0,1). Select indices
   **floor((j + u)L/20)** for j = 0,…,19, using exact integer arithmetic
   on the binary64 offset. A private CPU Torch generator seeded with 271828
   produces the 1,152 offsets once in round, seed, condition order. The
   manifest stores them. All arms, architectures and replicates reuse them.
4. For matched BC keep the expert's executed actions at these indices.
   For DAgger ask the unchanged teacher for all 5,760 selected float32
   observations in one offline batch. Include the learner's correct actions.
   Append the ordered records with duplicates. The new dataset is the
   concatenation Dᵣ = Dᵣ₋₁ ⧺ Aᵣ. The journal stores the original source,
   selected row indices, labels, controller, timing, actor identities and
   parent aggregate identity through immutable references.
5. Continue Adam for eight more reporting intervals. Draw consecutive
   permutations of the current aggregate from the continuing private
   CPU Torch generator seeded initially with 1729. Fill batches across
   permutation boundaries. Preserve the permutation and cursor across
   intervals, discarding only the leftover order when the aggregate grows.
   Each phase consumes 291,376 presentations and 1,144 optimizer steps.
   Identical index schedules pair the growing arms. Reporting intervals
   after branching are fixed work units of 36,422 presentations.

| Collection | Prospective training range | Aggregate rows | Cumulative steps | Cumulative presentations |
|---|---|---:|---:|---:|
| Common prefix | Existing archive only | 36,422 | 1,144 | 291,376 |
| 1 | 9,008,000–9,008,015 | 42,182 | 2,288 | 582,752 |
| 2 | 9,008,016–9,008,031 | 47,942 | 3,432 | 874,128 |
| 3 | 9,008,032–9,008,047 | 53,702 | 4,576 | 1,165,504 |
| 4 | 9,008,048–9,008,063 | 59,462 | 5,720 | 1,456,880 |

These are planned allocations only. Select the last checkpoint regardless
of scores. No early stopping, class reweighting, data augmentation, reward
changes or simulator changes. This is a finite-budget adaptation of
[Ross, Gordon and Bagnell, Algorithm 3.1](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf#page=4).
Subsampling, continued Adam and the fixed endpoint differ from the general
procedure. No theoretical guarantee of improvement is assumed.

## Sampling audit and isolation

The inclusion probability within a family is 20/L under a continuous
uniform offset. A random start varies the sampled phase across trajectories. A single systematic sample can still align with periodic
behavior. The independent sampling unit for the offset is a family. Positions
within a family are dependent. Short-lived families receive heavier weight
per decision than long-lived ones. Late ticks can contain two adult actions
while early ticks contain one. Offspring survival changes the role mix.
Selection sees the number of decisions and their order. It never conditions
on success, mistakes, direction, novelty or a teacher confidence score.

Minimum parental starting energy is 6. At most 0.25 + 0.025 energy is spent
per tick with one neighbor. Additional reproduction is disabled. Minimum
lifespan is 720 at start age 120. Thus even a starving parent has at least
22 decisions including its fatal action. If a coherent panel contains a
trajectory shorter than 20, retain the raw evidence and halt before admitting
any labels from that round. A malformed panel also halts processing. Never
drop, replace, pad or modify a family to satisfy the quota.

Compare eligible and admitted role counts, ten-tick bins and exact role-by-tick
histograms for each round in the exported admissions. Repeated rows count
toward supervision. Novelty summaries report repeated rows, distinct inputs,
new rows by role and action, and agreement on learner visits before fitting.
Matched expert action agreement is mechanically perfect on its steering labels.

The allocation check enforces the four exact disjoint blocks before world
construction and validates stored rows again before aggregation. The 18
conditions are the ordered product of food distances 4/6/8, parental energies
6/12/20 and parent distances 0/4. No public argument accepts arbitrary
world seeds. The block falls within the V2 technical namespace. It is disjoint
from legacy seeds, V2 training and validation, earlier technical fixtures,
the original 9,002,000–9,002,015 training panel, held-out 9,004,000–9,004,005 and
diagnostic 9,006,000–9,006,007. The complete 4,000,000–4,999,999 namespace
remains sealed. The proposed allocation appeared only in the design in
the tracked project text. Scanning historical result metadata and compressed
records found no matching seed IDs. No proposed scientific world was opened
to check this. Distinct seeds do not guarantee distinct maps or observations.

## Interpretation and paired analysis

A checkpoint links to its original dataset, ordered cumulative aggregate,
policy and optimizer state. For diagnostics, restore the aggregate at the
evaluated boundary. This prevents later additions from making earlier inputs
appear familiar. Report the following separate references.

* `original_training` is the same 36,422 decisions for all models.
* `model_training` contains all labels admitted up to the current checkpoint.
* `diagnostic_teacher_coverage` uses the shared expert diagnostic visits.

For each reference use the entire 48-byte float32 input as identity. Report
decision means and the mean across identities of within-identity averages.
Empty groups have null estimates. Greedy and sampled neural panels store
executed actions, original logits, offline teacher labels and counterfactual
predictions on the expert trajectory. Both agreement measures, teacher
probability, entropy and top-two margin use the original logits. Score only
after autonomous collection. The teacher control references its own actions.

For fair comparisons use the common original novelty partition on common
held-out inputs. A learner that covers moderately difficult cases removes
them from its own unseen set. Its remaining unseen examples can be harder,
so its conditional accuracy could fall even while overall performance
improves. The reverse can occur through state avoidance. Student visitation
also changes with survival. Compare class mix, movement, both weightings,
teacher-panel coverage and policy-independent held-out strata together.
Report all four feeder orientations, east and non-east, including empty
groups. The deterministic teacher and its directional asymmetry are unchanged.

The prespecified diagnostic outcome is pup independence and both family
members alive at tick 100. Each supplied family contributes one binary value.
For each initialization, average the 18 conditions within geometry and the
eight geometries equally. Compute DAgger minus matched BC separately for
the original and deep networks, then deep minus original for the interaction.
Report the eight paired percentage-point effects, mean, median, bootstrap
intervals and leave-one-geometry-out estimates. Use 10,000 paired resamples
with NumPy seed 314159, first conditioning on geometry, then resampling
initialization and geometry IDs independently and retaining their crossing.
Use identical draws across cells. Use all 256 paired sign flips with absolute
mean statistic and ties included, with Holm adjustment for the three primary
contrasts. This sensitivity test assumes independent sign-symmetric differences
under the null. Eight pairs and eight geometry clusters give limited precision.
Secondary contrasts and orientation subgroups are descriptive. This diagnostic
analysis cannot establish sealed-test or distribution-shift generalization.

## Accounting and evaluation workload

An endpoint ledger charges the logical cost of the common prefix, all
selected labels and its own required collections. The physical ledger sums
committed events only once. The archived 36,422 targets are reused without
a fresh steering or validation call. Additional expert rows count individual
decisions. Forward calls count batches. One teacher-controlled tick can
have two adult decisions. Steering requires one call per tick with actors.
Each DAgger round uses one offline teacher call on all selected rows.
Diagnostic labeling of nonexpert trajectories uses one batch per family.
The expert reference reuses its own executed actions. Checkpoint scoring
uses the already saved labels. Interrupted commands are flagged. Work lost
before an event commits can have unrecorded time, queries or simulation cost.
Review the interruption log before interpreting physical costs.

* Matched BC and DAgger each admit 23,040 additional labels per model.
  The former shares one 1,152-family expert cache across 16 models. The
  cache requires 25,344–162,432 steering decisions depending on survival.
  The latter needs 18,432 student families across 16 models, with exactly
  368,640 offline target rows in 64 calls. There is no mixing or sharing of
  student data. The first single DAgger run may also build the common
  expert cache after its own autonomous collection for initial-state checks.
* Fixed BC uses no further training-world interactions. The additional
  comparison isolates the controller used to visit observations at equal
  admitted-label, initial-environment and optimization budgets. It still
  varies realized trajectories, label mix, survival, number of distinct inputs
  and total teacher labor.
* Logical totals are 274,560 updates and 69,930,240 presentations. Actual
  scheduled work after sharing the prefix is 237,952 updates, 60,606,208
  presentations and 1,680 snapshots, down from 1,968 logical snapshots.

Each diagnostic panel contains 8 geometry seeds × 18 conditions = 144 families.
The old plan reran the matched teacher once for every evaluated panel.
The frozen teacher, observation scheme, task, world seeds and action seeds
are identical across those reruns. Store that panel once as both the expert
control and the reference. Its hash binds every nonexpert panel. Replaying
a learner on the stored teacher inputs requires no further simulation.

| Policy and checkpoint | Panels | Evaluated families | With previous teacher reruns |
|---|---:|---:|---:|
| Greedy initial, shared | 16 | 2,304 | 4,608 |
| Greedy step 1,144, shared | 16 | 2,304 | 4,608 |
| Greedy fixed BC, last four boundaries | 64 | 9,216 | 18,432 |
| Greedy matched BC, last four boundaries | 64 | 9,216 | 18,432 |
| Greedy DAgger, last four boundaries | 64 | 9,216 | 18,432 |
| Sampled initial, shared | 16 | 2,304 | 4,608 |
| Sampled fixed BC endpoint | 16 | 2,304 | 4,608 |
| Sampled matched BC endpoint | 16 | 2,304 | 4,608 |
| Sampled DAgger endpoint | 16 | 2,304 | 4,608 |
| Uniform random control | 1 | 144 | 288 |
| Expert control and shared reference | 1 | 144 | 288 |
| Total | 290 | 41,760 | 83,520 |

The four greedy boundaries after the fork are steps 2,288, 3,432, 4,576
and 5,720. The 224 greedy and 64 sampled neural panels share only identical
checkpoints in identical modes. Sampling one trajectory per family limits
precision about stochastic deployment.

## Storage, interruption and independent verification

A single writer holds an exclusive SQLite connection. Each successful
transaction appends a manifest entry, payload, and SHA-256 receipt chaining
the preceding receipt, key, metadata and payload digest. The campaign
manifest binds the frozen dataset, Git revision, sources, software, task,
seeds, conditions, offsets and batch sizes. Preserve the reported head
digest externally at milestones. A self-contained checksum chain cannot
authenticate a deliberately rewritten database or detect rollback to an
earlier valid prefix without an independent expected head.

* Float32 observations and logits are lossless. Actions, actors, ticks and
  labels fit in uint8. Indices are uint32. One NPZ per panel contains typed
  arrays and compressed irregular world metadata. No repeated JSON decision
  traces. Epoch state uses zlib-compressed PyTorch payloads loaded on CPU with
  weights-only deserialization. Aggregates are reconstructed from the original
  rows, frozen panel, selected indices and labels. Keep the original data,
  complete journal and matching source revision together.
* A process restart can reuse a complete raw panel, an admitted sample or
  the last complete reporting interval, including pending permutation and
  cursor. Reissue the same training or diagnostic command against the same
  DB. Never rerun init. An incomplete panel or interval is recomputed from
  its last committed boundary. No partial labels are appended. Once a
  diagnostic event exists, training is closed. The journal is the durable
  evidence. An interrupted optional export can be recreated in a fresh folder.
* Independent verification checks SQLite integrity and every hash link.
  Partial verification reports missing counts. Complete training verification
  reconstructs each cumulative dataset, checks admissions, clocks, costs,
  initial family pairing, prefix links, order and checkpoint states. Complete
  diagnostic verification checks pairing, checkpoint identity, denominators,
  joint outcomes and reference sizes. It uses no environment or optimizer
  updates. It does not independently re-simulate the campaign.
* A fresh campaign requires a 3 GiB planning envelope plus a 512 MiB reserve.
  Resume checks account for existing DB bytes. Each insert also requires the
  reserve, 16 MiB extra and three times the pending payload and header.
  A shortage raises an error. Crash recovery uses SQLite rollback journaling.
  Preserve the DB and any adjacent recovery journal. Close writers, recover
  on a filesystem with enough capacity, then verify before continuing. Never
  delete prior evidence to satisfy the check. Use a separate backup location
  and verify the head on the closed copy.

### Synthetic sizing and time

Run `python experiments/dagger_storage.py` to repeat the no-model benchmark.
Seed 6107 generates maximal 141-decision families, both structured and dense
float32 arrays, and synthetic checkpoint-sized numerical buffers. The test
round-trips every array. These projections include 68 training panels, 68
admission sets, all 290 diagnostic panels and all scheduled snapshots.

| Synthetic payload | Raw bytes | Compressed bytes |
|---|---:|---:|
| Training panel, structured | 2,071,008 | 531,849 |
| Training panel, dense | 2,071,008 | 1,822,884 |
| Diagnostic panel, structured | 2,050,704 | 1,186,401 |
| Diagnostic panel, dense | 2,050,704 | 1,831,812 |
| Admission indices and labels | 28,800 | 11,171 |
| Growing original checkpoint approximation | 245,712 | 168,182 |
| Growing deep checkpoint approximation | 307,488 | 225,244 |

Allow 512 KiB per panel and 64 KiB per snapshot or admission for metadata,
15% for database overhead plus 1 MiB, then 256 MiB for journal and export.
The structured and dense projections respectively give **0.975 and 1.269 GiB**
persisted, **1.225 and 1.519 GiB** peak. Actual usage can vary.
A separate full backup adds approximately one more DB.
At review, preflight found 7,928,733,696 free bytes against 3,758,096,384
required. Free space must be checked again at the time of execution.

In a miniature two-thread fixture, 40 training families took about 2.85 s
and 296 diagnostic families about 27.36 s for the recorded panel work.
Linear extrapolation gives about 23 and 64 minutes respectively. Prior
synthetic update timings suggest another eight minutes of optimizer work.
Allow roughly 1.5–4 hours sequentially, reserving 2–6 hours for scoring,
restoration, verification, disk contention and variability. No full-scale
scientific timing or disk use has been measured.

## Commands for a future authorized campaign

The scientific archive was checked read-only. The storage benchmark used
synthetic arrays. Training and diagnostic commands below
are prospective. Use the preserved revision, Python 3.12.14 and pinned
CPU dependencies. The supplied data directory must contain dataset.json
and both NPZs. For an extracted archive substitute its absolute data path.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv/bin/python
DATA=/workspace/bc-phase2-001/data
RUN=/workspace/dagger-study-001
mkdir "$RUN"
DB="$RUN/campaign.sqlite"
ARGS=(--data "$DATA" --db "$DB")
"$PY" experiments/dagger.py preflight "${ARGS[@]}"
```

After separate approval for scientific training, initialize once and run
all cells. The single-run form uses the same shared journal and is also
suitable for resuming an interrupted run.

```bash
"$PY" experiments/dagger.py init "${ARGS[@]}"
"$PY" experiments/dagger.py train "${ARGS[@]}" --all
"$PY" experiments/dagger.py verify "${ARGS[@]}" --require training
```

Example of the single-run form, with zero-based initialization IDs.

```bash
"$PY" experiments/dagger.py train "${ARGS[@]}" --architecture deep --seed 0 --method dagger
```

After separate approval for diagnostic evaluation and successful verification
of all 48 endpoints, run the following. Save the resulting head externally.
An additional verification can use `--head "$EXPECTED_HEAD"` on the same
unchanged journal or a closed backup.

```bash
"$PY" experiments/dagger.py diagnose "${ARGS[@]}"
"$PY" experiments/dagger.py verify "${ARGS[@]}" --require diagnostic
"$PY" experiments/dagger.py analyze "${ARGS[@]}"
"$PY" experiments/dagger.py export "${ARGS[@]}" --out "$RUN/review"
```

Export writes verification and comparison JSON, an incremental manifest with
curves, admission reports and diagnostic summaries, and a file checksum list.
There is no interface for sealed panels or environmental shifts.

## Preservation inventory

The source ZIP is an overlay on Phase 2. Extract it at the repository root
in a fresh copy of the verified base to inspect the 14 additions. Preserve
the Phase 2 data package separately. No database, checkpoint, generated data
or temporary files belong in the source commit.

| Paths | Purpose |
|---|---|
| `docs/DAGGER_PHASE3.md` | Engineering record and campaign runbook |
| `experiments/dagger.py` | Preflight, initialization, fitting, verification, diagnostics and reporting |
| `experiments/dagger_storage.py` | Synthetic storage benchmark |
| `src/dagger/__init__.py`, `src/dagger/design.py` | Package, schedule, allocation and source identities |
| `src/dagger/rollouts.py`, `src/dagger/learning.py` | Collection, sampling, optimization and curves |
| `src/dagger/campaign.py`, `src/dagger/storage.py`, `src/dagger/verify.py` | Orchestration, atomic evidence, recovery and integrity |
| `src/dagger/diagnostics.py`, `src/dagger/analysis.py` | Deployment, coverage and paired statistics |
| `tests/test_dagger.py`, `tests/test_dagger_campaign.py` | Analytical, integrity and end-to-end fixtures |

## Regression and assisted-development record

The complete suite passed before engineering (465 cases) and after (489
cases, 24 added). Every previous case ID was retained. No skips, failures
or errors were observed. Synthetic schedules exercised the full-size index
budgets without scientific fitting. A reduced 61-row fixture exercised all
40 intervals, two architectures, three arms, two initialization IDs, all four
rounds, the diagnostic cache, analysis, export and restoration. Its worlds
were restricted to technical seeds 9,000,211–9,000,214 and 9,000,221–9,000,222.
The fixture is evidence of engineering behavior only.

The researchers supplied the research question, approved the 48-model design,
specified controls, requested the refinements and authorized Phase 2
preservation. OpenAI Codex reviewed, committed and verified the Phase 2
inventory, implemented the Phase 3 algorithms, storage, diagnostics, statistics
and CLI, designed and ran engineering tests, audited seed allocations, measured
synthetic storage and prepared the runbook and archive. Academic disclosure
should include this substantial implementation and methodological assistance.
Independent review, scientific execution decisions and interpretation remain
the researchers' responsibility. No Phase 3 commit or scientific execution
is included in this work.
