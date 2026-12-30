# Operating and preserving the balanced evaluation

These are prospective commands. Only engineering checks have been authorized. Never pass historical databases to a writer. All outputs must be in a new private directory outside Git. Use the approved project revision with the original archived dependency versions and two CPU threads. See PHASE4_PROTOCOL.md and configs/phase4.json.

## Engineering checks

From the repository root, in Bash, choose an unused directory for checks. In a fresh workspace first verify the restored Phase 2 and 3 files against the independent recovery receipts. The paths below describe the current Cloud computer.

~~~bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY="$PWD/.venv/bin/python"
REVIEW=/workspace/phase4-review-next
mkdir "$REVIEW"
export MPLCONFIGDIR="$REVIEW/mpl"
INPUTS=(--data /workspace/bc-phase2-001/data
        --training /workspace/dagger-study-001/campaign.sqlite
        --diagnostic /workspace/dagger-diagnostics-001/diagnostic.sqlite)
"$PY" -m pytest -q -p no:cacheprovider --junitxml="$REVIEW/regression.xml"
"$PY" experiments/phase4.py plan --out "$REVIEW/allocation.json"
"$PY" experiments/phase4.py preflight "${INPUTS[@]}" --storage "$REVIEW"
TMPDIR="$REVIEW" "$PY" experiments/phase4_benchmark.py
~~~

Preflight reads immutable database metadata and checksums without deserializing trained networks for inference. Plan prints a canonical digest covering the complete schedule, configuration and relevant Phase 4 source files. The SHA-256 of allocation.json includes its final newline and differs from the canonical digest. Both must match the independently preserved copy. Never invent an approval digest. The benchmark accepts no seed or dataset argument and uses only technical fixtures and untrained synthetic weights. Avoid running it concurrently with timing-sensitive work.

### Independent verification materials

The revised preservation ZIP includes standalone engineering checks under verification/. They are outside the proposed repository commit. Run from the repository root with the variables above, using an extracted archive and unused output paths. Set PACKAGE to that archive's extracted root. Keep Python assertions enabled. The endpoint check needs the authorized read-only historical inputs. It blocks world initialization, module calls and optimizer construction. It verifies the preserved training aggregate by recomputing the chain from existing admitted rows. The other checks use fixtures or allocation files.

~~~bash
export PYTHONPATH="$PWD/src:$PWD" TMPDIR="$REVIEW"
CHECK="$PACKAGE/verification"
"$PY" "$CHECK/check_plan.py" "$CHECK/previous-allocation.json" "$REVIEW/allocation.json"
"$PY" "$CHECK/check_endpoints.py" "${INPUTS[@]}"
"$PY" "$CHECK/check_admission.py"
"$PY" "$CHECK/check_recovery.py"
"$PY" "$CHECK/exercise_report.py" "$REVIEW/new-report"
~~~

The synthetic harness replaces the panel reader with deterministic arrays and forbids model calls and world construction. For a before/after comparison run the same harness with `"$REVIEW/old-report" --previous` from a separate checkout holding the earlier verified engineering overlay, with PYTHONPATH pointing to that checkout. From the corrected checkout run `"$PY" "$CHECK/check_reports.py" "$REVIEW/old-report" "$REVIEW/new-report"`. The previous and revised runs recorded in the ZIP used the same deliberately nonzero primary contrasts. Their counts serve only as regression checks.

## Later permission 1 · blinded metadata only

Require preservation of the old training and diagnostic evidence, an accepted implementation revision, an independent review of allocation.json and explicit authorization for scientific metadata. The command below will construct candidate starting states. It never calls a controller. It must **not** be run as a technical smoke test.

~~~bash
RUN=/workspace/phase4-balanced-001
"$PY" experiments/phase4.py admit "${INPUTS[@]}" --root "$RUN" \
  --approved-plan "$REVIEWED_PLAN" --authorize-metadata
~~~

The root must not already exist. A failed screen saves the rejection ledger when possible. Stop for review. The command replays the priority order, rejection reasons, earliest eligible choices and accepted metadata before issuing the receipt. Allow time for this second metadata pass. Preserve admission.json and the independently recorded admission digest with the approved plan and original implementation. Check every admitted base, priority, alternate view, spatial exclusion, diversity counts, paired seed, configuration and denominator. Do not inspect predicted outcomes to make admission decisions.

## Later permission 2 · separately authorized deployment

Freeze ADMISSION to the reviewed digest printed by admission. Use the following Bash array only after approval. Keep a durable copy of every printed head and backup receipt separately from its data. Each command handles one block only. All prior receipts must be supplied in block order. Enter them only after checking the owner-held copies. The launcher verifies local parts and DB identity. It cannot verify possession of an external copy.

~~~bash
ARGS=("${INPUTS[@]}" --root "$RUN" --admission "$ADMISSION")
"$PY" experiments/phase4.py block "${ARGS[@]}" --number 0 --head new --authorize-execution
~~~

After closing and independently preserving that block, append its backup receipt to a Bash array. For each subsequent new block b from 1 to 7, set b and COPIES explicitly. The example shows block 1.

~~~bash
b=1
COPIES=("$BACKUP_0")
"$PY" experiments/phase4.py block "${ARGS[@]}" --number "$b" --head new \
  --prior-copies "${COPIES[@]}" --authorize-execution
~~~

Do not publish progress as scientific results. The database's ordered evidence keys and durable receipt head are the progress ledger. A raw panel and its offline scoring record are separate SQLite transactions. A block comprises the manifest then alternating raw and offline keys. Every binding covers the exact admission, source hashes, ordered initial states, executable controller, checkpoint receipt, aggregate and action stream. Raw actions are sealed before any offline queries. No cumulative data or optimizer update exists in this runner.

## Interruption and custody

1. Stop the failed writer. Keep all evidence and the failure log. Never delete SQLite sidecars or edit evidence rows. Check storage first. Do not continue through hash, source, roster or pairing failures.
2. For a started block use status below to verify the SQLite chain, every committed pair and the next expected key. Opening a Phase 4 shard can let SQLite roll back a hot journal under the writer lock. No historical DB is opened for writing. Use the exact reported head after independent verification. Only an uncommitted unit may run again.
3. For an interruption during backup resume with the verified completed head. Existing valid parts are reused. A mismatched part is a stop condition. If the primary shard disappeared, restore its closed backup instead of starting a new block.
4. Each backup-N directory contains a part manifest and numbered parts of at most 20,000,000 bytes. Preserve the **entire directory**, admission.json, the accepted plan and source, original inputs, hashes and separate receipt records. The backup receipt is the canonical manifest digest. It differs from both the database SHA-256 and journal head. A second copy on this computer alone cannot survive workspace loss. External transfer requires separate permission.
5. To restore, choose an existing external destination with room for the independent DB plus margin. It must not contain that database. Restore validates each part, concatenated file hash, SQLite integrity, manifest and chain before exclusive publication. A replacement workspace needs the same directory structure with admission.json, all previous backup directories and restored block-N.sqlite files. Reverify status for each before continuation.

~~~bash
"$PY" experiments/phase4.py status "${ARGS[@]}" --number "$b"
"$PY" experiments/phase4.py block "${ARGS[@]}" --number "$b" --head "$VERIFIED_HEAD" \
  --prior-copies "${COPIES[@]}" --authorize-execution
"$PY" experiments/phase4.py restore --parts "$RUN/backup-$b" \
  --receipt "$INDEPENDENT_BACKUP_RECEIPT" --destination "$FRESH_RESTORE_DIR"
~~~

Use an empty COPIES array for block 0. A missing or corrupt shard is never silently reconstructed. The recovery command can also be tested entirely separately on the fixture benchmarks. If a reviewed campaign is irrecoverably incomplete, use the bounds command to summarize only recoverable raw primary outcomes. A corrupt journal must first be recovered from a verified copy or quarantined under independent review.

## Later analysis

~~~bash
"$PY" experiments/phase4.py bounds "${ARGS[@]}"
COPIES=("$BACKUP_0" "$BACKUP_1" "$BACKUP_2" "$BACKUP_3" "$BACKUP_4" "$BACKUP_5" "$BACKUP_6" "$BACKUP_7")
"$PY" experiments/phase4.py analyze "${ARGS[@]}" --copies "${COPIES[@]}" \
  --out /workspace/phase4-balanced-report-001
~~~

Analysis requires all eight verified copies. It never replays an environment. If interrupted, use a fresh report directory and retain the incomplete one for inspection. A successful report ends with complete.json containing the input heads and file hashes. Preserve this manifest independently. A report without it is incomplete.

| Output | Interpretation |
| --- | --- |
| families.jsonl.gz | One row per physical family keyed by panel, slot and native condition. Join to admission.json for identities. Fates 0, 1, 2, 3 mean no independence, posthumous, later loss and joint success. Final pair codes 0, 1, 2, 3 mean neither, offspring only, parent only and both. |
| mechanisms.json | Per-controller counts, denominators and rates by view and matched A reference. Error arrays through each horizon give decisions, mismatches, unseen visits and presence at the end of the interval. Period arrays omit the last field. Sums with suffix _n expose contributing families. Gain indices 0 and 1 separate through-60 and later. |
| coverage.jsonl.gz and coverage_cells.json | Expect 8,568 controller rows and 1,056 equal-model cells over eight arms and four matched A references. Common denotes evaluation teacher inputs. Autonomous denotes visits by the deployed controller. Metric pairs give decision and unique-identity means. Empty rates are null. Use each matched reference's own teacher visits. See PHASE4_PROTOCOL.md for the partition matrix. |
| comparisons.json | Prespecified primary family, secondary estimates, input probes, temporal coverage associations, grouped rotations and predictive checks. Matrices have comparison baseline on rows and target on columns. Prediction error change is absolute error with accuracy minus baseline. |
| paired.png, prediction.png, coverage.png | Paired ID differences, all held-out versus autonomous points, and shift-linked coverage changes. |
| checks.json | Independent recount of exported keys, cell successes, gains, losses and primary denominators. Panel time excludes startup, input verification, analysis, transfer and backup time. |

## Space budget

The writer caps the total of the eight databases at 1,300,000,000 bytes. The same capacity is reserved for their segmented backups. Temporary allowance is at least 300,000,000 bytes and the floor is 536,870,912 bytes. The initial gate therefore requires 3,436,870,912 bytes. At each write subtract only the already materialized primary and backup bytes from the outstanding requirement. Recheck free space, pending payload allowance and SQLite page limits. This protects against an overly optimistic compression forecast. Unexpected concurrent disk use or a cap breach can still cause a safe stop. Preserve everything, increase capacity if needed and seek independent review for a cap or source change. Do not delete prior results or relax the reserve.

Use one writer and one storage filesystem for the run. A full separate restore, a third archive or another campaign requires separately checked capacity. The storage cap covers primary SQLite files only. Keep report output and any independent copy budgeted. The benchmark projection extrapolates fixture compression per decision, the old endpoint lengths and one stress case with 141 adult decisions per family. Compression ratios and actual wall time remain empirical unknowns.
