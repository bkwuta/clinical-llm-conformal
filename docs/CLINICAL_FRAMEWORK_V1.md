# Clinical Data Framework v1 — maintained release candidate

This release consolidates PRE-A–K. Historical EXP-A–C2 scripts remain available in the clinical-framework-v1.0.0 Git tag. The orchestrator calls the existing acquisition and integration scripts, verifies recorded SHA-256 provenance, and refuses to overwrite existing stage directories. Invalid or partial releases require manual recovery rather than automatic repair.

## First acceptance test (read-only)

From the repository root, after applying the release patch:

```bash
uv run python -m pytest tests/test_clinical_pipeline.py -q
uv run python scripts/run_clinical_pipeline.py --cohort-name clinicrealm_200 --cutoff-hours 24 --config configs/pipeline/default_v1.yaml --dry-run
```

Expected final status: `VERIFIED_DEVELOPMENT_FREEZE`, `llm_calls: 0`, all 14 processing stages `REUSED_VERIFIED` and cohort inputs `READABLE`. Dry-run starts no stage subprocesses (local verification commands such as findmnt and git may run), makes no BigQuery requests, and writes no pipeline report or lock. It reads and hashes existing files; this can be disk intensive. Stop if I/O errors recur. `PLAN_ONLY` indicates missing stages, not full acceptance. A checksum error or other validation failure stops the run; do not delete or regenerate artifacts in response without investigating.

## Architecture and reuse

The original cohort parquet and validated temporal cohort parquet are prerequisites. The tool checks matching admission membership and eligible landmark times. It verifies the five raw acquisition domains (chart, laboratory, ICU input/output/procedures, hospital history and medication), chart/lab temporal products, lab integration, fluid/RRT, history, medication, expanded chart integration, unified patient representation and PRE-J freeze. PRE-K is a downstream configurable grouping/experiment interface, not an acquisition stage. The existing frozen DBSA13 policy is not changed.

## Custom grouping

Use `scripts/run_clinical_experiment.py` with `--group-schema` pointing to a YAML in `configs/groups/`. Existing examples include tissue_perfusion_v1.yaml, organ_system_v1.yaml and source_v1.yaml. Group selectors include canonical feature IDs, broad/fine groups, sources, layers, components and existing time windows. Prefer exclusive groups with remainder handling to preserve unmatched blocks. Use the generated feature and block catalogs to select actual identifiers. Grouping cannot recreate excluded observations or split an already aggregated block arbitrarily.

```bash
uv run python scripts/run_clinical_experiment.py --cohort-name clinicrealm_200 --cutoff-hours 24 --group-schema configs/groups/tissue_perfusion_v1.yaml --method audit --run-name release101_perfusion_audit --export-assignments
```

Audit needs no LLM. For baseline, DBSA or retention, run the established single-slot Qwen configuration A, then use `--method baseline` with `--retain`, `--method dbsa` with `--repeats`, or `--method retention` with `--subsets`. Use the YAML examples in configs/groups/; use --help for options. All pilot results are development-only; independent calibration and evaluation are separate research work.

## New cohort execution (not yet integration validated)

Provide original and temporal cohort manifests using the existing validated cohort-selection process. This package does not create them. Set `data_root` and `acquisition_tools` in a separate pipeline YAML if needed. Missing remote stages are disabled unless `--allow-bigquery` is explicitly supplied along with a billing project and positive per-stage GiB caps. Those caps are not a global budget. Existing acquisition scripts must be available at the configured tools path. Do not authorize remote acquisition for the first acceptance test. Without `--dry-run`, missing local stages may execute and a new pipeline report and lock may be written. A complete new cohort and actual remote extraction have not been tested with this orchestrator.

## Validation and limitations

Seven synthetic orchestration tests passed in the packaging environment: dry-run child suppression, checksum corruption detection, remote opt-in and budget checks, release checksum validation, unsafe artifact name rejection and partial raw failure. The original v1.0.0 dry-run verified all 14 stages on the existing cohort. Repeat the offline audit and dry-run after the cleanup, when the SSD is available. The existing PRE-K tests, audit and three inference modes passed on the user's environment. The storage guard checks the expected DATA mount UUID and options, not physical health. Back up clinical checkpoints before any repair or full-drive scan; keep patient-level data local. No new BigQuery or LLM calls were made during packaging.
