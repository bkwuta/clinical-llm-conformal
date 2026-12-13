# Clinical Data Framework

A research framework for temporal MIMIC-IV preprocessing, configurable clinical information grouping, and local LLM experiments. It separates canonical clinical measurements from the way they are grouped and presented to a model.

**Release candidate v1.0.1 · Development/research only.** Not validated for clinical decisions or independent conformal coverage. The original v1.0.0 implementation passed real-data audits and inference tests; the cleaned v1.0.1 implementation has passed 12 local software tests. Its final real-data regression check is pending.

## 1. Install

Clone the release branch from this repository (replace `REPOSITORY_URL` with the clone URL shown on GitHub):

```bash
git clone --branch release/clinical-framework-v1 REPOSITORY_URL clinical-llm-conformal
cd clinical-llm-conformal
uv sync --locked --python 3.11
uv run python -m pytest tests/ -q
```

Use Linux or WSL2, Python 3.11 and `uv`. Initialize vendor submodules when needed for cohort preparation:

```bash
git submodule update --init --recursive
```

The software tests use synthetic inputs; no MIMIC-IV data or model server is needed. Each researcher must obtain their own authorized MIMIC-IV access and keep all restricted data, credentials and patient-level results outside this public repository.

## 2. Architecture

```text
MIMIC-IV extraction and cohort definition
  -> temporal eligibility and canonical measurements
  -> clinical domain integration (labs, charts, fluids, medications, history)
  -> patient-level summary blocks + measurement lineage
  -> audited preprocessing freeze
  -> configurable grouping and prompt rendering
  -> baseline | DBSA | retention experiments
```

The canonical layer retains standardized measurements and provenance. Grouping operates on existing summary blocks; it does not change the underlying observation window, calculate new clinical scores or regenerate raw data.

| Location | Purpose |
|---|---|
| `src/clinical_llm_conformal/` | Shared processing, rendering and experiment library |
| `scripts/run_clinical_pipeline.py` | Preprocessing orchestration and verification |
| `scripts/run_clinical_experiment.py` | Group audit, baseline, DBSA and retention |
| `configs/groups/` | Custom grouping and subset examples |
| `configs/clinical_features_chart_v1.yaml` | Expanded canonical feature definitions |
| `configs/pipeline/default_v1.yaml` | Data locations and acquisition policy |
| `tests/` | Automated regression tests |
| `docs/CLINICAL_FRAMEWORK_V1.md` | Additional implementation and provenance details |

## 3. Data prerequisites and current portability limits

The repository is source code, not a downloadable clinical dataset. The validated pilot uses `clinicrealm_200`, a 24-hour landmark after the first ICU admission and in-hospital mortality as the outcome. The runner uses the development partition only.

For the grouping runner, the existing audited freeze must include `summary.json`, `experiment_protocol.json`, `patient_records.jsonl`, `measurement_summary_lineage.parquet`, `pilot_partitions.parquet` and `pilot_outcomes.parquet`, plus the upstream canonical chart integration `strict_reconciled.parquet` and matching feature catalog. Default layout:

```text
DATA_ROOT/
  cohorts/clinicrealm_200.parquet
  raw_cohorts/clinicrealm_200/...
  derived/temporal_clinical/clinicrealm_200_24h/
    cohort.parquet
    canonical_measurements/chart_integration_v1/strict_reconciled.parquet
    preprocessing_freeze_v1/...
    experiments/...
```

**A fresh clone alone cannot reproduce the pilot.** The current verifier checks recorded absolute paths and file hashes; copying another machine's artifacts to a different path may fail validation. The original `/data` mount has a machine-specific UUID guard. For a separate authorized local dataset, use a data root outside `/data` and matching locally generated manifests; do not bypass checks or edit hashes to force acceptance. Full new-cohort integration and automatic cohort/landmark creation are not yet validated through the orchestrator. The complete pipeline also requires the original acquisition tools (external to this release) and the pinned `mimic-code` reference checkout under `~/reference-repos/mimic-code` for history verification.

To verify an existing compatible dataset, copy `configs/pipeline/default_v1.yaml` to a local config (e.g. `configs/local_pipeline.yaml`), set `data_root` and `acquisition_tools`, and run:

```bash
uv run python scripts/run_clinical_pipeline.py \
  --cohort-name clinicrealm_200 --cutoff-hours 24 \
  --config configs/local_pipeline.yaml --dry-run
```

`VERIFIED_DEVELOPMENT_FREEZE` indicates all existing stages verified; `PLAN_ONLY` is not full verification. Dry-run makes no BigQuery or LLM calls. Remote extraction is disabled by default and needs explicit authorization, a billing project, positive per-stage GiB limits and external acquisition scripts. See the framework guide before enabling it.

## 4. Design your own information groups

The runner supports built-in `broad` and `fine` schemas and custom YAML schemas. The following example is a subset of the design in `configs/groups/tissue_perfusion_v1.yaml`.

Save as `configs/groups/my_groups.yaml`:

```yaml
schema_version: 1
name: my_groups_v1
mode: exclusive
unassigned: remainder
groups:
  patient_background:
    - broad: [demographics_admission, anthropometrics]
  perfusion:
    - feature_id: [mean_bp, lab_lactate_50813]
    - source: [fluid]
      component: [recorded_urine_ml]
    - source: [medication]
      component: [vasopressors]
  respiratory:
    - feature_id: [respiratory_rate, spo2, fio2]
```

This groups measurements and interventions across original clinical domains; it is not a validated perfusion score.

Selectors within one rule are ANDed; separate rules within a group are ORed. Values within one selector list are alternatives. Group names must start with a letter and use letters, digits or underscores; `remainder` is reserved.

| Selector | Example |
|---|---|
| `feature_id` | `lab_lactate_50813` |
| `broad` | `hemodynamics` |
| `fine` | Use the block catalog to identify exact names |
| `source` | `fluid`, `medication`, `measurement` |
| `layer` | `strict`, `context` |
| `measurement_origin` | `chartevents`, `labevents`, `mixed` |
| `component` | `recorded_urine_ml`, `vasopressors` |
| `window` | `6h`, `12h`, `24h`, `full` |

- `exclusive` rejects blocks assigned to multiple groups. `overlapping` explicitly allows duplication; deleting one group may not remove shared evidence.
- `unassigned: remainder` preserves unmatched blocks. `error` rejects unmatched signatures; `drop` deliberately removes them.
- `--view baseline` includes strict and admission context; `strict` includes strict evidence only; `expanded` also includes historical and initiation proxies.
- A known feature may be absent from a cohort; use audit warnings and coverage to assess availability. Atomic summary blocks cannot be split arbitrarily.

Included examples: `organ_system_v1.yaml` (six combined domains), `tissue_perfusion_v1.yaml` (cross-domain features), `source_v1.yaml` (source grouping), `organ_system_subsets_v1.yaml` and `frozen_dbsa13_subsets_v1.yaml` (retention policies).

## 5. Audit a schema before inference

Set `DATA_ROOT` to your compatible local data directory (the original validated host uses `/data/mimiciv`). These shell examples assume Bash and a repository-root working directory.

```bash
export DATA_ROOT=/path/to/authorized/mimiciv
uv run python scripts/run_clinical_experiment.py \
  --data-root "$DATA_ROOT" --cohort-name clinicrealm_200 --cutoff-hours 24 \
  --group-schema configs/groups/my_groups.yaml \
  --method audit --run-name my_groups_audit_v1
```

No LLM is required. The audit validates the frozen data, canonical lineage, legacy render equivalence, custom selectors, overlaps and coverage. Outputs are written under `$DATA_ROOT/derived/temporal_clinical/clinicrealm_200_24h/experiments/custom_groups/my_groups_audit_v1/`.

| Output | Use |
|---|---|
| `feature_catalog.csv` | Exact feature IDs, units and availability |
| `block_catalog.csv` | Observed selector combinations and assignments |
| `group_coverage.csv` | Availability and block counts per group |
| `group_audit.json` | Validation, warnings and workload estimates |
| `manifest.json` | Run configuration and provenance |

Optional `--export-assignments` writes a private patient-level `group_assignments.jsonl`. Do not commit it or the other clinical outputs to public Git.

## 6. Run experiments (existing validated runtime only)

**Important:** the current PRE-K inference modes are not yet portable to arbitrary team machines. They require a completed EXP-A reference manifest and adjacent successful summary, a completed EXP-C2 runtime record, and the original controlled benchmark JSON. Runtime checks require the original local Qwen4-35B-A3B IQ2_S llama-server configuration, including exact executable/launcher hashes, argument paths and model file metadata. Merely installing an OpenAI-compatible model is insufficient. A new portable reference/runtime initialization workflow is needed before independent team inference is supported. Audit and synthetic tests do not require these references.

On the original validated host, start the existing launcher:

```bash
QWEN_CTX=131072 QWEN_PARALLEL=1 qwen4-research
```

The launcher is local tooling, not included in this repo. The endpoint is loopback only; inference uses a single slot, non-thinking requests and the frozen reference sampling settings. Optional `--inference-reference`, `--runtime-reference` and `--benchmark` specify existing compatible reference files, not replacements for runtime validation.

### Baseline: selected groups

```bash
uv run python scripts/run_clinical_experiment.py \
  --data-root "$DATA_ROOT" --cohort-name clinicrealm_200 --cutoff-hours 24 \
  --group-schema configs/groups/my_groups.yaml --method baseline \
  --retain perfusion patient_background --max-patients 10 --repeats 3 \
  --run-name my_groups_baseline_v1
```

Omit `--retain` for the full custom representation.

### DBSA: group-deletion sensitivity

```bash
uv run python scripts/run_clinical_experiment.py \
  --data-root "$DATA_ROOT" --cohort-name clinicrealm_200 --cutoff-hours 24 \
  --group-schema configs/groups/organ_system_v1.yaml --method dbsa \
  --max-patients 30 --repeats 10 --permutations 999 \
  --run-name organ_dbsa_v101
```

The runner compares full and group-deleted predictive distributions using scalar energy statistics, permutation testing and within-admission Holm correction. The global ranking is descriptive, not a causal attribution or proof of joint information sufficiency.

### Retention: compare named subsets

Example subset file for the organ-system schema:

```yaml
empty: []
three_systems: [patient_background, cardiopulmonary, renal_and_fluid]
with_interventions: [patient_background, cardiopulmonary, renal_and_fluid, interventions]
```

Use the included subset configuration:

```bash
uv run python scripts/run_clinical_experiment.py \
  --data-root "$DATA_ROOT" --cohort-name clinicrealm_200 --cutoff-hours 24 \
  --group-schema configs/groups/organ_system_v1.yaml --method retention \
  --subsets configs/groups/organ_system_subsets_v1.yaml \
  --max-patients 10 --repeats 3 --run-name organ_retention_v101
```

The full custom representation is automatically included. Results include predictive metrics, probability MAE against full, reported token reduction and exploratory retention gates. Reported prompt tokens are not uncached compute. The gate is not a conformal or equivalence guarantee.

Inference saves predictions and attempts in SQLite. Resume using the same command and run name; use a new name when changing schema, parameters or code. `--max-new-calls` limits new calls per invocation. `--analyze-only` uses an existing compatible checkpoint; `--reuse-exp-a` requires exact request identity and the same freeze. Keep all patient-level outputs private.

## 7. Validation and history

- Original v1.0.0: 194 eligible admissions, 460 canonical feature definitions, 88,720 legacy render comparisons, 14 preprocessing stages verified, and 2,567 successful custom-group inference calls across baseline, DBSA and retention.
- Cleaned v1.0.1: 12/12 automated tests passed locally with Python 3.11.14; lockfile, compilation and whitespace checks passed. Final real-data audit is pending.
- Historical research scripts remain in the original development snapshot (`clinical-framework-v1.0.0` if that tag has been published); they are not dependencies of the maintained runner. Use new run names for v1.0.1.
- The older generic tabular-data interface remains in `scripts/run_configured_clinical.py`; it is distinct from the PRE-K grouping workflow.
- Future work: portable cohort/reference initialization, configurable new temporal summaries, independent conformal calibration and evaluation.

This repository does not grant access to MIMIC-IV data or convey rights to redistribute third-party code or model weights. Review upstream licenses and applicable data-use terms before distribution. Do not publish restricted clinical data, patient identifiers, prompts, credentials or patient-level predictions, including in Git history.
