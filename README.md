# Clinical Data Framework

Development-only MIMIC-IV preprocessing and configurable clinical information experiments. Not for clinical decisions.

## Setup

Use Python 3.11 with `uv sync --locked` in the repository root. Initialize the existing vendor submodules when required by cohort preparation. Keep restricted data and credentials outside Git.

## Supported workflow

```bash
uv run python scripts/run_clinical_pipeline.py --cohort-name clinicrealm_200 --cutoff-hours 24 --config configs/pipeline/default_v1.yaml --dry-run
uv run python scripts/run_clinical_experiment.py --group-schema configs/groups/tissue_perfusion_v1.yaml --method audit --run-name release101_audit
uv run python -m pytest tests -q
```

See [framework guide](docs/CLINICAL_FRAMEWORK_V1.md) for requirements and examples. Inference uses an existing EXP-A reference manifest, completed EXP-C2 runtime record and local benchmark JSON; use the frozen single-slot Qwen configuration. The generic tabular-data interface remains available via `scripts/run_configured_clinical.py`.

The original experiments, exploratory diagnostics and their documentation are preserved in Git tag `clinical-framework-v1.0.0`. Use that tag to reproduce historical experiments. Do not reuse old custom experiment run names with the refactored code. The current release preserves active preprocessing files and their provenance hashes. New cohort creation, remote extraction and independent conformal evaluation require further validation.
