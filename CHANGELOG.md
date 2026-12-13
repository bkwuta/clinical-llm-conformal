# Changelog

## 1.0.1 — release candidate

- Extract shared EXP-A/B/C2 utilities into the package without changing prediction or energy-statistic algorithms.
- Verify historical EXP-A runner provenance against the exact archived source hash.
- Remove obsolete research entry points and exploratory diagnostics from the maintained tree; recover them from tag `clinical-framework-v1.0.0`.
- Keep preprocessing scripts, catalogs, vendor submodules and generic tabular runner unchanged.
- Use new custom experiment run names because code identity has changed. Existing frozen artifacts are not rewritten.
- New-cohort inference still depends on reference manifests and the original runtime policy; not a fully standalone new-cohort release.
