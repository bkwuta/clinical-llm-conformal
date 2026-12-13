"""Prepare a configurable ICU landmark cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

from clinical_llm_conformal.temporal import (
    ObservationConfig,
    build_temporal_cohort,
)

DEFAULT_CONFIG = Path(
    "configs/preprocessing.yaml"
)


def sha256_file(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def load_cohort_file(path: Path) -> pd.DataFrame:

    suffix = path.suffix.lower()

    if suffix == ".parquet":
        return pd.read_parquet(path)

    if suffix == ".csv":
        return pd.read_csv(path)

    raise ValueError(
        "Expected a CSV or Parquet cohort"
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
    )

    parser.add_argument(
        "--cutoff-hours",
        type=float,
        default=None,
        help="Override the configured cutoff",
    )

    args = parser.parse_args()

    config = yaml.safe_load(
        args.config.read_text()
    )

    obs = config["observation"]

    if obs["anchor"] != "icu_admission":
        raise ValueError(
            "Only ICU admission anchor supported"
        )

    if (
        obs["encounter_scope"]
        != "focal_hospital_admission"
    ):
        raise ValueError(
            "Unsupported encounter scope"
        )

    if obs["cutoff_boundary"] != "exclusive":
        raise ValueError(
            "Only exclusive cutoff supported"
        )

    if obs["availability_policy"] != "strict":
        raise ValueError(
            "Only strict availability policy supported"
        )

    if obs["retain_unverified"] is not True:
        raise ValueError(
            "Unverified records must be retained"
        )

    cutoff = (
        args.cutoff_hours
        if args.cutoff_hours is not None
        else float(obs["cutoff_hours"])
    )

    observation_config = ObservationConfig(
        cutoff_hours=cutoff,
        include_pre_icu=obs["include_pre_icu"],
        include_pre_admission_ed=obs[
            "include_pre_admission_ed"
        ],
        require_in_icu_at_cutoff=obs[
            "require_in_icu_at_cutoff"
        ],
        icu_stay_selection=obs[
            "icu_stay_selection"
        ],
    )

    mimic_root = Path(
        config["mimic"]["root"]
    )

    cohort_path = Path(
        config["cohort"]["path"]
    )

    admissions_path = (
        mimic_root / "hosp" / "admissions.csv"
    )

    icustays_path = (
        mimic_root / "icu" / "icustays.csv"
    )

    cohort = load_cohort_file(
        cohort_path
    )

    admissions = pd.read_csv(
        admissions_path,
        usecols=[
            "subject_id",
            "hadm_id",
            "admittime",
            "dischtime",
            "deathtime",
            "hospital_expire_flag",
        ],
    )

    icustays = pd.read_csv(
        icustays_path,
        usecols=[
            "subject_id",
            "hadm_id",
            "stay_id",
            "intime",
            "outtime",
        ],
    )

    temporal = build_temporal_cohort(
        cohort,
        admissions,
        icustays,
        config=observation_config,
    )

    output_dir = (
        Path(config["output"]["root"])
        / (
            config["output"]["cohort_name"]
            + f"_{cutoff:g}h"
        )
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    cohort_output = (
        output_dir / "cohort.parquet"
    )

    eligible_output = (
        output_dir / "eligible_cohort.parquet"
    )

    metadata_output = (
        output_dir / "cohort_metadata.json"
    )

    eligible = temporal.loc[
        temporal["landmark_eligible"]
    ].copy()

    temporal.to_parquet(
        cohort_output,
        index=False,
    )

    eligible.to_parquet(
        eligible_output,
        index=False,
    )

    summary = {
        "schema_version": config["schema_version"],

        "mimic_version": config["mimic"]["version"],

        "source_cohort": str(cohort_path),

        "source_cohort_sha256": sha256_file(
            cohort_path
        ),

        "admissions_sha256": sha256_file(
            admissions_path
        ),

        "icustays_sha256": sha256_file(
            icustays_path
        ),

        "cutoff_hours": cutoff,

        "cutoff_boundary": obs[
            "cutoff_boundary"
        ],

        "availability_policy": obs[
            "availability_policy"
        ],

        "include_pre_icu": (
            observation_config.include_pre_icu
        ),

        "include_pre_admission_ed": (
            observation_config.include_pre_admission_ed
        ),

        "require_in_icu_at_cutoff": (
            observation_config.require_in_icu_at_cutoff
        ),

        "icu_stay_selection": (
            observation_config.icu_stay_selection
        ),

        "original_admissions": len(cohort),

        "temporal_cohort_admissions": len(temporal),

        "eligible_admissions": len(eligible),

        "ineligible_admissions": (
            len(temporal) - len(eligible)
        ),

        "multiple_icu_stay_admissions": int(
            temporal["icu_stay_count"]
            .gt(1)
            .sum()
        ),

        "data_quality_counts": {
            "icu_end_after_hospital_discharge": int(
                temporal[
                    "flag_icu_end_after_hospital_discharge"
                ].sum()
            ),

            "missing_icu_outtime": int(
                temporal[
                    "flag_missing_icu_outtime"
                ].sum()
            ),

            "admissions_with_quality_warning": int(
                temporal[
                    "has_data_quality_warning"
                ].sum()
            ),

            "eligible_admissions_with_quality_warning": int(
                eligible[
                    "has_data_quality_warning"
                ].sum()
            ),

            "eligible_icu_presence_unverified": int(
                eligible[
                    "in_icu_at_cutoff"
                ].isna().sum()
            ),
        },

        "eligibility_counts": {
            str(key): int(value)
            for key, value in (
                temporal["eligibility_reason"]
                .value_counts()
                .items()
            )
        },
    }

    metadata_output.write_text(
        json.dumps(
            summary,
            indent=2,
        ) + "\n"
    )

    print(
        f"Observation cutoff: {cutoff:g} hours"
    )

    print(
        "Original admissions:",
        len(cohort),
    )

    print(
        "Temporal cohort admissions:",
        len(temporal),
    )

    print(
        "Unique patients:",
        temporal["subject_id"].nunique(),
    )

    print(
        "Multiple ICU stays:",
        summary["multiple_icu_stay_admissions"],
    )

    print(
        "Landmark eligible:",
        len(eligible),
    )

    print(
        "Landmark ineligible:",
        len(temporal) - len(eligible),
    )

    print("\nEligibility reasons:")

    print(
        temporal["eligibility_reason"]
        .value_counts()
        .to_string()
    )

    print("\nData quality summary:")

    for name, count in summary[
        "data_quality_counts"
    ].items():
        print(f"{name}: {count}")

    print("\nOriginal mortality distribution:")

    print(
        temporal["label"]
        .value_counts()
        .to_string()
    )

    print("\nEligible mortality distribution:")

    print(
        eligible["label"]
        .value_counts()
        .to_string()
    )

    print("\nSaved:")

    print(cohort_output)
    print(eligible_output)
    print(metadata_output)

    print(
        "\nTemporal cohort construction: PASS"
    )


if __name__ == "__main__":
    main()
