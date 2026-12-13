"""Classify existing cohort-specific clinical event extracts.

This runner preserves retrospective records and applies the
current temporal availability policies without assuming that
missing availability timestamps imply eligibility.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from clinical_llm_conformal.event_eligibility import (
    classify_events,
    load_source_policies,
    summarize_events,
)


DEFAULT_ROOT = Path("/data/mimiciv")

KEY_COLUMNS = ["subject_id", "hadm_id"]

FORBIDDEN_COLUMNS = {
    "label",
    "hospital_expire_flag",
    "hospital_deathtime",
    "hospital_dischtime",
}


def sha256_file(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def admission_keys(
    frame: pd.DataFrame,
) -> set[tuple[int, int]]:

    return set(
        frame[KEY_COLUMNS]
        .dropna()
        .drop_duplicates()
        .itertuples(
            index=False,
            name=None,
        )
    )


def prepare_source(
    *,
    source_name: str,
    input_path: Path,
    output_root: Path,
    cohort: pd.DataFrame,
    policy,
    overwrite: bool,
) -> dict:

    print(f"\n=== {source_name} ===")
    print("Source:", input_path)

    if not input_path.is_file():

        raise FileNotFoundError(
            f"Missing source file: {input_path}"
        )

    output_dir = (
        output_root / source_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    classified_path = (
        output_dir
        / "classified.parquet"
    )

    strict_path = (
        output_dir
        / "strict.parquet"
    )

    proxy_path = (
        output_dir
        / "proxy_inclusive.parquet"
    )

    summary_path = (
        output_dir
        / "summary.json"
    )

    outputs = [
        classified_path,
        strict_path,
        proxy_path,
        summary_path,
    ]

    if not overwrite:

        for path in outputs:

            if path.exists():

                raise FileExistsError(
                    f"{path} already exists. "
                    "Use --overwrite to regenerate."
                )

    header = pd.read_csv(
        input_path,
        nrows=0,
    ).columns.tolist()

    dtype = {
        "subject_id": "Int64",
        "hadm_id": "Int64",
    }

    # Preserve identifiers and original text values.

    optional_dtypes = {
        "itemid": "Int64",
        "seq_num": "Int64",
        "icd_version": "Int64",
        "icd_code": "string",
        "long_title": "string",
        "drug": "string",
        "drug_type": "string",
        "dose_val_rx": "string",
        "dose_unit_rx": "string",
        "route": "string",
        "value": "string",
        "valueuom": "string",
    }

    dtype.update({
        name: value
        for name, value in optional_dtypes.items()
        if name in header
    })

    events = pd.read_csv(
        input_path,
        dtype=dtype,
    )

    if not set(KEY_COLUMNS).issubset(
        events.columns
    ):

        raise ValueError(
            f"{source_name}: missing encounter identifiers"
        )

    collisions = (
        FORBIDDEN_COLUMNS
        & set(events.columns)
    )

    if collisions:

        raise ValueError(
            f"Forbidden source fields: {sorted(collisions)}"
        )

    original_count = len(events)

    cohort_keys = pd.MultiIndex.from_frame(
        cohort[KEY_COLUMNS]
    )

    event_keys = pd.MultiIndex.from_frame(
        events[KEY_COLUMNS]
    )

    selected = events.loc[
        event_keys.isin(cohort_keys)
    ].copy()

    classified = classify_events(
        selected,
        cohort,
        policy=policy,
    )

    strict = classified.loc[
        classified["eligible_strict"]
    ].copy()

    proxy = classified.loc[
        classified["eligible_with_proxy"]
    ].copy()

    # Validation: preserve selected source records.

    assert len(classified) == len(selected)

    assert not (
        FORBIDDEN_COLUMNS
        & set(classified.columns)
    )

    assert (
        ~classified["eligible_strict"]
        | classified["eligible_with_proxy"]
    ).all()

    assert not classified[
        "temporal_status"
    ].eq("pending").any()

    assert (
        classified["temporal_status"]
        .value_counts()
        .sum()
        == len(classified)
    )

    assert admission_keys(
        classified
    ) <= admission_keys(cohort)

    if not strict.empty:

        assert strict[
            "landmark_eligible"
        ].all()

        assert (
            strict["event_time"]
            >= strict["observation_start"]
        ).all()

        assert (
            strict["event_time"]
            < strict["prediction_time"]
        ).all()

        assert (
            strict["available_time"]
            < strict["prediction_time"]
        ).all()

    classified.to_parquet(
        classified_path,
        index=False,
        compression="zstd",
    )

    strict.to_parquet(
        strict_path,
        index=False,
        compression="zstd",
    )

    proxy.to_parquet(
        proxy_path,
        index=False,
        compression="zstd",
    )

    stats = summarize_events(classified)

    stats.update({
        "source_table": source_name,

        "source_file": str(input_path),

        "source_sha256": sha256_file(
            input_path
        ),

        "source_columns": header,

        "original_source_records": original_count,

        "selected_records": len(selected),

        "records_outside_cohort": (
            original_count - len(selected)
        ),

        "admissions_with_records": len(
            admission_keys(classified)
        ),

        "admissions_with_strict_records": len(
            admission_keys(strict)
        ),

        "admissions_with_proxy_inclusive_records": len(
            admission_keys(proxy)
        ),

        "event_time_column": (
            policy.event_time_column
        ),

        "available_time_column": (
            policy.available_time_column
        ),

        "event_time_column_present": (
            policy.event_time_column in header
        ),

        "available_time_column_present": (
            policy.available_time_column in header
        ),

        "availability_evidence": (
            policy.availability_evidence
        ),

        "temporal_kind": policy.temporal_kind,
    })

    summary_path.write_text(
        json.dumps(
            stats,
            indent=2,
        ) + "\n"
    )

    print("Original records:", original_count)

    print("Selected records:", len(selected))

    print(
        "Admissions with records:",
        stats["admissions_with_records"],
    )

    print("Strict eligible:", len(strict))

    print("Proxy-inclusive:", len(proxy))

    print("\nTemporal status counts:")

    for status, count in (
        classified["temporal_status"]
        .value_counts()
        .items()
    ):

        print(
            f"{status:35s} "
            f"{count:10,d}"
        )

    print("\nSaved:", output_dir)

    return stats


def main() -> None:

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--mimic-root",
        type=Path,
        default=DEFAULT_ROOT,
    )

    parser.add_argument(
        "--cohort-name",
        default="clinicrealm_200",
    )

    parser.add_argument(
        "--cutoff-hours",
        type=float,
        default=24,
    )

    parser.add_argument(
        "--policy-config",
        type=Path,
        default=Path(
            "configs/event_availability.yaml"
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    cohort_dir = (
        args.mimic_root
        / "derived"
        / "temporal_clinical"
        / (
            args.cohort_name
            + f"_{args.cutoff_hours:g}h"
        )
    )

    cohort = pd.read_parquet(
        cohort_dir / "cohort.parquet"
    )

    if cohort.duplicated(
        KEY_COLUMNS
    ).any():

        raise ValueError(
            "Duplicate cohort admission keys"
        )

    if not cohort["cutoff_hours"].eq(
        args.cutoff_hours
    ).all():

        raise ValueError(
            "Cohort cutoff does not match CLI cutoff"
        )

    policies = load_source_policies(
        args.policy_config
    )

    extended_dir = (
        args.mimic_root
        / "extended_domains"
        / args.cohort_name
    )

    sources = {
        "labevents": (
            args.mimic_root
            / "hosp"
            / "labevents.csv"
        ),

        "diagnoses_icd": (
            extended_dir
            / "diagnoses.csv"
        ),

        "prescriptions": (
            extended_dir
            / "prescriptions.csv"
        ),
    }

    print("=== Existing clinical event preparation ===")

    print("Cohort:", args.cohort_name)

    print("Observation cutoff:", args.cutoff_hours)

    print("Original admissions:", len(cohort))

    print(
        "Landmark eligible:",
        int(cohort.landmark_eligible.sum()),
    )

    results = {}

    for source_name, input_path in sources.items():

        results[source_name] = prepare_source(
            source_name=source_name,
            input_path=input_path,
            output_root=cohort_dir,
            cohort=cohort,
            policy=policies[source_name],
            overwrite=args.overwrite,
        )

    summary = pd.DataFrame([
        {
            "source": source_name,

            "records": stats["total_events"],

            "strict": stats["eligible_strict"],

            "proxy_inclusive": (
                stats["eligible_with_proxy"]
            ),

            "admissions": (
                stats["admissions_with_records"]
            ),
        }

        for source_name, stats in results.items()
    ])

    print("\n=== Combined source summary ===")

    print(summary.to_string(index=False))

    combined_path = (
        cohort_dir
        / "existing_clinical_events_summary.json"
    )

    combined_path.write_text(
        json.dumps(
            results,
            indent=2,
        ) + "\n"
    )

    print("\nSaved:", combined_path)

    print(
        "\nP2.6 existing clinical event preparation: PASS"
    )


if __name__ == "__main__":
    main()
