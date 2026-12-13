"""Stream and classify timestamped MIMIC-IV chart events."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from clinical_llm_conformal.event_eligibility import (
    classify_events,
    load_source_policies,
)


DEFAULT_ROOT = Path("/data/mimiciv")

KEY_COLUMNS = ["subject_id", "hadm_id"]

# Explicit types prevent inconsistent schema inference
# between CSV batches.

CSV_DTYPES = {
    "subject_id": "Int64",
    "hadm_id": "Int64",
    "stay_id": "Int64",
    "caregiver_id": "Int64",
    "itemid": "Int64",
    "charttime": "string",
    "storetime": "string",
    "value": "string",
    "valuenum": "Float64",
    "valueuom": "string",
    "warning": "Int64",
}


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
        "--chunksize",
        type=int,
        default=250_000,
    )

    parser.add_argument(
        "--policy-config",
        type=Path,
        default=Path(
            "configs/event_availability.yaml"
        ),
    )

    parser.add_argument(
        "--input-file", type=Path,
        help="Override legacy CSV with a CSV or Parquet source",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="Separate output directory (required with --input-file)",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    if args.chunksize <= 0:
        raise ValueError(
            "chunksize must be positive"
        )

    if args.input_file is not None and args.output_dir is None:
        parser.error("--input-file requires --output-dir to protect legacy results")

    input_path = args.input_file or (args.mimic_root / "icu" / "chartevents.csv")
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    input_format = input_path.suffix.lower()
    if input_format not in {".csv", ".parquet"}:
        parser.error("Input must be .csv or .parquet")

    cohort_dir = (
        args.mimic_root
        / "derived"
        / "temporal_clinical"
        / (
            args.cohort_name
            + f"_{args.cutoff_hours:g}h"
        )
    )

    cohort_path = (
        cohort_dir / "cohort.parquet"
    )

    output_dir = args.output_dir or (cohort_dir / "chartevents")
    if args.input_file is not None and output_dir.resolve() == (cohort_dir / "chartevents").resolve():
        parser.error("Explicit input must not use the legacy output directory")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    classified_path = (
        output_dir
        / "classified_chartevents.parquet"
    )

    strict_path = (
        output_dir
        / "strict_chartevents.parquet"
    )

    proxy_path = output_dir / "proxy_inclusive_chartevents.parquet"

    coverage_path = (
        output_dir
        / "item_coverage.parquet"
    )

    summary_path = (
        output_dir
        / "summary.json"
    )

    outputs = [
        classified_path,
        strict_path,
        proxy_path,
        coverage_path,
        summary_path,
    ]

    if not args.overwrite:

        existing = [
            str(path)
            for path in outputs
            if path.exists()
        ]

        if existing:
            raise FileExistsError(
                "Output already exists. "
                "Use --overwrite to regenerate: "
                + ", ".join(existing)
            )

    cohort = pd.read_parquet(
        cohort_path
    )

    if cohort.duplicated(KEY_COLUMNS).any():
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

    policy = policies["chartevents"]

    cohort_keys = pd.MultiIndex.from_frame(
        cohort[KEY_COLUMNS]
    )

    anchors = cohort[
        KEY_COLUMNS + ["icu_intime"]
    ]

    parquet_file = pq.ParquetFile(input_path) if input_format == ".parquet" else None
    header = (parquet_file.schema_arrow.names if parquet_file is not None
              else pd.read_csv(input_path, nrows=0).columns.tolist())

    missing = (
        set(CSV_DTYPES) - set(header)
    )

    if missing:
        raise ValueError(
            f"Missing source columns: {sorted(missing)}"
        )

    classified_writer = None
    strict_writer = None
    proxy_writer = None
    proxy_partial = proxy_path.with_suffix(".parquet.partial")

    classified_partial = (
        classified_path.with_suffix(
            ".parquet.partial"
        )
    )

    strict_partial = (
        strict_path.with_suffix(
            ".parquet.partial"
        )
    )

    total_scanned = 0
    total_selected = 0
    total_strict = 0
    total_proxy_inclusive = 0
    total_reversed = 0
    proxy_admissions = set()

    strict_pre_icu = 0
    strict_post_icu_anchor = 0

    missing_numeric = 0
    missing_both_values = 0

    selected_admissions = set()
    strict_admissions = set()

    status_counts = Counter()

    item_total_counts = Counter()
    item_strict_counts = Counter()

    item_admissions = set()
    item_strict_admissions = set()

    print("=== Temporal chart-event preparation ===")
    print("Source:", input_path)
    print("Cohort:", cohort_path)
    print("Cutoff hours:", args.cutoff_hours)
    print("Original admissions:", len(cohort))

    print(
        "Landmark eligible:",
        int(cohort.landmark_eligible.sum()),
    )

    print("Chunk size:", args.chunksize)

    if parquet_file is None:
        reader = pd.read_csv(input_path, chunksize=args.chunksize, dtype=CSV_DTYPES)
    else:
        # Match the legacy nullable column types. Keep timestamps as native
        # datetimes to avoid lossy or ambiguous string parsing.
        parquet_dtypes = {k: v for k, v in CSV_DTYPES.items()
                          if k not in {"charttime", "storetime"}}
        for name in ("charttime", "storetime"):
            if not pa.types.is_timestamp(parquet_file.schema_arrow.field(name).type):
                raise ValueError(f"Expected native Parquet timestamp: {name}")
        reader = (batch.to_pandas(types_mapper=lambda typ: pd.Int64Dtype()
                  if pa.types.is_int64(typ) else None).astype(parquet_dtypes)
                  for batch in parquet_file.iter_batches(batch_size=args.chunksize))

    try:

        for batch_id, batch in enumerate(
            reader,
            start=1,
        ):

            total_scanned += len(batch)

            batch_keys = (
                pd.MultiIndex.from_frame(
                    batch[KEY_COLUMNS]
                )
            )

            selected = batch.loc[
                batch_keys.isin(cohort_keys)
            ].copy()

            if not selected.empty:

                total_selected += len(selected)

                classified = classify_events(
                    selected,
                    cohort,
                    policy=policy,
                )

                assert len(classified) == len(selected)

                strict = classified.loc[
                    classified["eligible_strict"]
                ].copy()

                total_strict += len(strict)
                proxy = classified.loc[classified["eligible_with_proxy"]].copy()
                total_proxy_inclusive += len(proxy)
                total_reversed += int(classified.flag_reversed_timestamps.sum())
                proxy_admissions.update(zip(proxy.subject_id, proxy.hadm_id))
                assert (proxy.event_time >= proxy.observation_start).all()
                assert (proxy.event_time < proxy.prediction_time).all()
                assert (proxy.available_time < proxy.prediction_time).all()
                assert (proxy.effective_available_time < proxy.prediction_time).all()
                assert proxy.landmark_eligible.all()
                assert not (classified.eligible_strict & ~classified.eligible_with_proxy).any()

                status_counts.update(
                    classified["temporal_status"]
                    .value_counts()
                    .to_dict()
                )

                selected_admissions.update(
                    zip(
                        classified.subject_id,
                        classified.hadm_id,
                    )
                )

                strict_admissions.update(
                    zip(
                        strict.subject_id,
                        strict.hadm_id,
                    )
                )

                item_total_counts.update(
                    classified.itemid
                    .value_counts()
                    .to_dict()
                )

                item_strict_counts.update(
                    strict.itemid
                    .value_counts()
                    .to_dict()
                )

                item_admissions.update(
                    classified[
                        KEY_COLUMNS + ["itemid"]
                    ]
                    .drop_duplicates()
                    .itertuples(
                        index=False,
                        name=None,
                    )
                )

                item_strict_admissions.update(
                    strict[
                        KEY_COLUMNS + ["itemid"]
                    ]
                    .drop_duplicates()
                    .itertuples(
                        index=False,
                        name=None,
                    )
                )

                missing_numeric += int(
                    strict.valuenum.isna().sum()
                )

                missing_both_values += int(
                    (
                        strict.valuenum.isna()
                        & strict.value.isna()
                    ).sum()
                )

                strict_with_anchor = strict.merge(
                    anchors,
                    on=KEY_COLUMNS,
                    how="left",
                    validate="many_to_one",
                )

                strict_pre_icu += int(
                    (
                        strict_with_anchor.event_time
                        < strict_with_anchor.icu_intime
                    ).sum()
                )

                strict_post_icu_anchor += int(
                    (
                        strict_with_anchor.event_time
                        >= strict_with_anchor.icu_intime
                    ).sum()
                )

                # Validate eligibility independently.

                assert (
                    strict.event_time
                    >= strict.observation_start
                ).all()

                assert (
                    strict.event_time
                    < strict.prediction_time
                ).all()

                assert (
                    strict.available_time
                    < strict.prediction_time
                ).all()

                assert (
                    strict.available_time
                    >= strict.event_time
                ).all()

                assert strict.landmark_eligible.all()

                forbidden = {
                    "label",
                    "hospital_expire_flag",
                    "hospital_deathtime",
                    "hospital_dischtime",
                }

                assert not (
                    forbidden
                    & set(classified.columns)
                )

                classified_table = (
                    pa.Table.from_pandas(
                        classified,
                        preserve_index=False,
                    )
                )

                if classified_writer is None:

                    classified_writer = (
                        pq.ParquetWriter(
                            classified_partial,
                            classified_table.schema,
                            compression="zstd",
                        )
                    )

                    strict_writer = (
                        pq.ParquetWriter(
                            strict_partial,
                            classified_table.schema,
                            compression="zstd",
                        )
                    )

                    proxy_writer = pq.ParquetWriter(
                        proxy_partial, classified_table.schema, compression="zstd"
                    )

                if not proxy.empty:
                    proxy_writer.write_table(pa.Table.from_pandas(
                        proxy, schema=proxy_writer.schema, preserve_index=False
                    ))

                classified_writer.write_table(
                    classified_table.cast(
                        classified_writer.schema
                    )
                )

                if not strict.empty:

                    strict_table = (
                        pa.Table.from_pandas(
                            strict,
                            schema=(
                                strict_writer.schema
                            ),
                            preserve_index=False,
                        )
                    )

                    strict_writer.write_table(
                        strict_table
                    )

            if batch_id % 20 == 0:

                print(
                    f"Batch {batch_id:5d} | "
                    f"scanned={total_scanned:,} | "
                    f"selected={total_selected:,} | "
                    f"strict={total_strict:,}",
                    flush=True,
                )

    finally:

        if classified_writer is not None:
            classified_writer.close()

        if strict_writer is not None:
            strict_writer.close()

        if proxy_writer is not None:
            proxy_writer.close()

    if parquet_file is not None and total_scanned != parquet_file.metadata.num_rows:
        raise RuntimeError("Parquet input row count mismatch")

    if total_selected == 0:
        raise RuntimeError(
            "No matching chart events found"
        )

    assert (
        sum(status_counts.values())
        == total_selected
    )

    assert (
        strict_pre_icu + strict_post_icu_anchor
        == total_strict
    )

    assert (
        status_counts["available_before_cutoff"]
        == total_strict
    )

    # Verify saved record counts before publishing files.

    classified_rows = pq.ParquetFile(
        classified_partial
    ).metadata.num_rows

    strict_rows = pq.ParquetFile(
        strict_partial
    ).metadata.num_rows

    assert classified_rows == total_selected
    assert strict_rows == total_strict

    assert pq.ParquetFile(proxy_partial).metadata.num_rows == total_proxy_inclusive
    assert total_proxy_inclusive == total_strict + status_counts["proxy_available"]
    proxy_partial.replace(proxy_path)

    classified_partial.replace(
        classified_path
    )

    strict_partial.replace(
        strict_path
    )

    # Item-level admission coverage.

    coverage_all = Counter(
        row[2]
        for row in item_admissions
    )

    coverage_strict = Counter(
        row[2]
        for row in item_strict_admissions
    )

    coverage_rows = []

    for itemid in sorted(item_total_counts):

        total = int(
            item_total_counts[itemid]
        )

        strict_count = int(
            item_strict_counts[itemid]
        )

        coverage_rows.append(
            {
                "itemid": int(itemid),

                "total_events": total,

                "strict_events": strict_count,

                "strict_event_fraction": (
                    strict_count / total
                ),

                "admissions_with_events": int(
                    coverage_all[itemid]
                ),

                "admissions_with_strict_events": int(
                    coverage_strict[itemid]
                ),
            }
        )

    coverage = pd.DataFrame(
        coverage_rows
    )

    coverage.to_parquet(
        coverage_path,
        index=False,
    )

    summary = {
        "source_file": str(input_path),
        "source_format": input_format.lstrip("."),

        "cohort_file": str(cohort_path),

        "policy_config": str(
            args.policy_config
        ),

        "cutoff_hours": args.cutoff_hours,

        "total_scanned_events": total_scanned,

        "total_selected_events": total_selected,

        "total_strict_events": total_strict,
        "total_proxy_inclusive_events": total_proxy_inclusive,
        "additional_proxy_events": total_proxy_inclusive - total_strict,
        "admissions_with_proxy_inclusive_events": len(proxy_admissions),
        "all_reversed_timestamp_events": total_reversed,
        "reversed_timestamp_policy": policy.reversed_timestamp_policy,
        "reversed_timestamp_tolerance_minutes": policy.reversed_timestamp_tolerance_minutes,

        "strict_event_fraction": (
            total_strict / total_selected
        ),

        "admissions_with_events": len(
            selected_admissions
        ),

        "admissions_with_strict_events": len(
            strict_admissions
        ),

        "strict_pre_icu_events": strict_pre_icu,

        "strict_events_at_or_after_icu_anchor": (
            strict_post_icu_anchor
        ),

        "strict_events_missing_numeric_value": (
            missing_numeric
        ),

        "strict_events_missing_both_values": (
            missing_both_values
        ),

        "unique_itemids": len(
            item_total_counts
        ),

        "strict_unique_itemids": len(
            item_strict_counts
        ),

        "temporal_status_counts": {
            str(key): int(value)
            for key, value in status_counts.items()
        },
    }

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        ) + "\n"
    )

    print("\n=== Processing summary ===")

    for key, value in summary.items():

        if key != "temporal_status_counts":
            print(f"{key}: {value}")

    print("\n=== Temporal status counts ===")

    for status, count in (
        status_counts.most_common()
    ):

        percentage = (
            100 * count / total_selected
        )

        print(
            f"{status:35s} "
            f"{count:12,d} "
            f"({percentage:6.2f}%)"
        )

    print("\n=== Saved artifacts ===")

    for path in outputs:
        print(path)

    print(
        "\nPRE-4.3b expanded temporal chart-event preparation: PASS"
        if args.input_file is not None else
        "\nP2.5 temporal chart-event preparation: PASS"
    )


if __name__ == "__main__":
    main()
