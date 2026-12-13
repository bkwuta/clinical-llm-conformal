"""Source-aware temporal eligibility for clinical events."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import pandas as pd
import yaml

KEY_COLUMNS = ["subject_id", "hadm_id"]


SUPPORTED_EVIDENCE = {
    "documentation_timestamp",
    "order_timestamp",
    "approved_proxy",
    "unverified",
}


SUPPORTED_TEMPORAL_KINDS = {
    "point",
    "untimed",
    "unresolved",
}


@dataclass(frozen=True)
class SourcePolicy:
    source_table: str

    event_time_column: str | None

    available_time_column: str | None

    availability_evidence: str

    temporal_kind: str = "point"
    reversed_timestamp_policy: str = "reject"
    reversed_timestamp_tolerance_minutes: float = 0

    def __post_init__(self) -> None:
        if self.reversed_timestamp_policy not in {"reject", "proxy_within_tolerance"}:
            raise ValueError("Unsupported reversed timestamp policy")
        tolerance = self.reversed_timestamp_tolerance_minutes
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
            raise ValueError("Timestamp tolerance must be numeric")
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Timestamp tolerance must be finite and nonnegative")
        if self.reversed_timestamp_policy == "proxy_within_tolerance" and (
            self.temporal_kind != "point"
            or self.availability_evidence not in {"documentation_timestamp", "approved_proxy"}
            or self.available_time_column is None
        ):
            raise ValueError("Reversed timestamp proxies require point observations with documentation evidence")


        if self.availability_evidence not in SUPPORTED_EVIDENCE:
            raise ValueError(
                f"Unsupported evidence: "
                f"{self.availability_evidence}"
            )

        if self.temporal_kind not in SUPPORTED_TEMPORAL_KINDS:
            raise ValueError(
                f"Unsupported temporal kind: "
                f"{self.temporal_kind}"
            )

        if self.temporal_kind == "point" and self.event_time_column is None:
            raise ValueError(
                "Point events require an event time column"
            )


def load_source_policies(
    path: str | Path,
) -> dict[str, SourcePolicy]:

    config = yaml.safe_load(
        Path(path).read_text()
    )

    if config.get("schema_version") != 1:
        raise ValueError(
            "Unsupported source policy schema"
        )

    policies = {}

    for name, definition in config["sources"].items():

        policies[name] = SourcePolicy(
            source_table=name,
            **definition,
        )

    return policies


def _timestamp_column(
    df: pd.DataFrame,
    column: str | None,
) -> tuple[pd.Series, pd.Series]:
    """Return parsed timestamps and invalid-value indicators."""

    if column is None or column not in df.columns:

        timestamps = pd.Series(
            pd.NaT,
            index=df.index,
            dtype="datetime64[ns]",
        )

        invalid = pd.Series(
            False,
            index=df.index,
        )

        return timestamps, invalid

    raw = df[column]

    timestamps = pd.to_datetime(
        raw,
        errors="coerce",
        format="mixed",
    )

    invalid = (
        raw.notna()
        & timestamps.isna()
    )

    return timestamps, invalid


def classify_events(
    events: pd.DataFrame,
    cohort: pd.DataFrame,
    *,
    policy: SourcePolicy,
) -> pd.DataFrame:
    """Classify clinical events without dropping source records.

    The current implementation supports point observations.
    Untimed records and unresolved interval/order semantics
    are retained but are not admitted into prediction views.

    Outcome labels and encounter-end information are not
    copied from the cohort into the clinical event output.
    """

    required_cohort_columns = KEY_COLUMNS + [
        "observation_start",
        "prediction_time",
        "landmark_eligible",
    ]

    missing_cohort = (
        set(required_cohort_columns)
        - set(cohort.columns)
    )

    if missing_cohort:
        raise ValueError(
            f"Cohort missing columns: "
            f"{sorted(missing_cohort)}"
        )

    missing_events = (
        set(KEY_COLUMNS)
        - set(events.columns)
    )

    if missing_events:
        raise ValueError(
            f"Events missing columns: "
            f"{sorted(missing_events)}"
        )

    if cohort[KEY_COLUMNS].isna().any().any():
        raise ValueError(
            "Cohort contains missing identifiers"
        )

    if cohort.duplicated(KEY_COLUMNS).any():
        raise ValueError(
            "Cohort contains duplicate admissions"
        )

    reserved_columns = {
        "event_time",
        "available_time",
        "source_table",
        "availability_evidence",
        "temporal_status",
        "eligible_strict",
        "eligible_with_proxy",
        "flag_reversed_timestamps",
        "timestamp_order_difference_seconds",
        "effective_available_time",
        "observation_start",
        "prediction_time",
        "landmark_eligible",
        "_cohort_join",
        "_invalid_event_time",
        "_invalid_available_time",
    }

    collisions = (
        reserved_columns
        & set(events.columns)
    )

    if collisions:
        raise ValueError(
            f"Events already contain reserved fields: "
            f"{sorted(collisions)}"
        )

    result = events.copy()

    (
        result["event_time"],
        result["_invalid_event_time"],
    ) = _timestamp_column(
        result,
        policy.event_time_column,
    )

    (
        result["available_time"],
        result["_invalid_available_time"],
    ) = _timestamp_column(
        result,
        policy.available_time_column,
    )

    both_times = result["event_time"].notna() & result["available_time"].notna()
    result["flag_reversed_timestamps"] = (
        both_times & (result["available_time"] < result["event_time"])
    )
    # Positive values indicate that the recorded event follows documentation.
    result["timestamp_order_difference_seconds"] = (
        result["event_time"] - result["available_time"]
    ).dt.total_seconds()
    # Never manufacture an availability time from an event time alone.
    result["effective_available_time"] = result["available_time"].where(
        ~result["flag_reversed_timestamps"], result["event_time"]
    ).where(both_times)

    result["source_table"] = (
        policy.source_table
    )

    result["availability_evidence"] = (
        policy.availability_evidence
    )

    landmarks = cohort[
        required_cohort_columns
    ].copy()

    result = result.merge(
        landmarks,
        on=KEY_COLUMNS,
        how="left",
        validate="many_to_one",
        indicator="_cohort_join",
        sort=False,
    )

    result["temporal_status"] = "pending"

    def assign(mask, status: str) -> None:

        mask = (
            mask.fillna(False)
            & result["temporal_status"].eq(
                "pending"
            )
        )

        result.loc[
            mask,
            "temporal_status",
        ] = status

    # 1. Encounter linkage.

    assign(
        result[KEY_COLUMNS].isna().any(axis=1),
        "missing_encounter_identifier",
    )

    assign(
        result["_cohort_join"].ne("both"),
        "outside_cohort",
    )

    # 2. Landmark eligibility.

    assign(
        result["landmark_eligible"].eq(False),
        "landmark_ineligible",
    )

    assign(
        result["landmark_eligible"].isna()
        | result["observation_start"].isna()
        | result["prediction_time"].isna(),
        "missing_landmark",
    )

    assign(
        result["observation_start"]
        >= result["prediction_time"],
        "invalid_landmark",
    )

    # 3. Source-specific semantics.

    if policy.temporal_kind in {
        "untimed",
        "unresolved",
    }:

        assign(
            result["temporal_status"].eq(
                "pending"
            ),
            "availability_unverified",
        )

    else:

        # 4. Timestamp validity.

        assign(
            result["_invalid_event_time"]
            | result["_invalid_available_time"],
            "invalid_timestamp",
        )

        assign(
            result["event_time"].isna(),
            "missing_event_time",
        )

        # 5. Observation window.

        assign(
            result["event_time"]
            < result["observation_start"],
            "before_observation_window",
        )

        assign(
            result["event_time"]
            >= result["prediction_time"],
            "event_after_cutoff",
        )

        # 6. Availability evidence.

        if policy.availability_evidence == "unverified":

            assign(
                result["temporal_status"].eq(
                    "pending"
                ),
                "availability_unverified",
            )

        assign(
            result["available_time"].isna(),
            "availability_unverified",
        )

        assign(
            result["available_time"] >= result["prediction_time"],
            "available_after_cutoff",
        )

        if policy.reversed_timestamp_policy == "proxy_within_tolerance":
            assign(
                result["flag_reversed_timestamps"]
                & result["timestamp_order_difference_seconds"].le(
                    policy.reversed_timestamp_tolerance_minutes * 60
                )
                & result["effective_available_time"].lt(result["prediction_time"]),
                "proxy_available",
            )

        assign(
            result["flag_reversed_timestamps"],
            "invalid_temporal_record",
        )

        # 7. Eligible events.

        if policy.availability_evidence == "approved_proxy":

            assign(
                result["temporal_status"].eq(
                    "pending"
                ),
                "proxy_available",
            )

        else:

            assign(
                result["temporal_status"].eq(
                    "pending"
                ),
                "available_before_cutoff",
            )

    result["eligible_strict"] = (
        result["temporal_status"].eq(
            "available_before_cutoff"
        )
    )

    result["eligible_with_proxy"] = (
        result["temporal_status"].isin(
            [
                "available_before_cutoff",
                "proxy_available",
            ]
        )
    )

    result = result.drop(
        columns=[
            "_cohort_join",
            "_invalid_event_time",
            "_invalid_available_time",
        ]
    )

    if len(result) != len(events):
        raise RuntimeError(
            "Temporal classification changed event count"
        )

    if result["temporal_status"].eq("pending").any():
        raise RuntimeError(
            "Unclassified temporal events"
        )

    return result


def summarize_events(
    events: pd.DataFrame,
) -> dict:

    return {
        "total_events": len(events),

        "eligible_strict": int(
            events["eligible_strict"].sum()
        ),

        "eligible_with_proxy": int(
            events["eligible_with_proxy"].sum()
        ),

        "temporal_status_counts": {
            str(status): int(count)

            for status, count in (
                events["temporal_status"]
                .value_counts()
                .items()
            )
        },
    }
