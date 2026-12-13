"""Temporal cohort construction for landmark-based clinical studies."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

KEY_COLUMNS = ["subject_id", "hadm_id"]


@dataclass(frozen=True)
class ObservationConfig:
    cutoff_hours: float = 24.0

    include_pre_icu: bool = True

    include_pre_admission_ed: bool = False

    require_in_icu_at_cutoff: bool = False

    icu_stay_selection: str = "first"

    def __post_init__(self) -> None:
        if not 0 < self.cutoff_hours < float("inf"):
            raise ValueError(
                "cutoff_hours must be finite and positive"
            )

        if self.icu_stay_selection != "first":
            raise ValueError(
                "Currently only first ICU stay selection "
                "is supported"
            )

        if self.include_pre_admission_ed:
            raise NotImplementedError(
                "Pre-admission ED inclusion requires "
                "additional encounter-linkage validation"
            )


def _require_columns(
    df: pd.DataFrame,
    columns: list[str],
    name: str,
) -> None:

    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} missing columns: {sorted(missing)}"
        )


def _parse_timestamps(
    df: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:

    df = df.copy()

    for column in columns:
        df[column] = pd.to_datetime(
            df[column],
            errors="raise",
        )

    return df


def build_temporal_cohort(
    cohort: pd.DataFrame,
    admissions: pd.DataFrame,
    icustays: pd.DataFrame,
    *,
    config: ObservationConfig,
) -> pd.DataFrame:
    """Extend an admission-level cohort with prediction landmarks.

    The original cohort membership is preserved. Ineligible
    admissions remain in the output with explicit status fields.

    Outcome and encounter-end timestamps are administrative
    metadata and must not be exposed as model predictors.
    """

    _require_columns(
        cohort,
        KEY_COLUMNS + ["label"],
        "cohort",
    )

    _require_columns(
        admissions,
        KEY_COLUMNS + [
            "admittime",
            "dischtime",
            "deathtime",
            "hospital_expire_flag",
        ],
        "admissions",
    )

    _require_columns(
        icustays,
        KEY_COLUMNS + [
            "stay_id",
            "intime",
            "outtime",
        ],
        "icustays",
    )

    if cohort[KEY_COLUMNS].isna().any().any():
        raise ValueError(
            "Missing patient/admission identifiers"
        )

    if cohort.duplicated(KEY_COLUMNS).any():
        raise ValueError(
            "Duplicate cohort admissions"
        )

    if not cohort["label"].isin([0, 1]).all():
        raise ValueError(
            "Expected binary mortality labels"
        )

    admissions = admissions[
        KEY_COLUMNS + [
            "admittime",
            "dischtime",
            "deathtime",
            "hospital_expire_flag",
        ]
    ].copy()

    if admissions.duplicated(KEY_COLUMNS).any():
        raise ValueError(
            "Duplicate hospital admission records"
        )

    admissions = _parse_timestamps(
        admissions,
        [
            "admittime",
            "dischtime",
            "deathtime",
        ],
    )

    admissions = admissions.rename(
        columns={
            "admittime": "hospital_admittime",
            "dischtime": "hospital_dischtime",
            "deathtime": "hospital_deathtime",
        }
    )

    icustays = icustays[
        KEY_COLUMNS + [
            "stay_id",
            "intime",
            "outtime",
        ]
    ].copy()

    icustays = _parse_timestamps(
        icustays,
        ["intime", "outtime"],
    )

    if icustays["stay_id"].duplicated().any():
        raise ValueError(
            "Duplicate ICU stay identifiers"
        )

    stay_counts = (
        icustays.groupby(KEY_COLUMNS)
        .size()
        .rename("icu_stay_count")
        .reset_index()
    )

    # Select the first ICU stay with a valid admission time.
    # Stay ID breaks ties deterministically.

    first_stays = (
        icustays.dropna(subset=["intime"])
        .sort_values(
            KEY_COLUMNS + ["intime", "stay_id"],
            kind="stable",
        )
        .drop_duplicates(
            KEY_COLUMNS,
            keep="first",
        )
    )

    first_stays = first_stays.rename(
        columns={
            "intime": "icu_intime",
            "outtime": "icu_outtime",
        }
    )

    result = cohort.copy()

    result = result.merge(
        admissions,
        on=KEY_COLUMNS,
        how="left",
        validate="one_to_one",
        indicator="_admission_join",
    )

    result = result.merge(
        first_stays,
        on=KEY_COLUMNS,
        how="left",
        validate="one_to_one",
    )

    result = result.merge(
        stay_counts,
        on=KEY_COLUMNS,
        how="left",
        validate="one_to_one",
    )

    result["stay_id"] = result["stay_id"].astype("Int64")

    result["icu_stay_count"] = (
        result["icu_stay_count"]
        .fillna(0)
        .astype("int64")
    )

    result["prediction_time"] = (
        result["icu_intime"]
        + pd.to_timedelta(
            config.cutoff_hours,
            unit="h",
        )
    )

    if config.include_pre_icu:
        result["observation_start"] = (
            result["hospital_admittime"]
        )
    else:
        result["observation_start"] = (
            result["icu_intime"]
        )

    result["cutoff_hours"] = config.cutoff_hours

    # Data quality flags are separate from landmark eligibility.
    # Preserve original timestamps without silently correcting them.

    result["flag_icu_end_after_hospital_discharge"] = (
        result["icu_outtime"].notna()
        & result["hospital_dischtime"].notna()
        & (
            result["icu_outtime"]
            > result["hospital_dischtime"]
        )
    )

    result["flag_missing_icu_outtime"] = (
        result["icu_outtime"].isna()
    )

    result["flag_multiple_icu_stays"] = (
        result["icu_stay_count"].gt(1)
    )

    result["icu_end_discrepancy_hours"] = (
        result["icu_outtime"]
        - result["hospital_dischtime"]
    ).dt.total_seconds() / 3600

    result["icu_end_discrepancy_hours"] = (
        result["icu_end_discrepancy_hours"]
        .where(
            result["flag_icu_end_after_hospital_discharge"]
        )
    )

    quality_flag_columns = [
        "flag_icu_end_after_hospital_discharge",
        "flag_missing_icu_outtime",
    ]

    result["has_data_quality_warning"] = (
        result[quality_flag_columns].any(axis=1)
    )

    result["eligibility_reason"] = "eligible"

    def exclude(mask, reason: str) -> None:
        mask = (
            mask.fillna(False)
            & result["eligibility_reason"].eq(
                "eligible"
            )
        )

        result.loc[
            mask,
            "eligibility_reason",
        ] = reason

    exclude(
        result["_admission_join"].ne("both"),
        "missing_hospital_admission",
    )

    exclude(
        result["hospital_admittime"].isna(),
        "missing_hospital_admittime",
    )

    exclude(
        result["icu_intime"].isna(),
        "missing_icu_anchor",
    )

    exclude(
        result["hospital_dischtime"].isna(),
        "missing_hospital_dischtime",
    )

    exclude(
        result["icu_intime"]
        < result["hospital_admittime"],
        "icu_before_hospital_admission",
    )

    exclude(
        result["hospital_dischtime"]
        <= result["hospital_admittime"],
        "invalid_hospital_interval",
    )

    exclude(
        result["icu_outtime"].notna()
        & (
            result["icu_outtime"]
            <= result["icu_intime"]
        ),
        "invalid_icu_interval",
    )

    exclude(
        result["icu_intime"]
        >= result["hospital_dischtime"],
        "icu_after_hospital_discharge",
    )

    exclude(
        result["hospital_expire_flag"].isna()
        | ~result["hospital_expire_flag"].isin([0, 1]),
        "missing_or_invalid_hospital_outcome",
    )

    exclude(
        result["label"].ne(
            result["hospital_expire_flag"]
        ),
        "mortality_label_mismatch",
    )

    exclude(
        result["hospital_deathtime"].notna()
        & (
            result["hospital_deathtime"]
            < result["hospital_admittime"]
        ),
        "invalid_hospital_deathtime",
    )

    exclude(
        result["hospital_deathtime"].notna()
        & (
            result["hospital_deathtime"]
            <= result["prediction_time"]
        ),
        "death_before_or_at_cutoff",
    )

    exclude(
        result["hospital_dischtime"]
        <= result["prediction_time"],
        "discharge_before_or_at_cutoff",
    )

    exclude(
        result["hospital_expire_flag"].eq(1)
        & result["hospital_deathtime"].isna(),
        "death_time_unverified",
    )

    if config.require_in_icu_at_cutoff:

        exclude(
            result["flag_icu_end_after_hospital_discharge"],
            "icu_presence_unverified",
        )

        exclude(
            result["icu_outtime"].isna(),
            "missing_icu_outtime",
        )

        exclude(
            result["icu_outtime"]
            <= result["prediction_time"],
            "icu_discharge_before_or_at_cutoff",
        )

    result["landmark_eligible"] = (
        result["eligibility_reason"]
        .eq("eligible")
    )

    # ICU presence is based on the recorded focal ICU interval.
    # Hospital-based landmark eligibility remains independent
    # of whether the patient is still in the focal ICU.

    result["in_icu_at_cutoff"] = (
        (
            result["icu_intime"]
            <= result["prediction_time"]
        )
        & (
            result["icu_outtime"]
            > result["prediction_time"]
        )
    ).astype("boolean")

    result.loc[
        result["icu_intime"].isna()
        | result["icu_outtime"].isna()
        | result["prediction_time"].isna()
        | result["flag_icu_end_after_hospital_discharge"],
        "in_icu_at_cutoff",
    ] = pd.NA

    result = result.drop(
        columns=["_admission_join"]
    )

    if len(result) != len(cohort):
        raise RuntimeError(
            "Temporal preparation changed cohort size"
        )

    if result.duplicated(KEY_COLUMNS).any():
        raise RuntimeError(
            "Temporal preparation introduced duplicates"
        )

    return result
