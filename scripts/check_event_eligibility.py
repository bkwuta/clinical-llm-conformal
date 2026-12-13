"""Synthetic regression checks for event eligibility."""

from __future__ import annotations

import pandas as pd

from clinical_llm_conformal.event_eligibility import (
    SourcePolicy,
    classify_events,
    load_source_policies,
    summarize_events,
)


def main() -> None:

    policies = load_source_policies(
        "configs/event_availability.yaml"
    )

    cohort = pd.DataFrame(
        {
            "subject_id": [1, 2],

            "hadm_id": [101, 102],

            "observation_start": pd.to_datetime(
                [
                    "2025-01-01 08:00:00",
                    "2025-01-01 08:00:00",
                ]
            ),

            "prediction_time": pd.to_datetime(
                [
                    "2025-01-02 16:00:00",
                    "2025-01-02 16:00:00",
                ]
            ),

            "landmark_eligible": [
                True,
                False,
            ],

            "label": [0, 1],
        }
    )

    cases = [
        (
            "pre_icu_observation",
            1,
            101,
            "2025-01-01 10:00:00",
            "2025-01-01 10:05:00",
            "available_before_cutoff",
        ),
        (
            "normal_observation",
            1,
            101,
            "2025-01-02 12:00:00",
            "2025-01-02 12:05:00",
            "available_before_cutoff",
        ),
        (
            "exact_cutoff",
            1,
            101,
            "2025-01-02 16:00:00",
            "2025-01-02 16:00:00",
            "event_after_cutoff",
        ),
        (
            "late_documentation",
            1,
            101,
            "2025-01-02 15:30:00",
            "2025-01-02 17:00:00",
            "available_after_cutoff",
        ),
        (
            "documentation_at_cutoff",
            1,
            101,
            "2025-01-02 15:30:00",
            "2025-01-02 16:00:00",
            "available_after_cutoff",
        ),
        (
            "missing_storetime",
            1,
            101,
            "2025-01-02 12:00:00",
            None,
            "availability_unverified",
        ),
        (
            "before_admission",
            1,
            101,
            "2025-01-01 07:00:00",
            "2025-01-01 07:05:00",
            "before_observation_window",
        ),
        (
            "wrong_admission",
            1,
            999,
            "2025-01-02 12:00:00",
            "2025-01-02 12:05:00",
            "outside_cohort",
        ),
        (
            "wrong_patient",
            9,
            101,
            "2025-01-02 12:00:00",
            "2025-01-02 12:05:00",
            "outside_cohort",
        ),
        (
            "ineligible_admission",
            2,
            102,
            "2025-01-02 12:00:00",
            "2025-01-02 12:05:00",
            "landmark_ineligible",
        ),
        (
            "invalid_timestamp_order",
            1,
            101,
            "2025-01-02 12:00:00",
            "2025-01-02 11:00:00",
            "invalid_temporal_record",
        ),
        (
            "missing_event_time",
            1,
            101,
            None,
            "2025-01-02 12:05:00",
            "missing_event_time",
        ),
        (
            "invalid_timestamp",
            1,
            101,
            "not-a-timestamp",
            "2025-01-02 12:05:00",
            "invalid_timestamp",
        ),
        (
            "observation_at_admission",
            1,
            101,
            "2025-01-01 08:00:00",
            "2025-01-01 08:00:00",
            "available_before_cutoff",
        ),
    ]

    events = pd.DataFrame(
        cases,
        columns=[
            "case",
            "subject_id",
            "hadm_id",
            "charttime",
            "storetime",
            "expected",
        ],
    )

    events["valuenum"] = 100.0

    result = classify_events(
        events,
        cohort,
        policy=SourcePolicy(
            source_table="chartevents",
            event_time_column="charttime",
            available_time_column="storetime",
            availability_evidence="documentation_timestamp",
        ),
    )

    print("=== Point observation checks ===")

    for row in result.itertuples():

        assert row.temporal_status == row.expected, (
            f"{row.case}: expected {row.expected}, "
            f"received {row.temporal_status}"
        )

        print(
            f"{row.case:30s} "
            f"{row.temporal_status:30s} PASS"
        )

    assert len(result) == len(events)

    assert result["eligible_strict"].sum() == 3

    assert "label" not in result.columns

    assert result["valuenum"].eq(100.0).all()

    print("\n=== Laboratory without storetime ===")

    labs = events.iloc[[1]].drop(
        columns=["storetime"]
    )

    lab_result = classify_events(
        labs,
        cohort,
        policy=policies["labevents"],
    )

    assert lab_result[
        "temporal_status"
    ].eq(
        "availability_unverified"
    ).all()

    assert not lab_result[
        "eligible_strict"
    ].any()

    print("Missing availability evidence: PASS")

    print("\n=== Untimed diagnoses ===")

    diagnoses = pd.DataFrame(
        {
            "subject_id": [1],
            "hadm_id": [101],
            "icd_code": ["SYNTHETIC"],
        }
    )

    diagnosis_result = classify_events(
        diagnoses,
        cohort,
        policy=policies["diagnoses_icd"],
    )

    assert diagnosis_result[
        "temporal_status"
    ].eq(
        "availability_unverified"
    ).all()

    assert not diagnosis_result[
        "eligible_strict"
    ].any()

    assert len(diagnosis_result) == 1

    print("Diagnosis preserved but unverified: PASS")

    print("\n=== Unresolved prescription timing ===")

    prescriptions = pd.DataFrame(
        {
            "subject_id": [1],
            "hadm_id": [101],
            "starttime": [
                "2025-01-02 12:00:00",
            ],
            "stoptime": [
                "2025-01-03 12:00:00",
            ],
            "drug": ["Synthetic drug"],
        }
    )

    prescription_result = classify_events(
        prescriptions,
        cohort,
        policy=policies["prescriptions"],
    )

    assert prescription_result[
        "temporal_status"
    ].eq(
        "availability_unverified"
    ).all()

    assert not prescription_result[
        "eligible_strict"
    ].any()

    print("Prescription preserved but unverified: PASS")

    print("\n=== Proxy policy separation ===")

    proxy_policy = SourcePolicy(
        source_table="synthetic_proxy",
        event_time_column="charttime",
        available_time_column="storetime",
        availability_evidence="approved_proxy",
    )

    proxy_result = classify_events(
        events.iloc[[1]],
        cohort,
        policy=proxy_policy,
    )

    assert proxy_result[
        "temporal_status"
    ].eq(
        "proxy_available"
    ).all()

    assert not proxy_result[
        "eligible_strict"
    ].any()

    assert proxy_result[
        "eligible_with_proxy"
    ].all()

    print("Proxy excluded from strict view: PASS")

    print("\n=== Missing measurement value ===")

    missing_value = events.iloc[[1]].copy()

    missing_value["valuenum"] = float("nan")

    missing_result = classify_events(
        missing_value,
        cohort,
        policy=policies["chartevents"],
    )

    assert len(missing_result) == 1

    assert missing_result[
        "valuenum"
    ].isna().all()

    assert missing_result[
        "eligible_strict"
    ].all()

    print("Observed event with missing value preserved: PASS")

    print("\n=== Reversed timestamp policy checks ===")
    from dataclasses import replace

    chart_policy = policies["chartevents"]
    # Explicitly check the configured 60-minute policy.
    assert chart_policy.reversed_timestamp_policy == "proxy_within_tolerance"
    assert chart_policy.reversed_timestamp_tolerance_minutes == 60
    reversed_cases = pd.DataFrame({
        "subject_id": [1] * 7,
        "hadm_id": [101] * 7,
        "charttime": ["2025-01-02 12:00:00"] * 5 + [
            "2025-01-02 16:00:00", "2025-01-02 15:30:00"],
        "storetime": [
            "2025-01-02 11:59:00", "2025-01-02 11:00:00",
            "2025-01-02 10:59:59", None, "2025-01-02 12:05:00",
            "2025-01-02 15:59:00", "2025-01-02 16:00:00"],
    })
    r = classify_events(reversed_cases, cohort, policy=chart_policy)
    assert r.temporal_status.tolist() == [
        "proxy_available", "proxy_available", "invalid_temporal_record",
        "availability_unverified", "available_before_cutoff",
        "event_after_cutoff", "available_after_cutoff"]
    assert r.eligible_strict.sum() == 1
    assert r.eligible_with_proxy.sum() == 3
    assert r.flag_reversed_timestamps.tolist() == [True, True, True, False, False, True, False]
    assert r.loc[0, "effective_available_time"] == r.loc[0, "event_time"]
    assert pd.isna(r.loc[3, "effective_available_time"])
    assert r.loc[1, "timestamp_order_difference_seconds"] == 3600
    reject = replace(chart_policy, reversed_timestamp_policy="reject")
    rr = classify_events(reversed_cases, cohort, policy=reject)
    assert rr.temporal_status.iloc[0] == "invalid_temporal_record"
    assert rr.eligible_strict.equals(r.eligible_strict)
    lab = classify_events(reversed_cases, cohort, policy=policies["labevents"])
    assert lab.temporal_status.iloc[0] == "invalid_temporal_record"
    print("Reversed timestamp boundary, flags, strict/proxy separation: PASS")

    print("\n=== Summary ===")

    summary = summarize_events(result)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nP2 synthetic event eligibility: PASS")


if __name__ == "__main__":
    main()
