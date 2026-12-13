"""Generate a preliminary MIMIC concept-to-dictionary inventory."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import pandas as pd


CONCEPT_FILES = {
    "demographics/age.sql": "demographics",
    "demographics/weight_durations.sql": "anthropometrics",
    "measurement/height.sql": "anthropometrics",
    "measurement/vitalsign.sql": "vital_signs",
    "measurement/gcs.sql": "neurological",
    "measurement/icp.sql": "neurological",
    "measurement/rhythm.sql": "cardiovascular",
    "measurement/ventilator_setting.sql": "respiratory",
    "measurement/oxygen_delivery.sql": "respiratory",
    "measurement/bg.sql": "blood_gas",
    "measurement/chemistry.sql": "chemistry",
    "measurement/complete_blood_count.sql": "hematology",
    "measurement/blood_differential.sql": "hematology",
    "measurement/coagulation.sql": "coagulation",
    "measurement/enzyme.sql": "enzymes",
    "measurement/cardiac_marker.sql": "cardiac_biomarkers",
    "measurement/inflammation.sql": "inflammation",
    "measurement/urine_output.sql": "fluid_balance",
    "measurement/urine_output_rate.sql": "fluid_balance",
    "treatment/rrt.sql": "renal_support",
    "treatment/crrt.sql": "renal_support",
    "treatment/ventilation.sql": "respiratory_support",
    "treatment/invasive_line.sql": "vascular_access",
}


def strip_sql_comments(sql: str) -> str:
    sql = re.sub(
        r"/\*.*?\*/",
        "",
        sql,
        flags=re.DOTALL,
    )

    return re.sub(r"--[^\n]*", "", sql)


def git_commit(repo: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def main() -> None:

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--mimic-code",
        type=Path,
        default=Path.home() / "reference-repos/mimic-code",
    )

    parser.add_argument(
        "--reference-root",
        type=Path,
        default=Path("/data/mimiciv/reference/v3.1"),
    )

    args = parser.parse_args()

    concept_root = (
        args.mimic_code
        / "mimic-iv"
        / "concepts"
    )

    dictionary_root = (
        args.reference_root / "dictionaries"
    )

    output_root = (
        args.reference_root / "catalog_review"
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    items = pd.read_parquet(
        dictionary_root / "d_items.parquet"
    )

    labs = pd.read_parquet(
        dictionary_root / "d_labitems.parquet"
    )

    assert not items.itemid.duplicated().any()
    assert not labs.itemid.duplicated().any()

    items = items.set_index("itemid")
    labs = labs.set_index("itemid")

    rows = []
    concept_summary = []

    commit = git_commit(args.mimic_code)

    print("MIMIC-code commit:", commit)

    for relative_path, domain in CONCEPT_FILES.items():

        path = concept_root / relative_path

        if not path.is_file():

            print("MISSING:", relative_path)

            concept_summary.append({
                "concept_file": relative_path,
                "domain": domain,
                "status": "missing_file",
            })

            continue

        sql = strip_sql_comments(
            path.read_text(encoding="utf-8")
        )

        # Preliminary candidate discovery only.
        # These literals are not guaranteed to be item IDs
        # in every SQL expression.

        numeric_literals = {
            int(value)
            for value in re.findall(
                r"(?<![\w.])\d{5,6}(?![\w.])",
                sql,
            )
        }

        chart_matches = (
            numeric_literals & set(items.index)
        )

        lab_matches = (
            numeric_literals & set(labs.index)
        )

        for itemid in sorted(chart_matches):

            item = items.loc[itemid]

            rows.append({
                "concept_file": relative_path,
                "domain": domain,
                "source_table": item["linksto"],
                "itemid": itemid,
                "label": item["label"],
                "category": item["category"],
                "unitname": item["unitname"],
                "param_type": item["param_type"],
                "fluid": None,
                "review_status": "candidate",
            })

        for itemid in sorted(lab_matches):

            item = labs.loc[itemid]

            rows.append({
                "concept_file": relative_path,
                "domain": domain,
                "source_table": "labevents",
                "itemid": itemid,
                "label": item["label"],
                "category": item["category"],
                "unitname": None,
                "param_type": None,
                "fluid": item["fluid"],
                "review_status": "candidate",
            })

        concept_summary.append({
            "concept_file": relative_path,
            "domain": domain,
            "status": "reviewed_for_candidates",
            "icu_item_matches": len(chart_matches),
            "lab_item_matches": len(lab_matches),
        })

        print(
            f"{relative_path:45s} "
            f"ICU={len(chart_matches):4d} "
            f"LAB={len(lab_matches):4d}"
        )

    candidates = pd.DataFrame(rows)

    if candidates.empty:
        raise RuntimeError(
            "No concept candidates found"
        )

    candidates = candidates.sort_values([
        "domain",
        "concept_file",
        "source_table",
        "itemid",
    ])

    candidates.to_csv(
        output_root / "mimic_concept_candidates.csv",
        index=False,
    )

    candidates.to_parquet(
        output_root / "mimic_concept_candidates.parquet",
        index=False,
    )

    unique_items = candidates.drop_duplicates(
        ["source_table", "itemid"]
    )

    summary = {
        "mimic_code_commit": commit,
        "concept_files_requested": len(CONCEPT_FILES),
        "concept_files_found": sum(
            row["status"] != "missing_file"
            for row in concept_summary
        ),
        "candidate_mappings": len(candidates),
        "unique_source_items": len(unique_items),
        "concepts": concept_summary,
    }

    (
        output_root / "mimic_concept_review.json"
    ).write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    print("\n=== Candidate mappings by source ===")

    print(
        candidates.groupby("source_table")
        .size()
        .to_string()
    )

    print("\n=== Unique candidate items by source ===")

    print(
        unique_items.groupby("source_table")
        .size()
        .to_string()
    )

    print("\n=== Candidate mappings by domain ===")

    print(
        candidates.groupby("domain")
        .size()
        .to_string()
    )

    print("\nTotal candidate mappings:", len(candidates))
    print("Unique source items:", len(unique_items))
    print("Saved:", output_root)

    print("\nPRE-3.4 concept candidate discovery: PASS")


if __name__ == "__main__":
    main()
