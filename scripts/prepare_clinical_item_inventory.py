"""PRE-4.4a/b: reproducible strict chart-item inventory and review queue.

No outcome fields, no catalog edits, no predictor approval.
The value inventory is private and opt-in.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from clinical_llm_conformal.clinical_catalog import load_clinical_catalog

KEYS = ["subject_id", "hadm_id"]
COLUMNS = KEYS + ["source_table", "itemid", "feature_id", "valuenum",
                  "value", "valueuom", "eligible_strict", "eligible_with_proxy",
                  "event_time", "available_time", "observation_start",
                  "prediction_time", "landmark_eligible", "normalization_status"]

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def inventory(events, cohort, dictionary, catalog):
    if cohort.duplicated(KEYS).any() or cohort[KEYS].isna().any().any():
        raise ValueError("Invalid eligible cohort keys")
    if not len(cohort) or not cohort.landmark_eligible.eq(True).all():
        raise ValueError("Expected nonempty landmark-eligible cohort")
    if events[KEYS+["itemid"]].isna().any().any():
        raise ValueError("Missing event keys")
    if not events.source_table.eq("chartevents").all():
        raise ValueError("Unexpected source")
    for col in ["eligible_strict", "eligible_with_proxy", "landmark_eligible"]:
        if not events[col].eq(True).fillna(False).all():
            raise ValueError(f"Non-strict record: {col}")
    for condition in [events.event_time >= events.observation_start,
                      events.event_time < events.prediction_time,
                      events.available_time >= events.event_time,
                      events.available_time < events.prediction_time]:
        if not condition.fillna(False).all():
            raise ValueError("Temporal invariant failed")
    if not pd.MultiIndex.from_frame(events[KEYS]).isin(
        pd.MultiIndex.from_frame(cohort[KEYS])).all():
        raise ValueError("Event outside eligible cohort")
    if dictionary.itemid.duplicated().any():
        raise ValueError("Duplicate dictionary item IDs")
    e = events.copy()
    e["has_numeric"] = e.valuenum.notna()
    e["has_text_only"] = e.valuenum.isna() & e.value.notna()
    e["has_neither"] = e.valuenum.isna() & e.value.isna()
    e["has_unit"] = e.valueuom.notna() & e.valueuom.fillna("").str.strip().ne("")
    expected = {int(i): catalog.lookup("chartevents", int(i)).get("feature_id")
                for i in e.itemid.unique()}
    actual = e.itemid.map(expected).astype("string").fillna("")
    if not actual.eq(e.feature_id.astype("string").fillna("")).all():
        raise ValueError("Canonical input does not match current catalog")
    counts = e.groupby("itemid").agg(
        strict_events=("itemid","size"), numeric_events=("has_numeric","sum"),
        text_only_events=("has_text_only","sum"), neither_events=("has_neither","sum"),
        unit_present_events=("has_unit","sum")).reset_index()
    admissions = e[KEYS+["itemid"]].drop_duplicates().groupby("itemid").size()
    counts["strict_admissions"] = counts.itemid.map(admissions)
    counts["admission_coverage_pct"] = 100*counts.strict_admissions/len(cohort)
    counts["events_per_admission"] = counts.strict_events/counts.strict_admissions
    counts["numeric_fraction"] = counts.numeric_events/counts.strict_events
    counts["text_only_fraction"] = counts.text_only_events/counts.strict_events
    counts["feature_id"] = counts.itemid.map(expected)
    counts["mapped"] = counts.feature_id.notna()
    cols = ["itemid","label","abbreviation","category","unitname","param_type","linksto"]
    counts = counts.merge(dictionary[cols], on="itemid", how="left", validate="one_to_one")
    if counts.label.isna().any() or not counts.linksto.eq("chartevents").all():
        raise ValueError("Dictionary coverage/source mismatch")
    for i in counts.loc[counts.mapped,"itemid"]:
        m = catalog.lookup("chartevents",int(i))
        if dictionary.loc[dictionary.itemid.eq(i),"label"].iloc[0] != m["expected_label"]:
            raise ValueError(f"Catalog label mismatch: {i}")
    return e, counts.sort_values(["mapped","strict_admissions","strict_events","itemid"],
                                 ascending=[True,False,False,True])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mimic-root",type=Path,default=Path("/data/mimiciv"))
    p.add_argument("--cohort-name",default="clinicrealm_200")
    p.add_argument("--cutoff-hours",type=float,default=24)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--private-text-counts",action="store_true")
    a=p.parse_args()
    root=a.mimic_root/"derived/temporal_clinical"/f"{a.cohort_name}_{a.cutoff_hours:g}h"
    source=root/"canonical_measurements/chartevents_expanded/strict.parquet"
    cohort_path=root/"cohort.parquet"
    ref=a.mimic_root/"reference/v3.1"
    dictionary_path=ref/"dictionaries/d_items.parquet"
    concept_path=ref/"catalog_review/mimic_concept_candidates.parquet"
    features=Path("configs/clinical_features.yaml")
    groups=Path("configs/clinical_groups.yaml")
    dest=a.output_dir or root/"clinical_coverage"
    if dest.exists():
        raise FileExistsError(f"Use a new output directory: {dest}")
    cat=load_clinical_catalog(features,groups)
    cohort=pd.read_parquet(cohort_path,columns=KEYS+["landmark_eligible","cutoff_hours"])
    if not cohort.cutoff_hours.eq(a.cutoff_hours).all():
        raise ValueError("Cutoff mismatch")
    cohort=cohort.loc[cohort.landmark_eligible].copy()
    e, inv=inventory(pd.read_parquet(source,columns=COLUMNS),cohort,
                     pd.read_parquet(dictionary_path),cat)
    paths=[source,cohort_path,dictionary_path,features,groups]
    inv["reference_concepts"]=""
    if concept_path.exists():
        c=pd.read_parquet(concept_path)
        c=c.loc[c.source_table.eq("chartevents")]
        refs=c.groupby("itemid").concept_file.agg(lambda s:";".join(sorted(set(s))))
        inv["reference_concepts"]=inv.itemid.map(refs).fillna("")
        paths.append(concept_path)
    # Every unmapped item gets a review row. No prevalence cutoff.
    queue=inv.loc[~inv.mapped].copy()
    queue["review_status"]="pending"
    queue["semantic_class"]=""
    queue["proposed_feature_id"]=""
    queue["rationale"]=""
    # Category totals are item/event counts, not summed admission prevalence.
    categories=inv.groupby(["category","mapped"],dropna=False).agg(
        itemids=("itemid","size"),events=("strict_events","sum")).reset_index()
    units=e.loc[e.has_numeric].groupby(["itemid","valueuom"],dropna=False).size().rename("events").reset_index()
    norm=e.groupby(["itemid","normalization_status"],dropna=False).size().rename("events").reset_index()
    summary={"eligible_admissions":len(cohort),"strict_events":len(e),
             "strict_itemids":len(inv),"mapped_events":int(inv.loc[inv.mapped,"strict_events"].sum()),
             "mapped_itemids":int(inv.mapped.sum()),"unmapped_events":int(queue.strict_events.sum()),
             "unmapped_itemids":len(queue),"review_pending":len(queue),
             "coverage_threshold_counts":{str(t):int(queue.admission_coverage_pct.ge(t).sum()) for t in [90,75,50,25,10,5,1]},
             "source_sha256":{str(x):sha(x) for x in paths},
             "private_text_counts":a.private_text_counts}
    if int(inv.strict_events.sum()) != len(e):
        raise ValueError("Inventory count mismatch")
    # Publish to a fresh directory only. Summary written last as completion marker.
    dest.mkdir(parents=True,exist_ok=False,mode=0o700)
    inv.to_parquet(dest/"item_inventory.parquet",index=False)
    inv.to_csv(dest/"item_inventory.csv",index=False)
    queue.to_csv(dest/"item_review_queue.csv",index=False)
    categories.to_csv(dest/"category_coverage.csv",index=False)
    units.to_csv(dest/"numeric_unit_inventory.csv",index=False)
    norm.to_csv(dest/"normalization_inventory.csv",index=False)
    if a.private_text_counts:
        text=e.loc[e.has_text_only].groupby(["itemid","value"],dropna=False).size().rename("events").reset_index()
        text.to_parquet(dest/"categorical_value_inventory.parquet",index=False)
    (dest/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    print("Saved:",dest)
    print("PRE-4.4a inventory: PASS (clinical review pending)")

if __name__=="__main__":
    main()
