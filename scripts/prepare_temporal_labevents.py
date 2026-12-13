"""Classify comprehensive MIMIC-IV laboratory events using the existing policy."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import pandas as pd
import pyarrow.parquet as pq

from clinical_llm_conformal.event_eligibility import classify_events, load_source_policies

KEYS = ['subject_id', 'hadm_id']
REQUIRED = {'labevent_id', 'subject_id', 'hadm_id', 'specimen_id', 'itemid',
            'order_provider_id', 'charttime', 'storetime', 'value', 'valuenum',
            'valueuom', 'ref_range_lower', 'ref_range_upper', 'flag', 'priority', 'comments'}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def classify_and_validate(labs, cohort, policy):
    require(REQUIRED <= set(labs), 'Missing laboratory columns')
    require(not labs.empty, 'Empty laboratory source')
    require(not cohort[KEYS].isna().any().any() and not cohort.duplicated(KEYS).any(), 'Invalid cohort keys')
    require(not labs[KEYS + ['labevent_id', 'specimen_id', 'itemid']].isna().any().any(), 'Missing required identifiers')
    require(labs.labevent_id.is_unique, 'Duplicate laboratory event IDs')
    require(pd.MultiIndex.from_frame(labs[KEYS]).isin(pd.MultiIndex.from_frame(cohort[KEYS])).all(), 'Unexpected admission linkage')
    require((policy.source_table, policy.event_time_column, policy.available_time_column,
             policy.availability_evidence, policy.temporal_kind, policy.reversed_timestamp_policy,
             policy.reversed_timestamp_tolerance_minutes) ==
            ('labevents', 'charttime', 'storetime', 'documentation_timestamp', 'point', 'reject', 0),
            'Laboratory policy differs from PRE-5 approved design')
    out = classify_events(labs, cohort, policy=policy)
    pd.testing.assert_frame_equal(out[labs.columns].reset_index(drop=True), labs.reset_index(drop=True))
    require(out.source_table.eq('labevents').all(), 'Wrong source table')
    require(not {'label', 'hospital_expire_flag', 'hospital_deathtime', 'hospital_dischtime'} & set(out), 'Outcome columns present')
    # Independent eligibility mask; do not use status to derive expected flags.
    e, a = out.event_time, out.available_time
    expected = (out.landmark_eligible.eq(True) & e.notna() & a.notna()
                & out.observation_start.notna() & out.prediction_time.notna()
                & out.observation_start.lt(out.prediction_time)
                & e.ge(out.observation_start) & e.lt(out.prediction_time)
                & a.ge(e) & a.lt(out.prediction_time)).fillna(False)
    require(out.eligible_strict.eq(expected).all(), 'Strict eligibility differs from independent mask')
    require(out.eligible_with_proxy.eq(expected).all(), 'Laboratory proxy eligibility differs from strict')
    require(out.temporal_status.eq('available_before_cutoff').eq(expected).all(), 'Status mismatch')
    strict = out.loc[out.eligible_strict].copy()
    require(strict.effective_available_time.eq(strict.available_time).all(), 'Effective availability differs')
    return out, strict


def inventory(out, strict):
    def stats(frame, prefix):
        g = frame.groupby('itemid')
        counts = g.size().rename(prefix + '_events').to_frame()
        counts[prefix + '_admissions'] = frame.drop_duplicates(KEYS + ['itemid']).groupby('itemid').size()
        counts[prefix + '_numeric_events'] = g.valuenum.count()
        counts[prefix + '_missing_both_values'] = frame.assign(missing=frame.valuenum.isna() & frame.value.isna()).groupby('itemid').missing.sum()
        return counts
    result = stats(out, 'total').join(stats(strict, 'strict'), how='left').fillna(0).astype('int64').reset_index()
    result['strict_event_fraction'] = result.strict_events / result.total_events
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mimic-root', type=Path, default=Path('/data/mimiciv'))
    p.add_argument('--cohort-name', default='clinicrealm_200')
    p.add_argument('--cutoff-hours', type=float, default=24)
    p.add_argument('--input-file', type=Path)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--policy-config', type=Path, default=Path('configs/event_availability.yaml'))
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    root = a.mimic_root / 'derived/temporal_clinical' / f'{a.cohort_name}_{a.cutoff_hours:g}h'
    source = a.input_file or a.mimic_root / 'raw_cohorts' / a.cohort_name / 'labevents/labevents.parquet'
    dest = a.output_dir or root / 'labevents_expanded'
    cohort_path = root / 'cohort.parquet'
    original_cohort = a.mimic_root / 'cohorts' / (a.cohort_name + '.parquet')
    manifest_path = source.parent / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    require(manifest['output_file'] == source.name, 'Source/manifest mismatch')
    require(manifest['admission_linkage_policy'] == 'explicit_hadm_id_only; null_hadm_id excluded, no reassignment', 'Unexpected linkage policy')
    require(manifest['observation_cutoff_applied'] is False, 'Unexpected raw observation cutoff')
    require(manifest['source_table'].split('.')[-1] == 'labevents', 'Unexpected manifest source')
    source_hash = digest(source)
    require(source_hash == manifest['output_sha256'], 'Raw checksum mismatch')
    require(digest(original_cohort) == manifest['cohort_sha256'], 'Original cohort checksum mismatch')
    names = ['classified_labevents.parquet', 'strict_labevents.parquet', 'proxy_inclusive_labevents.parquet', 'item_coverage.parquet', 'summary.json']
    require(dest.resolve() not in {source.parent.resolve(), root.resolve(), (root/'labevents').resolve(), (root/'chartevents').resolve(), (root/'chartevents_expanded').resolve()}, 'Unsafe output directory')
    if not a.overwrite and any((dest/n).exists() for n in names):
        raise FileExistsError('Output already exists; use --overwrite only to regenerate')
    cohort = pd.read_parquet(cohort_path)
    require(cohort.cutoff_hours.eq(a.cutoff_hours).all(), 'Cohort cutoff mismatch')
    original = pd.read_parquet(original_cohort, columns=KEYS)
    require(len(cohort) == len(original) == manifest['cohort_admissions'], 'Cohort size mismatch')
    require(set(cohort[KEYS].itertuples(index=False, name=None)) == set(original[KEYS].itertuples(index=False, name=None)), 'Cohort membership mismatch')
    labs = pd.read_parquet(source)
    require(len(labs) == manifest['rows'], 'Raw row count mismatch')
    require(labs.itemid.nunique() == manifest['unique_itemids'], 'Raw item count mismatch')
    require(labs[KEYS].drop_duplicates().shape[0] == manifest['admissions_with_records'], 'Raw admission count mismatch')
    require(labs.storetime.isna().sum() == manifest['missing_storetime'], 'Missing storetime count mismatch')
    require(labs.specimen_id.isna().sum() == manifest['missing_specimen_id'], 'Missing specimen count mismatch')
    policy = load_source_policies(a.policy_config)['labevents']
    out, strict = classify_and_validate(labs, cohort, policy)
    coverage = inventory(out, strict)
    require(coverage.total_events.sum() == len(out) and coverage.strict_events.sum() == len(strict), 'Inventory count mismatch')
    eligible = cohort.loc[cohort.landmark_eligible, KEYS]
    strict_admissions = strict[KEYS].drop_duplicates().shape[0]
    summary = {
        'source_file': str(source), 'source_sha256': source_hash,
        'cohort_file': str(cohort_path), 'cohort_sha256': digest(cohort_path),
        'policy_config': str(a.policy_config), 'policy_sha256': digest(a.policy_config),
        'cutoff_hours': a.cutoff_hours, 'cohort_admissions': len(cohort), 'landmark_eligible_admissions': len(eligible),
        'total_scanned_events': len(labs), 'total_selected_events': len(out),
        'total_strict_events': len(strict), 'total_proxy_inclusive_events': len(strict), 'additional_proxy_events': 0,
        'admissions_with_events': labs[KEYS].drop_duplicates().shape[0],
        'admissions_with_strict_events': strict_admissions,
        'eligible_admissions_without_strict_events': len(eligible)-strict_admissions,
        'unique_itemids': out.itemid.nunique(), 'strict_unique_itemids': strict.itemid.nunique(),
        'missing_storetime': int(labs.storetime.isna().sum()),
        'all_reversed_timestamp_events': int(out.flag_reversed_timestamps.sum()),
        'strict_numeric_events': int(strict.valuenum.notna().sum()),
        'strict_text_only_events': int((strict.valuenum.isna() & strict.value.notna()).sum()),
        'strict_events_missing_both_values': int((strict.valuenum.isna() & strict.value.isna()).sum()),
        'strict_specimens': strict[['subject_id','specimen_id']].drop_duplicates().shape[0],
        'strict_pre_icu_events': int((strict.event_time < strict.merge(cohort[KEYS+['icu_intime']], on=KEYS, validate='many_to_one').icu_intime.set_axis(strict.index)).sum()),
        'temporal_status_counts': {str(k): int(v) for k,v in out.temporal_status.value_counts().items()},
        'admission_linkage_policy': manifest['admission_linkage_policy'],
    }
    require(sum(summary['temporal_status_counts'].values()) == len(out), 'Status count mismatch')
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pre54-', dir=dest) as tmp:
        tmp = Path(tmp)
        for name, frame in zip(names[:4], [out, strict, strict, coverage]):
            frame.to_parquet(tmp/name, index=False, compression='zstd')
            require(pq.ParquetFile(tmp/name).metadata.num_rows == len(frame), 'Saved row count mismatch')
        summary['output_sha256'] = {n: digest(tmp/n) for n in names[:4]}
        (tmp/names[4]).write_text(json.dumps(summary, indent=2)+'\n')
        for name in names:
            (tmp/name).replace(dest/name)
    print(json.dumps(summary, indent=2))
    print('Saved:', dest)
    print('PRE-5.4 laboratory temporal preparation: PASS')


if __name__ == '__main__':
    main()
