"""Versioned clinical mapping candidates, independent of temporal eligibility."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml
from .unit_conversion import SUPPORTED

class UniqueLoader(yaml.SafeLoader):
    pass

def _mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if key in result:
            raise ValueError(f'Duplicate YAML key: {key}')
        result[key] = loader.construct_object(value_node)
    return result

UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)

def read_yaml(path):
    with Path(path).open() as f:
        doc = yaml.load(f, Loader=UniqueLoader)
    if doc['schema_version'] != 1:
        raise ValueError('Unsupported catalog schema')
    return doc

@dataclass
class ClinicalCatalog:
    features: dict
    groups: dict
    source_index: dict
    provenance: dict
    unmapped_group: dict
    demographic_groups: dict

    def lookup(self, table, itemid):
        match = self.source_index.get((table, itemid))
        if match is None:
            return {'feature_id':None,'mapping_status':'unmapped',**self.unmapped_group}
        name, source = match
        feature = self.features[name]
        return {'feature_id':name, **{k:v for k,v in feature.items() if k!='sources'}, **self.groups[name], **source}

    def validate_dictionaries(self, dictionaries):
        for (table, itemid), (_, source) in self.source_index.items():
            frame = dictionaries[table]
            if itemid not in frame.index:
                raise ValueError(f'Missing dictionary item {table}:{itemid}')
            row = frame.loc[itemid]
            if row['label'] != source['expected_label']:
                raise ValueError(f'Label mismatch {table}:{itemid}')
            if table == 'chartevents' and row['linksto'] != table:
                raise ValueError(f'Source mismatch {table}:{itemid}')
            if table == 'labevents' and row['fluid'] != source['specimen_fluid']:
                raise ValueError(f'Specimen mismatch {table}:{itemid}')


def load_clinical_catalog(features_path, groups_path):
    doc, gd = read_yaml(features_path), read_yaml(groups_path)
    features, groups = doc['features'], gd['feature_groups']
    if set(features) != set(groups):
        raise ValueError('Feature/group coverage mismatch')
    index = {}
    for name, feature in features.items():
        if feature['mapping_status'] not in {'candidate','approved','excluded_predictor'}:
            raise ValueError(f'Invalid mapping status: {name}')
        if feature['value_type'] not in {'numeric','mixed','categorical'}:
            raise ValueError(f'Invalid value type: {name}')
        if not feature['sources']:
            raise ValueError(f'Empty sources: {name}')
        for source in feature['sources']:
            key = (source['table'], source['itemid'])
            if key[0] not in {'chartevents','labevents'} or type(key[1]) is not int:
                raise ValueError(f'Invalid source: {key}')
            if key in index:
                raise ValueError(f'Duplicate source mapping: {key}')
            if source['conversion'] not in SUPPORTED:
                raise ValueError(f'Unknown conversion: {key}')
            index[key] = (name, source)
    for group in [*groups.values(), *gd['demographic_groups'].values(), gd['unmapped_group']]:
        if not all(isinstance(group[k],str) and group[k] for k in ('broad_group','fine_group')):
            raise ValueError('Invalid group')
    return ClinicalCatalog(features, groups, index, {k:doc[k] for k in ('mimic_version','mimic_code_commit')},gd['unmapped_group'],gd['demographic_groups'])
