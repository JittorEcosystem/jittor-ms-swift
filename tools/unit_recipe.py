"""Bind Ascend unit execution to an explicit, locally distributed core source."""
import copy
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]


def candidate_recipe(config, device, root=ROOT):
    result=copy.deepcopy(config)
    if device!='ascend':
        return result,None
    path=Path(root)/'support/ascend-unit-recipe.json'
    payload=path.read_bytes()
    profile=json.loads(payload)
    if (profile.get('schema_version')!=1 or profile.get('device')!='ascend'
            or profile.get('scope')!='official-unit-tests'
            or not isinstance(profile.get('id'),str) or not profile['id']
            or profile.get('local_source_required') is not True
            or profile.get('base_framework_source_commit')!=config['framework_source_commit']):
        raise ValueError('Ascend local unit profile does not extend the declared public recipe')
    pin=profile.get('framework_source_commit')
    if (not isinstance(pin,str) or re.fullmatch('[0-9a-f]{40}',pin) is None
            or pin==profile['base_framework_source_commit']):
        raise ValueError('Ascend unit profile requires its actual local framework commit')
    bundle=profile.get('source_bundle',{})
    if (bundle.get('distribution')!='local-git-delta-bundle'
            or bundle.get('prerequisite_commit')!=profile['base_framework_source_commit']
            or not isinstance(bundle.get('sha256'),str)
            or re.fullmatch('[0-9a-f]{64}',bundle['sha256']) is None):
        raise ValueError('Missing locally distributed Ascend source-bundle identity')
    changed=profile.get('changed_files_sha256')
    if (not isinstance(changed,dict) or 'compat/torch/installers/core.py' not in changed
            or any(not isinstance(name,str) or name.startswith('/') or '\\' in name or ':' in name
                   or '..' in name.split('/') or not isinstance(digest,str)
                   or re.fullmatch('[0-9a-f]{64}',digest) is None for name,digest in changed.items())):
        raise ValueError('Missing relative source-file hashes for the local Ascend change')
    result['framework_source_commit']=pin
    return result,{'profile':profile,'path':'support/ascend-unit-recipe.json',
                   'sha256':hashlib.sha256(payload).hexdigest()}
