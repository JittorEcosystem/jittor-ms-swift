"""Bind Ascend unit execution to an explicit, locally distributed core source."""
import copy
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]


def default_framework_archives(pin, root=ROOT):
    """Return the archive identities admitted by the default official unit recipe."""
    path = Path(root) / 'support/default-framework-archive.json'
    if not path.is_file():
        return {}
    lock = json.loads(path.read_bytes())
    if not isinstance(lock, dict):
        raise ValueError('Invalid default framework archive lock')
    commit = lock.get('framework_source_commit')
    digest = lock.get('archive_sha256')
    if (type(lock.get('schema_version')) is not int or lock['schema_version'] != 1
            or lock.get('scope') != 'default-official-unit-recipe'
            or not isinstance(commit, str) or re.fullmatch('[0-9a-f]{40}', commit) is None
            or not isinstance(digest, str) or re.fullmatch('[0-9a-f]{64}', digest) is None):
        raise ValueError('Invalid default framework archive lock')
    if commit != pin:
        return {}
    url = 'https://codeload.github.com/King-Wood-Shen/jittor/tar.gz/' + commit
    return {
        name: dict(url=url, sha256=digest, subdirectory=subdirectory)
        for name, subdirectory in (('jittor', None), ('jittor-compat', 'compat'))
    }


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
    if bundle.get('distribution') == 'public-base-git-delta-bundle':
        source_fields = ('upstream_commit', 'prerequisite_commit')
        valid_source = all(re.fullmatch('[a-f0-9]{40}', str(bundle.get(key, ''))) for key in source_fields)
    else:
        valid_source = (bundle.get('distribution') == 'local-git-delta-bundle'
                        and bundle.get('prerequisite_commit') == profile['base_framework_source_commit'])
    if not valid_source or re.fullmatch('[a-f0-9]{64}', str(bundle.get('sha256', ''))) is None:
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


def validate_installed_changes(provenance, identities):
    """Bind every declared runtime source change to the real installed RECORD."""
    for source, expected in provenance['profile']['changed_files_sha256'].items():
        # Source-distribution manifests stay bound to the full source profile
        # and external Git bundle. They are build inputs, not installed modules.
        # Keep these exact names: a nested file must still pass runtime mapping.
        if source in ('MANIFEST.in', 'compat/MANIFEST.in'):
            continue
        if source.startswith(('tests/','compat/tests/','docs/','agent/')):
            continue
        if source.startswith('compat/'):
            distribution, installed = 'jittor-compat','jittor/'+source
        elif source.startswith(('backends/','src/')):
            distribution, installed = 'jittor','jittor/'+source
        elif source.startswith('python/'):
            distribution, installed = 'jittor',source[len('python/'):]
        else:
            raise ValueError('Ascend source installation mapping requires review: '+source)
        observed=identities.get(distribution,{}).get('files_sha256',{}).get(installed)
        if observed!=expected:
            raise ValueError('Installed Ascend source differs from its local profile: '+source)
