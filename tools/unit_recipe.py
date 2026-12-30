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


# The original one-commit review remains valid only for that public base.
# The current archive has a different parent and changes outside src/.
_SELECTION_AUDIT = 'ascend-source-audit/selection-v2.json'


def _verify_selection_audit(root, lock, profile, claims):
    """Bind the independent vendor selection to a reviewed pair of Git trees."""
    source = lock['source_audit']
    path = Path(root) / 'support' / _SELECTION_AUDIT
    if (source['artifact'] != _SELECTION_AUDIT or path.parent.is_symlink()
            or path.is_symlink() or not path.is_file()):
        raise ValueError('Missing Ascend source selection audit')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != source['sha256']:
        raise ValueError('Ascend source selection audit digest differs')
    audit = json.loads(payload)
    review = lock['source_review']
    sdk = {
        'base': review['authenticated_sdk_main'],
        'proposal': review['integrated_sdk_base'],
        'swift_upstream_commit': lock['swift_upstream_commit'],
    }
    vendor = {
        'commit': lock['vendor_framework_source_commit'],
        'tree': review['vendor_framework_tree'],
        'parent': review['vendor_parent_commit'],
        'merge_base_with_original': review['original_default_and_vendor_merge_base'],
        'bundle': profile['source_bundle'],
        'prerequisite_is_ancestor': True,
        'verified_source_sha256': profile['changed_files_sha256'],
        'recipe_sha256': lock['ascend_unit_recipe_sha256'],
    }
    if (not isinstance(audit, dict) or audit.get('schema_version') != 2
            or audit.get('scope') != 'independent-ascend-vendor-source-selection'
            or audit.get('sdk') != sdk or audit.get('claims') != claims
            or audit.get('vendor_source') != vendor):
        raise ValueError('Ascend source selection identity differs')

    commit = lock['public_framework_source_commit']
    archives = default_framework_archives(commit, root)
    public = audit.get('public_source')
    if (not archives or not isinstance(public, dict) or public.get('commit') != commit
            or public.get('tree') != review['public_framework_tree']
            or public.get('parent') != review['public_framework_parent_commit']
            or public.get('archive_sha256') != archives['jittor']['sha256']
            or public.get('original_commit') != lock['original_default_framework_source_commit']
            or public.get('original_tree') != review['original_default_framework_tree']
            or type(public.get('verified_archive_files')) is not int
            or public['verified_archive_files'] <= 0):
        raise ValueError('Ascend public archive identity differs')
    changes = public.get('changed_entries')
    if (not isinstance(changes, dict) or not changes
            or sorted(changes) != review.get('public_default_changed_paths')
            or sorted(changes.keys() & profile['changed_files_sha256'].keys())
            != audit.get('overlapping_paths')):
        raise ValueError('Ascend public source delta differs')
    for name, pair in changes.items():
        if (not name or any(part in ('', '.', '..') for part in name.split('/'))
                or '\\' in name or ':' in name or not isinstance(pair, list) or len(pair) != 2
                or pair[0] == pair[1] or any(
                    item is not None and not re.fullmatch(r'100(?:644|755) [0-9a-f]{40}', str(item))
                    for item in pair)):
            raise ValueError('Malformed Ascend public source change')


def _public_base_compatibility(root, config, profile, profile_sha256):
    relative = 'support/ascend-unit-public-base-compatibility.json'
    path = Path(root) / relative
    if not path.is_file() or path.is_symlink():
        raise ValueError('Ascend local unit profile does not extend the declared public recipe')
    payload = path.read_bytes()
    lock = json.loads(payload)
    independent_bundle = profile['source_bundle']
    schema = lock.get('schema_version') if isinstance(lock, dict) else None
    if type(schema) is not int or schema not in (1, 2):
        raise ValueError('Invalid Ascend source review schema')
    expected = {
        'scope': 'independent-ascend-public-base-compatibility',
        'public_framework_source_commit': config['framework_source_commit'],
        'original_default_framework_source_commit': profile['base_framework_source_commit'],
        'vendor_framework_source_commit': profile['framework_source_commit'],
        'swift_upstream_commit': config.get('upstream_commit'),
        'ascend_unit_recipe_sha256': profile_sha256,
        'source_bundle': independent_bundle,
    }
    if (not isinstance(lock, dict) or type(lock.get('schema_version')) is not int
            or independent_bundle.get('distribution') != 'public-base-git-delta-bundle'
            or any(lock.get(key) != value for key, value in expected.items())):
        raise ValueError('Ascend public-base compatibility lock differs from the selected source')
    evidence_scope = {
        'selected_vendor_recipe_only': True,
        'public_default_installation_or_device_acceptance_claimed': False,
        'public_vendor_core_equivalence_claimed': False,
        'historical_results_promoted': False,
    }
    audit = lock.get('source_audit')
    if (any(lock.get(key) is not value for key, value in evidence_scope.items())
            or not isinstance(audit, dict)
            or re.fullmatch(r'[a-z0-9-]+/[a-z0-9-]+\.json', str(audit.get('artifact', ''))) is None
            or re.fullmatch('[0-9a-f]{64}', str(audit.get('sha256', ''))) is None):
        raise ValueError('Missing bounded Ascend public-base source audit')

    review = lock.get('source_review')
    tree_fields = ('public_framework_tree', 'original_default_framework_tree', 'vendor_framework_tree',
                   'vendor_parent_commit', 'original_default_and_vendor_merge_base', 'integrated_sdk_base',
                   'authenticated_sdk_main')
    pins = ('public_framework_source_commit', 'original_default_framework_source_commit',
            'vendor_framework_source_commit', 'swift_upstream_commit')
    if (not isinstance(review, dict)
            or any(re.fullmatch('[0-9a-f]{40}', str(lock[key])) is None for key in pins)
            or any(re.fullmatch('[0-9a-f]{40}', str(review.get(key, ''))) is None for key in tree_fields)
            or re.fullmatch('[0-9a-f]{40}', str(review.get('public_framework_parent_commit', ''))) is None
            or review.get('vendor_bundle_prerequisite_is_ancestor') is not True
            or review.get('original_default_is_vendor_ancestor') is not False
            or review.get('vendor_is_original_default_ancestor') is not False):
        raise ValueError('Invalid independent Ascend public-base source review')
    if schema == 2:
        _verify_selection_audit(root, lock, profile, evidence_scope)
    else:
        if (review['public_framework_parent_commit'] != lock['original_default_framework_source_commit']
                or (Path(root) / 'support' / _SELECTION_AUDIT).exists()):
            raise ValueError('Invalid independent Ascend public-base source review')
        changed = review.get('public_default_changed_paths')
        if (not isinstance(changed, list) or not changed
                or any(not isinstance(value, str) or not value.startswith('src/') for value in changed)):
            raise ValueError('Missing reviewed public core changes')
    return {'lock': lock, 'path': relative, 'sha256': hashlib.sha256(payload).hexdigest()}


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
            or profile.get('local_source_required') is not True):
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
    receipt = {'profile': profile, 'path': 'support/ascend-unit-recipe.json',
               'sha256': hashlib.sha256(payload).hexdigest()}
    if profile.get('base_framework_source_commit') != config['framework_source_commit']:
        receipt['public_base_compatibility'] = _public_base_compatibility(root, config, profile, receipt['sha256'])
    result['framework_source_commit'] = pin
    return result, receipt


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
